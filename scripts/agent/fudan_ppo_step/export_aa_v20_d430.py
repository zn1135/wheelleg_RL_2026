"""导出 A-A v20 统一策略。停车遮挡在调用端执行，图只维护 GRU 和本体历史。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from ct_mjlab.fudan_ppo_walk.contract import make_network, MOTORS
from ct_mjlab.sensors import D430DepthEncoder, DEFAULT_PROFILE_PATH
from scripts.agent.fudan_ppo_step.export_exp02_d430 import (
    FILES, INPUTS, OUTPUTS, LIMIT, OPSET, OneStepGRU, encode, preprocess, session, sha, stats,
    verify_preprocess,
)

LOG = Path("logs/mjlab/fudan_ppo_step_d430_aa")
TEACHER = LOG / "aa_v20_stage1_20261221_1942/teacher_100.pt"
STUDENT = LOG / "aa_v20_stage2_v2_20261221_2127/student_best.pt"
TH = "7cfa5b53432c5fe2090e9278b8adcb8485075ce1e4a93e8bf8119fdfbebf1b22"
SH = "66f53f023b366b52f9f4a3fd78ed2c6dcc3330b9ac16755d90977ce1f36edeb3"
V20 = "6dc61b7695b7f4bd781c4faf34ec42d91380121fb4bcffcf4ec936f489c63bc7"
CONTRACT = "aa-v20-unified-d430-physical25-state229-v1"
ROOT = Path("artifacts/fudan_ppo_step_d430_aa/aa_v20_mask_probe_20261221_2215")
OUT = Path("exports/fudan_ppo_step_d430/20261221_aa_v20_unified_d430_v1")
RULE = "有效停车命令 abs(cmd_vx) < 1e-4 且 abs(cmd_yaw) < 1e-4 时，图外将 depth 全置 0；任一项不再满足即恢复最新有效深度。保持 h_in/h_out 连续推进，不复位 GRU 与五帧本体历史。"


def check_sources():
    for path, expected in ((TEACHER, TH), (STUDENT, SH)):
        if sha(path) != expected:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")


def runtime_depth(depth, cmd_vx, cmd_yaw, *, valid):
    """传入未缩放的有效命令。上层负责确认命令有效性和相机数据龄。"""
    if not valid or not np.isfinite([cmd_vx, cmd_yaw]).all():
        raise ValueError("invalid command; do not send an action")
    if abs(cmd_vx) < 1e-4 and abs(cmd_yaw) < 1e-4:
        return np.zeros_like(depth)
    return depth


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        check_sources()
        t = torch.load(TEACHER, map_location="cpu", weights_only=True)
        s = torch.load(STUDENT, map_location="cpu", weights_only=True)
        assert t["iteration"] == s["iteration"] == 100 and t["use_memory"]
        assert t["v20_sha256"] == V20 and s["teacher_sha256"] == TH
        base = make_network()
        self.velocity, self.actor = base.encoder, base.actor
        self.terrain_columns = nn.Linear(s["dims"]["latent_dim"], self.actor[0].out_features, bias=False)
        for name in ("velocity", "actor", "terrain_columns"):
            prefix = name + "."
            weights = {k[len(prefix):]: v for k, v in t["state_dict"].items() if k.startswith(prefix)}
            getattr(self, name).load_state_dict(weights, strict=True)
        self.encoder = D430DepthEncoder(**s["dims"])
        self.encoder.load_state_dict(s["encoder"], strict=True)
        assert (self.encoder.latent_dim, self.encoder.hidden_dim) == (16, 128)
        self.eval().requires_grad_(False)
        assert all(p.dtype == torch.float32 and p.isfinite().all() for p in self.parameters())

    def action(self, obs, vel, z):
        x = self.actor[0](torch.cat((obs, vel), 1)) + self.terrain_columns(z)
        # 复用同一 ELU 的各层都必须执行，不能用去重后的 children()。
        for i in range(1, len(self.actor)):
            x = self.actor[i](x)
        return x

    def forward(self, obs, depth, h_in):
        state = h_in[0]
        past = torch.where(state[:, 228:] > 0, state[:, 128:228], obs.repeat(1, 4))
        history = torch.cat((past, obs), 1)
        z, gru = self.encoder(depth, obs, h_in[:, :, :128].contiguous())
        action = self.action(obs, self.velocity(history), z)
        h_out = torch.cat((gru[0], history[:, 25:], torch.ones_like(obs[:, :1])), 1)
        return action, h_out.unsqueeze(0)


def stimuli():
    rng = np.random.default_rng(20261221)
    obs = rng.uniform(-1., 1., (256, 25)).astype(np.float32)
    obs[0, 19:] = 0.
    depth = np.empty((256, 1, 27, 48), np.float32)
    # 四段为同一连续序列，切换不重置。转向和阈值相等均应恢复图像。
    for i in range(256):
        vx, yaw = (1.5, 0.) if i < 96 or i >= 184 else (0., 0.)
        if 160 <= i < 184:
            vx, yaw = 0., -.5
        if i == 94:
            vx, yaw = 1e-4, 0.
        if i == 95:
            vx, yaw = 0., -1e-4
        if i == 96:
            vx, yaw = 9e-5, -9e-5
        obs[i, 6:9] = (vx*2, yaw*.25, .35*5)
        if i % 3 == 0:
            raw = rng.integers(0, 2800, (480, 848), dtype=np.uint16)
            image = preprocess(raw)
        depth[i] = runtime_depth(image, vx, yaw, valid=True)[0]
    assert not depth[96:160].any() and all(depth[i].any() for i in (0, 94, 95, 160, 184, 255))
    return obs, depth


@torch.no_grad()
def validate(path):
    runtime, graph = session(path)
    native = Policy()
    obs, depth = stimuli()
    seq = np.zeros(INPUTS["h_in"], np.float32)
    gru = native.encoder.init_hidden(1)
    history = torch.from_numpy(obs[:1]).repeat(1, 5)
    h_in, actions, h_out = [], [], []
    errors = {"single_step": [], "recurrent": []}
    for i in range(256):
        o = torch.from_numpy(obs[i:i+1])
        d = torch.from_numpy(depth[i:i+1, 0])
        # 金标独立调用原生 GRU 和 125 维 FIFO，不依赖导出图的状态拆装。
        incoming = torch.cat((gru[0], history[:, :100], o.new_ones((1, 1))), 1).unsqueeze(0)
        if i == 0:
            incoming.zero_()
        z, gru = native.encoder(d, o, gru)
        target = native.action(o, native.velocity(history), z).numpy()
        out = torch.cat((gru[0], history[:, 25:], o.new_ones((1, 1))), 1).unsqueeze(0).numpy()
        h_in.append(incoming.numpy()[0])
        actions.append(target[0])
        h_out.append(out[0])
        for mode in errors:
            feed = dict(obs=obs[i:i+1], depth=depth[i:i+1],
                        h_in=incoming.numpy() if mode=="single_step" else seq)
            a, h = runtime.run(["action","h_out"], feed)
            np.testing.assert_array_equal(h[...,128:], out[...,128:])
            errors[mode].append((np.abs(a-target)[0], np.abs(h-out)[0]))
            if mode=="recurrent":
                seq = h
        if i < 255:
            history = torch.cat((history[:,25:], torch.from_numpy(obs[i+1:i+2])), 1)
    arrays = dict(obs=obs, depth=depth, h_in=np.stack(h_in), action=np.stack(actions), h_out=np.stack(h_out))
    np.testing.assert_array_equal(arrays["h_in"][1:], arrays["h_out"][:-1])
    assert all(np.isfinite(x).all() and x.dtype==np.float32 for x in arrays.values())
    metrics = {}
    for mode, rows in errors.items():
        da, dh = (np.stack(values) for values in zip(*rows))
        if not (np.isfinite(da).all() and np.isfinite(dh).all() and max(da.max(),dh.max()) < LIMIT):
            raise ValueError(f"{mode}: action={da.max()}, state={dh.max()}")
        metrics[mode] = dict(action=stats(da), h_out=stats(dh), max_abs_error_by_action=da.max(0).tolist())
    # 证明图没有自己按零命令遮挡，而是严格使用调用端传入的像素。
    test = {k:arrays[k][120:121] for k in INPUTS}
    a0, h0 = runtime.run(None, test)
    a1, h1 = runtime.run(None, {**test,"depth":depth[0:1]})
    sensitivity = dict(action=float(np.abs(a1-a0).max()), state=float(np.abs(h1-h0).max()))
    assert all(np.isfinite(v) and v>0 for v in sensitivity.values())
    return arrays, metrics, graph, sensitivity


def interface(path, metrics):
    profile = json.loads(Path(DEFAULT_PROFILE_PATH).read_text())
    probe = json.loads((ROOT/"probe_summary.json").read_text())
    assert probe["student_sha256"]==SH and probe["teacher_sha256"]==TH
    g = probe["groups"]["zero_after_stop"]
    assert [g["aa"]["success"],g["aa"]["crossed"],g["single"]["success"],
            g["flat"]["fall"],g["flat"]["flat_boundary"]]==[48,51,32,0,7]
    return dict(contract=CONTRACT,reset_contract="internal-5x25-gru128-fifo100-valid1-v1",
        teacher_checkpoint=str(TEACHER),teacher_sha256=TH,student_checkpoint=str(STUDENT),
        student_sha256=SH,checkpoint_sha256=SH,teacher_iteration=100,checkpoint_iterations=100,
        v20_base_sha256=V20,onnx_sha256=sha(path),input=INPUTS,output=OUTPUTS,dtype="float32",
        fixed_batch=1,sequence_length=1,opset=OPSET,action_order=list(MOTORS),
        policy_dt_s=.01,pd_dt_s=.005,control_timing=dict(physics_dt_s=.001,pd_dt_s=.005,policy_dt_s=.01),
        cpu_onnx_max_abs_error=metrics["single_step"]["action"]["max_abs_error"],
        history_preprocessing=dict(external_history=False,frames=5,frame_size=25,order="oldest_to_newest",
            state_layout={"0:128":"GRU 128","128:228":"four previous scaled clipped obs, oldest first",
                          "228":"valid bit, 0 on reset, 1 after first call"},
            reset="Clear all 229 values and previous action on new episode or re-entry. First clipped obs repeated five times.",
            update="Feed h_out unchanged into next h_in every 10 ms, including stopped and held-image ticks."),
        parking_depth_gate=dict(rule=RULE,location="outside ONNX",threshold=1e-4,
            condition="valid_stop && abs(cmd_vx) < 1e-4 && abs(cmd_yaw) < 1e-4",
            command_units=["m/s","rad/s"],unscaled=True,mask_value=0.,reset_state=False,
            resume="abs(cmd_vx) >= 1e-4 OR abs(cmd_yaw) >= 1e-4: restore latest valid image",
            invalid_command="Do not infer validity from zeros. Follow deployment fault interlock."),
        observation=dict(clip=[-100,100],axes="+X forward +Y left +Z up",
            fields={"0:3":"body gyro rad/s * 0.25","3:6":"projected unit gravity",
                    "6:9":"vx * 2, yaw rate * 0.25, height * 5","9:13":"four leg angles minus nominal rad",
                    "13:19":"motor velocities rad/s * 0.05","19:25":"previous clipped action"}),
        training_control=dict(leg_stiffness=20.,leg_damping=1.,wheel_stiffness=.1,wheel_damping=0.,
            leg_position_scale=.5,wheel_velocity_scale=10.,max_wheel_velocity=150.,
            nominal_leg_positions=[-.6047205544565015,.6083241726212976,.6047205544560037,-.6083241726229305]),
        action_semantics=dict(graph="raw",external_clip=[-100,100],leg_indices=[0,1,3,4],wheel_indices=[2,5]),
        depth_preprocessing=dict(sensor="D430",preset="cad_measured",layout="NCHW",outside_graph=True,
            position_m=profile["mount_presets_base_link"]["cad_measured"]["pos_m"],pitch_deg=10.,
            source="native 848x480 Z16, axial Z in m = raw * active scale (profile 0.001)",
            resize="reference nearest center: floor((i+.5)*480/27), floor((j+.5)*848/48); no stretch",
            blind_mask="left 7%, first 59 source columns, first 3 output columns",
            normalization="finite 0.25 <= Z <= 2.50: (Z-0.25)/2.25; else 0. Mask invalid and blind pixels.",
            simulation_only="Do not add simulated noise, delay, jitter, or contour holes on hardware."),
        evidence=dict(source=str(ROOT/"RESULTS.md"),sha256=sha(ROOT/"RESULTS.md"),
            zero_after_stop=dict(aa="48/64",after_stop="48/51",single="32/32",flat_falls=0,flat_boundary=7),
            limits="仅仿真 zero_after_stop 验证。上台触发后双零阈值 1e-6，平地先运动后双零，遮挡锁存到回合结束。1e-4 和再次非零恢复仅数值检查，未做闭环验证。持续推杆自动判停与真机效果待确认。"),
        release="红灯，仅供离线联调及保护绳首测候选，不放行带动力测试",h7="待确认",jetson="待确认")


def verify_package(folder):
    subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=folder,check=True)
    arrays, metrics, _, _ = validate(folder/FILES[0])
    with np.load(folder/FILES[3],allow_pickle=False) as saved:
        assert set(saved.files)==set(arrays)
        for k,v in arrays.items():
            np.testing.assert_array_equal(saved[k],v)
    info=json.loads((folder/FILES[1]).read_text())
    report=json.loads((folder/FILES[2]).read_text())
    assert info["onnx_sha256"]==report["onnx_sha256"]==sha(folder/FILES[0])
    assert info["contract"]==CONTRACT and info["parking_depth_gate"]["rule"]==RULE
    assert info["teacher_sha256"]==TH and info["student_sha256"]==SH
    print(json.dumps(metrics,indent=2))


def export(dest):
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        paths=[folder/FILES[0],folder/"independent.onnx"]
        for path in paths:
            net=Policy()
            net.encoder.gru=OneStepGRU(net.encoder.gru)
            encode(net.eval(),path)
        if paths[0].read_bytes()!=paths[1].read_bytes():
            raise ValueError("Independent ONNX exports differ")
        arrays, metrics, graph, sensitivity = validate(paths[0])
        np.savez_compressed(folder/FILES[3],**arrays)
        info=interface(paths[0],metrics)
        result={k:info[k] for k in ("contract","input","output","teacher_sha256","student_sha256",
                                     "onnx_sha256","opset","dtype","action_order")}
        result.update(samples=256,recursive_steps=256,reset_indices=[0],tolerance=LIMIT,
            max_abs_error=metrics["single_step"]["action"]["max_abs_error"],**metrics,
            reference_vectors_sha256=sha(folder/FILES[3]),reference="native PyTorch FP32, synthetic, i:i+1",
            depth_gate=dict(zero_ticks_inclusive=[96,159],threshold_equal_ticks=[94,95],resume_yaw=160,
                resume_forward=184,continuous_state=True,location="outside ONNX"),
            depth_sensitivity_at_zero_command=sensitivity,nonfinite_counts=dict(inputs=0,pytorch=0,onnxruntime=0),
            deterministic_export=dict(byte_identical=True,onnx_sha256=[sha(x) for x in paths]),
            ir_version=graph.ir_version,onnx_full_checker_passed=True,
            graph_operator_counts=Counter(n.op_type for n in graph.graph.node),optimizer_updates=0,
            provider=["CPUExecutionProvider"],python=platform.python_version(),numpy=np.__version__,
            torch=torch.__version__,onnx=onnx.__version__,onnxruntime=ort.__version__,
            git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            git_branch=subprocess.check_output(["git","branch","--show-current"],text=True).strip(),
            source_sha256=sha(__file__),helpers_sha256=sha(Path(__file__).with_name("export_exp02_d430.py")),
            hardware_verification="待确认",scope="numerical only")
        for name,data in ((FILES[1],info),(FILES[2],result)):
            (folder/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        (folder/"SHA256SUMS").write_text("".join(f"{sha(folder/f)}  {f}\n" for f in FILES))
        check_sources()
        dest.mkdir(parents=True,exist_ok=False)
        for f in (*FILES,"SHA256SUMS"):
            with (dest/f).open("xb") as fp:
                fp.write((folder/f).read_bytes())
    subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=dest,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261221)
    check_sources()
    verify_preprocess()
    if args.verify_only:
        verify_package(args.output)
    else:
        export(args.output)
    check_sources()
