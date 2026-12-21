"""exp02 单级 20 cm D430 链路导出与离线数值复核。仅使用仓库根目录的源文件。"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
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
from torch.nn import functional as F

from ct_mjlab.fudan_ppo_walk.contract import MOTORS, RESET_CONTRACT
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.sensors import D430DepthEncoder, D430DepthProcessor, DEFAULT_PROFILE_PATH

EXP = "20261221_1632_exp02"
SOURCE = Path("artifacts/fudan_ppo_step_d430/20261221_iterations")
STUDENT = Path("logs/mjlab/fudan_ppo_step_d430") / EXP / "depth_encoder_best.pt"
TEACHER = Path("logs/mjlab/fudan_ppo_step/20261216-173314_sysid4400_1p5_v19_1000_l40/model_final.pt")
STUDENT_SHA = "30111df7c94ff35beee3930640a7988ee2597202f49262f631c4d1d6ed01c91e"
TEACHER_SHA = "dfafb43b898f8e8eee13bc262e5ec9a869a96993ceb579f68968f58e2da377ee"
HISTORY_SHA = "f9eabc03b8c940acc4041a26ae700c5c821cd6cbc40a1836f67c3d6d3bcf62fc"
CONTRACT = "fudan-step-exp02-d430-physical25-state229-v1"
INPUTS = dict(obs=[1,25], depth=[1,1,27,48], h_in=[1,1,229])
OUTPUTS = dict(action=[1,6], h_out=[1,1,229])
OPSET, LIMIT = 17, 1e-4
FILES = ("policy.onnx","interface.json","export-check.json","reference-vectors-256.npz")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_sources():
    assert sha(STUDENT) == STUDENT_SHA and sha(TEACHER) == TEACHER_SHA
    assert sha(SOURCE/"history.py") == HISTORY_SHA
    assert sha(DEFAULT_PROFILE_PATH) == "da5973f727847e5616204c3a365c92a9419e78100c61e037cee571c9a91c58fd"


class LinkPolicy(nn.Module):
    def __init__(self, student, actor):
        super().__init__()
        self.student = student
        self.actor = actor

    def forward(self, obs, depth, h_in):
        # 由原学生维护四个旧帧，当前帧只拼一次。图中不调用盲估速器。
        velocity, h_out = self.student(depth, obs, h_in)
        return self.actor(torch.cat((obs, velocity), dim=-1)), h_out


class OneStepGRU(nn.Module):
    """固定一层一步，保持 PyTorch 的 r/z/n 门顺序及候选态偏置位置。"""
    def __init__(self, gru):
        super().__init__()
        assert gru.num_layers == 1 and gru.batch_first and not gru.bidirectional and gru.bias
        self.wi, self.wh = gru.weight_ih_l0, gru.weight_hh_l0
        self.bi, self.bh = gru.bias_ih_l0, gru.bias_hh_l0

    def forward(self, x, h):
        ir, iz, inn = F.linear(x[:,0], self.wi, self.bi).chunk(3, dim=-1)
        hr, hz, hn = F.linear(h[0], self.wh, self.bh).chunk(3, dim=-1)
        r, z = torch.sigmoid(ir+hr), torch.sigmoid(iz+hz)
        candidate = torch.tanh(inn + r*hn)
        update = candidate + z*(h[0]-candidate)
        return update.unsqueeze(1), update.unsqueeze(0)


def load():
    check_sources()
    cfg = json.loads((STUDENT.parent/"config.json").read_text())
    assert cfg["sources"]["history.py"] == HISTORY_SHA
    spec = importlib.util.spec_from_file_location("exp02_history", SOURCE/"history.py")
    history = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(history)
    saved = torch.load(STUDENT, map_location="cpu", weights_only=True)
    assert saved["architecture"] == history.HistoryResidual.architecture == cfg["architecture"]
    assert saved["iteration"] == cfg["best_iter"] == 240
    assert cfg["teacher_sha256"] == TEACHER_SHA and cfg["best_sha256"] == STUDENT_SHA
    dims = {k:saved[k] for k in ("height","width","proprio_dim","latent_dim","hidden_dim")}
    student = history.HistoryResidual(D430DepthEncoder(**dims))
    student.load_state_dict(saved["encoder_state_dict"], strict=True)
    assert list(student.init_hidden(1).shape) == INPUTS["h_in"]
    teacher, meta = load_policy(TEACHER, device="cpu")
    assert meta["task"] == "fudan_ppo_step" and meta["iterations"] == 3400 and not meta["partial_update"]
    assert meta["reset_contract"] == RESET_CONTRACT and meta["training_recipe"]["step"]["version"] == cfg["recipe"]
    assert all(torch.equal(v, meta["model_state_dict"]["actor."+k]) for k,v in teacher.actor.state_dict().items())
    native = LinkPolicy(student, teacher.actor).eval().requires_grad_(False)
    assert all(p.isfinite().all() and p.dtype == torch.float32 for p in native.parameters())
    # 只展开导出副本，金标始终由训练时的原生 GRU 产生。
    deploy = deepcopy(native)
    deploy.student.backbone.gru = OneStepGRU(deploy.student.backbone.gru)
    return native, deploy.eval().requires_grad_(False), meta, cfg


def preprocess(raw, scale=.001):
    """图外联调参考。完整视场最近邻采样，禁止横向拉伸。"""
    assert raw.shape == (480,848) and np.isfinite(scale) and scale > 0
    rows = ((np.arange(27)+.5)*480/27).astype(np.int64)
    cols = ((np.arange(48)+.5)*848/48).astype(np.int64)
    z = raw[np.ix_(rows,cols)].astype(np.float32)*np.float32(scale)
    valid = (cols[None,:] >= round(.07*848)) & np.isfinite(z) & (z >= .25) & (z <= 2.5)
    return np.where(valid, (z-.25)/2.25, np.float32(0))[None,None].astype(np.float32)


def verify_preprocess():
    z = np.ones((480,848),np.float32)
    z[:,120:240] = np.nan
    z[:,240:365] = np.inf
    z[:,365:500] = -.2
    z[:,500:650] = 2.51
    z[:,650:] = 2.5
    result = preprocess(z,1.)
    samples = z[np.ix_(((np.arange(27)+.5)*480/27).astype(int),((np.arange(48)+.5)*848/48).astype(int))]
    samples[~np.isfinite(samples)] = 0.
    expected = D430DepthProcessor().preprocess_depth(torch.from_numpy(samples)).numpy()
    np.testing.assert_array_equal(result[0,0], expected)
    assert np.isfinite(result).all() and not result[..., :3].any() and result[0,0,0,-1]==1
    for mm,expected in ((0,0.),(249,0.),(250,0.),(1375,.5),(2500,1.),(2501,0.)):
        frame = preprocess(np.full((480,848),mm,np.uint16))
        np.testing.assert_allclose(frame[...,3:],expected,atol=1.e-6,rtol=0)


def stimuli():
    rng = np.random.default_rng(20261221)
    obs = rng.uniform(-1.,1.,size=(256,25)).astype(np.float32)
    depth = np.zeros((256,1,27,48),np.float32)
    # 四条 64 拍序列：零深度、重复帧、带孔的台阶形状、随机深度。
    for i in range(256):
        if i%64==0:
            obs[i,19:]=0.
        if i < 64:
            continue
        if i < 128:
            raw = np.full((480,848),1375,dtype=np.uint16)
        elif i < 192:
            raw = np.full((480,848),1800,dtype=np.uint16)
            raw[240+(i-128)//3:,:]=725
            raw[rng.random(raw.shape)<.05]=0
        else:
            raw = rng.integers(0,3001,size=(480,848),dtype=np.uint16)
        depth[i] = preprocess(raw)[0]
        if i%64 and i%3:
            depth[i] = depth[i-1]
    return obs,depth


def stats(err):
    return dict(max_abs_error=float(err.max()), mean_abs_error=float(err.mean()),
                worst_index=list(map(int,np.unravel_index(err.argmax(),err.shape))))


def session(path):
    graph = onnx.load(path)
    onnx.checker.check_model(graph,full_check=True)
    assert [(x.domain,x.version) for x in graph.opset_import] == [("",OPSET)]
    for weight in graph.graph.initializer:
        assert np.isfinite(onnx.numpy_helper.to_array(weight)).all()
    assert not any(n.domain or n.op_type in ("GRU","LSTM","Loop","Scan") for n in graph.graph.node)
    options = ort.SessionOptions()
    options.intra_op_num_threads=1
    ort_session = ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
    for tensors, shapes in ((ort_session.get_inputs(),INPUTS),(ort_session.get_outputs(),OUTPUTS)):
        assert [(x.name,x.shape,x.type) for x in tensors]==[(k,s,"tensor(float)") for k,s in shapes.items()]
    return ort_session, graph


@torch.no_grad()
def verify_vectors(native, deploy, runtime, obs, depth):
    arrays = dict(obs=obs,depth=depth)
    h_in, action, h_out, single_a, single_h, roll_a, roll_h = ([] for _ in range(7))
    expanded_error=0.
    assert len(obs)==len(depth)==256
    for i in range(256):
        o,d = torch.from_numpy(obs[i:i+1]),torch.from_numpy(depth[i:i+1])
        if i%64==0:
            state=native.student.init_hidden(1)
            state_ort=state.numpy().copy()
            past=o.repeat(1,4)
        h_in.append(state.numpy()[0].copy())
        # 使用训练路径的 3D 深度输入作为独立参考，导出图接收 4D NCHW。
        z,h = native.student(d[:,0],o,state)
        a = native.actor(torch.cat((o,z),-1))
        xe,xh = deploy(o,d,state)
        expanded_error=max(expanded_error,float((xe-a).abs().max()),float((xh-h).abs().max()))
        past=torch.cat((past[:,25:],o),dim=1)
        assert torch.equal(h[0,:,128:228],past) and h[0,0,-1].item()==1.
        feed=dict(obs=o.numpy(),depth=d.numpy(),h_in=state.numpy())
        sa,sh=runtime.run(None,feed)
        ra,rh=runtime.run(None,{**feed,"h_in":state_ort})
        for dest,src in ((action,a.numpy()),(h_out,h.numpy()),(single_a,sa),(single_h,sh),(roll_a,ra),(roll_h,rh)):
            dest.append(src[0].copy())
        state,state_ort=h,rh
    arrays.update(h_in=np.stack(h_in),action=np.stack(action),h_out=np.stack(h_out))
    assert all(a.dtype==np.float32 and np.isfinite(a).all() for a in arrays.values())
    metrics={}
    for name,aa,hh in (("single_step",single_a,single_h),("recurrent",roll_a,roll_h)):
        da=np.abs(np.stack(aa).astype(np.float64)-arrays["action"])
        dh=np.abs(np.stack(hh).astype(np.float64)-arrays["h_out"])
        assert np.isfinite(da).all() and np.isfinite(dh).all()
        assert da.max()<LIMIT and dh.max()<LIMIT and dh[:,:,128:].max()==0.
        metrics[name]=dict(action=stats(da),h_out=stats(dh),max_abs_error_by_action=da.max(0).tolist())
    assert expanded_error<LIMIT
    # 保持本体与初始状态固定，确认深度没有变成图中的无效输入。
    probe=dict(obs=obs[:1],depth=depth[64:65],h_in=arrays["h_in"][:1])
    aa,hh=runtime.run(None,probe)
    az,hz=runtime.run(None,{**probe,"depth":np.zeros_like(probe["depth"])})
    sensitivity=dict(action_max=float(np.abs(aa-az).max()),state_max=float(np.abs(hh-hz).max()))
    assert all(np.isfinite(x) and x>0 for x in sensitivity.values())
    return arrays,metrics,expanded_error,sensitivity


def encode(deploy, path):
    examples=tuple(torch.zeros(shape) for shape in INPUTS.values())
    torch.onnx.export(deploy,examples,path,dynamo=False,opset_version=OPSET,
                      input_names=list(INPUTS),output_names=list(OUTPUTS),external_data=False)


def interface(meta, cfg, onnx_hash, metrics):
    norm = meta["training_recipe"]["normalization"]
    timing = {k+"_s":v for k,v in meta["control_timing"].items()}
    camera = json.loads(Path(DEFAULT_PROFILE_PATH).read_text())
    mount = camera["mount_presets_base_link"][cfg["d430"]["preset"]]
    evidence_path = SOURCE.parent/EXP/"eval_summary.json"
    evidence = json.loads(evidence_path.read_text())
    assert evidence["student_sha256"] == STUDENT_SHA and evidence["teacher_sha256"] == TEACHER_SHA
    assert set(evidence["seeds"]) == {"42", "100"}
    prior = {}
    for group in ("nominal", "stress"):
        scenes = [g[group] for g in evidence["seeds"].values()]
        prior[group] = dict(up_success=sum(g["up"]["success"] for g in scenes),
                            up_n=sum(g["up"]["n"] for g in scenes),
                            flat_fall=sum(g["flat"]["fall"] for g in scenes),
                            flat_boundary=sum(g["flat"]["boundary_timeout"] for g in scenes),
                            flat_n=sum(g["flat"]["n"] for g in scenes))
    return dict(
        contract=CONTRACT, reset_contract="internal-5x25-gru128-fifo100-valid1-v1",
        teacher_contract=meta["contract"], teacher_reset_contract=meta["reset_contract"],
        scope="一级 20 cm 台阶 + D430/Jetson 视觉推理链路联调包",
        restrictions=["禁止用于 A-A 双段凸唇高台首测","非真机验收或动力放行","不能直接替换原 v19 双输入引擎"],
        h7="待确认", jetson="待确认", task=meta["task"], recipe=cfg["recipe"],
        architecture=cfg["architecture"], checkpoint_sha256=STUDENT_SHA, checkpoint_iterations=cfg["best_iter"],
        student_checkpoint=str(STUDENT), student_sha256=STUDENT_SHA,
        teacher_checkpoint=str(TEACHER), teacher_sha256=TEACHER_SHA, teacher_iterations=meta["iterations"],
        onnx_sha256=onnx_hash, cpu_onnx_max_abs_error=metrics["single_step"]["action"]["max_abs_error"],
        input=INPUTS, output=OUTPUTS, dtype="float32", opset=OPSET, fixed_batch=1, sequence_length=1,
        input_dtype={k:"float32" for k in INPUTS},output_dtype={k:"float32" for k in OUTPUTS},
        policy_dt_s=timing["policy_dt_s"], pd_dt_s=timing["pd_dt_s"], control_timing=timing,
        training_control=meta["control"],physical_wheel_model=meta["physical_wheel_model"],
        wheel_response=meta["wheel_response"], training_disturbances=meta["disturbances"],
        training_command_sampling=meta["command_sampling"], training_posture_reward=meta["posture_reward"],
        additional_action_delay_s=None,additional_sensor_delay_s=None,
        runtime_disturbances="No simulated noise, dropout, queues or extra delay on hardware.",
        observation=dict(frame="+X forward, +Y left, +Z up", indices="zero-based, half-open",
            clip=[-norm["clip"],norm["clip"]],fields=[
                ["0:3","body gyro xyz rad/s",norm["angular_velocity"]],
                ["3:6","unit gravity projected to body",1.],
                ["6:9","vx m/s, yaw rate rad/s, height m",norm["command"]],
                ["9:13","four physical leg angles minus nominal rad",1.],
                ["13:19","six motor velocities rad/s",norm["joint_velocity"]],
                ["19:25","previous clipped policy action, zero on reset",1.]]),
        action_order=list(MOTORS), action_semantics=dict(graph="raw deterministic Actor output",
            external_clip=[-100.,100.],leg_indices=[0,1,3,4],wheel_indices=[2,5],
            training_effort_limit_Nm=[40,40,3.9,40,40,3.9], hardware_mapping="待确认"),
        history_preprocessing=dict(external_history=False,frames=5,frame_size=25,order="oldest_to_newest",
            clip=norm["clip"],history_before_clip=False,initial_fill="repeat same first clipped obs 5 times",
            state_layout={"0:128":"GRU","128:228":"previous 4 clipped obs, oldest first","228":"valid (0 or 1)"},
            reset="Zero all 229 values AND previous action on reset/re-entry/switch. First call sets valid=1.",
            update="Return h_out unchanged as h_in at next 10 ms tick, including held depth frames. No external FIFO."),
        depth_preprocessing=dict(sensor="D430",serial=camera["serial"],firmware=camera["firmware"],
            preset=cfg["d430"]["preset"],position_m=mount["pos_m"],pitch_deg=mount["pitch_deg"],
            source="848x480 native Z16, HxW, zero-based pixels",scale_m_per_unit=camera["depth_scale_m_per_unit"],
            metric="z = raw * active_depth_scale_m_per_unit",layout="NCHW",outside_graph=True,
            left_blind_zone_fraction=.07,source_mask_columns=59,mask_columns=3,
            resize="Mask without horizontal stretch. For row i, col j use floor((i+0.5)*480/27), floor((j+0.5)*848/48).",
            valid_m=[.25,2.50],invalid_fill_value=0.,normalization="(z - 0.25) / 2.25 for finite z in [0.25,2.50] outside blind zone; else 0",
            invalid="blind, missing, nonfinite, zero or out of range -> 0. Valid z=0.25 also maps to 0.",
            output_range=[0.,1.],refresh="Use most recent valid frame, update recurrent state at every policy tick. Stale-frame fallback pending owner confirmation.",
            training=cfg["d430"],training_geometry="exp02 used ray distances; raw camera Z is axial. No v2 projection correction was trained. Hardware parity pending."),
        evidence=dict(seeds=[42,100],terrain="single 0.20 m",**prior,
                      source=str(evidence_path),sha256=sha(evidence_path),
                      scope="Prior PyTorch GPU rollout only; no ONNX behavior test or hardware validation."))


def verify_package(dest, native, deploy):
    subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=dest,check=True)
    meta=json.loads((dest/"interface.json").read_text())
    evidence=json.loads((dest/"export-check.json").read_text())
    assert meta["input"]==INPUTS and meta["output"]==OUTPUTS and meta["contract"]==CONTRACT
    assert meta["onnx_sha256"]==evidence["onnx_sha256"]==sha(dest/FILES[0])
    assert meta["student_sha256"]==STUDENT_SHA and meta["teacher_sha256"]==TEACHER_SHA
    runtime,_=session(dest/FILES[0])
    with np.load(dest/FILES[3],allow_pickle=False) as saved:
        assert set(saved.files)==set(INPUTS)|set(OUTPUTS)
        reference,metrics,_,_=verify_vectors(native,deploy,runtime,saved["obs"],saved["depth"])
        for name,x in reference.items():
            np.testing.assert_array_equal(x, saved[name])
    check_sources()
    print(json.dumps(metrics,indent=2))


def export(dest):
    if dest.exists():
        raise FileExistsError(dest)
    native,deploy,meta,cfg=load()
    verify_preprocess()
    reference = {k:v.detach().clone() for k,v in native.state_dict().items()}
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/FILES[0]
        encode(deploy,path)
        other=Path(tmp)/"second.onnx"
        encode(deploy,other)
        assert path.read_bytes()==other.read_bytes()
        runtime,model=session(path)
        arrays,metrics,error,sensitivity=verify_vectors(native,deploy,runtime,*stimuli())
        assert all(torch.equal(v,reference[k]) for k,v in native.state_dict().items())
        np.savez_compressed(Path(tmp)/FILES[3],**arrays)
        info=interface(meta,cfg,sha(path),metrics)
        single=metrics["single_step"]
        result={k:info[k] for k in ("contract","reset_contract","input","output","task","recipe","checkpoint_sha256",
            "checkpoint_iterations","teacher_sha256","teacher_iterations","student_sha256","onnx_sha256","opset",
            "policy_dt_s","pd_dt_s","action_order","control_timing","training_control","physical_wheel_model","wheel_response")}
        result.update(source_checkpoint=str(STUDENT),source_teacher=str(TEACHER),samples=256,
            max_abs_error=single["action"]["max_abs_error"],mean_abs_error=single["action"]["mean_abs_error"],
            max_abs_error_by_action=single["max_abs_error_by_action"],worst_vector_and_action_zero_based=single["action"]["worst_index"],
            tolerance=LIMIT,comparison="FP32 max_abs_error < tolerance for both outputs in both modes",
            single_step=single,recurrent=metrics["recurrent"],native_vs_expanded_max_abs_error=error,
            reset_indices=[0,64,128,192],vector_seed=20261221,
            reference_vectors="Synthetic: zero, constant, stepped with holes, random. NPZ axis 0 indexes samples; use i:i+1.",
            reference_vectors_sha256=sha(Path(tmp)/FILES[3]),depth_sensitivity=sensitivity,preprocessing_checked=True,
            nonfinite_counts=dict(inputs=0,pytorch=0,onnxruntime=0),weights_unchanged=True,
            optimizer_updates=0,provider=runtime.get_providers(),
            onnxruntime=ort.__version__,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
            onnx=onnx.__version__,onnx_full_checker_passed=True,ir_version=model.ir_version,
            graph_operator_counts=Counter(n.op_type for n in model.graph.node),
            deterministic_export=dict(byte_identical=True,onnx_sha256=[sha(path),sha(other)],exporter_source_sha256=sha(__file__)),
            source_hashes={str(p):sha(p) for p in (SOURCE/"history.py",STUDENT.parent/"config.json",
                Path("mjlab_training/src/ct_mjlab/sensors/depth_encoder.py"),Path("mjlab_training/src/ct_mjlab/sensors/d430_profile.json"))},
            git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            git_branch=subprocess.check_output(["git","branch","--show-current"],text=True).strip(),
            workspace_dirty=bool(subprocess.check_output(["git","status","--short"])),
            hardware_verification="待确认",scope="Numerical export only. Single 20 cm D430/Jetson link validation. No A-A use.")
        for name,data in ((FILES[1],info),(FILES[2],result)):
            (Path(tmp)/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
        (Path(tmp)/"SHA256SUMS").write_text("".join(f"{sha(Path(tmp)/n)}  {n}\n" for n in FILES))
        verify_package(Path(tmp),native,deploy)
        # 先在临时目录验完整套交付物，再以排他方式创建新包。
        dest.mkdir(parents=True,exist_ok=False)
        for name in (*FILES,"SHA256SUMS"):
            with (dest/name).open("xb") as f:
                f.write((Path(tmp)/name).read_bytes())
    subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=dest,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261221)
    if args.verify_only:
        verify_preprocess()
        verify_package(args.output,*load()[:2])
    else:
        export(args.output)
