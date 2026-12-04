"""Release the joint-load model under measured static holding torques on Warp GPU."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_spring_log import transmission
from scripts.agent.wheelleg_2027.smooth_spring_replay import interpolated_load

JOINTS = ("lf0", "lf00", "rf0", "rf00")
BRANCHES = ("恒定实机保持力矩", "逐帧实测保持力矩", "恒定模型平衡力矩（诊断）")


def measure(model, poses):
    data = mujoco.MjData(model)
    values = []
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        sides = []
        for prefix in ("lf", "rf"):
            delta = data.body(prefix + "wheel").xpos - data.body(prefix + "0").xpos
            sides.append([np.linalg.norm(delta[[0, 2]]), np.arctan2(delta[0], -delta[2])])
        values.append(sides)
    return np.array(values)


def run(args):
    import warp as wp
    import mujoco_warp as mw
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = json.loads(args.lookup.read_text())
    statics = json.loads((args.static / "report.json").read_text())
    assert statics["lookup_sha256"] == hashlib.sha256(args.lookup.read_bytes()).hexdigest()
    baseline = Path(bundle["baseline"])
    base_model = mujoco.MjModel.from_binary_path(str(baseline / "fixtures/fixed.mjb"))
    with np.load(args.lookup.parent / "inputs.npz") as saved:
        cache = {k: saved[k].copy() for k in saved.files}
    count, branch_count, dt = len(bundle["cases"]), len(BRANCHES), .002
    frame_dt = .02
    frames = round(args.seconds / frame_dt) + 1
    steps = round(args.seconds / dt)
    if abs(steps * dt - args.seconds) > 1e-9 or abs((frames - 1) * frame_dt - args.seconds) > 1e-9:
        raise ValueError("Duration must be a multiple of 20ms")
    active_v = [int(base_model.joint(n).dofadr[0]) for n in JOINTS]
    motors = [base_model.actuator(n + "_motor").id for n in JOINTS]
    knees = [base_model.joint(n).id for n in ("lf1", "rf1")]
    knee_q = base_model.jnt_qposadr[knees]
    solver = StaticGeometry()
    initial, references, drives, cases = [], [], [], []
    for i, case in enumerate(bundle["cases"]):
        source_time = cache[f"c{i}_time_s"]
        hold = np.flatnonzero(cache[f"c{i}_log_phase"] == 3)
        end_index = int(hold[-1])
        start_index = int(np.searchsorted(source_time, source_time[end_index] - args.seconds - 1e-8))
        if start_index < hold[0]:
            raise ValueError("Holding segment is shorter than the requested experiment")
        indices = np.arange(start_index, end_index + 1)
        if len(indices) != frames:
            raise ValueError("Holding reference is not sampled uniformly at 50Hz")
        reference = cache[f"c{i}_log_qpos"][indices]
        t0 = float(source_time[start_index])
        pose = reference[0]
        measured = next(p for p in statics["cases"] if p["target_mm"] == case["target_mm"])
        constant, balance = [], []
        for side_index, (side, prefix, sign) in enumerate((("left", "lf", 1), ("right", "rf", -1))):
            q = np.array([pose[int(base_model.joint(prefix + n).qposadr[0])] for n in ("0", "00", "1", "01", "02", "03")])
            initial_measure = measure(base_model, pose[None])[0, side_index]
            length, phi = initial_measure
            angles = angles_at(length, phi)
            solved = solver.solve(side, angles, initial=q, active=q[:2])
            transform = transmission(solver.model, solver.data, side, angles)
            constant.extend((transform @ measured["observed_feedback_Nm"][2*side_index:2*side_index+2]).tolist())
            _, gravity = solver.derivatives(side, angles, solved, 5e-6)
            table = bundle["sides"][side]
            passive = np.array([np.interp(length, table["length_m"], np.array(table["passive_cad_torque_Nm"])[:, j]) for j in range(2)])
            balance.extend((gravity[1] * sign - passive).tolist())
        input_ids = np.rint((t0 + np.arange(steps) * dt) / dt).astype(int)
        sequence = cache[f"c{i}_unclipped_torque_Nm"][input_ids]
        drive = np.stack([np.tile(constant, (steps, 1)), sequence, np.tile(balance, (steps, 1))], axis=1)
        initial.append(pose)
        references.append(reference)
        drives.append(drive)
        violations = []
        for joint_id in knees:
            value = float(pose[base_model.jnt_qposadr[joint_id]])
            if not base_model.jnt_range[joint_id, 0] <= value <= base_model.jnt_range[joint_id, 1]:
                violations.append(base_model.joint(joint_id).name)
        cases.append(dict(target_mm=case["target_mm"], log_window_s=[t0, float(source_time[end_index])],
                          constant_measured_log_torque_Nm=measured["observed_feedback_Nm"],
                          constant_measured_cad_torque_Nm=constant, model_balance_cad_torque_Nm=balance,
                          original_initial_knee_conflicts=violations))
    initial = np.repeat(np.array(initial), branch_count, axis=0)
    drive_source = np.stack(drives, axis=1).reshape(steps, count * branch_count, 4)
    capacity = np.maximum(np.max(abs(drive_source), axis=(0, 1)) + 1., 40.)
    references = np.array(references)
    summaries = {}
    for setting in ("current_knee_limits", "recorded_knee_range"):
        folder = args.output / setting
        folder.mkdir()
        model = mujoco.MjModel.from_binary_path(str(baseline / "fixtures/fixed.mjb"))
        # The diagnostic channel carries the full measured/mapped holding torque.
        model.actuator_ctrlrange[motors] = np.column_stack([-capacity, capacity])
        model.actuator_forcerange[motors] = np.column_stack([-capacity, capacity])
        if setting == "recorded_knee_range":
            observed = np.concatenate([cache[f"c{i}_log_qpos"][:, knee_q] for i in range(count)])
            model.jnt_range[knees, 0] = observed.min(axis=0) - .002
            model.jnt_range[knees, 1] = observed.max(axis=0) + .002
        mujoco.mj_saveModel(model, str(folder / "fixed.mjb"))
        data = mujoco.MjData(model)
        snapshots = []
        spring = importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
        wp.init()
        with wp.ScopedDevice("cuda:0"):
            gm = mw.put_model(model)
            gd = mw.put_data(model, data, nworld=count * branch_count, nconmax=16, njmax=128)
            gd.qpos.assign(initial.astype(np.float32))
            gd.qvel.assign(np.zeros((len(initial), model.nv), dtype=np.float32))
            q = wp.to_torch(gd.qpos)
            ctrl = wp.to_torch(gd.ctrl)
            external = wp.to_torch(gd.qfrc_applied)
            lookup = spring.GasSpringLookup(model, "cuda:0", prefix="")
            tensors = [(torch.tensor(bundle["sides"][s]["length_m"], dtype=torch.float32, device="cuda:0"),
                        torch.tensor(bundle["sides"][s]["passive_cad_torque_Nm"], dtype=torch.float32, device="cuda:0"))
                       for s in ("left", "right")]
            drive = torch.tensor(drive_source, dtype=torch.float32, device="cuda:0")
            mw.forward(gm, gd)
            with wp.ScopedCapture() as capture:
                mw.step(gm, gd)
            for step in range(steps + 1):
                if step % 10 == 0:
                    snapshot = q.cpu().numpy().copy()
                    if not np.isfinite(snapshot).all():
                        raise ValueError("Release experiment became nonfinite")
                    snapshots.append(snapshot)
                if step == steps:
                    break
                ctrl.zero_()
                external.zero_()
                ctrl[:, motors] = drive[step]
                length = lookup.geometry(q[:, lookup.knee_addresses])[0]
                external[:, active_v] = interpolated_load(length, tensors)
                wp.capture_launch(capture.graph)
        snapshots = np.array(snapshots).reshape(frames, count, branch_count, model.nq)
        results = []
        for i, case in enumerate(cases):
            poses = snapshots[:, i]
            observed = measure(model, references[i])
            simulated = measure(model, poses.reshape(-1, model.nq)).reshape(frames, branch_count, 2, 2)
            np.testing.assert_allclose(poses[0], np.tile(references[i, 0], (branch_count, 1)), atol=1e-7)
            drift = simulated - simulated[0:1]
            drift[..., 1] = (drift[..., 1] + np.pi) % (2*np.pi) - np.pi
            real_drift = observed - observed[0]
            real_drift[..., 1] = (real_drift[..., 1] + np.pi) % (2*np.pi) - np.pi
            difference = simulated - observed[:, None]
            difference[..., 1] = (difference[..., 1] + np.pi) % (2*np.pi) - np.pi
            item = dict(**case,
                        model_max_length_drift_mm=(np.max(abs(drift[..., 0]), axis=0)*1000).tolist(),
                        model_end_length_drift_mm=(drift[-1, ..., 0]*1000).tolist(),
                        model_max_swing_drift_deg=np.rad2deg(np.max(abs(drift[..., 1]), axis=0)).tolist(),
                        log_max_length_drift_mm=(np.max(abs(real_drift[..., 0]), axis=0)*1000).tolist(),
                        log_max_swing_drift_deg=np.rad2deg(np.max(abs(real_drift[..., 1]), axis=0)).tolist(),
                        length_tracking_rmse_mm=(np.sqrt(np.mean(difference[..., 0]**2, axis=0))*1000).tolist())
            results.append(item)
            np.savez_compressed(folder / f"target_{case['target_mm']}mm.npz", elapsed_s=np.arange(frames)*frame_dt,
                                poses=poses, reference_qpos=references[i], model_measurements=simulated,
                                log_measurements=observed, drive_time_s=np.arange(steps)*dt,
                                drive_cad_Nm=drive_source[:, i*branch_count:(i+1)*branch_count])
        result = dict(setting=setting, duration_s=args.seconds, branches=list(BRANCHES), cases=results,
                      physics_dt_s=dt, initial_velocity="all model joints zero", initialization_only=True,
                      fixed_chassis=True, closed_chain_constraints_retained=True,
                      motor_channel_capacity_Nm=capacity.tolist(), holding_input_clipped=False,
                      knee_ranges_rad=model.jnt_range[knees].tolist(), physics_ticks=steps,
                      gpu_worlds=count*branch_count, optimizer_updates=0,
                      source_lookup_sha256=hashlib.sha256(args.lookup.read_bytes()).hexdigest())
        (folder / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
        summaries[setting] = result
        print(setting, next(r for r in results if r["target_mm"] == 220), flush=True)
    (args.output / "comparison.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False)+"\n")
    render_reports(args, bundle, baseline)


def render_reports(args, bundle=None, baseline=None):
    results = json.loads((args.output / "comparison.json").read_text())
    if bundle is None:
        bundle = json.loads(args.lookup.read_text())
        baseline = Path(bundle["baseline"])
    plt.rcParams.update({"font.family":"Noto Sans CJK SC", "font.size":11, "axes.unicode_minus":False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    folder = args.output / "current_knee_limits"
    with np.load(folder / "target_220mm.npz") as saved:
        trace = {k:saved[k].copy() for k in saved.files}
    for side in range(2):
        axes[0,side].plot(trace["elapsed_s"],trace["log_measurements"][:,side,0]*1000,label="实机日志",color="#2875bc")
        axes[1,side].plot(trace["elapsed_s"],np.rad2deg(trace["log_measurements"][:,side,1]),label="实机日志",color="#2875bc")
        for branch,color in enumerate(("#df8227","#50a06c","#9d6cca")):
            label = ("恒定实机保持矩", "逐帧实测力矩", "模型平衡矩诊断")[branch]
            axes[0,side].plot(trace["elapsed_s"],trace["model_measurements"][:,branch,side,0]*1000,label=label,color=color)
            axes[1,side].plot(trace["elapsed_s"],np.rad2deg(trace["model_measurements"][:,branch,side,1]),label=label,color=color)
        axes[0,side].set(title="左腿" if side==0 else "右腿",ylabel="实际腿长 / mm")
        axes[1,side].set(ylabel="摆角 / °",xlabel="释放后的时间 / s")
    for axis in axes.flat:
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle("22 cm保持姿态释放 · 关节仅在起点初始化",fontsize=15)
    fig.tight_layout()
    fig.savefig(args.output / "release_220mm.png",dpi=180)
    plt.close(fig)
    display=mujoco.MjModel.from_binary_path(str(baseline/"fixtures/display.mjb"))
    for setting, report in results.items():
        viewer=args.output/("viewer_"+setting)
        viewer.mkdir(exist_ok=True)
        fixed=mujoco.MjModel.from_binary_path(str(args.output/setting/"fixed.mjb"))
        labels=[]
        for case in report["cases"]:
            target=case["target_mm"]
            output=viewer/f"target_{target}mm"
            output.mkdir(exist_ok=True)
            if not (output/"display.mjb").exists():
                os.link(baseline/"fixtures/display.mjb",output/"display.mjb")
            with np.load(args.output/setting/f"target_{target}mm.npz") as saved:
                saved={k:saved[k].copy() for k in saved.files}
            time_s=saved["elapsed_s"]
            poses=saved["poses"]
            values={}
            for branch,key in enumerate(("qpos","qpos_sequence","qpos_balance")):
                combined=np.zeros((len(time_s),display.nq))
                for tag,source in (("log",saved["reference_qpos"]),("fit",poses[:,branch])):
                    for j in range(fixed.njnt):
                        name=fixed.joint(j).name
                        combined[:,display.joint(tag+"/"+name).qposadr[0]]=source[:,fixed.joint(j).qposadr[0]]
                values[key]=combined
            values.update(time_s=time_s,log_length_m=saved["log_measurements"][:,:,0],
                          fit_length_m=saved["model_measurements"][:,0,:,0],
                          sequence_length_m=saved["model_measurements"][:,1,:,0],
                          balance_length_m=saved["model_measurements"][:,2,:,0],
                          log_swing_rad=saved["log_measurements"][:,:,1],
                          fit_swing_rad=saved["model_measurements"][:,0,:,1],
                          sequence_swing_rad=saved["model_measurements"][:,1,:,1],
                          balance_swing_rad=saved["model_measurements"][:,2,:,1],
                          log_phase=np.full(len(time_s),3),log_limit_violations=np.zeros(len(time_s)))
            if setting=="current_knee_limits" and case["original_initial_knee_conflicts"]:
                values["log_limit_violations"][:]=len(case["original_initial_knee_conflicts"])
            np.savez_compressed(output/"replay.npz",**values)
            item=dict(target_mm=target,clipped_motor_torque_steps=0,
                      viewer_title="实机保持力矩驱动 · 关节释放试验",
                      time_axis_label="释放后时间 / 秒",
                      context_description=f"保持段原日志{case['log_window_s'][0]:.2f}～{case['log_window_s'][1]:.2f}s。模型初速度为0，关节仅初始化一次，输入通道完整施加保持力矩。",
                      replay_variants=[dict(label=BRANCHES[i],qpos=key,length=length,angle=angle) for i,(key,length,angle) in enumerate(
                          (("qpos","fit_length_m","fit_swing_rad"),("qpos_sequence","sequence_length_m","sequence_swing_rad"),
                           ("qpos_balance","balance_length_m","balance_swing_rad")))])
            (output/"report.json").write_text(json.dumps(item,indent=2,ensure_ascii=False)+"\n")
            labels.append(dict(target_mm=target,folder=output.name,source_window_s=[0.,report["duration_s"]],saved_window_s=[0.,report["duration_s"]]))
        (viewer/"playlist.json").write_text(json.dumps(dict(complete=True,expected_trials=20,source_csv_count=40,
                                                           initial_target_mm=220,cases=labels),indent=2)+"\n")


def video(args):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    root=args.output/"viewer_current_knee_limits"/"target_220mm"
    with np.load(root/"replay.npz") as saved:trace={k:saved[k].copy() for k in saved.files}
    model=mujoco.MjModel.from_binary_path(str(root/"display.mjb"))
    disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth,model.vis.global_.offheight=1200,640
    model.vis.headlight.ambient[:]=[.25,.25,.25]
    model.vis.headlight.diffuse[:]=[.6,.6,.6]
    data=mujoco.MjData(model)
    camera=mujoco.MjvCamera()
    camera.distance,camera.elevation,camera.azimuth=2.,-10.,65.
    camera.lookat[:]=[0.,0.,.65]
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    font=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",19)
    output=args.output/"release_220mm.mp4"
    with mujoco.Renderer(model,width=1200,height=640) as renderer,imageio.get_writer(output,fps=50,codec="libx264",quality=8) as writer:
        for i,pose in enumerate(trace["qpos"]):
            data.qpos[:]=pose;mujoco.mj_forward(model,data)
            renderer.update_scene(data,camera=camera,scene_option=option)
            image=Image.fromarray(renderer.render().copy());draw=ImageDraw.Draw(image)
            draw.rectangle((0,0,1200,75),fill="#18212b")
            draw.text((15,5),"实机日志重建姿态",font=font,fill="#79b9ff")
            draw.text((610,5),"恒定实机保持力矩 · 关节自由响应",font=font,fill="#ffbd7a")
            draw.text((15,39),f"22cm · 释放后 {trace['time_s'][i]:.2f}s · 初速度0 · 原日志8.48～13.48s · 正常速度1×",font=font,fill="white")
            draw.rectangle((0,552,1200,640),fill="#18212b")
            for column,(key,angle_key) in enumerate((("log_length_m","log_swing_rad"),("fit_length_m","fit_swing_rad"))):
                length=trace[key][i]*1000;angle=np.rad2deg(trace[angle_key][i])
                draw.text((15+600*column,563),f"左右腿长 {length[0]:.1f} / {length[1]:.1f} mm",font=font,fill="white")
                draw.text((15+600*column,597),f"左右摆角 {angle[0]:.2f} / {angle[1]:.2f} °",font=font,fill="white")
            writer.append_data(np.asarray(image))
            if i==100:image.save(args.output/"release_preview.png")
    with imageio.get_reader(output) as reader:
        metadata=reader.get_meta_data();count=sum(1 for _ in reader)
    assert count==len(trace["time_s"])
    (args.output/"video-check.json").write_text(json.dumps(dict(frames=count,fps=50,duration_s=metadata["duration"],full_decode_passed=True,
                                                              sha256=hashlib.sha256(output.read_bytes()).hexdigest()),indent=2)+"\n")
    print(output)


def initial_check(args):
    import warp as wp
    import mujoco_warp as mw
    bundle=json.loads(args.lookup.read_text())
    model=mujoco.MjModel.from_binary_path(str(args.output/"current_knee_limits/fixed.mjb"))
    with np.load(args.output/"current_knee_limits/target_220mm.npz") as saved:
        pose=saved["reference_qpos"][0].copy()
        drive=saved["drive_cad_Nm"][0].copy()
    motors=[model.actuator(n+"_motor").id for n in JOINTS]
    active_v=[int(model.joint(n).dofadr[0]) for n in JOINTS]
    knee_v=[int(model.joint(n).dofadr[0]) for n in ("lf1","rf1")]
    data=mujoco.MjData(model)
    wp.init()
    with wp.ScopedDevice("cuda:0"):
        gm=mw.put_model(model)
        gd=mw.put_data(model,data,nworld=3,nconmax=16,njmax=128)
        gd.qpos.assign(np.tile(pose,(3,1)).astype(np.float32))
        gd.qvel.assign(np.zeros((3,model.nv),dtype=np.float32))
        q=wp.to_torch(gd.qpos)
        ctrl=wp.to_torch(gd.ctrl)
        external=wp.to_torch(gd.qfrc_applied)
        lookup=importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring").GasSpringLookup(model,"cuda:0",prefix="")
        tensors=[(torch.tensor(bundle["sides"][s]["length_m"],dtype=torch.float32,device="cuda:0"),
                  torch.tensor(bundle["sides"][s]["passive_cad_torque_Nm"],dtype=torch.float32,device="cuda:0")) for s in ("left","right")]
        ctrl.zero_();external.zero_()
        ctrl[:,motors]=torch.tensor(drive,dtype=torch.float32,device="cuda:0")
        length,derivative,_=lookup.geometry(q[:,lookup.knee_addresses])
        external[:,active_v]=interpolated_load(length,tensors)
        mw.forward(gm,gd)
        acceleration=wp.to_torch(gd.qacc).cpu().numpy()
        length_acceleration=derivative.cpu().numpy()*np.array([1.,-1.])*acceleration[:,knee_v]
        native_accelerations=[]
        loads=external.cpu().numpy()
        for branch in range(3):
            native=mujoco.MjData(model)
            native.qpos[:]=pose
            native.ctrl[motors]=drive[branch]
            native.qfrc_applied[:]=loads[branch]
            mujoco.mj_forward(model,native)
            native_accelerations.append(native.qacc.copy())
        native_accelerations=np.array(native_accelerations)
        native_length_acceleration=derivative.cpu().numpy()*np.array([1.,-1.])*native_accelerations[:,knee_v]
        result=dict(scope="initial acceleration under the three holding inputs, before integration",
                    branches=list(BRANCHES),initial_length_acceleration_m_s2=length_acceleration.tolist(),
                    native_forward_only_length_acceleration_m_s2=native_length_acceleration.tolist(),
                    active_joint_acceleration_rad_s2=acceleration[:,active_v].tolist(),physics_steps=0)
    (args.output/"initial-check.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(result,indent=2,ensure_ascii=False))


def verify(args):
    reports=json.loads((args.output/"comparison.json").read_text())
    maximum_gap={}
    for setting,report in reports.items():
        model=mujoco.MjModel.from_binary_path(str(args.output/setting/"fixed.mjb"))
        data=mujoco.MjData(model)
        assert model.neq==6
        assert all(not model.joint(n).limited for n in JOINTS)
        motors=[model.actuator(n+"_motor").id for n in JOINTS]
        gaps=np.zeros(3)
        for case in report["cases"]:
            with np.load(args.output/setting/f"target_{case['target_mm']}mm.npz") as source:
                assert all(np.isfinite(source[k]).all() for k in source.files)
                for branch in range(3):
                    np.testing.assert_allclose(source["poses"][0,branch],source["reference_qpos"][0],atol=1e-7)
                drive=source["drive_cad_Nm"]
                np.testing.assert_allclose(drive[:,0],np.tile(case["constant_measured_cad_torque_Nm"],(len(drive),1)),atol=1e-10)
                np.testing.assert_allclose(drive[:,2],np.tile(case["model_balance_cad_torque_Nm"],(len(drive),1)),atol=1e-10)
                assert np.all(drive>=model.actuator_ctrlrange[motors,0]) and np.all(drive<=model.actuator_ctrlrange[motors,1])
                for pair in source["poses"]:
                    for branch,pose in enumerate(pair):
                        data.qpos[:]=pose
                        mujoco.mj_kinematics(model,data)
                        for side in ("left","right"):
                            for a,b in (("rear_pin1","front_pin1"),("rear_pin2","front_pin2"),("spring_tip","gas_spring_lower")):
                                gaps[branch]=max(gaps[branch],np.linalg.norm(data.site(side+"_"+a).xpos-data.site(side+"_"+b).xpos))
        maximum_gap[setting]=(gaps*1000).tolist()
    result=dict(passed=True,scope="release-experiment input/state integrity, not a drift acceptance result",
                conditions=2,holding_points_per_condition=20,input_modes=3,
                constant_torque_verified=True,initial_poses_equal=True,holding_inputs_within_channel_capacity=True,
                physical_hip_joints_free=True,closed_chain_equalities=6,
                sampled_max_closed_loop_gap_mm=maximum_gap,optimizer_updates=0)
    (args.output/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("run","report","video","initial-check","verify"))
    parser.add_argument("--lookup",type=Path,required=True)
    parser.add_argument("--static",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seconds",type=float,default=5.)
    args=parser.parse_args()
    {"run":run,"report":render_reports,"video":video,"initial-check":initial_check,"verify":verify}[args.mode](args)


if __name__=="__main__":main()
