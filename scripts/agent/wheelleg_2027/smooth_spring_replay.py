"""Smooth measured holding-torque lookup and paired, force-driven GPU replays."""
import argparse
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.interpolate import make_smoothing_spline
import torch

from scripts.agent.wheelleg_2027.analyze_spring_handoff import analyze
from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_spring_log import transmission

MOTORS = ("lf", "lr", "rf", "rr")
JOINTS = ("lf0", "lf00", "rf0", "rf00")


def smooth_fit(x, y):
    """Choose the smoothest cubic curve within one SE of best trial-held-out loss."""
    lo, span = float(x.min()), float(np.ptp(x))
    normalized = (x - lo) / span
    lambdas = np.logspace(-4, 0, 13)
    losses = []
    for strength in lambdas:
        errors = []
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            prediction = [make_smoothing_spline(normalized[keep], y[keep, j], lam=strength)(normalized[i])
                          for j in range(y.shape[1])]
            errors.append(float(np.mean((prediction - y[i]) ** 2)))
        losses.append(errors)
    losses = np.array(losses)
    means = losses.mean(axis=1)
    best = int(means.argmin())
    threshold = means[best] + losses[best].std(ddof=1) / np.sqrt(len(x))
    chosen = int(np.flatnonzero(means <= threshold)[-1])
    splines = [make_smoothing_spline(normalized, y[:, j], lam=lambdas[chosen]) for j in range(y.shape[1])]
    return splines, dict(length_origin_m=lo, length_span_m=span, smoothing_lambda=float(lambdas[chosen]),
                         held_out_torque_rmse_Nm=float(np.sqrt(means[chosen])),
                         choice="smoothest lambda within one standard error of minimum held-out MSE")


def fit(args):
    args.output.mkdir(parents=True, exist_ok=False)
    statistics = json.loads(args.statistics.read_text())
    playlist = json.loads((args.baseline / "playlist.json").read_text())
    model = mujoco.MjModel.from_binary_path(str(args.baseline / "fixtures/fixed.mjb"))
    native = mujoco.MjData(model)
    rows = {"left": [], "right": []}
    cache, cases = {}, []
    with zipfile.ZipFile(statistics["archive"]) as archive:
        root = next(n.rsplit("/", 1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        for case_index, case in enumerate(playlist["cases"]):
            pair = []
            for side in ("left", "right"):
                point = next(p for p in statistics["points"] if p["side"] == side
                             and round(p["target_m"]*1000) == case["target_mm"])
                raw = archive.read(root + "/" + point["source_csv"])
                if hashlib.sha256(raw).hexdigest() != point["source_sha256"]:
                    raise ValueError("Original CSV identity mismatch")
                pair.append(np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")), delimiter=",", names=True))
            left, right = pair
            for name in left.dtype.names[:40]:
                if not np.array_equal(left[name], right[name]):
                    raise ValueError("Paired motor channels differ")
            for side, data in zip(("left", "right"), pair):
                hold_end = data["elapsed_ms"][(data["strategy"] == 5) & (data["phase"] == 3)].max()
                keep = np.zeros(len(data), dtype=bool)
                for offset in (6003, 4002, 2001, 0):
                    _, mask = analyze(data, side, case["target_mm"]/1000, .05, hold_end-offset)
                    keep |= mask
                keep &= abs(data[side+"_error_mm"]) <= .5
                if keep.sum() < 100:
                    raise ValueError("Insufficient settled holding samples")
                front, rear = ("lf", "lr") if side == "left" else ("rf", "rr")
                torque = np.column_stack([data[m+"_feedback_torque_Nm"][keep] for m in (front, rear)])
                rows[side].append(dict(target_mm=case["target_mm"], samples=int(keep.sum()),
                                       length_m=float(np.median(data[side+"_length_m"][keep])),
                                       phi_rad=float(np.median(data[side+"_swing_rad"][keep])),
                                       torque_Nm=np.median(torque, axis=0).tolist(),
                                       torque_p05_Nm=np.quantile(torque,.05,axis=0).tolist(),
                                       torque_p95_Nm=np.quantile(torque,.95,axis=0).tolist()))
            with np.load(args.baseline / case["folder"] / "replay.npz") as saved:
                reference = {k:saved[k].copy() for k in ("log_qpos", "time_s", "log_length_m", "log_phase", "input_time_s", "mapped_feedback_torque_Nm")}
            t = left["elapsed_ms"] / 1000
            input_time = reference["input_time_s"]
            ids = np.searchsorted(t, input_time, side="right")-1
            feedback = np.column_stack([left[m+"_feedback_torque_Nm"][ids] for m in MOTORS])
            valid = (left["valid_mask"][ids].astype(int) & 15) == 15
            for motor in MOTORS:
                age = left[motor+"_feedback_age_us"][ids] + (input_time-t[ids])*1e6
                valid &= (age >= 0) & (age <= 5000)
            if not valid[0]: feedback[0] = 0.
            for i in range(1,len(feedback)):
                if not valid[i]: feedback[i] = feedback[i-1]
            frame_ids = np.searchsorted(t, reference["time_s"], side="right")-1
            maps = []
            for pose, row_id in zip(reference["log_qpos"], frame_ids):
                native.qpos[:] = pose
                mujoco.mj_kinematics(model,native)
                mujoco.mj_comPos(model,native)
                maps.append([transmission(model,native,side,np.array([left[a+"_angle_rad"][row_id],left[b+"_angle_rad"][row_id]]))
                             for side,a,b in (("left","lf","lr"),("right","rf","rr"))])
            maps = np.array(maps)
            expanded = np.empty((len(input_time),2,2,2))
            for s in range(2):
                for i in range(2):
                    for j in range(2):
                        expanded[:,s,i,j] = np.interp(input_time, reference["time_s"], maps[:,s,i,j])
            mapped = np.einsum("tsij,tsj->tsi",expanded,feedback.reshape(-1,2,2)).reshape(-1,4)
            np.testing.assert_allclose(np.clip(mapped,-40,40),reference["mapped_feedback_torque_Nm"],atol=1e-5)
            reference["unclipped_torque_Nm"] = mapped
            for key,value in reference.items():cache[f"c{case_index}_{key}"] = value
            cases.append(dict(**case, input_steps=len(input_time), stale_steps=int((~valid).sum())))
            print(f"Prepared measured torque inputs {case_index+1}/20",flush=True)
    solver = StaticGeometry()
    tables = {}
    plt.rcParams.update({"font.family":"Noto Sans CJK SC", "font.size":10, "axes.unicode_minus":False})
    fig, axes = plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for index,side in enumerate(("left","right")):
        points = sorted(rows[side],key=lambda p:p["length_m"])
        x = np.array([p["length_m"] for p in points])
        y = np.array([p["torque_Nm"] for p in points])
        splines, choice = smooth_fit(x,y)
        grid = np.linspace(x.min(),x.max(),201)
        u = (grid-choice["length_origin_m"])/choice["length_span_m"]
        measured_smooth = np.column_stack([s(u) for s in splines])
        phi_spline = make_smoothing_spline((x-x.min())/np.ptp(x),[p["phi_rad"] for p in points],lam=choice["smoothing_lambda"])
        passive, gravity_values = [], []
        for length,phi,torque in zip(grid,phi_spline(u),measured_smooth):
            angles = angles_at(length,float(phi))
            pose = solver.solve(side,angles)
            transform = transmission(solver.model,solver.data,side,angles)
            _,gravity = solver.derivatives(side,angles,pose,1e-5)
            cad_gravity = gravity[1] * (1 if side=="left" else -1)
            passive.append(cad_gravity-transform@torque)
            gravity_values.append(cad_gravity)
        fitted_nodes = np.column_stack([s((x-x.min())/np.ptp(x)) for s in splines])
        tables[side] = dict(choice=choice, points=points, length_m=grid.tolist(),
                            feedback_torque_Nm=measured_smooth.tolist(),
                            passive_cad_torque_Nm=np.asarray(passive).tolist(),
                            reference_gravity_torque_Nm=np.asarray(gravity_values).tolist(),
                            node_torque_rmse_Nm=float(np.sqrt(np.mean((fitted_nodes-y)**2))))
        for joint,color,name in ((0,"#2875bc","前髋"),(1,"#df8227","后髋")):
            axes[index].scatter(x*100,y[:,joint],s=20,color=color,label=name+"原日志中位数")
            axes[index].plot(grid*100,measured_smooth[:,joint],color=color,label=name+"平滑曲线")
        axes[index].set(title="左腿" if side=="left" else "右腿",xlabel="实际腿长 / cm",ylabel="反馈力矩 / N·m")
        axes[index].grid(alpha=.2);axes[index].legend(fontsize=8)
    fig.suptitle("按原日志腿长与反馈力矩生成的平滑查表",fontsize=14)
    fig.tight_layout()
    fig.savefig(args.output/"smooth_torque.png",dpi=170)
    plt.close(fig)
    np.savez_compressed(args.output/"inputs.npz",**cache)
    result = dict(profile="smooth-holding-joint-load-v1",sides=tables,cases=cases,
                  baseline=str(args.baseline.resolve()),source_archive_sha256=statistics["archive_sha256"],
                  selection="healthy samples in final 8s of phase3, |length error|<=0.5mm, speed<=0.05rad/s; per-trial medians",
                  smoothing="natural cubic smoothing spline, trial-held-out selection with one-standard-error rule; 201 lookup nodes per side",
                  load_definition="CAD gravity holding torque minus work-mapped smoothed measured holding torque; original slider thrust replaced by this joint load",
                  assumptions=["fixed level chassis and current CAD mass/COM", "length-only passive load, evaluated at smoothed reference swing angles",
                               "friction and feedback bias absorbed into static equivalent load; no added damping or state feedback"])
    (args.output/"lookup.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")


def interpolated_load(length, tensors):
    values = []
    for side,(grid,load) in enumerate(tensors):
        x = length[:,side].contiguous().clamp(grid[0],grid[-1])
        high = torch.searchsorted(grid,x).clamp(1,len(grid)-1)
        low = high-1
        fraction = ((x-grid[low])/(grid[high]-grid[low]))[:,None]
        values.append(torch.lerp(load[low],load[high],fraction))
    return torch.cat(values,dim=-1)


def replay(args):
    import warp as wp
    import mujoco_warp as mw
    bundle = json.loads((args.output/"lookup.json").read_text())
    baseline = Path(bundle["baseline"])
    cases = bundle["cases"]
    with np.load(args.output/"inputs.npz") as saved:cache={k:saved[k].copy() for k in saved.files}
    base_model = mujoco.MjModel.from_binary_path(str(baseline/"fixtures/fixed.mjb"))
    count = len(cases)
    steps = max(c["input_steps"] for c in cases)
    active_v = [int(base_model.joint(n).dofadr[0]) for n in JOINTS]
    motors = [base_model.actuator(n+"_motor").id for n in JOINTS]
    springs = [base_model.actuator(s+"_gas_spring_motor").id for s in ("left","right")]
    knees = [base_model.joint(n).id for n in ("lf1","rf1")]
    knee_q = base_model.jnt_qposadr[knees]
    initial_q,initial_v,torques=[],[],[]
    endpoints=set(range(0,steps+1,10))
    for i,case in enumerate(cases):
        real=cache[f"c{i}_log_qpos"]
        initial_q.append(real[0]);velocity=np.zeros(base_model.nv)
        mujoco.mj_differentiatePos(base_model,velocity,.02,real[0],real[1])
        initial_v.append(velocity)
        torque=cache[f"c{i}_unclipped_torque_Nm"]
        torques.append(np.pad(torque,((0,steps-len(torque)),(0,0)),mode="edge"))
        endpoints.add(case["input_steps"])
    torque_source=np.stack(torques,axis=1)
    initial_q=np.tile(initial_q,(2,1));initial_v=np.tile(initial_v,(2,1))
    spring=importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
    summaries={}
    for setting in ("current_limits","recorded_range"):
        folder=args.output/setting;folder.mkdir(exist_ok=False)
        model=mujoco.MjModel.from_binary_path(str(baseline/"fixtures/fixed.mjb"))
        source_torque=torque_source.copy()
        if setting=="recorded_range":
            observed=np.concatenate([cache[f"c{i}_log_qpos"][:,knee_q] for i in range(count)])
            model.jnt_range[knees,0]=observed.min(axis=0)-.002
            model.jnt_range[knees,1]=observed.max(axis=0)+.002
            capacity=np.maximum(np.max(abs(source_torque),axis=(0,1))+1.,40.)
            model.actuator_ctrlrange[motors]=np.column_stack([-capacity,capacity])
            model.actuator_forcerange[motors]=np.column_stack([-capacity,capacity])
        else:
            source_torque=np.clip(source_torque,-40,40)
        mujoco.mj_saveModel(model,str(folder/"fixed.mjb"))
        data=mujoco.MjData(model)
        wp.init();started=time.monotonic()
        snapshots={}
        with wp.ScopedDevice("cuda:0"):
            gm=mw.put_model(model)
            gd=mw.put_data(model,data,nworld=2*count,nconmax=16,njmax=128)
            gd.qpos.assign(initial_q.astype(np.float32));gd.qvel.assign(initial_v.astype(np.float32))
            q=wp.to_torch(gd.qpos);ctrl=wp.to_torch(gd.ctrl);applied=wp.to_torch(gd.qfrc_applied)
            lookup=spring.GasSpringLookup(model,"cuda:0",prefix="")
            tensors=[(torch.tensor(bundle["sides"][s]["length_m"],device="cuda:0",dtype=torch.float32),
                      torch.tensor(bundle["sides"][s]["passive_cad_torque_Nm"],device="cuda:0",dtype=torch.float32)) for s in ("left","right")]
            drive=torch.tensor(np.tile(source_torque,(1,2,1)),device="cuda:0",dtype=torch.float32)
            mw.forward(gm,gd)
            with wp.ScopedCapture() as capture:mw.step(gm,gd)
            for step in range(steps+1):
                if step in endpoints:
                    value=q.cpu().numpy().copy()
                    if not np.isfinite(value).all():raise ValueError("Replay became nonfinite")
                    snapshots[step]=value
                if step==steps:break
                ctrl.zero_();applied.zero_()
                ctrl[:,motors]=drive[step]
                # Old radial lookup and new joint load run as paired worlds.
                ctrl[:count,springs]=lookup.force(q[:count,lookup.knee_addresses])
                length=lookup.geometry(q[count:,lookup.knee_addresses])[0]
                applied[count:,active_v]=interpolated_load(length,tensors)
                wp.capture_launch(capture.graph)
                if step%5000==0:print(f"{setting}: {step}/{steps} physical ticks",flush=True)
        all_results=[]
        for i,case in enumerate(cases):
            reference=cache[f"c{i}_log_qpos"]
            time_s=cache[f"c{i}_time_s"]
            ids=np.rint(time_s/.002).astype(int)
            ids[-1]=case["input_steps"]
            poses=np.array([snapshots[int(k)][[i,i+count]] for k in ids])
            np.testing.assert_allclose(poses[0,0],reference[0],atol=1e-7)
            np.testing.assert_allclose(poses[0,1],reference[0],atol=1e-7)
            lengths=np.zeros((len(poses),2,2));phis=np.zeros_like(lengths)
            for frame,pair in enumerate(poses):
                for branch,pose in enumerate(pair):
                    data.qpos[:]=pose;mujoco.mj_kinematics(model,data)
                    for s,prefix in enumerate(("lf","rf")):
                        delta=data.body(prefix+"wheel").xpos-data.body(prefix+"0").xpos
                        lengths[frame,branch,s]=np.linalg.norm(delta[[0,2]])
                        phis[frame,branch,s]=np.arctan2(delta[0],-delta[2])
            real_length=cache[f"c{i}_log_length_m"]
            error=(lengths-real_length[:,None,:])*1000
            hold=cache[f"c{i}_log_phase"]==3
            item=dict(target_mm=case["target_mm"],
                      full_length_rmse_mm=np.sqrt(np.mean(error**2,axis=0)).tolist(),
                      hold_length_rmse_mm=np.sqrt(np.mean(error[hold]**2,axis=0)).tolist(),
                      max_length_error_mm=np.max(abs(error),axis=0).tolist())
            all_results.append(item)
            np.savez_compressed(folder/f"target_{case['target_mm']}mm.npz",time_s=time_s,poses=poses,
                                reference_qpos=reference,log_length_m=real_length,length_m=lengths,
                                swing_rad=phis,phase=cache[f"c{i}_log_phase"])
        result=dict(setting=setting,branches=["previous_radial_lookup","smooth_joint_lookup"],
                    cases=all_results,physical_ticks=steps,worlds=2*count,optimizer_updates=0,
                    knee_ranges_rad=model.jnt_range[knees].tolist(),
                    actuator_ranges_Nm=model.actuator_ctrlrange[motors].tolist(),
                    compute_s=time.monotonic()-started,
                    scope="paired open-loop measured-torque replay; recorded_range is a diagnostic bounds control")
        (folder/"report.json").write_text(json.dumps(result,indent=2)+"\n")
        summaries[setting]=result
    (args.output/"comparison.json").write_text(json.dumps(summaries,indent=2)+"\n")


def report(args):
    bundle=json.loads((args.output/"lookup.json").read_text())
    comparison=json.loads((args.output/"comparison.json").read_text())
    baseline=Path(bundle["baseline"])
    with np.load(args.output/"inputs.npz") as saved:cache={k:saved[k].copy() for k in saved.files}
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True)
    summary={}
    for setting,result in comparison.items():
        model=mujoco.MjModel.from_binary_path(str(args.output/setting/"fixed.mjb"))
        data=mujoco.MjData(model)
        for i,case in enumerate(result["cases"]):
            with np.load(args.output/setting/f"target_{case['target_mm']}mm.npz") as saved:
                trace={k:saved[k].copy() for k in saved.files}
            phi=[]
            for pose in trace["reference_qpos"]:
                data.qpos[:]=pose;mujoco.mj_kinematics(model,data)
                phi.append([float(np.arctan2((data.body(p+"wheel").xpos-data.body(p+"0").xpos)[0],
                                            -(data.body(p+"wheel").xpos-data.body(p+"0").xpos)[2])) for p in ("lf","rf")])
            phi=np.array(phi)
            angle_error=(trace["swing_rad"]-phi[:,None,:]+np.pi)%(2*np.pi)-np.pi
            case["swing_rmse_deg"]=np.rad2deg(np.sqrt(np.mean(angle_error**2,axis=0))).tolist()
        value=np.array([c["full_length_rmse_mm"] for c in result["cases"]])
        hold=np.array([c["hold_length_rmse_mm"] for c in result["cases"]])
        angles=np.array([c["swing_rmse_deg"] for c in result["cases"]])
        per_case=np.sqrt(np.mean(value**2,axis=2))
        summary[setting]=dict(full_length_rmse_mm=np.sqrt(np.mean(value**2,axis=(0,2))).tolist(),
                              hold_length_rmse_mm=np.sqrt(np.mean(hold**2,axis=(0,2))).tolist(),
                              swing_rmse_deg=np.sqrt(np.mean(angles**2,axis=(0,2))).tolist(),
                              improved_trials=int(np.sum(per_case[:,1]<per_case[:,0])),
                              trial_weighting="equal weights per trial and leg; per-trial RMS computed over full original window")
        title="当前训练限位/限矩" if setting=="current_limits" else "日志覆盖范围诊断对照"
        axis=axes[0] if setting=="current_limits" else axes[1]
        targets=np.array([c["target_mm"] for c in result["cases"]])/10
        axis.plot(targets,per_case[:,0],"o-",label="此前原表",color="#64748b")
        axis.plot(targets,per_case[:,1],"o-",label="平滑新表",color="#df8227")
        axis.set(title=title,ylabel="完整回放腿长RMSE / mm")
        axis.legend();axis.grid(alpha=.2)
        (args.output/setting/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    axes[1].set_xlabel("试次目标腿长 / cm")
    fig.tight_layout();fig.savefig(args.output/"replay_error.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for row,setting in enumerate(("current_limits","recorded_range")):
        with np.load(args.output/setting/"target_220mm.npz") as saved:trace={k:saved[k].copy() for k in saved.files}
        for side in range(2):
            axes[row,side].plot(trace["time_s"],trace["log_length_m"][:,side]*1000,label="原日志",color="#2875bc")
            axes[row,side].plot(trace["time_s"],trace["length_m"][:,0,side]*1000,label="此前原表",color="#64748b",alpha=.8)
            axes[row,side].plot(trace["time_s"],trace["length_m"][:,1,side]*1000,label="平滑新表",color="#df8227")
            axes[row,side].set(title=("左腿" if side==0 else "右腿")+" · "+("当前范围" if row==0 else "日志范围诊断"),ylabel="腿长 / mm")
            axes[row,side].grid(alpha=.2);axes[row,side].legend(fontsize=8)
    for axis in axes[1]:axis.set_xlabel("原日志时间 / s")
    fig.suptitle("22 cm全程回放对照",fontsize=14)
    fig.tight_layout();fig.savefig(args.output/"replay_220mm.png",dpi=170);plt.close(fig)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    # Export both conditions to the existing interactive replay entry.
    display=mujoco.MjModel.from_binary_path(str(baseline/"fixtures/display.mjb"))
    for setting in ("current_limits","recorded_range"):
        output=args.output/("viewer_"+setting);output.mkdir(exist_ok=False)
        cases=[]
        fixed=mujoco.MjModel.from_binary_path(str(args.output/setting/"fixed.mjb"))
        for i,case in enumerate(bundle["cases"]):
            folder=output/f"target_{case['target_mm']}mm";folder.mkdir()
            os.link(baseline/"fixtures/display.mjb",folder/"display.mjb")
            os.link(args.output/setting/"fixed.mjb",folder/"fixed.mjb")
            original=json.loads((baseline/case["folder"]/"report.json").read_text())
            with np.load(args.output/setting/f"target_{case['target_mm']}mm.npz") as saved:trace={k:saved[k].copy() for k in saved.files}
            with np.load(baseline/case["folder"]/"replay.npz") as saved:flags=saved["log_limit_violations"].copy()
            combined=[]
            for branch in range(2):
                q=np.zeros((len(trace["time_s"]),display.nq))
                for tag,poses in (("log",trace["reference_qpos"]),("fit",trace["poses"][:,branch])):
                    for j in range(fixed.njnt):
                        name=fixed.joint(j).name
                        q[:,display.joint(tag+"/"+name).qposadr[0]]=poses[:,fixed.joint(j).qposadr[0]]
                combined.append(q)
            if setting=="recorded_range":flags[:]=0
            np.savez_compressed(folder/"replay.npz",time_s=trace["time_s"],qpos=combined[1],qpos_previous=combined[0],
                                log_qpos=trace["reference_qpos"],fit_qpos=trace["poses"][:,1],
                                log_length_m=trace["log_length_m"],fit_length_m=trace["length_m"][:,1],
                                previous_length_m=trace["length_m"][:,0],log_phase=trace["phase"],log_limit_violations=flags)
            original.update(spring=dict(profile=bundle["profile"],table_sha256=hashlib.sha256((args.output/"lookup.json").read_bytes()).hexdigest()),
                            length_rmse_mm=comparison[setting]["cases"][i]["full_length_rmse_mm"][1],
                            context_description=("当前训练限位与40N·m限矩" if setting=="current_limits" else
                                                 "诊断副本按日志覆盖范围设置膝限位和内部力矩容量，实际硬件边界待核对"))
            if setting=="recorded_range":original["clipped_motor_torque_steps"]=0
            (folder/"report.json").write_text(json.dumps(original,indent=2,ensure_ascii=False)+"\n")
            cases.append(dict(target_mm=case["target_mm"],folder=folder.name,source_window_s=case["source_window_s"],saved_window_s=case["saved_window_s"]))
        (output/"playlist.json").write_text(json.dumps(dict(complete=True,expected_trials=20,source_csv_count=40,cases=cases),indent=2)+"\n")


def diagnose(args):
    bundle=json.loads((args.output/"lookup.json").read_text())
    statistics=json.loads(args.statistics.read_text())
    differences={}
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    with zipfile.ZipFile(statistics["archive"]) as archive:
        root=next(n.rsplit("/",1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        for side_index,side in enumerate(("left","right")):
            source=next(p for p in statistics["points"] if p["side"]==side and p["target_m"]==.22)
            raw=archive.read(root+"/"+source["source_csv"])
            assert hashlib.sha256(raw).hexdigest()==source["source_sha256"]
            data=np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")),delimiter=",",names=True)
            front,rear=("lf","lr") if side=="left" else ("rf","rr")
            valid=(data["valid_mask"].astype(int)&(7 if side=="left" else 11))==(7 if side=="left" else 11)
            for motor in (front,rear):
                valid&=(data[motor+"_feedback_age_us"]>=0)&(data[motor+"_feedback_age_us"]<=5000)
            length=data[side+"_length_m"]
            feedback=data[front+"_feedback_torque_Nm"]
            for phase,color,name in ((7,"#2875bc","收腿过渡"),(3,"#3e9e65","目标保持"),(8,"#df8227","返回伸腿")):
                selected=np.flatnonzero(valid&(data["phase"]==phase))[::10]
                axes[side_index].scatter(length[selected]*100,feedback[selected],s=7,alpha=.5,color=color,label=name)
            table=bundle["sides"][side]
            axes[side_index].plot(np.array(table["length_m"])*100,np.array(table["feedback_torque_Nm"])[:,0],color="black",linewidth=1.5,label="本次平滑保持曲线")
            axes[side_index].set(title=("左腿" if side_index==0 else "右腿")+"前髋 · 22cm试次",xlabel="实际腿长 / cm",ylabel="原始反馈力矩 / N·m",xlim=(21,35))
            axes[side_index].grid(alpha=.2);axes[side_index].legend(fontsize=8)
            selected=valid&(data["phase"]==8)&(abs(length-.26)<=.0015)
            returning=float(np.median(feedback[selected]))
            holding=float(np.interp(.26,table["length_m"],np.array(table["feedback_torque_Nm"])[:,0]))
            differences[side]=dict(length_bin_m=[.2585,.2615],return_rows=int(selected.sum()),
                                   return_front_feedback_median_Nm=returning,
                                   smooth_hold_front_feedback_Nm=holding,difference_Nm=holding-returning)
    fig.suptitle("同一腿长在不同运动阶段对应的反馈力矩",fontsize=14)
    fig.tight_layout();fig.savefig(args.output/"direction_difference.png",dpi=170);plt.close(fig)
    # Audit the saved GPU geometries separately from trajectory agreement.
    audits={}
    for setting in ("current_limits","recorded_range"):
        model=mujoco.MjModel.from_binary_path(str(args.output/setting/"fixed.mjb"));data=mujoco.MjData(model)
        gaps=np.zeros(2)
        for case in bundle["cases"]:
            with np.load(args.output/setting/f"target_{case['target_mm']}mm.npz") as saved:
                for pair in saved["poses"]:
                    for branch,pose in enumerate(pair):
                        data.qpos[:]=pose;mujoco.mj_kinematics(model,data)
                        for side in ("left","right"):
                            for a,b in (("rear_pin1","front_pin1"),("rear_pin2","front_pin2"),("spring_tip","gas_spring_lower")):
                                gaps[branch]=max(gaps[branch],np.linalg.norm(data.site(side+"_"+a).xpos-data.site(side+"_"+b).xpos))
        audits[setting]=dict(sampled_max_closed_loop_gap_mm=(gaps*1000).tolist())
    (args.output/"diagnosis.json").write_text(json.dumps(dict(direction_difference=differences,geometry=audits),indent=2)+"\n")
    print(json.dumps(dict(direction_difference=differences,geometry=audits),indent=2))


def render(args):
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw,ImageFont
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    setting="current_limits"
    model=mujoco.MjModel.from_binary_path(str(args.output/setting/"fixed.mjb"))
    disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth,model.vis.global_.offheight=480,400
    data=mujoco.MjData(model)
    camera=mujoco.MjvCamera()
    camera.distance,camera.elevation,camera.azimuth=1.05,-10.,90.
    camera.lookat[:]=[0,0,.65]
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    with np.load(args.output/setting/"target_220mm.npz") as source:trace={k:source[k].copy() for k in source.files}
    font=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",18)
    names=("原日志重建姿态","此前原表自由响应","平滑新表自由响应")
    colors=("#5eafff","#bbc8d5","#ffb15d")
    indices=np.unique(np.r_[np.arange(0,len(trace["time_s"]),2),len(trace["time_s"])-1])
    output=args.output/"comparison_220mm.mp4"
    with mujoco.Renderer(model,width=480,height=400) as renderer,imageio.get_writer(output,fps=25,codec="libx264",quality=8) as writer:
        for index in indices:
            canvas=Image.new("RGB",(1440,480),"#18212b")
            draw=ImageDraw.Draw(canvas)
            draw.text((12,5),f"22cm完整试次 · 日志 {trace['time_s'][index]:.2f}s · 正常速度1× · 当前训练限位/限矩",font=font,fill="white")
            for branch in range(3):
                pose=trace["reference_qpos"][index] if branch==0 else trace["poses"][index,branch-1]
                data.qpos[:]=pose;mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=camera,scene_option=option)
                image=Image.fromarray(renderer.render().copy())
                canvas.paste(image,(480*branch,40))
                draw=ImageDraw.Draw(canvas)
                draw.rectangle((480*branch,40,480*(branch+1),72),fill="#18212b")
                draw.text((480*branch+12,44),names[branch],font=font,fill=colors[branch])
                length=trace["log_length_m"][index] if branch==0 else trace["length_m"][index,branch-1]
                draw.text((480*branch+12,448),f"左右腿长 {length[0]*1000:.1f} / {length[1]*1000:.1f} mm",font=font,fill="white")
            writer.append_data(np.asarray(canvas))
            if index==500:canvas.save(args.output/"comparison_preview.png")
    with imageio.get_reader(output) as reader:
        metadata=reader.get_meta_data();frames=sum(1 for _ in reader)
    assert frames==len(indices)
    (args.output/"video-check.json").write_text(json.dumps(dict(frames=frames,fps=25,duration_s=metadata["duration"],
        source_window_s=trace["time_s"][[0,-1]].tolist(),full_decode_passed=True,
        sha256=hashlib.sha256(output.read_bytes()).hexdigest()),indent=2)+"\n")
    print(output)


def verify(args):
    bundle=json.loads((args.output/"lookup.json").read_text())
    solver=StaticGeometry()
    maximum_residual=0.
    for side in ("left","right"):
        table=bundle["sides"][side]
        grid=np.array(table["length_m"])
        assert len(grid)==201 and np.all(np.diff(grid)>0)
        points=table["points"]
        x=np.array([p["length_m"] for p in points])
        phi=make_smoothing_spline((x-x.min())/np.ptp(x),[p["phi_rad"] for p in points],lam=table["choice"]["smoothing_lambda"])
        for i in range(0,len(grid),20):
            angles=angles_at(grid[i],float(phi((grid[i]-x.min())/np.ptp(x))))
            pose=solver.solve(side,angles)
            transform=transmission(solver.model,solver.data,side,angles)
            _,gravity=solver.derivatives(side,angles,pose,5e-6)
            cad_gravity=gravity[1]*(1 if side=="left" else -1)
            residual=np.array(table["passive_cad_torque_Nm"])[i]+transform@np.array(table["feedback_torque_Nm"])[i]-cad_gravity
            maximum_residual=max(maximum_residual,float(np.max(abs(residual))))
    assert maximum_residual<1e-3,maximum_residual
    counts={}
    table_hash=hashlib.sha256((args.output/"lookup.json").read_bytes()).hexdigest()
    for setting in ("current_limits","recorded_range"):
        frames=0
        fixed_hash=hashlib.sha256((args.output/setting/"fixed.mjb").read_bytes()).hexdigest()
        for case in bundle["cases"]:
            path=args.output/setting/f"target_{case['target_mm']}mm.npz"
            with np.load(path) as saved:
                assert all(np.isfinite(saved[k]).all() for k in saved.files)
                np.testing.assert_allclose(saved["poses"][0,0],saved["reference_qpos"][0],atol=1e-7)
                np.testing.assert_allclose(saved["poses"][0,1],saved["reference_qpos"][0],atol=1e-7)
                frames+=len(saved["time_s"])
            viewer=args.output/("viewer_"+setting)/f"target_{case['target_mm']}mm"/"report.json"
            item=json.loads(viewer.read_text())
            item["source_training_geometry_xml_sha256"]=item.pop("fixed_model_xml_sha256",item.get("source_training_geometry_xml_sha256"))
            item["diagnostic_model_binary_sha256"]=fixed_hash
            item["candidate_lookup_sha256"]=table_hash
            if setting=="recorded_range":
                item["log_pose_limit_violation_frames"]=0
                item["initial_log_pose_limit_violations"]=0
            viewer.write_text(json.dumps(item,indent=2,ensure_ascii=False)+"\n")
        counts[setting]=dict(trials=len(bundle["cases"]),saved_frames_per_branch=frames,model_sha256=fixed_hash)
    result=dict(passed=True,scope="static torque balance, finite GPU recordings and identical initial poses; dynamic agreement evaluated separately",
                maximum_static_balance_residual_Nm=maximum_residual,conditions=counts,
                candidate_table_sha256=table_hash,optimizer_updates=0)
    (args.output/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def plot_fit(args, compare=False):
    bundle=json.loads((args.output/"lookup.json").read_text())
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":12,"axes.unicode_minus":False})
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey="row")
    colors=(("#2563eb","#f59e0b"),("#0891b2","#dc2626"))
    for column,side in enumerate(("left","right")):
        table=bundle["sides"][side]
        length=np.array(table["length_m"])*100
        torque=np.array(table["feedback_torque_Nm"])
        for row,joint in enumerate(("前髋","后髋")):
            axis=axes[row,column]
            axis.plot(length,torque[:,row],color=colors[row][column],linewidth=2.5,label="平滑拟合")
            if compare:
                points=table["points"]
                x=np.array([p["length_m"] for p in points])*100
                median=np.array([p["torque_Nm"][row] for p in points])
                low=np.array([p["torque_p05_Nm"][row] for p in points])
                high=np.array([p["torque_p95_Nm"][row] for p in points])
                axis.errorbar(x,median,yerr=np.stack([median-low,high-median]),fmt="o",color="#475569",
                              markersize=4,capsize=2,linewidth=1,alpha=.85,label="原日志保持段中位数")
                axis.legend(fontsize=9)
            axis.set(title=("左" if column==0 else "右")+joint,xlabel="实际腿长 / cm",ylabel="反馈力矩 / N·m")
            axis.set_xlim((13.8,33.3) if compare else (14,33))
            axis.set_xticks([14,17,20,23,26,29,33])
            axis.grid(alpha=.22)
    fig.suptitle("原日志与平滑拟合对比" if compare else "腿长—反馈力矩平滑拟合结果",fontsize=17)
    footer=("圆点为筛选后保持段中位数，竖线为同段5～95百分位；实线为平滑拟合，保留原力矩方向。"
            if compare else "保持段拟合曲线，左右独立；力矩保留原日志方向符号。")
    fig.text(.5,.015,footer,ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.045,1,.96))
    filename="fitted_vs_original.png" if compare else "fitted_torque_curves.png"
    fig.savefig(args.output/filename,dpi=200)
    plt.close(fig)
    print(args.output/filename)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","replay","report","diagnose","render","verify","plot-fit","plot-compare"))
    parser.add_argument("--statistics",type=Path)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.mode=="plot-compare":
        plot_fit(args,compare=True)
    else:
        {"fit":fit,"replay":replay,"report":report,"diagnose":diagnose,"render":render,"verify":verify,"plot-fit":plot_fit}[args.mode](args)


if __name__=="__main__":main()
