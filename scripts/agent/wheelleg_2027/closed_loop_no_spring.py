"""Measured-torque feedforward plus explicit log-pose residual feedback on Warp GPU."""
import argparse
import json
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline
import torch

from scripts.agent.wheelleg_2027.analyze_no_spring import local_slope
from scripts.agent.wheelleg_2027.replay_no_spring import LiveGeometry,digest

SOURCE=Path("artifacts/2027_wheelleg/20261127-no-spring-directional-free")
LABELS=("实测矩开环","实测矩前馈+闭环","实测矩前馈+增强摆角闭环")


def run(args):
    import warp as wp
    import mujoco_warp as mw
    args.output.mkdir(parents=True,exist_ok=False);manifest=json.loads((SOURCE/"manifest.json").read_text());cases=manifest["cases"]
    for name,sha in manifest["frozen_sources"].items():
        if digest(SOURCE/name)!=sha:raise ValueError("Original model/input parameter changed")
    with np.load(SOURCE/"inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    fit=json.loads((SOURCE/"directional-friction-fit.json").read_text());dt=.0005;control_dt=.001;branches=3;worlds=len(cases)*branches
    durations=[min(c["duration_s"],args.seconds) if args.seconds else c["duration_s"] for c in cases]
    max_controls=round(max(durations)/control_dt);steps=2*max_controls;frames=round(max(durations)/.02)+1
    drive=np.zeros((max_controls,worlds,2),np.float32);targets=np.zeros((max_controls+1,worlds,4),np.float32);gain=[];reference=[]
    for i,c in enumerate(cases):
        n=round(durations[i]/control_dt);raw_drive=inputs[f"c{i}_drive_Nm"];ids=np.minimum(np.arange(max_controls),len(raw_drive)-1);drive[:,i*3:(i+1)*3]=raw_drive[ids,None]
        ref=inputs[f"c{i}_reference"];t=inputs[f"c{i}_time_s"];slopes=local_slope(t,ref,.08)
        curve=CubicHermiteSpline(t,ref,slopes);times=np.minimum(np.arange(max_controls+1)*control_dt,t[-1]);desired=curve(times);rate=curve(times,1);rate[np.arange(max_controls+1)*control_dt>t[-1]]=0
        targets[:,i*3:(i+1)*3]=np.column_stack((desired,rate))[:,None];reference.append(ref[:round(durations[i]/.02)+1])
        p,d=(40000.,210.) if c["speed_mm_s"]==5 else (30000.,150.)
        gain.extend([[0.,0.,0.,0.],[p,d,56.25,2.5],[p,d,112.5,5.]])
    initial=np.repeat([inputs[f"c{i}_initial_qpos"] for i in range(len(cases))],3,axis=0);initial_v=np.repeat([inputs[f"c{i}_initial_qvel"] for i in range(len(cases))],3,axis=0)
    model=mujoco.MjModel.from_binary_path(str(SOURCE/"fixed.mjb"));model.opt.timestep=dt;active=[int(model.joint(n).dofadr[0]) for n in ("lf0","lf00")];motors=[model.actuator(n+"_motor").id for n in ("lf0","lf00")]
    for name in ("fixed.xml","fixed.mjb","directional-friction-fit.json","inputs.npz"):shutil.copyfile(SOURCE/name,args.output/name)
    display_manifest=dict(manifest,branches=list(LABELS),closed_loop=True,uses_recorded_pose_as_controller_reference=True,
        method="measured torque feedforward plus explicit residual pose/speed feedback; not an open-loop physical calibration pass")
    display_manifest["cases"]=[dict(c,duration_s=durations[i],source_window_s=[c["source_window_s"][0],c["source_window_s"][0]+durations[i]]) for i,c in enumerate(cases)]
    display_manifest.pop("uses_future_reference_for_correction",None)
    (args.output/"manifest.json").write_text(json.dumps(display_manifest,indent=2,ensure_ascii=False)+"\n")
    started=time.monotonic();wp.init()
    with wp.ScopedDevice("cuda:0"):
        gm=mw.put_model(model);gd=mw.put_data(model,mujoco.MjData(model),nworld=worlds,nconmax=16,njmax=96);gd.qpos.assign(initial.astype(np.float32));gd.qvel.assign(initial_v.astype(np.float32));mw.forward(gm,gd)
        live=LiveGeometry(model,gd);device=live.qvel.device;ctrl=wp.to_torch(gd.ctrl);external=wp.to_torch(gd.qfrc_applied)
        feedforward=torch.tensor(drive,device=device);target=torch.tensor(targets,device=device);gains=torch.tensor(gain,device=device,dtype=torch.float32)
        knots=torch.tensor(fit["length_m"],device=device,dtype=torch.float32);table=torch.tensor([np.column_stack((fit["directions"][s]["front_coulomb_Nm"],fit["directions"][s]["rear_coulomb_Nm"])) for s in ("retract","extend")],device=device,dtype=torch.float32)
        gravity_coeff=torch.tensor(fit["effective_gravity_coefficients"],device=device,dtype=torch.float32);viscous=torch.tensor(fit["viscous_Nms_rad"],device=device,dtype=torch.float32)
        direction=torch.tensor(np.repeat([int(c["direction"]=="伸腿") for c in cases],3),device=device)
        correction=torch.zeros((worlds,2),device=device);recorded_correction=torch.zeros_like(feedforward);recorded_total=torch.zeros_like(feedforward);recorded_unclipped=torch.zeros_like(feedforward)
        with wp.ScopedCapture() as capture:mw.step(gm,gd);mw.kinematics(gm,gd)
        gd.qpos.assign(initial.astype(np.float32));gd.qvel.assign(initial_v.astype(np.float32));gd.qacc_warmstart.zero_();gd.time.zero_();ctrl.zero_();external.zero_();mw.forward(gm,gd)
        poses=[];velocities=[];measured=[];max_input_error=torch.zeros((),device=device);max_power=torch.zeros((),device=device)
        for step in range(steps+1):
            length,phi,T,vlog,G,basis,ratio=live.evaluate()
            if step%40==0:
                poses.append(wp.to_torch(gd.qpos).cpu().numpy().copy());velocities.append(live.qvel.cpu().numpy().copy());measured.append(torch.stack((length,phi),dim=1).cpu().numpy())
                if not np.isfinite(poses[-1]).all():raise ValueError("Closed-loop state became nonfinite")
            if step==steps:break
            safe=ratio.clamp(-.999999,.999999);alpha_rate=-(1-(.21**2-.25**2)/length**2)/(2*.21*torch.sqrt(1-safe**2));radial=torch.stack((.5/alpha_rate,-.5/alpha_rate),dim=1)
            length_rate=(radial*vlog).sum(1);phi_rate=-.5*vlog.sum(1)
            direction=torch.where(length_rate>1e-4,1,torch.where(length_rate< -1e-4,0,direction))
            if step%2==0:
                ci=step//2;desired=target[ci];angle_error=(desired[:,1]-phi+np.pi)%(2*np.pi)-np.pi
                force=gains[:,0]*(desired[:,0]-length)+gains[:,1]*(desired[:,2]-length_rate)
                swing=gains[:,2]*angle_error+gains[:,3]*(desired[:,3]-phi_rate)
                # 误差相对日志实测姿态；模型与日志一致时，补偿为零，避免重复实机控制输出。
                correction=radial*force[:,None]-.5*swing[:,None]
                unclipped=feedforward[ci]+correction;total=unclipped.clamp(-50.,50.)
                recorded_correction[ci]=correction;recorded_total[ci]=total;recorded_unclipped[ci]=unclipped
            hi=torch.searchsorted(knots,length.contiguous()).clamp(1,len(knots)-1);lo=hi-1;fraction=((length-knots[lo])/(knots[hi]-knots[lo])).clamp(0,1)
            resistance=table[direction,lo]+fraction[:,None]*(table[direction,hi]-table[direction,lo]);friction=resistance*torch.tanh(vlog/.005)+viscous*vlog
            ctrl.zero_();external.zero_();mapped=(T@total[:,:,None]).squeeze(2);ctrl[:,motors]=mapped
            external[:,active]=G-(T@((basis@gravity_coeff)+friction)[:,:,None]).squeeze(2)
            wp.capture_launch(capture.graph);max_input_error=torch.maximum(max_input_error,(wp.to_torch(gd.qfrc_actuator)[:,active]-mapped).abs().max());max_power=torch.maximum(max_power,(-(friction*vlog).sum(1)).max())
            if step%2000==0:print("closed-loop step",step,"/",steps,"elapsed",round(time.monotonic()-started,1),flush=True)
        qpos=np.array(poses);measurement=np.array(measured).reshape(frames,len(cases),3,2);correction_np=recorded_correction.cpu().numpy();total_np=recorded_total.cpu().numpy();unclipped_np=recorded_unclipped.cpu().numpy()
    np.savez_compressed(args.output/"trajectories.npz",qpos=qpos,qvel=np.array(velocities),measurements=measurement.reshape(frames,worlds,2),time_s=np.arange(frames)*.02,feedforward_Nm=drive,
        correction_Nm=correction_np,total_Nm=total_np,unclipped_total_Nm=unclipped_np,control_time_s=np.arange(max_controls)*.001,reference_control=targets[:,::3],gains=np.array(gain))
    records=[]
    for i,c in enumerate(cases):
        ref=reference[i];n=len(ref);nc=round(durations[i]/.001);e=measurement[:n,i]-ref[:,None];e[:,:,1]=(e[:,:,1]+np.pi)%(2*np.pi)-np.pi
        rows=[]
        for b,label in enumerate(LABELS):
            world=i*3+b;delta=correction_np[:nc,world];ff=drive[:nc,world];actual=total_np[:nc,world];rmse=np.sqrt(np.mean(e[:,b]**2,axis=0))*[1000,180/np.pi]
            rows.append(dict(branch=label,length_rmse_mm=float(rmse[0]),swing_rmse_deg=float(rmse[1]),correction_rms_Nm=np.sqrt(np.mean(delta**2,axis=0)).tolist(),correction_peak_Nm=np.max(abs(delta),axis=0).tolist(),
                total_minus_log_rms_Nm=np.sqrt(np.mean((actual-ff)**2,axis=0)).tolist(),total_peak_Nm=np.max(abs(actual),axis=0).tolist(),saturated_control_updates=int(np.any(abs(unclipped_np[:nc,world])>50,axis=1).sum())))
        records.append(dict(**c,compared_duration_s=durations[i],results=rows))
    aggregates={}
    for role in ("fit","repeat_check","speed_check","diagnostic_only"):
        rows=[c for c in records if c["role"]==role];aggregates[role]=[]
        for b,label in enumerate(LABELS):
            aggregates[role].append(dict(branch=label,length_rmse_mm=float(np.sqrt(np.mean([c["results"][b]["length_rmse_mm"]**2 for c in rows]))),
                swing_rmse_deg=float(np.sqrt(np.mean([c["results"][b]["swing_rmse_deg"]**2 for c in rows]))),correction_rms_Nm=np.sqrt(np.mean([np.array(c["results"][b]["correction_rms_Nm"])**2 for c in rows],axis=0)).tolist()))
    result=dict(cases=records,aggregates=aggregates,branches=list(LABELS),input_sha256=digest(SOURCE/"inputs.npz"),physical_fit_sha256=digest(SOURCE/"directional-friction-fit.json"),
        physics_dt_s=dt,control_dt_s=.001,pose_target="recorded measured leg length and swing; Hermite interpolated between50Hz observations",
        controller="tau_total_H7=clip(tau_log_feedback + J_length.T*PD_length + J_phi.T*PD_swing,+/-50Nm)",
        gains=dict(length="5mm/s P40000/D210;7.5and10 P30000/D150",swing_nominal=[56.25,2.5],swing_enhanced=[112.5,5.],integral=0),
        feedback_io="ideal current simulated geometry/speed at1kHz; additional sensor quantization and communication delay not injected",
        scope="residual tracking test; a new feedback controller, not a complete H7 replay or proof that passive physical calibration succeeded",
        feedforward_values_unchanged=True,total_torque_equals_measured=False,no_position_resets_after_initialization=True,
        max_applied_motor_error_Nm=float(max_input_error.cpu()),max_physical_friction_generated_power_W=float(max_power.cpu()),learning_updates=0,elapsed_s=time.monotonic()-started,closed_loop=True)
    result["tracking_criteria"]=dict(length_rmse_mm=1.,swing_rmse_deg=.5)
    result["per_case_tracking_counts"]={label:dict(length=sum(c["results"][b]["length_rmse_mm"]<=1 for c in records),swing=sum(c["results"][b]["swing_rmse_deg"]<=.5 for c in records),
        both=sum(c["results"][b]["length_rmse_mm"]<=1 and c["results"][b]["swing_rmse_deg"]<=.5 for c in records),total=len(records)) for b,label in enumerate(LABELS)}
    (args.output/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(aggregates,indent=2,ensure_ascii=False),flush=True)


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    summary=json.loads((args.output/"report.json").read_text());cases=summary["cases"]
    with np.load(args.output/"trajectories.npz") as z:d={k:z[k].copy() for k in z.files}
    with np.load(SOURCE/"inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    if not all(np.isfinite(d[k]).all() for k in ("qpos","qvel","measurements","feedforward_Nm","correction_Nm","total_Nm","reference_control")):raise ValueError("Nonfinite closed-loop record")
    count=len(cases);y=d["measurements"].reshape(len(d["time_s"]),count,3,2)
    passing=[i for i,label in enumerate(LABELS) if i and summary["per_case_tracking_counts"][label]["both"]==count]
    selected=min(passing,key=lambda b:np.mean([c["results"][b]["length_rmse_mm"]**2+(c["results"][b]["swing_rmse_deg"]/.5)**2 for c in cases])) if passing else 2
    plots=[]
    for case in (c for c in cases if c["speed_mm_s"]==10 and c["round"]==1):
        i=case["index"];ref=inputs[f"c{i}_reference"];n=min(len(ref),round(case["compared_duration_s"]/.02)+1);t=d["time_s"][:n];nc=round(case["compared_duration_s"]/.001)
        fig,axes=plt.subplots(2,2,figsize=(13,8))
        for j,scale in ((0,1000),(1,180/np.pi)):
            axes[0,j].plot(t,ref[:n,j]*scale,color="#222222",lw=2,label="实机日志")
            axes[0,j].plot(t,y[:n,i,selected,j]*scale,color="#e78325",lw=1.2,label=LABELS[selected])
            axes[0,j].set(xlabel="时间 / s",ylabel="腿长 / mm" if j==0 else "摆角 / °")
        for motor in range(2):
            ax=axes[1,motor];world=i*3+selected;indices=np.arange(0,nc,10);tc=d["control_time_s"][indices]
            ax.plot(tc,d["feedforward_Nm"][indices,world,motor],color="#222222",alpha=.75,label="原日志反馈矩")
            ax.plot(tc,d["total_Nm"][indices,world,motor],color="#e78325",alpha=.8,label="闭环总力矩")
            ax.plot(tc,d["correction_Nm"][indices,world,motor],color="#2675b5",alpha=.75,label="额外补偿")
            ax.set(xlabel="时间 / s",ylabel=("左前髋" if motor==0 else "左后髋")+" / 协议N·m")
        for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(case["direction"]+" · 实测力矩前馈与闭环姿态跟踪\n上：日志/模型；下：实测矩、补偿矩、总力矩分别显示",fontsize=13)
        name="retract_closed_loop.png" if case["direction"]=="收腿" else "extend_closed_loop.png"
        fig.tight_layout();fig.savefig(args.output/name,dpi=160);plt.close(fig);plots.append(name)
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    labels=[]
    for i,c in enumerate(cases):
        labels.append(f"{c['speed_mm_s']:g}/{c['round']}/{c['direction']}")
        axes[0].scatter(i,c["results"][selected]["length_rmse_mm"],color="#e78325")
        axes[1].scatter(i,c["results"][selected]["swing_rmse_deg"],color="#e78325")
    axes[0].axhline(1.,color="#888888",ls="--",label="1mm目标");axes[1].axhline(.5,color="#888888",ls="--",label="0.5°目标")
    axes[0].set_ylabel("腿长RMSE / mm");axes[1].set_ylabel("摆角RMSE / °");axes[1].set_xticks(range(count),labels,rotation=55,ha="right")
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    fig.suptitle("18个收伸片段的闭环跟踪 · 总力矩包含额外补偿",fontsize=13);fig.tight_layout();fig.savefig(args.output/"closed_loop_summary.png",dpi=160);plt.close(fig)
    model=mujoco.MjModel.from_binary_path(str(args.output/"fixed.mjb"));native=mujoco.MjData(model);geometry_error=np.zeros(2);closure=0.;checked=0
    initial_error=0.;feedforward_error=0.;sum_error=0.;saturated=0
    for c in cases:
        i=c["index"];n=round(c["compared_duration_s"]/.02)+1;nc=round(c["compared_duration_s"]/.001)
        np.testing.assert_allclose(d["qpos"][0,i*3:(i+1)*3],np.tile(inputs[f"c{i}_initial_qpos"],(3,1)),atol=2e-7)
        np.testing.assert_allclose(d["qvel"][0,i*3:(i+1)*3],np.tile(inputs[f"c{i}_initial_qvel"],(3,1)),atol=2e-7)
        for b in range(3):
            world=i*3+b;feedforward_error=max(feedforward_error,float(abs(d["feedforward_Nm"][:nc,world]-inputs[f"c{i}_drive_Nm"][:nc]).max()))
            expected=np.clip(d["feedforward_Nm"][:nc,world]+d["correction_Nm"][:nc,world],-50,50);sum_error=max(sum_error,float(abs(expected-d["total_Nm"][:nc,world]).max()))
            saturated+=c["results"][b]["saturated_control_updates"]
            for j in range(0,n,10):
                native.qpos[:]=d["qpos"][j,world];mujoco.mj_kinematics(model,native);delta=(native.body("lfwheel").xpos-native.body("lf0").xpos)[[0,2]]
                actual=np.array([np.linalg.norm(delta),np.arctan2(delta[0],-delta[1])]);error=actual-y[j,i,b];error[1]=(error[1]+np.pi)%(2*np.pi)-np.pi
                geometry_error=np.maximum(geometry_error,abs(error));checked+=1
                for pin in (1,2):closure=max(closure,float(np.linalg.norm(native.site(f"left_front_pin{pin}").xpos-native.site(f"left_rear_pin{pin}").xpos)))
        initial_error=max(initial_error,float(abs(y[0,i,0]-inputs[f"c{i}_reference"][0]).max()))
    if feedforward_error>0 or sum_error>1e-6 or geometry_error[0]>1e-6 or summary["max_applied_motor_error_Nm"]>1e-5:raise ValueError("Closed-loop input or geometry audit failed")
    verification=dict(selected_branch=selected,selected_label=LABELS[selected],selection="lowest pose error among tested gains meeting1mm/0.5deg in every compared segment; all reference data inspected, not a fresh controller validation",
        counts=summary["per_case_tracking_counts"],max_feedforward_change_Nm=feedforward_error,max_total_decomposition_error_Nm=sum_error,
        finite_states_and_torques=True,initial_pose_velocity_match=True,max_initial_measurement_error_m_rad=initial_error,kinematic_states_checked=checked,max_native_geometry_difference_m_rad=geometry_error.tolist(),max_sampled_closure_gap_m=closure,
        saturated_control_updates=saturated,plots=plots,scope="closed-loop tracking result; recorded pose is controller reference and total torque includes compensation, not a blind physical-model validation")
    (args.output/"verification.json").write_text(json.dumps(verification,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(verification,indent=2,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--seconds",type=float,default=0);p.add_argument("--mode",choices=("run","report"),default="run");args=p.parse_args();{"run":run,"report":report}[args.mode](args)


if __name__=="__main__":main()
