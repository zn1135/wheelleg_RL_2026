"""wheelleg_2027 / no spring analysis. Run with python -m scripts.agent wheelleg_2027 <action>."""
import argparse
import json
from pathlib import Path


def closed_loop_no_spring():
    """Measured-torque feedforward plus explicit log-pose residual feedback on Warp GPU."""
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
        p=argparse.ArgumentParser(description=closed_loop_no_spring.__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--seconds",type=float,default=0);p.add_argument("--mode",choices=("run","report"),default="run");args=p.parse_args();{"run":run,"report":report}[args.mode](args)

    main()


def diagnose_no_spring_motion():
    """Inspect complete no-spring motion residuals and observable sticking intervals."""
    from collections import deque

    import numpy as np

    from scripts.agent.wheelleg_2027.analyze_no_spring import local_slope

    PRIOR=Path("artifacts/2027_wheelleg/20261127-left-no-spring-analysis")
    REPLAY=Path("artifacts/2027_wheelleg/20261127-no-spring-directional-free")


    def local_range(time,value,window=.04):
        lower=deque();upper=deque();result=np.zeros(len(value));right=0
        for i,t in enumerate(time):
            while right<len(time) and time[right]<=t+window/2:
                while lower and value[lower[-1]]>=value[right]:lower.pop()
                while upper and value[upper[-1]]<=value[right]:upper.pop()
                lower.append(right);upper.append(right);right+=1
            while lower and time[lower[0]]<t-window/2:lower.popleft()
            while upper and time[upper[0]]<t-window/2:upper.popleft()
            result[i]=value[upper[0]]-value[lower[0]]
        return result


    def main():
        p=argparse.ArgumentParser(description=diagnose_no_spring_motion.__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
        manifest=json.loads((REPLAY/"manifest.json").read_text());fit=json.loads((REPLAY/"directional-friction-fit.json").read_text());arrays=[];records=[]
        segments=json.loads((PRIOR/"analysis-report.json").read_text())["segments"]
        for dataset in dict.fromkeys(c["dataset"] for c in manifest["cases"]):
            with np.load(PRIOR/(dataset+".npz")) as z:d={k:z[k].copy() for k in z.files}
            raw=d["raw40"]
            for case in (c for c in manifest["cases"] if c["dataset"]==dataset):
                start,end=case["source_window_s"];time=raw[:,30].astype(float)/1000
                segment=next(s for s in segments if s["dataset"]==dataset and s["round"]==case["round"] and s["direction"]==case["direction"])
                mask=(raw[:,24]==5)&(raw[:,31]==3)&(raw[:,33]==segment["trial"])&(d["epoch"]==segment["epoch"])&(time>=start-.15)&(time<=end+.15)&(raw[:,26]==segment["half"])
                ids=np.flatnonzero(mask);t=time[ids];r=raw[ids];q=r[:,[4,8]].astype(float);v=local_slope(t,q,.04);a=local_slope(t,v,.12)
                slow_velocity=local_slope(t,q,.2);wire_velocity=r[:,[5,9]].astype(float)+45/4095;wire_acceleration=local_slope(t,wire_velocity,.04)
                position_range=np.column_stack([local_range(t,q[:,j]) for j in range(2)])
                length=d["length_m"][ids];phi=d["swing_rad"][ids];jac=d["jacobian"][ids]
                basis=np.zeros((len(ids),2,3));basis[:,0,0]=-9.81*.21*np.cos(q[:,0]+np.pi);basis[:,1,1]=-9.81*.21*np.cos(q[:,1]);basis[:,:,2]=-9.81*(np.cos(phi)[:,None]*jac[:,:,0]-length[:,None]*np.sin(phi)[:,None]*jac[:,:,1])
                gravity=basis@fit["effective_gravity_coefficients"];key="retract" if case["direction"]=="收腿" else "extend"
                resistance=np.column_stack([np.interp(length,fit["length_m"],fit["directions"][key][name]) for name in ("front_coulomb_Nm","rear_coulomb_Nm")])
                feedback=r[:,[6,10]].astype(float);raw_load=feedback-gravity;residual=raw_load-resistance*np.sign(v)
                # 用实际观测快照；静止判据同时看40ms角度范围及位置斜率，避开速度负半格。
                static=(position_range<=2*2*np.pi/65535)&(abs(v)<.003)&(abs(a).max(1)[:,None]<.5)
                moving=(abs(v)>.015)&(abs(a).max(1)[:,None]<.5)
                leg_rate=(jac[:,:,0]*slow_velocity).sum(1)
                stable_moving=(abs(slow_velocity)>.015)&(abs(wire_velocity)>.011)&(slow_velocity*wire_velocity>0)&(abs(wire_acceleration).max(1)[:,None]<=1.)
                stable_moving&=((leg_rate*np.sign(case["speed_mm_s"] if case["direction"]=="伸腿" else -case["speed_mm_s"])>0)&(abs(leg_rate)>.0005*case["speed_mm_s"])&(abs(leg_rate)<.0015*case["speed_mm_s"]))[:,None]
                valid=(t>=start+.12)&(t<=end-.12)&((r[:,25].astype(np.int64)&7)==7)&(r[:,20:22].max(1)<=5000)
                buckets=np.floor((t-start)/.02).astype(int);observed=np.r_[True,np.diff(buckets)>0]&valid
                index=len(records);records.append(dict(case,observed_snapshots=int(observed.sum()),static_fraction_of_motor_snapshots=float(static[valid].mean()),
                    moving_fraction_of_motor_snapshots=float(moving[valid].mean()),all_motion_residual_rmse_Nm=np.sqrt(np.mean(residual[observed]**2,axis=0)).tolist()))
                arrays.append(dict(case=np.full(observed.sum(),index),length=length[observed],phi=phi[observed],velocity=v[observed],acceleration=a[observed],
                    feedback=feedback[observed],gravity=gravity[observed],resistance=resistance[observed],raw_load=raw_load[observed],residual=residual[observed],
                    static=static[observed],moving=moving[observed],velocity_200ms=slow_velocity[observed],stable_moving=stable_moving[observed],time=t[observed]-start))
        saved={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]};np.savez_compressed(args.output/"observations.npz",**saved)
        summaries=[];regressions=[]
        for key,label in (("retract","收腿"),("extend","伸腿")):
            ids=[c["index"] for c in records if c["role"]=="fit" and c["direction"]==label];scope=np.isin(saved["case"],ids)
            for motor in range(2):
                for centre in np.arange(.165,.311,.01):
                    mask=scope&(abs(saved["length"]-centre)<.005);stat=mask&saved["static"][:,motor];mov=mask&saved["moving"][:,motor]
                    static_values=abs(saved["raw_load"][stat,motor]);moving_values=abs(saved["raw_load"][mov,motor])
                    summaries.append(dict(direction=key,motor=motor,length_m=float(centre),static_samples=int(stat.sum()),moving_samples=int(mov.sum()),
                        static_abs_load_p10_p50_p90_Nm=np.quantile(static_values,[.1,.5,.9]).tolist() if len(static_values)>10 else None,
                        moving_abs_load_p10_p50_p90_Nm=np.quantile(moving_values,[.1,.5,.9]).tolist() if len(moving_values)>10 else None))
                mask=scope&(abs(saved["velocity"][:,motor])>.008)
                design=np.column_stack((saved["acceleration"][mask],saved["velocity"][mask],np.ones(mask.sum())))
                target=saved["residual"][mask,motor];coef=np.linalg.lstsq(design,target,rcond=None)[0];pred=design@coef
                regressions.append(dict(direction=key,motor=motor,coefficients_accel2_velocity2_bias=coef.tolist(),rmse_before_Nm=float(np.sqrt(np.mean(target**2))),
                    rmse_after_Nm=float(np.sqrt(np.mean((target-pred)**2))),scope="unconstrained diagnostic correlations only, not adopted inertias/damping; differentiated encoder data are noisy"))
        report=dict(cases=records,training_static_motion_bins=summaries,training_regressions=regressions,
            static_observation_definition="40ms encoder span<=2 position codes, |40ms position slope|<0.003rad/s, both smoothed accelerations<0.5rad/s2",
            caveats=["stationary joint while the other moves still has coupled inertial load","static load quantiles are not breakaway friction limits","effective gravity and protocol torque calibration uncertain","no free simulation or new physical parameter adoption in this diagnostic"],learning_updates=0)
        (args.output/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for di,(key,label) in enumerate((("retract","收腿"),("extend","伸腿"))):
            for motor in range(2):
                ax=axes[di,motor];rows=[r for r in summaries if r["direction"]==key and r["motor"]==motor]
                for field,color,name in (("static_abs_load_p10_p50_p90_Nm","#d97d29","低速停滞样本"),("moving_abs_load_p10_p50_p90_Nm","#2675b5","持续运动样本")):
                    available=[r for r in rows if r[field] is not None]
                    if available:
                        ls=np.array([r["length_m"] for r in available])*1000;values=np.array([r[field] for r in available]);ax.plot(ls,values[:,1],color=color,label=name);ax.fill_between(ls,values[:,0],values[:,2],color=color,alpha=.15)
                ax.plot(np.array(fit["length_m"])*1000,fit["directions"][key]["front_coulomb_Nm" if motor==0 else "rear_coulomb_Nm"],"--",color="#666666",label="现运动阻力表")
                ax.set(title=label+(" · 左前髋" if motor==0 else " · 左后髋"),xlabel="腿长 / mm",ylabel="去除等效重力后的力矩幅值 / 协议N·m");ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle("完整运动段中的停滞与运动负载\n仅训练轮，阴影10～90百分位；停滞负载范围不等于已测静摩擦上限",fontsize=12)
        fig.tight_layout();fig.savefig(args.output/"sticking_loads.png",dpi=160);plt.close(fig)
        print(json.dumps(dict(static_fraction=float(saved["static"].mean()),moving_fraction=float(saved["moving"].mean()),training_regressions=regressions),indent=2))

    main()


def fit_directional_no_spring():
    """Separate retract/extend moving-resistance tables with shared frozen gravity."""
    import hashlib

    import numpy as np
    from scipy import sparse
    from scipy.optimize import lsq_linear

    PRIOR=Path("artifacts/2027_wheelleg/20261127-left-no-spring-analysis")

    p=argparse.ArgumentParser(description=fit_directional_no_spring.__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    old=json.loads((PRIOR/"position-friction-fit.json").read_text())
    with np.load(PRIOR/"inverse-fit-inputs.npz") as z:d={k:z[k].copy() for k in z.files}
    x=d["design"];y=d["feedback_torque_Nm"];length=d["length_m"];motor=d["motor"];groups=d["group"];roles=d["split"];train=roles=="fit"
    direction=np.array([0 if "收腿" in g else 1 for g in groups]);knots=np.array(old["length_m"]);n=len(knots)
    # 重力和粘性项沿用上一版，只改变收、伸各自的非负运动阻力。
    gravity=x[:,:3]@old["effective_gravity_coefficients"]
    velocity=np.where(motor==0,x[:,5],x[:,6]);sign=np.sign(velocity)
    fixed=gravity+velocity*np.array(old["viscous_Nms_rad"])[motor];target=y-fixed
    hi=np.searchsorted(knots,length).clip(1,n-1);lo=hi-1;fraction=((length-knots[lo])/(knots[hi]-knots[lo])).clip(0,1)
    offset=(2*direction+motor)*n;rows=np.repeat(np.arange(len(y)),2)
    design=sparse.csr_matrix((np.column_stack((sign*(1-fraction),sign*fraction)).ravel(),(rows,np.column_stack((offset+lo,offset+hi)).ravel())),shape=(len(y),4*n))
    second=sparse.diags((np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)),(0,1,2),shape=(n-2,n));penalty=sparse.block_diag([second]*4,format="csr")
    weights=np.ones(len(y));folds=np.array(["/".join(g.split("/")[:3]) for g in groups])
    for group in np.unique(groups[train]):weights[(groups==group)&train]=1/np.sqrt(np.sum((groups==group)&train))
    def estimate(mask,strength):
        a=sparse.vstack((design[mask].multiply(weights[mask,None]),np.sqrt(strength)*penalty),format="csr")
        b=np.r_[target[mask]*weights[mask],np.zeros(penalty.shape[0])]
        solution=lsq_linear(a,b,bounds=(0,np.inf),tol=1e-9,lsmr_tol=1e-11,max_iter=100)
        if not solution.success:raise ValueError("Directional constrained fit did not converge")
        return solution.x
    candidates=[]
    for strength in (.0001,.001,.01,.1,1.):
        errors=[]
        for fold in np.unique(folds[train]):
            beta=estimate(train&(folds!=fold),strength);mask=train&(folds==fold)
            prediction=fixed+design@beta
            errors.append(float(np.mean((prediction[mask]-y[mask])**2)))
        candidates.append(dict(smoothing_lambda=strength,fold_mse=errors,cv_mse=float(np.mean(errors))))
    best=min(candidates,key=lambda c:c["cv_mse"]);threshold=best["cv_mse"]+np.std(best["fold_mse"],ddof=1)/np.sqrt(len(best["fold_mse"]))
    selected=max((c for c in candidates if c["cv_mse"]<=threshold),key=lambda c:c["smoothing_lambda"])
    beta=estimate(train,selected["smoothing_lambda"]);prediction=fixed+design@beta
    old_c=np.array([np.interp(l,knots,old["front_coulomb_Nm"] if m==0 else old["rear_coulomb_Nm"]) for l,m in zip(length,motor)])
    baseline=fixed+old_c*sign;metrics={}
    for role in ("fit","repeat_check","speed_check","diagnostic_only"):
        metrics[role]={}
        for direction_id,label in enumerate(("retract","extend")):
            metrics[role][label]={}
            for m,name in enumerate(("front","rear")):
                mask=(roles==role)&(motor==m)&(direction==direction_id)
                def rmse(values):
                    return float(np.sqrt(np.mean([np.mean((values[mask&(groups==g)]-y[mask&(groups==g)])**2) for g in np.unique(groups[mask])])))
                metrics[role][label][name]=dict(shared_rmse_Nm=rmse(baseline),directional_rmse_Nm=rmse(prediction),samples=int(mask.sum()))
    result=dict(length_m=knots.tolist(),effective_gravity_coefficients=old["effective_gravity_coefficients"],viscous_Nms_rad=old["viscous_Nms_rad"],
        directions={label:dict(front_coulomb_Nm=beta[2*i*n:(2*i+1)*n].tolist(),rear_coulomb_Nm=beta[(2*i+1)*n:(2*i+2)*n].tolist()) for i,label in enumerate(("retract","extend"))},
        selected_smoothing=selected,cv_candidates=candidates,rmse_Nm=metrics,source_shared_fit_sha256=hashlib.sha256((PRIOR/"position-friction-fit.json").read_bytes()).hexdigest(),
        plan=json.loads((PRIOR/"identification-plan.json").read_text()),fixed_parameters=["gravity","viscous coefficients","CAD mass/COM/inertia","source sample filters and split"],
        switching="actual simulated leg velocity, not future source phase; +/-0.1mm/s deadband retains last direction",
        scope="left no-spring moving friction; direction changes resistance amplitude, joint friction still opposes actual joint velocity",
        limitations="direction-dependent magnitude may absorb unmodeled load; low-speed data do not independently identify static friction or inertia",adopted=False,learning_updates=0)
    (args.output/"directional-friction-fit.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    np.savez_compressed(args.output/"inverse-predictions.npz",predicted_torque_Nm=prediction,shared_torque_Nm=baseline,direction=direction)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    for direction_id,(key,label,color) in enumerate((("retract","收腿","#2675b5"),("extend","伸腿","#d97d29"))):
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for m,name in enumerate(("左前髋","左后髋")):
            mask=(roles=="speed_check")&(direction==direction_id)&(motor==m);order=np.argsort(length[mask])
            axes[0,m].scatter(length[mask]*1000,y[mask],s=7,alpha=.35,label="10mm/s实测",color="#777777")
            axes[0,m].scatter(length[mask]*1000,prediction[mask],s=7,alpha=.6,label="分方向预测",color=color)
            axes[0,m].set(title=name,xlabel="实际腿长 / mm",ylabel="反馈/预测力矩 / 协议N·m")
            axes[1,m].plot(knots*1000,beta[(2*direction_id+m)*n:(2*direction_id+m+1)*n],color=color,label=label+"独立阻力表")
            axes[1,m].plot(knots*1000,old["front_coulomb_Nm" if m==0 else "rear_coulomb_Nm"],color="#888888",ls="--",label="原收伸共用表")
            axes[1,m].set(xlabel="实际腿长 / mm",ylabel="运动阻力幅值 / 协议N·m")
        for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=9)
        fig.suptitle(label+"单独拟合 · 重力和惯量保持不变\n只用5/7.5mm/s前两轮选参；10mm/s为已查看的开发检查",fontsize=12)
        fig.tight_layout();fig.savefig(args.output/(key+"_fit.png"),dpi=160);plt.close(fig)
    print(json.dumps(dict(smoothing=selected["smoothing_lambda"],rmse=metrics),indent=2,ensure_ascii=False))


def fit_stiction_no_spring():
    """Fit CAD-coordinate kinetic/static friction from training motion and sticking bands."""

    import numpy as np
    from scipy.optimize import lsq_linear

    from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
    from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
    from scripts.agent.wheelleg_2027.replay_spring_log import transmission

    OBS=Path("artifacts/2027_wheelleg/20261127-no-spring-motion-diagnostic-v3")
    PRIOR=Path("artifacts/2027_wheelleg/20261127-left-no-spring-analysis")

    p=argparse.ArgumentParser(description=fit_stiction_no_spring.__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    with np.load(OBS/"observations.npz") as z:d={k:z[k].copy() for k in z.files}
    report=json.loads((OBS/"report.json").read_text());cases=report["cases"];shared=json.loads((PRIOR/"position-friction-fit.json").read_text())
    solver=StaticGeometry();knots=np.arange(.16,.310001,.005);transforms=[];errors=[]
    for length in knots:
        angles=angles_at(length,.03);solver.solve("left",angles);transforms.append(transmission(solver.model,solver.data,"left",angles))
    transforms=np.array(transforms)
    # 核对固定基座平面旋转是否改变映射，不能直接假设只依赖腿长。
    for length in (.17,.205,.245,.30):
        for phi in (0.,.06):
            angles=angles_at(length,phi);solver.solve("left",angles);actual=transmission(solver.model,solver.data,"left",angles)
            expected=np.array([[np.interp(length,knots,transforms[:,i,j]) for j in range(2)] for i in range(2)]);errors.append(float(abs(actual-expected).max()))
    if max(errors)>2e-4:raise ValueError("Length-only CAD friction conversion is inaccurate")
    matrices=np.stack([np.column_stack([np.interp(d["length"],knots,transforms[:,i,j]) for j in range(2)]) for i in range(2)],axis=1)
    velocity=np.linalg.solve(matrices.transpose(0,2,1),d["velocity"][:,:,None]).squeeze(2)
    moving_velocity=np.linalg.solve(matrices.transpose(0,2,1),d["velocity_200ms"][:,:,None]).squeeze(2)
    load=(matrices@d["raw_load"][:,:,None]).squeeze(2)
    train=np.array([cases[i]["role"]=="fit" for i in d["case"]]);direction=np.array([int(cases[i]["direction"]=="伸腿") for i in d["case"]])
    folds=np.array([cases[i]["dataset"]+"/"+str(cases[i]["round"]) for i in d["case"]]);weights=np.ones(len(train))
    for i in np.unique(d["case"][train]):weights[d["case"]==i]=1/np.sqrt(np.sum(d["case"]==i))
    n=len(knots);hi=np.searchsorted(knots,d["length"]).clip(1,n-1);lo=hi-1;fraction=((d["length"]-knots[lo])/(knots[hi]-knots[lo])).clip(0,1)
    interpolation=np.zeros((len(train),n));interpolation[np.arange(len(train)),lo]=1-fraction;interpolation[np.arange(len(train)),hi]=fraction
    smooth=np.diff(np.eye(n),n=2,axis=0);static=np.abs(velocity)<.003;moving=d["stable_moving"]&(abs(moving_velocity)>.015)
    def estimate(mask,vs,motor,di):
        base=mask&(direction==di);static_mask=base&static[:,motor]&(np.abs(d["acceleration"]).max(1)<.5)
        quantiles=[];locations=[];counts=[]
        for length in knots:
            selected=static_mask&(abs(d["length"]-length)<.005)
            if selected.sum()>=8:quantiles.append(np.quantile(abs(load[selected,motor]),.9));locations.append(length);counts.append(selected.sum())
        if len(locations)<3:raise ValueError("Insufficient observable static-load bins")
        # 90百分位是有效静止保持带候选，不作为直接测得的起动力矩。
        target=np.interp(knots,locations,quantiles);cs=lsq_linear(np.vstack((np.eye(n),np.sqrt(.1)*smooth)),np.r_[target,np.zeros(n-2)],bounds=(.05,np.inf),tol=1e-10).x
        selected=base&moving[:,motor];v=moving_velocity[selected,motor];decay=np.exp(-(v/vs)**2);w=weights[selected]
        a=interpolation[selected]*(1-decay)[:,None]*np.sign(v)[:,None]
        b=load[selected,motor]-np.sign(v)*decay*(interpolation[selected]@cs)
        solution=lsq_linear(np.vstack((a*w[:,None],np.sqrt(.1)*smooth)),np.r_[b*w,np.zeros(n-2)],bounds=(0,np.inf),tol=1e-10)
        if not solution.success:raise ValueError("Bounded kinetic-friction fit failed")
        return solution.x,np.maximum(cs,solution.x),dict(static_samples=int(static_mask.sum()),moving_samples=int(selected.sum()),static_bin_counts=counts)
    tables=[];selection=[]
    for motor in range(2):
        candidates=[]
        for vs in (.004,.008,.016,.032):
            losses=[]
            for fold in np.unique(folds[train]):
                error=[]
                for di in range(2):
                    ck,cs,_=estimate(train&(folds!=fold),vs,motor,di);mask=train&(folds==fold)&(direction==di)&moving[:,motor]
                    e=np.exp(-(moving_velocity[mask,motor]/vs)**2);pred=np.sign(moving_velocity[mask,motor])*((interpolation[mask]@ck)*(1-e)+(interpolation[mask]@cs)*e)
                    error.extend((pred-load[mask,motor])**2)
                losses.append(float(np.mean(error)))
            candidates.append(dict(velocity_scale_rad_s=vs,fold_mse=losses,cv_mse=float(np.mean(losses))))
        best=min(candidates,key=lambda c:c["cv_mse"]);threshold=best["cv_mse"]+np.std(best["fold_mse"],ddof=1)/2
        selected=min((c for c in candidates if c["cv_mse"]<=threshold),key=lambda c:c["velocity_scale_rad_s"])
        tables.append([estimate(train,selected["velocity_scale_rad_s"],motor,di) for di in range(2)]);selection.append(dict(selected=selected,candidates=candidates))
    result=dict(length_m=knots.tolist(),frame="actual CAD active joint axes; feedback load and speeds work-converted before fitting",effective_gravity_coefficients=shared["effective_gravity_coefficients"],
        directions={key:dict(kinetic_cad_Nm=np.column_stack([tables[m][di][0] for m in range(2)]).tolist(),static_cad_Nm=np.column_stack([tables[m][di][1] for m in range(2)]).tolist()) for di,key in enumerate(("retract","extend"))},
        velocity_scale_rad_s=[s["selected"]["velocity_scale_rad_s"] for s in selection],velocity_selection=selection,transform_length_m=knots.tolist(),transforms=transforms.tolist(),
        maximum_rotation_mapping_check_error=max(errors),scope="native MuJoCo friction constraint supports a stationary torque band; velocity-weakening bound uses simulated CAD velocity",
        kinetic_sample_definition="200ms position slope; original wire-midpoint speed/direction and low-acceleration checks; static candidates remain40ms spans",
        caveats=["static90percentile is a candidate holding band, not independently measured breakaway friction","no new inertia/COM fit","driver ranges unverified","source checks already inspected in development"],adopted=False,learning_updates=0)
    (args.output/"stiction-fit.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(dict(velocity_scale_rad_s=result["velocity_scale_rad_s"],maximum_rotation_mapping_check_error=max(errors),coefficients=result["directions"]),indent=2))


def sweep_no_spring_dynamics():
    """Bounded passive damping/inertia hypotheses, scored under unchanged measured torque."""
    import itertools
    import time

    import mujoco
    import numpy as np
    import torch

    from scripts.agent.wheelleg_2027.replay_no_spring import LiveGeometry,digest

    p=argparse.ArgumentParser(description=sweep_no_spring_dynamics.__doc__);p.add_argument("--inputs",type=Path,required=True);p.add_argument("--fit",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--candidates",type=Path);p.add_argument("--dt",type=float,default=.0005);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    import warp as wp
    import mujoco_warp as mw
    manifest=json.loads((args.inputs/"manifest.json").read_text());fit=json.loads(args.fit.read_text());cases=manifest["cases"]
    with np.load(args.inputs/"inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    candidates=json.loads(args.candidates.read_text()) if args.candidates else [dict(added_armature_kgm2=i,added_damping_Nms=b) for i,b in itertools.product((0.,.03,.1,.3),(0.,2.,5.,10.,20.,40.))]
    branches=len(candidates);worlds=len(cases)*branches;dt=args.dt;steps=round(max(c["duration_s"] for c in cases)/dt);stride=round(.02/dt)
    model=mujoco.MjModel.from_binary_path(str(args.inputs/"fixed.mjb"));model.opt.timestep=dt
    active=[int(model.joint(n).dofadr[0]) for n in ("lf0","lf00")];motors=[model.actuator(n+"_motor").id for n in ("lf0","lf00")]
    active_joints=[model.joint(n).id for n in ("lf0","lf00")];active_q=[int(model.joint(n).qposadr[0]) for n in ("lf0","lf00")]
    elastic=all(c.get("bristle_stiffness_Nm_rad",0)>0 for c in candidates)
    if elastic:model.jnt_stiffness[active_joints]=100.
    model.dof_frictionloss[active]=1e-6;model.dof_solref[active]=[.002,1];model.dof_solimp[active]=[.999,.9999,.001,.5,2]
    armatures=np.tile(model.dof_armature,(worlds,1));dampings=np.tile(model.dof_damping,(worlds,1));inverseweights=np.tile(model.dof_invweight0,(worlds,1));cache={}
    for i,c in enumerate(candidates):armatures[i::branches,active]+=c["added_armature_kgm2"];dampings[i::branches,active]+=c["added_damping_Nms"]
    for i,c in enumerate(candidates):
        inertia=c["added_armature_kgm2"]
        if inertia not in cache:
            check=mujoco.MjModel.from_binary_path(str(args.inputs/"fixed.mjb"));check.dof_armature[active]+=inertia;mujoco.mj_setConst(check,mujoco.MjData(check));cache[inertia]=check.dof_invweight0.copy()
        inverseweights[i::branches]=cache[inertia]
    initial=np.repeat([inputs[f"c{i}_initial_qpos"] for i in range(len(cases))],branches,axis=0)
    velocity=np.repeat([inputs[f"c{i}_initial_qvel"] for i in range(len(cases))],branches,axis=0)
    source=np.zeros((steps,worlds,2),np.float32)
    for i,c in enumerate(cases):
        drive=inputs[f"c{i}_drive_Nm"];indices=np.minimum(np.floor(np.arange(steps)*dt/manifest["dt_s"]+1e-7).astype(int),len(drive)-1)
        source[:,i*branches:(i+1)*branches]=drive[indices,None]
    wp.init();started=time.monotonic()
    with wp.ScopedDevice("cuda:0"):
        gm=mw.put_model(model);gm.dof_armature=wp.array(armatures.astype(np.float32),dtype=wp.float32,device="cuda:0");gm.dof_damping=wp.array(dampings.astype(np.float32),dtype=wp.float32,device="cuda:0")
        gm.dof_invweight0=wp.array(inverseweights.astype(np.float32),dtype=wp.float32,device="cuda:0");gm.dof_frictionloss=wp.array(np.zeros((worlds,model.nv),np.float32),dtype=wp.float32,device="cuda:0")
        if elastic:
            stiffness=np.zeros((worlds,model.njnt),np.float32)
            for i,c in enumerate(candidates):stiffness[i::branches,active_joints]=c["bristle_stiffness_Nm_rad"]
            gm.jnt_stiffness=wp.array(stiffness,dtype=wp.float32,device="cuda:0");gm.qpos_spring=wp.array(initial.astype(np.float32),dtype=wp.float32,device="cuda:0")
        gd=mw.put_data(model,mujoco.MjData(model),nworld=worlds,nconmax=16,njmax=96);gd.qpos.assign(initial.astype(np.float32));gd.qvel.assign(velocity.astype(np.float32));mw.forward(gm,gd)
        live=LiveGeometry(model,gd);device=live.qvel.device;ctrl=wp.to_torch(gd.ctrl);external=wp.to_torch(gd.qfrc_applied);friction=wp.to_torch(gm.dof_frictionloss)
        drive=torch.tensor(source,device=device);knots=torch.tensor(fit["length_m"],device=device,dtype=torch.float32)
        ck=torch.tensor([fit["directions"][s]["kinetic_cad_Nm"] for s in ("retract","extend")],device=device,dtype=torch.float32)
        cs=torch.tensor([fit["directions"][s]["static_cad_Nm"] for s in ("retract","extend")],device=device,dtype=torch.float32)
        vs=torch.tensor(np.tile([c.get("velocity_scale_rad_s",fit["velocity_scale_rad_s"]) for c in candidates],(len(cases),1)),device=device,dtype=torch.float32);gravity_coeff=torch.tensor(fit["effective_gravity_coefficients"],device=device,dtype=torch.float32)
        kinetic_scale=torch.tensor(np.tile([c.get("kinetic_scale",[1.,1.]) for c in candidates],(len(cases),1)),device=device,dtype=torch.float32)
        direction=torch.tensor(np.repeat([int(c["direction"]=="伸腿") for c in cases],branches),device=device)
        if elastic:
            reference=wp.to_torch(gm.qpos_spring);stiffness=torch.tensor(np.tile([[c["bristle_stiffness_Nm_rad"]]*2 for c in candidates],(len(cases),1)),device=device,dtype=torch.float32)
            length=live.evaluate()[0];hi=torch.searchsorted(knots,length.contiguous()).clamp(1,len(knots)-1);lo=hi-1;fraction=((length-knots[lo])/(knots[hi]-knots[lo])).clamp(0,1)
            kinetic=ck[direction,lo]+fraction[:,None]*(ck[direction,hi]-ck[direction,lo]);stationary=cs[direction,lo]+fraction[:,None]*(cs[direction,hi]-cs[direction,lo]);kinetic=torch.minimum(kinetic*kinetic_scale,stationary)
            bound=kinetic+(stationary-kinetic)*torch.exp(-(live.qvel[:,active]/vs)**2)
            reference[:,active_q]=wp.to_torch(gd.qpos)[:,active_q]-bound*torch.sign(live.qvel[:,active])/stiffness
            initial_reference=reference.clone()
        with wp.ScopedCapture() as capture:mw.step(gm,gd);mw.kinematics(gm,gd)
        gd.qpos.assign(initial.astype(np.float32));gd.qvel.assign(velocity.astype(np.float32));gd.qacc_warmstart.zero_();gd.time.zero_()
        if elastic:reference.copy_(initial_reference)
        mw.forward(gm,gd)
        values=[];positions=[];peak_error=torch.zeros((),device=device);plastic_projection_increase=torch.zeros((),device=device);passive_error=torch.zeros((),device=device)
        damping_coeff=torch.tensor(dampings[:,active],device=device,dtype=torch.float32)
        for step in range(steps+1):
            length,phi,T,vlog,G,basis,ratio=live.evaluate()
            if step%stride==0:
                values.append(torch.stack((length,phi),dim=1).cpu().numpy());positions.append(wp.to_torch(gd.qpos).cpu().numpy().copy())
                if not np.isfinite(values[-1]).all():raise ValueError("Nonfinite dynamics hypothesis")
            if step==steps:break
            safe=ratio.clamp(-.999999,.999999);alpha_rate=-(1-(.21**2-.25**2)/length**2)/(2*.21*torch.sqrt(1-safe**2));length_rate=(vlog[:,0]-vlog[:,1])/(2*alpha_rate)
            direction=torch.where(length_rate>1e-4,1,torch.where(length_rate< -1e-4,0,direction))
            hi=torch.searchsorted(knots,length.contiguous()).clamp(1,len(knots)-1);lo=hi-1;fraction=((length-knots[lo])/(knots[hi]-knots[lo])).clamp(0,1)
            kinetic=ck[direction,lo]+fraction[:,None]*(ck[direction,hi]-ck[direction,lo]);stationary=cs[direction,lo]+fraction[:,None]*(cs[direction,hi]-cs[direction,lo])
            kinetic=torch.minimum(kinetic*kinetic_scale,stationary)
            bound=kinetic+(stationary-kinetic)*torch.exp(-(live.qvel[:,active]/vs)**2)
            if elastic:
                # 弹性摩擦应力只随模型自身位移更新；塑性滑移只释放储能。
                trial=stiffness*(wp.to_torch(gd.qpos)[:,active_q]-reference[:,active_q]);limited=torch.maximum(torch.minimum(trial,bound),-bound)
                plastic_projection_increase=torch.maximum(plastic_projection_increase,((limited**2-trial**2)/(2*stiffness)).max())
                reference[:,active_q]=wp.to_torch(gd.qpos)[:,active_q]-limited/stiffness
            else:friction[:,active]=bound
            ctrl.zero_();external.zero_();mapped=(T@drive[step,:,:,None]).squeeze(2);ctrl[:,motors]=mapped
            external[:,active]=G-(T@(basis@gravity_coeff)[:,:,None]).squeeze(2)
            expected_passive=-damping_coeff*live.qvel[:,active]
            if elastic:expected_passive=expected_passive-stiffness*(wp.to_torch(gd.qpos)[:,active_q]-reference[:,active_q])
            wp.capture_launch(capture.graph);peak_error=torch.maximum(peak_error,(wp.to_torch(gd.qfrc_actuator)[:,active]-mapped).abs().max())
            passive_error=torch.maximum(passive_error,(wp.to_torch(gd.qfrc_passive)[:,active]-expected_passive).abs().max())
            if step%1000==0:print("step",step,"/",steps,"elapsed",round(time.monotonic()-started,1),flush=True)
        measured=np.array(values).reshape(len(values),len(cases),branches,2);qpos=np.array(positions)
        if float(peak_error.cpu())>1e-5:raise ValueError("Measured motor input changed")
    errors=[]
    for c in cases:
        ref=inputs[f"c{c['index']}_reference"];n=len(ref);e=measured[:n,c["index"]]-ref[:,None];e[:,:,1]=(e[:,:,1]+np.pi)%(2*np.pi)-np.pi
        errors.append(dict(**c,length_rmse_mm=(np.sqrt(np.mean(e[:,:,0]**2,axis=0))*1000).tolist(),swing_rmse_deg=np.rad2deg(np.sqrt(np.mean(e[:,:,1]**2,axis=0))).tolist()))
    aggregate={}
    for role in ("fit","repeat_check","speed_check","diagnostic_only"):
        rows=[c for c in errors if c["role"]==role];length=np.sqrt(np.mean([np.array(c["length_rmse_mm"])**2 for c in rows],axis=0));swing=np.sqrt(np.mean([np.array(c["swing_rmse_deg"])**2 for c in rows],axis=0))
        aggregate[role]=[dict(**c,length_rmse_mm=float(length[i]),swing_rmse_deg=float(swing[i]),pose_score=float(length[i]**2+(swing[i]/.5)**2)) for i,c in enumerate(candidates)]
    best=int(np.argmin([c["pose_score"] for c in aggregate["fit"]]));np.savez_compressed(args.output/"trajectories.npz",measurements=measured,qpos=qpos,time_s=np.arange(len(values))*.02)
    result=dict(cases=errors,candidates=candidates,aggregate=aggregate,selected_by_fit_index=best,selected=candidates[best],dt_s=dt,
        input_sha256=digest(args.inputs/"inputs.npz"),fit_sha256=digest(args.fit),elapsed_s=time.monotonic()-started,device="MuJoCo Warp cuda:0",worlds=worlds,steps=steps,
        max_motor_input_error_Nm=float(peak_error.cpu()),learning_updates=0,closed_loop=False,adopted=False,
        scope="passive physical hypotheses, no target-pose correction; all cases start once; short windows do not select a final long-trajectory model")
    result["solver_inverse_weights_recomputed_for_inertia"]=True
    result["max_native_spring_damping_force_error_Nm"]=float(passive_error.cpu())
    result["window_type"]="initial2s_screen" if max(c["duration_s"] for c in cases)<=2 else "full_predefined16to31cm_domain"
    if elastic:
        result["elastic_friction"]=dict(law="native joint spring with plastic rest-position return; clip stored torque to velocity-dependent friction bound",initialization="steady sliding stress from measured initial velocity; no feedback torque balance offset",
            maximum_plastic_projection_energy_increase_J=float(plastic_projection_increase.cpu()),uses_log_pose_after_initialization=False)
    (args.output/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(dict(best=best,candidate=candidates[best],metrics={r:rows[best] for r,rows in aggregate.items()}),indent=2),flush=True)
