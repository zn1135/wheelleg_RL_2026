"""Independently import and inspect the left-only no-spring layout6121 handoff."""
import argparse
import csv
import hashlib
import json
import math
import io
from pathlib import Path
import shutil
import struct
import zipfile
import zlib

import numpy as np

SETS=(("01_5mms",.005,40000.,210.),("02_7p5mms_P60000I2000D150",.0075,30000.,150.),("03_10mms_P60000I2000D150",.01,30000.,150.))


def decode(raw):
    offsets=[];pos=0;footers=bad_crc=bad_layout=0
    while True:
        tail=raw.find(b"\x00\x00\x80\x7f",pos)
        if tail<0:break
        pos=tail+1;start=tail-160;footers+=1
        if start<0:continue
        if struct.unpack_from("<f",raw,start+152)[0]!=6121.:bad_layout+=1;continue
        low,high=struct.unpack_from("<2f",raw,start+144)
        if not (math.isfinite(low) and math.isfinite(high) and 0<=low<=65535 and 0<=high<=65535):bad_crc+=1;continue
        check=zlib.crc32(raw[start:start+144]+bytes(8)+raw[start+152:tail])
        if check!=(int(low)|(int(high)<<16)):bad_crc+=1;continue
        offsets.append(start);pos=tail+4
    starts=np.array(offsets,dtype=np.int64);frames=np.empty((len(starts),40),np.float32)
    boundaries=np.r_[0,np.flatnonzero(np.diff(starts)!=164)+1,len(starts)]
    for a,b in zip(boundaries[:-1],boundaries[1:]):
        if a<b:frames[a:b]=np.ndarray((b-a,40),dtype="<f4",buffer=raw,offset=int(starts[a]),strides=(164,4))
    finite=np.isfinite(frames).all(1)
    return frames[finite],dict(footer_candidates=footers,valid_frames=int(finite.sum()),bad_crc=bad_crc,bad_layout=bad_layout,
                              nonfinite_crc_valid_frames=int((~finite).sum()),unframed_bytes=len(raw)-len(starts)*164)


def geometry(raw):
    qf=raw[:,4].astype(float)+np.pi;qb=raw[:,8].astype(float)
    a=.21*np.column_stack((np.cos(qf),np.sin(qf)));b=.21*np.column_stack((np.cos(qb),np.sin(qb)))
    delta=b-a;n=np.linalg.norm(delta,axis=1)
    with np.errstate(invalid="ignore",divide="ignore"):
        h=np.sqrt(.25**2-n*n/4);p=(a+b)/2+h[:,None]*delta[:,::-1]*[-1,1]/n[:,None]
        length=np.linalg.norm(p,axis=1);theta=np.arctan2(p[:,1],p[:,0]);pa=np.arctan2((p-a)[:,1],(p-a)[:,0]);pb=np.arctan2((p-b)[:,1],(p-b)[:,0]);s=np.sin(pa-pb)
        af=-.21*np.sin(theta-pb)*np.sin(qf-pa)/s;ar=.21*np.sin(theta-pa)*np.sin(qb-pb)/s
        bf=.21*np.cos(theta-pb)*np.sin(qf-pa)/(length*s);br=-.21*np.cos(theta-pa)*np.sin(qb-pb)/(length*s)
        matrix=np.stack((np.column_stack((af,bf)),np.column_stack((ar,br))),axis=1);det=af*br-ar*bf
        axial=(br*raw[:,6]-bf*raw[:,10])/det;swing=(af*raw[:,10]-ar*raw[:,6])/det
        request_axial=(br*raw[:,7]-bf*raw[:,11])/det
    phi=(np.pi/2-theta+np.pi)%(2*np.pi)-np.pi
    valid=np.isfinite(matrix).all((1,2))&(n>1e-6)&(h>0)&(abs(s)>1e-6)&(abs(det)>1e-6)
    return dict(length_m=length,swing_rad=phi,jacobian=matrix,length_velocity_m_s=af*raw[:,5]+ar*raw[:,9],
                feedback_axial_N=axial,feedback_swing_Nm=swing,request_axial_N=request_axial,geometry_valid=valid)


def local_slope(time,value,window=.2):
    t=time-time[0];value=np.asarray(value)
    left=np.searchsorted(t,t-window/2);right=np.searchsorted(t,t+window/2,side="right")
    count=right-left
    def moving(x):
        c=np.r_[0.,np.cumsum(x,dtype=float)];return (c[right]-c[left])/count
    mt=moving(t);den=moving(t*t)-mt*mt
    if value.ndim==1:return np.divide(moving(t*value)-mt*moving(value),den,out=np.zeros_like(t),where=den>1e-12)
    return np.column_stack([local_slope(time,value[:,j],window) for j in range(value.shape[1])])


def import_data(args):
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(args.archive,args.output/"raw_handoff.zip")
    files=[];captures=[];bins={};archive_sha=hashlib.sha256(args.archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(args.archive) as archive:
        manifest=json.loads(archive.read("总包文件清单.json"))
        for entry in manifest:
            digest=hashlib.sha256();size=0
            with archive.open(entry["path"]) as stream:
                while chunk:=stream.read(4*1024*1024):digest.update(chunk);size+=len(chunk)
            if size!=entry["bytes"] or digest.hexdigest()!=entry["sha256"]:raise ValueError("Handoff checksum mismatch: "+entry["path"])
            files.append(entry)
            if Path(entry["path"]).suffix.lower() in (".md",".txt",".json",".c",".h",".py"):
                relative=Path(entry["path"])
                if relative.is_absolute() or ".." in relative.parts:raise ValueError("Unsafe archive member")
                target=args.output/"handoff"/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(archive.read(entry["path"]))
        for prefix,_,_,_ in SETS:
            names=sorted(n for n in archive.namelist() if n.startswith(prefix+"/") and n.endswith(".bin"))
            rows=[];last_board=None;epoch=0;epochs=[]
            for name in names:
                raw,quality=decode(archive.read(name))
                if len(raw)==0:raise ValueError("No CRC-valid6121 frames")
                if last_board is not None and raw[0,39]<last_board:epoch+=1
                reboot=np.r_[0,np.cumsum(np.diff(raw[:,39].astype(float))<0)]+epoch
                epochs.append(reboot);epoch=int(reboot[-1]);last_board=float(raw[-1,39]);rows.append(raw)
                captures.append(dict(source=name,dataset=prefix,**quality,first_board_ms=float(raw[0,39]),last_board_ms=float(raw[-1,39])))
                print("CRC decoded",name,len(raw),flush=True)
            data=np.concatenate(rows);epoch=np.concatenate(epochs);derived=geometry(data)
            np.savez_compressed(args.output/(prefix+".npz"),raw40=data,epoch=epoch,**derived)
            bins[prefix]=len(data)
    (args.output/"import-report.json").write_text(json.dumps(dict(archive_sha256=archive_sha,source_archive=str(args.archive),files_verified=files,captures=captures,
        dataset_rows=bins,controlled_side="left",spring_removed_sides=["left"],removed_assembly="whole cylinder and rod, user confirmed",
        right_spring_installed=True,right_excluded=True,source_code_review="SYSID owns axial_integral_force; generic PID integral_limit and max_output are not used for that accumulator",
        imported_code_executed=False,interpolation=False,learning_updates=0),indent=2,ensure_ascii=False)+"\n")


def analyze(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    overview=[];segments=[];curve_points=[]
    fig,axes=plt.subplots(3,2,figsize=(13,11),sharex=True)
    colors=("#2675b5","#df7f28","#41996a")
    for dataset_index,(prefix,speed,kp,kd) in enumerate(SETS):
        with np.load(args.output/(prefix+".npz")) as z:d={k:z[k].copy() for k in z.files}
        raw=d["raw40"];phase=raw[:,31].astype(int);half=raw[:,26].astype(int);trial=raw[:,33].astype(int);mask=raw[:,25].astype(np.int64)
        motor_ok=(((mask>>8)&15)==1)&(((mask>>12)&15)==1)
        fresh=((raw[:,20:22]>=0)&(raw[:,20:22]<=5000)).all(1)
        healthy=((mask&7)==7)&motor_ok&fresh&((mask&64)==0)&(abs(raw[:,[7,11]]).max(1)<49.9)&d["geometry_valid"]
        all_candidate=np.zeros(len(raw),bool);velocity=np.zeros((len(raw),2));acceleration=np.zeros_like(velocity);local_length_velocity=np.zeros(len(raw))
        runs=[]
        for epoch in np.unique(d["epoch"]):
            for tr in np.unique(trial[d["epoch"]==epoch]):
                active=(d["epoch"]==epoch)&(trial==tr)&(raw[:,24]==5)&(phase>0)
                if tr==0 or not active.any():continue
                ids=np.flatnonzero(active);t=raw[ids,30].astype(float)/1000
                runs.append(dict(epoch=int(epoch),trial=int(tr),rows=len(ids),start_s=float(t[0]),end_s=float(t[-1]),failure=bool((phase[ids]==6).any()),completed=bool((phase[ids]==5).any())))
                for h in range(6):
                    selected=active&(half==h)&(phase==3);index=np.flatnonzero(selected)
                    if not len(index):continue
                    time=raw[index,30].astype(float)/1000
                    if (np.diff(time)<=0).any():raise ValueError("Nonmonotonic active segment")
                    q=raw[index][:,[4,8]].astype(float);v=local_slope(time,q);a=local_slope(time,v)
                    vl=local_slope(time,d["length_m"][index]);velocity[index]=v;acceleration[index]=a;local_length_velocity[index]=vl
                    edge=(time>=time[0]+.25)&(time<=time[-1]-.25)
                    direction=-1 if h%2==0 else 1
                    il=np.searchsorted(time,time-.1);ir=np.searchsorted(time,time+.1,side="right")-1
                    coverage=time[ir]-time[il]
                    candidate=healthy[index]&edge&(coverage>=.18)&(vl*direction>speed*.5)&(abs(vl)<speed*1.5)&(abs(a).max(1)<=.5)
                    all_candidate[index]=candidate
                    expected=.19/speed-1.;duration=float(time[-1]-time[0]);complete=duration>=expected-.05
                    model_force=kp*(raw[index,28]-d["length_m"][index])+raw[index,34]+kd*(raw[index,27]-d["length_velocity_m_s"][index])
                    source_request=d["jacobian"][index,:,0]*model_force[:,None]
                    # Swing effort is an independent controlled channel; compare the axial projection only.
                    axial_error=model_force-d["request_axial_N"][index]
                    checked=healthy[index]
                    control_design=np.column_stack((raw[index,28]-d["length_m"][index],raw[index,27]-d["length_velocity_m_s"][index]))
                    control_gains=np.linalg.lstsq(control_design[checked],(d["request_axial_N"][index]-raw[index,34])[checked],rcond=None)[0]
                    row=dict(dataset=prefix,speed_mm_s=speed*1000,epoch=int(epoch),trial=int(tr),round=h//2+1,half=h,direction="收腿" if direction<0 else "伸腿",
                        phase3_duration_s=duration,expected_phase3_duration_s=expected,complete_constant_segment=complete,rows=len(index),healthy_fraction=float(healthy[index].mean()),
                        candidate_rows=int(candidate.sum()),candidate_fraction=float(candidate.mean()),filtered_joint_speed_p10_p50_p90_rad_s=np.quantile(abs(v[candidate]),[.1,.5,.9],axis=0).tolist() if candidate.any() else None,
                        mean_motion_mm_s=float(np.polyfit(time-time[0],d["length_m"][index],1)[0]*1000),
                        length_error_rmse_mm=float(np.sqrt(np.mean((d["length_m"][index]-raw[index,28])**2))*1000),
                        feedback_mean_Nm=raw[index][:,[6,10]].mean(0).tolist(),swing_range_deg=np.rad2deg([np.min(d["swing_rad"][index]),np.max(d["swing_rad"][index])]).tolist(),
                        axial_request_reconstruction_rmse_N=float(np.sqrt(np.mean(axial_error[checked]**2))),
                        source_effective_kp=kp,handoff_declared_kp=kp*2,source_ki=2000.,source_kd=kd,logged_request_fit_kp_kd=control_gains.tolist())
                    segments.append(row)
                    for bin_index in range(28,66):
                        center=(bin_index+.5)*.005
                        keep=candidate&(abs(d["length_m"][index]-center)<.0025)
                        if keep.sum()<10:continue
                        points=index[keep]
                        curve_points.append(dict(dataset=prefix,speed_mm_s=speed*1000,epoch=int(epoch),trial=int(tr),round=h//2+1,half=h,direction=row["direction"],bin=bin_index,
                            length_m=float(np.median(d["length_m"][points])),angle_rad=np.median(raw[points][:,[4,8]],axis=0).tolist(),
                            velocity_rad_s=np.median(velocity[points],axis=0).tolist(),acceleration_rad_s2=np.median(acceleration[points],axis=0).tolist(),
                            torque_Nm=np.median(raw[points][:,[6,10]],axis=0).tolist(),samples=len(points),complete_constant_segment=complete))
                    plot_ids=index[candidate][::20]
                    for motor in range(2):axes[dataset_index,motor].scatter(d["length_m"][plot_ids]*1000,raw[plot_ids,6+4*motor],s=3,alpha=.12,color=colors[h//2],marker="." if direction<0 else "x")
        np.savez_compressed(args.output/(prefix+"-selection.npz"),candidate=all_candidate,joint_velocity_estimate_rad_s=velocity,joint_acceleration_estimate_rad_s2=acceleration,length_velocity_estimate_m_s=local_length_velocity)
        overview.append(dict(dataset=prefix,total_rows=len(raw),active_runs=runs,phase_counts={str(int(p)):int((phase==p).sum()) for p in np.unique(phase)},
                             right_requested_torque_peak_Nm=float(abs(raw[:,[15,19]]).max()),geometry_invalid_rows=int((~d["geometry_valid"]).sum())))
        for motor in range(2):axes[dataset_index,motor].set(title=f"{speed*1000:g} mm/s · "+("左前髋" if motor==0 else "左后髋"),ylabel="反馈力矩 / N·m");axes[dataset_index,motor].grid(alpha=.2)
    for ax in axes[-1]:ax.set_xlabel("实际腿长 / mm")
    fig.suptitle("左腿整根气弹簧移除 · 三轮重复（蓝/橙/绿）· 点为收腿、叉为伸腿\n仅显示健康/低加速度候选；未将收伸平均直接当成纯重力或摩擦",fontsize=13)
    fig.tight_layout();fig.savefig(args.output/"left_no_spring_torque.png",dpi=165);plt.close(fig)
    (args.output/"analysis-report.json").write_text(json.dumps(dict(datasets=overview,segments=segments,bin_points=curve_points,
        candidate_filter=dict(phase=3,left_ready_geometry_and_enabled=True,max_feedback_age_us=5000,max_abs_joint_acceleration_rad_s2=.5,
            length_speed_abs_ratio=[.5,1.5],edge_trim_s=.25,derivative_estimator="200ms local linear regression on actual times; original frames unchanged"),
        scope="data import and candidate diagnostic only; no physical parameter adopted",left_assembly_removed=True,right_excluded=True,learning_updates=0),indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(overview,indent=2,ensure_ascii=False));print("phase3 segments",len(segments),flush=True)


def fit(args):
    from scipy.optimize import lsq_linear
    report=json.loads((args.output/"analysis-report.json").read_text())
    plan=dict(fit="5 and7.5mm/s rounds1,2",repeat_check="7.5mm/s round3",speed_check="10mm/s all3rounds",
        diagnostic_only="5mm/s round3, last extend incomplete",right_excluded=True,
        filters=dict(min_abs_centered_feedback_speed_rad_s=.011,min_abs_position_speed_estimate_rad_s=.015,
                     max_abs_velocity_derived_acceleration_rad_s2=1.,acceleration_window_s=.04),
        velocity_observation=dict(raw_preserved=True,physical_regressor="200ms position-derived velocity",wire_midpoint_correction_rad_s=45/4095,
                                  reason="12bit ±45rad/s quantization has a negative half-step bias; used only in offline physical-data screening"),
        model="tau = gradient[-g*(cA*Ay+cB*By+cP*Py)] + Fc*sign(omega) + b*omega",
        caveat="effective gravity moments, not a weighing/COM measurement; inverse quasi-static fit, no GPU dynamics acceptance")
    (args.output/"identification-plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    design=[];target=[];motor_index=[];groups=[];split=[];coverage=[];length_values=[];time_values=[];row_values=[]
    for prefix,speed,_,_ in SETS:
        with np.load(args.output/(prefix+".npz")) as z:d={k:z[k].copy() for k in z.files}
        with np.load(args.output/(prefix+"-selection.npz")) as z:selection={k:z[k].copy() for k in z.files}
        raw=d["raw40"];qf=raw[:,4].astype(float)+np.pi;qb=raw[:,8].astype(float);phi=d["swing_rad"];length=d["length_m"];jac=d["jacobian"]
        gravity=np.zeros((len(raw),2,3));gravity[:,0,0]=-9.81*.21*np.cos(qf);gravity[:,1,1]=-9.81*.21*np.cos(qb)
        gravity[:,:,2]=-9.81*(np.cos(phi)[:,None]*jac[:,:,0]-length[:,None]*np.sin(phi)[:,None]*jac[:,:,1])
        for segment in [c for c in report["segments"] if c["dataset"]==prefix]:
            ids=np.flatnonzero((d["epoch"]==segment["epoch"])&(raw[:,33]==segment["trial"])&(raw[:,26]==segment["half"])&(raw[:,31]==3))
            t=raw[ids,30].astype(float)/1000;feedback_speed=raw[ids][:,[5,9]].astype(float)+45/4095;accel=local_slope(t,feedback_speed,.04)
            base_mask=selection["candidate"][ids]
            # Choose observed snapshots only; no interpolated training samples.
            bucket=np.floor(t/.02).astype(np.int64);sample=np.r_[True,np.diff(bucket)>0]
            for motor in range(2):
                v=feedback_speed[:,motor];vp=selection["joint_velocity_estimate_rad_s"][ids,motor]
                keep=base_mask&sample&(abs(v)>.011)&(abs(vp)>.015)&(v*vp>0)&(abs(accel).max(1)<=1.)
                chosen=ids[keep];x=np.zeros((len(chosen),7));x[:,:3]=gravity[chosen,motor]
                x[:,3+motor]=np.sign(vp[keep]);x[:,5+motor]=vp[keep]
                if speed==.01:role="speed_check"
                elif speed==.0075 and segment["round"]==3:role="repeat_check"
                elif segment["round"]<=2 and segment["complete_constant_segment"]:role="fit"
                else:role="diagnostic_only"
                name=f"{prefix}/trial{segment['trial']}/round{segment['round']}/{segment['direction']}/motor{motor}"
                design.append(x);target.append(raw[chosen,6+4*motor].astype(float));motor_index.extend([motor]*len(chosen));groups.extend([name]*len(chosen));split.extend([role]*len(chosen))
                length_values.extend(d["length_m"][chosen]);time_values.extend(raw[chosen,30]/1000);row_values.extend(chosen)
                coverage.append(dict(segment=name,role=role,phase_rows=len(ids),candidate_rows=int(base_mask.sum()),fit_snapshots=len(chosen),
                    candidate_observed_50hz=int(np.sum(base_mask&sample)),fit_fraction_of_50hz_candidates=float(len(chosen)/max(1,np.sum(base_mask&sample))),
                    speed_range_rad_s=[float(v[keep].min()),float(v[keep].max())] if keep.any() else None))
    x=np.concatenate(design);y=np.concatenate(target);motor_index=np.array(motor_index);groups=np.array(groups);split=np.array(split)
    fit_mask=split=="fit";weights=np.ones(len(y))
    for group in np.unique(groups[fit_mask]):weights[(groups==group)&fit_mask]=1/np.sqrt(np.sum((groups==group)&fit_mask))
    results={}
    for label,columns in (("gravity_coulomb",[0,1,2,3,4]),("gravity_coulomb_viscous",list(range(7)))):
        xf=x[:,columns];solution=lsq_linear(xf[fit_mask]*weights[fit_mask,None],y[fit_mask]*weights[fit_mask],bounds=(0,np.inf),tol=1e-12)
        predicted=xf@solution.x;metrics={}
        for role in ("fit","repeat_check","speed_check","diagnostic_only"):
            metrics[role]={}
            for m in range(2):
                by_segment=[]
                for group in np.unique(groups[(split==role)&(motor_index==m)]):
                    mask=(groups==group)&(split==role)&(motor_index==m)
                    by_segment.append(float(np.mean((predicted[mask]-y[mask])**2)))
                metrics[role]["front" if m==0 else "rear"]=float(np.sqrt(np.mean(by_segment))) if by_segment else None
        results[label]=dict(coefficients=solution.x.tolist(),column_indices=columns,success=bool(solution.success),
            scaled_design_condition_number=float(np.linalg.cond(xf[fit_mask]*weights[fit_mask,None])),rmse_Nm=metrics)
    np.savez_compressed(args.output/"inverse-fit-inputs.npz",design=x,feedback_torque_Nm=y,motor=motor_index,group=groups,split=split,
                        length_m=length_values,time_s=time_values,raw_row_index=row_values)
    (args.output/"inverse-fit-report.json").write_text(json.dumps(dict(models=results,coverage=coverage,plan=plan,
        parameter_order=["effective_cA","effective_cB","effective_cP","front_coulomb_Nm","rear_coulomb_Nm","front_viscous_Nms_rad","rear_viscous_Nms_rad"],
        adopted=False,physics_forward_replay_performed=False,learning_updates=0),indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(results,indent=2))


def stribeck(args):
    from scipy.optimize import lsq_linear
    with np.load(args.output/"inverse-fit-inputs.npz") as z:d={k:z[k].copy() for k in z.files}
    x=d["design"];y=d["feedback_torque_Nm"];groups=d["group"];roles=d["split"];motor=d["motor"];train=roles=="fit"
    folds=np.array(["/".join(g.split("/")[:3]) for g in groups]);weights=np.ones(len(y))
    for group in np.unique(groups[train]):weights[(groups==group)&train]=1/np.sqrt(np.sum((groups==group)&train))
    results=[]
    for front_scale in (.03,.05,.1,.2):
        for rear_scale in (.03,.05,.1,.2):
            scales=np.array([front_scale,rear_scale]);v=np.where(motor==0,x[:,5],x[:,6]);sign=np.where(motor==0,x[:,3],x[:,4])
            extra=np.zeros((len(y),2));extra[np.arange(len(y)),motor]=sign*np.exp(-(v/scales[motor])**2)
            design=np.column_stack((x,extra));regularizer=np.diag([0.,0.,0.,0.,0.,.01,.01,.01,.01])
            def estimate(mask):
                a=np.concatenate((design[mask]*weights[mask,None],regularizer));b=np.r_[y[mask]*weights[mask],np.zeros(9)]
                return lsq_linear(a,b,bounds=(np.zeros(9),np.r_[np.full(7,np.inf),5.,5.]),tol=1e-10).x
            errors=[]
            for fold in np.unique(folds[train]):
                beta=estimate(train&(folds!=fold));test=train&(folds==fold)
                errors.append(float(np.mean((design[test]@beta-y[test])**2)))
            beta=estimate(train)
            results.append(dict(front_scale_rad_s=front_scale,rear_scale_rad_s=rear_scale,coefficients=beta.tolist(),fold_mse=errors,
                                cv_rmse_Nm=float(np.sqrt(np.mean(errors)))))
    best=min(results,key=lambda r:r["cv_rmse_Nm"])
    baseline_errors=[]
    for fold in np.unique(folds[train]):
        mask=train&(folds!=fold);test=train&(folds==fold)
        beta=lsq_linear(x[mask,:5]*weights[mask,None],y[mask]*weights[mask],bounds=(0,np.inf),tol=1e-12).x
        baseline_errors.append(float(np.mean((x[test,:5]@beta-y[test])**2)))
    threshold=np.mean(best["fold_mse"])+np.std(best["fold_mse"],ddof=1)/np.sqrt(len(best["fold_mse"]))
    v=np.where(motor==0,x[:,5],x[:,6]);sign=np.where(motor==0,x[:,3],x[:,4]);scales=np.array([best["front_scale_rad_s"],best["rear_scale_rad_s"]])
    extra=np.zeros((len(y),2));extra[np.arange(len(y)),motor]=sign*np.exp(-(v/scales[motor])**2)
    design=np.column_stack((x,extra));prediction=design@best["coefficients"];metrics={}
    for role in ("fit","repeat_check","speed_check","diagnostic_only"):
        metrics[role]={}
        for m in range(2):
            values=[]
            for group in np.unique(groups[(roles==role)&(motor==m)]):
                mask=(groups==group)&(roles==role)&(motor==m);values.append(np.mean((prediction[mask]-y[mask])**2))
            metrics[role]["front" if m==0 else "rear"]=float(np.sqrt(np.mean(values))) if values else None
    (args.output/"velocity-weakening-fit.json").write_text(json.dumps(dict(best=best,rmse_Nm=metrics,candidates=results,
        constant_coulomb_cv_rmse_Nm=float(np.sqrt(np.mean(baseline_errors))),
        preferred_by_one_standard_error="constant_coulomb" if np.mean(baseline_errors)<=threshold else "velocity_weakening",
        law="gravity(q)+sign(v)*(Fc+Fs_extra*exp(-(v/vs)^2))+b*v",selection="leave one complete dataset-round out, four training rounds only",
        limitations="static friction at zero is extrapolated; model is offline inverse diagnostic, not adopted and not GPU-validated",
        torque_units="firmware-decoded protocol Nm; independent hardware range check pending",learning_updates=0),indent=2)+"\n")
    print(json.dumps(dict(best=best,rmse_Nm=metrics),indent=2))


def cad(args):
    from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
    from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
    from scripts.agent.wheelleg_2027.replay_spring_log import transmission
    solver=StaticGeometry();weights=solver.model.body_mass.copy();removed=[]
    for i in range(solver.model.nbody):
        name=solver.model.body(i).name
        if name.startswith("left_spring"):
            removed.append(dict(body=name,model_mass_kg=float(weights[i])));weights[i]=0.
    rows=[]
    for length in (.16,.22,.30):
        angles=angles_at(length,.03);pose=solver.solve("left",angles)
        def derivative(epsilon):
            result=[]
            for j in range(2):
                delta=np.eye(2)[j]*epsilon
                minus=solver.solve("left",angles,pose["q"],pose["q"][:2]-delta)
                plus=solver.solve("left",angles,pose["q"],pose["q"][:2]+delta)
                result.append(float(np.sum(weights*(plus["com"][:,2]-minus["com"][:,2]))*9.81/(2*epsilon)))
            return np.array(result)
        g=derivative(1e-5);check=derivative(5e-6);np.testing.assert_allclose(g,check,atol=1e-4)
        solver.solve("left",angles,pose["q"])
        h7=np.linalg.solve(transmission(solver.model,solver.data,"left",angles),g)
        rows.append(dict(length_m=length,swing_rad=.03,cad_active_gravity_Nm=g.tolist(),log_coordinate_gravity_Nm=h7.tolist(),
                         derivative_difference_Nm=float(abs(g-check).max())))
    (args.output/"cad-gravity-audit.json").write_text(json.dumps(dict(removed_left_spring_components=removed,points=rows,
        removed_model_mass_kg=sum(r["model_mass_kg"] for r in removed),
        scope="potential-energy bookkeeping only; original model body masses are not mutated; no forward simulation",
        measured_mass_verified=False,source_robot_parameters="current CAD mass/COM, still requires independent physical verification"),indent=2)+"\n")
    print(json.dumps(rows,indent=2))


def summarize(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    report=json.loads((args.output/"analysis-report.json").read_text());ident=json.loads((args.output/"import-report.json").read_text())
    velocity_rows=[];csv_checks=[]
    with zipfile.ZipFile(args.output/"raw_handoff.zip") as archive:
        for prefix,speed,kp,kd in SETS:
            with np.load(args.output/(prefix+".npz")) as z:data=z["raw40"].copy();epoch=z["epoch"].copy()
            for segment in [s for s in report["segments"] if s["dataset"]==prefix]:
                selected=(epoch==segment["epoch"])&(data[:,33]==segment["trial"])&(data[:,26]==segment["half"])&(data[:,31]==3)
                d=data[selected];t=d[:,30].astype(float)/1000;dt=np.diff(t)
                for motor,c in enumerate((4,8)):
                    velocity_rows.append(dict(dataset=prefix,speed_mm_s=speed*1000,round=segment["round"],half=segment["half"],motor=motor,
                        position_mean_rate_rad_s=float((d[-1,c]-d[0,c])/(t[-1]-t[0])),
                        wire_velocity_time_mean_rad_s=float(np.sum(.5*(d[1:,c+1]+d[:-1,c+1])*dt)/(t[-1]-t[0]))))
            name=prefix+("/完整录制_6121.csv" if speed==.005 else "/完整试次_6121.csv")
            indices=np.arange(len(data)) if speed==.005 else np.flatnonzero((data[:,24]==5)&(data[:,33]==1)&(data[:,31]>0))
            count=checked=0;extra_rows=[]
            with archive.open(name) as stream:
                reader=csv.reader(io.TextIOWrapper(stream,encoding="utf-8-sig",newline=""));header=next(reader)
                if len(header)!=56 or header[38]!="layout":raise ValueError("Unexpected CSV6121 schema")
                for count,row in enumerate(reader,1):
                    if count==1:
                        first=np.array(row[:40],dtype=np.float32)
                        start=np.flatnonzero((data[indices,3]==first[3])&(data[indices,39]==first[39]))
                        if len(start)!=1:raise ValueError("CSV start identity is not unique in binary inputs")
                        indices=indices[int(start[0]):]
                    if count>len(indices):
                        value=np.array(row[:40],dtype="<f4");payload=value.tobytes();crc=zlib.crc32(payload[:144]+bytes(8)+payload[152:])
                        if crc!=(int(value[36])|(int(value[37])<<16)):raise ValueError("Extra CSV frame CRC failed")
                        if value[24]!=2 or value[31]!=0:raise ValueError("CSV contains active data absent from supplied BIN")
                        extra_rows.append(dict(sequence=int(value[3]),board_ms=int(value[39]),phase=int(value[31]),strategy=int(value[24])))
                        continue
                    if float(row[3])!=data[indices[count-1],3] or float(row[39])!=data[indices[count-1],39]:raise ValueError("CSV/BIN identity mismatch")
                    if (count-1)%1000==0:
                        if not np.array_equal(np.array(row[:40],dtype=np.float32),data[indices[count-1]]):raise ValueError("CSV/BIN snapshot mismatch")
                        checked+=1
            if count<len(indices):raise ValueError("CSV ends before the corresponding binary subset")
            csv_checks.append(dict(csv=name,rows=count,common_binary_rows=len(indices),first40_fields_checked_snapshots=checked,overlap_identity_match=True,
                                   complete_row_match=not extra_rows,extra_csv_idle_tail=extra_rows,extra_rows_used_for_fit=False,
                                   first_binary_row_index=int(indices[0]),note="5mm/s complete CSV corresponds to the second recording; earlier BIN is separately preserved" if speed==.005 else "full active trial subset"))
            print("Independent CSV/BIN crosscheck",prefix,count,flush=True)
    velocity_calibration=[]
    for m in range(2):
        rows=[r for r in velocity_rows if r["motor"]==m and r["speed_mm_s"]<10 and r["round"]<=2]
        a=np.array([[r["position_mean_rate_rad_s"],1.] for r in rows]);y=np.array([r["wire_velocity_time_mean_rad_s"] for r in rows]);coef=np.linalg.lstsq(a,y,rcond=None)[0]
        velocity_calibration.append(dict(motor=m,wire_rate_over_position_rate=float(coef[0]),wire_rate_bias_rad_s=float(coef[1]),
            fit_rmse_rad_s=float(np.sqrt(np.mean((a@coef-y)**2))),fit_scope="5 and7.5mm/s first2rounds only"))
    candidate=json.loads((args.output/"velocity-weakening-fit.json").read_text());coef=np.array(candidate["best"]["coefficients"])
    with np.load(args.output/"inverse-fit-inputs.npz") as z:fitdata={k:z[k].copy() for k in z.files}
    x=fitdata["design"];motor=fitdata["motor"];v=np.where(motor==0,x[:,5],x[:,6]);sign=np.where(motor==0,x[:,3],x[:,4]);scales=np.array([candidate["best"]["front_scale_rad_s"],candidate["best"]["rear_scale_rad_s"]])
    extra=np.zeros((len(v),2));extra[np.arange(len(v)),motor]=sign*np.exp(-(v/scales[motor])**2);prediction=np.column_stack((x,extra))@coef
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for m in range(2):
        selected=(fitdata["split"]=="speed_check")&(motor==m)
        axes[0,m].scatter(fitdata["feedback_torque_Nm"][selected],prediction[selected],s=7,alpha=.35,color="#2675b5")
        lower=min(fitdata["feedback_torque_Nm"][selected].min(),prediction[selected].min());upper=max(fitdata["feedback_torque_Nm"][selected].max(),prediction[selected].max())
        axes[0,m].plot([lower,upper],[lower,upper],"--",color="#888888");axes[0,m].set(title=("左前髋" if m==0 else "左后髋")+" · 保留10mm/s检查",xlabel="实测反馈力矩 / 协议N·m",ylabel="逆向模型预测 / 协议N·m")
        speed=np.linspace(.015,.25,200);friction=coef[3+m]+coef[7+m]*np.exp(-(speed/scales[m])**2)+coef[5+m]*speed
        axes[1,m].plot(speed,friction,color="#d97d2b",label="速度弱化候选")
        simple=json.loads((args.output/"inverse-fit-report.json").read_text())["models"]["gravity_coulomb"]["coefficients"][3+m]
        axes[1,m].axhline(simple,color="#888888",ls="--",label="常量库仑候选")
        axes[1,m].set(xlabel="实际关节速度绝对值 / rad/s",ylabel="运动阻力矩 / 协议N·m");axes[1,m].legend(fontsize=9)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle("左腿无弹簧 · 初步准静态逆向辨识\n仅拟合5/7.5mm/s前两轮；低速以下的静摩擦未独立测定，未做GPU自由回放",fontsize=13)
    fig.tight_layout();fig.savefig(args.output/"inverse_candidate_check.png",dpi=170);plt.close(fig)
    result=dict(csv_bin_crosschecks=csv_checks,velocity_mean_consistency=velocity_calibration,velocity_segment_statistics=velocity_rows,
        source_effective_gains=[dict(speed_mm_s=speed*1000,source_kp=kp,source_ki=2000,source_kd=kd,handoff_declared_kp=kp*2) for _,speed,kp,kd in SETS],
        confirmed_conditions=dict(robot_context="2027_wheelleg",controlled_side="left",spring_removed="whole cylinder and rod",chassis="rigidly fixed and approximately level",hip_motor="8009p (user); DM8009P inferred from frozen driver interface, exact variant not independently verified"),
        hardware_mapping=dict(source_position_max=3.14159,source_velocity_max=45.,source_torque_max=54.,source_torque_clamp=50.,driver_readback_verified=False,
            manufacturer_manual="https://doc.switch-science.com/media/files/0eacb9ba-85e6-4761-93df-92773000fddb.pdf",manual_scope="manufacturer says PMAX/VMAX/TMAX are configurable; model name does not prove the actual settings"),
        archive_sha256=ident["archive_sha256"],adopted=False,learning_updates=0)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("velocity_segment_statistics",)},indent=2,ensure_ascii=False))


def prepare_model(args):
    import xml.etree.ElementTree as ET
    import mujoco
    from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
    from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
    source=Path("resources/robots/2027_wheelleg/mjlab/wheelleg_2027.xml")
    tree=ET.parse(source);root=tree.getroot();root.find("compiler").set("meshdir",str((source.parent/"../meshes").resolve()))
    world=root.find("worldbody");base=world.find("body");removed_names=set();removed_bodies=[]
    original=mujoco.MjModel.from_xml_path(str(source))
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag=="body" and child.get("name")=="left_spring1":
                for node in child.iter():
                    if node.get("name"):removed_names.add(node.get("name"))
                    if node.tag=="body":removed_bodies.append(dict(body=node.get("name"),model_mass_kg=float(original.body(node.get("name")).mass[0])))
                parent.remove(child)
    if not removed_bodies:raise ValueError("Left gas spring assembly not found")
    removed_references=[]
    for section in ("equality","actuator","sensor"):
        element=root.find(section)
        if element is None:continue
        for node in list(element):
            if any(v in removed_names for k,v in node.attrib.items() if k!="name"):
                removed_references.append(dict(section=section,name=node.get("name")));element.remove(node)
    for node in list(base):
        if node.tag=="freejoint" or (node.tag=="joint" and node.get("type")=="free"):base.remove(node)
    base.set("pos","0 0 .8");base.set("quat","1 0 0 0")
    if root.find("keyframe") is not None:root.remove(root.find("keyframe"))
    output=args.output/"bare-left-model";output.mkdir(exist_ok=False)
    path=output/"fixed.xml";tree.write(path,encoding="unicode")
    model=mujoco.MjModel.from_xml_path(str(path))
    solver=StaticGeometry();solver.solve("left",angles_at(.22,.03));q=np.zeros(model.nq)
    for i in range(model.njnt):
        name=model.joint(i).name;q[model.jnt_qposadr[i]]=solver.data.qpos[solver.model.joint(name).qposadr[0]]
    keys=ET.SubElement(root,"keyframe");ET.SubElement(keys,"key",name="left_bare_22cm",qpos=" ".join(f"{v:.17g}" for v in q))
    tree.write(path,encoding="unicode");model=mujoco.MjModel.from_xml_path(str(path));data=mujoco.MjData(model);mujoco.mj_resetDataKeyframe(model,data,0);mujoco.mj_forward(model,data)
    gaps=[]
    for i in range(model.neq):
        # All current robot connect constraints use sites; inspect their initialized closure.
        if model.eq_objtype[i]==mujoco.mjtObj.mjOBJ_SITE:
            gaps.append(float(np.linalg.norm(data.site(int(model.eq_obj1id[i])).xpos-data.site(int(model.eq_obj2id[i])).xpos)))
    if gaps and max(gaps)>1e-7:raise ValueError("Bare-model initial closed chain failed")
    removed_mass=sum(b["model_mass_kg"] for b in removed_bodies)
    np.testing.assert_allclose(original.body_mass.sum()-model.body_mass.sum(),removed_mass,atol=1e-10)
    assert all(not model.body(i).name.startswith("left_spring") for i in range(model.nbody))
    assert any(model.body(i).name.startswith("right_spring") for i in range(model.nbody))
    mujoco.mj_saveModel(model,str(output/"fixed.mjb"));np.save(output/"initial_qpos.npy",q)
    (output/"structure-report.json").write_text(json.dumps(dict(source_xml_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),removed_bodies=removed_bodies,
        removed_references=removed_references,removed_nominal_model_mass_kg=removed_mass,model_total_mass_kg=float(model.body_mass.sum()),
        nq=model.nq,nv=model.nv,neq=model.neq,nu=model.nu,initial_loop_max_gap_m=max(gaps,default=0.),
        right_spring_structure_retained=True,base_fixed_level=True,keyframe="left_bare_22cm",
        scope="isolated structural fixture only; measured mass/COM not confirmed, friction not adopted, right force must be supplied by a runner, no GPU free replay performed"),indent=2,ensure_ascii=False)+"\n")
    print(output,model.nq,model.neq,removed_mass,flush=True)


def position_friction(args):
    from scipy import sparse
    from scipy.optimize import lsq_linear
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    with np.load(args.output/"inverse-fit-inputs.npz") as z:d={k:z[k].copy() for k in z.files}
    x=d["design"];y=d["feedback_torque_Nm"];length=d["length_m"];motor=d["motor"];groups=d["group"];roles=d["split"];train=roles=="fit"
    knots=np.arange(.14,.330001,.005);n=len(knots);hi=np.searchsorted(knots,length).clip(1,n-1);lo=hi-1;fraction=((length-knots[lo])/(knots[hi]-knots[lo])).clip(0,1)
    sign=np.where(motor==0,x[:,3],x[:,4]);rows=np.repeat(np.arange(len(y)),2);cols=np.column_stack((lo+motor*n,hi+motor*n)).ravel()
    values=np.column_stack((sign*(1-fraction),sign*fraction)).ravel()
    interpolation=sparse.csr_matrix((values,(rows,cols)),shape=(len(y),2*n))
    design=sparse.hstack((sparse.csr_matrix(x[:,:3]),interpolation,sparse.csr_matrix(x[:,5:7])),format="csr")
    second=sparse.diags((np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)),(0,1,2),shape=(n-2,n))
    penalty=sparse.hstack((sparse.csr_matrix((2*(n-2),3)),sparse.block_diag((second,second)),sparse.csr_matrix((2*(n-2),2))),format="csr")
    folds=np.array(["/".join(g.split("/")[:3]) for g in groups]);weights=np.ones(len(y))
    for group in np.unique(groups[train]):weights[(groups==group)&train]=1/np.sqrt(np.sum((groups==group)&train))
    def estimate(mask,strength):
        a=sparse.vstack((design[mask].multiply(weights[mask,None]),np.sqrt(strength)*penalty),format="csr")
        b=np.r_[y[mask]*weights[mask],np.zeros(penalty.shape[0])]
        solution=lsq_linear(a,b,bounds=(0,np.inf),tol=1e-9,lsmr_tol=1e-11,max_iter=100)
        if not solution.success:raise ValueError("Position-friction constrained fit did not converge")
        return solution.x
    candidates=[]
    for strength in (.0001,.001,.01,.1,1.):
        errors=[]
        for fold in np.unique(folds[train]):
            beta=estimate(train&(folds!=fold),strength);mask=train&(folds==fold)
            errors.append(float(np.mean((design[mask]@beta-y[mask])**2)))
        candidates.append(dict(smoothing_lambda=strength,fold_mse=errors,cv_mse=float(np.mean(errors))))
    minimum=min(candidates,key=lambda c:c["cv_mse"]);threshold=minimum["cv_mse"]+np.std(minimum["fold_mse"],ddof=1)/np.sqrt(4)
    selected=max((c for c in candidates if c["cv_mse"]<=threshold),key=lambda c:c["smoothing_lambda"])
    beta=estimate(train,selected["smoothing_lambda"]);prediction=design@beta;metrics={}
    for role in ("fit","repeat_check","speed_check","diagnostic_only"):
        metrics[role]={}
        for m in range(2):
            errors=[]
            for group in np.unique(groups[(roles==role)&(motor==m)]):
                mask=(groups==group)&(roles==role)&(motor==m);errors.append(float(np.mean((prediction[mask]-y[mask])**2)))
            metrics[role]["front" if m==0 else "rear"]=float(np.sqrt(np.mean(errors))) if errors else None
    result=dict(length_m=knots.tolist(),front_coulomb_Nm=beta[3:3+n].tolist(),rear_coulomb_Nm=beta[3+n:3+2*n].tolist(),
        effective_gravity_coefficients=beta[:3].tolist(),viscous_Nms_rad=beta[-2:].tolist(),selected_smoothing=selected,
        cv_candidates=candidates,rmse_Nm=metrics,adopted=False,frame="H7 logged hip coordinates; cannot directly assign CAD joint coefficients",
        scope="left no-spring, measured swing angles near zero; moving-friction inverse candidate, not static breakaway identification",
        limitations="length is a configuration proxy within these scans; effect may depend on actual joint posture/load, not transferable to old large-swing spring holds without matching",
        gpu_free_replay_performed=False,learning_updates=0)
    (args.output/"position-friction-fit.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(args.output/"position-friction-prediction.npz",predicted_torque_Nm=prediction)
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for m in range(2):
        for direction,color in (("收腿","#2675b5"),("伸腿","#2c9a9b")):
            mask=(roles=="speed_check")&(motor==m)&np.array([direction in g for g in groups])
            axes[0,m].scatter(length[mask]*1000,y[mask],s=6,alpha=.25,color=color,label=direction+"实测")
            axes[0,m].scatter(length[mask]*1000,prediction[mask],s=6,alpha=.35,color="#de7c29",label=direction+"预测")
        axes[0,m].set(title=("左前髋" if m==0 else "左后髋")+" · 保留10mm/s检查",xlabel="实际腿长 / mm",ylabel="反馈/预测力矩 / 协议N·m");axes[0,m].legend(fontsize=8)
        resistance=beta[3+m*n:3+(m+1)*n]
        axes[1,m].plot(knots*1000,resistance,"o-",ms=3,color="#de7c29",label="位置相关运动阻力候选")
        axes[1,m].set(xlabel="实际腿长 / mm",ylabel="方向阻力幅值 / 协议N·m");axes[1,m].legend(fontsize=8)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle("左腿无气弹簧 · 非负位置相关阻力查表\n仅用5/7.5mm/s前两轮拟合，10mm/s不参与系数/平滑参数选择；未作GPU自由回放",fontsize=12)
    fig.tight_layout();fig.savefig(args.output/"position_friction_candidate.png",dpi=170);plt.close(fig)
    print(json.dumps(dict(smoothing=selected["smoothing_lambda"],viscous=beta[-2:].tolist(),rmse_Nm=metrics),indent=2))


def hold_check(args):
    result=[]
    for prefix,speed,_,_ in SETS:
        with np.load(args.output/(prefix+".npz")) as z:
            raw=z["raw40"];mask=(raw[:,31]==5)&(raw[:,24]==5)&(raw[:,33]>0)
            data=raw[mask];length=z["length_m"][mask]
        if not len(data):
            result.append(dict(dataset=prefix,completed_hold_present=False));continue
        time=data[:,30].astype(float)/1000;windows={}
        # 首末各一秒只比较均值，不把零速量化或控制器积分变化解释成摩擦。
        for label,selected in (("first_1s",time<time[0]+1),("last_1s",time>time[-1]-1)):
            windows[label]=dict(length_mm=float(length[selected].mean()*1000),
                feedback_torque_Nm=data[selected][:,[6,10]].mean(0,dtype=float).tolist(),
                request_torque_Nm=data[selected][:,[7,11]].mean(0,dtype=float).tolist(),
                integral_force_N=float(data[selected,34].mean(dtype=float)))
        result.append(dict(dataset=prefix,completed_hold_present=True,duration_s=float(time[-1]-time[0]),snapshots=len(data),**windows))
    report=dict(holds=result,units="firmware-decoded protocol units; actual driver range readback pending",
        scope="33cm completion holds only; does not test the old spring-equipped 22cm hold",adopted=False)
    (args.output/"completed-hold-check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("import","analyze","fit","stribeck","cad","summarize","prepare-model","position-friction","hold-check"));p.add_argument("--archive",type=Path);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();{"import":import_data,"analyze":analyze,"fit":fit,"stribeck":stribeck,"cad":cad,"summarize":summarize,"prepare-model":prepare_model,"position-friction":position_friction,"hold-check":hold_check}[args.mode](args)


if __name__=="__main__":main()
