"""Separate controller-integral drift from passive-load hypotheses in the holding logs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import mujoco
from scipy.optimize import brentq

from scripts.agent.wheelleg_2027.closed_loop_hold import read_pair,leg_terms
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_spring_log import transmission
from scripts.agent.wheelleg_2027.release_static_hold import measure


def audit(args):
    args.output.mkdir(parents=True,exist_ok=False)
    stats=json.loads(args.statistics.read_text())
    control=json.loads((args.previous/"controller.json").read_text())
    cached={};results=[]
    with zipfile.ZipFile(stats["archive"]) as archive:
        root=next(n.rsplit("/",1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        for i,case in enumerate(control["cases"]):
            pair=read_pair(archive,root,stats,case["target_mm"])
            for side,data in zip(("left","right"),pair):
                s=0 if side=="left" else 1
                time=data["elapsed_ms"]/1000
                mask=(data["phase"]==3)&(time>=case["log_window_s"][0])&(time<=case["log_window_s"][1])
                length,rate,force,matrix,request=leg_terms(data,side)
                integral=data[side+"_integral_N"]
                error=data[side+"_target_m"]-length
                gains=case["validation"][s];kp,kd=gains["kp"],gains["kd"]
                p=kp*error;d=-kd*rate
                terms=np.stack((matrix[:,:,0]*p[:,None],matrix[:,:,0]*integral[:,None],matrix[:,:,0]*d[:,None]),axis=1)
                front,rear=("lf","lr") if s==0 else ("rf","rr")
                feedback=np.column_stack([data[m+"_feedback_torque_Nm"] for m in (front,rear)])
                t=time[mask];first=t<=t[0]+.5;last=t>=t[-1]-.5
                drift=lambda a:np.mean(a[mask][last],axis=0)-np.mean(a[mask][first],axis=0)
                result=dict(target_mm=case["target_mm"],side=side,source_window_s=case["log_window_s"],
                            measured_torque_delta_Nm=drift(feedback).tolist(),request_delta_Nm=drift(request).tolist(),
                            proportional_delta_Nm=drift(terms[:,0]).tolist(),integral_delta_Nm=drift(terms[:,1]).tolist(),
                            derivative_delta_Nm=drift(terms[:,2]).tolist(),
                            request_reconstruction_rmse_Nm=float(np.sqrt(np.mean((terms[mask].sum(1)-request[mask])**2))),
                            length_delta_mm=float(drift(length)*1000),initial_error_mm=float(np.mean(error[mask][first])*1000),
                            final_error_mm=float(np.mean(error[mask][last])*1000))
                results.append(result)
                for key,value in dict(time_s=t,length_m=length[mask],rate_m_s=rate[mask],error_m=error[mask],
                                      integral_N=integral[mask],torque_Nm=feedback[mask],request_Nm=request[mask],
                                      torque_terms_Nm=terms[mask],angles_rad=np.column_stack([data[m+"_angle_rad"][mask] for m in (front,rear)])).items():
                    cached[f"c{i}_{side}_{key}"]=value
            print("Audited torque trend",case["target_mm"],flush=True)
    np.savez_compressed(args.output/"holding-log.npz",**cached)
    (args.output/"audit.json").write_text(json.dumps(dict(cases=results,profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        source_archive_sha256=stats["archive_sha256"],window="original final 5s holding",meaning="PID decomposition explains command variation; it does not independently identify spring or friction"),indent=2,ensure_ascii=False)+"\n")


def prepare(args):
    profile=json.loads(args.profile.read_text())
    prior=Path("artifacts/2027_wheelleg/20261127-hip-friction-hold/final")
    controller=json.loads((args.previous/"controller.json").read_text())
    model=mujoco.MjModel.from_binary_path(str(prior/"candidate.mjb"))
    active=[int(model.joint(n).dofadr[0]) for n in ("lf0","lf00","rf0","rf00")]
    motors=[model.actuator(n+"_motor").id for n in ("lf0","lf00","rf0","rf00")]
    knees=[model.joint(n).id for n in ("lf1","rf1")]
    initial=[];checks=[]
    for case in controller["cases"]:
        with np.load(prior/f"target_{case['target_mm']}mm.npz") as z:
            pose=z["reference_qpos"][0].copy();drive=z["cad_motor_request_Nm"][0,2].copy()
        data=mujoco.MjData(model);data.qpos[:]=pose;data.qvel[:]=0.;data.ctrl[motors]=drive
        observed=measure(model,pose[None])[0]
        knee=pose[model.jnt_qposadr[knees]]
        conflict=bool(((knee<model.jnt_range[knees,0])|(knee>model.jnt_range[knees,1])).any())
        for s,side in enumerate(("left","right")):
            table=profile["passive_joint_load"]["sides"][side]
            for j in range(2):data.qfrc_applied[active[2*s+j]]=np.interp(observed[s,0],table["length_m"],np.array(table["passive_cad_torque_Nm"])[:,j])
        mujoco.mj_forward(model,data);base=data.qfrc_applied.copy();row=[];errors=[]
        for s,side in enumerate(("left","right")):
            length,phi=observed[s];angles=angles_at(length,phi)
            alpha=np.arccos((.21**2+length**2-.25**2)/(2*.21*length));height=np.sqrt(.25**2-.21**2*np.sin(alpha)**2)
            arm=.5*.21*np.sin(alpha)*(1+.21*np.cos(alpha)/height)
            radial=transmission(model,data,side,angles)@np.array([-arm,arm])
            kv=int(model.joint("lf1" if s==0 else "rf1").dofadr[0])
            def acceleration(force):
                data.qfrc_applied[:]=base
                data.qfrc_applied[active[2*s:2*s+2]]+=radial*force
                data.qacc_warmstart[:]=0.
                mujoco.mj_forward(model,data)
                return data.qacc[kv]
            if conflict:force=0.
            else:force=float(brentq(acceleration,-400.,400.,xtol=1e-6))
            row.append(force);errors.append(float(acceleration(force)))
        initial.append(row);checks.append(dict(target_mm=case["target_mm"],initial_axial_force_N=row,
                                              knee_acceleration_residual_rad_s2=errors,knee_conflict=conflict))
    resistance=profile["hip_resistance"]
    common=dict(frictionloss_Nm=resistance["frictionloss_Nm"],damping_Nms_rad=resistance["damping_Nms_rad"])
    candidates=[dict(label="保存的静态负载",**common,memory_stiffness_N_m=[0.,0.],memory_capacity_N=[0.,0.]),
                dict(label="仅起点平衡补偿",**common,memory_stiffness_N_m=[0.,0.],memory_capacity_N=[400.,400.])]
    candidates += [dict(label=f"K{k:g}_C{c:g}",**common,memory_stiffness_N_m=[k,k],memory_capacity_N=[c,c])
                   for k in (1e4,3e4,1e5,3e5,1e6) for c in (10.,20.,40.,80.)]
    result=dict(candidates=candidates,initial_axial_force_N=initial,initialization_checks=checks,
                profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
                initialization="radial static balance from the initial pose, initial controller request and frozen plant; no future log forces",
                memory_law="F_next=clip(F_previous-K*(L_next-L_previous),-capacity,+capacity)",
                fit_targets_mm=list(range(160,321,20)),validation_targets_mm=list(range(150,311,20)))
    (args.output/"memory-sweep.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(checks,indent=2))


def select(args):
    parameters=json.loads((args.output/"memory-sweep.json").read_text())
    result=json.loads((args.output/"sweep/report.json").read_text())
    measurements=[]
    for case in result["cases"]:
        with np.load(args.output/"sweep"/f"target_{case['target_mm']}mm.npz") as z:
            difference=z["model_torque_log_Nm"]-z["real_torque_feedback_Nm"][:,None]
            centered=difference-difference.mean(0,keepdims=True)
            trend=np.sqrt(np.mean(centered.reshape(251,-1,2,2)**2,axis=(0,3)))
            absolute=np.sqrt(np.mean(difference.reshape(251,-1,2,2)**2,axis=(0,3)))
            length=np.array(case["length_rmse_mm"]);angle=np.array(case["swing_rmse_deg"])
            score=trend**2+.25*absolute**2+(length/.5)**2+(angle/.5)**2
            measurements.append(dict(target_mm=case["target_mm"],score=score,trend=trend,absolute=absolute))
    fit=[m for m in measurements if m["target_mm"] in parameters["fit_targets_mm"]]
    score=np.mean([m["score"] for m in fit],axis=0)
    if not np.isfinite(score).all():raise ValueError("Nonfinite memory candidate")
    ids=[int(np.argmin(score[2:,s]))+2 for s in range(2)]
    chosen=dict(parameters["candidates"][0]);chosen["label"]="弹性滑移记忆候选"
    for key in ("memory_stiffness_N_m","memory_capacity_N"):
        chosen[key]=[parameters["candidates"][ids[s]][key][s] for s in range(2)]
    parameters["candidates"]=[parameters["candidates"][0],parameters["candidates"][1],chosen]
    parameters["selected_grid_indices"]=ids;parameters["fit_score_by_candidate_and_side"]=score.tolist()
    parameters["selection_rule"]="fit 9 targets only; centered torque MSE + .25*absolute torque MSE + (length/.5mm)^2 + (swing/.5deg)^2"
    (args.output/"memory-selected.json").write_text(json.dumps(parameters,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(chosen,indent=2,ensure_ascii=False))


def inverse(args):
    profile=json.loads(args.profile.read_text())
    controller=json.loads((args.previous/"controller.json").read_text())
    model=mujoco.MjModel.from_binary_path("artifacts/2027_wheelleg/20261127-hip-friction-hold/final/candidate.mjb")
    active=[int(model.joint(n).dofadr[0]) for n in ("lf0","lf00","rf0","rf00")]
    motors=[model.actuator(n+"_motor").id for n in ("lf0","lf00","rf0","rf00")]
    with np.load(args.previous/"controller-inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    with np.load(args.output/"holding-log.npz") as z:logs={k:z[k].copy() for k in z.files}
    cache={};cases=[]
    for i,case in enumerate(controller["cases"]):
        target=case["target_mm"]
        if target in (140,320,330):continue
        poses=inputs[f"c{i}_reference_qpos"][::5];values=measure(model,poses)
        baselines=[];observations=[];arms=[];feedback=[]
        for frame,pose in enumerate(poses):
            data=mujoco.MjData(model);data.qpos[:]=pose;data.qvel[:]=0.
            for s,side in enumerate(("left","right")):
                table=profile["passive_joint_load"]["sides"][side]
                data.qfrc_applied[active[2*s:2*s+2]]=[np.interp(values[frame,s,0],table["length_m"],np.array(table["passive_cad_torque_Nm"])[:,j]) for j in range(2)]
            mujoco.mj_forward(model,data);row=[];observed=[];arm_row=[];tau_row=[]
            for s,side in enumerate(("left","right")):
                length,phi=values[frame,s]
                alpha=np.arccos((.21**2+length**2-.25**2)/(2*.21*length));height=np.sqrt(.25**2-.21**2*np.sin(alpha)**2)
                arm=.5*.21*np.sin(alpha)*(1+.21*np.cos(alpha)/height)
                radial=transmission(model,data,side,angles_at(length,phi))@np.array([-arm,arm])
                kv=int(model.joint("lf1" if s==0 else "rf1").dofadr[0])
                def acceleration(force):
                    data.ctrl[:]=0.;data.ctrl[motors[2*s:2*s+2]]=radial*force
                    data.qacc_warmstart[:]=0.;mujoco.mj_forward(model,data)
                    return data.qacc[kv]
                base=float(brentq(acceleration,-600.,600.,xtol=1e-6))
                key=f"c{i}_{side}_";time=logs[key+"time_s"]
                t=case["log_window_s"][0]+frame*.1
                idx=abs(time-t)<=.05+1e-8
                tau=logs[key+"torque_Nm"][idx].mean(0) if frame else logs[key+"torque_Nm"][0]
                f=(tau[1]-tau[0])/(2*arm)
                row.append(base);observed.append(base-f);arm_row.append(arm);tau_row.extend(tau)
            baselines.append(row);observations.append(observed);arms.append(arm_row);feedback.append(tau_row)
        for key,value in dict(length_m=values[:,:,0],base_holding_force_N=baselines,residual_force_N=observations,
                              radial_arm_m=arms,feedback_torque_Nm=feedback).items():cache[f"c{i}_{key}"]=np.array(value)
        cases.append(dict(index=i,target_mm=target))
        print("Projected passive residual",target,flush=True)
    np.savez_compressed(args.output/"inverse-inputs.npz",**cache)
    (args.output/"inverse-manifest.json").write_text(json.dumps(dict(cases=cases,excluded_targets_mm=[140,320,330],
        time_s=(np.arange(51)*.1).tolist(),frame_dt_s=.1,physics_model="frozen candidate; radial static balance without future torque inputs",
        controller_identity="unresolved; inverse fit and open-loop replay use measured feedback torque, not PID reconstruction"),indent=2)+"\n")


def rollout_design(length,initial,tau,stiffness,degree):
    x=(length-.24)/.1;basis=np.stack([x**j for j in range(degree+1)],axis=-1)
    decay=np.exp(-.1/tau);frames,count=length.shape
    design=np.zeros((frames,count,degree+1));free=np.zeros((frames,count));free[0]=initial
    for t in range(1,frames):
        design[t]=decay*design[t-1]+(1-decay)*basis[t-1]
        free[t]=decay*free[t-1]-stiffness*tau*(1-decay)*(length[t]-length[t-1])/.1
    return design,free


def fit_relaxation(args):
    manifest=json.loads((args.output/"inverse-manifest.json").read_text())
    with np.load(args.output/"inverse-inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    cases=manifest["cases"]
    length=np.stack([inputs[f"c{c['index']}_length_m"] for c in cases],axis=1)
    residual=np.stack([inputs[f"c{c['index']}_residual_force_N"] for c in cases],axis=1)
    fit=np.array([j for j,c in enumerate(cases) if c["target_mm"] in range(160,301,20)])
    validation=np.array([j for j,c in enumerate(cases) if c["target_mm"] in range(150,311,20)])
    best=[];predictions=np.zeros_like(residual);rankings=[]
    for side in range(2):
        rows=[]
        for tau in (.5,1.,2.,4.,8.,16.):
            for stiffness in (0.,1e4,3e4,1e5,3e5):
                for degree in (1,2):
                    design,free=rollout_design(length[:,:,side],residual[0,:,side],tau,stiffness,degree)
                    reg=np.diag([0.]+[1.]*degree)
                    errors=[]
                    for held in fit:
                        keep=fit[fit!=held]
                        a=design[:,keep].reshape(-1,degree+1);y=(residual[:,:,side]-free)[:,keep].ravel()
                        beta=np.linalg.lstsq(np.concatenate((a,reg)),np.r_[y,np.zeros(degree+1)],rcond=None)[0]
                        err=design[:,held]@beta+free[:,held]-residual[:,held,side]
                        errors.append(np.mean(err**2))
                    a=design[:,fit].reshape(-1,degree+1);y=(residual[:,:,side]-free)[:,fit].ravel()
                    beta=np.linalg.lstsq(np.concatenate((a,reg)),np.r_[y,np.zeros(degree+1)],rcond=None)[0]
                    x=np.linspace(-.9,.7,101);eq=sum(beta[j]*x**j for j in range(degree+1))
                    if abs(eq).max()>100:continue
                    rows.append(dict(tau_s=tau,stiffness_N_m=stiffness,degree=degree,equilibrium_coefficients_N=beta.tolist(),
                                     fit_cv_rmse_N=float(np.sqrt(np.mean(errors)))))
        chosen=min(rows,key=lambda r:r["fit_cv_rmse_N"]);best.append(chosen);rankings.append(rows)
        design,free=rollout_design(length[:,:,side],residual[0,:,side],chosen["tau_s"],chosen["stiffness_N_m"],chosen["degree"])
        predictions[:,:,side]=design@np.array(chosen["equilibrium_coefficients_N"])+free
    np.savez_compressed(args.output/"inverse-predictions.npz",predicted_residual_N=predictions,observed_residual_N=residual,
                        targets_mm=[c["target_mm"] for c in cases],length_m=length)
    params=json.loads((args.output/"memory-sweep.json").read_text())
    base=params["candidates"][0];constant=params["candidates"][1]
    chosen=dict(base,label="松弛记忆候选",memory_stiffness_N_m=[c["stiffness_N_m"] for c in best],memory_capacity_N=[120.,120.],
                relaxation_time_s=[c["tau_s"] for c in best],equilibrium_coefficients_N=[c["equilibrium_coefficients_N"]+[0.]*(3-len(c["equilibrium_coefficients_N"])) for c in best])
    initial=np.zeros((20,2))
    for j,c in enumerate(cases):initial[c["index"]]=residual[0,j]
    params.update(candidates=[base,constant,chosen],initial_axial_force_N=initial.tolist(),fit_targets_mm=[cases[j]["target_mm"] for j in fit],
                  validation_targets_mm=[cases[j]["target_mm"] for j in validation],inverse_fit=best,inverse_rankings=rankings,
                  initialization="first measured feedback torque and initial pose only; future force is withheld from inverse forecasting",
                  law="dz/dt=-(z-z_eq(L))/tau-K*dL/dt; z_eq is a shared length polynomial per side",
                  status="candidate only; controller identity unresolved; evaluate open-loop dynamics and inverse torque forecast separately")
    (args.output/"relaxation-parameters.json").write_text(json.dumps(params,indent=2,ensure_ascii=False)+"\n")
    grid=[base,constant]
    for stiffness in (0.,1e4,3e4,1e5,3e5):
        pair=[min([row for row in rankings[s] if row["stiffness_N_m"]==stiffness],key=lambda row:row["fit_cv_rmse_N"]) for s in range(2)]
        grid.append(dict(base,label=f"松弛K{stiffness:g}",memory_stiffness_N_m=[stiffness]*2,memory_capacity_N=[120.]*2,
                         relaxation_time_s=[c["tau_s"] for c in pair],
                         equilibrium_coefficients_N=[c["equilibrium_coefficients_N"]+[0.]*(3-len(c["equilibrium_coefficients_N"])) for c in pair]))
    params["candidates"]=grid
    (args.output/"relaxation-grid.json").write_text(json.dumps(params,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(best,indent=2))


def calibrate(args):
    manifest=json.loads((args.output/"inverse-manifest.json").read_text())
    params=json.loads((args.output/"relaxation-grid.json").read_text())
    forward=json.loads((args.output/"open-grid/report.json").read_text())
    with np.load(args.output/"inverse-inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    cases=manifest["cases"];pool=params["candidates"]
    length=np.stack([inputs[f"c{c['index']}_length_m"] for c in cases],axis=1)
    residual=np.stack([inputs[f"c{c['index']}_residual_force_N"] for c in cases],axis=1)
    predicted=np.zeros((51,len(cases),len(pool),4))
    summaries=[]
    for branch,candidate in enumerate(pool):
        memory=np.zeros_like(residual)
        if branch==1:memory[:]=residual[0]
        elif branch>=2:
            for side in range(2):
                coefficients=candidate["equilibrium_coefficients_N"][side]
                design,free=rollout_design(length[:,:,side],residual[0,:,side],candidate["relaxation_time_s"][side],candidate["memory_stiffness_N_m"][side],2)
                memory[:,:,side]=design@np.array(coefficients)+free
        metrics=[]
        for j,case in enumerate(cases):
            i=case["index"];force=inputs[f"c{i}_base_holding_force_N"]-memory[:,j]
            arm=inputs[f"c{i}_radial_arm_m"]
            predicted[:,j,branch]=np.stack((-arm*force,arm*force),axis=-1).reshape(51,4)
            error=predicted[:,j,branch]-inputs[f"c{i}_feedback_torque_Nm"]
            centered=error-error.mean(0)
            fcase=next(c for c in forward["cases"] if c["target_mm"]==case["target_mm"])
            metrics.append(dict(target_mm=case["target_mm"],length_rmse_mm=fcase["length_rmse_mm"][branch],
                swing_rmse_deg=fcase["swing_rmse_deg"][branch],inverse_torque_rmse_Nm=np.sqrt(np.mean(error.reshape(51,2,2)**2,axis=(0,2))).tolist(),
                inverse_trend_rmse_Nm=np.sqrt(np.mean(centered.reshape(51,2,2)**2,axis=(0,2))).tolist()))
        summaries.append(metrics)
    score=[]
    for branch,metrics in enumerate(summaries):
        fit=[c for c in metrics if c["target_mm"] in params["fit_targets_mm"]]
        objective=np.mean([np.array(c["length_rmse_mm"])**2+np.array(c["swing_rmse_deg"])**2+np.array(c["inverse_torque_rmse_Nm"])**2 for c in fit],axis=0)
        score.append(objective)
    score=np.array(score);ids=[int(np.argmin(score[2:,s]))+2 for s in range(2)]
    selected=dict(pool[0],label="联合标定记忆候选")
    for key in ("memory_stiffness_N_m","memory_capacity_N","relaxation_time_s","equilibrium_coefficients_N"):
        selected[key]=[pool[ids[s]][key][s] for s in range(2)]
    params["candidates"]=[pool[0],pool[1],selected]
    params["selected_grid_indices"]=ids;params["joint_fit_scores"]=score.tolist()
    params["selection_rule"]="8 fit target lengths only: open-loop length/1mm and angle/1deg plus independent inverse torque/1Nm, equal squared weights"
    params["candidate_metrics"]=summaries
    (args.output/"joint-parameters.json").write_text(json.dumps(params,indent=2,ensure_ascii=False)+"\n")
    np.savez_compressed(args.output/"inverse-grid-predictions.npz",torque_Nm=predicted,targets_mm=[c["target_mm"] for c in cases])
    print(json.dumps(selected,indent=2,ensure_ascii=False))


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    params=json.loads((args.output/"joint-parameters.json").read_text())
    forward=json.loads((args.output/"final/report.json").read_text())
    manifest=json.loads((args.output/"inverse-manifest.json").read_text())
    assert forward["drive_mode"]=="measured_feedback_torque_open_loop" and not forward["torque_metrics_are_predictions"]
    with np.load(args.output/"inverse-inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    with np.load(args.output/"inverse-grid-predictions.npz") as z:prediction=z["torque_Nm"].copy()
    records=[];initial_error=0.;max_memory_energy_balance=-np.inf;peak_memory=0.
    for j,case in enumerate(manifest["cases"]):
        target=case["target_mm"];idx=case["index"]
        prior=prediction[:,j,0]
        constant=prediction[:,j,1]
        selected=np.column_stack([prediction[:,j,params["selected_grid_indices"][s],2*s:2*s+2] for s in range(2)])
        predicted=np.stack((prior,constant,selected),axis=1)
        real=inputs[f"c{idx}_feedback_torque_Nm"]
        error=predicted-real[:,None]
        centered=error-error.mean(0,keepdims=True)
        c=next(c for c in forward["cases"] if c["target_mm"]==target)
        drift=predicted[-5:].mean(0)-predicted[:5].mean(0)
        real_drift=real[-5:].mean(0)-real[:5].mean(0)
        records.append(dict(target_mm=target,length_rmse_mm=c["length_rmse_mm"],swing_rmse_deg=c["swing_rmse_deg"],
            inverse_torque_rmse_Nm=np.sqrt(np.mean(error.reshape(51,3,2,2)**2,axis=(0,3))).tolist(),
            centered_torque_rmse_Nm=np.sqrt(np.mean(centered.reshape(51,3,2,2)**2,axis=(0,3))).tolist(),
            predicted_torque_change_Nm=drift.tolist(),real_torque_change_Nm=real_drift.tolist()))
        with np.load(args.output/"final"/f"target_{target}mm.npz") as z:
            trace={k:z[k].copy() for k in z.files}
            assert all(np.isfinite(v).all() for v in trace.values())
            initial_error=max(initial_error,float(abs(trace["poses"][0]-trace["reference_qpos"][0]).max()))
            max_memory_energy_balance=max(max_memory_energy_balance,float(np.max(trace["memory_work_J"][2]+trace["memory_energy_change_J"][2])))
            peak_memory=max(peak_memory,float(abs(trace["memory_axial_force_N"][:,2]).max()))
        if target in (220,230):
            fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True)
            for side in range(2):
                axes[0,side].plot(trace["elapsed_s"],trace["log_measurements"][:,side,0]*1000,color="#2675b5",label="实机日志")
                axes[1,side].plot(trace["elapsed_s"],np.rad2deg(trace["log_measurements"][:,side,1]),color="#2675b5",label="实机日志")
                for b,color,label in ((2,"#d96b35","联合记忆候选"),):
                    axes[0,side].plot(trace["elapsed_s"],trace["model_measurements"][:,b,side,0]*1000,color=color,label=label)
                    axes[1,side].plot(trace["elapsed_s"],np.rad2deg(trace["model_measurements"][:,b,side,1]),color=color,label=label)
                for k in range(2):
                    ax=axes[k+2,side]
                    ax.plot(np.arange(51)*.1,real[:,2*side+k],color="#2675b5",label="实机反馈")
                    ax.plot(np.arange(51)*.1,prior[:,2*side+k],color="#999999",label="静态负载逆向预测")
                    ax.plot(np.arange(51)*.1,prediction[:,j,2,2*side+k],color="#c09a27",label="纯松弛逆向预测")
                    ax.plot(np.arange(51)*.1,selected[:,2*side+k],color="#d96b35",label="联合候选逆向预测")
                axes[0,side].set(title="左腿" if side==0 else "右腿",ylabel="开环腿长 / mm")
                axes[1,side].set(ylabel="开环摆角 / °")
                axes[2,side].set(ylabel="前髋逆向预测 / N·m")
                axes[3,side].set(ylabel="后髋逆向预测 / N·m",xlabel="保持窗口时间 / s")
            for ax in axes.flat:ax.grid(alpha=.2)
            axes[0,0].legend(fontsize=8);axes[2,0].legend(fontsize=7)
            fig.suptitle(f"{target/10:g}cm · 两项分开检验：上两行同实测力矩开环；下两行给定姿态作准静态力矩检验\n只有起点负载用于初始化记忆；后续力矩不是逆向预测的输入",fontsize=12)
            fig.tight_layout();fig.savefig(args.output/f"calibration_{target}mm.png",dpi=175);plt.close(fig)
    summaries={}
    for split,targets in (("fit",params["fit_targets_mm"]),("validation",params["validation_targets_mm"])):
        rows=[r for r in records if r["target_mm"] in targets]
        summaries[split]=dict(targets_mm=targets,**{key:np.sqrt(np.mean(np.array([r[key] for r in rows])**2,axis=0)).tolist()
              for key in ("length_rmse_mm","swing_rmse_deg","inverse_torque_rmse_Nm","centered_torque_rmse_Nm")})
    validation=summaries["validation"]
    trend=np.array(validation["centered_torque_rmse_Nm"])
    pose=np.array(validation["length_rmse_mm"])
    conclusion=dict(improves_open_loop_pose=(pose[2]<pose[0]).tolist(),improves_torque_curve_shape=(trend[2]<trend[0]).tolist(),
                    accepted_as_force_trend_calibration=bool((trend[2]<trend[0]).all()),
                    controller_identity="generic PID with zero limit clears I; calibration log contains an additional accumulating term; exact SYSID force path still unconfirmed",
                    original_saved_profile_unchanged=hashlib.sha256(args.profile.read_bytes()).hexdigest()==params["profile_sha256"],
                    original_profile_sha256=params["profile_sha256"],initial_qpos_max_error_rad=initial_error,
                    selected_memory_work_plus_energy_change_max_J=max_memory_energy_balance,memory_peak_N=peak_memory,
                    source_input_peak_Nm=forward["source_request_peak_Nm"],cad_input_peak_Nm=forward["cad_request_peak_Nm"],
                    learning_updates=0,formal_robot_acceptance=False)
    assert initial_error<1e-7 and max_memory_energy_balance<1e-4 and peak_memory<=120.00001
    assert conclusion["original_saved_profile_unchanged"]
    report_data=dict(summaries=summaries,cases=records,conclusion=conclusion,
                     limitations=["initial memory force uses the first feedback torque; initial load is conditioned, not independently predicted",
                                  "inverse evaluation uses measured pose as input and withholds future feedback torques",
                                  "static profile came from the same 20 trials; only new memory parameter selection uses 8 targets and checks 9 others",
                                  "14/33cm exceed current model limits; 32cm requires unusually large initial balancing force and is excluded from memory fitting"])
    (args.output/"calibration-report.json").write_text(json.dumps(report_data,indent=2,ensure_ascii=False)+"\n")
    # Show why the meaning of the configured integral limit must be checked in the actual SYSID path.
    with np.load(args.output/"holding-log.npz") as z:logs={k:z[k].copy() for k in z.files}
    controller=json.loads((args.previous/"controller.json").read_text())
    i=next(i for i,c in enumerate(controller["cases"]) if c["target_mm"]==220)
    fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True)
    for s,side in enumerate(("left","right")):
        key=f"c{i}_{side}_";t=logs[key+"time_s"]-logs[key+"time_s"][0];terms=logs[key+"torque_terms_Nm"][:,:,0]
        axes[0,s].plot(t,logs[key+"request_Nm"][:,0],label="记录的前髋请求矩",color="#2675b5")
        axes[0,s].plot(t,terms[:,0]+terms[:,2],label="只按PD重建",color="#999999")
        axes[0,s].plot(t,terms.sum(1),label="加上记录的累计力项",color="#d96b35",ls="--")
        for j,label in enumerate(("比例项","记录的累计力项","速度项")):axes[1,s].plot(t,terms[:,j]-terms[0,j],label=label)
        axes[0,s].set(title="左腿" if s==0 else "右腿",ylabel="前髋请求 / N·m")
        axes[1,s].set(ylabel="相对起点的分量变化 / N·m",xlabel="窗口时间 / s")
    for ax in axes.flat:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle("22cm日志请求分解 · 通用PID限幅配置不能替代标定专用轴向输出源码核对",fontsize=13)
    fig.tight_layout();fig.savefig(args.output/"controller_decomposition_220mm.png",dpi=170);plt.close(fig)
    print(json.dumps(report_data["summaries"],indent=2));print(json.dumps(conclusion,indent=2,ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("audit","prepare","select","inverse","fit","calibrate","report"))
    p.add_argument("--statistics",type=Path,default=Path("artifacts/2027_wheelleg/20261126-real-parameter-load/report.json"))
    p.add_argument("--previous",type=Path,default=Path("artifacts/2027_wheelleg/20261127-closed-loop-hold/final"))
    p.add_argument("--profile",type=Path,default=Path("resources/robots/2027_wheelleg/mjlab/calibrated_holding_profile.json"))
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();{"audit":audit,"prepare":prepare,"select":select,"inverse":inverse,"fit":fit_relaxation,"calibrate":calibrate,"report":report}[args.mode](args)


if __name__=="__main__":main()
