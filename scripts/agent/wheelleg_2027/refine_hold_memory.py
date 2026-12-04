"""Refine passive stress release with force-trend scoring and pose nonregression gates."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import os
import shutil

import numpy as np
import mujoco
from scipy.optimize import brentq
from scripts.agent.wheelleg_2027.closed_loop_hold import read_pair
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_spring_log import transmission
from scripts.agent.wheelleg_2027.release_static_hold import measure

PRIOR=Path("artifacts/2027_wheelleg/20261127-holding-torque-trend")
PROFILE=Path("resources/robots/2027_wheelleg/mjlab/calibrated_holding_profile.json")


def design_rollout(length,initial,parameters,side):
    dt=.1;tau=parameters["relaxation_time_s"][side];stiffness=parameters["memory_stiffness_N_m"][side]
    distance=parameters.get("memory_release_distance_m",[1e30]*2)[side]
    retention=parameters.get("memory_release_retention",[1.]*2)[side]
    x=(length-.24)/.1;basis=np.stack((np.ones_like(x),x),axis=-1)
    frames,count=length.shape;matrix=np.zeros((frames,count,2));free=np.zeros_like(length);free[0]=initial
    anchor=length[0].copy();fraction=-np.expm1(-dt/tau)
    for t in range(1,frames):
        matrix[t]=(1-fraction)*matrix[t-1]+fraction*basis[t-1]
        free[t]=(1-fraction)*free[t-1]-stiffness*tau*fraction/dt*(length[t]-length[t-1])
        release=abs(length[t]-anchor)>=distance
        matrix[t,release]=retention*matrix[t,release]+(1-retention)*basis[t,release]
        free[t,release]*=retention;anchor[release]=length[t,release]
    return matrix,free


def torque_from_memory(inputs,cases,memory):
    result=np.zeros((51,len(cases),4))
    for j,c in enumerate(cases):
        i=c["index"];force=inputs[f"c{i}_base_holding_force_N"]-memory[:,j]
        arm=inputs[f"c{i}_radial_arm_m"]
        result[:,j]=np.stack((-arm*force,arm*force),axis=-1).reshape(51,4)
    return result


def prepare(args):
    args.output.mkdir(parents=True,exist_ok=False)
    params=json.loads((PRIOR/"joint-parameters.json").read_text())
    manifest=json.loads((PRIOR/"inverse-manifest.json").read_text())
    with np.load(PRIOR/"inverse-inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    cases=manifest["cases"];base=params["candidates"][2]
    length=np.stack([inputs[f"c{c['index']}_length_m"] for c in cases],axis=1)
    residual=np.stack([inputs[f"c{c['index']}_residual_force_N"] for c in cases],axis=1)
    arms=np.stack([inputs[f"c{c['index']}_radial_arm_m"] for c in cases],axis=1)
    fit=np.array([j for j,c in enumerate(cases) if c["target_mm"] in params["fit_targets_mm"]])
    rankings=[]
    for side in range(2):
        rows=[];old_beta=np.array(base["equilibrium_coefficients_N"][side][:2])
        for distance,retention in [(1e30,1.)]+[(d,r) for d in (2e-5,4e-5,6e-5,8e-5,1.2e-4,1.6e-4,2.4e-4)
                                                   for r in (0.,.25,.5,.75,.9,.95)]:
            candidate=dict(base,memory_release_distance_m=[distance]*2,memory_release_retention=[retention]*2)
            matrix,free=design_rollout(length[:,:,side],residual[0,:,side],candidate,side)
            def estimate(indices):
                a=matrix[:,indices]*arms[:,indices,side,None]
                y=(residual[:,:,side]-free)[:,indices]*arms[:,indices,side]
                centered_a=a-a.mean(0);centered_y=y-y.mean(0)
                drift_a=(a[-5:].mean(0)-a[:5].mean(0))*np.sqrt(51)
                drift_y=(y[-5:].mean(0)-y[:5].mean(0))*np.sqrt(51)
                design=np.concatenate((.5*a.reshape(-1,2),centered_a.reshape(-1,2),drift_a,.03*np.eye(2)))
                target=np.r_[.5*y.ravel(),centered_y.ravel(),drift_y,.03*old_beta]
                return np.linalg.lstsq(design,target,rcond=None)[0]
            losses=[]
            for held in fit:
                beta=estimate(fit[fit!=held])
                error=(matrix[:,held]@beta+free[:,held]-residual[:,held,side])*arms[:,held,side]
                centered=error-error.mean();drift=error[-5:].mean()-error[:5].mean()
                losses.append(np.mean(centered**2)+.5*drift**2+.2*np.mean(error**2))
            beta=estimate(fit);eq=beta[0]+beta[1]*np.linspace(-.9,.7,101)
            if abs(eq).max()>80:continue
            if base["memory_stiffness_N_m"][side]+beta[1]/.1<=0:continue
            rows.append(dict(distance_m=distance,retention=retention,equilibrium_coefficients_N=[*beta,0.],
                             cv_score=float(np.mean(losses))))
        rankings.append(sorted(rows,key=lambda row:row["cv_score"]))
    count=min(map(len,rankings));candidates=[dict(base,label="上一版橙色模型")]
    for rank in range(count):
        pair=[rankings[s][rank] for s in range(2)]
        candidates.append(dict(base,label=f"应力释放候选{rank+1:02d}",memory_release_distance_m=[p["distance_m"] for p in pair],
            memory_release_retention=[p["retention"] for p in pair],equilibrium_coefficients_N=[p["equilibrium_coefficients_N"] for p in pair]))
    params["candidates"]=candidates
    params["release_rankings"]=rankings
    params["source_prior_parameters_sha256"]=hashlib.sha256((PRIOR/"joint-parameters.json").read_bytes()).hexdigest()
    params["selection_protocol"]=dict(fit_targets_mm=params["fit_targets_mm"],regression_targets_mm=params["validation_targets_mm"],
        pose_tolerances=dict(length_mm=.005,swing_deg=.002),
        guard="each fitting case and aggregate must not regress beyond numerical tolerances; fixed regression set evaluated after freezing",
        force_objective="centered torque MSE + 0.5*first-last change error squared + 0.2*absolute torque MSE",
        caveat="the nine regression lengths have been inspected in earlier development; not a fresh independent test set")
    (args.output/"release-sweep.json").write_text(json.dumps(params,indent=2,ensure_ascii=False)+"\n")
    predicted=np.zeros((51,len(cases),len(candidates),4));metrics=[]
    actual=np.stack([inputs[f"c{c['index']}_feedback_torque_Nm"] for c in cases],axis=1)
    for branch,p in enumerate(candidates):
        memory=np.zeros_like(residual)
        for side in range(2):
            matrix,free=design_rollout(length[:,:,side],residual[0,:,side],p,side)
            memory[:,:,side]=matrix@np.array(p["equilibrium_coefficients_N"][side][:2])+free
        predicted[:,:,branch]=torque_from_memory(inputs,cases,memory)
        error=predicted[:,:,branch]-actual;centered=error-error.mean(0,keepdims=True)
        drift=error[-5:].mean(0)-error[:5].mean(0)
        metrics.append(dict(absolute_rmse_Nm=np.sqrt(np.mean(error.reshape(51,len(cases),2,2)**2,axis=(0,3))).tolist(),
                            centered_rmse_Nm=np.sqrt(np.mean(centered.reshape(51,len(cases),2,2)**2,axis=(0,3))).tolist(),
                            change_error_Nm=np.sqrt(np.mean(drift.reshape(len(cases),2,2)**2,axis=2)).tolist()))
    np.savez_compressed(args.output/"inverse-predictions.npz",torque_Nm=predicted,targets_mm=[c["target_mm"] for c in cases])
    (args.output/"inverse-metrics.json").write_text(json.dumps(dict(cases=cases,candidates=metrics),indent=2)+"\n")
    # The baseline uses the same 100ms inverse protocol as the prior report.
    with np.load(PRIOR/"inverse-grid-predictions.npz") as z:
        expected=np.column_stack([z["torque_Nm"][:,:,params["selected_grid_indices"][s],2*s:2*s+2].reshape(51,-1,2) for s in range(2)]).reshape(51,len(cases),4)
    # Check explicitly per side to avoid mixing case and joint axes.
    for s in range(2):
        with np.load(PRIOR/"inverse-grid-predictions.npz") as z:old=z["torque_Nm"][:,:,params["selected_grid_indices"][s],2*s:2*s+2]
        np.testing.assert_allclose(predicted[:,:,0,2*s:2*s+2],old,atol=1e-9)
    print("Frozen",len(candidates),"stress-release candidates; same baseline inverse prediction verified",flush=True)


def select(args):
    prefix=args.family
    params=json.loads((args.output/(prefix+"-sweep.json")).read_text())
    forward=json.loads((args.output/(prefix+"-sweep")/"report.json").read_text())
    metrics_path=args.output/(prefix+"-inverse-metrics.json")
    if not metrics_path.exists() and prefix=="release":metrics_path=args.output/"inverse-metrics.json"
    inverse=json.loads(metrics_path.read_text())
    targets=set(params["fit_targets_mm"]+params["validation_targets_mm"])
    fits=[c for c in forward["cases"] if c["target_mm"] in targets]
    pose_stages=[[c for c in fits if c["target_mm"] in params["fit_targets_mm"]],
                 [c for c in fits if c["target_mm"] in params["validation_targets_mm"]]]
    if args.early_report:
        early_forward=json.loads(args.early_report.read_text())
        if len(early_forward["candidates"])!=len(params["candidates"]):raise ValueError("Early sweep candidate count differs")
        pose_stages.append([c for c in early_forward["cases"] if c["target_mm"] in targets])
    indices=[j for j,c in enumerate(inverse["cases"]) if c["target_mm"] in params["fit_targets_mm"]]
    eligible=[];scores=[];chosen=[]
    for side in range(2):
        ok=[];cost=[]
        for b in range(len(params["candidates"])):
            per_case=all(c["length_rmse_mm"][b][side]<=c["length_rmse_mm"][0][side]+.05 and c["swing_rmse_deg"][b][side]<=c["swing_rmse_deg"][0][side]+.02 for stage in pose_stages for c in stage)
            aggregate=all(np.sqrt(np.mean([c[key][b][side]**2 for c in stage]))<=np.sqrt(np.mean([c[key][0][side]**2 for c in stage]))+tol
                          for stage in pose_stages for key,tol in (("length_rmse_mm",.005),("swing_rmse_deg",.002)))
            pose_ok=aggregate and (per_case or args.policy=="aggregate")
            m=inverse["candidates"][b]
            error=np.array(m["centered_rmse_Nm"])[indices,side]
            change=np.array(m["change_error_Nm"])[indices,side]
            absolute=np.array(m["absolute_rmse_Nm"])[indices,side]
            cost.append(float(np.mean(error**2+.5*change**2+.2*absolute**2)))
            if pose_ok:ok.append(b)
        if not ok:raise ValueError("Baseline failed its own nonregression check")
        if args.policy=="aggregate":
            minimum=min(cost[b] for b in ok)
            near=[b for b in ok if cost[b]<=minimum*1.01+1e-12]
            pose_cost=lambda b:sum(np.mean([c[key][b][side]**2 for c in stage])/scale**2 for stage in pose_stages for key,scale in (("length_rmse_mm",.5),("swing_rmse_deg",.2)))
            chosen.append(min(near,key=pose_cost))
        else:chosen.append(min(ok,key=lambda b:cost[b]))
        eligible.append(ok);scores.append(cost)
    best=dict(params["candidates"][0],label="历史初态双时标优化" if args.family=="split" else "优化双支路记忆候选" if args.family=="secondary" else "优化应力释放候选")
    if args.family=="conditioned":keys=("secondary_stiffness_N_m","secondary_time_s","secondary_equilibrium_N","secondary_initial_feature_coefficients_N")
    elif args.family=="split":keys=("memory_stiffness_N_m","relaxation_time_s","equilibrium_coefficients_N","secondary_stiffness_N_m","secondary_time_s","secondary_equilibrium_N")
    else:keys=("secondary_stiffness_N_m","secondary_time_s","secondary_equilibrium_N") if args.family=="secondary" else ("memory_release_distance_m","memory_release_retention","equilibrium_coefficients_N")
    for key in keys:
        fallback=[1e30]*2 if key=="memory_release_distance_m" else [1.]*2
        if key=="equilibrium_coefficients_N":fallback=params["candidates"][0][key]
        if key=="secondary_stiffness_N_m":fallback=[0.,0.]
        if key=="secondary_time_s":fallback=[1.,1.]
        if key=="secondary_equilibrium_N":fallback=[[0.,0.,0.],[0.,0.,0.]]
        if key=="secondary_initial_feature_coefficients_N":fallback=[[0.,0.,0.],[0.,0.,0.]]
        if key in ("memory_stiffness_N_m","relaxation_time_s"):fallback=params["candidates"][0][key]
        best[key]=[params["candidates"][chosen[s]].get(key,fallback)[s] for s in range(2)]
    # Middle branch shows the unconstrained force optimum, so pose tradeoffs remain reviewable.
    unconstrained=dict(best,label="仅力矩选优对照")
    for key in keys:
        fallback=params["candidates"][0].get(key,[0.,0.] if key=="secondary_stiffness_N_m" else [[0.,0.,0.],[0.,0.,0.]] if key in ("secondary_equilibrium_N","secondary_initial_feature_coefficients_N") else [1.,1.])
        unconstrained[key]=[params["candidates"][int(np.argmin(scores[s]))].get(key,fallback)[s] for s in range(2)]
    if args.family=="split":
        for target,ids in ((best,chosen),(unconstrained,[int(np.argmin(scores[s])) for s in range(2)])):
            primary=np.array(params["initial_axial_force_N"]);secondary=np.zeros_like(primary)
            for s,b in enumerate(ids):
                c=params["candidates"][b]
                if "initial_primary_force_N" in c:primary[:,s]=np.array(c["initial_primary_force_N"])[:,s]
                if "initial_secondary_stress_N" in c:secondary[:,s]=np.array(c["initial_secondary_stress_N"])[:,s]
            target.update(initial_primary_force_N=primary.tolist(),initial_secondary_stress_N=secondary.tolist(),secondary_equilibrium_mode="current_length")
    if args.family=="conditioned":
        for target,ids in ((best,chosen),(unconstrained,[int(np.argmin(scores[s])) for s in range(2)])):
            anchor=np.zeros((20,2))
            for s,b in enumerate(ids):
                c=params["candidates"][b]
                if "secondary_equilibrium_anchor_N" in c:anchor[:,s]=np.array(c["secondary_equilibrium_anchor_N"])[:,s]
            target["secondary_equilibrium_anchor_N"]=anchor.tolist()
    params["selected_sweep_indices"]=chosen;params["eligible_by_side"]=eligible;params["fit_scores_by_side"]=scores
    params["unconstrained_sweep_indices"]=[int(np.argmin(scores[s])) for s in range(2)]
    params["selected_source_family"]=args.family
    params["pose_policy"]=args.policy
    params["pose_gate_stages"]=len(pose_stages)
    params["pose_gate_names"]=["late_fit","late_regression"]+(["early_regression"] if args.early_report else [])
    params["candidates"]=[params["candidates"][0],unconstrained,best]
    filename="selected-parameters.json" if args.policy=="strict" else "selected-aggregate-"+args.family+("-both-windows" if args.early_report else "")+".json"
    (args.output/filename).write_text(json.dumps(params,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(dict(chosen=chosen,eligible=eligible,candidate=best),indent=2,ensure_ascii=False))


def secondary(args):
    params=json.loads((PRIOR/"joint-parameters.json").read_text());base=dict(params["candidates"][2],label="上一版橙色模型")
    manifest=json.loads((PRIOR/"inverse-manifest.json").read_text())
    with np.load(PRIOR/"inverse-inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    cases=manifest["cases"]
    length=np.stack([inputs[f"c{c['index']}_length_m"] for c in cases],axis=1)
    residual=np.stack([inputs[f"c{c['index']}_residual_force_N"] for c in cases],axis=1)
    arms=np.stack([inputs[f"c{c['index']}_radial_arm_m"] for c in cases],axis=1)
    fit=np.array([j for j,c in enumerate(cases) if c["target_mm"] in params["fit_targets_mm"]])
    baseline=np.zeros_like(residual)
    for s in range(2):
        a,f=design_rollout(length[:,:,s],residual[0,:,s],base,s)
        baseline[:,:,s]=a@np.array(base["equilibrium_coefficients_N"][s][:2])+f
    rankings=[]
    for side in range(2):
        rows=[];x0=(length[0,:,side]-.24)/.1;anchor_basis=np.stack((np.ones_like(x0),x0),axis=-1)
        for stiffness in (1e3,3e3,1e4,3e4,1e5,3e5):
            for tau in (.25,.5,1.,2.,4.,8.):
                fraction=-np.expm1(-.1/tau);free=np.zeros((51,len(cases)))
                a=np.zeros((51,len(cases),2))
                for t in range(1,51):
                    a[t]=(1-fraction)*a[t-1]+fraction*anchor_basis
                    free[t]=(1-fraction)*free[t-1]-stiffness*tau*fraction/.1*(length[t,:,side]-length[t-1,:,side])
                weighted_a=a*arms[:,:,side,None]
                weighted_y=(residual[:,:,side]-baseline[:,:,side]-free)*arms[:,:,side]
                def estimate(indices):
                    aa=weighted_a[:,indices];yy=weighted_y[:,indices]
                    drift_a=(aa[-5:].mean(0)-aa[:5].mean(0))*np.sqrt(51)
                    drift_y=(yy[-5:].mean(0)-yy[:5].mean(0))*np.sqrt(51)
                    design=np.concatenate((.5*aa.reshape(-1,2),(aa-aa.mean(0)).reshape(-1,2),drift_a,.03*np.eye(2)))
                    target=np.r_[.5*yy.ravel(),(yy-yy.mean(0)).ravel(),drift_y,np.zeros(2)]
                    return np.linalg.lstsq(design,target,rcond=None)[0]
                losses=[]
                for held in fit:
                    beta=estimate(fit[fit!=held]);error=weighted_a[:,held]@beta-weighted_y[:,held]
                    losses.append(float(np.mean((error-error.mean())**2)+.5*(error[-5:].mean()-error[:5].mean())**2+.2*np.mean(error**2)))
                beta=estimate(fit)
                if abs(beta[0]+beta[1]*np.linspace(-.9,.7,101)).max()>100:continue
                rows.append(dict(stiffness_N_m=stiffness,tau_s=tau,equilibrium_N=[*beta,0.],cv_score=float(np.mean(losses))))
        rankings.append(sorted(rows,key=lambda row:row["cv_score"]))
    count=min(map(len,rankings));candidates=[base]
    for rank in range(count):
        pair=[rankings[s][rank] for s in range(2)]
        candidates.append(dict(base,label=f"双支路候选{rank+1:02d}",secondary_stiffness_N_m=[p["stiffness_N_m"] for p in pair],
            secondary_time_s=[p["tau_s"] for p in pair],secondary_equilibrium_N=[p["equilibrium_N"] for p in pair]))
    params["candidates"]=candidates;params["secondary_rankings"]=rankings
    params["selection_protocol"]=dict(fit_targets_mm=params["fit_targets_mm"],regression_targets_mm=params["validation_targets_mm"],
        aggregate_pose_tolerances=dict(length_mm=.005,swing_deg=.002),per_case_resolution_tolerances=dict(length_mm=.05,swing_deg=.02),
        guard="known fit and regression pose cases gate admissibility; coefficients and force objective use fit cases only",
        caveat="regression set participates in pose admissibility and is not an independent test; compare the early window after freezing")
    (args.output/"secondary-sweep.json").write_text(json.dumps(params,indent=2,ensure_ascii=False)+"\n")
    actual=np.stack([inputs[f"c{c['index']}_feedback_torque_Nm"] for c in cases],axis=1)
    prediction=np.zeros((51,len(cases),len(candidates),4));metrics=[]
    for b,c in enumerate(candidates):
        memory=baseline.copy()
        if b:
            for side in range(2):
                stiffness=c["secondary_stiffness_N_m"][side];tau=c["secondary_time_s"][side];fraction=-np.expm1(-.1/tau)
                x0=(length[0,:,side]-.24)/.1;coef=c["secondary_equilibrium_N"][side];eq=coef[0]+coef[1]*x0
                stress=-eq.copy()
                for t in range(1,51):
                    stress=(1-fraction)*stress-stiffness*tau*fraction/.1*(length[t,:,side]-length[t-1,:,side])
                    memory[t,:,side]+=eq+stress
        prediction[:,:,b]=torque_from_memory(inputs,cases,memory)
        error=prediction[:,:,b]-actual;centered=error-error.mean(0);change=error[-5:].mean(0)-error[:5].mean(0)
        metrics.append(dict(absolute_rmse_Nm=np.sqrt(np.mean(error.reshape(51,len(cases),2,2)**2,axis=(0,3))).tolist(),
            centered_rmse_Nm=np.sqrt(np.mean(centered.reshape(51,len(cases),2,2)**2,axis=(0,3))).tolist(),
            change_error_Nm=np.sqrt(np.mean(change.reshape(len(cases),2,2)**2,axis=2)).tolist()))
    np.savez_compressed(args.output/"secondary-inverse-predictions.npz",torque_Nm=prediction,targets_mm=[c["target_mm"] for c in cases])
    (args.output/"secondary-inverse-metrics.json").write_text(json.dumps(dict(cases=cases,candidates=metrics),indent=2)+"\n")
    print("Frozen",len(candidates),"parallel-branch candidates",flush=True)


def history(args):
    stats=json.loads(Path("artifacts/2027_wheelleg/20261126-real-parameter-load/report.json").read_text())
    calibration=json.loads(Path("artifacts/2027_wheelleg/20261126-smooth-joint-lookup/lookup.json").read_text())
    profile=json.loads(PROFILE.read_text());cases=json.loads((PRIOR/"inverse-manifest.json").read_text())["cases"]
    with np.load("artifacts/2027_wheelleg/20261126-smooth-joint-lookup/inputs.npz") as z:cached={k:z[k].copy() for k in z.files if k.endswith(("time_s","log_qpos"))}
    model=mujoco.MjModel.from_binary_path("artifacts/2027_wheelleg/20261127-hip-friction-hold/final/candidate.mjb")
    active=[int(model.joint(n).dofadr[0]) for n in ("lf0","lf00","rf0","rf00")]
    motors=[model.actuator(n+"_motor").id for n in ("lf0","lf00","rf0","rf00")]
    history_length=[];history_force=[]
    with zipfile.ZipFile(stats["archive"]) as archive:
        root=next(n.rsplit("/",1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        for case in cases:
            i=case["index"];data=read_pair(archive,root,stats,case["target_mm"])[0]
            t=np.arange(11)*.1+7.48;ids=[int(np.argmin(abs(cached[f"c{i}_time_s"]-x))) for x in t]
            poses=cached[f"c{i}_log_qpos"][ids];values=measure(model,poses);force_rows=[]
            for j,pose in enumerate(poses):
                d=mujoco.MjData(model);d.qpos[:]=pose;d.qvel[:]=0.
                for s,side in enumerate(("left","right")):
                    table=profile["passive_joint_load"]["sides"][side]
                    d.qfrc_applied[active[2*s:2*s+2]]=[np.interp(values[j,s,0],table["length_m"],np.array(table["passive_cad_torque_Nm"])[:,k]) for k in range(2)]
                mujoco.mj_forward(model,d);row=[]
                for s,side in enumerate(("left","right")):
                    length,phi=values[j,s];alpha=np.arccos((.21**2+length**2-.25**2)/(2*.21*length))
                    arm=.5*.21*np.sin(alpha)*(1+.21*np.cos(alpha)/np.sqrt(.25**2-.21**2*np.sin(alpha)**2))
                    radial=transmission(model,d,side,angles_at(length,phi))@np.array([-arm,arm])
                    kv=int(model.joint("lf1" if s==0 else "rf1").dofadr[0])
                    def accel(f):
                        d.ctrl[:]=0.;d.ctrl[motors[2*s:2*s+2]]=radial*f;d.qacc_warmstart[:]=0.;mujoco.mj_forward(model,d)
                        return d.qacc[kv]
                    base=brentq(accel,-600.,600.,xtol=1e-6)
                    names=("lf","lr") if s==0 else ("rf","rr")
                    index=np.searchsorted(data["elapsed_ms"],t[j]*1000+1e-6,side="right")-1
                    tau=[data[n+"_feedback_torque_Nm"][index] for n in names]
                    row.append(base-(tau[1]-tau[0])/(2*arm))
                force_rows.append(row)
            history_length.append(values[:,:,0]);history_force.append(force_rows)
            print("Past-only history projected",case["target_mm"],flush=True)
    np.savez_compressed(args.output/"initial-history.npz",length_m=np.stack(history_length,axis=1),residual_N=np.stack(history_force,axis=1),
                        time_relative_s=np.arange(11)*.1-1,targets_mm=[c["target_mm"] for c in cases])


def split_design(length,initial,slope,velocity,base,side,fast,slow):
    stiffness=base["memory_stiffness_N_m"][side];old_time=base["relaxation_time_s"][side]
    share=(slow-old_time)/(slow-fast);k1=stiffness*share;k2=stiffness*(1-share)
    basis=np.stack((np.ones_like(length),(length-.24)/.1),axis=-1);denom=1/fast-1/slow
    f1=(-slope-stiffness*velocity-initial/slow)/denom;f2=initial-f1
    a1=(share+1/(slow*denom))*basis[0];a2=-a1
    matrix=np.zeros((*length.shape,2));free=np.zeros_like(length);free[0]=initial
    r1=-np.expm1(-.1/fast);r2=-np.expm1(-.1/slow)
    for t in range(1,len(length)):
        a1=(1-r1)*a1+r1*share*basis[t-1];a2=(1-r2)*a2+r2*(1-share)*basis[t-1]
        f1=(1-r1)*f1-k1*fast*r1/.1*(length[t]-length[t-1]);f2=(1-r2)*f2-k2*slow*r2/.1*(length[t]-length[t-1])
        matrix[t]=a1+a2;free[t]=f1+f2
    return matrix,free,share


def split(args):
    params=json.loads((PRIOR/"joint-parameters.json").read_text());base=dict(params["candidates"][2],label="上一版橙色模型")
    cases=json.loads((PRIOR/"inverse-manifest.json").read_text())["cases"]
    with np.load(PRIOR/"inverse-inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    with np.load(args.output/"initial-history.npz") as z:past={k:z[k].copy() for k in z.files}
    length=np.stack([inputs[f"c{c['index']}_length_m"] for c in cases],axis=1)
    residual=np.stack([inputs[f"c{c['index']}_residual_force_N"] for c in cases],axis=1)
    arms=np.stack([inputs[f"c{c['index']}_radial_arm_m"] for c in cases],axis=1)
    fits=np.array([j for j,c in enumerate(cases) if c["target_mm"] in params["fit_targets_mm"]]);rankings=[]
    for side in range(2):
        rows=[]
        for window in (.25,.5,1.):
            mask=past["time_relative_s"]>=-window-1e-8;tt=past["time_relative_s"][mask];tt=tt-tt.mean()
            slope=np.sum(tt[:,None]*past["residual_N"][mask,:,side],axis=0)/np.sum(tt**2)
            velocity=np.sum(tt[:,None]*past["length_m"][mask,:,side],axis=0)/np.sum(tt**2)
            for fast_factor in (.1,.25,.5):
                for slow_factor in (1.5,2.,4.):
                    fast=base["relaxation_time_s"][side]*fast_factor;slow=base["relaxation_time_s"][side]*slow_factor
                    matrix,free,share=split_design(length[:,:,side],residual[0,:,side],slope,velocity,base,side,fast,slow)
                    weighted=matrix*arms[:,:,side,None];target=(residual[:,:,side]-free)*arms[:,:,side]
                    def estimate(indices):
                        a=weighted[:,indices];y=target[:,indices]
                        aa=np.concatenate((.5*a.reshape(-1,2),(a-a.mean(0)).reshape(-1,2),(a[-5:].mean(0)-a[:5].mean(0))*np.sqrt(51),.03*np.eye(2)))
                        yy=np.r_[.5*y.ravel(),(y-y.mean(0)).ravel(),(y[-5:].mean(0)-y[:5].mean(0))*np.sqrt(51),.03*np.array(base["equilibrium_coefficients_N"][side][:2])]
                        return np.linalg.lstsq(aa,yy,rcond=None)[0]
                    loss=[]
                    for held in fits:
                        beta=estimate(fits[fits!=held]);error=weighted[:,held]@beta-target[:,held]
                        loss.append(np.mean((error-error.mean())**2)+.5*(error[-5:].mean()-error[:5].mean())**2+.2*np.mean(error**2))
                    beta=estimate(fits)
                    if abs(beta[0]+beta[1]*np.linspace(-.9,.7,101)).max()>100:continue
                    eq0=beta[0]+beta[1]*(length[0,:,side]-.24)/.1;denom=1/fast-1/slow
                    primary=share*eq0+(-slope-base["memory_stiffness_N_m"][side]*velocity-(residual[0,:,side]-eq0)/slow)/denom
                    secondary_stress=residual[0,:,side]-primary-(1-share)*eq0
                    if max(abs(primary).max(),abs(secondary_stress).max())>120:continue
                    rows.append(dict(window_s=window,fast_s=fast,slow_s=slow,share=share,equilibrium_N=[*beta,0.],
                                     primary_force_N=primary.tolist(),secondary_stress_N=secondary_stress.tolist(),
                                     slope_N_s=slope.tolist(),velocity_m_s=velocity.tolist(),cv_score=float(np.mean(loss))))
        rankings.append(sorted(rows,key=lambda row:row["cv_score"]))
    count=min(map(len,rankings));candidates=[base];predictions=[]
    for rank in range(count):
        pair=[rankings[s][rank] for s in range(2)]
        primary=np.array(params["initial_axial_force_N"]);secondary_state=np.zeros_like(primary)
        for j,case in enumerate(cases):
            for s in range(2):primary[case["index"],s]=pair[s]["primary_force_N"][j];secondary_state[case["index"],s]=pair[s]["secondary_stress_N"][j]
        candidates.append(dict(base,label=f"历史初态双时标{rank+1:02d}",memory_stiffness_N_m=[base["memory_stiffness_N_m"][s]*pair[s]["share"] for s in range(2)],
            relaxation_time_s=[p["fast_s"] for p in pair],equilibrium_coefficients_N=[[p["share"]*c for c in p["equilibrium_N"]] for p in pair],
            secondary_stiffness_N_m=[base["memory_stiffness_N_m"][s]*(1-pair[s]["share"]) for s in range(2)],
            secondary_time_s=[p["slow_s"] for p in pair],secondary_equilibrium_N=[[(1-p["share"])*c for c in p["equilibrium_N"]] for p in pair],
            secondary_equilibrium_mode="current_length",initial_primary_force_N=primary.tolist(),initial_secondary_stress_N=secondary_state.tolist()))
    params["candidates"]=candidates;params["split_rankings"]=rankings
    params["selection_protocol"]=dict(fit_targets_mm=params["fit_targets_mm"],regression_targets_mm=params["validation_targets_mm"],
        aggregate_pose_tolerances=dict(length_mm=.005,swing_deg=.002),per_case_resolution_tolerances=dict(length_mm=.05,swing_deg=.02),
        initial_history="only 7.48..8.48s; no force samples after the prediction start",mechanical_constraint="sum K and sum K*tau equal prior branch",
        caveat="known regression poses gate admissibility; force coefficients and scores use eight fit lengths only")
    (args.output/"split-sweep.json").write_text(json.dumps(params,indent=2,ensure_ascii=False)+"\n")
    actual=np.stack([inputs[f"c{c['index']}_feedback_torque_Nm"] for c in cases],axis=1)
    result=np.zeros((51,len(cases),len(candidates),4));metrics=[]
    for b,candidate in enumerate(candidates):
        memory=np.zeros_like(residual)
        for s in range(2):
            if not b:
                matrix,free=design_rollout(length[:,:,s],residual[0,:,s],base,s);memory[:,:,s]=matrix@np.array(base["equilibrium_coefficients_N"][s][:2])+free
            else:
                p=rankings[s][b-1];matrix,free,_=split_design(length[:,:,s],residual[0,:,s],np.array(p["slope_N_s"]),np.array(p["velocity_m_s"]),base,s,p["fast_s"],p["slow_s"])
                memory[:,:,s]=matrix@np.array(p["equilibrium_N"][:2])+free
        result[:,:,b]=torque_from_memory(inputs,cases,memory);error=result[:,:,b]-actual;centered=error-error.mean(0);change=error[-5:].mean(0)-error[:5].mean(0)
        metrics.append(dict(absolute_rmse_Nm=np.sqrt(np.mean(error.reshape(51,len(cases),2,2)**2,axis=(0,3))).tolist(),centered_rmse_Nm=np.sqrt(np.mean(centered.reshape(51,len(cases),2,2)**2,axis=(0,3))).tolist(),change_error_Nm=np.sqrt(np.mean(change.reshape(len(cases),2,2)**2,axis=2)).tolist()))
    np.savez_compressed(args.output/"split-inverse-predictions.npz",torque_Nm=result,targets_mm=[c["target_mm"] for c in cases])
    (args.output/"split-inverse-metrics.json").write_text(json.dumps(dict(cases=cases,candidates=metrics),indent=2)+"\n")
    print("Frozen",len(candidates),"past-initialized candidates; top fit-CV:",rankings[0][0]["cv_score"],rankings[1][0]["cv_score"],flush=True)


def conditioned(args):
    params=json.loads((PRIOR/"joint-parameters.json").read_text());base=dict(params["candidates"][2],label="上一版橙色模型")
    cases=json.loads((PRIOR/"inverse-manifest.json").read_text())["cases"]
    with np.load(PRIOR/"inverse-inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    length=np.stack([inputs[f"c{c['index']}_length_m"] for c in cases],axis=1);residual=np.stack([inputs[f"c{c['index']}_residual_force_N"] for c in cases],axis=1)
    arms=np.stack([inputs[f"c{c['index']}_radial_arm_m"] for c in cases],axis=1)
    fits=np.array([j for j,c in enumerate(cases) if c["target_mm"] in params["fit_targets_mm"]]);baseline=np.zeros_like(residual);rankings=[]
    for side in range(2):
        matrix,free=design_rollout(length[:,:,side],residual[0,:,side],base,side)
        baseline[:,:,side]=matrix@np.array(base["equilibrium_coefficients_N"][side][:2])+free
        features=np.stack((np.ones(len(cases)),(length[0,:,side]-.24)/.1,residual[0,:,side]/20),axis=-1)
        rows=[]
        for stiffness in (1e3,3e3,1e4,3e4,1e5):
            for tau in (1.,2.,4.,8.):
                fraction=-np.expm1(-.1/tau);a=np.zeros((51,len(cases),3));free=np.zeros((51,len(cases)))
                for t in range(1,51):
                    a[t]=(1-fraction)*a[t-1]+fraction*features
                    free[t]=(1-fraction)*free[t-1]-stiffness*tau*fraction/.1*(length[t,:,side]-length[t-1,:,side])
                weighted=a*arms[:,:,side,None];target=(residual[:,:,side]-baseline[:,:,side]-free)*arms[:,:,side]
                def estimate(indices):
                    aa=weighted[:,indices];yy=target[:,indices]
                    design=np.concatenate((.5*aa.reshape(-1,3),(aa-aa.mean(0)).reshape(-1,3),(aa[-5:].mean(0)-aa[:5].mean(0))*np.sqrt(51),.05*np.eye(3)))
                    obs=np.r_[.5*yy.ravel(),(yy-yy.mean(0)).ravel(),(yy[-5:].mean(0)-yy[:5].mean(0))*np.sqrt(51),np.zeros(3)]
                    return np.linalg.lstsq(design,obs,rcond=None)[0]
                losses=[]
                for held in fits:
                    beta=estimate(fits[fits!=held]);error=weighted[:,held]@beta-target[:,held]
                    losses.append(np.mean((error-error.mean())**2)+.5*(error[-5:].mean()-error[:5].mean())**2+.2*np.mean(error**2))
                beta=estimate(fits)
                if abs(features[fits]@beta).max()>100:continue
                rows.append(dict(stiffness_N_m=stiffness,tau_s=tau,feature_coefficients_N=beta.tolist(),cv_score=float(np.mean(losses))))
        rankings.append(sorted(rows,key=lambda row:row["cv_score"]))
    candidates=[base];count=min(map(len,rankings))
    for rank in range(count):
        pair=[rankings[s][rank] for s in range(2)];anchor=np.zeros((20,2))
        for j,case in enumerate(cases):
            for side in range(2):
                feature=np.array([1.,(length[0,j,side]-.24)/.1,residual[0,j,side]/20])
                anchor[case["index"],side]=np.clip(feature@pair[side]["feature_coefficients_N"],-100.,100.)
        candidates.append(dict(base,label=f"初载相关双支路{rank+1:02d}",secondary_stiffness_N_m=[p["stiffness_N_m"] for p in pair],
            secondary_time_s=[p["tau_s"] for p in pair],secondary_equilibrium_N=[[0.,0.,0.],[0.,0.,0.]],
            secondary_initial_feature_coefficients_N=[p["feature_coefficients_N"] for p in pair],secondary_equilibrium_anchor_N=anchor.tolist()))
    params["candidates"]=candidates;params["conditioned_rankings"]=rankings;params["initial_features"]="[1,(initial_length-.24)/.1,initial_memory_force/20]; initial feedback sample only"
    params["selection_protocol"]=dict(fit_targets_mm=params["fit_targets_mm"],regression_targets_mm=params["validation_targets_mm"],pose_policy="user accepted aggregate nonregression with individual fluctuations",
        caveat="known regression poses gate selection; only eight lengths fit force coefficients")
    (args.output/"conditioned-sweep.json").write_text(json.dumps(params,indent=2,ensure_ascii=False)+"\n")
    prediction=np.zeros((51,len(cases),len(candidates),4));metrics=[];actual=np.stack([inputs[f"c{c['index']}_feedback_torque_Nm"] for c in cases],axis=1)
    for b,c in enumerate(candidates):
        memory=baseline.copy()
        if b:
            for side in range(2):
                stiffness=c["secondary_stiffness_N_m"][side];tau=c["secondary_time_s"][side];fraction=-np.expm1(-.1/tau)
                anchor=np.array(c["secondary_equilibrium_anchor_N"])[[case["index"] for case in cases],side];stress=-anchor.copy()
                for t in range(1,51):
                    stress=(1-fraction)*stress-stiffness*tau*fraction/.1*(length[t,:,side]-length[t-1,:,side]);memory[t,:,side]+=anchor+stress
        prediction[:,:,b]=torque_from_memory(inputs,cases,memory);error=prediction[:,:,b]-actual;centered=error-error.mean(0);change=error[-5:].mean(0)-error[:5].mean(0)
        metrics.append(dict(absolute_rmse_Nm=np.sqrt(np.mean(error.reshape(51,len(cases),2,2)**2,axis=(0,3))).tolist(),centered_rmse_Nm=np.sqrt(np.mean(centered.reshape(51,len(cases),2,2)**2,axis=(0,3))).tolist(),change_error_Nm=np.sqrt(np.mean(change.reshape(len(cases),2,2)**2,axis=2)).tolist()))
    np.savez_compressed(args.output/"conditioned-inverse-predictions.npz",torque_Nm=prediction,targets_mm=[c["target_mm"] for c in cases])
    (args.output/"conditioned-inverse-metrics.json").write_text(json.dumps(dict(cases=cases,candidates=metrics),indent=2)+"\n")
    print("Frozen",len(candidates),"initial-load-conditioned candidates; fit-CV top",rankings[0][0]["cv_score"],rankings[1][0]["cv_score"],flush=True)


def early(args):
    source=Path("artifacts/2027_wheelleg/20261127-holding-profile-validation")
    root=args.output/"early-inputs"
    if not root.exists():
        root.mkdir()
        for name in ("controller.json","controller-inputs.npz"):
            shutil.copyfile(source/"inputs"/name,root/name)
        for setting in ("current_knee_limits","recorded_knee_range"):
            (root/setting).mkdir();os.link(source/"inputs"/setting/"fixed.mjb",root/setting/"fixed.mjb")
        shutil.copyfile(source/"validation-set.json",args.output/"early-validation-set.json")
    with np.load(root/"controller-inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    controller=json.loads((root/"controller.json").read_text());profile=json.loads(PROFILE.read_text())
    cache_path=args.output/"early-projection.npz"
    if not cache_path.exists():
        model=mujoco.MjModel.from_binary_path("artifacts/2027_wheelleg/20261127-hip-friction-hold/final/candidate.mjb")
        active=[int(model.joint(n).dofadr[0]) for n in ("lf0","lf00","rf0","rf00")];motors=[model.actuator(n+"_motor").id for n in ("lf0","lf00","rf0","rf00")]
        bases=np.zeros((19,20,2));lengths=np.zeros_like(bases);arms=np.zeros_like(bases)
        for i,c in enumerate(controller["cases"]):
            poses=inputs[f"c{i}_reference_qpos"][::5];values=measure(model,poses);lengths[:,i]=values[:,:,0]
            if c["target_mm"] in (140,320,330):continue
            for frame,pose in enumerate(poses):
                d=mujoco.MjData(model);d.qpos[:]=pose;d.qvel[:]=0.
                for s,side in enumerate(("left","right")):
                    table=profile["passive_joint_load"]["sides"][side]
                    d.qfrc_applied[active[2*s:2*s+2]]=[np.interp(values[frame,s,0],table["length_m"],np.array(table["passive_cad_torque_Nm"])[:,j]) for j in range(2)]
                mujoco.mj_forward(model,d)
                for s,side in enumerate(("left","right")):
                    length,phi=values[frame,s];alpha=np.arccos((.21**2+length**2-.25**2)/(2*.21*length))
                    arm=.5*.21*np.sin(alpha)*(1+.21*np.cos(alpha)/np.sqrt(.25**2-.21**2*np.sin(alpha)**2));arms[frame,i,s]=arm
                    radial=transmission(model,d,side,angles_at(length,phi))@np.array([-arm,arm]);kv=int(model.joint("lf1" if s==0 else "rf1").dofadr[0])
                    def acceleration(force):
                        d.ctrl[:]=0.;d.ctrl[motors[2*s:2*s+2]]=radial*force;d.qacc_warmstart[:]=0.;mujoco.mj_forward(model,d)
                        return d.qacc[kv]
                    bases[frame,i,s]=brentq(acceleration,-600.,600.,xtol=1e-6)
            print("Early force projection",c["target_mm"],flush=True)
        actual=np.stack([inputs[f"c{i}_real_torque_feedback"][::100] for i in range(20)],axis=1)
        initial=np.zeros((20,2))
        for i,c in enumerate(controller["cases"]):
            if c["target_mm"] not in (140,320,330):initial[i]=bases[0,i]-(actual[0,i].reshape(2,2)[:,1]-actual[0,i].reshape(2,2)[:,0])/(2*arms[0,i])
        np.savez_compressed(cache_path,base_force_N=bases,length_m=lengths,arms_m=arms,actual_torque_Nm=actual,initial_memory_N=initial)
    with np.load(cache_path) as z:early_data={k:z[k].copy() for k in z.files}
    params=json.loads(args.parameters.read_text());params["initial_axial_force_N"]=early_data["initial_memory_N"].tolist()
    predictions=np.zeros((19,20,len(params["candidates"]),4))
    for b,candidate in enumerate(params["candidates"]):
        if "initial_primary_force_N" in candidate:raise ValueError("History-based initialization needs a separately declared early-history protocol")
        if "secondary_initial_feature_coefficients_N" in candidate:
            features=np.stack((np.ones((20,2)),(early_data["length_m"][0]-.24)/.1,early_data["initial_memory_N"]/20),axis=-1)
            anchor=np.clip(np.sum(features*np.array(candidate["secondary_initial_feature_coefficients_N"])[None],axis=-1),-100.,100.)
            candidate["secondary_equilibrium_anchor_N"]=anchor.tolist()
        memory=np.zeros_like(early_data["length_m"])
        for side in range(2):
            a,f=design_rollout(early_data["length_m"][:,:,side],early_data["initial_memory_N"][:,side],candidate,side)
            memory[:,:,side]=a@np.array(candidate["equilibrium_coefficients_N"][side][:2])+f
            tau=candidate.get("secondary_time_s",[1.,1.])[side];stiffness=candidate.get("secondary_stiffness_N_m",[0.,0.])[side];fraction=-np.expm1(-.1/tau)
            if "secondary_equilibrium_anchor_N" in candidate:anchor=np.array(candidate["secondary_equilibrium_anchor_N"])[:,side]
            else:
                coeff=candidate.get("secondary_equilibrium_N",[[0.,0.,0.]]*2)[side];x=(early_data["length_m"][0,:,side]-.24)/.1;anchor=coeff[0]+coeff[1]*x+coeff[2]*x*x
            stress=-anchor.copy()
            for t in range(1,19):
                stress=(1-fraction)*stress-stiffness*tau*fraction/.1*(early_data["length_m"][t,:,side]-early_data["length_m"][t-1,:,side]);memory[t,:,side]+=anchor+stress
        force=early_data["base_force_N"]-memory;arm=early_data["arms_m"]
        predictions[:,:,b]=np.stack((-arm*force,arm*force),axis=-1).reshape(19,20,4)
    params["initialization_scope"]="3.60s pose and first feedback sample; no coefficient refit on early window"
    name=args.variant_name or "early-"+args.family
    (args.output/(name+"-parameters.json")).write_text(json.dumps(params,indent=2,ensure_ascii=False)+"\n")
    np.savez_compressed(args.output/(name+"-inverse.npz"),torque_Nm=predictions,actual_torque_Nm=early_data["actual_torque_Nm"],targets_mm=[c["target_mm"] for c in controller["cases"]])
    print("Early window inputs ready; parameters unchanged, initial states recomputed",flush=True)


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    params=json.loads(args.parameters.read_text());family=params["selected_source_family"]
    inverse_info=json.loads((args.output/(family+"-inverse-metrics.json")).read_text())
    with np.load(args.output/(family+"-inverse-predictions.npz")) as z:pool=z["torque_Nm"].copy()
    with np.load(PRIOR/"inverse-inputs.npz") as z:source={k:z[k].copy() for k in z.files}
    late_prediction=np.zeros((51,len(inverse_info["cases"]),3,4))
    for branch,ids in ((0,[0,0]),(1,params["unconstrained_sweep_indices"]),(2,params["selected_sweep_indices"])):
        for side in range(2):late_prediction[:,:,branch,2*side:2*side+2]=pool[:,:,ids[side],2*side:2*side+2]
    late_actual=np.stack([source[f"c{c['index']}_feedback_torque_Nm"] for c in inverse_info["cases"]],axis=1)
    with np.load(args.output/(args.early_run+"-inverse.npz")) as z:
        early_prediction=z["torque_Nm"].copy();early_actual=z["actual_torque_Nm"].copy();early_targets=z["targets_mm"].tolist()
    summaries={};records={};traces={};max_energy=-np.inf;max_input_match=0.;max_initial=0.;individual=[]
    for window,run,targets,prediction,actual in (("late",args.late_run,[c["target_mm"] for c in inverse_info["cases"]],late_prediction,late_actual),
                                               ("early",args.early_run,early_targets,early_prediction,early_actual)):
        fwd=json.loads((args.output/run/"report.json").read_text());rows=[];traces[window]={}
        if fwd["drive_mode"]!="measured_feedback_torque_open_loop":raise ValueError("Validation must use measured torque inputs")
        for j,target in enumerate(targets):
            if target in (140,320,330):continue
            case=next(c for c in fwd["cases"] if c["target_mm"]==target)
            error=prediction[:,j]-actual[:,j,None];centered=error-error.mean(0)
            drift=prediction[-5:,j].mean(0)-prediction[:5,j].mean(0);real_change=actual[-5:,j].mean(0)-actual[:5,j].mean(0)
            rows.append(dict(target_mm=target,length_rmse_mm=case["length_rmse_mm"],swing_rmse_deg=case["swing_rmse_deg"],
                torque_rmse_Nm=np.sqrt(np.mean(error.reshape(len(error),3,2,2)**2,axis=(0,3))).tolist(),
                torque_shape_rmse_Nm=np.sqrt(np.mean(centered.reshape(len(error),3,2,2)**2,axis=(0,3))).tolist(),
                torque_change_error_Nm=np.sqrt(np.mean((drift-real_change).reshape(3,2,2)**2,axis=2)).tolist(),
                predicted_change_Nm=drift.tolist(),real_change_Nm=real_change.tolist()))
            with np.load(args.output/run/f"target_{target}mm.npz") as z:trace={k:z[k].copy() for k in z.files}
            if not all(np.isfinite(a).all() for a in trace.values()):raise ValueError("Nonfinite trajectory")
            max_initial=max(max_initial,float(abs(trace["poses"][0]-trace["reference_qpos"][0]).max()))
            max_energy=max(max_energy,float(np.max(trace["memory_work_J"][2]+trace["memory_energy_change_J"][2])))
            max_input_match=max(max_input_match,float(abs(trace["model_torque_log_Nm"][:,2]-trace["real_torque_feedback_Nm"]).max()))
            traces[window][target]=(trace,prediction[:,j],actual[:,j])
            dl=np.array(case["length_rmse_mm"])[2]-np.array(case["length_rmse_mm"])[0];da=np.array(case["swing_rmse_deg"])[2]-np.array(case["swing_rmse_deg"])[0]
            if (dl>0).any() or (da>0).any():individual.append(dict(window=window,target_mm=target,length_increase_mm=dl.tolist(),swing_increase_deg=da.tolist()))
            if target in (220,230) or (window=="late" and target in params["validation_targets_mm"]):
                fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True)
                for side in range(2):
                    axes[0,side].plot(trace["elapsed_s"],trace["log_measurements"][:,side,0]*1000,color="#2675b5",label="实机日志")
                    axes[1,side].plot(trace["elapsed_s"],np.rad2deg(trace["log_measurements"][:,side,1]),color="#2675b5",label="实机日志")
                    for branch,color,label in ((0,"#9099a4","上一版橙色"),(2,"#df6b35","优化候选")):
                        axes[0,side].plot(trace["elapsed_s"],trace["model_measurements"][:,branch,side,0]*1000,color=color,label=label)
                        axes[1,side].plot(trace["elapsed_s"],np.rad2deg(trace["model_measurements"][:,branch,side,1]),color=color,label=label)
                    for k in range(2):
                        ax=axes[k+2,side];t=np.arange(len(prediction))*.1
                        ax.plot(t,actual[:,j,2*side+k],color="#2675b5",label="实机反馈矩")
                        ax.plot(t,prediction[:,j,0,2*side+k],color="#9099a4",label="上一版独立预测")
                        ax.plot(t,prediction[:,j,2,2*side+k],color="#df6b35",label="优化后独立预测")
                    axes[0,side].set(title="左腿" if side==0 else "右腿",ylabel="开环腿长 / mm")
                    axes[1,side].set(ylabel="开环摆角 / °");axes[2,side].set(ylabel="前髋预测 / N·m")
                    axes[3,side].set(ylabel="后髋预测 / N·m",xlabel="窗口时间 / s")
                for ax in axes.flat:ax.grid(alpha=.2)
                axes[0,0].legend(fontsize=8);axes[2,0].legend(fontsize=8)
                fig.suptitle(f"{target/10:g}cm · {window}窗口 · 上两行同实测力矩开环；下两行给定姿态的准静态力矩预测",fontsize=12)
                fig.tight_layout();fig.savefig(args.output/f"comparison_{window}_{target}mm.png",dpi=170);plt.close(fig)
        records[window]=rows
        groups=(("fit",params["fit_targets_mm"]),("regression",params["validation_targets_mm"]),("all",[r["target_mm"] for r in rows])) if window=="late" else (("all",[r["target_mm"] for r in rows]),)
        summaries[window]={}
        for name,target_set in groups:
            chosen=[r for r in rows if r["target_mm"] in target_set]
            summaries[window][name]=dict(targets_mm=target_set,**{key:np.sqrt(np.mean(np.array([r[key] for r in chosen])**2,axis=0)).tolist()
                for key in ("length_rmse_mm","swing_rmse_deg","torque_rmse_Nm","torque_shape_rmse_Nm","torque_change_error_Nm")})
    stages=[summaries["late"]["fit"],summaries["late"]["regression"],summaries["early"]["all"]]
    pose_ok=all(np.max(np.array(stage[key])[2]-np.array(stage[key])[0])<=tol for stage in stages for key,tol in (("length_rmse_mm",.005),("swing_rmse_deg",.002)))
    main=summaries["late"]["regression"]
    force_ok=all((np.array(main[key])[2]<=np.array(main[key])[0]+1e-9).all() for key in ("torque_rmse_Nm","torque_shape_rmse_Nm","torque_change_error_Nm"))
    force_ok=bool(force_ok and np.mean(np.array(main["torque_change_error_Nm"])[2]**2)<np.mean(np.array(main["torque_change_error_Nm"])[0]**2)-1e-8)
    unchanged=hashlib.sha256(PROFILE.read_bytes()).hexdigest()==params["profile_sha256"]
    checks=dict(finite=True,maximum_initial_pose_error_rad=max_initial,maximum_logged_input_replay_difference_Nm=max_input_match,
        memory_work_plus_energy_change_max_J=max_energy,original_saved_profile_unchanged=unchanged,learning_updates=0)
    checks["passive_memory_energy_check"]=bool(max_energy<1e-4)
    assert max_initial<1e-7 and max_input_match<1e-5 and unchanged and max_energy<1e-4
    result=dict(summaries=summaries,cases=records,individual_increases=individual,checks=checks,
        aggregate_pose_nonregression=pose_ok,late_force_metrics_improved=force_ok,
        accepted_as_refinement=bool(pose_ok and force_ok),formal_robot_acceptance=False,
        adoption_decision="candidate_only" if pose_ok and force_ok else "retain_previous_orange_model",
        limitations=["known regression poses participated in model admissibility; this is not a fresh independent test",
                     "force coefficients fit eight lengths; future feedback torque is withheld from inverse predictions",
                     "first feedback torque conditions the initial load; memory initialization is not independently predicted",
                     "all model parameters are unchanged between late and early windows; only initial states differ",
                     "same 20 trials supplied the original static lookup; 14/32/33cm are reported separately"])
    (args.output/"refinement-report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    # Export all nine fixed regression cases for the existing interactive MuJoCo replay.
    base_model=json.loads(Path("artifacts/2027_wheelleg/20261126-smooth-joint-lookup/lookup.json").read_text())["baseline"]
    fixture=Path(base_model)/"fixtures/display.mjb";display=mujoco.MjModel.from_binary_path(str(fixture))
    fixed=mujoco.MjModel.from_binary_path(str(args.output/args.late_run/"fixed.mjb"));viewer=args.output/"viewer_regression";viewer.mkdir(exist_ok=True);playlist=[]
    for target in sorted(params["validation_targets_mm"],reverse=True):
        trace,predicted,actual=traces["late"][target];out=viewer/f"target_{target}mm";out.mkdir(exist_ok=True);values={};specs=[]
        new_label="优化候选" if result["accepted_as_refinement"] else "优化候选（未采纳）"
        for branch,key,label in ((2,"qpos",new_label),(0,"qpos_before","上一版橙色（保留）"),(1,"qpos_force_only","仅力矩选优对照")):
            combined=np.zeros((len(trace["elapsed_s"]),display.nq))
            for tag,source_pose in (("log",trace["reference_qpos"]),("fit",trace["poses"][:,branch])):
                for j in range(fixed.njnt):combined[:,display.joint(tag+"/"+fixed.joint(j).name).qposadr[0]]=source_pose[:,fixed.jnt_qposadr[j]]
            values[key]=combined;lk=f"b{branch}_length_m";ak=f"b{branch}_angle_rad";tk=f"b{branch}_predicted_torque_Nm"
            values[lk]=trace["model_measurements"][:,branch,:,0];values[ak]=trace["model_measurements"][:,branch,:,1]
            values[tk]=np.column_stack([np.interp(trace["elapsed_s"],np.arange(len(predicted))*.1,predicted[:,branch,j]) for j in range(4)])
            specs.append(dict(label=label,qpos=key,length=lk,angle=ak,torque=tk))
        values.update(time_s=trace["elapsed_s"],log_length_m=trace["log_measurements"][:,:,0],log_swing_rad=trace["log_measurements"][:,:,1],
                      real_torque_feedback_Nm=trace["real_torque_feedback_Nm"],log_phase=np.full(len(trace["elapsed_s"]),3),log_limit_violations=np.zeros(len(trace["elapsed_s"])))
        np.savez_compressed(out/"replay.npz",**values)
        if not (out/"display.mjb").exists():os.link(fixture,out/"display.mjb")
        status="候选通过本轮整体指标比较" if result["accepted_as_refinement"] else "候选未通过早期窗口整体不退化门槛，继续保留上一版橙色模型"
        metadata=dict(target_mm=target,clipped_motor_torque_steps=0,viewer_title="负载记忆候选 · 固定回归对照",fit_label="开环模型 · 候选/上一版",
            viewer_description="9个固定回归腿长，原日志8.48～13.48s。蓝色日志重建，橙色同实测反馈矩驱动的开环模型。参数拟合用另外8个腿长；本回归集姿态参与过筛选，非独立新测试。",
            context_description=status+"。3D只检验同力矩开环姿态。下方预测矩来自给定日志姿态的独立准静态检验，不是仿真驱动力矩。首帧反馈用于初始化记忆，后续预测不读未来力矩。",
            torque_label="给定日志姿态的独立预测矩",time_axis_label="保持窗口时间 / 秒",replay_variants=specs)
        (out/"report.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")
        chart=args.output/f"comparison_late_{target}mm.png"
        if chart.exists():shutil.copyfile(chart,out/"signals.png")
        playlist.append(dict(target_mm=target,folder=out.name,source_window_s=[0.,5.],saved_window_s=[0.,5.]))
    (viewer/"playlist.json").write_text(json.dumps(dict(complete=True,expected_trials=9,source_csv_count=18,initial_target_mm=230,cases=playlist),indent=2)+"\n")
    print(json.dumps(dict(summaries=summaries,pose_ok=pose_ok,force_ok=force_ok,checks=checks),indent=2,ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","select","secondary","history","split","conditioned","early","report"))
    parser.add_argument("--parameters",type=Path)
    parser.add_argument("--early-report",type=Path)
    parser.add_argument("--variant-name")
    parser.add_argument("--late-run",default="verified")
    parser.add_argument("--early-run",default="verified-early")
    parser.add_argument("--family",choices=("release","secondary","split","conditioned"),default="secondary")
    parser.add_argument("--policy",choices=("strict","aggregate"),default="strict")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();{"prepare":prepare,"select":select,"secondary":secondary,"history":history,"split":split,"conditioned":conditioned,"early":early,"report":report}[args.mode](args)


if __name__=="__main__":main()
