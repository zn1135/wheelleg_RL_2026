"""Bounded passive damping/inertia hypotheses, scored under unchanged measured torque."""
import argparse
import itertools
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from scripts.agent.wheelleg_2027.replay_no_spring import LiveGeometry,digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--inputs",type=Path,required=True);p.add_argument("--fit",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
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


if __name__=="__main__":main()
