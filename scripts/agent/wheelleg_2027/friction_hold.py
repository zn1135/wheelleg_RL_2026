"""Audit and sweep four-hip passive resistance against the recorded holding trials."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import zipfile

import mujoco
import numpy as np
import torch

from scripts.agent.wheelleg_2027.closed_loop_hold import physical_state, measured_geometry, read_pair
from scripts.agent.wheelleg_2027.release_static_hold import measure
from scripts.agent.wheelleg_2027.smooth_spring_replay import interpolated_load

JOINTS=("lf0","lf00","rf0","rf00")
MOTORS=("lf","lr","rf","rr")
LABELS=("此前零摩擦/零阻尼", "仅阻尼对照", "摩擦+阻尼候选")


def audit(args):
    args.output.mkdir(parents=True,exist_ok=False)
    controller=json.loads((args.previous/"controller.json").read_text())
    statistics=json.loads(args.statistics.read_text())
    model=mujoco.MjModel.from_binary_path(str(args.previous/"current_knee_limits/fixed.mjb"))
    params={name:dict(damping_Nms_rad=float(model.dof_damping[model.joint(name).dofadr[0]]),
                      frictionloss_Nm=float(model.dof_frictionloss[model.joint(name).dofadr[0]]),
                      armature_kg_m2=float(model.dof_armature[model.joint(name).dofadr[0]])) for name in JOINTS}
    cache={};cases=[]
    with zipfile.ZipFile(statistics["archive"]) as archive:
        root=next(n.rsplit("/",1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        for i,case in enumerate(controller["cases"]):
            data=read_pair(archive,root,statistics,case["target_mm"])[0]
            mask=(data["elapsed_ms"]>=case["log_window_s"][0]*1000)&(data["elapsed_ms"]<=case["log_window_s"][1]*1000)&(data["phase"]==3)
            q=np.column_stack([data[m+"_angle_rad"][mask] for m in MOTORS])
            v=np.column_stack([data[m+"_speed_rad_s"][mask] for m in MOTORS])
            time=data["elapsed_ms"][mask]/1000
            torque=np.column_stack([data[m+"_feedback_torque_Nm"][mask] for m in MOTORS])
            cache[f"c{i}_time_s"]=time;cache[f"c{i}_angles_rad"]=q;cache[f"c{i}_speed_rad_s"]=v;cache[f"c{i}_torque_Nm"]=torque
            cases.append(dict(target_mm=case["target_mm"],log_window_s=case["log_window_s"],
                              angle_span_deg=np.rad2deg(np.ptp(q,axis=0)).tolist(),
                              speed_p95_abs_rad_s=np.quantile(abs(v),.95,axis=0).tolist(),
                              nearly_zero_speed_fraction=(abs(v)<.012).mean(axis=0).tolist(),
                              torque_first_last_half_second_Nm=(np.mean(torque[time>=time[-1]-.5],axis=0)-np.mean(torque[time<=time[0]+.5],axis=0)).tolist()))
            print("Audited hold velocities",case["target_mm"],flush=True)
    np.savez_compressed(args.output/"raw-hold.npz",**cache)
    # Alternate target lengths are reserved for checking a frozen resistance candidate.
    fit=[t for t in range(160,321,20)];validation=[t for t in range(150,311,20)]
    result=dict(joints=params,cases=cases,fit_targets_mm=fit,validation_targets_mm=validation,
                limit_conflict_targets_mm=[140,330],source_archive_sha256=statistics["archive_sha256"],
                scope="holding-window resistance diagnostic, not unique identification of individual motor friction",
                held_fixed=["PID gains and integral initialization","load lookup","masses and inertia","joint zero and torque scale","level chassis","1ms timing"],
                parameterization="nonnegative Coulomb friction and viscous damping, initially shared by four hips; selected per side with the same front/rear parameters")
    (args.output/"audit.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")


def candidates(args):
    if args.memory_parameters:
        return json.loads(args.memory_parameters.read_text())["candidates"]
    if args.profile:
        profile=json.loads(args.profile.read_text())
        resistance=profile["hip_resistance"]
        return [dict(label="同负载表零摩擦/零阻尼",frictionloss_Nm=[0.]*4,damping_Nms_rad=[0.]*4),
                dict(label="保存的完整负载参数",frictionloss_Nm=resistance["frictionloss_Nm"],damping_Nms_rad=resistance["damping_Nms_rad"])]
    if args.parameters:
        return json.loads(args.parameters.read_text())["candidates"]
    return [dict(label=f"f{f:g}_b{b:g}",frictionloss_Nm=[f]*4,damping_Nms_rad=[b]*4)
            for f in (0.,.125,.25,.5,1.,2.,3.,4.,6.) for b in (0.,.1,.5,2.,8.)]


def simulate(args):
    import warp as wp
    import mujoco_warp as mw
    settings=candidates(args)
    folder=args.output/args.run_name;folder.mkdir(exist_ok=False)
    controller=json.loads((args.previous/"controller.json").read_text())
    bundle=json.loads(args.lookup.read_text())
    profile=json.loads(args.profile.read_text()) if args.profile else None
    load_sides=profile["passive_joint_load"]["sides"] if profile else bundle["sides"]
    if profile:
        if profile["provenance"]["source_lookup_sha256"]!=hashlib.sha256(args.lookup.read_bytes()).hexdigest():
            raise ValueError("Saved holding profile is paired with a different load calibration")
    with np.load(args.previous/"controller-inputs.npz") as data:inputs={k:data[k].copy() for k in data.files}
    count=len(controller["cases"]);branches=len(settings);worlds=count*branches;dt=.001
    steps=round(controller.get("duration_s",5.)/dt);frames=steps//20+1
    memory=json.loads(args.memory_parameters.read_text()) if args.memory_parameters else None
    if steps%20:raise ValueError("Holding duration must be a multiple of 20ms")
    model=mujoco.MjModel.from_binary_path(str(args.previous/"current_knee_limits/fixed.mjb"))
    if args.range_setting=="recorded_knee_range":
        relaxed=mujoco.MjModel.from_binary_path(str(args.previous/"recorded_knee_range/fixed.mjb"))
        model.jnt_range[:]=relaxed.jnt_range
    active=[int(model.joint(n).dofadr[0]) for n in JOINTS]
    hip_q=[int(model.joint(n).qposadr[0]) for n in ("lf0","rf0")]
    hip_v=[int(model.joint(n).dofadr[0]) for n in ("lf0","rf0")]
    knee_v=[int(model.joint(n).dofadr[0]) for n in ("lf1","rf1")]
    motors=[model.actuator(n+"_motor").id for n in JOINTS]
    if args.friction_constraint=="firm":
        # Reduce numerical creep of static friction without changing the loop constraints.
        model.dof_solref[active]=[.002,1.]
        model.dof_solimp[active]=[.999,.9999,.001,.5,2.]
    if profile:
        # Load the complete saved profile, including the static-friction numerical response.
        model.dof_solref[active]=profile["friction_constraint"]["solref"]
        model.dof_solimp[active]=profile["friction_constraint"]["solimp"]
    if abs(model.opt.timestep-dt)>1e-12:raise ValueError("Physical timestep differs from controller interval")
    friction=np.tile(model.dof_frictionloss,(worlds,1)).astype(np.float32)
    damping=np.tile(model.dof_damping,(worlds,1)).astype(np.float32)
    friction[:,active]=np.tile([p["frictionloss_Nm"] for p in settings],(count,1))
    damping[:,active]=np.tile([p["damping_Nms_rad"] for p in settings],(count,1))
    assert friction.min()>=0 and damping.min()>=0
    mujoco.mj_saveModel(model,str(folder/"fixed.mjb"))
    repeated=lambda key:np.repeat([inputs[f"c{i}_{key}"] for i in range(count)],branches,axis=0)
    series=lambda key:np.repeat(np.stack([inputs[f"c{i}_{key}"] for i in range(count)],axis=1),branches,axis=1)
    wp.init();saved_q=[];saved_v=[];saved_torque=[];saved_cad=[];saved_friction=[];saved_i=[];saved_memory=[]
    with wp.ScopedDevice("cuda:0"):
        gm=mw.put_model(model,batch_sizes={"dof_frictionloss":worlds,"dof_damping":worlds})
        gm.dof_frictionloss.assign(friction);gm.dof_damping.assign(damping)
        np.testing.assert_array_equal(gm.dof_frictionloss.numpy(),friction)
        np.testing.assert_array_equal(gm.dof_damping.numpy(),damping)
        gd=mw.put_data(model,mujoco.MjData(model),nworld=worlds,nconmax=16,njmax=128)
        gd.qpos.assign(repeated("initial_qpos").astype(np.float32));gd.qvel.assign(np.zeros((worlds,model.nv),np.float32))
        q=wp.to_torch(gd.qpos);v=wp.to_torch(gd.qvel);ctrl=wp.to_torch(gd.ctrl);external=wp.to_torch(gd.qfrc_applied)
        device=lambda a,dtype=torch.float32:torch.tensor(a,device="cuda:0",dtype=dtype)
        gains=device(repeated("gains"));kp,ki,kd=(gains[:,:,j] for j in range(3))
        integral=device(repeated("initial_integral_N"));origin=device(repeated("initial_log_angles"))
        targets=device(series("target_m"));ages=device(series("feedback_age_us"));valid=device(series("feedback_valid"),torch.bool)
        feedback_torque=device(series("real_torque_feedback")) if args.feedback_drive else None
        lookup=importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring").GasSpringLookup(model,"cuda:0",prefix="")
        load=[(device(load_sides[s]["length_m"]),device(load_sides[s]["passive_cad_torque_Nm"])) for s in ("left","right")]
        geometry=[[(device(inputs["geometry_length_m"]),device(inputs["geometry_motor_map"][:,s,row])) for s in range(2)] for row in range(2)]
        state=physical_state(q,v,lookup,hip_q,hip_v,knee_v)
        if memory:
            stiffness=device(np.tile([p["memory_stiffness_N_m"] for p in settings],(count,1)))
            capacity=device(np.tile([p["memory_capacity_N"] for p in settings],(count,1)))
            initial_memory=np.repeat(memory["initial_axial_force_N"],branches,axis=0).reshape(count,branches,2)
            for b,p in enumerate(settings):
                if "initial_primary_force_N" in p:initial_memory[:,b]=p["initial_primary_force_N"]
            initial_memory=initial_memory.reshape(worlds,2)
            memory_force=device(initial_memory).clamp(-capacity,capacity)
            previous_length=state[0].clone()
            relaxation_time=device(np.tile([p.get("relaxation_time_s",[1e30,1e30]) for p in settings],(count,1)))
            equilibrium_coefficients=device(np.tile([p.get("equilibrium_coefficients_N",[[0.,0.,0.],[0.,0.,0.]]) for p in settings],(count,1,1)))
            relaxation_fraction=-torch.expm1(-dt/relaxation_time)
            release_distance=device(np.tile([p.get("memory_release_distance_m",[1e30,1e30]) for p in settings],(count,1)))
            release_retention=device(np.tile([p.get("memory_release_retention",[1.,1.]) for p in settings],(count,1)))
            release_anchor=previous_length.clone()
            release_count=torch.zeros_like(memory_force,dtype=torch.int32)
            secondary_stiffness=device(np.tile([p.get("secondary_stiffness_N_m",[0.,0.]) for p in settings],(count,1)))
            secondary_time=device(np.tile([p.get("secondary_time_s",[1.,1.]) for p in settings],(count,1)))
            secondary_coefficients=device(np.tile([p.get("secondary_equilibrium_N",[[0.,0.,0.],[0.,0.,0.]]) for p in settings],(count,1,1)))
            secondary_anchor=previous_length.clone();anchor_x=(secondary_anchor-.24)/.1
            secondary_equilibrium=secondary_coefficients[:,:,0]+secondary_coefficients[:,:,1]*anchor_x+secondary_coefficients[:,:,2]*anchor_x.square()
            for b,p in enumerate(settings):
                if "secondary_equilibrium_anchor_N" in p:secondary_equilibrium[b::branches]=device(p["secondary_equilibrium_anchor_N"])
            secondary_stress=-secondary_equilibrium.clone()
            for b,p in enumerate(settings):
                if "initial_secondary_stress_N" in p:secondary_stress[b::branches]=device(p["initial_secondary_stress_N"])
            secondary_current=device(np.repeat([p.get("secondary_equilibrium_mode")=="current_length" for p in settings],2).reshape(branches,2).repeat(count,axis=0),torch.bool)
            secondary_fraction=-torch.expm1(-dt/secondary_time)
            total_memory_force=memory_force+secondary_equilibrium+secondary_stress
            memory_work=torch.zeros_like(memory_force)
            def memory_energy(current_length,current_force):
                delta=current_length-.24
                eq=equilibrium_coefficients[:,:,0]+equilibrium_coefficients[:,:,1]*delta/.1
                effective=(stiffness+equilibrium_coefficients[:,:,1]/.1).clamp_min(1e-6)
                potential=-equilibrium_coefficients[:,:,0]*delta-.5*equilibrium_coefficients[:,:,1]/.1*delta.square()
                sec_eq_potential=-secondary_coefficients[:,:,0]*delta-.5*secondary_coefficients[:,:,1]/.1*delta.square()
                sec_eq_effective=(secondary_stiffness+secondary_coefficients[:,:,1]/.1).clamp_min(1e-6)
                sec_anchor_energy=-secondary_equilibrium*(current_length-secondary_anchor)+.5*secondary_stress.square()/secondary_stiffness.clamp_min(1e-6)
                secondary_energy=torch.where(secondary_current,sec_eq_potential+.5*secondary_stress.square()/sec_eq_effective,sec_anchor_energy)
                return potential+.5*(current_force-eq).square()/effective+secondary_energy
            initial_memory_energy=memory_energy(previous_length,memory_force)
        history_q=state[3].repeat(6,1,1,1);history_v=state[4].repeat(6,1,1,1)
        wi=torch.arange(worlds,device="cuda:0")[:,None,None]
        si=torch.arange(2,device="cuda:0")[None,:,None];ji=torch.arange(2,device="cuda:0")[None,None,:]
        last_request=torch.zeros((worlds,2,2),device="cuda:0")
        mw.forward(gm,gd)
        with wp.ScopedCapture() as capture:mw.step(gm,gd)
        for step in range(steps+1):
            length,rate,phi,angles,omega=physical_state(q,v,lookup,hip_q,hip_v,knee_v)
            slot=step%6;history_q[slot]=angles;history_v[slot]=omega
            delay=torch.round(ages[step].reshape(worlds,2,2)/1000).long().clamp(0,5)
            slots=(slot-delay)%6
            aq=history_q[slots,wi,si,ji];av=history_v[slots,wi,si,ji]
            aq=origin+torch.round((aq-origin)/(25/65535))*(25/65535)
            av=torch.floor((av+45)/90*4095).clamp(0,4095)/4095*90-45
            measured_length,measured_rate,af,ar=measured_geometry(aq,av)
            good=valid[step];error=targets[step]-measured_length
            if step>0:integral=torch.where(good[:,None],integral+ki*error*dt,integral)
            force=kp*error+integral-kd*measured_rate
            torque=(torch.stack((af,ar),dim=-1)*force[:,:,None]).clamp(-54,54)
            torque=torch.where(good[:,None,None],torque,last_request);last_request=torque
            if args.feedback_drive:
                # Logged feedback torque is the input; PID states do not drive this branch.
                torque=feedback_torque[step].reshape(worlds,2,2)
            motor_map=torch.stack([interpolated_load(length,row).reshape(worlds,2,2) for row in geometry],dim=2)
            cad=torch.matmul(motor_map,torque[:,:,:,None]).reshape(worlds,4)
            if memory:
                # Elastic pre-sliding stores force; yielding dissipates energy at the force cap.
                x=(previous_length-.24)/.1
                if step>0:memory_work+=total_memory_force*(length-previous_length)
                equilibrium=equilibrium_coefficients[:,:,0]+equilibrium_coefficients[:,:,1]*x+equilibrium_coefficients[:,:,2]*x.square()
                if step>0:
                    memory_force=(memory_force+(equilibrium-memory_force)*relaxation_fraction
                                  -stiffness*relaxation_time*relaxation_fraction/dt*(length-previous_length)).clamp(-capacity,capacity)
                    current_x=(length-.24)/.1
                    current_equilibrium=equilibrium_coefficients[:,:,0]+equilibrium_coefficients[:,:,1]*current_x+equilibrium_coefficients[:,:,2]*current_x.square()
                    released=abs(length-release_anchor)>=release_distance
                    # Partial stress release reduces stored elastic energy; no future log sample is used.
                    memory_force=torch.where(released,current_equilibrium+release_retention*(memory_force-current_equilibrium),memory_force).clamp(-capacity,capacity)
                    release_anchor=torch.where(released,length,release_anchor)
                    release_count+=released.to(torch.int32)
                    sec_k=torch.where(secondary_current,secondary_stiffness+secondary_coefficients[:,:,1]/.1,secondary_stiffness)
                    secondary_stress=(secondary_stress*(1-secondary_fraction)-sec_k*secondary_time*secondary_fraction/dt*(length-previous_length)).clamp(-capacity,capacity)
                cx=(length-.24)/.1
                sec_eq_now=secondary_coefficients[:,:,0]+secondary_coefficients[:,:,1]*cx+secondary_coefficients[:,:,2]*cx.square()
                total_memory_force=memory_force+torch.where(secondary_current,sec_eq_now,secondary_equilibrium)+secondary_stress
                previous_length=length.clone()
                _,_,true_af,true_ar=measured_geometry(angles,omega)
                radial_map=torch.matmul(motor_map,torch.stack((true_af,true_ar),dim=-1)[:,:,:,None]).reshape(worlds,4)
            if step%20==0:
                saved_q.append(q.cpu().numpy().copy());saved_v.append(v[:,active].cpu().numpy().copy())
                saved_torque.append(torque.reshape(worlds,4).cpu().numpy().copy());saved_cad.append(cad.cpu().numpy().copy());saved_i.append(integral.cpu().numpy().copy())
                if memory:saved_memory.append(total_memory_force.cpu().numpy().copy())
                # Keep the native friction constraint reaction separately from loop forces.
                types=wp.to_torch(gd.efc.type);ids=wp.to_torch(gd.efc.id);forces=wp.to_torch(gd.efc.force)
                row=torch.arange(gd.njmax,device="cuda:0")[None,:]
                is_friction=(types==int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF))&(row<wp.to_torch(gd.nefc)[:,None])
                reaction=torch.stack([torch.where(is_friction&(ids==j),forces,0.).sum(1) for j in active],dim=1)
                saved_friction.append(reaction.cpu().numpy().copy())
            if step==steps:break
            ctrl.zero_();external.zero_();ctrl[:,motors]=cad
            external[:,active]=interpolated_load(length,load)
            if memory:external[:,active]+=radial_map*total_memory_force.repeat_interleave(2,dim=1)
            wp.capture_launch(capture.graph)
            if step%1000==0:print(args.run_name,step,"worlds",worlds,flush=True)
    poses=np.array(saved_q).reshape(frames,count,branches,model.nq)
    torque=np.array(saved_torque).reshape(frames,count,branches,4)
    all_cases=[]
    for i,case in enumerate(controller["cases"]):
        ref=inputs[f"c{i}_reference_qpos"];observed=measure(model,ref)
        simulated=measure(model,poses[:,i].reshape(-1,model.nq)).reshape(frames,branches,2,2)
        error=simulated-observed[:,None];error[...,1]=(error[...,1]+np.pi)%(2*np.pi)-np.pi
        real_torque=inputs[f"c{i}_real_torque_feedback"][::20]
        torque_error=torque[:,i]-real_torque[:,None]
        all_cases.append(dict(**case,length_rmse_mm=(np.sqrt(np.mean(error[...,0]**2,axis=0))*1000).tolist(),
                              swing_rmse_deg=np.rad2deg(np.sqrt(np.mean(error[...,1]**2,axis=0))).tolist(),
                              torque_rmse_Nm=np.sqrt(np.mean(torque_error**2,axis=0)).tolist(),
                              tail_torque_rmse_Nm=np.sqrt(np.mean(torque_error[-100:]**2,axis=0)).tolist(),
                              tail_model_mean_Nm=np.mean(torque[-100:,i],axis=0).tolist(),
                              tail_log_mean_Nm=real_torque[-100:].mean(0).tolist()))
        if args.feedback_drive:
            item=all_cases[-1]
            item["input_torque_replay_rmse_Nm"]=item.pop("torque_rmse_Nm")
            item["input_tail_replay_rmse_Nm"]=item.pop("tail_torque_rmse_Nm")
            item["torque_is_prescribed_input"]=True
        extra={"memory_axial_force_N":np.array(saved_memory).reshape(frames,count,branches,2)[:,i],
               "memory_work_J":memory_work.cpu().numpy().reshape(count,branches,2)[i],
               "memory_energy_change_J":(memory_energy(previous_length,memory_force)-initial_memory_energy).cpu().numpy().reshape(count,branches,2)[i]} if memory else {}
        if memory:extra["memory_release_count"]=release_count.cpu().numpy().reshape(count,branches,2)[i]
        if not args.feedback_drive:extra["integral_output_N"]=np.array(saved_i).reshape(frames,count,branches,2)[:,i]
        np.savez_compressed(folder/f"target_{case['target_mm']}mm.npz",elapsed_s=np.arange(frames)*.02,poses=poses[:,i],reference_qpos=ref,
                            model_measurements=simulated,log_measurements=observed,model_torque_log_Nm=torque[:,i],
                            real_torque_feedback_Nm=real_torque,real_torque_request_Nm=inputs[f"c{i}_real_torque_request"][::20],
                            cad_motor_request_Nm=np.array(saved_cad).reshape(frames,count,branches,4)[:,i],
                            motor_velocity_rad_s=np.array(saved_v).reshape(frames,count,branches,4)[:,i],
                            native_friction_reaction_Nm=np.array(saved_friction).reshape(frames,count,branches,4)[:,i],**extra)
    result=dict(candidates=settings,cases=all_cases,range_setting=args.range_setting,friction_constraint=args.friction_constraint,physics_dt_s=dt,controller_dt_s=dt,
                physics_backend="MuJoCo Warp CUDA",learning_updates=0,source_controller=str(args.previous),
                lookup_sha256=hashlib.sha256(args.lookup.read_bytes()).hexdigest(),
                saved_profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest() if profile else None,
                duration_s=steps*dt,
                memory_parameters_sha256=hashlib.sha256(args.memory_parameters.read_bytes()).hexdigest() if memory else None,
                drive_mode="measured_feedback_torque_open_loop" if args.feedback_drive else "log_reconstructed_closed_loop",
                torque_metrics_are_predictions=not args.feedback_drive,
                friction_model="MuJoCo native dof_frictionloss constraints; viscous torque=-damping*qvel",
                only_changed_physics=["four hip dof_frictionloss","four hip dof_damping","four hip friction constraint response when explicitly firm","optional axial memory branch when explicitly configured"],
                source_request_peak_Nm=float(abs(torque).max()),cad_request_peak_Nm=float(abs(np.array(saved_cad)).max()))
    (folder/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")


def select(args):
    result=json.loads((args.output/args.run_name/"report.json").read_text())
    audit=json.loads((args.output/"audit.json").read_text())
    fit=[c for c in result["cases"] if c["target_mm"] in audit["fit_targets_mm"]]
    length=np.sqrt(np.mean(np.array([c["length_rmse_mm"] for c in fit])**2,axis=0))
    angle=np.sqrt(np.mean(np.array([c["swing_rmse_deg"] for c in fit])**2,axis=0))
    torque=np.sqrt(np.mean(np.array([c["torque_rmse_Nm"] for c in fit]).reshape(len(fit),-1,2,2)**2,axis=(0,3)))
    # Fixed scales balance all three requested quantities; they are not acceptance limits.
    score=(length/.5)**2+(angle/1.)**2+(torque/1.)**2
    assert np.isfinite(score).all()
    pool=result["candidates"]
    zero=[i for i,p in enumerate(pool) if max(p["frictionloss_Nm"])==0]
    base=next(i for i,p in enumerate(pool) if max(p["frictionloss_Nm"]+p["damping_Nms_rad"])==0)
    damp=[min(zero,key=lambda i:score[i,s]) for s in range(2)]
    best=[int(np.argmin(score[:,s])) for s in range(2)]
    candidates=[]
    for label,ids in zip(LABELS,([base,base],damp,best)):
        candidates.append(dict(label=label,frictionloss_Nm=sum([pool[i]["frictionloss_Nm"][2*s:2*s+2] for s,i in enumerate(ids)],[]),
                               damping_Nms_rad=sum([pool[i]["damping_Nms_rad"][2*s:2*s+2] for s,i in enumerate(ids)],[])))
    ranking=[dict(**p,fit_length_rmse_mm=length[i].tolist(),fit_swing_rmse_deg=angle[i].tolist(),
                  fit_torque_rmse_Nm=torque[i].tolist(),score=score[i].tolist()) for i,p in enumerate(pool)]
    selection=dict(candidates=candidates,source_sweep=args.run_name,friction_constraint=result["friction_constraint"],fit_targets_mm=audit["fit_targets_mm"],validation_targets_mm=audit["validation_targets_mm"],
                   selected_grid_indices=best,damping_only_grid_indices=damp,
                   selection_rule="per-side mean square: length/0.5mm, swing/1degree, both hip torque/1Nm; fit targets only",
                   scales_are_acceptance_thresholds=False,rankings=ranking,
                   identification_limit="same-side front/rear share resistance; holding logs do not uniquely identify four independent motor parameters",
                   parameter_status="diagnostic effective resistance, not measured motor friction/damping")
    (args.output/(args.run_name+"-parameters.json")).write_text(json.dumps(selection,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(candidates,indent=2,ensure_ascii=False))


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    folder=args.output/args.run_name
    result=json.loads((folder/"report.json").read_text());audit=json.loads((args.output/"audit.json").read_text())
    pool=result["candidates"];colors=("#8e969e","#c39726","#da6539")
    bundle=json.loads(args.lookup.read_text());baseline=Path(bundle["baseline"])
    display=mujoco.MjModel.from_binary_path(str(baseline/"fixtures/display.mjb"))
    fixed=mujoco.MjModel.from_binary_path(str(folder/"fixed.mjb"))
    viewer=args.output/("viewer_"+args.run_name);viewer.mkdir(exist_ok=True)
    playlist=[]
    for case in result["cases"]:
        target=case["target_mm"];out=viewer/f"target_{target}mm";out.mkdir(exist_ok=True)
        with np.load(folder/f"target_{target}mm.npz") as data:z={k:data[k].copy() for k in data.files}
        time=z["elapsed_s"]
        fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True)
        for side in range(2):
            axes[0,side].plot(time,z["log_measurements"][:,side,0]*1000,color="#2675b5",label="实机日志")
            axes[1,side].plot(time,np.rad2deg(z["log_measurements"][:,side,1]),color="#2675b5",label="实机日志")
            for j in range(2):
                axes[j+2,side].plot(time,z["real_torque_feedback_Nm"][:,side*2+j],color="#2675b5",label="实机反馈")
            for branch,p in enumerate(pool):
                style=dict(color=colors[branch],label=p["label"],lw=1.2,alpha=.9)
                axes[0,side].plot(time,z["model_measurements"][:,branch,side,0]*1000,**style)
                axes[1,side].plot(time,np.rad2deg(z["model_measurements"][:,branch,side,1]),**style)
                for j in range(2):axes[j+2,side].plot(time,z["model_torque_log_Nm"][:,branch,side*2+j],**style)
            axes[0,side].set(title="左腿" if side==0 else "右腿",ylabel="腿长 / mm")
            axes[1,side].set(ylabel="摆角 / °")
            axes[2,side].set(ylabel="前髋保持力矩 / N·m")
            axes[3,side].set(ylabel="后髋保持力矩 / N·m",xlabel="保持时间 / s")
        for ax in axes.flat:ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);axes[2,0].legend(fontsize=8)
        last=pool[-1];part="选参点" if target in audit["fit_targets_mm"] else "留出验证点"
        fig.suptitle(f"{target/10:g} cm（{part}）· 只改变四髋被动阻力 · 同一日志PID与负载表\n候选摩擦 {last['frictionloss_Nm']} N·m；阻尼 {last['damping_Nms_rad']} N·m·s/rad · 摆矩请求0",fontsize=12)
        fig.tight_layout();fig.savefig(out/"signals.png",dpi=150)
        if target in (220,230):fig.savefig(args.output/f"comparison_{args.run_name}_{target}mm.png",dpi=180)
        plt.close(fig)
        values={};specs=[]
        for branch,key in ((2,"qpos"),(0,"qpos_before"),(1,"qpos_damping")):
            poses=np.zeros((len(time),display.nq))
            for tag,source in (("log",z["reference_qpos"]),("fit",z["poses"][:,branch])):
                for j in range(fixed.njnt):poses[:,display.joint(tag+"/"+fixed.joint(j).name).qposadr[0]]=source[:,fixed.jnt_qposadr[j]]
            values[key]=poses;lk=f"b{branch}_length_m";ak=f"b{branch}_swing_rad";tk=f"b{branch}_torque_Nm"
            values[lk]=z["model_measurements"][:,branch,:,0];values[ak]=z["model_measurements"][:,branch,:,1];values[tk]=z["model_torque_log_Nm"][:,branch]
            specs.append(dict(label=pool[branch]["label"],qpos=key,length=lk,angle=ak,torque=tk))
        values.update(time_s=time,log_length_m=z["log_measurements"][:,:,0],log_swing_rad=z["log_measurements"][:,:,1],
                      real_torque_feedback_Nm=z["real_torque_feedback_Nm"],log_phase=np.full(len(time),3),
                      log_limit_violations=np.full(len(time),int(target in (140,330) and result["range_setting"]=="current_knee_limits")))
        np.savez_compressed(out/"replay.npz",**values)
        if not (out/"display.mjb").exists():os.link(baseline/"fixtures/display.mjb",out/"display.mjb")
        (out/"report.json").write_text(json.dumps(dict(target_mm=target,clipped_motor_torque_steps=0,viewer_title="四髋摩擦阻尼与实机日志对比",
                fit_label="模型闭环 · 阻力参数对照",viewer_description="20组双腿保持，蓝色实机日志重建、橙色模型。切换此前基线、仅阻尼、摩擦候选。参数在9个腿长选定，另9点留出检查；14/33cm限位冲突单列。关节仅起点初始化，0学习更新。",
                time_axis_label="保持时间 / 秒",context_description=f"{part}，原日志8.48～13.48s；固定水平机身、摆矩0。候选四髋摩擦{last['frictionloss_Nm']}Nm，阻尼{last['damping_Nms_rad']}Nm·s/rad。只代表本数据的等效阻力，非四电机独立实测值。",
                replay_variants=specs),indent=2,ensure_ascii=False)+"\n")
        playlist.append(dict(target_mm=target,folder=out.name,source_window_s=[0.,5.],saved_window_s=[0.,5.]))
    (viewer/"playlist.json").write_text(json.dumps(dict(complete=True,expected_trials=20,source_csv_count=40,initial_target_mm=220,cases=playlist),indent=2)+"\n")
    summary={}
    for split,targets in (("fit",audit["fit_targets_mm"]),("validation",audit["validation_targets_mm"]),("all_in_range",audit["fit_targets_mm"]+audit["validation_targets_mm"])):
        subset=[c for c in result["cases"] if c["target_mm"] in targets]
        summary[split]=dict(targets_mm=targets,
                           length_rmse_mm=np.sqrt(np.mean(np.array([c["length_rmse_mm"] for c in subset])**2,axis=0)).tolist(),
                           swing_rmse_deg=np.sqrt(np.mean(np.array([c["swing_rmse_deg"] for c in subset])**2,axis=0)).tolist(),
                           torque_rmse_Nm=np.sqrt(np.mean(np.array([c["torque_rmse_Nm"] for c in subset]).reshape(len(subset),3,2,2)**2,axis=(0,3))).tolist())
    (folder/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True)
    cases=sorted([c for c in result["cases"] if c["target_mm"] not in (140,330)],key=lambda c:c["target_mm"])
    for side in range(2):
        for branch,p in enumerate(pool):
            for row,key in enumerate(("length_rmse_mm","swing_rmse_deg","torque_rmse_Nm")):
                vals=[c[key][branch][side] if row<2 else np.sqrt(np.mean(np.array(c[key][branch])[side*2:side*2+2]**2)) for c in cases]
                axes[row,side].plot([c["target_mm"] for c in cases],vals,"o-",color=colors[branch],label=p["label"],ms=4)
        axes[0,side].set(title="左腿" if side==0 else "右腿",ylabel="腿长误差 / mm")
        axes[1,side].set(ylabel="摆角误差 / °")
        axes[2,side].set(ylabel="双髋力矩误差 / N·m",xlabel="腿长目标 / mm")
    for ax in axes.flat:ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("范围内18点 · 5秒均方根误差 · 偶数厘米选参 / 奇数厘米留出检查",fontsize=13)
    fig.tight_layout();fig.savefig(args.output/f"all_targets_{args.run_name}.png",dpi=170);plt.close(fig)


def verify(args):
    folder=args.output/args.run_name
    result=json.loads((folder/"report.json").read_text());selection=json.loads(args.parameters.read_text())
    assert result["candidates"]==selection["candidates"]
    audit=json.loads((args.output/"audit.json").read_text())
    assert not set(audit["fit_targets_mm"])&set(audit["validation_targets_mm"])
    model=mujoco.MjModel.from_binary_path(str(folder/"fixed.mjb"))
    original=mujoco.MjModel.from_binary_path(str(args.previous/"current_knee_limits/fixed.mjb"))
    for field in ("jnt_range","body_mass","body_inertia","body_ipos","body_iquat","dof_armature","eq_data","eq_solref","eq_solimp","actuator_ctrlrange","actuator_forcerange","geom_friction"):
        np.testing.assert_array_equal(getattr(model,field),getattr(original,field))
    active=[int(model.joint(n).dofadr[0]) for n in JOINTS]
    max_friction_excess=0.;max_baseline_length=0.;max_baseline_angle=0.;initial_error=0.;frames=0;work=[]
    for case in result["cases"]:
        with np.load(folder/f"target_{case['target_mm']}mm.npz") as z:
            assert all(np.isfinite(z[k]).all() for k in z.files)
            initial_error=max(initial_error,float(abs(z["poses"][0]-z["reference_qpos"][0]).max()))
            np.testing.assert_allclose(z["poses"][0],np.tile(z["reference_qpos"][0],(3,1)),atol=1e-7)
            limits=np.array([c["frictionloss_Nm"] for c in result["candidates"]])
            max_friction_excess=max(max_friction_excess,float(np.max(abs(z["native_friction_reaction_Nm"])-limits[None])))
            friction_work=np.trapezoid((z["native_friction_reaction_Nm"]*z["motor_velocity_rad_s"]).sum(-1),z["elapsed_s"],axis=0)
            work.append(friction_work.tolist());frames+=z["poses"].shape[0]*3
            with np.load(args.previous/"current_knee_limits"/f"target_{case['target_mm']}mm.npz") as old:
                diff=z["model_measurements"][:,0]-old["model_measurements"][:,2]
                max_baseline_length=max(max_baseline_length,float(abs(diff[...,0]).max())*1000)
                max_baseline_angle=max(max_baseline_angle,float(np.rad2deg(abs(diff[...,1]).max())))
    assert max_friction_excess<1e-4
    assert result["source_request_peak_Nm"]<=54.000001 and result["cad_request_peak_Nm"]<80
    chosen=result["candidates"][-1]
    model.dof_frictionloss[active]=chosen["frictionloss_Nm"];model.dof_damping[active]=chosen["damping_Nms_rad"]
    mujoco.mj_saveModel(model,str(folder/"candidate.mjb"))
    # Compare the same static-friction forward dynamics in native MuJoCo and Warp.
    with np.load(folder/"target_220mm.npz") as z:pose=z["reference_qpos"][0].copy();drive=z["cad_motor_request_Nm"][0,2].copy()
    data=mujoco.MjData(model);data.qpos[:]=pose.astype(np.float32);data.qvel[:]=0.
    motors=[model.actuator(n+"_motor").id for n in JOINTS];data.ctrl[motors]=drive
    bundle=json.loads(args.lookup.read_text());sides=measure(model,pose[None])[0]
    for s,side in enumerate(("left","right")):
        table=bundle["sides"][side]
        data.qfrc_applied[active[2*s:2*s+2]]=[np.interp(sides[s,0],table["length_m"],np.array(table["passive_cad_torque_Nm"])[:,j]) for j in range(2)]
    mujoco.mj_forward(model,data);native=data.qacc.copy()
    import warp as wp
    import mujoco_warp as mw
    wp.init()
    with wp.ScopedDevice("cuda:0"):
        gm=mw.put_model(model);gd=mw.put_data(model,data,nworld=1,nconmax=16,njmax=128)
        mw.forward(gm,gd);gpu=wp.to_torch(gd.qacc).cpu().numpy()[0]
        mw.step(gm,gd);gpu_pose=wp.to_torch(gd.qpos).cpu().numpy()[0]
    forward_error=float(abs(gpu-native).max())
    mujoco.mj_step(model,data)
    # Stiff constraints amplify float32 acceleration differences; compare the actual 1ms motion.
    one_step_pose_error=float(abs(gpu_pose-data.qpos).max())
    np.testing.assert_allclose(gpu_pose,data.qpos,atol=2e-6,rtol=0.)
    motion_difference=measure(model,np.stack((gpu_pose,data.qpos)))
    one_step_length_error=float(abs(np.diff(motion_difference[:,:,0],axis=0)).max()*1000)
    one_step_angle_error=float(np.rad2deg(abs(np.diff(motion_difference[:,:,1],axis=0)).max()))
    assert one_step_length_error<.001 and one_step_angle_error<.001
    checks=dict(trajectories=60,frames_checked=frames,finite=True,initial_qpos_max_error_rad=initial_error,
                source_request_peak_Nm=result["source_request_peak_Nm"],cad_request_peak_Nm=result["cad_request_peak_Nm"],
                max_friction_capacity_excess_Nm=max_friction_excess,native_vs_warp_initial_qacc_max_error=forward_error,
                native_vs_warp_1ms_qpos_max_error_rad=one_step_pose_error,
                native_vs_warp_1ms_leg_length_difference_mm=one_step_length_error,
                native_vs_warp_1ms_swing_difference_deg=one_step_angle_error,
                baseline_vs_previous_max_length_difference_mm=max_baseline_length,baseline_vs_previous_max_swing_difference_deg=max_baseline_angle,
                friction_work_J_by_case=work,selected_without_validation_targets=True,learning_updates=0,
                candidate_model_sha256=hashlib.sha256((folder/"candidate.mjb").read_bytes()).hexdigest(),
                limitations="same calibration data supplied the static load table; parameter holdout only, no independent real-world calibration")
    (folder/"verification.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps({k:v for k,v in checks.items() if k!="friction_work_J_by_case"},indent=2))


def video(args):
    import copy
    import xml.etree.ElementTree as ET
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw,ImageFont
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    folder=args.output/args.run_name;result=json.loads((folder/"report.json").read_text())
    bundle=json.loads(args.lookup.read_text());baseline=Path(bundle["baseline"])
    root=ET.parse(baseline/"fixtures/display.xml").getroot();world=root.find("worldbody")
    left=next(b for b in world.findall("body") if b.get("name")=="log/base_link")
    right=next(b for b in world.findall("body") if b.get("name")=="fit/base_link")
    middle=copy.deepcopy(right)
    for n in middle.iter():
        if "name" in n.attrib:n.set("name",n.get("name").replace("fit/","before/",1))
        if n.tag=="geom" and n.get("group")!="3":n.set("rgba",".6 .65 .7 1")
    middle.find("geom").set("rgba",".45 .48 .52 .3")
    for body,x in ((left,-.75),(middle,0.),(right,.75)):body.set("pos",f"{x} 0 .8")
    world.append(middle)
    path=folder/"three_models.xml";path.write_text(ET.tostring(root,encoding="unicode"))
    model=mujoco.MjModel.from_xml_path(str(path));disable_model_sameframe_shortcuts(model)
    fixed=mujoco.MjModel.from_binary_path(str(folder/"fixed.mjb"))
    with np.load(folder/f"target_{args.target_mm}mm.npz") as data:z={k:data[k].copy() for k in data.files}
    frames=len(z["elapsed_s"]);poses=np.zeros((frames,model.nq))
    for tag,source in (("log",z["reference_qpos"]),("before",z["poses"][:,0]),("fit",z["poses"][:,2])):
        for j in range(fixed.njnt):poses[:,model.joint(tag+"/"+fixed.joint(j).name).qposadr[0]]=source[:,fixed.jnt_qposadr[j]]
    model.vis.global_.offwidth,model.vis.global_.offheight=1536,768
    model.vis.headlight.ambient[:]=.4;model.vis.headlight.diffuse[:]=.7
    data=mujoco.MjData(model);camera=mujoco.MjvCamera();camera.distance,camera.elevation,camera.azimuth=1.55,-8.,80.;camera.lookat[:]=[0.,0.,.67]
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    font=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",19)
    output=args.output/f"friction_comparison_{args.run_name}_{args.target_mm}mm.mp4"
    with mujoco.Renderer(model,width=1536,height=768) as renderer,imageio.get_writer(output,fps=50,codec="libx264",quality=8) as writer:
        for i,pose in enumerate(poses):
            data.qpos[:]=pose;mujoco.mj_forward(model,data);renderer.update_scene(data,camera=camera,scene_option=option)
            frame=Image.fromarray(renderer.render().copy());draw=ImageDraw.Draw(frame)
            draw.rectangle((0,0,1536,80),fill="#18212b")
            for col,(label,color) in enumerate((("实机日志重建","#79b9ff"),(result['candidates'][0]['label'],"#c5ced8"),(result['candidates'][-1]['label'],"#ffbd7a"))):draw.text((15+512*col,8),label,font=font,fill=color)
            drive_text="同一实测力矩开环 · 模型无姿态纠偏" if result.get("drive_mode")=="measured_feedback_torque_open_loop" else "同一PID / 负载表 · 摆矩请求0"
            draw.text((15,45),f"{args.target_mm/10:g}cm · {z['elapsed_s'][i]:.2f}s · {drive_text} · 正常速度1×",font=font,fill="white")
            draw.rectangle((0,621,1536,768),fill="#18212b")
            for col,branch in enumerate((None,0,2)):
                value=z["log_measurements"][i] if branch is None else z["model_measurements"][i,branch]
                torque=z["real_torque_feedback_Nm"][i] if branch is None else z["model_torque_log_Nm"][i,branch]
                draw.text((15+512*col,631),f"左右腿长 {value[0,0]*1000:.2f} / {value[1,0]*1000:.2f} mm",font=font,fill="white")
                draw.text((15+512*col,668),f"左右摆角 {np.rad2deg(value[0,1]):.2f} / {np.rad2deg(value[1,1]):.2f} °",font=font,fill="white")
                torque_label="输入矩 " if result.get("drive_mode")=="measured_feedback_torque_open_loop" and col else "四髋矩 "
                draw.text((15+512*col,705),torque_label+" / ".join(f"{v:+.1f}" for v in torque)+" N·m",font=font,fill="white")
            writer.append_data(np.asarray(frame))
            if i==min(100,frames-1):frame.save(args.output/f"preview_{args.run_name}_{args.target_mm}mm.png")
    with imageio.get_reader(output) as reader:metadata=reader.get_meta_data();count=sum(1 for _ in reader)
    assert count==frames
    (folder/f"video-check-{args.target_mm}mm.json").write_text(json.dumps(dict(frames=count,fps=50,duration_s=metadata["duration"],full_decode=True,sha256=hashlib.sha256(output.read_bytes()).hexdigest()),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("audit","simulate","select","report","verify","video"))
    p.add_argument("--previous",type=Path,default=Path("artifacts/2027_wheelleg/20261127-closed-loop-hold/final"))
    p.add_argument("--statistics",type=Path,default=Path("artifacts/2027_wheelleg/20261126-real-parameter-load/report.json"))
    p.add_argument("--lookup",type=Path,default=Path("artifacts/2027_wheelleg/20261126-smooth-joint-lookup/lookup.json"))
    p.add_argument("--parameters",type=Path)
    p.add_argument("--profile",type=Path)
    p.add_argument("--memory-parameters",type=Path)
    p.add_argument("--feedback-drive",action="store_true")
    p.add_argument("--target-mm",type=int,default=220)
    p.add_argument("--range-setting",choices=("current_knee_limits","recorded_knee_range"),default="current_knee_limits")
    p.add_argument("--friction-constraint",choices=("default","firm"),default="default")
    p.add_argument("--run-name",default="sweep")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();{"audit":audit,"simulate":simulate,"select":select,"report":report,"verify":verify,"video":video}[args.mode](args)


if __name__=="__main__":main()
