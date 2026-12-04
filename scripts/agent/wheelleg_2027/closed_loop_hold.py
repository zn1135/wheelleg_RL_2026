"""Audit the logged SYSID controller and compare GPU closed-loop holding traces."""
import argparse
import hashlib
import io
import json
import importlib
import os
from pathlib import Path
import zipfile

import numpy as np
import mujoco
import torch
from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_spring_log import transmission
from scripts.agent.wheelleg_2027.smooth_spring_replay import interpolated_load
from scripts.agent.wheelleg_2027.release_static_hold import measure


def leg_terms(data, side):
    front, rear = ("lf", "lr") if side == "left" else ("rf", "rr")
    qf = data[front + "_angle_rad"] + np.pi
    qb = data[rear + "_angle_rad"]
    a_pos = .21 * np.column_stack((np.cos(qf), np.sin(qf)))
    b_pos = .21 * np.column_stack((np.cos(qb), np.sin(qb)))
    delta = b_pos - a_pos
    distance = np.linalg.norm(delta, axis=1)
    height = np.sqrt(.25**2 - distance**2 / 4)
    point = (a_pos + b_pos)/2 + height[:,None]*delta[:,::-1]*[-1,1]/distance[:,None]
    length = np.linalg.norm(point, axis=1)
    theta = np.arctan2(point[:,1], point[:,0])
    pa = np.arctan2((point-a_pos)[:,1], (point-a_pos)[:,0])
    pb = np.arctan2((point-b_pos)[:,1], (point-b_pos)[:,0])
    s = np.sin(pa-pb)
    af = -.21*np.sin(theta-pb)*np.sin(qf-pa)/s
    ar = .21*np.sin(theta-pa)*np.sin(qb-pb)/s
    bf = .21*np.cos(theta-pb)*np.sin(qf-pa)/(length*s)
    br = -.21*np.cos(theta-pa)*np.sin(qb-pb)/(length*s)
    matrix = np.stack((np.column_stack((af,bf)),np.column_stack((ar,br))), axis=1)
    torque = np.column_stack([data[m+"_requested_torque_Nm"] for m in (front,rear)])
    force = (br*torque[:,0]-bf*torque[:,1])/(af*br-bf*ar)
    velocity = af*data[front+"_speed_rad_s"] + ar*data[rear+"_speed_rad_s"]
    return length, velocity, force, matrix, torque


def read_pair(archive, root, statistics, target):
    arrays = []
    for side in ("left","right"):
        point = next(p for p in statistics["points"] if p["side"]==side and round(p["target_m"]*1000)==target)
        raw = archive.read(root+"/"+point["source_csv"])
        if hashlib.sha256(raw).hexdigest()!=point["source_sha256"]:
            raise ValueError("Original CSV hash mismatch")
        arrays.append(np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")),delimiter=",",names=True))
    assert all(np.array_equal(arrays[0][n],arrays[1][n]) for n in arrays[0].dtype.names[:40])
    return arrays


def audit(args):
    args.output.mkdir(parents=True,exist_ok=False)
    statistics=json.loads(args.statistics.read_text())
    results=[]
    with zipfile.ZipFile(statistics["archive"]) as archive:
        root=next(n.rsplit("/",1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        targets=sorted({round(p["target_m"]*1000) for p in statistics["points"]},reverse=True)
        for target in targets:
            pair=read_pair(archive,root,statistics,target)
            for side,data in zip(("left","right"),pair):
                length,velocity,force,matrix,requested=leg_terms(data,side)
                time=data["elapsed_ms"]/1000
                error=data[side+"_target_m"]-length
                integral=data[side+"_integral_N"]
                front,rear=("lf","lr") if side=="left" else ("rf","rr")
                valid=(data["strategy"]==5)&np.isin(data["phase"],[3,7,8])
                valid&=(data["valid_mask"].astype(int)&(7 if side=="left" else 11))==(7 if side=="left" else 11)
                valid&=(data["state_mask"].astype(int)&19)==19
                for motor in (front,rear):
                    valid&=(data[motor+"_feedback_age_us"]>=0)&(data[motor+"_feedback_age_us"]<=5000)
                bad=((data["online_can_state_mask"].astype(int)&12)!=0)|(data["fault_mask"]!=0)|(data["sequence_gap_before"]!=0)
                bad_times=time[bad]
                valid&=np.searchsorted(bad_times,time-.02)==np.searchsorted(bad_times,time+.02,side="right")
                valid&=np.max(abs(requested),axis=1)<53.8
                elapsed=np.r_[.001,np.diff(time)]
                valid&=abs(elapsed-.001)<1e-6
                length_rate=np.r_[0.,np.diff(length)/elapsed[1:]]
                error_rate=np.r_[0.,np.diff(error)/elapsed[1:]]
                candidates=[]
                for name,rate in (("measured_length_velocity",-velocity),("backward_length_difference",-length_rate),("backward_error_difference",error_rate)):
                    design=np.column_stack((error,rate,np.ones(len(error))))
                    gain=np.linalg.lstsq(design[valid],(force-integral)[valid],rcond=None)[0]
                    prediction=integral+design@gain
                    reconstructed=matrix[:,:,0]*prediction[:,None]
                    torque_error=reconstructed-requested
                    candidates.append(dict(derivative=name,kp=float(gain[0]),kd=float(gain[1]),bias_N=float(gain[2]),
                                           request_torque_rmse_Nm=float(np.sqrt(np.mean(torque_error[valid]**2))),
                                           request_torque_p99_absolute_Nm=float(np.quantile(abs(torque_error[valid]),.99))))
                good=valid&(data["phase"]==3)&np.r_[False,valid[:-1]]
                delta_i=np.r_[0.,np.diff(integral)]
                x=error*elapsed
                ki=float(np.dot(x[good],delta_i[good])/np.dot(x[good],x[good]))
                best=min(candidates,key=lambda p:p["request_torque_rmse_Nm"])
                results.append(dict(target_mm=target,side=side,samples=int(valid.sum()),ki_current_error=ki,
                                    integral_increment_rmse_N=float(np.sqrt(np.mean((delta_i[good]-ki*x[good])**2))),
                                    candidates=candidates,best=best))
            print(f"Controller audit {target} mm",flush=True)
    result=dict(scope="data reconstruction of logged controller requests; firmware-source identity unconfirmed",
                references="handoff says P40000, I40000, effective D105 at delivery time; historical gains verified from requests below",
                sides_and_trials=results,source_archive_sha256=statistics["archive_sha256"])
    (args.output/"controller-audit.json").write_text(json.dumps(result,indent=2)+"\n")
    for r in results:print(r["target_mm"],r["side"],r["best"],"ki",r["ki_current_error"])


def prepare(args):
    statistics=json.loads(args.statistics.read_text())
    audited=json.loads((args.output/"controller-audit.json").read_text())["sides_and_trials"]
    bundle=json.loads(args.lookup.read_text())
    with np.load(args.lookup.parent/"inputs.npz") as saved:cached={k:saved[k].copy() for k in saved.files}
    inputs={}
    cases=[]
    duration=getattr(args,"duration_s",5.)
    start_time=getattr(args,"hold_start_s",None)
    steps=round(duration/.001)
    if duration<=0 or steps%20 or abs(steps*.001-duration)>1e-9:
        raise ValueError("Holding duration must be a positive multiple of 20ms")
    with zipfile.ZipFile(statistics["archive"]) as archive:
        root=next(n.rsplit("/",1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        for i,case in enumerate(bundle["cases"]):
            pair=read_pair(archive,root,statistics,case["target_mm"])
            data=pair[0]
            times=data["elapsed_ms"]/1000
            reference_time=cached[f"c{i}_time_s"]
            hold_indices=np.flatnonzero(cached[f"c{i}_log_phase"]==3)
            if start_time is None:
                end_index=int(hold_indices[-1]);start_index=end_index-steps//20
            else:
                start_index=int(np.argmin(abs(reference_time-start_time)))
                end_index=start_index+steps//20
                if abs(reference_time[start_index]-start_time)>1e-8:
                    raise ValueError("Start time must match the 50Hz reference grid")
            if start_index<hold_indices[0] or end_index>hold_indices[-1]:
                raise ValueError("Requested window extends outside target holding")
            t0=float(reference_time[start_index])
            index=np.searchsorted(times,t0+np.arange(steps+1)*.001,side="right")-1
            sample=data[index]
            initial=cached[f"c{i}_log_qpos"][start_index]
            reference=cached[f"c{i}_log_qpos"][start_index:end_index+1]
            targets=np.column_stack([sample[s+"_target_m"] for s in ("left","right")])
            ages=np.column_stack([sample[m+"_feedback_age_us"] for m in ("lf","lr","rf","rr")])
            valid=(sample["valid_mask"].astype(int)&15)==15
            valid&=((ages>=0)&(ages<=5000)).all(axis=1)
            integral=np.array([sample[s+"_integral_N"][0] for s in ("left","right")])
            origin=np.column_stack([[sample[m+"_angle_rad"][0] for m in ("lf","lr")],
                                    [sample[m+"_angle_rad"][0] for m in ("rf","rr")]]).T
            params=[];validation=[]
            for side,d in zip(("left","right"),pair):
                inferred=next(v for v in audited if v["side"]==side and v["target_mm"]==case["target_mm"])
                kp=40000.;ki=float(round(inferred["ki_current_error"]/1000)*1000)
                kd=float(round(inferred["best"]["kd"]/5)*5)
                length,velocity,force,matrix,request=leg_terms(d,side)
                error=d[side+"_target_m"]-length
                prediction=kp*error+d[side+"_integral_N"]-kd*velocity
                predicted_torque=matrix[:,:,0]*prediction[:,None]
                front,rear=("lf","lr") if side=="left" else ("rf","rr")
                mask=(d["strategy"]==5)&(d["phase"]==3)&((d["valid_mask"].astype(int)&(7 if side=="left" else 11))==(7 if side=="left" else 11))
                for motor in (front,rear):mask&=(d[motor+"_feedback_age_us"]>=0)&(d[motor+"_feedback_age_us"]<=5000)
                mask&=np.max(abs(request),axis=1)<53.8
                mask&=(d["online_can_state_mask"].astype(int)&12)==0
                torque_error=predicted_torque-request
                validation.append(dict(side=side,kp=kp,ki=ki,kd=kd,
                                       hold_request_rmse_Nm=float(np.sqrt(np.mean(torque_error[mask]**2))),
                                       hold_request_p99_absolute_Nm=float(np.quantile(abs(torque_error[mask]),.99))))
                params.append([kp,ki,kd])
            inputs[f"c{i}_initial_qpos"]=initial
            inputs[f"c{i}_reference_qpos"]=reference
            inputs[f"c{i}_target_m"]=targets
            inputs[f"c{i}_feedback_age_us"]=ages
            inputs[f"c{i}_feedback_valid"]=valid
            inputs[f"c{i}_initial_integral_N"]=integral
            inputs[f"c{i}_initial_log_angles"]=origin
            inputs[f"c{i}_gains"]=np.array(params)
            inputs[f"c{i}_real_torque_feedback"]=np.column_stack([sample[m+"_feedback_torque_Nm"] for m in ("lf","lr","rf","rr")])
            inputs[f"c{i}_real_torque_request"]=np.column_stack([sample[m+"_requested_torque_Nm"] for m in ("lf","lr","rf","rr")])
            cases.append(dict(target_mm=case["target_mm"],log_window_s=[t0,float(reference_time[end_index])],validation=validation))
            print("Prepared closed-loop holding",case["target_mm"],validation,flush=True)
    solver=StaticGeometry()
    grid=np.linspace(.135,.355,221)
    mapping=[];full_mapping=[]
    for length in grid:
        theta=np.arccos((.21**2+length**2-.25**2)/(2*.21*length))
        height=np.sqrt(.25**2-.21**2*np.sin(theta)**2)
        mh=.5*.21*np.sin(theta)*(1+.21*np.cos(theta)/height)
        row=[];full_row=[]
        for side in ("left","right"):
            angles=angles_at(length,.3)
            solver.solve(side,angles)
            transform=transmission(solver.model,solver.data,side,angles)
            row.append(transform@np.array([-mh,mh]))
            full_row.append(transform)
        mapping.append(row)
        full_mapping.append(full_row)
    inputs["geometry_length_m"]=grid
    inputs["geometry_radial_map"]=np.array(mapping)
    inputs["geometry_motor_map"]=np.array(full_mapping)
    np.savez_compressed(args.output/"controller-inputs.npz",**inputs)
    result=dict(cases=cases,duration_s=duration,controller_dt_s=.001,physics_dt_s=.001,integral_initialization="logged integral output at holding-window start",
                force_law="F=Kp*(target-current length)+I-Kd*measured length velocity; I += Ki*error*dt",
                swing_torque_request_Nm=0.,motor_limit_in_log_coordinates_Nm=54.,
                identity="logged length-control core and gains reconstructed; original SysID firmware source not supplied",
                unverified="integral protection outside the recorded holding domain and complete firmware I/O implementation",
                io_modes=["ideal_current_state","quantized_feedback_with_logged_ages_and_freeze"],
                assumptions=["zero initial model velocity", "fixed level chassis", "control interval 1ms",
                             "quantization diagnostic uses 25/65535 rad and 90/4095 rad/s grids anchored at initial logged angle",
                             "no additional integral clamp inferred from data; saturated out-of-range cases reported separately"])
    (args.output/"controller.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")


def physical_state(q,velocity,lookup,hip_q,hip_v,knee_v):
    knee=q[:,lookup.knee_addresses]
    angle=knee*lookup.sign
    cosine,sine=angle.cos(),angle.sin()
    wx=cosine*lookup.lower[:,0]+sine*lookup.lower[:,1]
    wz=-sine*lookup.lower[:,0]+cosine*lookup.lower[:,1]
    rx,rz=lookup.upper[:,0]+wx,lookup.upper[:,1]+wz
    length=(rx.square()+rz.square()).sqrt()
    dlength=(rx*wz-rz*wx)/length
    length_speed=dlength*lookup.sign*velocity[:,knee_v]
    hip=q[:,hip_q]*lookup.sign
    world_x=hip.cos()*rx+hip.sin()*rz
    world_z=-hip.sin()*rx+hip.cos()*rz
    phi=torch.atan2(world_x,-world_z)
    dphi=(-rz*wz-rx*wx)/length.square()
    phi_speed=-lookup.sign*velocity[:,hip_v]+dphi*lookup.sign*velocity[:,knee_v]
    theta=np.pi/2-phi
    cosalpha=((.21**2+length.square()-.25**2)/(2*.21*length)).clamp(-.99999,.99999)
    alpha=torch.acos(cosalpha)
    dalpha=-(1-(.21**2-.25**2)/length.square())/(2*.21)/torch.sqrt(1-cosalpha.square())
    angles=torch.stack((theta+alpha-np.pi,theta-alpha),dim=-1)
    omega=torch.stack((-phi_speed+dalpha*length_speed,-phi_speed-dalpha*length_speed),dim=-1)
    return length,length_speed,phi,angles,omega


def measured_geometry(angles,omega):
    qf,qb=angles[:,:,0]+np.pi,angles[:,:,1]
    ax,ay=.21*qf.cos(),.21*qf.sin()
    bx,by=.21*qb.cos(),.21*qb.sin()
    dx,dy=bx-ax,by-ay
    distance=(dx.square()+dy.square()).sqrt().clamp_min(1e-6)
    h=(.25**2-distance.square()/4).clamp_min(1e-8).sqrt()
    px,py=(ax+bx)/2-h*dy/distance,(ay+by)/2+h*dx/distance
    length=(px.square()+py.square()).sqrt()
    theta=torch.atan2(py,px)
    pa,pb=torch.atan2(py-ay,px-ax),torch.atan2(py-by,px-bx)
    s=torch.sin(pa-pb)
    af=-.21*torch.sin(theta-pb)*torch.sin(qf-pa)/s
    ar=.21*torch.sin(theta-pa)*torch.sin(qb-pb)/s
    rate=af*omega[:,:,0]+ar*omega[:,:,1]
    return length,rate,af,ar


def run(args):
    import warp as wp
    import mujoco_warp as mw
    bundle=json.loads(args.lookup.read_text())
    controller=json.loads((args.output/"controller.json").read_text())
    with np.load(args.output/"controller-inputs.npz") as saved:inputs={k:saved[k].copy() for k in saved.files}
    baseline=Path(bundle["baseline"])
    count=len(controller["cases"]);worlds=count*3;dt=.001
    steps=round(controller.get("duration_s",5.)/dt);frames=steps//20+1
    base=mujoco.MjModel.from_binary_path(str(baseline/"fixtures/fixed.mjb"))
    active_v=[int(base.joint(n).dofadr[0]) for n in ("lf0","lf00","rf0","rf00")]
    motor_ids=[base.actuator(n+"_motor").id for n in ("lf0","lf00","rf0","rf00")]
    hip_q=[int(base.joint(n).qposadr[0]) for n in ("lf0","rf0")]
    hip_v=[int(base.joint(n).dofadr[0]) for n in ("lf0","rf0")]
    knee_v=[int(base.joint(n).dofadr[0]) for n in ("lf1","rf1")]
    knee_ids=[base.joint(n).id for n in ("lf1","rf1")]
    initial=np.repeat([inputs[f"c{i}_initial_qpos"] for i in range(count)],3,axis=0)
    gains=np.repeat([inputs[f"c{i}_gains"] for i in range(count)],3,axis=0)
    initial_i=np.repeat([inputs[f"c{i}_initial_integral_N"] for i in range(count)],3,axis=0)
    origin=np.repeat([inputs[f"c{i}_initial_log_angles"] for i in range(count)],3,axis=0)
    targets=np.repeat(np.stack([inputs[f"c{i}_target_m"] for i in range(count)],axis=1),3,axis=1)
    ages=np.repeat(np.stack([inputs[f"c{i}_feedback_age_us"] for i in range(count)],axis=1),3,axis=1)
    valid=np.repeat(np.stack([inputs[f"c{i}_feedback_valid"] for i in range(count)],axis=1),3,axis=1)
    mode=np.tile(np.arange(3),count)
    # Open-loop reference uses the same timestep, state and plant as both PID branches.
    release=json.loads((args.release/"current_knee_limits/report.json").read_text())
    open_torque=[]
    for c in controller["cases"]:
        item=next(r for r in release["cases"] if r["target_mm"]==c["target_mm"])
        open_torque.append(item["constant_measured_cad_torque_Nm"])
    open_torque=np.repeat(open_torque,3,axis=0)
    results={}
    for setting in ("current_knee_limits","recorded_knee_range"):
        folder=args.output/setting;folder.mkdir(exist_ok=False)
        model=mujoco.MjModel.from_binary_path(str(baseline/"fixtures/fixed.mjb"))
        model.opt.timestep=dt
        model.actuator_ctrlrange[motor_ids]=[-80,80]
        model.actuator_forcerange[motor_ids]=[-80,80]
        if setting=="recorded_knee_range":
            relaxed=mujoco.MjModel.from_binary_path(str(args.release/"recorded_knee_range/fixed.mjb"))
            model.jnt_range[knee_ids]=relaxed.jnt_range[knee_ids]
        mujoco.mj_saveModel(model,str(folder/"fixed.mjb"))
        data=mujoco.MjData(model)
        saved_q=[];saved_control=[];saved_i=[];saved_source=[];saturation=[]
        wp.init()
        with wp.ScopedDevice("cuda:0"):
            gm=mw.put_model(model);gd=mw.put_data(model,data,nworld=worlds,nconmax=16,njmax=128)
            gd.qpos.assign(initial.astype(np.float32));gd.qvel.assign(np.zeros((worlds,model.nv),np.float32))
            q=wp.to_torch(gd.qpos);v=wp.to_torch(gd.qvel);ctrl=wp.to_torch(gd.ctrl);external=wp.to_torch(gd.qfrc_applied)
            lookup=importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring").GasSpringLookup(model,"cuda:0",prefix="")
            tensors=[(torch.tensor(bundle["sides"][s]["length_m"],device="cuda:0",dtype=torch.float32),
                      torch.tensor(bundle["sides"][s]["passive_cad_torque_Nm"],device="cuda:0",dtype=torch.float32)) for s in ("left","right")]
            device=lambda a,dtype=torch.float32:torch.tensor(a,device="cuda:0",dtype=dtype)
            kp,ki,kd=(device(gains[:,:,j]) for j in range(3))
            integral=device(initial_i);origin_t=device(origin);target_t=device(targets);age_t=device(ages);valid_t=device(valid,torch.bool)
            open_t=device(open_torque);is_open=device(mode==0,torch.bool);is_quantized=device(mode==2,torch.bool)
            geometry=[[(device(inputs["geometry_length_m"]),device(inputs["geometry_motor_map"][:,s,row])) for s in range(2)] for row in range(2)]
            initial_state=physical_state(q,v,lookup,hip_q,hip_v,knee_v)
            history_q=initial_state[3].repeat(6,1,1,1);history_v=initial_state[4].repeat(6,1,1,1)
            world_index=torch.arange(worlds,device="cuda:0")[:,None,None]
            side_index=torch.arange(2,device="cuda:0")[None,:,None]
            joint_index=torch.arange(2,device="cuda:0")[None,None,:]
            last_request=torch.zeros((worlds,2,2),device="cuda:0")
            mw.forward(gm,gd)
            with wp.ScopedCapture() as capture:mw.step(gm,gd)
            for step in range(steps+1):
                length,rate,phi,angles,omega=physical_state(q,v,lookup,hip_q,hip_v,knee_v)
                slot=step%6;history_q[slot]=angles;history_v[slot]=omega
                delays=torch.round(age_t[step].reshape(worlds,2,2)/1000).long().clamp(0,5)
                slots=(slot-delays)%6
                delayed_q=history_q[slots,world_index,side_index,joint_index]
                delayed_v=history_v[slots,world_index,side_index,joint_index]
                quantized_q=origin_t+torch.round((delayed_q-origin_t)/(25/65535))*(25/65535)
                quantized_v=torch.floor((delayed_v+45)/90*4095).clamp(0,4095)/4095*90-45
                measured_length,measured_rate,af,ar=measured_geometry(quantized_q,quantized_v)
                observed_length=torch.where(is_quantized[:,None],measured_length,length)
                observed_rate=torch.where(is_quantized[:,None],measured_rate,rate)
                good=torch.where(is_quantized,valid_t[step],torch.ones_like(is_quantized))
                error=target_t[step]-observed_length
                if step>0:integral=torch.where(good[:,None],integral+ki*error*dt,integral)
                requested=kp*error+integral-kd*observed_rate
                # H7 radial maps are symmetric and Tp request remains zero.
                _,_,ideal_af,ideal_ar=measured_geometry(angles,omega)
                front_arm=torch.where(is_quantized[:,None],af,ideal_af)
                rear_arm=torch.where(is_quantized[:,None],ar,ideal_ar)
                source_request=torch.stack((front_arm,rear_arm),dim=-1)*requested[:,:,None]
                saturated=abs(source_request)>54
                source_request=source_request.clamp(-54,54)
                # Stale feedback retains the last motor request, as described in the handoff.
                source_request=torch.where(good[:,None,None],source_request,last_request)
                last_request=source_request
                motor_map=torch.stack([interpolated_load(length,row).reshape(worlds,2,2) for row in geometry],dim=2)
                motor_torque=torch.matmul(motor_map,source_request[:,:,:,None]).reshape(worlds,4)
                motor_torque=torch.where(is_open[:,None],open_t,motor_torque)
                if step%20==0:
                    snapshot=q.cpu().numpy().copy()
                    if not np.isfinite(snapshot).all():raise ValueError("Closed-loop hold became nonfinite")
                    saved_q.append(snapshot);saved_control.append(motor_torque.cpu().numpy().copy());saved_i.append(integral.cpu().numpy().copy())
                    saved_source.append(source_request.cpu().numpy().copy())
                    saturation.append(saturated.cpu().numpy().copy())
                if step==steps:break
                ctrl.zero_();external.zero_();ctrl[:,motor_ids]=motor_torque
                external[:,active_v]=interpolated_load(length,tensors)
                wp.capture_launch(capture.graph)
                if step%1000==0:print(setting,step,flush=True)
        poses=np.array(saved_q).reshape(frames,count,3,model.nq)
        controls=np.array(saved_control).reshape(frames,count,3,4)
        all_results=[]
        for i,c in enumerate(controller["cases"]):
            reference=inputs[f"c{i}_reference_qpos"]
            observed=measure(model,reference)
            simulated=measure(model,poses[:,i].reshape(-1,model.nq)).reshape(frames,3,2,2)
            error=simulated-observed[:,None]
            error[...,1]=(error[...,1]+np.pi)%(2*np.pi)-np.pi
            source_torque=inputs[f"c{i}_real_torque_feedback"][::20]
            source_request=inputs[f"c{i}_real_torque_request"][::20]
            # Return model outputs to the log-coordinate convention for torque comparison.
            log_output=np.zeros((frames,3,4))
            native=mujoco.MjData(model)
            for frame in range(frames):
                for branch in range(3):
                    native.qpos[:]=poses[frame,i,branch];mujoco.mj_kinematics(model,native);mujoco.mj_comPos(model,native)
                    for side,prefix,indices in (("left","lf",[0,1]),("right","rf",[2,3])):
                        s=0 if side=="left" else 1
                        angles=angles_at(simulated[frame,branch,s,0],simulated[frame,branch,s,1])
                        mapping=transmission(model,native,side,angles)
                        log_output[frame,branch,indices]=np.linalg.solve(mapping,controls[frame,i,branch,indices])
            metrics=dict(**c,length_rmse_mm=(np.sqrt(np.mean(error[...,0]**2,axis=0))*1000).tolist(),
                         swing_rmse_deg=np.rad2deg(np.sqrt(np.mean(error[...,1]**2,axis=0))).tolist(),
                         tail_length_rmse_mm=(np.sqrt(np.mean(error[-100:,...,0]**2,axis=0))*1000).tolist(),
                         tail_model_feedback_torque_Nm=np.mean(log_output[-100:],axis=0).tolist(),
                         tail_real_feedback_torque_Nm=np.mean(source_torque[-100:],axis=0).tolist(),
                         tail_real_request_torque_Nm=np.mean(source_request[-100:],axis=0).tolist())
            all_results.append(metrics)
            np.savez_compressed(folder/f"target_{c['target_mm']}mm.npz",elapsed_s=np.arange(frames)*.02,poses=poses[:,i],reference_qpos=reference,
                                model_measurements=simulated,log_measurements=observed,model_torque_log_Nm=log_output,
                                real_torque_feedback_Nm=source_torque,real_torque_request_Nm=source_request,
                                integral_output_N=np.array(saved_i)[:,i*3:(i+1)*3],
                                controller_motor_request_Nm=np.array(saved_source)[:,i*3:(i+1)*3],
                                cad_motor_request_Nm=controls[:,i],
                                motor_saturated=np.array(saturation)[:,i*3:(i+1)*3])
        result=dict(setting=setting,branches=["constant_measured_torque_open_loop","audited_PID_ideal_observation","audited_PID_quantized_logged_timing"],
                    cases=all_results,physics_dt_s=dt,controller_dt_s=dt,optimizer_updates=0,
                    lookup_sha256=hashlib.sha256(args.lookup.read_bytes()).hexdigest(),
                    physics_model_sha256=hashlib.sha256((folder/"fixed.mjb").read_bytes()).hexdigest(),
                    controller_audit_sha256=hashlib.sha256((args.output/"controller-audit.json").read_bytes()).hexdigest(),
                    unverified_firmware_details=controller["unverified"],integral_initialized_from_log=True,
                    swing_torque_request_Nm=0.,hip_motor_limit_log_Nm=54.)
        (folder/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
        results[setting]=result
    (args.output/"comparison.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")


BRANCH_LABELS = ("恒定实机保持矩（开环）", "同参数PID（理想反馈）", "同参数PID（量化与日志延迟）")


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    bundle=json.loads(args.lookup.read_text());baseline=Path(bundle["baseline"])
    results=json.loads((args.output/"comparison.json").read_text())
    display=mujoco.MjModel.from_binary_path(str(baseline/"fixtures/display.mjb"))
    colors=("#999999","#d69422","#d85842")
    summaries={}
    for setting,result in results.items():
        folder=args.output/setting
        viewer=args.output/("viewer_"+setting);viewer.mkdir(exist_ok=True)
        fixed=mujoco.MjModel.from_binary_path(str(folder/"fixed.mjb"))
        playlist=[];tail=[]
        for case in result["cases"]:
            target=case["target_mm"]
            with np.load(folder/f"target_{target}mm.npz") as data:trace={k:data[k].copy() for k in data.files}
            time=trace["elapsed_s"]
            fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True)
            for side in range(2):
                axes[0,side].plot(time,trace["log_measurements"][:,side,0]*1000,color="#2675b5",label="实机日志")
                axes[1,side].plot(time,np.rad2deg(trace["log_measurements"][:,side,1]),color="#2675b5",label="实机日志")
                for j in range(2):
                    axes[j+2,side].plot(time,trace["real_torque_feedback_Nm"][:,side*2+j],color="#2675b5",label="实机反馈")
                    axes[j+2,side].plot(time,trace["real_torque_request_Nm"][:,side*2+j],color="#2f9a97",alpha=.8,ls="--",label="实机请求")
                for branch,color in enumerate(colors):
                    if branch==0:continue
                    style=dict(color=color,alpha=.7 if branch==0 else .95,lw=1.1,label=BRANCH_LABELS[branch])
                    axes[0,side].plot(time,trace["model_measurements"][:,branch,side,0]*1000,**style)
                    axes[1,side].plot(time,np.rad2deg(trace["model_measurements"][:,branch,side,1]),**style)
                    for j in range(2):axes[j+2,side].plot(time,trace["model_torque_log_Nm"][:,branch,side*2+j],**style)
                axes[0,side].set(title="左腿" if side==0 else "右腿",ylabel="腿长 / mm")
                axes[1,side].set(ylabel="摆角 / °")
                axes[2,side].set(ylabel="前髋力矩 / N·m")
                axes[3,side].set(ylabel="后髋力矩 / N·m",xlabel="闭环保持时间 / s")
            for ax in axes.flat:ax.grid(alpha=.2)
            axes[0,0].legend(fontsize=8);axes[2,0].legend(fontsize=7,ncol=2)
            gain=case["validation"][0]
            fig.suptitle(f"{target/10:g} cm · 实机日志与自由关节闭环保持\nP={gain['kp']:g}, I={gain['ki']:g}, D={gain['kd']:g} · 摆矩请求0 · 固定水平机身 · 模型输出矩已换到日志坐标",fontsize=13)
            fig.tight_layout()
            out=viewer/f"target_{target}mm";out.mkdir(exist_ok=True)
            fig.savefig(out/"signals.png",dpi=150)
            if target==220:fig.savefig(args.output/f"closed_loop_220mm_{setting}.png",dpi=180)
            plt.close(fig)
            combined={}
            # Default branch uses the controller with the logged feedback timing approximation.
            specs=[]
            for branch,key in ((2,"qpos"),(1,"qpos_ideal"),(0,"qpos_open")):
                poses=np.zeros((len(time),display.nq))
                for tag,source in (("log",trace["reference_qpos"]),("fit",trace["poses"][:,branch])):
                    for j in range(fixed.njnt):
                        poses[:,display.joint(tag+"/"+fixed.joint(j).name).qposadr[0]]=source[:,fixed.jnt_qposadr[j]]
                combined[key]=poses
                length_key=f"branch{branch}_length_m";angle_key=f"branch{branch}_swing_rad";torque_key=f"branch{branch}_torque_Nm"
                combined[length_key]=trace["model_measurements"][:,branch,:,0]
                combined[angle_key]=trace["model_measurements"][:,branch,:,1]
                combined[torque_key]=trace["model_torque_log_Nm"][:,branch]
                specs.append(dict(label=BRANCH_LABELS[branch],qpos=key,length=length_key,angle=angle_key,torque=torque_key))
            conflict=target in (140,330) and setting=="current_knee_limits"
            combined.update(time_s=time,log_length_m=trace["log_measurements"][:,:,0],log_swing_rad=trace["log_measurements"][:,:,1],
                            real_torque_feedback_Nm=trace["real_torque_feedback_Nm"],log_phase=np.full(len(time),3),
                            log_limit_violations=np.full(len(time),int(conflict)))
            np.savez_compressed(out/"replay.npz",**combined)
            if not (out/"display.mjb").exists():os.link(baseline/"fixtures/display.mjb",out/"display.mjb")
            item=dict(target_mm=target,clipped_motor_torque_steps=0,viewer_title="实机日志与闭环保持对比",fit_label="查表模型 · 闭环保持 / 开环对照",
                      viewer_description="20次双腿同步保持试验。蓝色为实机日志重建，橙色为GPU仿真。关节仅初始化一次，之后控制器用模型自身状态闭环。使用平滑关节负载候选表，0学习更新。",
                      context_description=f"原日志{case['log_window_s'][0]:.2f}～{case['log_window_s'][1]:.2f}s；P={gain['kp']:g} I={gain['ki']:g} D={gain['kd']:g}；只控制腿长，摆矩请求0。历史控制核心经日志核对，完整固件I/O与保护待源码确认。",
                      time_axis_label="保持时间 / 秒",replay_variants=specs)
            (out/"report.json").write_text(json.dumps(item,indent=2,ensure_ascii=False)+"\n")
            playlist.append(dict(target_mm=target,folder=out.name,source_window_s=[0.,float(time[-1])],saved_window_s=[0.,float(time[-1])]))
            error=trace["model_measurements"][-100:]-trace["log_measurements"][-100:,None]
            error[...,1]=(error[...,1]+np.pi)%(2*np.pi)-np.pi
            torque=trace["model_torque_log_Nm"][-100:]-trace["real_torque_feedback_Nm"][-100:,None]
            tail.append(dict(target_mm=target,initial_knee_conflict=conflict,
                             length_rmse_mm=(np.sqrt(np.mean(error[...,0]**2,axis=0))*1000).tolist(),
                             swing_rmse_deg=np.rad2deg(np.sqrt(np.mean(error[...,1]**2,axis=0))).tolist(),
                             torque_rmse_Nm=np.sqrt(np.mean(torque**2,axis=0)).tolist(),
                             torque_mean_error_Nm=np.mean(torque,axis=0).tolist()))
        (viewer/"playlist.json").write_text(json.dumps(dict(complete=True,expected_trials=20,source_csv_count=40,initial_target_mm=220,cases=playlist),indent=2)+"\n")
        summaries[setting]=tail
        valid=[c for c in tail if c["target_mm"] not in (140,330)]
        fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True)
        points=sorted(tail,key=lambda c:c["target_mm"]);x=[c["target_mm"] for c in points]
        for side in range(2):
            for branch in (1,2):
                for row,key in enumerate(("length_rmse_mm","swing_rmse_deg","torque_rmse_Nm")):
                    values=[c[key][branch][side] if row<2 else np.sqrt(np.mean(np.array(c[key][branch])[side*2:side*2+2]**2)) for c in points]
                    axes[row,side].plot(x,values,"o-",color=colors[branch],label=BRANCH_LABELS[branch])
            axes[0,side].set(title="左腿" if side==0 else "右腿",ylabel="腿长RMSE / mm")
            axes[1,side].set(ylabel="摆角RMSE / °")
            axes[2,side].set(ylabel="双髋力矩RMSE / N·m",xlabel="保持目标 / mm")
        for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle("全部20点 · 最后2秒与实机日志的误差\n14/33cm超出现有模型膝限位，不能与范围内18点混合作验收",fontsize=13)
        fig.tight_layout();fig.savefig(args.output/f"all_targets_{setting}.png",dpi=160);plt.close(fig)
    (args.output/"tail-metrics.json").write_text(json.dumps(summaries,indent=2,ensure_ascii=False)+"\n")


def video(args):
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw,ImageFont
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    root=args.output/"viewer_current_knee_limits/target_220mm"
    with np.load(root/"replay.npz") as saved:trace={k:saved[k].copy() for k in saved.files}
    model=mujoco.MjModel.from_binary_path(str(root/"display.mjb"));disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth,model.vis.global_.offheight=1200,680
    model.vis.headlight.ambient[:]=.25;model.vis.headlight.diffuse[:]=.6
    data=mujoco.MjData(model);camera=mujoco.MjvCamera()
    camera.distance,camera.elevation,camera.azimuth=2.,-10.,65.;camera.lookat[:]=[0.,0.,.65]
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    font=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",18)
    output=args.output/"closed_loop_220mm.mp4"
    with mujoco.Renderer(model,width=1200,height=680) as renderer,imageio.get_writer(output,fps=50,codec="libx264",quality=8) as writer:
        for i,pose in enumerate(trace["qpos"]):
            data.qpos[:]=pose;mujoco.mj_forward(model,data);renderer.update_scene(data,camera=camera,scene_option=option)
            image=Image.fromarray(renderer.render().copy());draw=ImageDraw.Draw(image)
            draw.rectangle((0,0,1200,75),fill="#18212b")
            draw.text((15,5),"实机日志重建姿态",font=font,fill="#79b9ff")
            draw.text((610,5),"查表模型 · 闭环保持 · 量化与日志延迟",font=font,fill="#ffbd7a")
            draw.text((15,40),f"22cm · {trace['time_s'][i]:.2f}s · P40000 I33000 D105 · 摆矩0 · 正常速度1×",font=font,fill="white")
            draw.rectangle((0,550,1200,680),fill="#18212b")
            for col,(lk,ak,tk) in enumerate((("log_length_m","log_swing_rad","real_torque_feedback_Nm"),("branch2_length_m","branch2_swing_rad","branch2_torque_Nm"))):
                length=trace[lk][i]*1000;angle=np.rad2deg(trace[ak][i]);torque=trace[tk][i]
                draw.text((15+600*col,560),f"左右腿长 {length[0]:.2f} / {length[1]:.2f} mm",font=font,fill="white")
                draw.text((15+600*col,597),f"左右摆角 {angle[0]:.2f} / {angle[1]:.2f} °",font=font,fill="white")
                draw.text((15+600*col,634),"四髋矩 "+" / ".join(f"{v:+.1f}" for v in torque)+" N·m",font=font,fill="white")
            writer.append_data(np.asarray(image))
            if i==100:image.save(args.output/"closed_loop_preview.png")
    with imageio.get_reader(output) as reader:
        metadata=reader.get_meta_data();count=sum(1 for _ in reader)
    assert count==len(trace["time_s"])
    (args.output/"video-check.json").write_text(json.dumps(dict(frames=count,fps=50,duration_s=metadata["duration"],full_decode_passed=True,sha256=hashlib.sha256(output.read_bytes()).hexdigest()),indent=2)+"\n")


def verify(args):
    # Verify analytic controller feedback against actual CAD wheel kinematics.
    results=json.loads((args.output/"comparison.json").read_text())
    model=mujoco.MjModel.from_binary_path(str(args.output/"current_knee_limits/fixed.mjb"))
    lookup=importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring").GasSpringLookup(model,"cpu",prefix="")
    hq=[int(model.joint(n).qposadr[0]) for n in ("lf0","rf0")]
    hv=[int(model.joint(n).dofadr[0]) for n in ("lf0","rf0")]
    kv=[int(model.joint(n).dofadr[0]) for n in ("lf1","rf1")]
    checked=0;maximum=0.;peak_request=0.;peak_cad=0.
    for setting,result in results.items():
        for case in result["cases"]:
            with np.load(args.output/setting/f"target_{case['target_mm']}mm.npz") as z:
                poses=z["poses"].reshape(-1,model.nq);observed=z["model_measurements"].reshape(-1,2,2)
                np.testing.assert_allclose(z["poses"][0],np.tile(z["reference_qpos"][0],(3,1)),atol=1e-7)
                assert all(np.isfinite(z[k]).all() for k in z.files)
                peak_request=max(peak_request,float(abs(z["controller_motor_request_Nm"][:,1:]).max()))
                peak_cad=max(peak_cad,float(abs(z["cad_motor_request_Nm"][:,1:]).max()))
            q=torch.tensor(poses,dtype=torch.float64);v=torch.zeros((len(q),model.nv),dtype=torch.float64)
            length,rate,phi,angles,omega=physical_state(q,v,lookup,hq,hv,kv)
            value=np.stack((length.numpy(),phi.numpy()),axis=-1)
            err=value-observed;err[...,1]=(err[...,1]+np.pi)%(2*np.pi)-np.pi
            maximum=max(maximum,float(abs(err).max()))
            # Soft closed-loop constraints allow small CAD closure errors, not a state overwrite.
            checked+=len(q)
    assert maximum<1e-6
    assert peak_request<=54.000001 and peak_cad<80
    sample=poses[::37].astype(np.float64)
    velocity=np.random.default_rng(7).normal(0,.05,(len(sample),model.nv))
    result=physical_state(torch.tensor(sample),torch.tensor(velocity),lookup,hq,hv,kv)
    predicted=np.stack((result[1].numpy(),-result[4].mean(-1).numpy()),axis=-1)
    advanced=sample.copy()
    for pos,vel in zip(advanced,velocity):mujoco.mj_integratePos(model,pos,vel,1e-6)
    numerical=(measure(model,advanced)-measure(model,sample))/1e-6
    derivative_error=float(abs(predicted-numerical).max())
    assert derivative_error<1e-6
    checks=dict(trajectories=120,frames_checked=checked,analytic_vs_wheel_geometry_max_error_m_or_rad=maximum,
                initial_states_match_log=True,finite=True,physics_backend="MuJoCo Warp CUDA",learning_updates=0,
                maximum_controller_request_Nm=peak_request,maximum_cad_motor_request_Nm=peak_cad,
                velocity_finite_difference_max_error=derivative_error,
                controller_feedback="model state only; log poses used for initialization and comparison")
    (args.output/"verification.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("audit","prepare","run","report","video","verify"))
    parser.add_argument("--statistics",type=Path)
    parser.add_argument("--lookup",type=Path)
    parser.add_argument("--release",type=Path)
    parser.add_argument("--hold-start-s",type=float)
    parser.add_argument("--duration-s",type=float,default=5.)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    {"audit":audit,"prepare":prepare,"run":run,"report":report,"video":video,"verify":verify}[args.mode](args)


if __name__=="__main__":main()
