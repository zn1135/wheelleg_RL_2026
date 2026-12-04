"""Frozen no-spring inverse candidates under measured torque, with free Warp GPU motion."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_spring_log import transmission

PRIOR=Path("artifacts/2027_wheelleg/20261127-left-no-spring-analysis")
JOINTS=("lf0","lf00","lf1","lf01","lf02","lf03")
BRANCHES=("CAD裸腿", "固定阻力候选", "位置阻力查表")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    args.output.mkdir(parents=True,exist_ok=False)
    for name in ("position-friction-fit.json","inverse-fit-report.json","identification-plan.json","import-report.json"):
        shutil.copyfile(PRIOR/name,args.output/name)
    if args.directional_fit:
        shutil.copyfile(args.directional_fit,args.output/"directional-friction-fit.json")
    if args.stiction_fit:
        shutil.copyfile(args.stiction_fit,args.output/"stiction-fit.json")
    # 固定机身下左右腿动力学分离；诊断副本仅保留被测左腿，原机器人资源不改。
    tree=ET.parse(PRIOR/"bare-left-model/fixed.xml");root=tree.getroot();base=root.find("worldbody/body");removed=set()
    for body in list(base):
        if body.tag=="body" and body.get("name") in ("rf0","rf00"):
            removed.update(n.get("name") for n in body.iter() if n.get("name"));base.remove(body)
    for section in ("equality","actuator","sensor"):
        node=root.find(section)
        if node is not None:
            for child in list(node):
                if any(v in removed for k,v in child.attrib.items() if k!="name"):node.remove(child)
    key=root.find("keyframe")
    if key is not None:root.remove(key)
    option=root.find("option")
    if option is None:option=ET.SubElement(root,"option")
    option.attrib.update(timestep=str(args.dt),integrator="implicitfast",solver="Newton",iterations="100",tolerance="1e-10",jacobian="dense")
    path=args.output/"fixed.xml";tree.write(path,encoding="unicode");model=mujoco.MjModel.from_xml_path(str(path))
    mujoco.mj_saveModel(model,str(args.output/"fixed.mjb"))
    solver=StaticGeometry();data=mujoco.MjData(model);analysis=json.loads((PRIOR/"analysis-report.json").read_text());arrays={};cases=[]
    for dataset in dict.fromkeys(s["dataset"] for s in analysis["segments"]):
        with np.load(PRIOR/(dataset+".npz")) as z:d={k:z[k].copy() for k in z.files}
        with np.load(PRIOR/(dataset+"-selection.npz")) as z:velocity=z["joint_velocity_estimate_rad_s"].copy()
        raw=d["raw40"]
        for segment in (s for s in analysis["segments"] if s["dataset"]==dataset):
            ids=np.flatnonzero((d["epoch"]==segment["epoch"])&(raw[:,33]==segment["trial"])&(raw[:,26]==segment["half"])&(raw[:,31]==3))
            # 预先固定16～31cm机械限位内范围，各速度/轮次/方向均回放，不按误差挑窗口。
            eligible=ids[(d["length_m"][ids]>=.16)&(d["length_m"][ids]<=.31)]
            first,last=int(eligible[0]),int(eligible[-1]);start=float(raw[first,30])/1000
            duration=np.floor((float(raw[last,30])/1000-start)/.02)*.02
            if args.seconds:duration=min(duration,args.seconds)
            drive_time=np.arange(round(duration/args.dt))*args.dt+start
            observed_time=raw[ids,30].astype(float)/1000
            positions=np.searchsorted(observed_time,drive_time,side="right")-1
            chosen=ids[positions.clip(0,len(ids)-1)]
            if np.any(raw[chosen,20:22]>5000) or np.any((raw[chosen,25].astype(np.int64)&7)!=7):raise ValueError("Invalid left feedback in replay input")
            source_gaps=np.diff(observed_time)
            sample_time=np.arange(round(duration/.02)+1)*.02+start
            reference=np.column_stack([np.interp(sample_time,observed_time,d[k][ids]) for k in ("length_m","swing_rad")])
            angles=raw[first,[4,8]].astype(float);pose=solver.solve("left",angles)
            if pose["limits"]:raise ValueError("Replay starts outside original limits")
            q=np.array([solver.data.qpos[solver.model.joint(model.joint(i).name).qposadr[0]] for i in range(model.njnt)])
            data.qpos[:]=q;mujoco.mj_forward(model,data)
            transform=transmission(model,data,"left",angles)
            active=np.array([model.joint(n).dofadr[0] for n in JOINTS[:2]],int)
            dependent=np.array([model.joint(n).dofadr[0] for n in JOINTS[2:]],int)
            constraints=[]
            for a,b in (("left_rear_pin1","left_front_pin1"),("left_rear_pin2","left_front_pin2")):
                ja=np.zeros((3,model.nv));jb=ja.copy();mujoco.mj_jacSite(model,data,ja,None,model.site(a).id);mujoco.mj_jacSite(model,data,jb,None,model.site(b).id);constraints.extend((ja-jb)[[0,2]])
            constraints=np.array(constraints);dependent_map=-np.linalg.solve(constraints[:,dependent],constraints[:,active])
            v=np.zeros(model.nv);v[active]=np.linalg.solve(transform.T,velocity[first]);v[dependent]=dependent_map@v[active]
            index=len(cases);arrays[f"c{index}_initial_qpos"]=q;arrays[f"c{index}_initial_qvel"]=v
            arrays[f"c{index}_drive_Nm"]=raw[chosen][:,[6,10]];arrays[f"c{index}_source_row"]=chosen
            arrays[f"c{index}_reference"]=reference;arrays[f"c{index}_time_s"]=sample_time-start
            if segment["speed_mm_s"]==10:role="speed_check"
            elif segment["speed_mm_s"]==7.5 and segment["round"]==3:role="repeat_check"
            elif segment["round"]<=2:role="fit"
            else:role="diagnostic_only"
            cases.append(dict(index=index,dataset=dataset,round=segment["round"],direction=segment["direction"],role=role,speed_mm_s=segment["speed_mm_s"],
                source_window_s=[start,start+duration],duration_s=duration,source_phase3_complete=segment["complete_constant_segment"],
                source_phase3_max_gap_s=float(source_gaps.max()),initial_log_velocity_rad_s=velocity[first].tolist(),initial_limits=pose["limits"],
                source_rows_sha256=hashlib.sha256(chosen.tobytes()).hexdigest()))
    np.savez_compressed(args.output/"inputs.npz",**arrays)
    report=dict(cases=cases,branches=list(BRANCHES),dt_s=args.dt,measurement_interval_s=.02,
        frozen_sources={n:digest(args.output/n) for n in ("position-friction-fit.json","inverse-fit-report.json","inputs.npz","fixed.xml")},
        source_archive_sha256=json.loads((PRIOR/"import-report.json").read_text())["archive_sha256"],
        method="live CAD closed-chain Jacobian preserves virtual work; measured log torque is zero-order held; gravity correction implements frozen effective gravity without changing mass/inertia",
        excluded_reference_domain="phase3 outside16..31cm omitted a priori for original knee-limit margin; 5mm/s final source segment incomplete",
        assumptions=["fixed level chassis","left gas cylinder/rod absent","unmeasured wheel initial relative speed0","200ms position-derived initial hip velocity", "feedback torque uses frozen firmware protocol units; actual drive range readback unverified"],
        right="omitted from isolated fixed-base left-leg fixture; no mechanical coupling via the fixed base",learning_updates=0,
        uses_future_reference_for_correction=False,initial_load_fitted_to_first_torque=False,final_robot_acceptance=False)
    if args.directional_fit:
        report["branches"]=["CAD裸腿","收伸共用表","收伸分表"]
        report["frozen_sources"]["directional-friction-fit.json"]=digest(args.output/"directional-friction-fit.json")
        report["directional_fit"]=str(args.directional_fit)
    if args.stiction_fit:
        if not args.directional_fit:raise ValueError("Stiction comparison requires the prior directional fit")
        report["branches"]=["CAD裸腿","收伸分表连续阻力","收伸分表静摩擦"]
        report["frozen_sources"]["stiction-fit.json"]=digest(args.output/"stiction-fit.json")
        report["stiction_fit"]=str(args.stiction_fit)
    (args.output/"manifest.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("Prepared",len(cases),"cases; max duration",max(c["duration_s"] for c in cases),"seconds",flush=True)


class LiveGeometry:
    def __init__(self,model,gd):
        import warp as wp
        self.model=model;self.device=wp.to_torch(gd.qpos).device
        self.qvel=wp.to_torch(gd.qvel);self.xpos=wp.to_torch(gd.xpos);self.com=wp.to_torch(gd.xipos)
        self.axes=wp.to_torch(gd.xaxis);self.anchors=wp.to_torch(gd.xanchor);self.sites=wp.to_torch(gd.site_xpos)
        self.joints=[model.joint(n).id for n in JOINTS];self.active=[int(model.joint(n).dofadr[0]) for n in JOINTS[:2]]
        self.foot=model.body("lfwheel").id;self.hip=model.body("lf0").id
        self.site_ids=[model.site(n).id for n in ("left_rear_pin1","left_front_pin1","left_rear_pin2","left_front_pin2")]
        def mask(bodies):
            values=np.zeros((len(bodies),6))
            for i,b in enumerate(bodies):
                while b:
                    for j,k in enumerate(self.joints):
                        if model.jnt_bodyid[k]==b:values[i,j]=1
                    b=int(model.body_parentid[b])
            return torch.tensor(values,dtype=torch.float32,device=self.device)
        self.site_mask=mask(model.site_bodyid[self.site_ids]);self.foot_mask=mask([self.foot]);self.com_mask=mask(range(model.nbody))
        self.mass=torch.tensor(model.body_mass,dtype=torch.float32,device=self.device)

    def jacobian(self,points,mask):
        delta=points[:,:,None,:]-self.anchors[:,None,self.joints,:]
        return torch.linalg.cross(self.axes[:,None,self.joints,:].expand_as(delta),delta,dim=-1)*mask[None,:,:,None]

    def evaluate(self):
        sites=self.jacobian(self.sites[:,self.site_ids],self.site_mask)
        constraints=torch.cat(((sites[:,0]-sites[:,1])[:,:,[0,2]].transpose(1,2),(sites[:,2]-sites[:,3])[:,:,[0,2]].transpose(1,2)),dim=1)
        dep=-torch.linalg.solve(constraints[:,:,2:],constraints[:,:,:2])
        foot_jac=self.jacobian(self.xpos[:,self.foot:self.foot+1],self.foot_mask)[:,0,:,[0,2]].transpose(1,2)
        cad=foot_jac[:,:,:2]+foot_jac[:,:,2:]@dep
        point=(self.xpos[:,self.foot]-self.xpos[:,self.hip])[:,[0,2]];length=torch.linalg.vector_norm(point,dim=1)
        phi=torch.atan2(point[:,0],-point[:,1]);sn=torch.sin(phi);cs=torch.cos(phi)
        ratio=(.21**2+length**2-.25**2)/(2*.21*length)
        safe=ratio.clamp(-.999999,.999999);alpha=torch.acos(safe)
        derivative=-(1-(.21**2-.25**2)/length**2)/(2*.21*torch.sqrt(1-safe**2))
        radial=torch.stack((sn,-cs),dim=1);angular=torch.stack((cs,sn),dim=1)/length[:,None]
        inverse_log=torch.stack((derivative[:,None]*radial-angular,-derivative[:,None]*radial-angular),dim=1)
        mapping=inverse_log@cad;transform=mapping.transpose(1,2)
        velocity=(mapping@self.qvel[:,self.active,None]).squeeze(2)
        com_jac=self.jacobian(self.com,self.com_mask);g=9.81*(com_jac[:,:,:,2]*self.mass[None,:,None]).sum(1)
        gravity_cad=g[:,:2]+(dep.transpose(1,2)@g[:,2:,None]).squeeze(2)
        theta=np.pi/2-phi;qf=theta+alpha;qb=theta-alpha
        jl=torch.stack((.5/derivative,-.5/derivative),dim=1)
        gravity_basis=torch.zeros((len(length),2,3),device=self.device)
        gravity_basis[:,0,0]=-9.81*.21*torch.cos(qf);gravity_basis[:,1,1]=-9.81*.21*torch.cos(qb)
        gravity_basis[:,:,2]=-9.81*(cs[:,None]*jl+.5*length[:,None]*sn[:,None])
        return length,phi,transform,velocity,gravity_cad,gravity_basis,ratio


def simulate(args):
    import warp as wp
    import mujoco_warp as mw
    manifest=json.loads((args.output/"manifest.json").read_text())
    for name,sha in manifest["frozen_sources"].items():
        if digest(args.output/name)!=sha:raise ValueError("Frozen source changed: "+name)
    folder=args.output/args.run_name;folder.mkdir(exist_ok=False)
    with np.load(args.output/"inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    cases=manifest["cases"];count=len(cases);branches=len(manifest["branches"]);worlds=count*branches;dt=args.dt or manifest["dt_s"]
    model=mujoco.MjModel.from_binary_path(str(args.output/"fixed.mjb"));model.opt.timestep=dt
    motors=[model.actuator(n+"_motor").id for n in JOINTS[:2]]
    active=[int(model.joint(n).dofadr[0]) for n in JOINTS[:2]]
    position=json.loads((args.output/"position-friction-fit.json").read_text());constant=json.loads((args.output/"inverse-fit-report.json").read_text())["models"]["gravity_coulomb"]["coefficients"]
    directional=json.loads((args.output/"directional-friction-fit.json").read_text()) if "directional_fit" in manifest else None
    stiction=json.loads((args.output/"stiction-fit.json").read_text()) if "stiction_fit" in manifest else None
    if stiction:
        model.dof_frictionloss[active]=1e-6
        model.dof_solref[active]=[.002,1]
        model.dof_solimp[active]=[.999,.9999,.001,.5,2]
    q0=np.repeat(np.array([inputs[f"c{i}_initial_qpos"] for i in range(count)]),branches,axis=0)
    v0=np.repeat(np.array([inputs[f"c{i}_initial_qvel"] for i in range(count)]),branches,axis=0)
    max_steps=round(max(c["duration_s"] for c in cases)/dt);sample_stride=round(.02/dt)
    if abs(sample_stride*dt-.02)>1e-9:raise ValueError("Timestep must divide20ms")
    drives=np.zeros((max_steps,worlds,2),np.float32)
    for i,c in enumerate(cases):
        source=inputs[f"c{i}_drive_Nm"];indices=np.minimum(np.floor(np.arange(max_steps)*dt/manifest["dt_s"]+1e-7).astype(int),len(source)-1)
        drives[:,i*branches:(i+1)*branches]=source[indices,None]
    wp.init();started=time.monotonic()
    with wp.ScopedDevice("cuda:0"):
        gm=mw.put_model(model)
        if stiction:gm.dof_frictionloss=wp.array(np.zeros((worlds,model.nv),np.float32),dtype=wp.float32,device="cuda:0")
        gd=mw.put_data(model,mujoco.MjData(model),nworld=worlds,nconmax=16,njmax=96)
        gd.qpos.assign(q0.astype(np.float32));gd.qvel.assign(v0.astype(np.float32));mw.forward(gm,gd)
        live=LiveGeometry(model,gd);ctrl=wp.to_torch(gd.ctrl);external=wp.to_torch(gd.qfrc_applied);q=wp.to_torch(gd.qpos)
        geometry=live.evaluate();audits=[]
        for i,c in enumerate(cases):
            native=mujoco.MjData(model);native.qpos[:]=q0[i*branches];native.qvel[:]=v0[i*branches];mujoco.mj_forward(model,native)
            length,phi,T,vel,G,basis,ratio=[a[i*branches].detach().cpu().numpy() for a in geometry]
            expected=transmission(model,native,"left",angles_at(float(length),float(phi)))
            eps=1e-6;potential=[]
            for axis in range(2):
                solver=StaticGeometry();ang=angles_at(float(length),float(phi));pose=solver.solve("left",ang);values=[]
                for sign in (-1,1):
                    pert=pose["q"][:2].copy();pert[axis]+=sign*eps;changed=solver.solve("left",ang,pose["q"],pert)
                    mass=solver.model.body_mass.copy()
                    for body in ("left_spring1","left_spring2"):mass[solver.model.body(body).id]=0
                    values.append(9.81*mass@changed["com"][:,2])
                potential.append((values[1]-values[0])/(2*eps))
            audits.append(dict(case=i,transform_max_error=float(abs(T-expected).max()),gravity_max_error_Nm=float(abs(G-potential).max()),initial_log_velocity_max_error=float(abs(vel-c["initial_log_velocity_rad_s"]).max())))
        if max(a["transform_max_error"] for a in audits)>1e-4 or max(a["gravity_max_error_Nm"] for a in audits)>1e-4:raise ValueError("Live mapping/gravity audit failed")
        dev=q.device;drive=torch.tensor(drives,device=dev);index=torch.arange(worlds,device=dev)%branches
        coefficients=torch.tensor([[0,0,0],constant[:3],position["effective_gravity_coefficients"]],dtype=torch.float32,device=dev)[index]
        table=torch.tensor(np.column_stack((position["front_coulomb_Nm"],position["rear_coulomb_Nm"])),dtype=torch.float32,device=dev)
        knots=torch.tensor(position["length_m"],device=dev,dtype=torch.float32)
        coulomb=torch.tensor(constant[3:5],device=dev,dtype=torch.float32)
        viscous=torch.tensor(position["viscous_Nms_rad"],device=dev,dtype=torch.float32)
        if directional:
            np.testing.assert_array_equal(directional["effective_gravity_coefficients"],position["effective_gravity_coefficients"])
            np.testing.assert_array_equal(directional["viscous_Nms_rad"],position["viscous_Nms_rad"])
            coefficients[index>0]=torch.tensor(position["effective_gravity_coefficients"],device=dev,dtype=torch.float32)
            directional_table=torch.tensor([np.column_stack((directional["directions"][key]["front_coulomb_Nm"],directional["directions"][key]["rear_coulomb_Nm"])) for key in ("retract","extend")],device=dev,dtype=torch.float32)
            direction_state=torch.tensor(np.repeat([int(c["direction"]=="伸腿") for c in cases],branches),device=dev)
        if stiction:
            native_friction=wp.to_torch(gm.dof_frictionloss)
            stick_knots=torch.tensor(stiction["length_m"],device=dev,dtype=torch.float32)
            kinetic_table=torch.tensor([stiction["directions"][key]["kinetic_cad_Nm"] for key in ("retract","extend")],device=dev,dtype=torch.float32)
            static_table=torch.tensor([stiction["directions"][key]["static_cad_Nm"] for key in ("retract","extend")],device=dev,dtype=torch.float32)
            stribeck_velocity=torch.tensor(stiction["velocity_scale_rad_s"],device=dev,dtype=torch.float32)
            native_power=torch.zeros(worlds,device=dev);maximum_native_power=torch.zeros((),device=dev)
        with wp.ScopedCapture() as capture:
            mw.step(gm,gd)
            # mj_step积分后的位姿缓存仍是步前值，显式刷新后再算下一步载荷。
            mw.kinematics(gm,gd)
        # Capture preparation launches no scored transition; restore all physical state.
        gd.qpos.assign(q0.astype(np.float32));gd.qvel.assign(v0.astype(np.float32));gd.qacc_warmstart.zero_();gd.time.zero_();ctrl.zero_();external.zero_();mw.forward(gm,gd)
        poses=[];velocities=[];measurements=[];forces=[];power=[];outside=[];directions=[]
        motor_error=torch.zeros((),device=dev);peak_input=torch.zeros((),device=dev);peak_power=torch.zeros((),device=dev)
        for step in range(max_steps+1):
            length,phi,T,vlog,G,basis,ratio=live.evaluate()
            hi=torch.searchsorted(knots,length.contiguous()).clamp(1,len(knots)-1);lo=hi-1
            frac=((length-knots[lo])/(knots[hi]-knots[lo])).clamp(0,1)
            resistance=table[lo]+frac[:,None]*(table[hi]-table[lo]);resistance=torch.where((index==1)[:,None],coulomb[None],resistance)
            if directional:
                ratio_safe=((.21**2+length**2-.25**2)/(2*.21*length)).clamp(-.999999,.999999)
                alpha_rate=-(1-(.21**2-.25**2)/length**2)/(2*.21*torch.sqrt(1-ratio_safe**2))
                length_rate=(vlog[:,0]-vlog[:,1])/(2*alpha_rate)
                # 只读取仿真自身腿长速度；零速附近保留上一方向，不偷看日志阶段。
                direction_state=torch.where(length_rate>1e-4,1,torch.where(length_rate< -1e-4,0,direction_state))
                split_resistance=directional_table[direction_state,lo]+frac[:,None]*(directional_table[direction_state,hi]-directional_table[direction_state,lo])
                common_resistance=table[lo]+frac[:,None]*(table[hi]-table[lo])
                resistance=split_resistance if stiction else torch.where((index==2)[:,None],split_resistance,common_resistance)
            viscous_mask=index>0 if directional else index==2
            friction=resistance*torch.tanh(vlog/args.friction_speed)+torch.where(viscous_mask[:,None],viscous[None]*vlog,0.)
            gravity_fit=(basis@coefficients[:,:,None]).squeeze(2)
            applied=G-(T@(gravity_fit+friction)[:,:,None]).squeeze(2);applied=torch.where((index>0)[:,None],applied,0.)
            friction_power=torch.where(index>0,-(friction*vlog).sum(1),0.)
            if stiction:
                shi=torch.searchsorted(stick_knots,length.contiguous()).clamp(1,len(stick_knots)-1);slo=shi-1
                sf=((length-stick_knots[slo])/(stick_knots[shi]-stick_knots[slo])).clamp(0,1)
                ck=kinetic_table[direction_state,slo]+sf[:,None]*(kinetic_table[direction_state,shi]-kinetic_table[direction_state,slo])
                cs=static_table[direction_state,slo]+sf[:,None]*(static_table[direction_state,shi]-static_table[direction_state,slo])
                native_velocity=live.qvel[:,active]
                bound=ck+(cs-ck)*torch.exp(-(native_velocity/stribeck_velocity[None])**2)
                native_friction[:,active]=torch.where((index==2)[:,None],bound,0.)
                applied=torch.where((index==2)[:,None],G-(T@gravity_fit[:,:,None]).squeeze(2),applied)
                friction_power=torch.where(index==2,native_power,friction_power)
            if step%sample_stride==0:
                poses.append(q.cpu().numpy().copy());velocities.append(wp.to_torch(gd.qvel).cpu().numpy().copy())
                measurements.append(torch.stack((length,phi),dim=1).cpu().numpy());forces.append(applied.cpu().numpy());power.append(friction_power.cpu().numpy())
                outside.append(((ratio.abs()>=1)|(length<.14)|(length>.33)).cpu().numpy())
                if directional:directions.append(direction_state.cpu().numpy())
                if not np.isfinite(poses[-1]).all():raise ValueError("Nonfinite replay")
            if step==max_steps:break
            ctrl.zero_();external.zero_();mapped=(T@drive[step,:,:,None]).squeeze(2)
            ctrl[:,motors]=mapped;external[:,active]=applied
            wp.capture_launch(capture.graph)
            if stiction:
                constraint_type=wp.to_torch(gd.efc.type);constraint_id=wp.to_torch(gd.efc.id).long().clamp(0,model.nv-1)
                fric_mask=constraint_type==int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
                new_velocity=torch.gather(live.qvel,1,constraint_id)
                native_power=torch.where(fric_mask,wp.to_torch(gd.efc.force)*new_velocity,0.).sum(1)
                maximum_native_power=torch.maximum(maximum_native_power,native_power.max())
            motor_error=torch.maximum(motor_error,(wp.to_torch(gd.qfrc_actuator)[:,active]-mapped).abs().max())
            peak_input=torch.maximum(peak_input,mapped.abs().max());peak_power=torch.maximum(peak_power,torch.where(index==2,0.,friction_power).max() if stiction else friction_power.max())
            if step%1000==0:print(f"GPU step {step}/{max_steps}, elapsed {time.monotonic()-started:.1f}s",flush=True)
        np.savez_compressed(folder/"trajectories.npz",qpos=np.array(poses),qvel=np.array(velocities),measurements=np.array(measurements),external_active_Nm=np.array(forces),
            friction_power_W=np.array(power),outside_fit_domain=np.array(outside),table_direction=np.array(directions),time_s=np.arange(len(poses))*.02)
    report=dict(dt_s=dt,friction_regularization_rad_s=args.friction_speed,worlds=worlds,steps=max_steps,elapsed_s=time.monotonic()-started,
        audits=audits,device="cuda:0",engine="MuJoCo Warp",learning_updates=0,closed_loop=False,position_resets_after_initialization=0,
        force_law="tau_passive=G_CAD - M.T*(G_frozen+C(L)*tanh(M*qdot/epsilon)+b*M*qdot); tau_motor=M.T*tau_feedback_log",
        description="equivalent gravity correction changes passive generalized forces, not CAD masses/inertias; no future measured pose or torque fitted offsets",
        max_motor_force_error_Nm=float(motor_error.cpu()),max_mapped_motor_torque_Nm=float(peak_input.cpu()),max_friction_generated_power_W=float(peak_power.cpu()),
        scope="free response diagnostic within predefined16..31cm reference domain, not final robot behavior acceptance")
    if directional:
        report["direction_switching"]="actual simulated leg speed; +/-0.1mm/s deadband retains previous direction, never future log phase"
        report["force_law"]=report["force_law"].replace("C(L)","C_direction(L)")
    if stiction:
        report["native_stiction"]=dict(source_sha256=digest(args.output/"stiction-fit.json"),frame="CAD active coordinates",law="native frictionloss bound=Ck+(Cs-Ck)*exp(-(CAD_velocity/vs)^2)",
            max_discrete_friction_power_using_new_velocity_W=float(maximum_native_power.cpu()),solver_solref=[.002,1],solver_solimp=[.999,.9999,.001,.5,2],
            note="native friction constraints handle stationary balancing; native branch has only gravity correction in qfrc_applied")
    if report["max_motor_force_error_Nm"]>1e-5 or report["max_friction_generated_power_W"]>1e-6:raise ValueError("Motor input or friction passivity audit failed")
    (folder/"simulation.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("Saved",folder,flush=True)


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Noto Sans CJK SC","font.size":10,"axes.unicode_minus":False})
    manifest=json.loads((args.output/"manifest.json").read_text());folder=args.output/args.run_name;simulation=json.loads((folder/"simulation.json").read_text())
    with np.load(args.output/"inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    with np.load(folder/"trajectories.npz") as z:d={k:z[k].copy() for k in z.files}
    measured=d["measurements"].reshape(len(d["time_s"]),len(manifest["cases"]),3,2);records=[]
    model=mujoco.MjModel.from_binary_path(str(args.output/"fixed.mjb"));kneeadr=int(model.joint("lf1").qposadr[0]);limits=model.joint("lf1").range
    native=mujoco.MjData(model);sites=[(model.site(a).id,model.site(b).id) for a,b in (("left_rear_pin1","left_front_pin1"),("left_rear_pin2","left_front_pin2"))]
    for c in manifest["cases"]:
        i=c["index"];ref=inputs[f"c{i}_reference"];n=len(ref);error=measured[:n,i]-ref[:,None];error[:,:,1]=(error[:,:,1]+np.pi)%(2*np.pi)-np.pi
        knee=d["qpos"][:n,i*3:(i+1)*3,kneeadr];conflict=(knee<limits[0]-1e-3)|(knee>limits[1]+1e-3)
        rows=[]
        for b,label in enumerate(manifest["branches"]):
            gaps=[]
            for qpos in d["qpos"][:n,i*3+b]:
                native.qpos[:]=qpos;mujoco.mj_kinematics(model,native)
                gaps.append(max(np.linalg.norm(native.site(a).xpos-native.site(z).xpos) for a,z in sites))
            contacts=np.flatnonzero((knee[:,b]<limits[0]+.002)|(knee[:,b]>limits[1]-.002))
            bad_closure=np.flatnonzero(np.array(gaps)>1e-4)
            rmse=np.sqrt(np.mean(error[:,b]**2,axis=0))*[1000,180/np.pi]
            first=np.flatnonzero((abs(error[:,b,0])>.005)|(abs(error[:,b,1])>np.deg2rad(2)))
            last=min(n-1,round(1/.02));early=np.sqrt(np.mean(error[:last+1,b]**2,axis=0))*[1000,180/np.pi]
            first2=np.sqrt(np.mean(error[:min(n,101),b]**2,axis=0))*[1000,180/np.pi]
            rows.append(dict(branch=label,length_rmse_mm=float(rmse[0]),swing_rmse_deg=float(rmse[1]),first_1s_length_rmse_mm=float(early[0]),first_1s_swing_rmse_deg=float(early[1]),
                first_2s_length_rmse_mm=float(first2[0]),first_2s_swing_rmse_deg=float(first2[1]),
                end_error_mm_deg=(error[-1,b]*[1000,180/np.pi]).tolist(),first_5mm_or_2deg_exceed_s=float(d["time_s"][first[0]]) if len(first) else None,
                max_closed_chain_gap_m=float(max(gaps)),first_closed_chain_gap_over_0p1mm_s=float(d["time_s"][bad_closure[0]]) if len(bad_closure) else None,
                first_knee_limit_contact_s=float(d["time_s"][contacts[0]]) if len(contacts) else None,
                knee_conflict_frames=int(conflict[:,b].sum()),out_of_fit_domain_frames=int(d["outside_fit_domain"][:n,i*3+b].sum()),
                friction_max_power_W=float(d["friction_power_W"][:n,i*3+b].max())))
            if "directional_fit" in manifest:
                state=d["table_direction"][:n,i*3+b]
                rows[-1]["sampled_table_direction_switches"]=int(np.sum(np.diff(state)!=0))
                rows[-1]["fraction_using_extend_table"]=float(np.mean(state==1))
        records.append(dict(**c,results=rows))
    aggregates={}
    for role in ("fit","repeat_check","speed_check","diagnostic_only"):
        group=[c for c in records if c["role"]==role];aggregates[role]=[]
        for b,label in enumerate(manifest["branches"]):
            aggregates[role].append(dict(branch=label,**{k:float(np.sqrt(np.mean([c["results"][b][k]**2 for c in group]))) for k in ("length_rmse_mm","swing_rmse_deg","first_1s_length_rmse_mm","first_1s_swing_rmse_deg","first_2s_length_rmse_mm","first_2s_swing_rmse_deg")}))
    result=dict(cases=records,aggregates=aggregates,simulation=simulation,parameter_sha256=manifest["frozen_sources"],adopted=False,
        interpretation="same measured torque is input, not torque-prediction evidence; no controller, offsets or parameter refit; inspected groups are development checks",
        diagnostic_reference_only=dict(length_error_mm=5,swing_error_deg=2))
    result["by_direction"]={}
    for role in ("fit","repeat_check","speed_check","diagnostic_only"):
        result["by_direction"][role]={}
        for direction in ("收腿","伸腿"):
            group=[c for c in records if c["role"]==role and c["direction"]==direction]
            result["by_direction"][role][direction]=[dict(branch=label,**{k:float(np.sqrt(np.mean([c["results"][b][k]**2 for c in group]))) for k in ("length_rmse_mm","swing_rmse_deg","first_2s_length_rmse_mm","first_2s_swing_rmse_deg")}) for b,label in enumerate(manifest["branches"])]
    (folder/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    selected=[c for c in records if c["speed_mm_s"]==10 and c["round"]==1]
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for col,c in enumerate(selected):
        i=c["index"];ref=inputs[f"c{i}_reference"];n=len(ref);t=d["time_s"][:n]
        for row,(scale,ylabel) in enumerate(((1000,"实际腿长 / mm"),(180/np.pi,"摆角 / °"))):
            ax=axes[row,col];ax.plot(t,ref[:,row]*scale,color="#202020",lw=2,label="实机日志")
            for b,(label,color) in enumerate(zip(manifest["branches"],("#999999","#2675b5","#e78325"))):ax.plot(t,measured[:n,i,b,row]*scale,color=color,label=label,lw=1.1)
            ax.set(xlabel="自由仿真时间 / s",ylabel=ylabel,title=f"10mm/s 第1轮 {c['direction']}");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("无弹簧裸腿 · 固定参数、实测力矩开环驱动\n仅起点初始化；原机械限位保留；等效重力补偿不改变CAD惯量",fontsize=13)
    fig.tight_layout();fig.savefig(folder/"all_branches.png",dpi=160)
    for ax in axes.flat:
        ax.lines[1].set_visible(False);ax.lines[2].set_visible(False)
        ax.legend(handles=[ax.lines[0],ax.lines[3]],fontsize=9);ax.relim(visible_only=True);ax.autoscale_view()
    fig.savefig(folder/"free_response.png",dpi=160)
    for col,c in enumerate(selected):
        i=c["index"];ref=inputs[f"c{i}_reference"]
        for row,scale in ((0,1000),(1,180/np.pi)):
            values=np.r_[ref[:101,row],measured[:101,i,2,row]]*scale;lo,hi=values.min(),values.max();padding=max(.1*(hi-lo),.1)
            axes[row,col].set_xlim(0,2);axes[row,col].set_ylim(lo-padding,hi+padding)
    fig.savefig(folder/"free_response_first_2s.png",dpi=160);plt.close(fig)
    if "directional_fit" in manifest:
        fig,axes=plt.subplots(2,2,figsize=(13,8))
        for col,c in enumerate(selected):
            i=c["index"];ref=inputs[f"c{i}_reference"];n=min(len(ref),101);t=d["time_s"][:n]
            for row,scale in ((0,1000),(1,180/np.pi)):
                ax=axes[row,col];ax.plot(t,ref[:n,row]*scale,color="#222222",label="实机日志",lw=2)
                for b,color in ((1,"#2675b5"),(2,"#e78325")):ax.plot(t,measured[:n,i,b,row]*scale,color=color,label=manifest["branches"][b])
                ax.set(title=c["direction"]+" · 10mm/s第1轮",xlabel="自由仿真时间 / s",ylabel="腿长 / mm" if row==0 else "摆角 / °");ax.grid(alpha=.2);ax.legend(fontsize=9)
        fig.suptitle("收腿与伸腿分开拟合 · 前2秒自由响应\n重力/惯量/初态/实测力矩不变；根据仿真自身运动方向切表",fontsize=13)
        fig.tight_layout();fig.savefig(folder/"directional_comparison_first_2s.png",dpi=160);plt.close(fig)
        for c in selected:
            i=c["index"];ref=inputs[f"c{i}_reference"];n=min(len(ref),101);t=d["time_s"][:n];fig,axes=plt.subplots(1,2,figsize=(12,4))
            for row,scale in ((0,1000),(1,180/np.pi)):
                ax=axes[row];ax.plot(t,ref[:n,row]*scale,color="#222222",label="实机日志",lw=2)
                for b,color in ((1,"#2675b5"),(2,"#e78325")):ax.plot(t,measured[:n,i,b,row]*scale,color=color,label=manifest["branches"][b])
                ax.set(xlabel="自由仿真时间 / s",ylabel="腿长 / mm" if row==0 else "摆角 / °");ax.grid(alpha=.2);ax.legend(fontsize=9)
            fig.suptitle(c["direction"]+"单独对照 · 10mm/s第1轮，前2秒（未重调重力和惯量）",fontsize=12)
            filename="retract_free.png" if c["direction"]=="收腿" else "extend_free.png"
            fig.tight_layout();fig.savefig(folder/filename,dpi=160);plt.close(fig)
    print(json.dumps(aggregates,indent=2,ensure_ascii=False))


def render(args):
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw,ImageFont
    manifest=json.loads((args.output/"manifest.json").read_text());folder=args.output/args.run_name
    with np.load(args.output/"inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    with np.load(folder/"trajectories.npz") as z:traces={k:z[k].copy() for k in z.files}
    tree=ET.parse(args.output/"fixed.xml");root=tree.getroot();world=root.find("worldbody")
    ET.SubElement(world,"geom",type="plane",size="2 2 .05",pos="0 0 .35",rgba=".18 .2 .23 1",contype="0",conaffinity="0")
    ET.SubElement(world,"light",pos="0 1 2",dir="0 -1 -2",diffuse=".8 .8 .8")
    path=folder/"display.xml";tree.write(path,encoding="unicode");model=mujoco.MjModel.from_xml_path(str(path))
    model.vis.global_.offwidth=640;model.vis.global_.offheight=580
    data=mujoco.MjData(model);camera=mujoco.MjvCamera();camera.lookat[:]=[0,.1,.66];camera.distance=.92;camera.azimuth=90;camera.elevation=-12
    option=mujoco.MjvOption();option.geomgroup[3]=0
    font_path=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font=ImageFont.truetype(str(font_path),23) if font_path.exists() else ImageFont.load_default()
    small=ImageFont.truetype(str(font_path),19) if font_path.exists() else ImageFont.load_default()
    solver=StaticGeometry();fps=25;frames=0;selected=[c for c in manifest["cases"] if c["speed_mm_s"]==10 and c["round"]==1];branch=args.render_branch
    colors=model.geom_rgba.copy();video=folder/("log_vs_closed_loop.mp4" if manifest.get("closed_loop") else "log_vs_free_model.mp4")
    with mujoco.Renderer(model,height=580,width=640) as renderer,imageio.get_writer(video,fps=fps,codec="libx264",quality=8,macro_block_size=1) as writer:
        for c in selected:
            i=c["index"];reference=inputs[f"c{i}_reference"];duration=min(5.,c["duration_s"]);initial=None
            for frame in range(round(duration*fps)+1):
                elapsed=frame/fps;index=round(elapsed/.02);length,phi=reference[index]
                solved=solver.solve("left",angles_at(length,phi),initial=initial);initial=solved["q"]
                log_q=np.array([solver.data.qpos[solver.model.joint(model.joint(j).name).qposadr[0]] for j in range(model.njnt)])
                canvas=Image.new("RGB",(1280,720 if manifest.get("closed_loop") else 680),(18,20,24));draw=ImageDraw.Draw(canvas)
                suffix="" if manifest.get("closed_loop") else " · 实测力矩自由仿真"
                for panel,(qpos,color,label) in enumerate(((log_q,[.2,.55,.9,1],"实机日志重建姿态"),(traces["qpos"][index,i*3+branch],[.95,.5,.13,1],manifest["branches"][branch]+suffix))):
                    model.geom_rgba[:]=colors
                    for g in range(model.ngeom):
                        body=model.body(int(model.geom_bodyid[g])).name
                        if body.startswith("lf"):model.geom_rgba[g]=color
                    data.qpos[:]=qpos;mujoco.mj_forward(model,data);renderer.update_scene(data,camera=camera,scene_option=option)
                    canvas.paste(Image.fromarray(renderer.render()),(panel*640,55));draw.text((panel*640+25,15),label,font=font,fill="white")
                sim=traces["measurements"][index,i*3+branch];error=(sim-[length,phi])*[1000,180/np.pi]
                draw.text((25,638),f"10mm/s 第1轮{c['direction']}   t={elapsed:.2f}s   蓝色为日志重建，非实拍",font=small,fill="white")
                draw.text((665,638),f"腿长误差 {error[0]:+.1f}mm   摆角误差 {error[1]:+.2f}°",font=small,fill="white")
                if manifest.get("closed_loop"):
                    control=min(round(elapsed/.001),len(traces["correction_Nm"])-1);correction=traces["correction_Nm"][control,i*3+branch]
                    draw.text((25,677),"总力矩 = 日志实测力矩 + 闭环补偿",font=small,fill="white")
                    draw.text((665,677),f"补偿力矩 前 {correction[0]:+.2f} / 后 {correction[1]:+.2f} N·m",font=small,fill="white")
                writer.append_data(np.asarray(canvas));frames+=1
    reader=imageio.get_reader(video);decoded=sum(1 for _ in reader);reader.close()
    if decoded!=frames:raise ValueError("Video frame count mismatch")
    (folder/"video-check.json").write_text(json.dumps(dict(path=str(video),frames=frames,decoded_frames=decoded,fps=fps,sha256=digest(video),
        scope="first5s of10mm/s round1 in each direction; log reconstruction versus stored GPU state, no new integration"),indent=2)+"\n")
    if "directional_fit" in manifest:
        # 将已经渲染的两段分开保存；只做编码，不再次积分或修改轨迹。
        clip_checks=[];reader=imageio.get_reader(video);offset=0
        for c in selected:
            count=round(min(5.,c["duration_s"])*fps)+1;clip=folder/("retract_replay.mp4" if c["direction"]=="收腿" else "extend_replay.mp4")
            with imageio.get_writer(clip,fps=fps,codec="libx264",quality=8,macro_block_size=1) as writer:
                for index in range(offset,offset+count):writer.append_data(reader.get_data(index))
            check=imageio.get_reader(clip);decoded=sum(1 for _ in check);check.close()
            if decoded!=count:raise ValueError("Separate video frame count mismatch")
            clip_checks.append(dict(path=str(clip),direction=c["direction"],frames=count,decoded_frames=decoded,sha256=digest(clip)));offset+=count
        reader.close();(folder/"separate-video-check.json").write_text(json.dumps(clip_checks,indent=2,ensure_ascii=False)+"\n")
    print("Rendered",video,frames,"verified frames",flush=True)


def verify(args):
    manifest=json.loads((args.output/"manifest.json").read_text());folder=args.output/args.run_name
    for name,sha in manifest["frozen_sources"].items():
        if digest(args.output/name)!=sha:raise ValueError("Frozen replay inputs changed")
    for name in ("position-friction-fit.json","inverse-fit-report.json"):
        if digest(args.output/name)!=digest(PRIOR/name):raise ValueError("Original fit parameters changed")
    with np.load(folder/"trajectories.npz") as z:traces={k:z[k].copy() for k in z.files}
    with np.load(args.output/"inputs.npz") as z:inputs={k:z[k].copy() for k in z.files}
    model=mujoco.MjModel.from_binary_path(str(args.output/"fixed.mjb"));data=mujoco.MjData(model)
    max_measure_error=np.zeros(2);max_initial_error=np.zeros(2);max_gap=0.;checked=0;source_checked=0
    sites=[(model.site(a).id,model.site(b).id) for a,b in (("left_rear_pin1","left_front_pin1"),("left_rear_pin2","left_front_pin2"))]
    for c in manifest["cases"]:
        i=c["index"];ref=inputs[f"c{i}_reference"];n=len(ref)
        np.testing.assert_allclose(traces["qpos"][0,i*3:(i+1)*3],np.tile(inputs[f"c{i}_initial_qpos"],(3,1)),atol=2e-7)
        np.testing.assert_allclose(traces["qvel"][0,i*3:(i+1)*3],np.tile(inputs[f"c{i}_initial_qvel"],(3,1)),atol=2e-7)
        max_initial_error=np.maximum(max_initial_error,abs(traces["measurements"][0,i*3]-ref[0]))
        # 原生CPU只复算已存GPU状态的运动学，不作CPU动态验收。
        for frame in range(0,n,10):
            for b in range(3):
                data.qpos[:]=traces["qpos"][frame,i*3+b];mujoco.mj_kinematics(model,data)
                delta=(data.body("lfwheel").xpos-data.body("lf0").xpos)[[0,2]]
                measured=np.array([np.linalg.norm(delta),np.arctan2(delta[0],-delta[1])])
                error=measured-traces["measurements"][frame,i*3+b];error[1]=(error[1]+np.pi)%(2*np.pi)-np.pi
                max_measure_error=np.maximum(max_measure_error,abs(error));max_gap=max(max_gap,max(np.linalg.norm(data.site(a).xpos-data.site(b).xpos) for a,b in sites));checked+=1
    for dataset in dict.fromkeys(c["dataset"] for c in manifest["cases"]):
        with np.load(PRIOR/(dataset+".npz")) as z:raw=z["raw40"]
        for c in (c for c in manifest["cases"] if c["dataset"]==dataset):
            i=c["index"];rows=inputs[f"c{i}_source_row"]
            np.testing.assert_array_equal(raw[rows][:,[6,10]],inputs[f"c{i}_drive_Nm"]);source_checked+=len(rows)
    pilot=args.numerical_pilot or Path("artifacts/2027_wheelleg/20261127-no-spring-free-pilot")
    if "directional_fit" in manifest:
        if not args.numerical_pilot:raise ValueError("Directional verification requires its own numerical pilot")
        pilot_manifest=json.loads((pilot/"manifest.json").read_text())
        if pilot_manifest["frozen_sources"]["directional-friction-fit.json"]!=manifest["frozen_sources"]["directional-friction-fit.json"]:raise ValueError("Numerical pilot uses different directional fit")
    with np.load(pilot/"gpu-synced/trajectories.npz") as a,np.load(pilot/"gpu-half-step/trajectories.npz") as b:
        diff=(a["measurements"][:,2::3]-b["measurements"][:,2::3])*[1000,180/np.pi]
        convergence=dict(timesteps_s=[.001,.0005],duration_s=2,position_branch_all18_cases_rmse_difference_mm_deg=np.sqrt(np.mean(diff**2,axis=(0,1))).tolist(),
            max_difference_mm_deg=np.max(abs(diff),axis=(0,1)).tolist(),scope="2second numerical sensitivity only, not a full-trajectory convergence proof")
    if not all(np.isfinite(traces[k]).all() for k in ("qpos","qvel","measurements","external_active_Nm")):raise ValueError("Nonfinite stored state")
    if max_measure_error[0]>1e-6 or max_measure_error[1]>1e-5 or max_initial_error[0]>1e-6:raise ValueError("Recorded geometry disagrees with state/reference")
    result=dict(frozen_parameter_sha256={n:digest(args.output/n) for n in ("position-friction-fit.json","inverse-fit-report.json")},
        original_saved_holding_profile_sha256=digest(Path("resources/robots/2027_wheelleg/mjlab/calibrated_holding_profile.json")),
        finite_states=True,initial_position_velocity_match=True,source_torque_snapshots_checked=source_checked,native_kinematic_states_checked=checked,
        max_native_geometry_difference_m_rad=max_measure_error.tolist(),max_initial_reference_error_m_rad=max_initial_error.tolist(),max_scored_closed_chain_gap_m=float(max_gap),
        numerical_sensitivity=convergence,scope="input/geometry/force diagnostics, not physical-model validation or full robot acceptance")
    if "directional_fit" in manifest:
        fit=json.loads((args.output/"directional-friction-fit.json").read_text());shared=json.loads((args.output/"position-friction-fit.json").read_text())
        np.testing.assert_array_equal(fit["effective_gravity_coefficients"],shared["effective_gravity_coefficients"])
        np.testing.assert_array_equal(fit["viscous_Nms_rad"],shared["viscous_Nms_rad"])
        result["frozen_parameter_sha256"]["directional-friction-fit.json"]=digest(args.output/"directional-friction-fit.json")
        prior=Path("artifacts/2027_wheelleg/20261127-no-spring-free-response")
        with np.load(prior/"inputs.npz") as z:
            for key in inputs:np.testing.assert_allclose(inputs[key],z[key],atol=1e-10,rtol=0)
        with np.load(prior/"gpu/trajectories.npz") as z:
            error=(traces["measurements"][:,1::3]-z["measurements"][:,2::3])*[1000,180/np.pi]
            result["shared_baseline_reproduction_mm_deg"]=dict(rmse=np.sqrt(np.mean(error**2,axis=(0,1))).tolist(),max_difference=np.max(abs(error),axis=(0,1)).tolist(),
                scope="all stored states including unscored padding, same original shared model relocated to branch1")
        result["gravity_viscous_inertia_unchanged"]=True
        result["same_initial_states_and_torque_inputs_as_prior"]=True
        if (pilot/"gpu-quarter-step/simulation.json").exists():
            with np.load(pilot/"gpu-half-step/trajectories.npz") as a,np.load(pilot/"gpu-quarter-step/trajectories.npz") as b:
                error=(a["measurements"][:,2::3]-b["measurements"][:,2::3])*[1000,180/np.pi]
                result["quarter_step_sensitivity"]=dict(timesteps_s=[.0005,.00025],duration_s=2,
                    rmse_mm_deg=np.sqrt(np.mean(error**2,axis=(0,1))).tolist(),max_difference_mm_deg=np.max(abs(error),axis=(0,1)).tolist(),by_role={})
                for role in ("fit","repeat_check","speed_check","diagnostic_only"):
                    ids=[c["index"] for c in manifest["cases"] if c["role"]==role]
                    result["quarter_step_sensitivity"]["by_role"][role]=dict(rmse_mm_deg=np.sqrt(np.mean(error[:,ids]**2,axis=(0,1))).tolist(),
                        max_difference_mm_deg=np.max(abs(error[:,ids]),axis=(0,1)).tolist())
    (folder/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("prepare","simulate","report","render","verify"));p.add_argument("--output",type=Path,required=True)
    p.add_argument("--dt",type=float,default=0);p.add_argument("--seconds",type=float,default=0);p.add_argument("--friction-speed",type=float,default=.005);p.add_argument("--run-name",default="gpu")
    p.add_argument("--directional-fit",type=Path);p.add_argument("--stiction-fit",type=Path);p.add_argument("--numerical-pilot",type=Path)
    p.add_argument("--render-branch",type=int,default=2)
    args=p.parse_args()
    if args.mode=="prepare" and not args.dt:args.dt=.001
    {"prepare":prepare,"simulate":simulate,"report":report,"render":render,"verify":verify}[args.mode](args)


if __name__=="__main__":main()
