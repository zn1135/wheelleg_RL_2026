"""Batched closed-loop 17.10 kg identification on MuJoCo Warp CUDA."""
import math
from unittest.mock import patch

import mujoco_warp as mw
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import warp as wp

from scripts.agent.real2sim import validate_three_real_logs_closed_loop as ref
from scripts.agent.real2sim.sysid_1710_actuator import load, h1

DT=.001
NAMES=('com_x','com_y','com_z','Ixx','Iyy','imu_pitch','imu_roll','k','b')
MASS=3.7054
DEFAULT=dict(com_x=0.,com_y=0.,com_z=0.,Ixx=1.,Iyy=1.,imu_pitch=0.,imu_roll=0.,k=0.,b=0.)
BASELINE={'name':'mass1710_refit180_full','physical':DEFAULT,'drive':False}
DRIVE_ONLY={'name':'drive_only','physical':DEFAULT,'drive':True}


def centered_inertia(physical,principal,iquat):
    r=Rotation.from_quat(iquat,scalar_first=True).as_matrix()
    matrix=(r@np.diag(principal)@r.T).copy()
    matrix[0,0]*=physical['Ixx']
    matrix[1,1]*=physical['Iyy']
    e,axis=np.linalg.eigh(matrix)
    if e[0]<=0 or e[-1]>e[:2].sum():
        raise ValueError('Inertia violates positivity or the principal-moment triangle inequality')
    axis[:,0]*=np.linalg.det(axis)
    return e,Rotation.from_matrix(axis).as_quat(scalar_first=True)


class IdentReplay(ref.LogReplay):
    def __init__(self,d,windows,candidates,policy,control,lpf,driven):
        self.candidates=candidates
        self.driven=np.asarray(driven,dtype=float)
        put=mw.put_model

        def configured(model,*args,**kw):
            for side in ('left','right'):
                j=model.actuator(side+'_gas_spring_motor').id
                model.actuator_ctrlrange[j]=[0.,250.]
                model.actuator_forcerange[j]=[0.,250.]
            return put(model,*args,**(kw|dict(batch_sizes=kw['batch_sizes']|{'geom_solref':kw['batch_sizes']['body_mass']})))

        v=[f'real_plant_{i}' for i in range(len(candidates))]
        with patch.object(mw,'put_model',configured):
            super().__init__(d,windows,v,policy,control,lpf)
        self.wheel_geoms=np.flatnonzero(np.isin(self.model.geom_bodyid,self.wheel_bodies)
                             &((self.model.geom_contype!=0)|(self.model.geom_conaffinity!=0)))
        assert len(self.wheel_geoms)==2
        self.geom_solref=wp.to_torch(self.gm.geom_solref)

    def deploy(self):
        plant,_,wheel=super().deploy_plant()
        defaults=self.model
        base0=float(defaults.body_mass[self.base]); ratio=(base0+MASS)/base0
        nominal_mom=defaults.body_inertia[self.base]*ratio
        assert abs(defaults.body_mass.sum()+MASS-17.10)<1e-4
        base_quat=defaults.body_iquat[self.base]
        world_state=[]
        biases=[]; params=[]
        for i,entry in enumerate(self.candidates):
            p=entry['physical']
            keep=slice(i*self.windows,(i+1)*self.windows)
            body=self.model_fields
            body['body_mass'][keep,self.base]=base0+MASS
            body['body_ipos'][keep,self.base]=self.tensor(defaults.body_ipos[self.base]+np.array([p[k] for k in ('com_x','com_y','com_z')]))
            if p['Ixx']==p['Iyy']==1.:
                e,q=nominal_mom,base_quat
            else:
                e,q=centered_inertia(p,nominal_mom,base_quat)
            body['body_iquat'][keep,self.base]=self.tensor(q)
            body['body_inertia'][keep,self.base]=self.tensor(e)
            plant[keep,6]=250.
            g=self.tensor(defaults.geom_solref.copy())
            if p['k']:
                g[self.wheel_geoms]=self.tensor([-p['k'],-p['b']])
            self.geom_solref[keep]=g
            bias=Rotation.from_euler('xy',[p['imu_roll'],p['imu_pitch']],degrees=True)
            bq=bias.as_quat(scalar_first=True)
            if p['imu_roll'] != 0 or p['imu_pitch'] != 0:
                quat=self.d['quat'].copy()
                gyro=self.d['gyro'].copy()
                rows=[w['initial_raw_gyro_row'] for w in self.windows_cfg]
                quat[rows]=(Rotation.from_quat(quat[rows],scalar_first=True)*bias.inv()).as_quat(scalar_first=True)
                gyro[rows]=bias.apply(gyro[rows])
                start=[ref.grounded_pose(self.d|dict(quat=quat,gyro=gyro),w,self.geometry) for w in self.windows_cfg]
            else:
                start=self.start_states
            world_state.extend(start)
            biases.extend([bq]*self.windows)
            params.append(dict(base_kg=base0+MASS,body_ipos_m=body['body_ipos'][keep,self.base][0].cpu().tolist(),
                               principal_inertia=e.tolist(),wheel_solref=g[self.wheel_geoms].cpu().tolist()))
        self.mw.set_const(self.gm,self.gd,restore=False)
        assert float(abs(self.model_fields['body_subtreemass'][:,self.base]-(defaults.body_mass.sum()+MASS)).max())<1e-5
        self.imu=self.tensor(np.array(biases))
        self.RT=self.tensor(Rotation.from_quat(np.array(biases),scalar_first=True).as_matrix().transpose(0,2,1).copy())
        return plant,wheel,world_state,params

    def sensor_gyro(self):
        return torch.bmm(self.RT,self.v[:,3:6,None]).squeeze(-1)

    def sensor_frame(self,gx):
        w,x,y,z=self.q[:,3:7].T
        grav=torch.stack((2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1),dim=1)
        grav=torch.bmm(self.RT,grav[...,None]).squeeze(-1)
        co,si=np.cos(np.deg2rad(-2.)),np.sin(np.deg2rad(-2.))
        projected=torch.stack((co*grav[:,0]+si*grav[:,2],grav[:,1],co*grav[:,2]-si*grav[:,0]),dim=1)
        raw=self.sensor_gyro()
        if self.lpf:
            raw[:,0]=gx
        return torch.cat((.25*raw,projected,self.q[:,self.jq[:4]]-self.nominal,
                          .05*self.v[:,self.velocity_order]),dim=1)

    def sensor_euler(self):
        a,b=self.q[:,3:7],self.imu
        av,bv=a[:,1:],b[:,1:]
        w=a[:,0]*b[:,0]-(av*bv).sum(-1)
        x,y,z=(a[:,:1]*bv+b[:,:1]*av+torch.linalg.cross(av,bv)).T
        return torch.stack((torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                             (2*(w*y-x*z)).clamp(-1.,1.).asin()),dim=1)

    def contact_receipt(self):
        d=self.gd
        count=int(wp.to_torch(d.nacon)[0].cpu())
        packed=wp.to_torch(d.contact.geom)[:count].cpu().numpy()
        world=wp.to_torch(d.contact.worldid)[:count].cpu().numpy()
        vals=wp.to_torch(d.contact.solref)[:count].cpu().numpy()
        floor=self.model.geom('terrain').id
        wheel=((packed==floor).any(axis=1)&np.isin(packed,self.wheel_geoms).any(axis=1))
        n=0
        for i,p in enumerate(self.candidates):
            k=p['physical']['k']; b=p['physical']['b']
            if not k:
                continue
            mask=wheel&(world>=i*self.windows)&(world<(i+1)*self.windows)
            assert np.allclose(vals[mask],[-k,-b],rtol=1e-6,atol=1e-5),(i,k,b,vals[mask])
            n+=int(mask.sum())
        return n

    def simulation(self,receipt=False):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(),torch.cuda.stream(self.stream),wp.ScopedStream(self.warp_stream):
            plant,wheel,states,params=self.deploy()
            self.velocity_order=np.asarray(self.jv)[ref.NET_ORDER].tolist()
            self.mw.reset_data(self.gm,self.gd)
            self.q.copy_(self.tensor(np.stack([q for q,_,_ in states])))
            self.v.copy_(self.tensor(np.stack([v for _,v,_ in states])))
            self.mw.forward(self.gm,self.gd)
            self.worst_gap.zero_();self.worst_knee.zero_();self.status.zero_()
            torque=self.tensor(np.zeros((self.worlds,6)))
            extra=self.tensor(np.zeros((self.worlds,4)))
            args=[self.gd.qpos,self.gd.qvel,self.gd.ctrl,self.gd.qfrc_applied,wp.from_torch(torque),
                  wp.from_torch(plant),*[wp.from_torch(self.tensor(x,torch.int32)) for x in
                    (self.sq,self.sv,self.springs,self.motors,self.jv[:4])],wp.from_torch(extra)]
            with wp.ScopedCapture(stream=self.warp_stream) as capture:
                wp.launch(ref.plant_controls,self.worlds,args,stream=self.warp_stream)
                self.mw.step(self.gm,self.gd)
                wp.launch(ref.check_state,self.worlds,self.launch_checks,stream=self.warp_stream)

            d=self.d
            history=self.repeat(d['history'][self.mi-1].reshape(-1,5,25))
            last_action=self.repeat(d['action'][self.mi-1]).clamp(-100.,100.)
            ticks=self.mi[:,None]+np.arange(round(ref.WINDOW_S/.01))[None,:]
            last=np.array([np.searchsorted(d['model_us'],w['end_board_us'])-1 for w in self.windows_cfg])
            # Short windows are held at their last in-window command in the padded suffix.
            commands=self.repeat(d['obs'][np.minimum(ticks,last[:,None]),6:9]).reshape(self.worlds,-1,3)
            aps=d['action'][ref.previous(d['model_us'],self.t0[None,:]+np.arange(-16,0)[:,None]*1000)]
            aqueue=[self.repeat(a).clamp(-100.,100.) for a in aps]
            when=self.phase[0]
            cached=self.historical_sensor(self.t0+(when-3)*1000) if when<3 else self.tensor(np.zeros((self.worlds,16)))
            delays=np.floor(self.driven[:,0]).astype(int)
            frac=self.driven[:,0]-delays
            queue_len=max(int(delays.max())+2,4)
            hist=d['pd'][ref.previous(d['control_us'],self.t0[None,:]+np.arange(-queue_len,0)[:,None]*1000)]
            motor=[self.repeat(a[:,:4]) for a in hist]
            wheels=[self.repeat(a[:,4:]) for a in hist[-4:]]
            gx=self.repeat(np.array([4*d['obs'][i,0] if self.lpf else d['gyro'][r['initial_raw_gyro_row'],0]
                                    for i,r in zip(self.mi,self.windows_cfg,strict=True)]))
            seed=ref.previous(d['feedback_us'],self.t0-1)
            y=self.repeat(d['hip_feedback'][seed]*ref.SIGN[:4]).clamp(-40.,40.)
            held=self.repeat(hist[-1])
            disp=self.tensor(np.repeat([x['drive'] for x in self.candidates],self.windows),torch.bool)[:,None]
            axes=self.tensor([[True,False,True,False]],torch.bool)
            alpha=self.tensor(np.tile(-np.expm1(-1./self.driven[:,1]),2))[None]
            high,free=wheel['positive_power_rolloff_rad_s']
            delay=wheel['request_delay_ms']-2.
            output=self.tensor(np.zeros((self.nt//5,self.worlds,27)))
            contact_samples=0
            motor_error=0.
            for step in range(self.nt):
                if self.lpf and step and step%5==0:
                    gx=gx+ref.ALPHA*(self.sensor_gyro()[:,0]-gx)
                if (step+3)%10==when:
                    cached=self.sensor_frame(gx)
                if step%10==when:
                    obs=torch.cat((cached[:,:6],commands[:,step//10],cached[:,6:],last_action),dim=1).clamp(-100.,100.)
                    history=torch.cat((history[:,1:],obs[:,None]),dim=1)
                    last_action=self.policy.act_inference(obs,history.flatten(1))[0].clamp(-100.,100.)
                aqueue.append(last_action);aqueue.pop(0)
                if step%5==0:
                    delayed=aqueue[-16]
                    a=torch.where(disp,aqueue[-1][:,[0,1,3,4]],delayed[:,[0,1,3,4]])
                    ht=(self.nominal+.5*a).clamp(self.center-3.14,self.center+3.14)
                    wh=(10.*delayed[:,[2,5]]).clamp(-150.,150.)
                    held=torch.cat(((20.*(ht-self.q[:,self.jq[:4]])-self.v[:,self.jv[:4]]).clamp(-40.,40.),
                                    (.1*(wh-self.v[:,self.jv[4:]])).clamp(-3.9,3.9)),dim=1)
                    self.mw.kinematics(self.gm,self.gd)
                    row=self.sample(self.q[:,self.jq[:4]],self.v[:,self.jv],torch.cat((ht,wh),dim=1),held,gx)
                    output[step//5,:,:19]=torch.cat((row[:,ref.TRACE['hip']],row[:,ref.TRACE['velocity']],
                         row[:,ref.TRACE['leg']],self.sensor_euler(),self.sensor_gyro(),
                         row[:,ref.TRACE['hip_to_wheel']],row[:,ref.TRACE['gyro_filtered_x']]),dim=1)
                    output[step//5,:,23:27]=held[:,:4]
                motor.append(held[:,:4]);motor.pop(0)
                front=torch.lerp(motor[-1-delays[0]],motor[-2-delays[0]],frac[0])
                rear=torch.lerp(motor[-1-delays[1]],motor[-2-delays[1]],frac[1])
                y=y+alpha*(torch.where(axes,front,rear)-y)
                torque[:,:4]=torch.where(disp,y,held[:,:4])
                wheels.append(held[:,4:]);wheels.pop(0)
                w=torch.lerp(wheels[-3],wheels[-4],delay);v=self.v[:,self.jv[4:]]
                torque[:,4:]=torch.where(w*v>0.,w*((free-abs(v))/(free-high)).clamp(0.,1.),w)
                if step%5==0:
                    output[step//5,:,19:23]=torque[:,:4]
                wp.capture_launch(capture.graph,stream=self.warp_stream)
                if receipt and step in (500,1700,3500):
                    contact_samples+=self.contact_receipt()
                    motor_error=max(motor_error,float(abs(self.actuator_force[:,self.motors]-torque).max()))
            assert motor_error<1e-5
            trace=output.cpu().numpy().reshape(self.nt//5,self.population,self.windows,-1)
            bad=self.status.cpu().numpy().reshape(self.population,self.windows)
            proof=dict(backend='mujoco_warp_gpu',worlds=self.worlds,actual_contact_parameter_matches=contact_samples,
                       live_motor_torque_max_error_nm=motor_error,model_options=params,
                       closure_peak_mm=(self.worst_gap.cpu().numpy().reshape(self.population,self.windows)*1000).tolist(),
                       invalid_warp_worlds=int((bad!=0).sum()),optimizer_updates=0)
            return trace,bad,proof
