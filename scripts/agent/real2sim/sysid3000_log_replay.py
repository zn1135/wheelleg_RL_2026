"""Frozen old-car plants for offline replay of the SYSID-3000 field log."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import warp as wp

from scripts.agent.real2sim import id_walk6838_pace_2_baseline as base
from scripts.agent.real2sim import validate_three_real_logs_closed_loop as ref
from scripts.agent.real2sim.sysid_1710_replay import MASS

DT = .001
PLANTS = ('nominal', 'mass1710_refit180_full', 'mass1710_refit180_com21_stage0')


class FieldReplay(ref.LogReplay):
    def __init__(self, data, windows, policy, control, drive, sensor_age_ms, probe=False):
        self.geometry = ref.Geometry()
        self.d, self.windows_cfg, self.lpf = data, windows, False
        self.probe = probe
        # In the mechanical probe, two opposite perturbations flank each input axis.
        self.variants = ('real_plant_stage0',)*5 if probe else ('nominal','real_plant_full','real_plant_stage0')
        self.nt = max(round(w['duration_s']/DT) for w in windows)
        self.t0 = np.asarray([w['start_board_us'] for w in windows],dtype=np.int64)
        self.mi = np.asarray([w['first_model_row'] for w in windows])
        self.phase = np.rint((data['model_us'][self.mi]-self.t0)/1000).astype(int)
        assert np.ptp(self.phase)==0 and 0<=self.phase[0]<10,self.phase
        self.sensor_age_ms = sensor_age_ms
        self.drive = np.asarray(drive)
        n = len(windows)
        stub = SimpleNamespace(geometry=self.geometry,windows=windows,targets=np.zeros((1,n,6)),
                               commands=np.zeros((1,n,3)),policy_phase=np.zeros(n,dtype=np.int64))
        make_model = base.make_model

        def plant_model(dt):
            model = make_model(dt)
            for side in ('left','right'):
                num = model.actuator(side+'_gas_spring_motor').id
                model.actuator_ctrlrange[num] = model.actuator_forcerange[num] = [0.,250.]
            return model

        with patch.object(base,'make_model',plant_model):
            base.Replay.__init__(self,stub,len(self.variants),DT,policy,control)
        self.actuator_force = wp.to_torch(self.gd.actuator_force)
        self.static_tau = np.array([1.66,1.54,1.29,1.10])
        self.tau_c = .55*self.static_tau
        self.start_states = [ref.grounded_pose(data,w,self.geometry) for w in windows]

    def deploy(self):
        plant, fields, wheel = self.deploy_plant()
        geometry = self.model
        base_mass = geometry.body_mass[self.base]
        share = []
        for i, key in enumerate(self.variants):
            ids = slice(i*self.windows,(i+1)*self.windows)
            mass = MASS if key!='nominal' else 0.
            com_x = .021 if key=='real_plant_stage0' else 0.
            ratio = (base_mass+mass)/base_mass
            self.model_fields['body_mass'][ids,self.base] = base_mass+mass
            self.model_fields['body_inertia'][ids,self.base] = self.tensor(geometry.body_inertia[self.base]*ratio)
            self.model_fields['body_ipos'][ids,self.base] = self.tensor(geometry.body_ipos[self.base]+[com_x,0.,0.])
            if key!='nominal':
                plant[ids,6] = 250.
            share.append(dict(total_mass_kg=float(geometry.body_mass.sum()+mass),base_inertia_scale=ratio,
                              com_x_offset_m=com_x,spring_cap_n=float(plant[ids.start,6])))
        self.mw.set_const(self.gm,self.gd,restore=False)
        return plant, fields, wheel, share

    def run(self):
        with torch.inference_mode(),torch.cuda.stream(self.stream),wp.ScopedStream(self.warp_stream):
            self.stream.wait_stream(torch.cuda.default_stream())
            plant,fields,wheel,share = self.deploy()
            self.mw.reset_data(self.gm,self.gd)
            self.q.copy_(self.repeat(np.stack([s[0] for s in self.start_states])))
            self.v.copy_(self.repeat(np.stack([s[1] for s in self.start_states])))
            self.mw.forward(self.gm,self.gd)
            self.worst_gap.zero_(); self.worst_knee.zero_(); self.status.zero_()
            torque = self.tensor(np.zeros((self.worlds,6)))
            extra = self.tensor(np.zeros((self.worlds,4)))
            indices = [self.tensor(x,torch.int32) for x in (self.sq,self.sv,self.springs,self.motors,self.jv[:4])]
            args = [self.gd.qpos,self.gd.qvel,self.gd.ctrl,self.gd.qfrc_applied,wp.from_torch(torque),wp.from_torch(plant),
                    *map(wp.from_torch,indices),wp.from_torch(extra)]
            with wp.ScopedCapture(stream=self.warp_stream) as capture:
                wp.launch(ref.plant_controls,self.worlds,args,stream=self.warp_stream)
                self.mw.step(self.gm,self.gd)
                wp.launch(ref.check_state,self.worlds,self.launch_checks,stream=self.warp_stream)

            d, t0 = self.d, self.t0
            middle = self.mi[None,:]+np.arange(self.nt//10)[:,None]
            stop = np.array([np.searchsorted(d['model_us'],w['end_board_us'])-1 for w in self.windows_cfg])
            cmd = self.repeat(d['obs'][np.minimum(middle,stop[None,:]),6:9].transpose(1,0,2))
            history = self.repeat(d['history'][self.mi-1].reshape(-1,5,25))
            action = self.repeat(d['action'][self.mi-1]).clamp(-100.,100.)
            action_ring = [self.repeat(d['action'][ref.previous(d['model_us'],t0+i*1000)]).clamp(-100.,100.)
                           for i in range(-16,0)]
            sens = [self.historical_sensor(t0+i*1000) for i in range(-self.sensor_age_ms-1,0)]
            steps = np.floor(self.drive[:,0]).astype(int)
            frac = self.drive[:,0]-steps
            hist = [self.repeat(d['pd'][ref.previous(d['control_us'],t0+i*1000)])
                    for i in range(-max(steps)-2,0)]
            held = hist[-1]
            hips = [x[:,:4] for x in hist]
            wheels = [x[:,4:] for x in hist[-4:]]
            y = self.repeat(d['hip_feedback'][ref.previous(d['feedback_us'],t0-1)]*ref.SIGN[:4])
            alpha = self.tensor(-np.expm1(-1./self.drive[:,1])[[0,1,0,1]])
            groups = self.tensor([0,1,0,1],torch.long)
            hidx = [0,1,3,4]
            enabled = self.tensor(np.repeat([x!='nominal' for x in self.variants],self.windows),torch.bool)[:,None]
            lag = self.tensor(np.repeat([x=='real_plant_stage0' for x in self.variants],self.windows),torch.bool)[:,None]
            pos,free = wheel['positive_power_rolloff_rad_s']
            trace = self.tensor(np.zeros((self.nt//5,self.worlds,27)))
            probes = None
            if self.probe:
                t = np.arange(self.nt)*DT
                f = np.arange(8.,12.01,.5)
                wave = .12*np.sin(2*np.pi*t[:,None]*f + np.arange(len(f))**2).sum(axis=1)*np.minimum(t/.3,1.)
                pattern = np.array([[0,0,0,0],[.5,0,.5,0],[-.5,0,-.5,0],[0,.5,0,.5],[0,-.5,0,-.5]])
                probes = self.tensor(wave[:,None,None]*np.repeat(pattern,self.windows,axis=0))
            for k in range(self.nt):
                sens.append(self.obs_sensors(self.v[:,3])); sens.pop(0)
                if k%10==self.phase[0]:
                    sensor = torch.where(enabled,sens[-1-self.sensor_age_ms],sens[-1])
                    obs = torch.cat((sensor[:,:6],cmd[:,k//10],sensor[:,6:],action),dim=1).clamp(-100.,100.)
                    history = torch.cat((history[:,1:],obs[:,None]),dim=1)
                    action = self.policy.act_inference(obs,history.flatten(1))[0].clamp(-100.,100.)
                action_ring.append(action); action_ring.pop(0)
                if k%5==0:
                    old = torch.where(enabled,action_ring[-16],action_ring[-1])
                    h = torch.where(lag,action[:,hidx],old[:,hidx])
                    ht=(self.nominal+.5*h).clamp(self.center-3.14,self.center+3.14)
                    wt=(10.*old[:,[2,5]]).clamp(-150.,150.)
                    held=torch.cat(((20.*(ht-self.q[:,self.jq[:4]])-self.v[:,self.jv[:4]]).clamp(-40.,40.),
                                    (.1*(wt-self.v[:,self.jv[4:]])).clamp(-3.9,3.9)),dim=1)
                    self.mw.kinematics(self.gm,self.gd)
                    row=self.sample(self.q[:,self.jq[:4]],self.v[:,self.jv],torch.cat((ht,wt),1),held,self.v[:,3])
                    drow=trace[k//5]
                    drow[:,:19]=torch.cat([row[:,ref.TRACE[name]] for name in
                                          ('hip','velocity','leg','roll_pitch','gyro','hip_to_wheel','gyro_filtered_x')],1)
                    drow[:,23:27]=held[:,:4]
                hips.append(held[:,:4]); hips.pop(0)
                queued=torch.stack([torch.lerp(hips[-1-s],hips[-2-s],f) for s,f in zip(steps,frac,strict=True)],1)
                queued=queued[:,groups,torch.arange(4,device=self.device)]
                y=y+alpha*(queued-y)
                torque[:,:4]=torch.where(lag,y,held[:,:4])
                if probes is not None:
                    torque[:,:4].add_(probes[k])
                wheels.append(held[:,4:]); wheels.pop(0)
                w=torch.lerp(wheels[-3],wheels[-4],wheel['request_delay_ms']-2.)
                v=self.v[:,self.jv[4:]]
                torque[:,4:]=torch.where(enabled,torch.where(w*v>0.,w*((free-abs(v))/(free-pos)).clamp(0.,1.),w),held[:,4:])
                if k%5==0:
                    trace[k//5,:,19:23]=torque[:,:4]
                wp.capture_launch(capture.graph,stream=self.warp_stream)
            self.stream.synchronize()
            assert torch.isfinite(trace).all()
            return trace.cpu().numpy().reshape(self.nt//5,self.population,self.windows,27),dict(
                model=share, backend='mujoco_warp_gpu',fields=fields,policy_phase_ms=int(self.phase[0]),
                sensor_age_ms=self.sensor_age_ms,closure_peak_mm=(self.worst_gap*1000).cpu().tolist(),
                status=self.status.cpu().numpy().reshape(self.population,self.windows).tolist(),
                initial=[s[2] for s in self.start_states],optimizer_updates=0)
