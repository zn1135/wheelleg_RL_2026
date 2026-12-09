"""Frozen parking plant with optional in-memory driveline and contact probes."""
from types import SimpleNamespace
from unittest.mock import patch

import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from scripts.agent.real2sim import antishake4000_parking_gpu as park


ref = park.ref
FROZEN = park.frozen
FREQ = (.85, 1.65)
HEIGHT = .18648
BASE_WHEEL = .10129098634334328


@wp.kernel
def update_actuator_response(
    ctrl: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), state: wp.array2d(dtype=float),
    coefficients: wp.array2d(dtype=float), motors: wp.array(dtype=int), wheel_dofs: wp.array(dtype=int),
    tick: wp.array(dtype=int), requests: wp.array2d(dtype=float), history: wp.array3d(dtype=float),
    fraction: float,knee: float,no_load: float,
):
    w = wp.tid()
    k = tick[w]
    ha = coefficients[w, 0]
    wa = coefficients[w, 1]
    gain = coefficients[w, 2]
    if ha < 1.0:
        for axis in range(4):
            requested = ctrl[w, motors[axis]]
            prior = state[w, axis]
            applied = requested
            if k > 0:
                applied = prior + ha * (requested - prior)
            state[w, axis] = applied
            ctrl[w, motors[axis]] = applied
    if wa < 1.0 or gain != 1.0:
        for side in range(2):
            history[w, k % 4, side] = requests[w, side]
            low = history[w, (k+2) % 4, side]
            earlier = history[w, (k+1) % 4, side]
            requested = low + fraction * (earlier - low)
            prior = state[w, side+4]
            response = requested
            if k > 0 and wa < 1.0:
                response = prior + wa * (requested - prior)
            state[w, side+4] = response
            applied = response * gain
            omega = qvel[w,wheel_dofs[side]]
            if applied * omega > 0.0:
                applied *= wp.clamp((no_load-wp.abs(omega))/(no_load-knee),0.0,1.0)
            ctrl[w, motors[side+4]] = applied
    tick[w] = k+1


class MechanismReplay(park.ParkingReplay):
    def __init__(self, d, w, settings, policy, control, drive, age, static):
        # geom_solref is batched only for this diagnostic instance.
        with patch.object(FROZEN.base, 'CHANGED', (*FROZEN.base.CHANGED,'geom_solref')):
            super().__init__(d,w,settings,policy,control,drive,age,static=static)
        self.probes = [v.get('probe') for v in settings]
        self.trace_ticks = 0
        if any(x is not None for x in self.probes):
            t = np.arange(self.nt//5)*.005
            ramp = np.clip((t-4.)/1.0,0.,1.)
            # Start perturbation after settling and ramp over one second.
            v = np.column_stack([ramp*x['amp_m_s']*np.sin(2*np.pi*x['hz']*(t-4.)) for x in self.probes])
            self.probe_target = self.tensor(v/.0525)
            self.wheel_sign = self.tensor([1.,-1.])

    def deploy(self):
        plant,fields,wheel,details = super().deploy()
        contact_geoms = [i for i in range(self.model.ngeom)
                         if self.model.geom_contype[i] and
                         (i == self.model.geom('terrain').id or self.model.geom_bodyid[i] in self.wheel_bodies)]
        assert len(contact_geoms) == 3
        coefficients=[]
        for i,c in enumerate(self.candidates):
            friction = c.get('wheel_friction_nm',BASE_WHEEL)
            hip_friction = self.static_tau*c.get('hip_friction_scale',1.)
            gt = c.get('contact_tau_ms',20.)/1000.
            self.model_fields['dof_frictionloss'][i,self.jv[4:]] = friction
            self.model_fields['dof_frictionloss'][i,self.jv[:4]] = self.tensor(hip_friction)
            self.model_fields['geom_solref'][i,contact_geoms,0] = gt
            tau=c.get('wheel_tau_ms',0.)
            hip_tau=c.get('hip_extra_tau_ms',0.)
            gain=c.get('wheel_gain',1.)
            alpha=lambda t:float(-np.expm1(-1./t)) if t else 1.
            coefficients.append([alpha(hip_tau),alpha(tau),gain])
            details[i].update(wheel_friction_nm=friction,hip_friction_nm=hip_friction.tolist(),
                              wheel_added_tau_ms=tau,hip_added_tau_ms=hip_tau,
                              wheel_diagnostic_gain=gain,contact_solref_timeconst_ms=gt*1000.)
        self.mw.set_const(self.gm,self.gd,restore=False)
        if any(row != [1.,1.,1.] for row in coefficients):
            # Match the production order: delayed request, lag/gain, positive-power rolloff.
            state = torch.zeros((self.worlds,6),device=self.device)
            tick = torch.zeros(self.worlds,dtype=torch.int32,device=self.device)
            params = self.tensor(coefficients)
            actuators = self.tensor(self.motors,torch.int32)
            wheel_dofs = self.tensor(self.jv[4:],torch.int32)
            self.latest_wheel_request=torch.zeros((self.worlds,2),device=self.device)
            t0=int(self.t0[0])
            seed=np.zeros((4,2),'f4')
            if not self.static:
                for q in (-3,-2,-1):
                    seed[q % 4]=self.d['pd'][ref.previous(self.d['control_us'],t0+q*1000),4:]
            history=self.tensor(np.broadcast_to(seed,(self.worlds,4,2)).copy())
            storage=(state,params,actuators,wheel_dofs,tick,self.latest_wheel_request,history)
            self.response_storage=storage
            params_wp=[self.gd.ctrl,self.gd.qvel,*map(wp.from_torch,storage),
                       wheel['request_delay_ms']-2.,*wheel['positive_power_rolloff_rad_s']]

            def step(gm,gd):
                wp.launch(update_actuator_response,self.worlds,params_wp,stream=self.warp_stream)
                mw.step(gm,gd)

            self.mw=SimpleNamespace(reset_data=mw.reset_data, forward=mw.forward, kinematics=mw.kinematics, step=step)
        return plant,fields,wheel,details

    def trace_row(self,ht,wt,held,obs_pitch):
        if hasattr(self,'probe_target'):
            excitation=self.probe_target[self.trace_ticks,:,None]*self.wheel_sign
            wt.add_(excitation).clamp_(-150.,150.)
            held[:,4:]=(.1*(wt-self.v[:,self.jv[4:]])).clamp(-3.9,3.9)
        if hasattr(self,'latest_wheel_request'):
            self.latest_wheel_request.copy_(held[:,4:])
        self.trace_ticks += 1
        return super().trace_row(ht,wt,held,obs_pitch)


def simulate(inputs,window,settings,static=False):
    d,_,policy,control,drive,age=inputs
    print('GPU start',window['number'],len(settings),[x['label'] for x in settings],flush=True)
    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Training forbidden')), \
         patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('Training forbidden')):
        trace,receipt=MechanismReplay(d,window,settings,policy,control,drive,age,static).run()
    assert receipt['backend']=='mujoco_warp_gpu' and not any(receipt['warp_status'])
    assert receipt['optimizer_updates']==0 and np.isfinite(trace).all()
    wheel_max=float(abs(trace[:,:,8:10]).max())
    receipt.update(wheel_peak_rad_s=wheel_max, response_path='1 ms delayed request, lag/gain, then positive-power rolloff',
                   optimizer_updates=0)
    print('GPU done',receipt['physical_steps_total'],max(receipt['closure_peak_mm']),flush=True)
    return trace,receipt


def controlled(inputs,frequencies=FREQ,amplitudes=(.10,.18)):
    d,real,*_=inputs
    copied=dict(real['windows']['4'])
    copied['start_h7_us']=copied['settled_first_h7_us']
    w=park.window_plan(d,copied,0.)
    w.update(number='frequency_probe',duration_ms=24000)
    settings=[dict(label=f'{hz:.2f}Hz {amp:+.2f}m/s',height_m=HEIGHT,probe=dict(hz=hz,amp_m_s=amp))
              for hz in frequencies for mag in amplitudes for amp in (mag,-mag)]
    traces,receipt=simulate(inputs,w,settings,static=True)
    return traces,settings,receipt


def singles():
    return [dict(label='baseline',factor='baseline')]+[
        dict(label=f'{factor} {v:g}',factor=factor,**{factor:v})
        for factor,values in (
            ('wheel_friction_nm',(.25,.40,.60,.80)),
            ('wheel_tau_ms',(20.,40.,70.,100.)),
            ('wheel_gain',(.5,.7,.85)),
            ('contact_tau_ms',(10.,40.)),
            ('hip_friction_scale',(.50,1.50)),
            ('hip_extra_tau_ms',(20.,40.)),
        ) for v in values]


def paired_candidates():
    return [dict(label=f'wheel friction {f:.2f} + tau {t:g}',factor='friction_x_tau',
                 wheel_friction_nm=f,wheel_tau_ms=t)
            for f in (.25,.40) for t in (40.,70.)]
