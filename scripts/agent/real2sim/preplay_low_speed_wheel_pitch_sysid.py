"""In-memory CUDA rehearsal for the old-car low-speed wheel/pitch collection."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from scripts.agent.real2sim import antishake4000_parking_gpu as park
from scripts.agent.real2sim import diagnose_parking_085hz_mechanism as previous
from scripts.agent.real2sim.check_low_speed_wheel_pitch_capture import h1, reversal_count

OUT = Path('artifacts/real2sim/20261209-wheel-pitch-sysid-prep')
FREQUENCIES = (.5, .85, 1.2, 1.65)
RADIUS = .0525
FS = 200


@wp.kernel
def ground_safety(q: wp.array2d(dtype=float), knee: wp.array(dtype=int),
                  limits: wp.array2d(dtype=float), safety: wp.array2d(dtype=float)):
    w = wp.tid()
    r = q[w, 3]
    x = q[w, 4]
    y = q[w, 5]
    z = q[w, 6]
    pitch = wp.asin(wp.clamp(2.0*(r*y-z*x), -1.0, 1.0))
    roll = wp.atan2(2.0*(r*x+y*z), 1.0-2.0*(x*x+y*y))
    safety[w, 0] = wp.max(safety[w, 0], wp.abs(pitch))
    safety[w, 1] = wp.max(safety[w, 1], wp.abs(roll))
    safety[w, 2] = wp.min(safety[w, 2], q[w, 2])
    for i in range(2):
        angle = q[w, knee[i]]
        safety[w, 3] = wp.min(safety[w, 3], wp.min(angle-limits[i, 0], limits[i, 1]-angle))


TRACE = (*park.FIELDS, 'injection_m_s', 'wheel_preclip_l_nm', 'wheel_preclip_r_nm',
         'wheel_applied_l_nm', 'wheel_applied_r_nm', 'pitch_rate_rad_s',
         *(f'hip_{field}_{joint}' for field in ('pos_rad','req_nm','applied_nm')
           for joint in ('lf','lr','rf','rr')))


class Ground(park.ParkingReplay):
    def __init__(self, data, window, settings, policy, control, drive, age):
        super().__init__(data, window, settings, policy, control, drive, age, static=True)
        t = np.arange(self.nt//5)/FS
        ramp = np.clip(np.minimum(t-5., 28.-t),0.,1.)
        self.wave = self.tensor(np.column_stack([
            ramp*s['amp']*np.sin(2*np.pi*s['hz']*(t-5.)) for s in settings]))
        self.sign = self.tensor([1.,-1.])
        self.safety = self.tensor(np.tile([0.,0.,np.inf,np.inf], (self.worlds,1)))
        self.capture = self.tensor(np.zeros((len(t),self.worlds,len(TRACE)-len(park.FIELDS))))
        self.index = 0

    def command_series(self):
        series = super().command_series()
        t = self.tensor(np.arange(self.nt//10)*.01)
        blend = ((t-1.)/3.).clamp(0.,1.)
        for i, cfg in enumerate(self.candidates):
            if cfg.get('ramp_height',True):
                series[:,i,2] = 5.*(.18648+blend*(cfg['height_m']-.18648))
        return series

    def deploy(self):
        plant, fields, wheel, details = super().deploy()
        args = [self.gd.qpos, wp.from_torch(self.tensor(self.kq,torch.int32)),
                wp.from_torch(self.knee_range), wp.from_torch(self.safety)]
        self._safety_args = args
        self.actual_force = wp.to_torch(self.gd.actuator_force)

        def step(model, data):
            mw.step(model, data)
            wp.launch(ground_safety, self.worlds, args, stream=self.warp_stream)

        self.mw = SimpleNamespace(reset_data=mw.reset_data, forward=mw.forward,
                                  kinematics=mw.kinematics, step=step)
        return plant, fields, wheel, details

    def trace_row(self, ht, wt, held, obs_pitch):
        perturbation = self.wave[self.index]
        wt.add_(perturbation[:, None]*self.sign/RADIUS).clamp_(-150.,150.)
        preclip = .1*(wt-self.v[:,self.jv[4:]])
        held[:,4:] = preclip.clamp(-3.9,3.9)
        self.capture[self.index] = torch.column_stack((
            perturbation, preclip, self.actual_force[:,self.motors[4:]], self.v[:,4],
            self.q[:,self.jq[:4]], held[:,:4], self.actual_force[:,self.motors[:4]]))
        self.index += 1
        return super().trace_row(ht, wt, held, obs_pitch)


def ground(out, cold=False):
    data, real, policy, control, drive, age = park.gpu_inputs(previous.PREVIOUS)
    recorded_age = age
    age = 3
    anchor = dict(real['windows']['4'])
    anchor['start_h7_us'] = anchor['settled_first_h7_us']
    window = park.window_plan(data,anchor,0.)
    window.update(number='wheel-pitch-sysid', duration_ms=31000)
    settings = [dict(height_m=h, hz=f, amp=a,ramp_height=not cold) for h in (.18648,.26) for f in FREQUENCIES
                for a in (.025,-.025,.05,-.05,.10,-.10,.15,-.15)]
    settings += [dict(height_m=h, hz=.85, amp=0.,ramp_height=not cold) for h in (.18648,.26)]
    run = Ground(data,window,settings,policy,control,drive,age)
    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Zero training updates')), \
         patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('Zero training updates')):
        trace, receipt = run.run()
    trace = np.concatenate((trace,run.capture.cpu().numpy()),axis=-1)
    safety = run.safety.cpu().numpy()
    assert np.isfinite(trace).all() and np.isfinite(safety).all() and not any(receipt['warp_status'])
    main = slice(6*FS,26*FS)
    rows = []
    for i, cfg in enumerate(settings):
        p, r, z, knee = safety[i]
        p,r,knee = map(np.rad2deg,(p,r,knee))
        m = dict(zip(TRACE,trace[:,i].T,strict=True))
        request = (m['wheel_request_l_nm']-m['wheel_request_r_nm'])/2
        applied = (m['wheel_applied_l_nm']-m['wheel_applied_r_nm'])/2
        cols = dict(target=m['target_v_m_s'],wheel=m['roll_v_m_s'],body=m['base_vx_m_s'],
                    pitch=m['pitch_imu_deg'],pitch_rate=m['pitch_rate_rad_s'],request=request,applied=applied)
        cols.update({key: m[key] for key in TRACE if key.startswith('hip_') and key!='hip_height_m'})
        routes = {f'injection_to_{k}': h1(m['injection_m_s'][main],y[main],cfg['hz']) for k,y in cols.items()} if cfg['amp'] else {}
        if cfg['amp']:
            routes.update({f'applied_to_{k}_apparent':h1(applied[main],y[main],cfg['hz']) for k,y in cols.items() if k not in ('request','applied')})
        peak = float(np.max(np.abs([m['wheel_preclip_l_nm'],m['wheel_preclip_r_nm']])))
        fell = bool(max(p,r)>=60. or z<=.08)
        measured_coherence = min((routes[f'injection_to_{y}']['coherence'] for y in ('applied','wheel','pitch','pitch_rate'))) if cfg['amp'] else 0.
        base_x = np.r_[0.,np.cumsum(m['base_vx_m_s'][:-1])/FS]
        rows.append(dict(**cfg, pitch_peak_deg=float(p), roll_peak_deg=float(r), base_min_m=float(z),
                         knee_min_margin_deg=float(knee), fell=fell, wheel_preclip_peak_nm=peak,
                         wheel_dispatched_peak_nm=float(np.max(np.abs([m['wheel_request_l_nm'],m['wheel_request_r_nm']]))),
                         min_coherence=measured_coherence, closure_peak_mm=receipt['closure_peak_mm'][i],
                         forward_abs_travel_from_start_m=float(np.max(abs(base_x))),
                         safe=bool(not fell and p<=5. and knee>0. and peak<3.9), response=routes))
    name = 'ground-cold' if cold else 'ground'
    np.savez_compressed(out/f'{name}-traces.npz',trace=trace,fields=TRACE,time_s=np.arange(len(trace))/FS)
    write(out/f'{name}.json',dict(checkpoint_sha256=park.original.WEIGHT_SHA, receipt=receipt, rows=rows, real_anchor_logged_age_rounded_ms=recorded_age,
                                score_window_s=[6,26], prep_height_ramp_s=None if cold else [1,4],
                                injection_path='after policy wheel action FIFO, before velocity PD and final limit, +/- mirrored'))


@wp.kernel
def rotor_control(ctrl: wp.array2d(dtype=float), vel: wp.array2d(dtype=float),
                  wave: wp.array2d(dtype=float), history: wp.array2d(dtype=float),
                  params: wp.array2d(dtype=float), tick: wp.array(dtype=int),
                  trip: wp.array(dtype=int), state: wp.array3d(dtype=float),
                  fraction: float, knee: float, free: float):
    w = wp.tid()
    k = tick[w]
    for axis in range(2):
        if wp.abs(vel[w,axis]) >= 8.0:
            trip[w] = 1
    for axis in range(2):
        i = 4*axis
        if k % 5 == 0:
            cmd = wave[k//5,w]
            if params[w, 3] > 0.5:
                cmd = wp.clamp(0.1*(cmd-vel[w,axis]*params[w,axis]),-0.18,0.18)
            history[w,i+k%4] = cmd*params[w,axis]
        else:
            history[w,i+k%4] = history[w,i+(k+3)%4]
        delayed = wp.lerp(history[w,i+(k+2)%4],history[w,i+(k+1)%4],fraction)
        requested = history[w,i+k%4]
        applied = params[w,2]*delayed
        if applied*vel[w,axis]>0.0:
            applied *= wp.clamp((free-wp.abs(vel[w,axis]))/(free-knee),0.0,1.0)
        ctrl[w,axis] = applied
        if trip[w]!=0:
            ctrl[w,axis] = 0.0
        if k%5==0:
            state[k//5,w,axis*3] = requested
            state[k//5,w,axis*3+1] = ctrl[w,axis]
            state[k//5,w,axis*3+2] = vel[w,axis]
    tick[w] = k+1


def bench(out, initial=False):
    from xml.etree import ElementTree as ET

    files = Path('resources/robots/chuanliantui_new_1/mjlab')
    wheel = json.loads((files/'wheel_fitted_g1_symmetric.json').read_text())
    source = ET.parse(files/'chuanliantui.xml')
    root = ET.Element('mujoco')
    ET.SubElement(root,'option',timestep='.001',gravity='0 0 0',integrator='implicitfast')
    world = ET.SubElement(root,'worldbody')
    drive = ET.SubElement(root,'actuator')
    for axis,name in enumerate(('lfwheel','rfwheel')):
        body = ET.SubElement(world,'body',name=name,pos=f'0 {axis} 0')
        origin = source.find(f'.//body[@name="{name}"]')
        ET.SubElement(body,'inertial',**origin.find('inertial').attrib)
        fields = {f:str(wheel[f][axis]) for f in ('armature','damping','frictionloss')}
        ET.SubElement(body,'joint',name=name,type='hinge',axis=origin.find('joint').get('axis'),**fields)
        ET.SubElement(drive,'motor',name=f'{name}_drive',joint=name,gear='1',ctrlrange='-3.9 3.9')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    variants = dict(nominal=(1.,1.,1.), dry_plus25=(1.25,1.,1.), damping_x3=(1.,3.,1.), gain_085=(1.,1.,.85))
    axes = dict(left=(1.,0.),right=(0.,-1.),pair=(1.,-1.))
    programs = [('ramp',0.)]+[(mode,f) for mode in ('reversing','one_direction') for f in (*FREQUENCIES,2.5)]
    settings = [(mode,f,axis,var) for mode,f in programs for axis in axes for var in variants]
    t = np.arange(31*FS)/FS
    envelope = np.clip(np.minimum(t-5.,28.-t),0.,1.)
    waves = []
    for mode,f,_,_ in settings:
        if mode=='ramp':
            wave = np.interp(t,[0,2,3.6,5.2,8,9.6,11.2,31],[0,0,.16,0,0,-.16,0,0])
        elif mode=='reversing':
            amplitude = .15 if f==2.5 and not initial else .13
            wave = envelope*amplitude*np.sin(2*np.pi*f*(t-5.))
        else:
            wave = envelope*(2.5+.8*np.sin(2*np.pi*f*(t-5.)))
        waves.append(wave)
    wave = np.stack(waves,axis=1)
    with wp.ScopedDevice('cuda:0'):
        gm = mw.put_model(model,batch_sizes={'dof_frictionloss':len(settings),'dof_damping':len(settings)})
        gd = mw.put_data(model,mujoco.MjData(model),nworld=len(settings))
        for field,index in (('dof_frictionloss',0),('dof_damping',1)):
            getattr(gm,field).assign(np.array([np.asarray(wheel[field[4:]])*variants[v][index]
                                             for _,_,_,v in settings],dtype='f4'))
        mw.set_const(gm,gd,restore=False)
        tr = wp.zeros((len(t),len(settings),6),dtype=float)
        trip = wp.zeros(len(settings),dtype=int)
        params = np.array([(*axes[ax],variants[v][2],mode=='one_direction') for mode,_,ax,v in settings],dtype='f4')
        args = [gd.ctrl,gd.qvel,wp.array(wave.astype('f4')),
                wp.zeros((len(settings),8),dtype=float),wp.array(params),wp.zeros(len(settings),dtype=int),
                trip,tr,wheel['request_delay_ms']-2.,*wheel['positive_power_rolloff_rad_s']]
        with wp.ScopedCapture() as capture:
            wp.launch(rotor_control,len(settings),args)
            mw.step(gm,gd)
        for _ in range(len(t)*5):
            wp.capture_launch(capture.graph)
        result, trips, status = tr.numpy(),trip.numpy(),gd.overflow.numpy()
        gpu = wp.get_device('cuda:0').name
    assert np.isfinite(result).all() and not np.any(status)
    main = slice(6*FS,26*FS)
    rows = []
    for i,(mode,f,axis,var) in enumerate(settings):
        for side,s in enumerate(axes[axis]):
            if not s:
                continue
            req,tau,v = result[:,i,side*3:side*3+3].T*s
            peak = float(np.max(abs(req)))
            row = dict(mode=mode,hz=f,axis=axis,side=side,variant=var,guard_hit=bool(trips[i]),request_peak_nm=peak,
                       wheel_peak_rad_s=float(np.max(abs(v))),wheel_torque_limit_margin_nm=3.9-peak)
            if mode=='ramp':
                row['first_exit_request_nm'] = [next((float(req[j]) for j in range(lo*FS,hi*FS) if sign*v[j]>.4),None)
                                                for lo,hi,sign in ((2,6,1),(8,12,-1))]
            else:
                row.update(reversals=reversal_count(v[main],.4),
                           wheel_mean_rad_s=float(np.mean(v[main])),
                           wheel_min_rad_s=float(np.min(v[main])),wheel_max_rad_s=float(np.max(v[main])),
                           request_to_applied=h1(req[main],tau[main],f),
                           applied_to_wheel=h1(tau[main],v[main],f))
            rows.append(row)
    name = 'bench-initial013' if initial else 'bench'
    np.savez_compressed(out/f'{name}-traces.npz',trace=result,time_s=t,program=wave)
    write(out/f'{name}.json',dict(gpu=gpu,backend='mujoco_warp_gpu',worlds=len(settings),
          physical_steps_total=len(t)*5*len(settings),optimizer_updates=0,status_nonzero=int(np.count_nonzero(status)),
          grounds='none',rotor_model='fixed independent wheels, XML body inertia and frozen A0 wheel field values',
          coil_feedback='simulated applied actuator torque; no hardware current or calibration', wheel=wheel,
          variants=variants, settings=settings, rows=rows))


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('ground','ground-cold','bench','bench-initial013'))
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage.startswith('bench'):
        bench(args.output,initial=args.stage=='bench-initial013')
    else:
        ground(args.output,cold=args.stage=='ground-cold')


if __name__ == '__main__':
    main()
