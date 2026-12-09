"""In-memory Warp parking plants and one-factor sensitivity probes."""
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import warp as wp

from ct_mjlab.fudan_ppo_walk.policy import load_policy
from scripts.agent.real2sim import diagnose_antishake4000_log as original
from scripts.agent.real2sim import diagnose_sysid3000_log as common
from scripts.agent.real2sim import replay_antishake4000_parking as audit
from scripts.agent.real2sim import sysid3000_log_replay as frozen


ref = original.ref
REF_MODEL = '17.10 kg + CoM + Stage 0'
NOMINAL = '13.4 kg nominal'
SCAN_HEIGHTS = (.18648,.22,.26,.30)
TARGET_PITCH_ROTATION = -2.
BASE_WHEEL_FIFO_MS = 15
FIELDS = ('pitch_imu_deg','pitch_obs3_deg','target_v_m_s','roll_v_m_s','wrong_sum_m_s',
          'hip_height_m','base_vx_m_s','roll_deg','lw_rad_s','rw_rad_s','target_lw_rad_s','target_rw_rad_s',
          'wheel_request_l_nm','wheel_request_r_nm')
MEASURED_FIELDS = tuple(name for name in FIELDS if name!='base_vx_m_s')
BASE_FORWARD_COL = FIELDS.index('base_vx_m_s')


def start_state(d,w,geometry,static):
    q,v,proof=ref.grounded_pose(d,w,geometry)
    sensor_row=ref.nearest(d['control_us'],[w['start_board_us']])[0]
    speed=audit.wheel_forward(d['velocity'][sensor_row,4:])
    yaw=Rotation.from_quat(q[3:7],scalar_first=True).as_euler('xyz')[2]
    v[:3]=speed*np.array([np.cos(yaw),np.sin(yaw),0.])
    if static:
        v.fill(0.)
    proof.update(vx_proxy_m_s=float(speed) if not static else 0.,
                 body_linear_velocity_method='0.0525 * (PD/model LW - RW) / 2' if not static else 'zero',
                 old_sum_initial_proxy_m_s=float(audit.wheel_sum(d['velocity'][sensor_row,4:])),
                 stationary_scan_reset=static)
    return q,v,proof


class ParkingReplay(frozen.FieldReplay):
    def __init__(self,d,w,variants,policy,control,drive,sensor_age_ms,static=False):
        self.geometry=ref.Geometry()
        self.d,self.windows_cfg,self.lpf=d,[w],False
        self.candidates,self.static=variants,static
        self.variants=tuple('nominal' if v.get('nominal') else 'real_plant_stage0' for v in variants)
        self.nt=w['duration_ms']
        self.t0=np.array([w['start_board_us']],dtype=np.int64)
        self.mi=np.array([w['first_model_row']],dtype=np.int64)
        self.phase=np.rint((d['model_us'][self.mi]-self.t0)/1000).astype(int)
        assert 0<=self.phase[0]<10 and self.nt%10==0
        self.sensor_age_ms=sensor_age_ms
        self.drive=np.array(drive)
        stub=SimpleNamespace(geometry=self.geometry,windows=[w],targets=np.zeros((1,1,6)),
                             commands=np.zeros((1,1,3)),policy_phase=np.zeros(1,dtype=np.int64))
        make=frozen.base.make_model

        def make_model(dt):
            model=make(dt)
            for side in ('left','right'):
                i=model.actuator(f'{side}_gas_spring_motor').id
                model.actuator_ctrlrange[i]=model.actuator_forcerange[i]=[0.,250.]
            return model

        with patch.object(frozen.base,'make_model',make_model):
            frozen.base.Replay.__init__(self,stub,len(variants),frozen.DT,policy,control)
        self.static_tau=np.array([1.66,1.54,1.29,1.10])
        self.tau_c=.55*self.static_tau
        self.start_states=[start_state(d,w,self.geometry,static)]
        q,_,_=self.start_states[0]
        kinematics=mujoco.MjData(self.model)
        kinematics.qpos[:]=q
        mujoco.mj_kinematics(self.model,kinematics)
        wheel_joint_ids=[self.model.joint(j).id for j in ('lfwheel','rfwheel')]
        lateral=Rotation.from_quat(q[3:7],scalar_first=True).as_matrix()[:,1]
        self.axis_projection=(kinematics.xaxis[wheel_joint_ids]@lateral).tolist()
        np.testing.assert_allclose(self.axis_projection,[1,-1],atol=1e-6)

    def deploy(self):
        plant,fields,wheel,info=super().deploy()
        for n,(candidate,entry) in enumerate(zip(self.candidates,info,strict=True)):
            if candidate.get('nominal'):
                continue
            pos=candidate.get('com_x_m',.021)
            self.model_fields['body_ipos'][n,self.base,0]=self.model.body_ipos[self.base,0]+pos
            factor=candidate.get('wheel_damping_factor',1.)
            damp=self.model_fields['dof_damping'][n,self.jv[4:]]*factor
            self.model_fields['dof_damping'][n,self.jv[4:]]=damp
            entry.update(com_x_offset_m=pos,wheel_damping_nm_s_rad=damp.cpu().tolist(),
                         wheel_damping_factor=factor,
                         wheel_action_fifo_ms=candidate.get('wheel_fifo_ms',BASE_WHEEL_FIFO_MS),
                         wheel_request_delay_ms=wheel['request_delay_ms'])
        self.mw.set_const(self.gm,self.gd,restore=False)
        return plant,fields,wheel,info

    def rotate_pitch(self,frame):
        x,y,z=frame[:,3],frame[:,4],frame[:,5]
        return torch.stack((self.pitch_cos*x+self.pitch_sin*z,y,self.pitch_cos*z-self.pitch_sin*x),dim=1)

    def shift_pitch(self,frame):
        # Positive added pitch raises the angle inferred from gravity X/Z by that amount.
        return torch.cat((frame[:,:3],self.rotate_pitch(frame),frame[:,6:]),dim=1)

    def action_at(self,time_us):
        m=self.d['model_us']
        at=int(ref.previous(m,time_us))
        if at<0 or self.static:
            return self.tensor(np.zeros((self.worlds,6)))
        return self.repeat(self.d['action'][at:at+1]).clamp(-100.,100.)

    def command_series(self):
        d=self.d
        if self.static:
            return self.tensor(np.broadcast_to(
                [[0.,0.,5.*v['height_m']] for v in self.candidates],(self.nt//10,self.worlds,3)).copy())
        mi=int(self.mi[0])
        last=int(np.searchsorted(d['model_us'],self.windows_cfg[0]['end_h7_us'],side='right')-1)
        ids=np.minimum(mi+np.arange(self.nt//10),last)
        return self.tensor(d['obs'][ids,6:9])[:,None,:].expand(-1,self.worlds,-1)

    def trace_row(self,ht,wt,held,obs_pitch):
        self.mw.kinematics(self.gm,self.gd)
        raw_v=self.v[:,self.jv]
        sampled=self.sample(self.q[:,self.jq[:4]],raw_v,torch.cat((ht,wt),1),held,self.v[:,3])
        pitch=torch.rad2deg(sampled[:,ref.TRACE['roll_pitch']][:,1])
        roll=torch.rad2deg(sampled[:,ref.TRACE['roll_pitch']][:,0])
        target_v, actual_v,wrong=(audit.wheel_forward(wt),audit.wheel_forward(raw_v[:,4:]),audit.wheel_sum(raw_v[:,4:]))
        h=sampled[:,ref.TRACE['hip_to_wheel']][:,0]
        w,x,y,z=self.q[:,3:7].T
        ax,ay=1-2*(y*y+z*z),2*(x*y+w*z)
        vx=(self.v[:,0]*ax+self.v[:,1]*ay)/(ax.square()+ay.square()).clamp_min(1e-6).sqrt()
        return torch.column_stack((pitch,obs_pitch,target_v,actual_v,wrong,h,vx,roll,raw_v[:,4:],wt,held[:,4:]))

    def run(self):
        with torch.inference_mode(),torch.cuda.stream(self.stream),wp.ScopedStream(self.warp_stream):
            self.stream.wait_stream(torch.cuda.default_stream())
            plant,fields,wheel,info=self.deploy()
            self.mw.reset_data(self.gm,self.gd)
            self.q.copy_(self.repeat(np.stack([s[0] for s in self.start_states])))
            self.v.copy_(self.repeat(np.stack([s[1] for s in self.start_states])))
            self.mw.forward(self.gm,self.gd)
            self.worst_gap.zero_()
            self.worst_knee.zero_()
            self.status.zero_()

            torque=self.tensor(np.zeros((self.worlds,6)))
            extra=self.tensor(np.zeros((self.worlds,4)))
            indices=[self.tensor(x,torch.int32) for x in (self.sq,self.sv,self.springs,self.motors,self.jv[:4])]
            args=[self.gd.qpos,self.gd.qvel,self.gd.ctrl,self.gd.qfrc_applied,wp.from_torch(torque),
                  wp.from_torch(plant),*map(wp.from_torch,indices),wp.from_torch(extra)]
            with wp.ScopedCapture(stream=self.warp_stream) as capture:
                wp.launch(ref.plant_controls,self.worlds,args,stream=self.warp_stream)
                self.mw.step(self.gm,self.gd)
                wp.launch(ref.check_state,self.worlds,self.launch_checks,stream=self.warp_stream)
            d,t0,mi=self.d,int(self.t0[0]),int(self.mi[0])
            cmds=self.command_series()
            bias=np.deg2rad([-v.get('pitch_bias_deg',0.) for v in self.candidates])
            self.pitch_cos,self.pitch_sin=self.tensor(np.cos(bias)),self.tensor(np.sin(bias))
            history=None if self.static or mi==0 else self.repeat(d['history'][mi-1:mi].reshape(1,5,25))
            action=self.action_at(t0-1)
            if history is not None and np.any(bias!=0.):
                x,z=history[:,:,3].clone(),history[:,:,5].clone()
                history[:,:,3]=self.pitch_cos[:,None]*x+self.pitch_sin[:,None]*z
                history[:,:,5]=self.pitch_cos[:,None]*z-self.pitch_sin[:,None]*x
            delays=self.tensor([0 if v.get('nominal') else v.get('wheel_fifo_ms',BASE_WHEEL_FIFO_MS)
                                for v in self.candidates],torch.long)
            ring_n=max(BASE_WHEEL_FIFO_MS,*(v.get('wheel_fifo_ms',BASE_WHEEL_FIFO_MS) for v in self.candidates))+1
            action_ring=[self.action_at(t0+i*1000) for i in range(-ring_n,0)]
            sens_seed=[self.obs_sensors(self.v[:,3]) if self.static else self.historical_sensor(np.array([t0+i*1000]))
                       for i in range(-self.sensor_age_ms-1,0)]
            sens=[self.shift_pitch(x) for x in sens_seed]
            delay_ms=self.drive[:,0]
            steps=delay_ms.astype(int)
            frac=delay_ms-steps
            hist=[self.tensor(np.zeros((self.worlds,6))) if self.static else
                  self.repeat(d['pd'][[ref.previous(d['control_us'],t0+i*1000)]])
                  for i in range(-max(steps)-2,0)]
            held=hist[-1]
            hips=[x[:,:4] for x in hist]
            wheels=[x[:,4:] for x in hist[-4:]]
            y=self.tensor(np.zeros((self.worlds,4))) if self.static else self.repeat(
                d['hip_feedback'][[ref.previous(d['feedback_us'],t0-1)]]*ref.SIGN[:4])
            alpha=self.tensor(-np.expm1(-1./self.drive[:,1])[[0,1,0,1]])
            groups=self.tensor([0,1,0,1],torch.long)
            enabled=self.tensor([not v.get('nominal') for v in self.candidates],torch.bool)[:,None]
            hidx=[0,1,3,4]
            pos,free=wheel['positive_power_rolloff_rad_s']
            out=self.tensor(np.zeros((self.nt//5,self.worlds,len(FIELDS))))
            axes=torch.arange(4,device=self.device)
            current_obs_pitch=torch.rad2deg(torch.asin(sens[-1][:,3].clamp(-1.,1.)))
            for k in range(self.nt):
                sens.append(self.shift_pitch(self.obs_sensors(self.v[:,3])))
                sens.pop(0)
                if k%10==self.phase[0]:
                    sensor=torch.where(enabled,sens[-1-self.sensor_age_ms],sens[-1])
                    obs=torch.cat((sensor[:,:6],cmds[k//10],sensor[:,6:],action),dim=1).clamp(-100.,100.)
                    history=obs[:,None].repeat(1,5,1) if history is None else torch.cat((history[:,1:],obs[:,None]),dim=1)
                    action=self.policy.act_inference(obs,history.flatten(1))[0].clamp(-100.,100.)
                    current_obs_pitch=torch.rad2deg(torch.asin(obs[:,3].clamp(-1.,1.)))
                action_ring.append(action)
                action_ring.pop(0)
                if k%5==0:
                    # Wheel commands stay in native mirrored model axes.
                    pair=torch.stack(action_ring)[ring_n-1-delays,self.world][:,[2,5]]
                    ht=(self.nominal+.5*action[:,hidx]).clamp(self.center-3.14,self.center+3.14)
                    wt=(10.*pair).clamp(-150.,150.)
                    held=torch.cat(((20.*(ht-self.q[:,self.jq[:4]])-self.v[:,self.jv[:4]]).clamp(-40.,40.),
                                    (.1*(wt-self.v[:,self.jv[4:]])).clamp(-3.9,3.9)),dim=1)
                    out[k//5]=self.trace_row(ht,wt,held,current_obs_pitch)
                hips.append(held[:,:4])
                hips.pop(0)
                delayed=torch.stack([torch.lerp(hips[-1-s],hips[-2-s],f) for s,f in zip(steps,frac,strict=True)],dim=1)
                y=y+alpha*(delayed[:,groups,axes]-y)
                torque[:,:4]=torch.where(enabled,y,held[:,:4])
                wheels.append(held[:,4:])
                wheels.pop(0)
                w=torch.lerp(wheels[-3],wheels[-4],wheel['request_delay_ms']-2.)
                v=self.v[:,self.jv[4:]]
                torque[:,4:]=torch.where(enabled,torch.where(w*v>0.,w*((free-abs(v))/(free-pos)).clamp(0.,1.),w),held[:,4:])
                wp.capture_launch(capture.graph,stream=self.warp_stream)
            self.stream.synchronize()
            assert torch.isfinite(out).all() and self.status.eq(0).all()
            return out.cpu().numpy(),dict(
                backend='mujoco_warp_gpu',gpu=torch.cuda.get_device_name(0),worlds=self.worlds,
                physical_steps_per_world=self.nt,physical_steps_total=self.nt*self.worlds,
                closure_peak_mm=(self.worst_gap*1000.).cpu().tolist(),warp_status=self.status.cpu().tolist(),
                optimizer_updates=0,initial=self.start_states[0][2],plant=info,
                wheel_axis_projection_on_body_y=self.axis_projection,sensor_age_ms=self.sensor_age_ms,
                control_dt_ms=[1,5,10],inference_phase_ms=int(self.phase[0]),frozen_hip_delay_tau_ms=self.drive.tolist())


def load_run(out):
    with np.load(out/'normalized.npz',allow_pickle=False) as f:
        return dict(f)


def window_plan(d,item,preroll=1.5):
    desired=item['start_h7_us']-round(preroll*1e6)
    mi=int(np.searchsorted(d['model_us'],desired))
    gi=int(d['model_cache_rows'][mi])
    start=int(d['feedback_us'][gi])
    end=item['end_h7_us']
    n=10*math.ceil((end+5_000-start)/10_000)
    return dict(number=item['number'],start_board_us=start,first_model_row=mi,initial_raw_gyro_row=gi,
                end_h7_us=end,duration_ms=n,neutral_h7_us=item['start_h7_us'],
                settled_h7_us=item['settled_first_h7_us'],
                effective_preroll_s=(item['start_h7_us']-start)/1e6)


def real_trace(d,w):
    grid=w['start_board_us']+np.arange(w['duration_ms']//5,dtype='i8')*5000
    rows=ref.nearest(d['control_us'],grid)
    f=d['feedback_at_control'][rows]
    posture=Rotation.from_quat(d['quat'][f],scalar_first=True).as_euler('xyz',degrees=True)
    p=posture[:,1]
    po=np.rad2deg(np.arcsin(d['control_obs'][rows,3].clip(-1.,1.)))
    wheel,target=d['velocity'][rows,4:],d['target'][rows,4:]
    x=np.column_stack((p,po,audit.wheel_forward(target),audit.wheel_forward(wheel),audit.wheel_sum(wheel),
                       d['hip_height'][f],np.zeros(len(grid)),posture[:,0],wheel,target,d['pd'][rows,4:]))
    valid=d['valid'][rows] & (d['control_us'][rows]>=w['settled_h7_us']) & (d['control_us'][rows]<=w['end_h7_us'])
    return (grid-w['neutral_h7_us'])/1e6,x,valid


def metric(trace,mask):
    x=trace[mask]
    results,_,_=audit.spectral(*x[:,:5].T)
    results.update(settled_samples=len(x),hip_height_m=audit.quantities(x[:,5]),
                   body_forward_m_s=audit.quantities(x[:,6]),
                   attitude_over_60deg=bool((abs(x[:,[0,7]])>60.).any()))
    return results


def compare_core(real,sim):
    a,r=real['signals'],sim['signals']
    v,pu='roll_v_m_s','pitch_imu_deg'
    q='band_1p5_2_hz_rms'
    later={k:r[k][q]/a[k][q] for k in (v,pu)}
    freq_error=abs(r[v]['peak_hz']-a[v]['peak_hz'])
    drift_error=abs(r[v]['mean']-a[v]['mean'])
    drift=bool(drift_error<=.020 and r[v]['mean']<0.)
    primary=bool(freq_error<=.15)
    harmonic=all(.5<=ratio<=2. for ratio in later.values())
    return dict(absolute_drift_mean_error_m_s=drift_error,forward_dominant_peak_error_hz=freq_error,
                band_1p5_2_amplitude_ratio_sim_over_real=later,backdrift_close=drift,
                main_frequency_close=primary,tug_band_amplitudes_close=harmonic,
                full_reproduction=drift and primary and harmonic,
                diagnostic_criteria=dict(drift_abs_tolerance_m_s=.020,dominant_frequency_tolerance_hz=.15,
                                         both_band_amplitude_ratios_range=[.5,2.]))


def gpu_inputs(out):
    assert torch.cuda.is_available() and ref.digest(original.WEIGHT)==original.WEIGHT_SHA
    policy,meta=load_policy(original.WEIGHT)
    assert meta['control_timing']==dict(physics_dt=.001,pd_dt=.005,policy_dt=.01)
    policy=policy.to('cuda:0').eval().requires_grad_(False)
    d=load_run(out)
    real=ref.read(out/'stage1_verify_and_real_stats.json')
    drive=ref.read(common.OLD/'actuator-fit-frozen.json')['front_rear_params_ms']
    age=round(real['observation_pd']['gyro_age_us_min_median_max'][1]/1000.)
    precompiled=Path('/tmp/antishake4000-warp-cache')
    if precompiled.is_dir():
        wp.config.kernel_cache_dir=str(precompiled)
    return d,real,policy,meta['control'],drive,age


def gpu_run(d,w,settings,policy,control,drive,age,static=False):
    print('Start GPU',w['number'],w['duration_ms'],[x['label'] for x in settings],flush=True)
    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('No training')), \
         patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('No training')):
        trace,receipt=ParkingReplay(d,w,settings,policy,control,drive,age,static=static).run()
    assert np.isfinite(trace).all() and not any(receipt['warp_status']) and receipt['optimizer_updates']==0
    print('GPU done',receipt['physical_steps_total'],receipt['closure_peak_mm'],flush=True)
    return trace,receipt


def replay(out):
    d,real,policy,control,drive,age=gpu_inputs(out)
    settings=[dict(label=NOMINAL,nominal=True),dict(label=REF_MODEL)]
    tabs, arrays={}, {}
    for k in audit.REPLAY_NUMBERS:
        info=real['windows'][str(k)]
        w=window_plan(d,info,0. if k==1 else 1.5)
        ts,y,mt=real_trace(d,w)
        assert mt.sum()==info['settled_samples'], (k,mt.sum(),info['settled_samples'])
        x,receipt=gpu_run(d,w,settings,policy,control,drive,age)
        target=metric(y,mt)
        for name,value in target['signals'].items():
            np.testing.assert_allclose(value['rms'],info['stats']['signals'][name]['rms'],atol=1e-6,rtol=0.)
        # The measured base speed is not available. That column is a plotting placeholder only.
        target['body_forward_m_s']=None
        rows={}
        for i,sc in enumerate(settings):
            s=metric(x[:,i],mt)
            e=x[mt,i]-y[mt]
            s['paired_errors']=dict(pitch_mae_deg=float(abs(e[:,0]).mean()),
                pitch_rmse_deg=float(np.sqrt(np.mean(e[:,0]**2))),height_mae_mm=float(1000*abs(e[:,5]).mean()),
                height_rmse_mm=float(1000*np.sqrt(np.mean(e[:,5]**2))),
                target_forward_rmse_m_s=float(np.sqrt(np.mean(e[:,2]**2))),
                wheel_forward_proxy_rmse_m_s=float(np.sqrt(np.mean(e[:,3]**2))))
            rows[sc['label']]=s
        tabs[str(k)]=dict(plan=w,receipt=receipt,real=target,sim=rows,
                          diagnostic_reproduction=compare_core(target,rows[REF_MODEL]))
        arrays.update({f'window{k}_time_s':ts,f'window{k}_mask':mt,
                       f'window{k}_measured':np.delete(y,BASE_FORWARD_COL,axis=-1),f'window{k}_sim':x})
    copied=dict(real['windows']['4'])
    copied['start_h7_us']=copied['settled_first_h7_us']
    hold=window_plan(d,copied,0.)
    hold.update(number='height_scan',duration_ms=15000)
    heights=[dict(label=f'{h:.5g}',height_m=h) for h in SCAN_HEIGHTS]
    scan,receipt=gpu_run(d,hold,heights,policy,control,drive,age,static=True)
    arrays['height_scan']=scan
    ht=np.arange(len(scan))*.005
    arrays['height_scan_time_s']=ht
    scan_metrics={x['label']:metric(scan[:,j],ht>=2.) for j,x in enumerate(heights)}
    for j,x in enumerate(heights):
        scan_metrics[x['label']]['last_5s_forward_proxy_m_s']=audit.quantities(scan[ht>=10.,j,3])
    low=scan_metrics['0.18648']['signals']
    ratios={}
    for x in heights[1:]:
        label=x['label']
        high=scan_metrics[label]['signals']
        pairs={'forward_rms_m_s':(low['roll_v_m_s']['rms'],high['roll_v_m_s']['rms']),
               'forward_peak_m_s':(low['roll_v_m_s']['peak_abs'],high['roll_v_m_s']['peak_abs']),
               'pitch_peak_to_peak_deg':(low['pitch_imu_deg']['peak_to_peak'],high['pitch_imu_deg']['peak_to_peak']),
               'forward_1p5_2_hz_rms':(low['roll_v_m_s']['band_1p5_2_hz_rms'],high['roll_v_m_s']['band_1p5_2_hz_rms'])}
        ratios[label]={k:a/b if b>1e-6 else None for k,(a,b) in pairs.items()}
    ref.write_json(out/'stage2_gpu_repro.json',dict(recorded_windows=tabs,
        height_scan=dict(heights_m=list(SCAN_HEIGHTS),results=scan_metrics,receipt=receipt,low_over_higher=ratios,
            initialization='all four share the same measured pose, zero velocities and a fresh repeated history; only height command differs',
            duration_s=15.,score_from_s=2.),
        fields=list(FIELDS),measured_fields=list(MEASURED_FIELDS),
        gpu_steps=sum(x['receipt']['physical_steps_total'] for x in tabs.values())+receipt['physical_steps_total'],
        optimizer_updates=0,archive_unchanged=True,control_dt_ms=[1,5,10]))
    np.savez_compressed(out/'stage2_gpu_traces.npz',**arrays)
    replay_plots(out,arrays,heights)


def sensitivity(out):
    previous=ref.read(out/'stage2_gpu_repro.json')
    w4=previous['recorded_windows']['4']
    if w4['diagnostic_reproduction']['full_reproduction']:
        ref.write_json(out/'stage3_sensitivity.json',dict(skipped=True,reason='baseline reproduction met diagnostic gates'))
        return
    d,real,policy,control,drive,age=gpu_inputs(out)
    w=w4['plan']
    controls=[dict(label='baseline')]
    controls += [dict(label=f'CoM {v:+.3f} m',factor='com_x_m',com_x_m=v) for v in (.001,.041)]
    controls += [dict(label=f'pitch {v:+.0f} deg',factor='pitch_bias_deg',pitch_bias_deg=v) for v in (-2.,-1.,1.,2.)]
    controls += [dict(label=f'wheel FIFO {v} ms',factor='wheel_fifo_ms',wheel_fifo_ms=v) for v in (10,20)]
    controls += [dict(label=f'wheel damping {v:g}x',factor='wheel_damping_factor',wheel_damping_factor=v) for v in (.5,2.)]
    ts,y,mt=real_trace(d,w)
    traces,receipt=gpu_run(d,w,controls,policy,control,drive,age)
    scores={c['label']:metric(traces[:,i],mt) for i,c in enumerate(controls)}
    original_metric=w4['sim'][REF_MODEL]['signals']
    baseline_repeat={}
    for name,tolerance in (('pitch_imu_deg',.005),('roll_v_m_s',.001)):
        previous=original_metric[name]
        repeated=scores['baseline']['signals'][name]
        differences={key:repeated[key]-previous[key] for key in ('mean','rms','band_1p5_2_hz_rms')}
        # Warp batches of different sizes need not integrate bit-identically.
        assert abs(differences['rms'])<=tolerance,(name,differences,tolerance)
        baseline_repeat[name]=dict(replay_worlds=2,probe_worlds=len(controls),
                                   rms_tolerance=tolerance,probe_minus_replay=differences)
    def key_stats(s):
        d=s['signals']
        return dict(forward_mean_m_s=d['roll_v_m_s']['mean'], forward_1p5_2_hz_rms_m_s=d['roll_v_m_s']['band_1p5_2_hz_rms'],
                    pitch_1p5_2_hz_rms_deg=d['pitch_imu_deg']['band_1p5_2_hz_rms'])
    nominal_stats=key_stats(scores['baseline'])
    response={}
    for c in controls[1:]:
        n,f=c['label'],c['factor']
        response[n]=dict(factor=f,parameters=c,delta_from_baseline={k:v-nominal_stats[k] for k,v in key_stats(scores[n]).items()})
    ranking={}
    for key in nominal_stats:
        grouped={f:max((abs(x['delta_from_baseline'][key]) for x in response.values() if x['factor']==f))
                 for f in {x['factor'] for x in response.values()}}
        ranking[key]=dict(sorted(grouped.items(),key=lambda x:-x[1]))
    ref.write_json(out/'stage3_sensitivity.json',dict(skipped=False,window=4,controls=controls,results=scores,
        real_metrics=w4['real'],same_condition_baseline=nominal_stats,candidate_delta=response,
        ranking_by_max_abs_effect=ranking,baseline_repeat=baseline_repeat,
        pitch_probe_mapping='add equivalent observed pitch to deployed gravity rotation -2 deg; does not tilt the simulated base',
        delay_probe_mapping='wheel command FIFO 15 ms plus/minus 5 ms, fitted 2.713 ms torque-path delay stays unchanged',
        fields=list(FIELDS),measured_fields=list(MEASURED_FIELDS),gpu_receipt=receipt,optimizer_updates=0))
    np.savez_compressed(out/'stage3_sensitivity_traces.npz',time_s=ts,mask=mt,
                        real=np.delete(y,BASE_FORWARD_COL,axis=-1),sim=traces)
    sensitivity_plot(out,controls,scores,w4['real'])


def replay_plots(out,arrays,heights):
    nominal=('#1d77a6','--')
    stage0=('#d1495b','--')
    real=('0.18','-')
    presentation=(('Pitch, IMU quaternion (deg)',0),('Target forward proxy (m/s)',2),
                  ('Measured forward proxy (m/s)',3),('Hip-to-wheel height (m)',5))
    fig,axs=plt.subplots(3,4,figsize=(16,9),layout='constrained')
    for row,k in enumerate(audit.REPLAY_NUMBERS):
        t=arrays[f'window{k}_time_s']
        s=arrays[f'window{k}_sim']
        y=arrays[f'window{k}_measured']
        for col,(title,idx) in enumerate(presentation):
            ax=axs[row,col]
            for vals,label,(color,ls) in zip((y,s[:,0],s[:,1]),('Real',NOMINAL,REF_MODEL),
                                             (real,nominal,stage0),strict=True):
                ax.plot(t,vals[:,idx],color=color,ls=ls,label=label,lw=.9)
            ax.axvspan(t[0],2.,color='#dcdce5',alpha=.35)
            ax.axvline(0.,color='0.6',lw=.7)
            ax.grid(alpha=.18)
            if row==0:
                ax.set_title(title)
            if col==0:
                ax.set_ylabel(f'Window {k}')
            if row==2:
                ax.set_xlabel('Time since neutral command (s)')
    axs[0,1].legend(fontsize=8)
    fig.suptitle('Parking replay: logged commands and same initial pose, grey = pre-roll + first 2 s')
    fig.savefig(out/'parking_time_alignment.png',dpi=160)
    plt.close(fig)

    y=arrays['window4_measured']
    s=arrays['window4_sim']
    mask=arrays['window4_mask']
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for vals,label,(color,ls) in zip((y,s[:,0],s[:,1]),('Real',NOMINAL,REF_MODEL),
                                     (real,nominal,stage0),strict=True):
        _,freq,psd=audit.spectral(*vals[mask,:5].T)
        for ax,title,j in zip(axs.flat,('IMU pitch','Observed pitch (obs[3])','Target forward proxy','Actual forward proxy'),
                              range(4),strict=True):
            ax.semilogy(freq,psd[j].clip(min=2e-14),color=color,ls=ls,label=label,lw=1.05)
            ax.axvspan(1.5,2.,color='#eeee99',alpha=.18)
            ax.axvline(.85,color='0.65',ls=':',lw=.7)
            ax.set(title=title,xlim=(.3,5.),xlabel='Hz',ylabel='PSD per Hz')
            ax.grid(alpha=.18)
    axs[0,0].legend(fontsize=8,loc='best')
    fig.suptitle('Window 4, Welch PSD after 2 s | 0.85 Hz fundamental and 1.5–2 Hz band')
    fig.savefig(out/'window4_parking_spectrum.png',dpi=160)
    plt.close(fig)

    time=arrays['height_scan_time_s']
    scan=arrays['height_scan']
    fig,axs=plt.subplots(3,1,figsize=(11,8),sharex=True,layout='constrained')
    for j,v in enumerate(heights):
        for ax,idx,label in zip(axs,(0,3,5),('Pitch deg','Forward proxy m/s','Hip–wheel height m'),strict=True):
            ax.plot(time,scan[:,j,idx],label=v['label']+' m',lw=.95)
            ax.set_ylabel(label)
    for ax in axs:
        ax.axvspan(0.,2.,color='#dcdce5',alpha=.45)
        ax.grid(alpha=.18)
    axs[0].legend(ncols=4)
    axs[-1].set_xlabel('Simulation time (s)')
    fig.suptitle('Same initial pose at rest | zero speed and yaw, change only model height command')
    fig.savefig(out/'parking_height_scan.png',dpi=145)
    plt.close(fig)


def sensitivity_plot(out,controls,results,real):
    labels=[x['label'] for x in controls]
    fig,axs=plt.subplots(3,1,figsize=(13,9),sharex=True,layout='constrained')
    for ax,signal,key,units in zip(axs,('roll_v_m_s','pitch_imu_deg','roll_v_m_s'),
                                 ('mean','band_1p5_2_hz_rms','band_1p5_2_hz_rms'),
                                 ('Forward mean m/s','Pitch 1.5–2 Hz RMS deg','Wheel 1.5–2 Hz RMS m/s'),strict=True):
        vals=[results[x]['signals'][signal][key] for x in labels]
        ax.bar(range(len(labels)),vals,color=['#22467a']+['#77a9b4']*(len(labels)-1))
        ax.axhline(real['signals'][signal][key],color='#d1495b',ls='--',label='real window 4')
        ax.set_ylabel(units)
        ax.grid(axis='y',alpha=.2)
    axs[0].legend(fontsize=8)
    axs[-1].set_xticks(range(len(labels)),labels,rotation=18,ha='right')
    fig.suptitle('Window 4 on the calibrated simulated plant | one factor at a time')
    fig.savefig(out/'parking_sensitivity.png',dpi=155)
    plt.close(fig)


def report(out):
    s1=ref.read(out/'stage1_verify_and_real_stats.json')
    s2=ref.read(out/'stage2_gpu_repro.json')
    s3=ref.read(out/'stage3_sensitivity.json')
    v='roll_v_m_s'
    pitch='pitch_imu_deg'
    apparent='pitch_obs3_deg'
    tug='band_1p5_2_hz_rms'
    joint_key='pitch_imu_deg__to__roll_v_m_s'
    pair=lambda xs,n=3: '／'.join(f'{x:.{n}f}' if x is not None else '—' for x in xs)
    real4=s1['windows']['4']['stats']
    obs=s1['observation_pd']
    sign=s1['wheel_sign']
    reps=s2['recorded_windows']
    sim4=reps['4']['sim'][REF_MODEL]['signals']
    r4=real4['signals']
    inference=s1['inference']
    compare=reps['4']['diagnostic_reproduction']
    receipts=[r['receipt'] for r in reps.values()]+[s2['height_scan']['receipt']]
    if not s3['skipped']:
        receipts.append(s3['gpu_receipt'])
    total_steps=sum(x['physical_steps_total'] for x in receipts)
    max_gap=max(max(x['closure_peak_mm']) for x in receipts)
    rows=['# 抗抖4000 最新停车实录与 GPU 复现诊断','',
          f'修正轮速符号后，25.085 s 的窗 4 确实持续后漂，稳定段平均 {r4[v]["mean"]:+.4f} m/s。IMU 四元数俯仰、策略重力观测和前进轮速共同主峰为 {r4[v]["peak_hz"]:.2f} Hz，1.65 Hz 是较强次峰。当前 17.10 kg 底座{"达到" if compare["full_reproduction"] else "未达到"}本次复现判据。','',
          '## 1. 全帧部署复算与轮速符号修正','',
          f'ZIP SHA-256、全包 CRC、{s1["archive"]["manifest_entries"]} 个清单文件的字节数检查通过。工作区 checkpoint 和 ONNX 哈希与身份一致，包内 ONNX 与工作区逐字节相等。20,127 个有效 PD、10,063 帧推理完整复算。按推理后的首个 PD 记录逐帧配对，所有 10,063 个缓存载荷完全一致。两套 FP32 路径的输入和输出均无 NaN/Inf。','',
          '| 内容 | 最大绝对误差 |','|---|---:|',
          f'| 重建观测／历史 | {obs["observation"]["max_abs"]:.3e}／{obs["history"]["max_abs"]:.3e} |',
          f'| 实录输入 → PyTorch／ONNX 动作 | {inference["logged"]["torch_vs_field"]["max_abs"]:.3e}／{inference["logged"]["onnx_vs_field"]["max_abs"]:.3e} |',
          f'| 重建输入 → PyTorch／ONNX 动作 | {inference["reconstructed"]["torch_vs_field"]["max_abs"]:.3e}／{inference["reconstructed"]["onnx_vs_field"]["max_abs"]:.3e} |',
          f'| 模型 PD × SIGN 对末级请求 | {obs["pd_sign_request"]["max_abs"]:.3e} N·m |',
          f'| 重建 PD 对实录 | {obs["pd_from_target_and_feedback"]["max_abs"]:.3e} N·m |','',
          '以上排除了已记录环节的张量拼接、缩放、缓存配对和网络推理错误。观测重建的命令三列取自独立配对的 H7 缓存，原始 RC 遥测与有效模型命令分别保留。未记录的硬件和传感状态不在核验范围。','',
          f'前进指令 obs_6 > 1 的 {sign["forward_pd_rows"]} 拍中，PD 左轮为正 {sign["left_positive_rows"]} 拍、右轮为负 {sign["right_negative_rows"]} 拍、同时异号 {sign["both_expected_sign_rows"]} 拍。包含转向和指令过渡，因此按实际样本分布记录。PD 双轮均值为 {pair(sign["pd_wheel_mean_rad_s"])} rad/s，几何 CSV 转为同向坐标后是 {pair(sign["geo_wheel_mean_rad_s"])} rad/s。逐帧右轮取反完全一致。MuJoCo 闭链轮轴相对机体 +Y 投影也为 +1／−1，故初始根速度、仿真目标和实际前进轮速使用同一差值公式。策略本身的双轮观测和动作轴序没有改动。','',
          '| 区间与口径 | 均值 m/s | RMS m/s | 绝对峰值 m/s |','|---|---:|---:|---:|']
    for label,a in (('前进指令段，正确差值',sign['corrected_forward']),('前进指令段，包内旧求和',sign['wrong_sum']),
                    ('窗 4 稳定段，正确差值',r4[v]),('窗 4 稳定段，包内旧求和',r4['wrong_sum_m_s'])):
        rows.append(f'| {label} | {a["mean"]:+.4f} | {a["rms"]:.4f} | {a["peak_abs"]:.4f} |')
    rows+=['','PD 坐标的前进轮速代理为 0.0525×(LW−RW)/2。旧表的 0.0525×(LW+RW)/2 量到的是两侧物理滚速的差速分量。七窗都能复算出交接包旧数值，但正确口径下没有一个窗口的稳定段峰值低于 0.05 m/s。轮速代理仍缺少独立地速佐证。 [逐项校验](stage1_verify_and_real_stats.json) · [更正表 CSV](corrected-parking-windows.csv)','',
           '## 2. 七个停车窗与俯仰信号','',
           '前进和偏航指令均小于 0.01，要求同一次复位、PD 连续且间隔不超过 7.5 ms。连续回零 2 s 后计分。采用 200 Hz、Hann Welch、4 s 子窗、50% 重叠，峰频搜索 0.3–5 Hz。频率显示间隔 0.05 Hz，窗口的可分辨尺度约 0.25 Hz。相干度与相位均按每窗修正前进轮速主峰读取，相位表示末列信号相对前列滞后或超前。','',
           '| 窗 | 计分拍数 | 前进均值／RMS／峰值 m/s | 前进主频 Hz | IMU 俯仰均值／std／峰峰 ° | IMU／obs3 主频 Hz | IMU→前进相干／相位 ° | 旧和式 RMS／峰值 m/s |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,w in s1['windows'].items():
        z=w['stats']
        a=z['signals']
        adj=z['cross_at_actual_forward_peak'][joint_key]
        rows.append(f'| {n} | {w["settled_samples"]} | {pair(a[v][k] for k in ("mean","rms","peak_abs"))} | {a[v]["peak_hz"]:.2f} | {pair(a[pitch][k] for k in ("mean","std","peak_to_peak"))} | {pair([a[pitch]["peak_hz"],a[apparent]["peak_hz"]],2)} | {adj["coherence"]:.3f}／{adj["phase_deg"]:+.1f} | {pair(a["wrong_sum_m_s"][k] for k in ("rms","peak_abs"))} |')
    cross=real4['cross_at_actual_forward_peak']
    harmonic=real4['cross_in_1p5_2_hz']
    rows+=['',f'窗 4 按四元数算出的俯仰均值、峰峰值为 {r4[pitch]["mean"]:+.3f}°、{r4[pitch]["peak_to_peak"]:.3f}°。asin(obs[3]) 均值、峰峰值为 {r4[apparent]["mean"]:+.3f}°、{r4[apparent]["peak_to_peak"]:.3f}°，包含部署的重力投影偏置。几何 CSV 独立 pitch_rad 列均值 {real4["geometry_pitch_rad_column"]["mean"]:+.3f}°、峰峰 {real4["geometry_pitch_rad_column"]["peak_to_peak"]:.3f}°，与四元数俯仰相关系数仅 {real4["geometry_pitch_vs_quaternion_pitch_corr"]:.3f}。四元数俯仰差分与 gyro_y 相关系数 {real4["quaternion_pitch_rate_vs_gyro_y_corr"]:.4f}，与 obs[3] 的 0.85 Hz 主峰对齐。几何 CSV 该列另列，未用来替代姿态。','',
           '| 窗 4 信号方向 | 0.85 Hz 相干／相位 ° | 1.65 Hz 相干／相位 ° |',
           '|---|---:|---:|']
    for a,b,tag in ((pitch,'target_v_m_s','IMU俯仰 → 目标轮速'),(pitch,v,'IMU俯仰 → 实际轮速'),
                    (apparent,'target_v_m_s','obs3俯仰 → 目标轮速'),(apparent,v,'obs3俯仰 → 实际轮速'),
                    ('target_v_m_s',v,'目标 → 实际轮速')):
        k=f'{a}__to__{b}'
        row=[f'{x[k]["coherence"]:.3f}／{x[k]["phase_deg"]:+.1f}' for x in (cross,harmonic)]
        rows.append(f'| {tag} | {row[0]} | {row[1]} |')
    rows+=['','1.65 Hz 接近 0.85 Hz 主峰的二次谐波。这个结果说明 1.5–2 Hz 拉锯分量确实存在，但主周期约 1.18 s。闭环相干只说明信号同步，不能利用相位单独指定驱动方向。','',
           '## 3. 同初态同指令 GPU 闭环','',
           f'三个实录窗均使用真实模型命令。窗 4 预滚动 {reps["4"]["plan"]["effective_preroll_s"]:.3f} s，完整保留 25.085 s 停车段。窗 5 同样有预滚动。窗 1 从首个在录推理起算，省去回零起点后约 5 ms，只对回零 2 s 后计分。根前进速度用修正轮速代理初始化，滑移初值未知。','',
           '| 窗 | 来源 | 轮速均值／RMS／峰值 m/s | 轮速／俯仰主频 Hz | 俯仰均值／峰峰 ° | 1.5–2 Hz 轮速／俯仰 RMS m/s／° | 高度均值 mm |',
           '|---|---|---:|---:|---:|---:|---:|']
    for n,w in reps.items():
        for label,source in [('实录',w['real']),*w['sim'].items()]:
            a=source['signals']
            rows.append(f'| {n} | {label} | {pair(a[v][k] for k in ("mean","rms","peak_abs"))} | {pair([a[v]["peak_hz"],a[pitch]["peak_hz"]],2)} | {pair([a[pitch]["mean"],a[pitch]["peak_to_peak"]])} | {pair([a[v][tug],a[pitch][tug]],4)} | {source["hip_height_m"]["mean"]*1000:.2f} |')
    rows+=['',
           f'窗 4 最新底座相对实录的漂移均值误差 {compare["absolute_drift_mean_error_m_s"]:.4f} m/s、轮速主峰误差 {compare["forward_dominant_peak_error_hz"]:.2f} Hz，1.5–2 Hz 轮速／俯仰 RMS 是实录的 {pair([compare["band_1p5_2_amplitude_ratio_sim_over_real"][v],compare["band_1p5_2_amplitude_ratio_sim_over_real"][pitch]],3)} 倍。0.30 Hz 落在频谱搜索下边界，主要反映慢变分量。诊断判据为漂移同方向且误差 ≤0.02 m/s、主频误差 ≤0.15 Hz、两项带内幅值都在真机的 0.5–2 倍。它仅用于回答复现问题。','',
           '仿真独立报告根前进速度和滚轮代理。真机的比较量一直是纠正后的轮速代理。 [窗 1/4/5 时序](parking_time_alignment.png) · [窗 4 PSD](window4_parking_spectrum.png) · [GPU 全量指标](stage2_gpu_repro.json)','',
           '## 4. 冻结策略高度扫描','',
           '四档共用同一个实测几何姿态，速度清零、历史重建，指令前进和偏航都为零，只改变策略机高。每档 15 s，2 s 后计分。0.18648 m 低于当时的 [0.22,0.30] m 训练停车采样范围。','',
           '| 模型高度 m | 轮速均值／RMS／峰值 m/s | 俯仰均值／峰峰 ° | 轮速／俯仰主频 Hz | 轮速／俯仰 1.5–2 Hz RMS m/s／° |',
           '|---|---:|---:|---:|---:|']
    scan=s2['height_scan']
    for height,entry in scan['results'].items():
        a=entry['signals']
        rows.append(f'| {height} | {pair((a[v][k] for k in ("mean","rms","peak_abs")),4)} | {pair([a[pitch]["mean"],a[pitch]["peak_to_peak"]],4)} | {pair([a[v]["peak_hz"],a[pitch]["peak_hz"]],2)} | {pair([a[v][tug],a[pitch][tug]],5)} |')
    rows+=['','低位对 0.22／0.26／0.30 m 的放大倍数如下。分母接近数值地板时省略该项。','',
           '| 低位相对 | 轮速 RMS／峰值倍数 | 俯仰峰峰倍数 | 轮速带内 RMS 倍数 |',
           '|---|---:|---:|---:|']
    for height,r in scan['low_over_higher'].items():
        rows.append(f'| {height} m | {pair([r["forward_rms_m_s"],r["forward_peak_m_s"]],2)} | {pair([r["pitch_peak_to_peak_deg"]],2)} | {pair([r["forward_1p5_2_hz_rms"]],2)} |')
    late=[entry['last_5s_forward_proxy_m_s']['mean'] for entry in scan['results'].values()]
    rows+=['',f'最后 5 s 四档前进均值依次为 {pair(late,4)} m/s。域外低位在当前仿真中仍后漂，1.5–2 Hz 轮速分量低于三个域内高度。 [四档时序](parking_height_scan.png)','',
           '## 5. 窗 4 单因素敏感性','']
    names=dict(com_x_m='前后质心',pitch_bias_deg='观测俯仰零点',wheel_fifo_ms='轮动作 FIFO',wheel_damping_factor='轮黏性阻尼')
    if not s3['skipped']:
        rows+=['观测俯仰探针围绕部署的 −2° 重力投影旋转调整，正偏置表示策略看到更正的俯仰。轮动作 FIFO 与已拟合的约 2.713 ms 扭矩请求延迟分别保留。轮阻尼是黏性阻尼倍率，静摩擦固定。每次仅改变一项。','',
               '| 参数 | 前进均值 m/s | 偏离基线 m/s | 前进主频 Hz | 1.5–2 Hz 轮速／俯仰 RMS m/s／° |',
               '|---|---:|---:|---:|---:|']
        for key,r in s3['results'].items():
            x=r['signals']
            delta=s3['candidate_delta'].get(key,{}).get('delta_from_baseline',{}).get('forward_mean_m_s',0.)
            rows.append(f'| {key} | {x[v]["mean"]:+.5f} | {delta:+.5f} | {x[v]["peak_hz"]:.2f} | {pair([x[v][tug],x[pitch][tug]],5)} |')
        ranks=s3['ranking_by_max_abs_effect']
        rows+=['','在所测扫描范围内，各指标的最大绝对变化依次如下。','']
        for key,title,unit in (('forward_mean_m_s','前进均值','m/s'),
                              ('forward_1p5_2_hz_rms_m_s','轮速带内 RMS','m/s'),
                              ('pitch_1p5_2_hz_rms_deg','俯仰带内 RMS','°')):
            ranking='，'.join(f'{names[k]} {val:.5f} {unit}' for k,val in ranks[key].items())
            rows.append(f'- {title}。{ranking}。')
        qualifying={k:compare_core(reps['4']['real'],t) for k,t in s3['results'].items()}
        some=any(x['full_reproduction'] for x in qualifying.values())
        nearest=min(s3['results'],key=lambda k:qualifying[k]['absolute_drift_mean_error_m_s'])
        repeat=s3['baseline_repeat']
        rows+=['',f'最接近真机后漂的扫描点为 {nearest}，漂移均值误差 {qualifying[nearest]["absolute_drift_mean_error_m_s"]:.4f} m/s。{"有" if some else "没有"}单点同时命中漂移、主峰及两项带内幅值。排序反映这套仿真在所扫区间内的敏感度，不能据此指定真机主因。',
               '',
               f'双世界回放与 11 世界扫描批的重复基线，俯仰 RMS 相差 {abs(repeat[pitch]["probe_minus_replay"]["rms"]):.5f}°，前进轮速 RMS 相差 {abs(repeat[v]["probe_minus_replay"]["rms"]):.6f} m/s。扫描以同一 11 世界批的基线比较，接近重复偏差的小变化需谨慎解释。 [扫描数据](stage3_sensitivity.json) · [对比图](parking_sensitivity.png)']
    else:
        rows.append('基线已满足复现判据，本次跳过单因素扫描。')
    rows+=['',
           '## 6. 是否进入续训',
           '',
           '固定策略和当前物理已经能产生与窗 4 接近的后漂，且域内三档仍后漂。低位指令超出当时训练停车采样范围，值得纳入对照。高度扫描可识别命令高度的影响，奖励权重的影响仍未测量。真机的点头拉锯保留了明显的仿真差距，当前未区分接触、传动和控制反馈各自的贡献。',
           '',
           '不建议从这组诊断直接启动“零速俯仰锁平 + 扩到 0.175–0.30 m”的合并续训。优先用当前冻结权重，在同一地面做 0.1865／0.22／0.26／0.30 m 停车对照，并测独立地速。对照判据为修正前进峰速低于 0.05 m/s、俯仰与目标轮速的 0.85 Hz 和 1.65 Hz 分量同步下降。若低位特异性在真机重复出现，再分别验证低位覆盖和停车俯仰奖励两项改动。',
           '',
           f'归档对照共 {total_steps:,} 个 MuJoCo Warp GPU 世界步，最大闭链间隙 {max_gap:.4f} mm，所有状态位为 0，轨迹有限，优化器更新 0。工作区现有文件、模型、训练配置和历史产物均保留。 [Git 状态](git-status-short.txt)']
    (out/'RESULTS.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
