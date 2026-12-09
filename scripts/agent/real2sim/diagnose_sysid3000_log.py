"""Offline field-log inference, matched Warp replay, and local roll-loop estimates."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from scipy import signal
from scipy.spatial.transform import Rotation
import torch

from ct_mjlab.fudan_ppo_walk.policy import load_policy
from scripts.agent.real2sim import validate_three_real_logs_closed_loop as ref
from scripts.agent.real2sim.sysid_1710_actuator import h1, transfer
from scripts.agent.real2sim.sysid3000_log_replay import FieldReplay, PLANTS

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'artifacts/real2sim/20261208-sysid3000-real-log-diag-01'
ZIP = Path('/home/zn/桌面/交接包/旧车新底座3000最新试跑交接_20261207.zip')
ZIP_HASH = '62107e83d7ca8db2a4a740890988121d3106cf62e10f6a8d158173b76657d6ad'
WEIGHT = ROOT/'logs/mjlab/fudan_ppo_walk/20261207_sysid_com_lag_resume1000_to3000_01/model_final.pt'
WEIGHT_HASH = 'be02026e097baa965c3aec2408e07d8ea64c466ae969603488eee588ba0211dc'
ONNX = ROOT/'exports/fudan_ppo_walk/20261207_sysid_com_lag_model3000_v3/policy.onnx'
ONNX_HASH = '8ea72335630eedfae9bac2c8c2fb95af6e72bf834435fc5ba39252e06f2669c5'
OLD = ROOT/'artifacts/real2sim/20261207-mass1710-com-contact-sysid-01'
AXES = ('lf','lr','rf','rr','lw','rw')
SCALE = np.array([2.,.25,5.])
FREQ = np.unique(np.round(np.r_[np.arange(1.,15.01,.25),9.9],3))


def rms(x, axis=None):
    return np.sqrt(np.mean(x*x,axis=axis))


def spectrum(y):
    row = ref.spectrum(y)
    row['band_rms_rad_s'] = float(np.sqrt(row['power_8_13']))
    return row


def decode():
    assert ref.digest(ZIP)==ZIP_HASH and ref.digest(WEIGHT)==WEIGHT_HASH and ref.digest(ONNX)==ONNX_HASH
    with ZipFile(ZIP) as z:
        members = {Path(n).name:n for n in z.namelist() if not n.endswith('/')}
        assert z.testzip() is None
        get = lambda n:z.read(members[n])
        table = lambda n:np.genfromtxt(io.BytesIO(get(n)),delimiter=',',names=True,encoding='utf-8-sig')
        p,g = table('h7-pd.csv'),table('h7-geometry.csv')
        summary = json.loads(get('analysis.json'))
        manifest = json.loads(get('文件清单.json'))
        root = Path(members['文件清单.json']).parent
        for row in manifest['files']:
            assert z.getinfo(str(root/row['file'])).file_size == row['bytes'], row['file']
        with np.load(io.BytesIO(get('policy-input-actions.npz')),allow_pickle=False) as f:
            a = dict(f)
    c,t,m = p['h7_us'].astype('i8'),g['h7_us'].astype('i8'),a['h7_us'].astype('i8')
    assert all((np.diff(x)>0).all() for x in (c,t,m))
    assert np.all(a['model_id']==3000) and len(m)==7396 and summary['model_tag']=='sysid-com-lag-3000-eeab5fe'
    field = lambda x,name,axis:np.column_stack([x[f'{name}_{i}'] for i in axis])
    gyro = field(g,'gyro',('x_rad_s','y_rad_s','z_rad_s'))
    quat = field(g,'quat','wxyz')
    cache = ref.previous(t,m)
    ct = ref.nearest(c,t[cache])
    assert np.max(abs(c[ct]-t[cache]))<=30
    valid = np.logical_and.reduce([p[k]>0 for k in ('rl_selected','rl_engaged','pd_valid')])
    valid &= p['fault']==0
    assert int(valid.sum())==14793 and np.all(np.diff(p['sequence'][valid])==1) and np.ptp(p['board_drops'][valid])==0
    request,pd = [field(p,k,AXES) for k in ('request_firmware_nm','pd_model_nm')]
    assert np.max(abs(pd[valid]*ref.SIGN-request[valid]))<1e-5
    current,vel,target = [field(p,k,AXES) for k in ('current','velocity_rad_s','target')]
    obs = a['obs']
    raw_err = np.max(abs(gyro[cache]-4*obs[:,:3]),axis=0)
    gravity_err = float(abs(ref.rotate_gravity(ref.gravity(quat[cache]),-2.)-obs[:,3:6]).max())
    # This independently recomputes the deployed sensor packing from paired H7 data.
    joint_offset = obs[:,9:13] - current[ct,:4]
    constant_center = np.median(joint_offset,axis=0)
    # Match the model's angle-frame convention directly rather than guessing firmware signs.
    velocity_err = np.max(abs(obs[:,13:19]-.05*vel[ct][:,ref.NET_ORDER]),axis=0)
    history_err = float(abs(a['obs_history'][:,-25:]-obs).max())
    history_shift_err = float(abs(a['obs_history'][1:,:100]-a['obs_history'][:-1,25:]).max())
    last_action_err = float(abs(obs[1:,19:]-a['actions'][:-1].clip(-100.,100.)).max())
    pd_sequence=p['obs_sequence'].astype('i8')
    requested=a['request_sequence'].astype('i8')
    idx=np.searchsorted(pd_sequence,requested)
    assert np.array_equal(pd_sequence[idx],requested)
    pd_payload=np.column_stack([p[f'obs_{i}'] for i in range(25)])
    cached=(idx+3)<len(p)
    cache_match_err=float(abs(pd_payload[idx[cached]+3]-obs[cached]).max())
    assert cache_match_err<1e-7
    assert max(raw_err)<1e-6 and gravity_err<1e-5 and history_err<1e-7
    assert history_shift_err<1e-7
    age = m-t[cache]
    target_err = []
    ids = np.flatnonzero(valid & (c>m[4]) & (c<m[-2]))
    for shift_ms in range(0,26):
        ai = ref.previous(m,c[ids]-shift_ms*1000)
        hip = a['actions'][ai][:,[0,1,3,4]]
        target_err.append(float(rms(target[ids,:4]-(current[ct,:4]-obs[:,9:13]).mean(0)-.5*hip)))
    minimum = float(min(target_err))
    data = dict(origin=np.int64(summary['active_h7_us'][0]),control_us=c,feedback_us=t,model_us=m,valid=valid,
                feedback_at_control=ref.nearest(t,c),model_cache_rows=cache,obs=obs,history=a['obs_history'],action=a['actions'],
                current=current,velocity=vel,target=target,pd=pd,request=request,quat=quat,gyro=gyro,filtered_gyro_x=gyro[:,0],
                hip_feedback=field(g,'feedback_nm',AXES[:4]),
                leg=np.column_stack([g['left_length_m'],g['right_length_m']]),
                hip_height=g['hip_to_wheel_height_m'],raw_height_cmd=g['cmd_leg_length_m'],
                raw_command=np.column_stack([g['cmd_vx_m_s'],g['cmd_yaw_rad_s'],g['cmd_leg_length_m']]))
    proof = dict(zip_sha256=ZIP_HASH,checkpoint_sha256=WEIGHT_HASH,onnx_sha256=ONNX_HASH,
                 zip_crc_and_manifest_sizes_ok=True,manifest_entries=len(manifest['files']),model_tag=summary['model_tag'],
                 valid_pd_samples=int(valid.sum()),policy_inferences=len(m),span_s=summary['active_span_s'],
                 h7_gyro_max_abs_error_rad_s=raw_err.tolist(),h7_gravity_max_abs_error=gravity_err,
                 h7_joint_position_center_rad=(-constant_center).tolist(),
                 h7_joint_center_max_residual_rad=abs(joint_offset-constant_center).max(0).tolist(),
                 h7_velocity_normalized_max_abs_error=velocity_err.tolist(),history_last_frame_max_abs_error=history_err,
                 history_shift_max_abs_error=history_shift_err,previous_action_max_abs_error=last_action_err,
                 pd_observation_cache_match_rows=int(cached.sum()),pd_observation_cache_paired_offset_rows=3,
                 pd_observation_cache_max_abs_error=cache_match_err,
                 pd_observation_same_header_id_max_abs_error=float(abs(pd_payload[idx]-obs).max()),
                 gyro_cache_age_us=np.quantile(age,[0,.5,1]).tolist(),
                 hip_target_fit_best_rms_rad=minimum,hip_target_extra_delay_equivalent_ms=[i for i,v in enumerate(target_err) if v<=minimum+1e-7],
                 hip_target_fit_rms_by_delay_rad=target_err,
                 raw_parking_windows=[w for w in summary['parking_windows'] if w['settled_after_2s_samples']],
                 physical_condition=summary['physical_condition'])
    return data,proof


def policies_and_inference(d):
    paths = {'SYSID-3000':WEIGHT,'Walk-4000':ref.weight('old-4000'),'A0-3000':ref.weight('a0-3000')}
    assert ref.digest(paths['Walk-4000'])==ref.WEIGHTS['old-4000'][1]
    assert ref.digest(paths['A0-3000'])==ref.WEIGHTS['a0-3000'][1]
    policies = {k:load_policy(p)[0].requires_grad_(False) for k,p in paths.items()}
    o,h,real = d['obs'].astype('f4'),d['history'].astype('f4'),d['action']
    assert np.isfinite(o).all() and np.isfinite(h).all() and np.isfinite(real).all()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ONNX),sess_options=opt,providers=['CPUExecutionProvider'])
    run = np.concatenate([session.run(['actions'],{'obs':o[i:i+1],'obs_history':h[i:i+1]})[0] for i in range(len(o))])
    with torch.inference_mode():
        pyt = policies['SYSID-3000'].act_inference(torch.from_numpy(o),torch.from_numpy(h))[0].numpy()
    result={}
    for name,est,base in (('onnx_vs_field',run,real),('torch_vs_field',pyt,real),('torch_vs_onnx',pyt,run)):
        err=abs(est.astype('f8')-base)
        result[name]=dict(max_abs_error=float(err.max()),mean_abs_error=float(err.mean()),
                          nonfinite_values=int((~np.isfinite(est)).sum()),
                          count_abs_error_above_1e_4=int((err>1e-4).sum()),
                          max_by_axis=err.max(0).tolist())
    return policies,result


def choose_windows(d):
    origin=int(d['origin'])
    m,g=d['model_us'],d['feedback_us']
    # The specified window is always retained. The strongest two-second window is
    # computed on the whole eligible grid before any simulator result is seen.
    f0=np.searchsorted(g,origin)
    stop=min(np.searchsorted(g,origin+73_960_000),len(g)-400)
    scans=[]
    for i in range(f0,stop,20):
        spec=spectrum(d['gyro'][i:i+400,0])
        scans.append((spec['band_rms_rad_s'],float((g[i]-origin)/1e6),spec['peak_8_13_hz']))
    strongest=max(scans)
    if strongest[1]>=.42:
        peak_span=(strongest[1]-.4,strongest[1],strongest[1]+2.)
    else:
        peak_span=(strongest[1],strongest[1],strongest[1]+2.)
    parked=(34.085,34.10,39.485)
    planned = [('specified_5_to_7',4.6,5.,7.),('measured_max_band',*peak_span),
               ('height_210_250',36.50,36.75,38.95),('middle_neutral',*parked),
               ('dynamic_drive_turn',46.,46.4,51.2)]
    windows=[]
    for name,start,score,end in planned:
        mi=int(np.searchsorted(m,origin+round(start*1e6)))
        gi=int(d['model_cache_rows'][mi])
        tick=int(g[gi])
        end_us=origin+round(end*1e6)
        n=int(np.ceil((end_us-tick)/10000))
        secs=n*.01
        guard=np.arange(tick,tick+round(secs*1e6),5000)
        assert d['valid'][ref.nearest(d['control_us'],guard)].all()
        cols=d['obs'][mi:mi+n,6:9]/SCALE
        ts=(m-origin)/1e6
        score_cmd=d['obs'][(ts>=score)&(ts<end),6:9]/SCALE
        w=dict(id=name,start_board_us=tick,end_board_us=tick+round(secs*1e6),first_model_row=mi,
               initial_raw_gyro_row=gi,duration_s=secs,start_s=(tick-origin)/1e6,
               score_s=[score,end],command_min=cols.min(0).tolist(),command_max=cols.max(0).tolist())
        w.update(score_command_min=score_cmd.min(0).tolist(),score_command_max=score_cmd.max(0).tolist())
        windows.append(w)
    return windows,dict(strongest_two_seconds_from_active_start_s=strongest[1],rms_rad_s=strongest[0],peak_hz=strongest[2])


def differential(x):
    return x[..., :2]+x[..., 2:4]


def policy_frf(policy,d,windows):
    phase=2*np.pi*np.arange(10)/10
    shifts=np.arange(-4,1)*.01
    hidx=[0,1,3,4]
    results={}
    raw={}
    for w in windows:
        lo,hi=w['score_s']
        eligible=np.flatnonzero(((d['model_us']-d['origin'])*1e-6>=lo)&((d['model_us']-d['origin'])*1e-6<hi))
        use=eligible[np.linspace(0,len(eligible)-1,24).astype(int)]
        o=torch.tensor(d['obs'][use],dtype=torch.float32)
        h=torch.tensor(d['history'][use],dtype=torch.float32)
        n,p=len(use),len(phase)
        oo=o[:,None,None,:].expand(n,len(FREQ),p,25).clone()
        hh=h[:,None,None,:].expand(n,len(FREQ),p,125).clone()
        unit=np.cos(phase[None,:,None]+2*np.pi*FREQ[:,None,None]*shifts)
        inc=torch.tensor(.25*.02*unit,dtype=torch.float32)
        with torch.inference_mode():
            outs=[]
            for sign in (-1,1):
                a=oo.clone(); b=hh.clone()
                a[...,0]+=sign*inc[...,4]
                b[...,::25]+=sign*inc
                block=policy.act_inference(a.reshape(-1,25),b.reshape(-1,125))[0].reshape(n,len(FREQ),p,6)
                outs.append(block[...,hidx].numpy())
        dif=differential((outs[1]-outs[0])/.04)
        response=(2/p)*np.einsum('nfpa,p->nfa',dif,np.exp(-1j*phase))
        raw[w['id']]=response
        avg=response.mean(0)
        results[w['id']]=dict(samples=n,perturbation_rad_s=.02,
             real=avg.real.tolist(),imag=avg.imag.tolist(),action_gain=abs(avg).tolist(),phase_deg=np.angle(avg,deg=True).tolist(),
             anchor_gain_quantiles=np.quantile(abs(response),[.1,.5,.9],axis=0).tolist(),
             frozen_position_pd_nm_gain=(10*abs(avg)).tolist())
    return results,raw


def get_real(d,w):
    real=ref.real_samples(d,w)
    gi=ref.nearest(d['feedback_us'],real['time_us'])
    real['height']=d['hip_height'][gi]
    real['raw_target']=d['raw_height_cmd'][gi]
    real['time_s']=(real['time_us']-d['origin'])/1e6
    return real


def scoring(real,sim,w):
    mask=(real['time_s']>=w['score_s'][0])&(real['time_s']<w['score_s'][1])
    raw={k:v[mask] for k,v in real.items()}
    row=sim[:len(mask)][mask]
    parsed=ref.errors(raw,row)
    result=ref.pool(parsed)
    low=signal.butter(4,8.,fs=200.,output='sos')
    smooth=lambda x:float(rms(signal.sosfiltfilt(low,x,axis=0)))
    result['lowpass_8hz_error_rms']={
        'hip_deg':smooth(parsed['hip_deg']), 'leg_mm':smooth(parsed['leg_mm']),
        'roll_deg':smooth(parsed['roll_pitch_deg'][:,0]), 'pitch_deg':smooth(parsed['roll_pitch_deg'][:,1]),
        'height_mm':smooth(1000*(row[:,17]-raw['height'])),
        'wheel_rad_s':smooth(row[:,8:10]-raw['velocity'][:,4:]),
    }
    result.update(hip_pooled_rmse_deg=float(rms(parsed['hip_deg'])),leg_pooled_rmse_mm=float(rms(parsed['leg_mm'])),
        wheel_all_rmse_rad_s=float(rms(row[:,8:10]-raw['velocity'][:,4:])),
        height_vs_real_rmse_mm=float(1000*rms(row[:,17]-raw['height'])),
        measured_gyro=spectrum(raw['gyro'][:,0]),simulation_gyro=spectrum(row[:,14]),
        measured_wheel_proxy_rms_m_s=float(rms(.0525*raw['velocity'][:,4:].mean(1))),
        simulation_wheel_proxy_rms_m_s=float(rms(.0525*row[:,8:10].mean(1))),
        measured_wheel_proxy_peak_m_s=float(abs(.0525*raw['velocity'][:,4:].mean(1)).max()),
        simulation_wheel_proxy_peak_m_s=float(abs(.0525*row[:,8:10].mean(1)).max()),
        falls_above_60_deg=ref.falls(row),samples=int(mask.sum()))
    for k,h in [('measured',raw['height']),('simulation',row[:,17])]:
        for target,c in [('actor',raw['observation'][:,8]/5.),('raw_command',raw['raw_target'])]:
            e=1000*(h-c)
            result[f'{k}_height_error_vs_{target}_mm']=dict(mean=float(e.mean()),mae=float(abs(e).mean()))
    return result


def complex_value(z):
    return dict(real=float(z.real),imag=float(z.imag),gain=float(abs(z)),phase_deg=float(np.angle(z,deg=True)))


def complex_fits(real,sim,probe,drive,policy_raw,proof,record_age_ms,transport_ms):
    frequencies=np.unique(np.round(np.r_[np.arange(8.,12.01,.25),9.9],3))
    time,torque,gyro=real['time_us'],differential(real['hip_applied']),real['gyro'][:,0]
    request=differential(real['pd'][:,:4])
    sim_tau=differential(sim[:,19:23])
    # A rank-one projection avoids attributing correlated front and rear drives
    # twice. Individual H1 values remain visible for comparison with past work.
    rows=[]
    rr=probe
    pt=np.arange(len(rr))*.005
    pk=(pt>=.45)&(pt<pt[-1]-.01)
    for hz in frequencies:
        x=ref.spectral_coefficients(time,np.column_stack((torque,gyro)),hz,.75)
        u,s,vh=np.linalg.svd(x[:,:2],full_matrices=False)
        mode=vh[0].conj()
        modal=x[:,:2]@mode
        response=x[:,2]
        full=np.linalg.lstsq(x[:,:2],response,rcond=.15)[0]
        dominant=mode*np.vdot(modal,response)/np.vdot(modal,modal)
        coh=float(abs(np.vdot(modal,response))**2/(np.vdot(modal,modal).real*np.vdot(response,response).real))
        real_pairs=[h1(time,torque[:,i],gyro,hz,.75) for i in (0,1)]
        sim_pairs=[h1(time,sim_tau[:,i],sim[:,14],hz,.75) for i in (0,1)]
        motor_h1=[h1(time,request[:,i],torque[:,i],hz,.75) for i in (0,1)]
        # The same against actual simulated applied torque around a common
        # trajectory, with independent front/rear +/- torque excitations.
        fcoef=np.exp(-2j*np.pi*hz*pt[pk])*np.hanning(pk.sum())
        gx=[]; tx=[]
        for plus,minus in ((1,2),(3,4)):
            diff=rr[pk,plus]-rr[pk,minus]
            vals=signal.detrend(np.column_stack((differential(diff[:,19:23]),diff[:,14])),axis=0)
            z=fcoef@vals
            gx.append(z[2]);tx.append(z[:2])
        npr=np.linalg.cond(tx)
        gprobe=np.linalg.lstsq(tx,gx,rcond=.1)[0]
        rows.append(dict(hz=float(hz),real_pair_H1=real_pairs,rigid_closed_loop_pair_H1=sim_pairs,
             measured_request_to_feedback_h1=motor_h1,
             real_over_rigid_pair_gain=[a['gain']/max(b['gain'],1e-12) for a,b in zip(real_pairs,sim_pairs,strict=True)],
             real_input_rank_ratio=float(s[-1]/s[0]),real_mode_coherence=coh,real_segments=len(x),
             dominant_mode_mechanical=[complex_value(z) for z in dominant],diagnostic_bivariate=[complex_value(z) for z in full],
             rigid_probe_inputs_condition=float(npr),rigid_probe_mechanical=[complex_value(z) for z in gprobe]))
        motor=np.array([transfer(row,hz) for row in drive])
        fi=np.argmin(abs(FREQ-hz))
        returns={}
        for name,r in policy_raw.items():
            response=r[:,fi,:]
            # H7 request is observed at cache age; the held policy output
            # contributes a 10-ms zero-order hold and latency range.
            zoh=np.sinc(.01*hz)*np.exp(-1j*np.pi*hz*.01)
            delays=transport_ms
            physical_phase=np.exp(-2j*np.pi*hz*(record_age_ms+delays)*.001)*zoh
            scalar=(response.mean(0)*10*motor)@dominant
            return_base=scalar*physical_phase[1]
            measured_motor=np.array([e['gain']*np.exp(1j*np.deg2rad(e['phase_deg'])) for e in motor_h1])
            alternative=(response.mean(0)*10*measured_motor)@dominant*physical_phase[1]
            dist=abs(ref.wrap(np.angle(return_base,deg=True)))
            returns[name]=dict(return_complex=complex_value(return_base),return_gain_db=float(20*np.log10(abs(return_base))),
                return_using_measured_actuator_h1=complex_value(alternative),
                needed_attenuation_db_if_uniform=max(0.,float(20*np.log10(abs(return_base)))),
                needed_attenuation_factor=max(1.,float(abs(return_base))),
                per_anchor_gain_quantiles=np.quantile(abs((response*10*motor)@dominant*physical_phase[1]),[.1,.5,.9]).tolist(),
                distance_from_positive_return_phase_deg=float(dist),
                signed_return_phase_deg=ref.wrap(np.angle(return_base,deg=True)),
                return_phase_vs_extra_transport_deg=np.angle(scalar*physical_phase,deg=True).tolist(),
                transport_assumptions_ms=delays.tolist(),phase_margin_deg=None)
        rows[-1]['conditional_loop_return']=returns
    crossings={}
    for name in policy_raw:
        entries=[x['conditional_loop_return'][name] for x in rows]
        phases=np.rad2deg(np.unwrap(np.deg2rad([e['signed_return_phase_deg'] for e in entries])))
        points=[]
        for j,(a,b) in enumerate(zip(entries[:-1],entries[1:])):
            x,y=a['return_gain_db'],b['return_gain_db']
            if x*y<0:
                w=-x/(y-x)
                points.append(dict(hz=float(frequencies[j]+w*(frequencies[j+1]-frequencies[j])),
                     apparent_phase_margin_deg=ref.wrap(phases[j]+w*(phases[j+1]-phases[j])),
                     descending=bool(y<x),coherence=min(rows[j]['real_mode_coherence'],rows[j+1]['real_mode_coherence'])))
        qualified=[e['return_gain_db'] for e,r in zip(entries,rows,strict=True) if r['real_mode_coherence']>=.5]
        crossings[name]=dict(apparent_unity_crossings=points,
             max_estimated_attenuation_db_in_coherent_points=max([0.,*qualified]))
    return dict(rows=rows,real_peak_is_apparent_in_loop=True,conditional_band=crossings,
                sensor_cache_age_ms=record_age_ms,probe_worlds=proof,
                phase_margin_note='The two in-loop input channels are correlated. The diagnostic return uses a rank-one observed mode, fixed-position PD and Stage 0. No independently measured open-loop unity crossing exists. Point phase distance is not phase margin.')


def cpu_stage(output):
    d,proof=decode()
    windows,scan=choose_windows(d)
    policies,inference=policies_and_inference(d)
    policy={}
    for name,p in policies.items():
        policy[name],_=policy_frf(p,d,windows)
    np.savez_compressed(output/'normalized.npz',**d)
    ref.write_json(output/'data-verified.json',dict(proof=proof,window_scan=scan,windows=windows,
                   inference=inference,policy_frequency_hz=FREQ.tolist(),policy_frf=policy))
    print('CPU',inference,[(w['id'],w['score_s']) for w in windows],scan,flush=True)


def replay_stage(output,reuse=False):
    from scripts.agent.real2sim.sysid3000_log_report import report
    check=ref.read(output/'data-verified.json')
    with np.load(output/'normalized.npz',allow_pickle=False) as f:d=dict(f)
    windows=check['windows']
    drive=ref.read(OLD/'actuator-fit-frozen.json')['front_rear_params_ms']
    recorded=output/'gpu-replay-traces.npz'
    probe_windows=windows[:2]
    if reuse:
        old=ref.read(output/'metrics.json')
        proof=old['replay_gpu_receipt']
        probe_proof=old['mechanical'][windows[0]['id']]['probe_worlds']
        with np.load(recorded,allow_pickle=False) as f:
            assert f['window_start_us'].tolist()==[w['start_board_us'] for w in windows]
            sim,probe=f['replay'],f['mechanical_probe']
    else:
        policy,meta=load_policy(WEIGHT)
        assert torch.cuda.is_available() and meta['control_timing']==dict(physics_dt=.001,pd_dt=.005,policy_dt=.01)
        policy=policy.to('cuda:0').requires_grad_(False)
        age=int(round(check['proof']['gyro_cache_age_us'][1]/1000))
        sim,proof=FieldReplay(d,windows,policy,meta['control'],drive,age).run()
        print('replay',proof,flush=True)
        probe,probe_proof=FieldReplay(d,probe_windows,policy,meta['control'],drive,age,probe=True).run()
        np.savez_compressed(recorded,replay=sim,mechanical_probe=probe,
                            window_start_us=[w['start_board_us'] for w in windows],sample_dt_s=.005)
    scores={w['id']:{p:scoring(get_real(d,w),sim[:,i,j],w) for i,p in enumerate(PLANTS)}
            for j,w in enumerate(windows)}
    linearizations={}
    for name,path in (('SYSID-3000',WEIGHT),('Walk-4000',ref.weight('old-4000')),('A0-3000',ref.weight('a0-3000'))):
        p,_=load_policy(path)
        _,linearizations[name]=policy_frf(p,d,probe_windows)
    frequency={}
    transport=np.quantile(check['proof']['hip_target_extra_delay_equivalent_ms'],[0.,.5,1.])
    for j,w in enumerate(probe_windows):
        raw=get_real(d,w)
        mask=(raw['time_s']>=w['score_s'][0])&(raw['time_s']<w['score_s'][1])
        real={k:v[mask] for k,v in raw.items()}
        bios={name:response[w['id']] for name,response in linearizations.items()}
        frequency[w['id']]=complex_fits(real,sim[:len(mask),2,j][mask],probe[:len(mask),:,j,:],drive,bios,
                                       probe_proof,check['proof']['gyro_cache_age_us'][1]/1000.,transport)
    old_rms=None
    old_path=ref.OUTPUT/'log3-normalized.npz'
    if old_path.exists():
        with np.load(old_path,allow_pickle=False) as old:
            st=ref.read(ref.OUTPUT/'stage0_windows.json')
            w=next(r for r in st['log3']['windows'] if r['id']=='height_main')
            s=ref.real_samples(old,w)
            old_rms=spectrum(s['gyro'][:,0])
    data=dict(check,replay_gpu_receipt=proof,replay=scores,mechanical=frequency,unpaired_old4000_full_main_window=old_rms)
    ref.write_json(output/'metrics.json',data)
    report(output,data)
    print('done',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--part',choices=('data','replay','rescore'),required=True)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.part=='data':
        args.output.mkdir(parents=True,exist_ok=False)
        cpu_stage(args.output)
    elif args.part=='replay':
        replay_stage(args.output)
    else:
        cpu_stage(args.output)
        replay_stage(args.output,reuse=True)
