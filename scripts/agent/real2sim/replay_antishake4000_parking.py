"""Audit Walk 4000 parking telemetry and replay a frozen policy on GPU."""
import argparse
import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from scipy import signal
from scipy.spatial.transform import Rotation
import torch

from ct_mjlab.fudan_ppo_walk.policy import load_policy
from scripts.agent.real2sim import diagnose_antishake4000_log as original


ref = original.ref
OUT = original.ROOT/'artifacts/real2sim/20261208-antishake4000-parking-replay-01'
ZIP = ref.ZROOT/'旧车SYSID抗抖4000最新停车交接_20261208.zip'
ZIP_SHA = '09803d80831a079241eec55b3acc890a7e73203418dec95adcede6dccc812db5'
WHEEL_RADIUS_M = .0525
DT = .005
FS = 200
WINDOWS = (1,3,4,5,6,10,11)
REPLAY_NUMBERS = (1,4,5)
SPECTRAL_NAMES = ('pitch_imu_deg','pitch_obs3_deg','target_v_m_s','roll_v_m_s','wrong_sum_m_s')


def wheel_forward(wheel):
    return WHEEL_RADIUS_M * (wheel[...,0]-wheel[...,1]) * .5


def wheel_sum(wheel):
    return WHEEL_RADIUS_M * (wheel[...,0]+wheel[...,1]) * .5


def quantities(values):
    return dict(mean=float(values.mean()),std=float(values.std()),
                rms=float(np.sqrt(np.mean(values**2))),peak_abs=float(abs(values).max()),
                peak_to_peak=float(np.ptp(values)))


def spectral(pitch, obs3, target, actual, wrong):
    x=np.stack((pitch,obs3,target,actual,wrong))
    params=dict(fs=FS,nperseg=min(800,x.shape[-1]),nfft=4000)
    assert x.shape[1]>=400 and np.isfinite(x).all()
    freq, psd=signal.welch(x,**params)
    band=(freq>=.3)&(freq<=5.)
    tug=(freq>=1.5)&(freq<=2.)
    where=np.flatnonzero(band)
    indices=where[np.argmax(psd[:,band],axis=1)]
    actual_i=int(indices[SPECTRAL_NAMES.index('roll_v_m_s')])
    harmonic_i=int(np.flatnonzero(tug)[np.argmax(psd[SPECTRAL_NAMES.index('roll_v_m_s'),tug])])
    scores={}
    for y,source,estimate,i in zip(x,SPECTRAL_NAMES,psd,indices,strict=True):
        scores[source]=dict(quantities(y),peak_hz=float(freq[i]),
                band_1p5_2_hz_rms=float(np.sqrt(np.trapezoid(estimate[tug],freq[tug]))))
    transfer,harmonic={},{}
    for a,b in ((0,2),(0,3),(1,2),(1,3),(2,3),(0,4)):
        _, cross=signal.csd(x[a],x[b],**params)
        for result,index in ((transfer,actual_i),(harmonic,harmonic_i)):
            power=psd[a,index]*psd[b,index]
            phase=float(np.angle(cross[index],deg=True)) if power>1e-24 else None
            coh=float(np.clip(abs(cross[index])**2/power,0.,1.)) if power>1e-24 else None
            result[f'{SPECTRAL_NAMES[a]}__to__{SPECTRAL_NAMES[b]}']=dict(
                frequency_hz=float(freq[index]),coherence=coh,phase_deg=phase)
    seg=params['nperseg']
    return dict(signals=scores,cross_at_actual_forward_peak=transfer,cross_in_1p5_2_hz=harmonic,
                welch_segments=1+(x.shape[-1]-seg)//(seg//2),
                spectral_segment_s=seg/FS,frequency_grid_hz=.05),freq,psd


def measure(d,rows):
    f=d['feedback_at_control'][rows]
    w=d['velocity'][rows,4:]
    pitch=Rotation.from_quat(d['quat'][f],scalar_first=True).as_euler('xyz',degrees=True)[:,1]
    obs3=np.rad2deg(np.arcsin(d['control_obs'][rows,3].clip(-1.,1.)))
    target,actual,wrong=wheel_forward(d['target'][rows,4:]),wheel_forward(w),wheel_sum(w)
    result,freq,psd=spectral(pitch,obs3,target,actual,wrong)
    # The geometry CSV's named pitch column differs from the quaternion used in deployment.
    auxiliary=np.rad2deg(d['measured_euler'][f,1])
    extra,_,_=spectral(auxiliary,obs3,target,actual,wrong)
    result['geometry_pitch_rad_column']=extra['signals']['pitch_imu_deg']
    result['geometry_pitch_cross_at_actual_forward_peak']=extra['cross_at_actual_forward_peak']['pitch_imu_deg__to__roll_v_m_s']
    result['quaternion_pitch_rate_vs_gyro_y_corr']=float(np.corrcoef(
        np.gradient(pitch,DT),np.rad2deg(d['gyro'][f,1]))[0,1])
    result['geometry_pitch_vs_quaternion_pitch_corr']=float(np.corrcoef(auxiliary,pitch)[0,1])
    return result,freq,psd


def corrected_windows(data,archive_stats):
    d=data
    c=d['control_us']
    command=d['control_obs']
    zero=d['valid'] & (abs(command[:,6]/2)<.01) & (abs(command[:,7]/.25)<.01)
    connected=(np.diff(c)>0)&(np.diff(c)<=7500)&(np.diff(d['pd_sequence'])==1)&(np.diff(d['pd_reset_count'])==0)
    starts=np.flatnonzero(zero & ~np.r_[False,zero[:-1]&connected])
    ends=np.flatnonzero(zero & ~np.r_[zero[1:]&connected,False])
    findings={}
    all_windows=[]
    for number,(lo,hi,archived) in enumerate(zip(starts,ends,archive_stats,strict=True),start=1):
        assert number==archived['number'] and c[lo]==archived['start_h7_us'] and c[hi]==archived['end_h7_us']
        taken=np.arange(lo,hi+1)
        chosen=taken[c[taken]-c[lo]>=2_000_000]
        assert len(taken)==archived['samples'] and len(chosen)==archived['settled_after_2s_samples']
        all_windows.append(dict(number=number,start_h7_us=int(c[lo]),end_h7_us=int(c[hi]),samples=len(taken),
                                settled_samples=len(chosen),duration_s=float((c[hi]-c[lo])/1e6)))
        if not len(chosen):
            continue
        stats,_,_=measure(d,chosen)
        f=d['feedback_at_control'][chosen]
        wrong=stats['signals']['wrong_sum_m_s']
        np.testing.assert_allclose([wrong['rms'],wrong['peak_abs']],
            [archived['settled_wheel_speed_rms_m_s'],archived['settled_wheel_speed_peak_m_s']],rtol=0.,atol=2e-8)
        findings[str(number)]=dict(all_windows[-1],settled_first_h7_us=int(c[chosen[0]]),stats=stats,
                model_height_m=quantities(d['control_obs'][taken,8]/5.),
                raw_leg_command_m=quantities(d['raw_height_cmd'][f]),measured_hip_height_m=quantities(d['hip_height'][f]),
                hip_velocity_mean_rad_s=d['velocity'][chosen,:4].mean(0).tolist())
    assert tuple(map(int,findings))==WINDOWS and findings['4']['settled_samples']==4618
    assert findings['4']['start_h7_us']==101025130 and findings['4']['end_h7_us']==126110133
    return findings,all_windows


def wheel_sign_audit(d,geometry_wheel):
    forward=d['valid'] & (d['control_obs'][:,6]>1.)
    ticks=d['feedback_at_control'][forward]
    vel=d['velocity'][forward,4:]
    pd_to_geometry=float(abs(vel*[1,-1]-geometry_wheel[ticks]).max())
    assert pd_to_geometry<1e-6 and vel[:,0].mean()>0. and vel[:,1].mean()<0.
    return dict(forward_pd_rows=int(forward.sum()),both_expected_sign_rows=int(((vel[:,0]>0)&(vel[:,1]<0)).sum()),
                left_positive_rows=int((vel[:,0]>0).sum()),right_negative_rows=int((vel[:,1]<0).sum()),
                yaw_command_nonzero_rows=int((abs(d['control_obs'][forward,7])>.0025).sum()),
                pd_wheel_mean_rad_s=vel.mean(0).tolist(),geo_wheel_mean_rad_s=geometry_wheel[ticks].mean(0).tolist(),
                pd_to_geo_sign=[1,-1],pd_to_geo_max_abs_rad_s=pd_to_geometry,
                corrected_forward=quantities(wheel_forward(vel)),wrong_sum=quantities(wheel_sum(vel)),
                both_are_wheel_kinematic_proxies=True)


def write_corrected_csv(out,windows):
    with (out/'corrected-parking-windows.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('number','start_h7_us','end_h7_us','samples_after_2s','forward_mean_m_s','forward_rms_m_s',
                         'forward_peak_m_s','forward_peak_hz','old_sum_mean_m_s','old_sum_rms_m_s','old_sum_peak_m_s',
                         'pitch_imu_mean_deg','pitch_imu_p2p_deg','pitch_imu_peak_hz'))
        for k,w in windows.items():
            s=w['stats']['signals']
            a,b,p=s['roll_v_m_s'],s['wrong_sum_m_s'],s['pitch_imu_deg']
            writer.writerow([k,w['start_h7_us'],w['end_h7_us'],w['settled_samples'],
                a['mean'],a['rms'],a['peak_abs'],a['peak_hz'],b['mean'],b['rms'],b['peak_abs'],p['mean'],p['peak_to_peak'],p['peak_hz']])


def verify(out):
    assert ref.digest(original.WEIGHT)==original.WEIGHT_SHA and ref.digest(original.ONNX)==original.ONNX_SHA
    torch.set_num_threads(1)
    with ZipFile(ZIP) as z:
        root,proof=original.audit_archive(ZIP,ZIP_SHA,z)
        identity=json.loads(z.read(f'{root}/运行身份/runtime-identity.json'))
        interface=json.loads(z.read(f'{root}/模型/interface.json'))
        assert identity['model_tag']==original.MODEL
        assert interface['onnx_sha256']==original.ONNX_SHA and interface['checkpoint_sha256']==original.WEIGHT_SHA
        assert z.read(f'{root}/模型/policy.onnx')==original.ONNX.read_bytes()
        # Adapt only the archive layout. All reconstruction rules stay identical to the prior audit.
        view=SimpleNamespace(read=lambda path:z.read(path.replace(f'{root}/第1段/',f'{root}/数据/',1)))
        d,input_metrics,o,h=original.decode_trial(view,root,1,20127,10063)
        source=json.loads(z.read(f'{root}/数据/analysis.json'))
        p=np.genfromtxt(io.BytesIO(z.read(f'{root}/数据/h7-pd.csv')),delimiter=',',names=True,
                       usecols=('sequence','reset_count'),encoding='utf-8-sig')
        d['pd_sequence']=p['sequence'].astype('i8')
        d['pd_reset_count']=p['reset_count'].astype('i8')
        g=np.genfromtxt(io.BytesIO(z.read(f'{root}/数据/h7-geometry.csv')),delimiter=',',names=True,
                       usecols=('wheel_velocity_l_rad_s','wheel_velocity_r_rad_s'),encoding='utf-8-sig')
        wheel_g=np.column_stack((g['wheel_velocity_l_rad_s'],g['wheel_velocity_r_rad_s']))
    assert input_metrics['pd_cache_rows']==10063
    policy,meta=load_policy(original.WEIGHT)
    assert meta['iterations']==4000 and meta['control_timing']==dict(physics_dt=.001,pd_dt=.005,policy_dt=.01)
    policy.eval().requires_grad_(False)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    sess=ort.InferenceSession(str(original.ONNX),sess_options=opt,providers=['CPUExecutionProvider'])
    assert sess.get_providers()==['CPUExecutionProvider']
    all_results=dict(logged=original.inference(policy,sess,d['obs'],d['history'],d['action']),
                     reconstructed=original.inference(policy,sess,o,h,d['action']))
    windows,all_windows=corrected_windows(d,source['parking_windows'])
    result=dict(archive=proof,checkpoint_sha256=original.WEIGHT_SHA,onnx_sha256=original.ONNX_SHA,
                model_tag=original.MODEL,model_id=4000,inference=all_results,observation_pd=input_metrics,
                wheel_sign=wheel_sign_audit(d,wheel_g),windows=windows,all_neutral_windows=all_windows,
                wheel_axes='PD/model local wheel axes; geometry RW is sign-converted; not independent ground velocity',
                observation_pitch='asin(obs[3]) rad, reported in degrees, deployed gravity offset included',
                imu_pitch='Euler pitch derived from recorded imu quaternion used by inference, separate from geometry pitch_rad column',
                spectrum='200 Hz Hann Welch, 4 s segments, half overlap, 0.3–5 Hz peak, signed phase from first to second',
                optimizer_updates=0)
    np.savez_compressed(out/'normalized.npz',**d)
    ref.write_json(out/'stage1_verify_and_real_stats.json',result)
    write_corrected_csv(out,windows)
    print('Verified 10063 frames. Window 4:',windows['4']['stats'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--stage',choices=['all','verify','gpu','sensitivity','report'],default='all')
    args=parser.parse_args()
    if args.stage in ('all','verify'):
        args.output.mkdir(parents=True,exist_ok=False)
        verify(args.output)
    if args.stage!='verify':
        from scripts.agent.real2sim import antishake4000_parking_gpu as gpu
        if args.stage in ('all','gpu'):
            gpu.replay(args.output)
        if args.stage in ('all','sensitivity'):
            gpu.sensitivity(args.output)
        if args.stage in ('all','report'):
            gpu.report(args.output)


if __name__=='__main__':
    main()
