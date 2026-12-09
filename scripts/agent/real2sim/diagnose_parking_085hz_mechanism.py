"""Diagnose the measured 0.85 Hz parking oscillation with frozen MuJoCo Warp replay."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation

from scripts.agent.real2sim import parking_085hz_gpu as gpu

park = gpu.park
ref = park.ref
audit = park.audit
ROOT = park.original.ROOT
PREVIOUS = ROOT/'artifacts/real2sim/20261208-antishake4000-parking-replay-01'
OUT = ROOT/'artifacts/real2sim/20261208-parking-085hz-mechanism-01'
FREQ = gpu.FREQ
FS = 200.
PITCH = 'pitch_imu_deg'
SPEED = 'roll_v_m_s'
OMEGA = 'omega_rad_s'
ROUTES = (('target_m_s','wheel_m_s'),('request_nm','wheel_m_s'),('request_nm','pitch_deg'),
          ('request_nm','pitch_rate_deg_s'))


def verify_inputs():
    assert ref.digest(audit.ZIP)==audit.ZIP_SHA and ref.digest(park.original.WEIGHT)==park.original.WEIGHT_SHA
    original=ref.read(PREVIOUS/'stage1_verify_and_real_stats.json')
    previous=ref.read(PREVIOUS/'stage2_gpu_repro.json')
    assert original['checkpoint_sha256']==park.original.WEIGHT_SHA
    assert original['archive']['zip_sha256']==audit.ZIP_SHA and original['optimizer_updates']==previous['optimizer_updates']==0
    w=original['windows']['4']
    assert [w[k] for k in ('start_h7_us','end_h7_us','settled_samples')]==[101025130,126110133,4618]
    return original


def sign(d):
    torque=(d['pd'][:,4]-d['pd'][:,5])/2
    wheel=audit.wheel_forward(d['velocity'][:,4:])
    forward=d['valid']&(d['control_obs'][:,6]>1.)
    acceleration=signal.savgol_filter(wheel,31,3,deriv=1,delta=.005)
    corr=float(np.corrcoef(torque[forward],acceleration[forward])[0,1])
    opposite=float(np.corrcoef(-torque[forward],acceleration[forward])[0,1])
    assert corr>.50 and opposite<-.50
    return dict(pairs=int(forward.sum()),pearson_corr=corr,reversed_corr=opposite,
                acceleration='31 sample (155 ms) Savitzky-Golay derivative, evaluated at the same H7 tick')


def measured(d,w):
    time=d['control_us']
    rows=np.flatnonzero(d['valid']&(time>=w['settled_first_h7_us'])&(time<=w['end_h7_us']))
    f=d['feedback_at_control'][rows]
    assert len(rows)==4618 and np.max(abs(np.diff(time[rows])-5000))<10
    wheels=d['velocity'][rows,4:]*[1.,-1.]
    requests=d['pd'][rows,4:]*[1.,-1.]
    pitch=Rotation.from_quat(d['quat'][f],scalar_first=True).as_euler('xyz',degrees=True)[:,1]
    channels=dict(target_m_s=audit.wheel_forward(d['target'][rows,4:]),wheel_m_s=.0525*wheels.mean(1),
        request_nm=requests.mean(1),pitch_deg=pitch,pitch_rate_deg_s=np.rad2deg(d['gyro'][f,1]))
    hip_p=np.rad2deg(d['current'][rows,:4])
    hip_t=d['pd'][rows,:4]
    return (time[rows]-time[rows[0]])/1e6,channels,wheels,requests,hip_p,hip_t


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype('i1'))).reshape(-1,2)


def distribution(x):
    if not len(x):
        return dict(n=0)
    q=np.quantile(x,[.1,.5,.9,1.])
    return dict(n=len(x),p10=float(q[0]),median=float(q[1]),p90=float(q[2]),max=float(q[3]))


def dead_zone(omega,tau,cut=.02/.0525):
    inside=abs(omega)<cut
    episodes=[(a,b) for a,b in spans(inside) if a>0 and b<len(inside)]
    reversals=[(a,b) for a,b in episodes if omega[a-1]*omega[b]<0.]
    release=np.array([abs(tau[b]) for _,b in reversals])
    release_directed=np.array([tau[b]*np.sign(omega[b]) for _,b in reversals])
    return dict(zero_band_abs_rad_s=cut, near_zero_abs_request_nm=distribution(abs(tau[inside])),
                near_zero_request_nm=distribution(tau[inside]),
                completed_episodes=len(episodes), reversal_episodes=len(reversals),
                any_episode_dwell_ms=distribution(np.array([5.*(b-a) for a,b in episodes])),
                reversal_dwell_ms=distribution(np.array([5.*(b-a) for a,b in reversals])),
                reversal_release_abs_request_nm=distribution(release),
                reversal_release_forward_directed_request_nm=distribution(release_directed),
                time_in_zero_fraction=float(inside.mean()),
                interpretation='first sample outside |v|<0.02 m/s after a real reversal, not actuator torque or static friction')


def transfer(x,y,hz):
    args=dict(fs=FS,nperseg=800,noverlap=400,nfft=4000)
    f,px=signal.welch(x,**args)
    _,py=signal.welch(y,**args)
    _,pxy=signal.csd(x,y,**args)
    idx=int(np.argmin(abs(f-hz)))
    assert abs(f[idx]-hz)<1e-9 and px[idx]>1e-16
    h=pxy[idx]/px[idx]
    coherence=float(np.clip(abs(pxy[idx])**2/(px[idx]*py[idx]),0.,1.)) if py[idx]>1e-20 else 0.
    return dict(gain=float(abs(h)),phase_deg=float(np.angle(h,deg=True)),coherence=coherence,
                input_asd=float(np.sqrt(px[idx])),output_asd=float(np.sqrt(py[idx])),
                welch_segments=1+(len(x)-800)//400)


def spectra(ch,hz):
    return {f'{a}__{b}':transfer(ch[a],ch[b],hz) for a,b in ROUTES}


def fits_at(x,hz):
    """Median one-sided fitted peak amplitude over available 4 s Hann segments."""
    window=np.hanning(800)
    basis=np.exp(-2j*np.pi*hz*np.arange(800)/FS)*window
    values=[2.*abs(basis@signal.detrend(x[i:i+800]))/window.sum()
            for i in range(0,len(x)-799,400)]
    return float(np.median(values))


def hips(ch,q,t):
    result={}
    for i,axis in enumerate(('LF','LR','RF','RR')):
        result[axis]=dict(hip_angle_peak_at_085_deg=fits_at(q[:,i],.85),
                          hip_request_peak_at_085_nm=fits_at(t[:,i],.85),
                          angle_p2p_deg=float(np.ptp(q[:,i])),
                          angle_from_wheel_request=transfer(ch['request_nm'],q[:,i],.85),
                          request_from_wheel_request=transfer(ch['request_nm'],t[:,i],.85),
                          angle_from_pitch=transfer(ch['pitch_deg'],q[:,i],.85),
                          request_from_pitch=transfer(ch['pitch_deg'],t[:,i],.85))
    return result


def gpu_channels(y):
    return dict(target_m_s=y[:,2],wheel_m_s=y[:,3],request_nm=(y[:,12]-y[:,13])/2.,
                pitch_deg=y[:,0],pitch_rate_deg_s=signal.savgol_filter(y[:,0],21,3,deriv=1,delta=.005))


def reversal_probe(out):
    path=out/'gpu-reversal-probe.npz'
    if path.is_file():
        with np.load(path,allow_pickle=False) as z:
            raw=z['trace']
        rec=ref.read(out/'gpu-reversal-probe-receipt.json')
    else:
        raw,candidates,receipt=gpu.controlled(park.gpu_inputs(PREVIOUS),frequencies=(.85,),amplitudes=(.32,))
        np.savez_compressed(path,trace=raw)
        rec=dict(candidates=candidates,receipt=receipt)
        ref.write_json(out/'gpu-reversal-probe-receipt.json',rec)
    assert raw.shape==(4800,2,len(park.FIELDS)) and not any(rec['receipt']['warp_status'])
    assert np.isfinite(raw).all() and rec['receipt']['optimizer_updates']==0
    a,b=raw[1200:].transpose(1,0,2)
    dz={k:[dead_zone(q[:,8+i]*direction,q[:,12+i]*direction) for q in (a,b)]
        for i,(k,direction) in enumerate((('LW',1),('RW',-1)))}
    return dict(rec,hz=.85,target_added_amplitude_m_s=.32,
                transfer=spectra(gpu_channels((a-b)/2.),.85),
                zero_zone_each_polarity=dz,
                purpose='check whether allowing crossings changes the apparent breakaway statistics'),raw


def stage1(out, include_reversal=True):
    previous=verify_inputs()
    d=park.load_run(PREVIOUS)
    time,channels,wheels,requests,q,tau=measured(d,previous['windows']['4'])
    signs=sign(d)
    measured_spectrum={str(f):spectra(channels,f) for f in FREQ}
    expected=previous['windows']['4']['stats']['cross_at_actual_forward_peak']['target_v_m_s__to__roll_v_m_s']
    assert abs(measured_spectrum['0.85'][f'{ROUTES[0][0]}__{ROUTES[0][1]}']['phase_deg']-expected['phase_deg'])<1e-7
    probe_path=out/'gpu-frequency-probes.npz'
    if not probe_path.is_file():
        raw,candidates,receipt=gpu.controlled(park.gpu_inputs(PREVIOUS))
        np.savez_compressed(probe_path,trace=raw)
        ref.write_json(out/'gpu-frequency-probe-receipt.json',dict(candidates=candidates,receipt=receipt))
    else:
        with np.load(probe_path,allow_pickle=False) as z: raw=z['trace']
        record=ref.read(out/'gpu-frequency-probe-receipt.json')
        candidates,receipt=record['candidates'],record['receipt']
    assert receipt['backend']=='mujoco_warp_gpu' and not any(receipt['warp_status'])
    assert np.isfinite(raw).all() and receipt['optimizer_updates']==0 and raw.shape==(4800,8,len(park.FIELDS))
    probe_time=np.arange(len(raw))*.005
    steady=probe_time>=6.
    simulated={}
    comparative={}
    for j,f in enumerate(FREQ):
        estimates={}
        for h,a in enumerate((.10,.18)):
            pos,neg=raw[steady,4*j+2*h],raw[steady,4*j+2*h+1]
            assert candidates[4*j+2*h]['probe']==dict(hz=f,amp_m_s=a)
            odd=(pos-neg)/2.
            responses=spectra(gpu_channels(odd),f)
            estimates[str(a)]=dict(transfer=responses,signal_peaks={k:fits_at(v,f) for k,v in gpu_channels(odd).items()},
                zero_zone_each_polarity=[
                    {name:dead_zone(test[:,8+i]*direction,test[:,12+i]*direction)
                     for i,(name,direction) in enumerate((('LW',1),('RW',-1)))}
                    for test in (pos,neg)])
        simulated[str(f)]=estimates
        real=measured_spectrum[str(f)]
        comparative[str(f)]={}
        for route,est in estimates['0.1']['transfer'].items():
            obs=real[route]
            phase=float(ref.wrap(obs['phase_deg']-est['phase_deg']))
            comparative[str(f)][route]=dict(real=obs,gpu=est,
                real_minus_gpu_db=float(20*np.log10(obs['gain']/est['gain'])),
                real_minus_gpu_phase_deg=phase,
                phase_difference_as_ms_if_pure_delay=float(-1000*phase/(360*f)),
                gpu_018=estimates['0.18']['transfer'][route])
    dz={name:dead_zone(wheels[:,i],requests[:,i]) for i,name in enumerate(('LW','RW'))}
    hip=hips(channels,q,tau)
    theoretical_inertia=.5*17.10*.0525**2+.003980074964029313
    ideal={str(f):dict(phase_deg=float(-np.rad2deg(np.arctan(2*np.pi*f*theoretical_inertia/.1))),
                       gain=float(1./np.hypot(1.,2*np.pi*f*theoretical_inertia/.1))) for f in FREQ}
    reversal,raw_reversal=reversal_probe(out) if include_reversal else (None,None)
    report=dict(window=4,steady_frames=len(time),wheel_request_sign=signs,
                archive_sha256=audit.ZIP_SHA,checkpoint_sha256=park.original.WEIGHT_SHA,
                normalized_input_sha256=ref.digest(PREVIOUS/'normalized.npz'),
                wheel_friction_nominal_nm=gpu.BASE_WHEEL,measured_zero_region=dz,
                main_real_085_amplitudes={k:fits_at(v,.85) for k,v in channels.items()},
                hip_participation=hip,real_transfer=measured_spectrum,gpu_probe_transfer=simulated,
                frequency_comparison=comparative,gpu_receipt=receipt,candidates=candidates,
                mech_analytic_reference=dict(per_wheel_effective_inertia_kg_m2=theoretical_inertia,
                    model='linear wheel proportional controller around rigid translation, excludes hip coupling',
                    target_to_wheel=ideal),
                method='Welch H1, 4 s Hann, 50% overlap. Real channels are endogenous closed-loop measurements; GPU uses coherent odd response to paired target injection while keeping the learned policy active.',
                probe_reference='post-action-FIFO wheel PD target, same published wheel target stage as field recording',
                response_units={'target_m_s__wheel_m_s':'m/s per m/s','request_nm__wheel_m_s':'(m/s)/(N m)',
                                'request_nm__pitch_deg':'deg/(N m)','request_nm__pitch_rate_deg_s':'(deg/s)/(N m)'},
                reversal_probe=reversal,optimizer_updates=0)
    ref.write_json(out/'stage1_wheel_pitch_id.json',report)
    plot_identification(out,wheels,requests,report,raw_reversal)
    print('Stage 1',comparative,'static',dz,flush=True)


def plot_identification(out,wheels,requests,report,raw_reversal):
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    # Trace four seconds as connected lines and show the remaining data lightly.
    for i,name in enumerate(('LW','RW')):
        acc=signal.savgol_filter(wheels[:,i],21,3,deriv=1,delta=.005)
        for row,(x,label) in enumerate(((wheels[:,i],'Wheel speed (rad/s)'),(acc,'Wheel angular acceleration (rad/s²)'))):
            ax=axes[row,i]
            ax.scatter(x[::4],requests[::4,i],s=4,alpha=.20,color='#25637e',label='23 s')
            ax.plot(x[150:950],requests[150:950,i],lw=.9,color='#c2513a',label='4 s examples')
            if raw_reversal is not None:
                q=raw_reversal[1200:,0]
                side=(1.,-1.)[i]
                w=q[:,8+i]*side
                coord=w if row==0 else signal.savgol_filter(w,21,3,deriv=1,delta=.005)
                ax.plot(coord[120:700],q[120:700,12+i]*side,color='#598739',lw=.8,label='GPU ±0.32 m/s probe')
            ax.axhline(gpu.BASE_WHEEL,color='0.55',ls='--',lw=.8)
            ax.axhline(-gpu.BASE_WHEEL,color='0.55',ls='--',lw=.8)
            if row==0:
                cut=.02/.0525
                ax.axvspan(-cut,cut,color='#d6c56a',alpha=.25)
            ax.set(title=name,xlabel=label,ylabel='Directed wheel PD request (N m)')
            ax.grid(alpha=.23)
    axes[0,0].legend()
    fig.suptitle('Real window 4 | apparent reversal loops in forward coordinates')
    fig.savefig(out/'wheel_request_hysteresis.png',dpi=155)
    plt.close(fig)

    labels=['Target → speed','Request → speed','Request → pitch','Request → pitch rate']
    rows=report['frequency_comparison']
    fig,axes=plt.subplots(2,2,figsize=(11,7.2),layout='constrained')
    pos=np.arange(4)
    for col,(key,metrics) in enumerate(rows.items()):
        db=[v['real_minus_gpu_db'] for v in metrics.values()]
        deg=[v['real_minus_gpu_phase_deg'] for v in metrics.values()]
        for ax,values,title,unit in ((axes[0,col],db,f'{key} Hz gain difference','dB'),
                                    (axes[1,col],deg,f'{key} Hz phase difference','deg')):
            ax.barh(pos,values,color='#246d81')
            ax.set(yticks=pos,yticklabels=labels,xlabel=f'Real minus GPU ({unit})',title=title)
            ax.axvline(0,color='0.45')
            ax.grid(axis='x',alpha=.21)
    fig.savefig(out/'frequency_response_comparison.png',dpi=155)
    plt.close(fig)


def narrow(x):
    f,p=signal.welch(x,fs=FS,nperseg=min(1600,len(x)),nfft=8000)
    region=(f>=.75-1e-9)&(f<=.95+1e-9)
    return float(np.sqrt(np.trapezoid(p[region],f[region])))


def score_trace(x,mask):
    y=x[mask]
    summary=park.metric(x,mask)
    s=summary['signals']
    for name,axis in ((SPEED,3),(PITCH,0)):
        v=y[:,axis]
        whole=narrow(v)
        first=narrow(v[:len(v)//2])
        last=narrow(v[len(v)//2:])
        s[name].update(band_075_095_rms=whole,first_half_band_rms=first,last_half_band_rms=last)
    return summary


def classify(sim,real):
    """Predeclared gates exclude noise peaks, drift-only trajectories and decaying transients."""
    s,r=sim['signals'],real['signals']
    speed,pitch=s[SPEED],s[PITCH]
    ratios=dict(speed_rms=speed['rms']/r[SPEED]['rms'],speed_peak=speed['peak_abs']/r[SPEED]['peak_abs'],
                pitch_p2p=pitch['peak_to_peak']/r[PITCH]['peak_to_peak'],
                speed_band=speed['band_075_095_rms']/r[SPEED]['band_075_095_rms'],
                pitch_band=pitch['band_075_095_rms']/r[PITCH]['band_075_095_rms'])
    drift=abs(speed['mean']-r[SPEED]['mean'])
    band=.75-1e-8<=speed['peak_hz']<=.95+1e-8 and .75-1e-8<=pitch['peak_hz']<=.95+1e-8
    sustained=all(q['last_half_band_rms']>=.5*q['first_half_band_rms'] for q in (speed,pitch))
    amplitude=all(.7<=ratios[k]<=1.3 for k in ('speed_rms','speed_peak','pitch_p2p'))
    band_amplitude=all(.5<=ratios[k]<=2. for k in ('speed_band','pitch_band'))
    co=sim['cross_at_actual_forward_peak']['pitch_imu_deg__to__roll_v_m_s']['coherence']
    coherence=co is not None and co>=.7
    stable=not sim['attitude_over_60deg']
    mode=bool(band and band_amplitude and sustained and coherence and stable)
    qualified=mode and amplitude and drift<=.03
    log_error=sum(abs(np.log(max(x,1e-6))) for x in ratios.values())
    freq_error=abs(speed['peak_hz']-r[SPEED]['peak_hz'])+abs(pitch['peak_hz']-r[PITCH]['peak_hz'])
    rank=float(log_error+5.*freq_error+10.*drift+20.*(not stable))
    return dict(target_band_peaks=bool(band),band_amplitudes_close=band_amplitude,sustained_last_half=sustained,
                gross_amplitudes_close=amplitude,coherence_ok=coherence,no_large_attitude=stable,
                limit_cycle_like=mode,full_reproduction=bool(qualified),ratios=ratios,drift_error_m_s=drift,
                ranking_score=rank)


def evaluate(inputs,k,variants):
    d,source,*_=inputs
    real=source['windows'][str(k)]
    w=park.window_plan(d,real,0. if k==1 else 1.5)
    time,truth,mask=park.real_trace(d,w)
    assert int(mask.sum())==real['settled_samples']
    x,receipt=gpu.simulate(inputs,w,variants)
    actual=score_trace(truth,mask)
    actual['body_forward_m_s']=None
    data={}
    for i,c in enumerate(variants):
        s=score_trace(x[:,i],mask)
        data[c['label']]=dict(candidate=c,metrics=s,comparison=classify(s,actual))
    return dict(window=w,true_metrics=actual,receipts=[receipt],candidates=data),(
        time,mask,np.delete(truth,park.BASE_FORWARD_COL,axis=-1),x)


def scan(out):
    verify_inputs()
    inputs=park.gpu_inputs(PREVIOUS)
    result,traces=evaluate(inputs,4,gpu.singles())
    arrays=dict(window_time_s=traces[0],mask=traces[1],measured=traces[2],singles=traces[3])
    checked=ref.read(PREVIOUS/'stage2_gpu_repro.json')['recorded_windows']['4']['sim'][park.REF_MODEL]['signals']
    new=result['candidates']['baseline']['metrics']['signals']
    # Compare the same replay to rule out accidentally modifying the baseline during model batching.
    baseline_difference={k:{stat:new[k][stat]-checked[k][stat] for stat in ('mean','rms')}
                         for k in (SPEED,PITCH)}
    assert abs(baseline_difference[SPEED]['rms'])<.001 and abs(baseline_difference[PITCH]['rms'])<.01
    if not any(x['comparison']['full_reproduction'] for x in result['candidates'].values()):
        compact,extra=evaluate(inputs,4,gpu.paired_candidates())
        arrays['compact_pair']=extra[3]
        result['candidates'].update(compact['candidates'])
        result['receipts'].extend(compact['receipts'])
    values={k:v for k,v in result['candidates'].items() if k!='baseline' and v['comparison']['no_large_attitude']}
    ranked=sorted(values,key=lambda k:(not values[k]['comparison']['full_reproduction'],
                                       not values[k]['comparison']['limit_cycle_like'],
                                       values[k]['comparison']['ranking_score']))
    chosen=ranked[0]
    result.update(frozen_selected=values[chosen]['candidate'],ranking=ranked,baseline_repeat_vs_previous=baseline_difference,
        gate=dict(peak_hz=[.75,.95],gross_amp_ratio=[.7,1.3],band_amp_ratio=[.5,2.],
                  late_over_early_rms_min=.5,coherence_min=.7,drift_error_max_m_s=.03),
        matched_mechanics_interpretation='one-factor ranges then at most one predeclared 2×2 wheel friction × motor lag batch',
        diagnostic_only=True,optimizer_updates=0,trace_fields=list(park.FIELDS),
        measured_trace_fields=list(park.MEASURED_FIELDS),holdout_seen_during_selection=False)
    ref.write_json(out/'stage2_closed_loop_mechanism.json',result)
    np.savez_compressed(out/'stage2_closed_loop_traces.npz',**arrays)
    plot_scan(out,result)
    print('Frozen selection',chosen,values[chosen]['comparison'],'full count',sum(
          x['comparison']['full_reproduction'] for x in result['candidates'].values()),flush=True)


def holdout(out):
    scan=ref.read(out/'stage2_closed_loop_mechanism.json')
    selected=scan['frozen_selected']
    cases=[dict(label='baseline',factor='baseline'),selected]
    inputs=park.gpu_inputs(PREVIOUS)
    results={}
    arrays={}
    for k in (1,5):
        row,data=evaluate(inputs,k,cases)
        assert row['candidates'][selected['label']]['candidate']==selected
        results[str(k)]=row
        arrays.update({f'window{k}_{name}':value for name,value in zip(('time_s','mask','real','sim'),data,strict=True)})
    ref.write_json(out/'stage3_holdout_windows.json',dict(selection_frozen_on_window4=selected,
        selection_artifact_sha256=ref.digest(out/'stage2_closed_loop_mechanism.json'),
        windows=results,refitting_count=0,optimizer_updates=0,trace_fields=list(park.FIELDS),
        measured_trace_fields=list(park.MEASURED_FIELDS)))
    np.savez_compressed(out/'stage3_holdout_traces.npz',**arrays)
    plot_holdout(out,arrays,selected['label'])
    print('Holdout done',[(k,w['candidates'][selected['label']]['comparison']) for k,w in results.items()],flush=True)


def plot_scan(out,sweep):
    cases=list(sweep['candidates'])
    xt=np.arange(len(cases))
    fig,axes=plt.subplots(3,1,figsize=(15,9),sharex=True,layout='constrained')
    groups=((SPEED,'peak_hz','Forward speed peak (Hz)'),(SPEED,'rms','Forward speed RMS (m/s)'),
            (PITCH,'peak_to_peak','Pitch peak-to-peak (deg)'))
    for ax,(key,metric,label) in zip(axes,groups,strict=True):
        values=[sweep['candidates'][c]['metrics']['signals'][key][metric] for c in cases]
        target=sweep['true_metrics']['signals'][key][metric]
        colors=['#e78830' if c==sweep['frozen_selected']['label'] else '#38869e' for c in cases]
        ax.bar(xt,values,color=colors)
        ax.axhline(target,color='#c44548',ls='--',label='real window 4')
        ax.set_ylabel(label)
        ax.grid(axis='y',alpha=.20)
    axes[0].axhspan(.75,.95,color='#ecd99c',alpha=.22)
    axes[0].legend(loc='upper right')
    axes[-1].set_xticks(xt,[x.replace('wheel_friction_nm','wheel friction').replace('contact_tau_ms','contact ms')
                          .replace('hip_extra_tau_ms','hip lag ms').replace('hip_friction_scale','hip friction ×')
                          .replace('wheel_tau_ms','wheel lag ms').replace('wheel_gain','wheel gain')
                          for x in cases],rotation=38,ha='right',fontsize=8)
    fig.suptitle('Window 4: single-factor tests and at most one compact combination batch')
    fig.savefig(out/'closed_loop_mechanism_scan.png',dpi=165)
    plt.close(fig)


def plot_holdout(out,arrays,label):
    fig,axs=plt.subplots(2,2,figsize=(13,7),layout='constrained')
    for n,k in enumerate((1,5)):
        time=arrays[f'window{k}_time_s']
        real=arrays[f'window{k}_real']
        sim=arrays[f'window{k}_sim']
        for c,j in enumerate((3,0)):
            ax=axs[n,c]
            for x,name,col,style in ((real,'Real','0.1','-'),(sim[:,0],'Baseline','#2c7b93','--'),
                                     (sim[:,1],label,'#d47931','--')):
                ax.plot(time,x[:,j],label=name,color=col,ls=style,lw=1.)
            ax.axvspan(time[0],2.,color='0.7',alpha=.17)
            ax.set(ylabel=f'Window {k}  '+('forward m/s' if c==0 else 'pitch deg'),
                   xlabel='Time since neutral command (s)' if n==1 else None)
            ax.grid(alpha=.2)
    axs[0,0].legend(ncols=3,fontsize=8)
    fig.suptitle('Frozen holdout replay | grey = warm-up and first 2 s')
    fig.savefig(out/'holdout_parking_comparison.png',dpi=160)
    plt.close(fig)


def fmt(xs,precision=3):
    return '／'.join(f'{v:.{precision}f}' if v is not None else '—' for v in xs)


def summary(m):
    s=m['signals']
    return (fmt([s[SPEED][k] for k in ('mean','rms','peak_abs')]),
            fmt([s[SPEED]['peak_hz'],s[PITCH]['peak_hz']],2),f'{s[PITCH]["peak_to_peak"]:.3f}')


def report(out):
    a=ref.read(out/'stage1_wheel_pitch_id.json')
    b=ref.read(out/'stage2_closed_loop_mechanism.json')
    c=ref.read(out/'stage3_holdout_windows.json')
    comparisons=a['frequency_comparison']
    chosen=b['frozen_selected']['label']
    pass_count=sum(x['comparison']['full_reproduction'] for x in b['candidates'].values())
    mode_count=sum(x['comparison']['limit_cycle_like'] for x in b['candidates'].values())
    hold_count=sum(w['candidates'][chosen]['comparison']['full_reproduction'] for w in c['windows'].values())
    h=comparisons['0.85']['target_m_s__wheel_m_s']
    phases=fmt([q['phase_deg'] for q in (h['real'],h['gpu'])],1)
    lines=['# 0.85 Hz 停车点头与轮速拉锯机理诊断','',
           f'0.85 Hz 的目标轮速到实际轮速，相位为真机／刚体 {phases}°。约 134 ms 是真机整条响应的相位等效值，真机只比刚体多约 {abs(h["real_minus_gpu_phase_deg"]):.1f}°。窗 4 完整复现 {pass_count} 组，冻结候选留出复现 {hold_count}/2。','',
           '## 1. 过零滞回与同频幅相','',
           f'ZIP 和 checkpoint SHA-256 与上轮一致，使用窗 4 稳态 4,618 拍。前进指令 obs_6 > 1 的 {a["wheel_request_sign"]["pairs"]:,} 拍中，(PD_LW−PD_RW)/2 与修正前进轮速加速度相关 {a["wheel_request_sign"]["pearson_corr"]:.3f}，反号为 {a["wheel_request_sign"]["reversed_corr"]:.3f}。右轮转为物理向前坐标。','',
           '零区为单轮滚速代理绝对值小于 0.02 m/s，对应 0.381 rad/s。零区前后轮速异号才计换向。出区首拍的请求矩是表观突破量，现场没有轮轴实测输出矩。','',
           '| 轮 | 零区帧数 | 零区请求绝对值中位／P90 N·m | 换向次数 | 出区请求矩中位／P90 N·m | 驻留中位／P90 ms |',
           '|---|---:|---:|---:|---:|---:|']
    for axis,s in a['measured_zero_region'].items():
        near=s['near_zero_abs_request_nm']
        release=s['reversal_release_abs_request_nm']
        dwell=s['reversal_dwell_ms']
        lines.append(f'| {axis} | {near["n"]} | {fmt([near["median"],near["p90"]])} | {s["reversal_episodes"]} | {fmt([release["median"],release["p90"]])} | {fmt([dwell["median"],dwell["p90"]],1)} |')
    lines+=['','仿真关节干摩擦为 0.10129 N·m。实录出区请求中位约为其 4.7／5.2 倍，支持进一步辨识低速换向门槛。现有数据未分离驱动器、机械摩擦和触地反力。','']
    rev=a['reversal_probe']
    if rev:
        parts=[]
        gpu_release=[]
        gpu_dwell=[]
        for axis,pair in rev['zero_zone_each_polarity'].items():
            items=[f'{p["reversal_episodes"]} 次，{fmt([p["reversal_release_abs_request_nm"].get("median")])} N·m'
                   for p in pair]
            parts.append(f'{axis} 正／负轨迹 '+ ' ／ '.join(items))
            gpu_release.extend(p['reversal_release_abs_request_nm']['median'] for p in pair if p['reversal_episodes'])
            gpu_dwell.extend(p['reversal_dwell_ms']['median'] for p in pair if p['reversal_episodes'])
        lines+=['±0.10 和 ±0.18 m/s 小信号探针未发生完整换向，另加一对 ±0.32 m/s、0.85 Hz 目标扰动检查过零。'+'。'.join(parts)+'。不同激励下的突破请求不作静摩擦等值比较。','']
        if gpu_release:
            lines+=[f'使用 0.10129 N·m 参数的刚体也出现 {min(gpu_release):.3f}–{max(gpu_release):.3f} N·m 出区请求中位，GPU 驻留中位 {min(gpu_dwell):.1f}–{max(gpu_dwell):.1f} ms，比本段真机更长。平台的惯量、控制和有限零速阈值已足以让这两个统计量与关节干摩擦产生明显差别。','']
    lines+=['[轮矩—轮速／加速度滞回](wheel_request_hysteresis.png)','',
            '| 髋 | 0.85 Hz 髋角单边峰幅 ° | 请求矩单边峰幅 N·m | 相对轮请求矩相干 角／矩 |',
            '|---|---:|---:|---:|']
    for axis,s in a['hip_participation'].items():
        lines.append(f'| {axis} | {s["hip_angle_peak_at_085_deg"]:.2f} | {s["hip_request_peak_at_085_nm"]:.2f} | {fmt([s["angle_from_wheel_request"]["coherence"],s["request_from_wheel_request"]["coherence"]])} |')
    lines+=['','四髋在轮速主频均明显运动和出力。相干度无法区分四髋是驱动源还是响应者。','',
            'GPU 从实测低位姿态静止起步，保持冻结策略和原闭环。在轮 PD 目标处对双轮做正负成对正弦注入，取反对称分量。±0.10 m/s 为主表，±0.18 m/s 校核。实录用相同 4 s Hann Welch/H1。实录是闭环表观量，GPU 的输入可控。差值用于比较机制，不能直接反演轮电机。','',
            '| Hz | 路径 | 真机增益 ∠相位 | GPU 增益 ∠相位 | 真−仿 dB／° | 相干度 真／仿 |',
            '|---:|---|---:|---:|---:|---:|']
    labels=dict(target_m_s__wheel_m_s='目标→轮速 (m/s)/(m/s)',
                request_nm__wheel_m_s='轮矩→轮速 (m/s)/(N·m)',
                request_nm__pitch_deg='轮矩→俯仰 °/(N·m)',
                request_nm__pitch_rate_deg_s='轮矩→俯仰角速度 (°/s)/(N·m)')
    for hz,rows in comparisons.items():
        for key,s in rows.items():
            item=lambda x:f'{x["gain"]:.3f} ∠{x["phase_deg"]:+.1f}°'
            lines.append(f'| {hz} | {labels[key]} | {item(s["real"])} | {item(s["gpu"])} | {s["real_minus_gpu_db"]:+.2f}／{s["real_minus_gpu_phase_deg"]:+.1f} | {fmt([s["real"]["coherence"],s["gpu"]["coherence"]])} |')
    lines+=['',
            '用整车平动折算惯量加原 armature 的比例环线性近似，在 0.85 Hz 已有约 −55.8° 相位。GPU 实测参照下，同频目标→轮速剩余相移约 3.8°，等效约 12 ms。轮矩→轮速差约 15°，轮矩→俯仰差约 46° 且真机俯仰增益更低。两频点的轮矩→俯仰差无法由一个 134 ms 轮端纯延迟解释。 [频响图](frequency_response_comparison.png) · [阶段 1 JSON](stage1_wheel_pitch_id.json)','',
            '## 2. 窗 4 闭环扫描','',
            f'从切零前 {b["window"]["effective_preroll_s"]:.3f} s 到停车窗结束。轮端内存探针按 2.713 ms 请求延迟、追加一阶响应及增益、正功率降矩的顺序运行。接触柔度对轮和地面的 solref 时间常数同时修改，阻尼比为 1。髋附加一阶滞后串在 Stage 0 后。首轮的后置响应近似触到高速降矩边界，作废并按上述原顺序重跑，计入分析的轨迹均来自重跑。','',
            '模式判据要求轮速与俯仰主峰均在 0.75–0.95 Hz，带内 RMS 均在实录 0.5–2 倍，后半段 RMS 至少维持前半段一半，相干度至少 0.7，姿态未超过 60°。完整复现另要求轮速 RMS／峰值和俯仰峰峰在实录的 70%–130%，漂移均值误差 ≤0.03 m/s。','',
            f'{len(b["candidates"])} 组中，模式判据 {mode_count} 组，完整复现 {pass_count} 组。0.30 Hz 位于峰搜索下边界。','',
            '| 设置 | 前进均值／RMS／峰值 m/s | 轮速／俯仰主峰 Hz | 俯仰峰峰 ° | 轮速／俯仰带内 RMS 对实录 | 模式／完整 |',
            '|---|---:|---:|---:|---:|---:|']
    for name,row in b['candidates'].items():
        speed,freq,pitch=summary(row['metrics'])
        s=row['comparison']
        ratio=s['ratios']
        yes=lambda f:'是' if f else '否'
        lines.append(f'| {name} | {speed} | {freq} | {pitch} | {fmt([ratio["speed_band"],ratio["pitch_band"]])} | {yes(s["limit_cycle_like"])}／{yes(s["full_reproduction"])} |')
    closest=b['candidates'][chosen]
    stable_peaks=[name for name,row in b['candidates'].items()
                  if row['comparison']['target_band_peaks'] and row['comparison']['sustained_last_half']]
    freq_notes='、'.join(stable_peaks) if stable_peaks else '无'
    speed,freq,pitch=summary(closest['metrics'])
    lines+=['',f'落入目标频带且后半段持续的候选为 {freq_notes}。只按窗 4 选择并冻结 **{chosen}**，该点轮速均值／RMS／峰值 {speed} m/s，轮速／俯仰主峰 {freq} Hz，俯仰峰峰 {pitch}°。加入留出回放前已经写出参数和排名。 [扫描图](closed_loop_mechanism_scan.png) · [阶段 2 JSON](stage2_closed_loop_mechanism.json)','',
            '## 3. 留出窗 1 与窗 5','',
            '| 窗 | 来源 | 前进均值／RMS／峰值 m/s | 轮速／俯仰主峰 Hz | 俯仰峰峰 ° | 完整复现 |',
            '|---|---|---:|---:|---:|---:|']
    for k,w in c['windows'].items():
        for name,entry in [('真机',dict(metrics=w['true_metrics'])),*w['candidates'].items()]:
            speed,freq,pitch=summary(entry['metrics'])
            status=('是' if entry['comparison']['full_reproduction'] else '否') if 'comparison' in entry else '—'
            lines.append(f'| {k} | {name} | {speed} | {freq} | {pitch} | {status} |')
    steps=[a['gpu_receipt'],*b['receipts'],*(r for w in c['windows'].values() for r in w['receipts'])]
    if rev:
        steps.append(rev['receipt'])
    lines+=['',f'留出复现 {hold_count}/2，参数重调 0 次。 [留出时序](holdout_parking_comparison.png) · [阶段 3 JSON](stage3_holdout_windows.json)','',
            '## 4. 工程判断','',
            '优先补低速轮端辨识。先用空载双向缓坡和电流或轴矩反馈分离静摩擦、传动与控制死区，再在同载同高度同步测实际轮矩、独立地速、IMU、髋角与髋反馈矩，加入已知的双轮对称小扰动。窗 4 的低增益对照可激起接近实录的频率，但实录在 0.85 Hz 的轮矩→轮速增益反而比刚体高，当前没有把硬件有效增益定为 0.5 的依据。用幅相和留出停车窗来确定参数或 DR 范围，再决定续训。','',
            '复算入口为 mjlab_training/.venv/bin/python -m scripts.agent.real2sim.diagnose_parking_085hz_mechanism，使用仓库 Python 路径和新的输出目录。本次沿用本机依赖缓存挂接。','',
            f'归档共 {sum(q["physical_steps_total"] for q in steps):,} 个 GPU 世界步，最大闭链间隙 {max(max(q["closure_peak_mm"]) for q in steps):.4f} mm。状态位全零、轨迹有限，优化器更新 0。工作区既有文件保留，新增两个诊断脚本与本目录产物。 [Git 状态](git-status-short.txt)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--stage',choices=('all','identify','scan','holdout','report'),default='all')
    args=parser.parse_args()
    if args.stage=='all':
        args.output.mkdir(parents=True,exist_ok=False)
    for name,fn in (('identify',stage1),('scan',scan),('holdout',holdout),('report',report)):
        if args.stage in ('all',name):
            fn(args.output)


if __name__=='__main__':
    main()
