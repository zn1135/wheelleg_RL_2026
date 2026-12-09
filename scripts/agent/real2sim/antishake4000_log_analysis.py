"""Common spectral windows, frozen GPU comparisons, and plots for the Walk 4000 diagnosis."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import torch

from ct_mjlab.fudan_ppo_walk.policy import load_policy
from scripts.agent.real2sim import diagnose_sysid3000_log as common
from scripts.agent.real2sim.sysid_1710_actuator import h1
from scripts.agent.real2sim.sysid3000_log_replay import FieldReplay, PLANTS


ref = common.ref
RUNS = ('sysid3000','trial1','trial2')
LABEL = dict(sysid3000='SYSID-3000',trial1='Antishake 4000 #1',trial2='Antishake 4000 #2')
HEIGHT = ('low','mid','high')
STATES = ('quiet','height_change','drive','turn')
METRICS = ('gyro_x','front_diff','rear_diff','lf','lr','rf','rr')
N = 400
HOP = 20
WHEEL_RADIUS = .0525


def read_run(out,key):
    with np.load(out/f'{key}-normalized.npz',allow_pickle=False) as f:
        return dict(f)


def clock(d,key):
    return (d[key]-d['origin'])/1e6


def request_model(d):
    return d['request'] * ref.SIGN


def spectral_rms(values):
    return common.spectrum(values)['band_rms_rad_s']


def band_scan(d):
    g,c = d['feedback_us'],d['control_us']
    paired = ref.nearest(c,g)
    usable = (g>=d['origin']) & d['valid'][paired] & (abs(c[paired]-g)<=30)
    ids = np.flatnonzero(usable)
    assert len(ids)>N and np.all(np.diff(ids)==1) and np.max(np.diff(g[ids]))<7500
    req = request_model(d)[paired,:4]
    diff = common.differential(req)
    # Use the policy command from the verified sensor frame, identically for all logs.
    commands = d['obs'][ref.previous(g[d['model_cache_rows']],g).clip(min=0),6:9]/common.SCALE
    rows=[]
    for start in range(ids[0],ids[-1]-N+2,HOP):
        sl=slice(start,start+N)
        cmd=commands[sl]
        height=float(cmd[:,2].mean())
        height_span=float(np.ptp(cmd[:,2]))
        if height_span>=.015:
            state='height_change'
        elif float(common.rms(cmd[:,1]))>=.20:
            state='turn'
        elif float(common.rms(cmd[:,0]))>=.10:
            state='drive'
        else:
            state='quiet'
        gyro=common.spectrum(d['gyro'][sl,0])
        vals=[gyro['band_rms_rad_s']]+[spectral_rms(x) for x in np.column_stack((diff[sl],req[sl])).T]
        rows.append(dict(start_h7_us=int(g[start]), start_s=float((g[start]-d['origin'])/1e6),
                         end_s=float((g[start+N-1]-d['origin'])/1e6+.005),
                         display_center_s=float(((int(g[start])+int(g[start+N-1]))/2-d['origin'])/1e6),
                         height_bucket=HEIGHT[np.searchsorted([.20,.26],height,side='right')],
                         state=state, model_height_mean_m=height, model_height_span_m=height_span,
                         raw_leg_command_mean_m=float(d['raw_height_cmd'][sl].mean()),
                         vx_rms_m_s=float(common.rms(cmd[:,0])),yaw_rms_rad_s=float(common.rms(cmd[:,1])),
                         vx_min_max= [float(cmd[:,0].min()),float(cmd[:,0].max())],
                         yaw_min_max=[float(cmd[:,1].min()),float(cmd[:,1].max())],
                         peak_hz=gyro['peak_8_13_hz'],prominence_db=gyro['peak_prominence_db'],
                         rms=dict(zip(METRICS,vals,strict=True))))
    return rows


def summarize(rows):
    result={'n':len(rows)}
    for key in METRICS:
        vals=[r['rms'][key] for r in rows]
        result[key]=dict(zip(('median','p90','max'),np.quantile(vals,[.5,.9,1.]).tolist(),strict=True)) if vals else None
    return result


def bucket_windows(rows):
    groups={'all':rows}
    groups.update({height:[r for r in rows if r['height_bucket']==height] for height in HEIGHT})
    groups.update({state:[r for r in rows if r['state']==state] for state in STATES})
    groups.update({f'{height}/{state}':[r for r in rows if (r['height_bucket'],r['state'])==(height,state)]
                   for height in HEIGHT for state in STATES})
    return {key:summarize(val) for key,val in groups.items()}


def minmax(a):
    return np.stack((a.min(0),a.max(0))).tolist()


def movement(d,mask):
    c=d['control_us'][mask]
    f=d['feedback_at_control'][mask]
    cmd=d['control_obs'][mask,6:9]/common.SCALE if 'control_obs' in d else d['obs'][ref.previous(d['model_us'],c).clip(min=0),6:9]/common.SCALE
    vx=WHEEL_RADIUS*d['velocity'][mask,4:].mean(1)
    height=d['hip_height'][f]
    real_yaw=d['gyro'][f,2]
    tau=request_model(d)[mask]
    p=rotation(d['quat'][f])[:,:2]
    return dict(samples=int(mask.sum()), body_roll_pitch_min_max_deg=minmax(np.rad2deg(p)),
                body_roll_pitch_rms_deg=common.rms(np.rad2deg(p),axis=0).tolist(),
                cmd_min_max=minmax(cmd), measured_raw_leg_command_min_max_m=minmax(d['raw_height_cmd'][f]),
                hip_to_wheel_height_min_max_m=minmax(height), leg_lengths_min_max_m=minmax(d['leg'][f]),
                height_bias_and_mae_mm=[float((height-cmd[:,2]).mean()*1000),float(abs(height-cmd[:,2]).mean()*1000)],
                wheel_proxy_min_max_m_s=minmax(vx),wheel_proxy_tracking_mae_m_s=float(abs(vx-cmd[:,0]).mean()),
                wheel_proxy_tracking_rmse_m_s=float(common.rms(vx-cmd[:,0])),
                wheel_proxy_rms_m_s=float(common.rms(vx)),wheel_proxy_peak_m_s=float(abs(vx).max()),
                imu_yaw_rate_min_max_rad_s=minmax(real_yaw),imu_yaw_tracking_mae_rad_s=float(abs(real_yaw-cmd[:,1]).mean()),
                request_peak_abs_nm=abs(tau).max(0).tolist(),
                request_saturated_count=(abs(tau)>=(np.array([40.]*4+[3.9]*2)-1e-6)).sum(0).tolist())


def rotation(quat):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(quat,scalar_first=True).as_euler('xyz')


def neutral_mask(d):
    cmd=d['control_obs'][:,6:8]/common.SCALE[:2]
    return d['valid'] & (abs(cmd)<.01).all(1)


def runs(mask):
    boundaries=np.flatnonzero(np.diff(np.r_[False,mask,False].astype('i1')))
    return boundaries.reshape(-1,2)


def parked(d):
    t=clock(d,'control_us')
    windows=[]
    for start,stop in runs(neutral_mask(d)):
        span=t[stop-1]-t[start]
        if span < 2.:
            continue
        mask=(np.arange(len(t))>=start)&(np.arange(len(t))<stop)&(t-t[start]>=2.-1e-10)
        f=d['feedback_at_control'][mask]
        summary=movement(d,mask)
        windows.append(dict(start_s=float(t[start]),end_s=float(t[stop-1]),duration_s=float(span),
                            settled_from_s=float(t[start]+2.),start_row=int(start),stop_row=int(stop),
                            settled=summary,
                            settled_gyro_band_rms_rad_s=spectral_rms(d['gyro'][f,0]) if len(f)>=N else None))
    return windows


def residual(d,rows):
    high=[r for r in rows if 20. <= r['display_center_s'] <= 30. and r['model_height_mean_m'] >= .295]
    ordinal=max(high,key=lambda r:r['rms']['gyro_x'])
    broad=[x for x in rows if 20. <= x['display_center_s'] <= 30.]
    t=clock(d,'feedback_us')
    aligned=ref.nearest(d['control_us'],d['feedback_us'])
    hip=request_model(d)[aligned,:4]
    diff=common.differential(hip)
    raw=d['gyro'][:,0]
    limits=[(20.,22.),(22.,24.),(24.,26.),(26.,28.),(28.,30.)]
    cuts={}
    for a,b in limits+[(ordinal['start_s'],ordinal['end_s'])]:
        start=int(ref.nearest(t,[a])[0])
        sl=slice(start,start+N)
        gyro=common.spectrum(raw[sl])
        pulse=dict(span_s=[float(t[start]),float(t[start]+2.)],
                   gyro=gyro, front_rear_rms_nm=[spectral_rms(x) for x in diff[sl].T],
                   apparent_h1_request_to_gyro_at_10_16_hz=[h1(t[sl],x,raw[sl],10.16,.5) for x in diff[sl].T])
        cuts[f'{a:.4f}–{b:.4f}']=pulse
    trail=np.array([x['display_center_s'] for x in rows])
    energy=np.array([x['rms']['gyro_x'] for x in rows])
    arg=rows.index(ordinal)
    half=energy>=ordinal['rms']['gyro_x']*.50
    fifth=energy>=ordinal['rms']['gyro_x']*.20
    duration={}
    for name,mask in (('half_peak',half),('fifth_peak',fifth)):
        lo,hi=next((a,b) for a,b in runs(mask) if a<=arg<b)
        duration[name]={'center_from_s':float(trail[lo]),'center_to_s':float(trail[hi-1]),
                        'duration_between_centers_s':float(trail[hi-1]-trail[lo]),
                        'threshold_rms_rad_s':float(ordinal['rms']['gyro_x']*(.50 if name=='half_peak' else .20))}
    center=ordinal['display_center_s']
    tail=[x for x in rows if center+2.<=x['display_center_s']<=center+4.]
    duration['peak_to_later_2s_band_ratio']=float(np.median([x['rms']['gyro_x'] for x in tail])/ordinal['rms']['gyro_x'])
    peak_samples=(t>=ordinal['start_s']) & (t<ordinal['end_s'])
    recurrence=max((x for x in rows if 30.<=x['display_center_s']<=31.5),
                   key=lambda x:x['rms']['gyro_x'])
    return dict(peak_high_window=ordinal, local_windows=broad, two_second_cuts=cuts,
                rms_envelope=duration, peak_measured_height_min_max_m=minmax(d['hip_height'][peak_samples]),
                peak_raw_gyro_abs_max_rad_s=float(abs(raw[peak_samples]).max()),
                recurrent_near_30_s_window=recurrence, forced_event_time_available=False,
                interpretation_scope='closed-loop apparent H1, unknown force/contact and commands, no causality assignment')


def phase_window(d,name,start,score,end):
    origin=int(d['origin'])
    mi=int(np.searchsorted(d['model_us'],origin+round(start*1e6)))
    gi=int(d['model_cache_rows'][mi])
    tick=int(d['feedback_us'][gi])
    n=int(np.ceil((origin+round(end*1e6)-tick)/10000))
    assert mi>5 and 0<=mi+n<len(d['obs'])
    assert d['valid'][ref.nearest(d['control_us'],tick+np.arange(2*n)*5000)].all()
    cmd=d['obs'][mi:mi+n,6:9]/common.SCALE
    return dict(id=name,start_board_us=tick,end_board_us=tick+n*10000,first_model_row=mi,initial_raw_gyro_row=gi,
                duration_s=n*.01,start_s=(tick-origin)/1e6,score_s=[score,end],
                command_min=cmd.min(0).tolist(),command_max=cmd.max(0).tolist())


def pick_window(rows,key,condition):
    return max((x for x in rows if condition(x)),key=key)


def select_replays(d,rows,park,res):
    t1,t2=d['trial1'],d['trial2']
    first,second=rows['trial1'],rows['trial2']
    h=pick_window(first,lambda x:x['model_height_span_m'],lambda x:x['state']=='height_change' and 4<x['start_s']<68)
    v=pick_window(first,lambda x:x['vx_rms_m_s'],lambda x:x['yaw_rms_rad_s']<2.5 and
                    2<x['start_s']<68 and abs(x['start_s']-h['start_s'])>=2.)
    y=pick_window(first,lambda x:x['yaw_rms_rad_s'],lambda x:2<x['start_s']<68 and
                    abs(x['start_s']-v['start_s'])>=2 and abs(x['start_s']-h['start_s'])>=2)
    peaked=res['peak_high_window']
    stopped=max(park,key=lambda x:x['duration_s'])
    recovery=pick_window(second,lambda x:x['model_height_mean_m'],lambda x:
                            29.5<=x['start_s']<=34. and x['state'] in ('quiet','drive'))
    windows={}
    for key,dataset,items in (
        ('trial1',t1,[('height_change',h),('fast_drive',v),('yaw15',y)]),
        ('trial2',t2,[('high_peak',peaked),('post_peak_high',recovery)]),
    ):
        windows[key]=[phase_window(dataset,name,row['start_s']-.35,row['start_s'],row['end_s']) for name,row in items]
    windows['trial2'].append(phase_window(t2,'longest_neutral',stopped['start_s']-.25,
                                          stopped['settled_from_s'],stopped['end_s']))
    return windows


def stage2(out):
    data={k:read_run(out,k) for k in RUNS}
    scans={k:band_scan(d) for k,d in data.items()}
    buckets={k:bucket_windows(rows) for k,rows in scans.items()}
    comparisons={}
    for k in ('trial1','trial2'):
        comparisons[k]={group:{m:{stat:(buckets[k][group][m][stat]/source[m][stat]-1.)*100.
                                    if source[m][stat]>0 else None for stat in ('median','p90','max')}
                                for m in METRICS}
                        for group,source in buckets['sysid3000'].items() if min(source['n'],buckets[k][group]['n'])>0}
    d=data['trial1']
    yaw=d['control_obs'][:,7]/.25
    yaw15=d['valid'] & np.isclose(yaw,15.,atol=.001)
    assert yaw15.sum()==1418
    fast=d['valid'] & (abs(d['control_obs'][:,6]/2)>1)
    scenarios=dict(trial1_yaw15=movement(d,yaw15), trial1_fast_abs_vx_gt_1=movement(d,fast),
                   trial1=movement(d,d['valid']), trial2=movement(data['trial2'],data['trial2']['valid']),
                   sysid3000=movement(data['sysid3000'],data['sysid3000']['valid']))
    scenarios['trial1_yaw15']['intervals_s']=[[float(clock(d,'control_us')[j]) for j in (a,b-1)] for a,b in runs(yaw15)]
    parks=parked(data['trial2'])
    assert len(parks)==4
    peak=residual(data['trial2'],scans['trial2'])
    windows=select_replays(data,scans,parks,peak)
    ref.write_json(out/'stage2_band_comparison.json',dict(
        method=dict(sample_hz=200,window_samples=N,window_s=2.,hop_samples=HOP,hop_s=.1,
                    estimator='same ref.spectrum as SYSID-3000: Welch Hann, constant detrend, one-sided PSD, nfft 4000',
                    integration='sqrt(trapezoid(PSD[8:13 Hz]))',nominal_frequency_resolution_hz=.5,
                    height_edges_m=[.20,.26],classification_priority=['model height span >= 0.015 m','yaw RMS >= 0.20 rad/s',
                                                                      'vx RMS >= 0.10 m/s','quasi-static command'],
                    torque_axes=list(common.AXES[:4]),difference_mode=['LF+RF','LR+RR'],
                    windows_overlap=True, matched_trials=False),
        bins=buckets,antishake_minus_sysid3000_percent=comparisons, windows=scans, residual=peak,
        movement=scenarios, trial2_park_windows=parks,replay_windows=windows))
    band_plot(out,buckets)
    residual_plot(out,data['trial2'],peak)
    park_plot(out,data['trial2'],parks)
    print('Spectral windows', {k:len(v) for k,v in scans.items()}, 'peak',peak['peak_high_window'],
          'replay',[(k,[(w['id'],w['score_s']) for w in ws]) for k,ws in windows.items()],flush=True)


def band_plot(out,bins):
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    groups=('all',)+HEIGHT
    ticks=np.arange(len(groups))
    for ax,key,title,unit in zip(axes,METRICS[:3],('Roll gyro','Front LF+RF','Rear LR+RR'),
                                 ('rad/s','N m','N m'),strict=True):
        for i,run in enumerate(RUNS):
            data=[bins[run][g][key] for g in groups]
            centers=ticks+(i-1)*.24
            med=[x['median'] if x else np.nan for x in data]
            hi=[x['p90']-x['median'] if x else np.nan for x in data]
            ax.bar(centers,med,.23,label=LABEL[run],yerr=[np.zeros(len(hi)),hi],capsize=2)
        ax.set(xticks=ticks,xticklabels=groups,ylabel=unit,title=title)
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('8–13 Hz RMS by model height: median and upper extent to P90')
    fig.savefig(out/'band_compare.png',dpi=160)
    plt.close(fig)


def residual_plot(out,d,peak):
    t=clock(d,'feedback_us')
    usable=(t>=17.)&(t<=33.)
    local=peak['local_windows']
    column=[x['display_center_s'] for x in local]
    ids=ref.nearest(d['control_us'],d['feedback_us'][usable])
    diff=common.differential(request_model(d)[ids,:4])
    ts=t[usable]
    gyro=d['gyro'][usable,0]
    freq, st, psd=signal.spectrogram(gyro,fs=200.,window='hann',nperseg=N,noverlap=N-HOP,nfft=4000)
    f=(freq>=6.)&(freq<=15.)
    fig,axs=plt.subplots(5,1,figsize=(12,11),sharex=True,layout='constrained')
    axs[0].plot(ts,gyro,color='black',lw=.8)
    axs[0].set_ylabel('raw gyro x\nrad/s')
    axs[1].plot(ts,diff,label=['front','rear'],lw=.8)
    axs[1].set_ylabel('diff. request\nN m')
    axs[1].legend(ncols=2)
    axs[2].plot(ts,d['control_obs'][ids,8]/5.,label='model height')
    axs[2].plot(ts,d['raw_height_cmd'][usable],label='raw RC leg command')
    axs[2].plot(ts,d['hip_height'][usable],label='hip to wheel')
    axs[2].set_ylabel('m')
    axs[2].legend(ncols=3,fontsize=8)
    img=axs[3].pcolormesh(st+ts[0],freq[f],10*np.log10(np.maximum(psd[f],1e-12)),shading='auto',vmin=-55,vmax=1)
    fig.colorbar(img,ax=axs[3],label='dB PSD')
    axs[3].axhline(10.16,color='w',ls=':',lw=1)
    axs[3].set_ylabel('Hz')
    axs[4].plot(column,[x['rms']['gyro_x'] for x in local],color='black',label='2 s band RMS')
    axs[4].set(xlabel='Active H7 time (s)',ylabel='rad/s',xlim=(19.,31.))
    a,b=(peak['peak_high_window'][k] for k in ('start_s','end_s'))
    for ax in axs:
        ax.axvspan(a,b,color='#f1705c',alpha=.18)
        ax.grid(alpha=.18)
    fig.suptitle('Antishake 4000 #2 high-position oscillation | applied force timing unavailable')
    fig.savefig(out/'trial2_high_residual.png',dpi=160)
    plt.close(fig)


def park_plot(out,d,parks):
    t=clock(d,'control_us')
    fig,axs=plt.subplots(2,2,figsize=(13,7),layout='constrained')
    for index,(ax,p) in enumerate(zip(axs.ravel(),parks,strict=True),start=1):
        sl=slice(max(0,p['start_row']-100),min(len(t),p['stop_row']+100))
        f=d['feedback_at_control'][sl]
        x=t[sl]-p['start_s']
        proxy=WHEEL_RADIUS*d['velocity'][sl,4:].mean(1)
        ax.plot(x,proxy,label='wheel proxy')
        ax.plot(x,d['control_obs'][sl,6]/2.,label='vx command',alpha=.65)
        ax.axhline(.05,color='0.45',lw=.7,ls=':')
        ax.axhline(-.05,color='0.45',lw=.7,ls=':')
        ax.axvspan(2.,p['duration_s'],color='royalblue',alpha=.1,label='scored')
        twin=ax.twinx()
        twin.plot(x,d['gyro'][f,0],color='tab:orange',lw=.7,alpha=.65)
        twin.set_ylabel('gyro x rad/s',color='tab:orange')
        ax.set(title=f'#{index}  {p["start_s"]:.3f}–{p["end_s"]:.3f} s',xlabel='Time since neutral (s)',ylabel='m/s')
        ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=8)
    fig.savefig(out/'trial2_parking.png',dpi=160)
    plt.close(fig)


def score_gpu(d,w,trace):
    real=common.get_real(d,w)
    cut=(real['time_s']>=w['score_s'][0]-1e-8)&(real['time_s']<w['score_s'][1])
    pred=trace[:len(cut)][cut]
    real={k:v[cut] for k,v in real.items()}
    err=ref.errors(real,pred)
    dy=(pred[:,17]-real['height'])*1000.
    vw_real=WHEEL_RADIUS*real['velocity'][:,4:].mean(1)
    vw_sim=WHEEL_RADIUS*pred[:,8:10].mean(1)
    height_error={}
    for name,height in (('real',real['height']),('sim',pred[:,17])):
        height_error[name]={}
        for label,command in (('model_height',real['observation'][:,8]/5.),('raw_rc_leg',real['raw_target'])):
            e=1000.*(height-command)
            height_error[name][label]=dict(bias=float(e.mean()),mae=float(abs(e).mean()),rmse=float(common.rms(e)))
    outcome=ref.pool(err)
    outcome.update(samples=int(cut.sum()),hip_rmse_deg=float(common.rms(err['hip_deg'])),
        leg_rmse_mm=float(common.rms(err['leg_mm'])),height_bias_mm=float(dy.mean()),
        height_mae_mm=float(abs(dy).mean()),height_rmse_mm=float(common.rms(dy)),
        height_tracking_mm=height_error,wheel_all_rmse_rad_s=float(common.rms(pred[:,8:10]-real['velocity'][:,4:])),
        wheel_proxy_error_rmse_m_s=float(common.rms(vw_sim-vw_real)),
        wheel_proxy_rms_m_s=[float(common.rms(vw_real)),float(common.rms(vw_sim))],
        wheel_proxy_peak_m_s=[float(abs(vw_real).max()),float(abs(vw_sim).max())],
        gyro_real=common.spectrum(real['gyro'][:,0]),gyro_sim=common.spectrum(pred[:,14]),
        sim_roll_exceeded_60deg_or_pitch=ref.falls(pred))
    return outcome


def stage3(out,weight,expected_sha):
    from unittest.mock import patch
    from os import environ
    from pathlib import Path

    assert ref.digest(weight)==expected_sha and torch.cuda.is_available()
    policy,meta=load_policy(weight)
    assert meta['control_timing']==dict(physics_dt=.001,pd_dt=.005,policy_dt=.01)
    policy=policy.to('cuda:0').eval().requires_grad_(False)
    stage1=ref.read(out/'stage1_verify.json')
    windows=ref.read(out/'stage2_band_comparison.json')['replay_windows']
    drive=ref.read(common.OLD/'actuator-fit-frozen.json')['front_rear_params_ms']
    ages={name:round(info['gyro_age_us_min_median_max'][1]/1000.) for name,info in stage1['trials'].items()}
    output, data, traces={}, {}, {}
    activity=0
    warm_graph=Path(environ.get('WARP_CACHE_PATH','/tmp/antishake4000-warp-cache'))
    warm_graph.mkdir(exist_ok=True)
    import warp as wp
    wp.config.kernel_cache_dir=str(warm_graph)
    for name,ws in windows.items():
        data[name]=d=read_run(out,name)
        print('Starting GPU',name,[(w['id'],w['score_s']) for w in ws],flush=True)
        # Reuse the frozen plant audit. Explicitly fail if any optimizer is called.
        with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Training forbidden')), \
             patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('Training forbidden')):
            sim,proof=FieldReplay(d,ws,policy,meta['control'],drive,ages[name]).run()
        status=np.array(proof['status'])
        assert np.all(status==0) and proof['backend']=='mujoco_warp_gpu' and proof['optimizer_updates']==0
        assert np.isfinite(proof['closure_peak_mm']).all()
        steps=int(sim.shape[0]*5*np.prod(status.shape))
        activity+=steps
        traces[name]=sim
        output[name]=dict(windows=ws,receipt=proof,physics_steps_all_worlds=steps,
            metrics={w['id']:{plant:score_gpu(d,w,sim[:,p,j]) for p,plant in enumerate(PLANTS)}
                     for j,w in enumerate(ws)})
        print('GPU done',name,steps,'closure peak mm',max(proof['closure_peak_mm']),flush=True)
    ref.write_json(out/'stage3_gpu_replay.json',dict(
        trial=output,device=torch.cuda.get_device_name(0),variants=list(PLANTS),frozen_hip_drive_ms=drive,
        physics_steps_all_worlds=activity,optimizer_updates=0,model_sha256=expected_sha,sample_dt_s=.005,
        replay_scope='policy-driven; randomized environment perturbation disabled; no calibrated external force or slip',
        additional_plant_reason='intermediate 17.10 kg refit180 plant retained by the reused frozen replay'))
    np.savez_compressed(out/'stage3_gpu_traces.npz',**traces)
    gpu_plot(out,data,windows,traces)


def gpu_plot(out,data,windows,traces):
    fig,axs=plt.subplots(6,4,figsize=(17,16),layout='constrained')
    titles=('Roll gyro x (rad/s)','Hip-to-wheel height (mm)','Wheel forward proxy (m/s)','LF hip (deg)')
    labels=['Real','13.4 kg','17.10 kg + CoM + Stage 0']
    colors=('0.15','tab:green','tab:blue')
    row=0
    for name,ws in windows.items():
        for j,w in enumerate(ws):
            real=common.get_real(data[name],w)
            t=real['time_s']
            measured=[real['gyro'][:,0],real['height']*1000.,WHEEL_RADIUS*real['velocity'][:,4:].mean(1),
                      np.rad2deg(real['hip'][:,0])]
            stack=[measured]
            for p in (0,2):
                trace=traces[name][:len(t),p,j]
                stack.append([trace[:,14],trace[:,17]*1000.,WHEEL_RADIUS*trace[:,8:10].mean(1),np.rad2deg(trace[:,0])])
            for k,ax in enumerate(axs[row]):
                for q,series in enumerate(stack):
                    ax.plot(t,series[k],lw=.9,color=colors[q],label=labels[q],ls='-' if q==0 else '--')
                ax.axvspan(*w['score_s'],color='#91a7d1',alpha=.12)
                if k==1:
                    ax.plot(t,1000.*real['observation'][:,8]/5.,color='0.55',ls=':',label='model target',lw=.8)
                    ax.plot(t,1000.*real['raw_target'],color='tab:orange',ls=':',label='raw RC leg cmd',lw=.8)
                if row==0:
                    ax.set_title(titles[k])
                if k==0:
                    ax.set_ylabel(f'{name} | {w["id"]}')
                ax.grid(alpha=.18)
            row+=1
    axs[0,2].legend(fontsize=7)
    axs[0,1].legend(fontsize=6,loc='best')
    axs[-1,2].set_xlabel('Active H7 time (s)')
    fig.suptitle('Same logged command / reconstructed initial state | pale shading = scored span')
    fig.savefig(out/'gpu_replay_alignment.png',dpi=145)
    plt.close(fig)


def report(out):
    s1=ref.read(out/'stage1_verify.json')
    s2=ref.read(out/'stage2_band_comparison.json')
    s3=ref.read(out/'stage3_gpu_replay.json')
    bins, peak = s2['bins'],s2['residual']
    motion=s2['movement']
    rows=['# 老车 Walk 抗抖4000 两段真机诊断','']
    run_cn=dict(sysid3000='SYSID-3000',trial1='抗抖4000 第 1 段',trial2='抗抖4000 第 2 段')
    plant_cn=dict(zip(PLANTS,('13.4 kg nominal','17.10 kg refit180','17.10 kg + CoM + Stage 0'),strict=True))
    group_cn=dict(all='全段',low='低位',mid='中位',high='高位',quiet='准静态指令',
                  height_change='变高',drive='行进',turn='转向')
    w_cn=dict(height_change='第 1 段变高',fast_drive='第 1 段高速行进',yaw15='第 1 段高速偏航',
              high_peak='第 2 段高位峰窗',post_peak_high='第 2 段峰后高位',longest_neutral='第 2 段最长回零')
    triple=lambda v,dec=3: '／'.join(f'{x:.{dec}f}' for x in v)
    stats=lambda a: triple(a[k] for k in ('median','p90','max')) if a else '—'
    span=lambda v: f'{v[0]:.3f}–{v[1]:.3f}'
    high=peak['peak_high_window']
    rms=high['rms']['gyro_x']
    latest=PLANTS[-1]
    m_peak=s3['trial']['trial2']['metrics']['high_peak'][latest]
    new1=bins['trial1']['all']['gyro_x']['median']
    new2=bins['trial2']['all']['gyro_x']['median']
    old=bins['sysid3000']['all']['gyro_x']['median']
    rows += [f'全量 12,097 帧的部署观测、历史与动作复算通过。2 s 窗横滚 8–13 Hz RMS 中位为 SYSID-3000 {old:.3f}、第 1 段 {new1:.3f}、第 2 段 {new2:.3f} rad/s。第 2 段 0.30 m 高位窗仍有约 10 Hz 残余，真机 {rms:.3f}、最新底座仿真 {m_peak["gyro_sim"]["band_rms_rad_s"]:.3f} rad/s。三次录制的动作与环境不同，数据只能支持分桶后的描述性比较。','',
             '## 1. 两段部署链独立复算','',
             '| 实录 | 有效 PD／推理 | 观测／历史最大误差 | PyTorch／ONNX 对实录动作最大误差 | 重建输入 PyTorch／ONNX | PD 符号／PD 律误差 N·m |',
             '|---|---:|---:|---:|---:|---:|']
    for k,v in s1['trials'].items():
        rec=v['inference_recorded_inputs']; new=v['inference_reconstructed_inputs']
        rows.append(f'| {run_cn[k]} | {v["valid_pd_samples"]:,}／{v["policy_inferences"]:,} | {v["observation"]["max_abs"]:.2e}／{v["history"]["max_abs"]:.2e} | {rec["torch_vs_field"]["max_abs"]:.2e}／{rec["onnx_vs_field"]["max_abs"]:.2e} | {new["torch_vs_field"]["max_abs"]:.2e}／{new["onnx_vs_field"]["max_abs"]:.2e} | {v["pd_sign_request"]["max_abs"]:.2e}／{v["pd_from_target_and_feedback"]["max_abs"]:.2e} |')
    rows += ['',f'两份 ZIP 均通过整包 SHA-256、CRC 和文件清单逐项字节数检查（抗抖 {s1["antishake_archive"]["manifest_entries"]} 项、基线 {s1["baseline_archive"]["manifest_entries"]} 项）。Checkpoint 及 ONNX 字节哈希与交付设备记录一致。全部观测、历史、实录及重算动作均为 0 NaN/Inf。CPU PyTorch 与 ONNX CPUExecutionProvider 使用 FP32。','',
             '按 H7 时钟取推理前最后一个传感样本。gyro ×0.25、重力投影旋转 −2°、髋角减固件标称中心、轮髋速度按策略轴序 ×0.05。首帧历史重复五次，后续逐帧移位并更新上次动作。四髋 20/1、两轮 0.1/0 的 PD 律和末级 ±40／±3.9 N·m 限幅从目标、当前位和速度独立重算。部件顺序为 LF/LR/RF/RR/LW/RW，固件请求与模型 PD 通过 SIGN 对齐。','',
             '按推理后的首个 PD 记录读取缓存命令。第 1 段 7339/7339、第 2 段 4757/4758 个可配对帧的 25 维 PD 缓存与实录完全一致。第 2 段末帧之后没有 PD 行，末帧的零前进／偏航和 0.17648 m 模型机高用同步 RC 数据重算。其余时刻的原始 RC 遥测与输入缓存存在采样和模式差异，不能把两者逐帧视作同一命令。两段传感样本龄中位为 1017／38 μs，PD 缓存写出相对推理中位为 3986／4964 μs，均为 H7 记录时序，不能据此推断完整端到端传输延迟。','',
             '这些结果排除了所记录链路内足以解释抖动的张量拼接、缩放、缓存配对和 FP32 推理错位。设备未记录的输入环节、接触状态及传感器内部处理仍不在这次复算覆盖范围。 [逐列和逐轴误差](stage1_verify.json)','',
             '## 2. 同口径横滚与四髋请求矩','',
             '使用上一轮 200 Hz 的 spectrum()，每窗 400 样本，步进 20 样本。Welch 使用 Hann 窗、常数去趋势、单边 PSD 对 8–13 Hz 积分后开方。显示频点间隔 0.05 Hz，2 s 数据的可分辨尺度约 0.5 Hz。模型机高为 obs[8]/5，低位 <0.20 m，中位 [0.20,0.26) m，高位 ≥0.26 m。工况按顺序判定为变高（窗内机高跨度 ≥15 mm）、转向（偏航指令 RMS ≥0.20 rad/s）、行进（前进指令 RMS ≥0.10 m/s）、准静态指令。准静态依据命令，车体可能仍在运动。','',
             '三个值依次为中位／P90／最大。差动矩使用模型坐标的 LF+RF、LR+RR。四个单轴的同口径统计与每个原始窗均在机器可读结果中。重叠窗口是样本数，不能当作独立试验次数。','',
             '| 分桶 | 实录 | 窗数 | 横滚 rad/s | 前髋差动 N·m | 后髋差动 N·m |','|---|---|---:|---:|---:|---:|']
    for key in ('all',)+HEIGHT+STATES:
        for run in RUNS:
            x=bins[run][key]
            rows.append(f'| {group_cn[key]} | {run_cn[run]} | {x["n"]} | {stats(x["gyro_x"])} | {stats(x["front_diff"])} | {stats(x["rear_diff"])} |')
    rows += ['', '下表给出相对 SYSID-3000 的分桶中位数变化，负数表示较低。比较控制了粗粒度机高或指令类别，未配对地面、初态、外力、实际高度或命令细节。', '',
             '| 分桶 | 第 1 段横滚／前差／后差 | 第 2 段横滚／前差／后差 |','|---|---:|---:|']
    for key in ('all',)+HEIGHT+STATES:
        cols=[]
        for k in ('trial1','trial2'):
            val=s2['antishake_minus_sysid3000_percent'][k].get(key)
            cols.append('／'.join(f'{val[x]["median"]:+.1f}%' for x in METRICS[:3]) if val else '—')
        rows.append(f'| {group_cn[key]} | {cols[0]} | {cols[1]} |')
    rows += ['', '机高与工况交叉分桶有明显样本失衡。以下为同一格子的窗数及横滚中位数，可直接定位缺测格。完整交叉格的 P90、最大和全轴力矩见 JSON。', '',
             '| 交叉分桶 | SYSID-3000 n／横滚 | 第 1 段 n／横滚 | 第 2 段 n／横滚 |','|---|---:|---:|---:|']
    for height in HEIGHT:
        for st in STATES:
            vals=[bins[k][f'{height}/{st}'] for k in RUNS]
            cell=[f'{v["n"]}／{v["gyro_x"]["median"]:.3f}' if v['n'] else '0／—' for v in vals]
            rows.append(f'| {group_cn[height]} · {group_cn[st]} | {cell[0]} | {cell[1]} | {cell[2]} |')
    rows+=['','[分桶图](band_compare.png) · [全窗口及逐轴结果](stage2_band_comparison.json)','',
            '### 第 2 段高位残余','',
            f'0.30 m 模型机高的最大 2 s 窗为 {span([high["start_s"],high["end_s"]])} s，中心 {high["display_center_s"]:.3f} s。峰频 {high["peak_hz"]:.2f} Hz，与交接包 5.12 s 窗的 10.16 Hz 属同一频带。窗内遥控腿长均值 {high["raw_leg_command_mean_m"]:.3f} m，实测髋轴到轮轴高度范围 {triple(peak["peak_measured_height_min_max_m"])} m，前进命令范围 {triple(high["vx_min_max"])} m/s。横滚原始峰值 {peak["peak_raw_gyro_abs_max_rad_s"]:.3f} rad/s，8–13 Hz RMS 为 {rms:.3f} rad/s，前／后差动请求矩为 {high["rms"]["front_diff"]:.3f}／{high["rms"]["rear_diff"]:.3f} N·m。','',
            '| 活跃 H7 时间 s | 横滚频带 RMS rad/s | 峰频 Hz | 前／后表观 H1 振幅 (rad/s)/(N·m) | 前／后相位 ° | 前／后相干度 |',
            '|---|---:|---:|---:|---:|---:|']
    for k,cut in peak['two_second_cuts'].items():
        spec=cut['gyro']
        h=cut['apparent_h1_request_to_gyro_at_10_16_hz']
        rows.append(f'| {k} | {spec["band_rms_rad_s"]:.3f} | {spec["peak_8_13_hz"]:.2f} | {triple(x["gain"] for x in h)} | {triple((x["phase_deg"] for x in h),1)} | {triple(x["coherence"] for x in h)} |')
    env=peak['rms_envelope']
    recurrence=peak['recurrent_near_30_s_window']
    rows+=['',
            f'在最强窗附近，2 s 滑窗中心的半峰区间持续 {env["half_peak"]["duration_between_centers_s"]:.1f} s，五分之一峰值区间持续 {env["fifth_peak"]["duration_between_centers_s"]:.1f} s。峰后 2–4 s 的窗内 RMS 中位降为峰窗的 {env["peak_to_later_2s_band_ratio"]*100:.1f}%。约 22–24 s 和约 26 s 有分离的突发。带内幅值回落后，在中心 {recurrence["display_center_s"]:.3f} s 又升至 {recurrence["rms"]["gyro_x"]:.3f} rad/s。记录支持间歇激起和回落，未见全段持续等幅极限环。','',
            '10.16 Hz 的 H1 采用 2 s 内分段复谱平均，0.5 s Hann 子窗、50% 重叠。这是闭环中的“差动请求矩→横滚”表观传递量。高相干说明力矩与横滚在该带同步，真实陀螺同时反馈进策略，所以相位和相干不能确定驱动方向。外力时刻、大小和方向无标定，无法区分外力振铃、控制放大和两者叠加。 [时频与同步曲线](trial2_high_residual.png)','',
            '### 行进、偏航与回零停车','',
            '| 工况 | 样本 | 髋轴到轮轴高度对模型指令偏差／MAE mm | 轮速代理对前进指令 MAE m/s | 横滚／俯仰 RMS ° | 轮矩饱和 LW／RW 拍 |',
            '|---|---:|---:|---:|---:|---:|']
    for k,name in (('sysid3000','SYSID-3000 全段'),('trial1','第 1 段全段'),('trial2','第 2 段全段'),
                   ('trial1_fast_abs_vx_gt_1','第 1 段 |vx 指令|>1 m/s'),('trial1_yaw15','第 1 段 yaw=15 rad/s')):
        x=motion[k]
        rows.append(f'| {name.replace("|","")} | {x["samples"]:,} | {triple(x["height_bias_and_mae_mm"],2)} | {x["wheel_proxy_tracking_mae_m_s"]:.3f} | {triple(x["body_roll_pitch_rms_deg"],2)} | {triple(x["request_saturated_count"],0)} |')
    y=motion['trial1_yaw15']
    rows+=['',f'15 rad/s 指令共 {y["samples"]} 拍，IMU z 角速度范围 {triple(y["imu_yaw_rate_min_max_rad_s"])} rad/s，角速度指令 MAE {y["imu_yaw_tracking_mae_rad_s"]:.2f} rad/s。横滚取值 {triple([row[0] for row in y["body_roll_pitch_min_max_deg"]],2)}°，俯仰 {triple([row[1] for row in y["body_roll_pitch_min_max_deg"]],2)}°。四髋请求峰值 {triple(y["request_peak_abs_nm"][:4],2)} N·m，均未触及 40 N·m。双轮达到 3.9 N·m 的占比为 {100*y["request_saturated_count"][4]/y["samples"]:.1f}%／{100*y["request_saturated_count"][5]/y["samples"]:.1f}%。旋转时轮速代理受两轮接触、打滑和绕转耦合影响。','',
            '高度偏差中的实测量为机体髋轴到轮轴高度，目标是模型机高指令。几何左右腿长及遥控腿长命令独立保留。轮速代理是 0.0525×(LW+RW)/2，缺少独立地速。停车评分要求前进和偏航命令连续回零 2 s 后开始。','',
            '| 第 2 段回零 H7 窗 s | 持续 s | 稳定段样本 | 轮速代理 RMS／峰值 m/s | 横滚带内 RMS rad/s |',
            '|---|---:|---:|---:|---:|']
    for p in s2['trial2_park_windows']:
        x=p['settled']
        rows.append(f'| {span([p["start_s"],p["end_s"]])} | {p["duration_s"]:.3f} | {x["samples"]} | {triple([x["wheel_proxy_rms_m_s"],x["wheel_proxy_peak_m_s"]])} | {p["settled_gyro_band_rms_rad_s"]:.3f} |' if p['settled_gyro_band_rms_rad_s'] is not None else
                    f'| {span([p["start_s"],p["end_s"]])} | {p["duration_s"]:.3f} | {x["samples"]} | {triple([x["wheel_proxy_rms_m_s"],x["wheel_proxy_peak_m_s"]])} | 缺 2 s 稳定段 |')
    rows+=['','仅最后一个回零窗的轮速代理峰值小于 0.05 m/s，但去掉前 2 s 后只剩约 0.165 s。其余三个均有超线峰，最长窗的 RMS 已低于 0.05 m/s，峰值仍明显超线。不能据此宣称真机停车通过。 [四窗时序](trial2_parking.png)','',
            '## 3. MuJoCo Warp GPU 闭环回放','',
            f'用 {s3["device"]} 执行 {s3["physics_steps_all_worlds"]:,} 个 GPU 世界步，优化器更新为 0，Warp 状态位全零且轨迹有限。每个窗口从实测髋角、姿态、角速度、轮速及历史恢复，线速度初值使用轮速代理，轮轴落地高度以几何重建。两套主底座用同一策略、有效模型指令及初态。复用冻结回放还保留 17.10 kg refit180 中间底座作参考。实车力学底座使用记录中的固定质心、驱动链与轮模型，训练扰动关闭。各窗口保留评分前的一段预滚动；最长停车窗从回零前开始闭环，回零后 2 s 才计入评分。','',
            '| 评分窗 (活跃 H7 s) | 底座 | 髋角 RMSE ° | 双腿长 RMSE mm | 高度偏差／MAE／RMSE mm | 横滚／俯仰 RMSE ° | 双轮 RMSE rad/s | 轮速代理误差 RMSE m/s | 真／仿横滚带内 RMS rad/s |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for trial,data in s3['trial'].items():
        for w in data['windows']:
            for plant in (PLANTS[0],latest):
                m=data['metrics'][w['id']][plant]
                gh=triple([m['gyro_real']['band_rms_rad_s'],m['gyro_sim']['band_rms_rad_s']],4)
                rows.append(f'| {w_cn[w["id"]]} {span(w["score_s"])} | {plant_cn[plant]} | {m["hip_rmse_deg"]:.2f} | {m["leg_rmse_mm"]:.2f} | {triple((m[x] for x in ("height_bias_mm","height_mae_mm","height_rmse_mm")),2)} | {triple(m["roll_pitch_deg"],2)} | {m["wheel_all_rmse_rad_s"]:.2f} | {m["wheel_proxy_error_rmse_m_s"]:.3f} | {gh} |')
    park=s3['trial']['trial2']['metrics']['longest_neutral'][latest]
    gap=max(max(x['receipt']['closure_peak_mm']) for x in s3['trial'].values())
    rows+=['',f'高位峰窗的频带 RMS 真机／最新底座为 {triple([m_peak["gyro_real"]["band_rms_rad_s"],m_peak["gyro_sim"]["band_rms_rad_s"]],4)} rad/s。最长停车稳定段的轮速代理 RMS 真机／最新底座为 {triple(park["wheel_proxy_rms_m_s"],4)} m/s，峰值为 {triple(park["wheel_proxy_peak_m_s"],4)} m/s。实际评分以 5 ms 公共时间栅格配对。','',
            f'GPU 最大闭链间隙为 {gap:.4f} mm。未标定的外力、地面、轮胎侧滑和机架柔度仍可能影响幅值与相位。刚体仿真没有施加同步外力，当前对照可以量出残差，不能把残差唯一归因于某一物理参数。 [GPU 逐窗指标](stage3_gpu_replay.json) · [对齐曲线](gpu_replay_alignment.png) · [原始轨迹](stage3_gpu_traces.npz)','',
            '下一步优先对准 0.30 m 模型机高，固定前进与偏航为零，在同地面上做带触发标记和实测力的扰动对照。记录轮外地速与请求/反馈矩，比较约 10 Hz 是否随扰动结束衰减，同时检查稳定段地速峰值是否低于 0.05 m/s。','',
            '## 复算入口','',
            '在仓库根目录使用下列入口，输出目录须为新目录。本次沿用本机只读依赖缓存挂接。独立重跑可用 `--stage verify/spectra/gpu/report` 逐阶段执行。','',
            '```bash','PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python \\',
            '  -m scripts.agent.real2sim.diagnose_antishake4000_log --output <新目录>','```','',
            '只读历史日志、模型和已冻结配置。未启动训练，未做权重更新、固件变动、Git 提交或推送。 [Git 状态](git-status-short.txt)']
    (out/'RESULTS.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
