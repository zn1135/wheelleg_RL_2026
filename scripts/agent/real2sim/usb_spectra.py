"""real2sim / usb spectra. Run with python -m scripts.agent real2sim <action>."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def _usb_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--experiment', type=Path, required=True, help='Directory with rl_valid.csv')
    parser.add_argument('--output', type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--simulation', type=Path, help='Simulation directory with traces/')
    source.add_argument('--real-only', action='store_true', help='Analyze the recording without simulation inputs')
    return parser


def _usb_columns(source):
    import numpy as np
    with source.open() as stream:
        reader = csv.reader(stream)
        names = next(reader)
        data = np.asarray(list(reader), dtype=float)
    return {name: data[:, i] for i, name in enumerate(names)}


def _recordings_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--recordings', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    return parser


def _spectral_power(values):
    import numpy as np
    from scipy.signal import detrend
    centered = detrend(values, axis=0, type='linear')
    # 四个关节加同一个窗后沿时间轴变换，再合计各频率的功率。
    windowed = centered * np.hanning(len(centered))[:, None]
    return np.square(abs(np.fft.rfft(windowed, axis=0))).sum(1)


def analyze_usb_body_axes():
    """Compare body roll/pitch spectra in recorded data and saved GPU diagnostics."""

    import numpy as np
    from scipy.signal import welch


    def describe(angles, fs):
        result = {}
        for index, axis in enumerate(('roll', 'pitch')):
            values = angles[:, index]
            f, power = welch(values, fs=fs, nperseg=round(4*fs),
                             noverlap=round(3*fs), detrend='linear')
            band = (f >= 3) & (f < 10)
            all_band = (f >= .5) & (f < 50)
            result[axis] = dict(peak_to_peak_deg=float(np.ptp(values)),
                                band_3_10Hz_RMS_deg=float(np.sqrt(power[band].sum()*(f[1]-f[0]))),
                                dominant_Hz=float(f[all_band][np.argmax(power[all_band])]),
                                band_peak_Hz=float(f[band][np.argmax(power[band])]))
        return result


    args = _usb_parser(analyze_usb_body_axes.__doc__).parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.experiment / 'rl_valid.csv'
    columns = _usb_columns(source)
    # IMU观测100Hz发布；去掉500Hz日志中重复持有的同一帧。
    unique = np.r_[True, np.diff(columns['obs_sequence']) != 0]
    time = (columns['h7_us']-columns['h7_us'][0])/1e6
    mask = unique & (time >= 1)
    gravity = np.stack([columns[f'obs_{i}'][mask] for i in (3, 4, 5)], axis=1)
    gravity /= np.linalg.norm(gravity, axis=1, keepdims=True)
    angles = np.rad2deg(np.c_[np.arctan2(-gravity[:, 1], -gravity[:, 2]),
                              np.arcsin(gravity[:, 0].clip(-1, 1))])
    results = dict(real=dict(scope='t>=1s, mixed driving commands, unique 100Hz observations',
                            observations=len(angles), **describe(angles, 100)))
    inputs = [source]
    simulation = args.simulation or args.experiment/'high-frequency-stable-01'
    names = [row['name'] for row in json.loads((simulation/'plan.json').read_text())['profiles']] if args.simulation else ('baseline', 'leg_lag_30ms')
    for name in ([] if args.real_only else names):
        path = simulation/'traces'/(name+'.npz')
        inputs.append(path)
        with np.load(path) as trace:
            mask = (trace['time'] >= 20) & (trace['time'] < 30)
            results[name] = dict(scope='20-30s, zero command, saved GPU trace',
                                 **describe(trace['roll_pitch_deg'][mask], 500))
    results['limitations'] = 'Different command conditions; axis spectra characterize motion, not its cause. No new physics steps or training.'
    results['sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    (args.output/'summary.json').write_text(json.dumps(results, indent=2)+'\n')
    shutil.copy2(__file__, args.output/'analysis-source.py')
    print(json.dumps(results, indent=2))


def analyze_usb_leg_spectrum():
    """Measured500Hz leg-motion/target/velocity/request spectra; mixed commands stay labelled."""

    import numpy as np
    from scipy.signal import welch,find_peaks
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.agent.shared.files import sha256 as sha


    def describe(signal,scale=1.):
        f,p=welch(signal*scale,fs=500,nperseg=2000,noverlap=1500,detrend='linear')
        peaks,_=find_peaks(p);peaks=[i for i in peaks if .5<=f[i]<=100]
        peaks=sorted(peaks,key=lambda i:p[i],reverse=True)[:5]
        bands={f'{lo:g}-{hi:g}Hz':float(np.sqrt(p[(f>=lo)&(f<hi)].sum()*(f[1]-f[0]))) for lo,hi in ((.5,3),(3,10),(10,50),(50,100))}
        return dict(band_RMS=bands,top_peaks_Hz=[float(f[i]) for i in peaks]),f,p


    a = _usb_parser(analyze_usb_leg_spectrum.__doc__).parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    out = a.output.resolve()
    source = a.experiment / 'rl_valid.csv'
    columns = _usb_columns(source)
    rows=[];spectra={}
    fig,axes=plt.subplots(2,4,figsize=(15,7),sharex=True)
    for j,name in enumerate(('lf','lr','rf','rr')):
        values={}
        for field,scale in (('current',180/np.pi),('target',180/np.pi),('velocity_rad_s',1.),('pd_model_nm',1.)):
            # 排除首1秒启动，但不把余下有行驶指令的记录冒充静止段。
            result,f,psd=describe(columns[field+'_'+name][500:],scale);values[field]=result;spectra[name+'_'+field]=psd
            if field in ('current','target'):axes[0,j].semilogy(f,psd,label='Measured angle' if field=='current' else 'Target angle',lw=.9)
            if field=='pd_model_nm':axes[1,j].semilogy(f,psd,label='Requested torque',lw=.9)
        rows.append(dict(joint=name,fields=values));axes[0,j].set_title(name)
    for ax in axes.flat:ax.set_xlim(.5,50);ax.axvspan(3,10,color='orange',alpha=.12);ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ax in axes[0]:ax.set_ylabel('Angle PSD (deg^2/Hz)')
    for ax in axes[1]:ax.set_ylabel('Request PSD (Nm^2/Hz)');ax.set_xlabel('Frequency (Hz)')
    fig.suptitle('Real record, t>=1s, mixed driving commands / shaded3-10Hz\n100Hz target updates include hold harmonics; request torque is not measured shaft torque')
    fig.tight_layout();fig.savefig(out/'spectra.png',dpi=140);plt.close(fig)
    np.savez_compressed(out/'spectra.npz',frequency_Hz=f,**spectra)
    comparisons=[]
    simulation = a.simulation or a.experiment/'oscillation-probe-01'
    profiles = [('baseline','baseline'),('wheel045','wheel_gain_0.45'),('action30','action_30ms')]
    for label,name in ([] if a.real_only else profiles):
        path=simulation/'traces'/(name+'.npz')
        with np.load(path) as tr:
            comparisons.append(dict(profile=label,scope='simulation20-30s zero command, different command condition from real record',joints=[dict(joint=n,**describe(tr['motor_q'][10000:15000,motor],180/np.pi)[0]) for n,motor in zip(('lf','lr','rf','rr'),(0,1,3,4))]))
    report=dict(real_rows=rows,simulated_comparisons=comparisons,source_sha256=sha(source),
        scope='Offline spectra only; contains driving commands and does not establish stationary shaking frequency. Frequency bands describe angle motion separately from feedback velocity and torque request.',
        fs_Hz=500,window_start_s=1,frequency_resolution_Hz=.25,physics_steps=0,training_updates=0)
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copy2(__file__,out/'analysis-source.py');print(json.dumps(rows,indent=2))


def report_motor_spectrum():
    """Offline target/actual/torque spectrum from the lastPDsubstep100Hz records."""

    import numpy as np

    args = _recordings_parser(report_motor_spectrum.__doc__).parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows=[];plots=[]
    for folder in args.recordings:
        run=json.loads((folder/'probe-run.json').read_text())
        with np.load(folder/'control-traces.npz') as d:
            t=d['time'];dt=float(np.median(np.diff(t)));mask=(t>=10)&(t<15);freq=np.fft.rfftfreq(int(mask.sum()),dt)
            for i,sid in enumerate(d['sample_ids'].tolist()):
                if not sid.startswith(('baseline_','armature_x2_')):continue
                channels={};spectrum=[]
                for col,name in enumerate(('target_angle','actual_angle','requested_torque')):
                    values=d['values'][mask,i,:,col].astype(float)
                    power=_spectral_power(values)
                    valid=freq>=.4;total=float(power[valid].sum());ordered=np.flatnonzero(valid)[np.argsort(power[valid])[-3:]][::-1]
                    channels[name]=dict(peak_hz=float(freq[ordered[0]]),top3_hz=freq[ordered].tolist(),
                        fraction_above5hz=float(power[freq>=5].sum()/total),fraction_above10hz=float(power[freq>=10].sum()/total))
                    spectrum.append(power/total)
                rows.append(dict(checkpoint=run['checkpoint'],sample_id=sid,channels=channels,window_s=[10,15],
                    sample_hz=1/dt,nyquist_hz=.5/dt,resolution_hz=1/(mask.sum()*dt)))
                if sid in ('baseline_h26','armature_x2_h26'):plots.append((Path(run['checkpoint']).stem,sid,freq,spectrum))
    (args.output/'spectrum.json').write_text(json.dumps(dict(rows=rows,physics_steps=0,model_forwards=0,
        method='Linear detrend, Hann window, summed4-joint spectral power; fractions normalized above0.4Hz',
        limitations='Control recorded at100Hz from lastPDsubstep; cannot establish full500Hz torque spectrum or real-robot frequency; above5Hz is a descriptive band, not a pass/fail rule',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(plots),1,figsize=(10,2.7*len(plots)),squeeze=False)
    for ax,(model,sid,freq,powers) in zip(axes[:,0],plots):
        for name,power in zip(('target angle','actual angle','requested torque'),powers):ax.semilogy(freq,np.maximum(power,1e-10),label=name)
        ax.set_xlim(.4,25);ax.set_ylim(1e-7,1);ax.set_title(model+' / '+sid);ax.set_xlabel('Hz');ax.set_ylabel('Normalized power');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(args.output/'spectrum.png',dpi=150)


def report_pd_feedback():
    """Compare500Hz motor feedback experiments; no physics or policy inference."""

    import numpy as np


    def spectrum(values,dt):
        power=_spectral_power(values.astype(float))
        f=np.fft.rfftfreq(len(values),dt);valid=f>=.4
        return dict(peak_hz=float(f[np.flatnonzero(valid)[np.argmax(power[valid])]]),
            fraction_above5hz=float(power[f>=5].sum()/power[valid].sum()),
            rms=float(np.sqrt(np.mean((values-values.mean(0))**2))))


    args = _recordings_parser(report_pd_feedback.__doc__).parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows=[];noise_reference=None;checks=[]
    for folder in args.recordings:
        run=json.loads((folder/'probe-run.json').read_text())
        assert run['zero_delay_PD_max_error_nm']<=1e-5
        with np.load(folder/'pd-500hz.npz') as d:
            time=d['time'];mask=(time>=10)&(time<15);dt=float(np.median(np.diff(time)));ids=d['sample_ids'].tolist()
            assert abs(dt-.002)<1e-12 and mask.sum()==2500
            signal=d['values'][mask].copy()
        vf=folder/'velocity-feedback-500hz.npz';feedback=None
        if vf.exists():
            with np.load(vf) as d:feedback=d['values'][mask].copy()
        for i,sid in enumerate(ids):
            target=signal[:,i,:,0];actual=signal[:,i,:,1];torque=signal[:,i,:,2]
            velocity=feedback[:,i,:,0] if feedback is not None else np.gradient(actual,dt,axis=0)
            row=dict(checkpoint=run['checkpoint'],leg_p=run['leg_p'],leg_d=run['leg_d'],sample_id=sid,
                sample_hz=500,window_s=[10,15],actual_angle_peak_to_peak_deg=float(np.rad2deg(np.ptp(actual,axis=0)).max()),
                last_second_angle_peak_to_peak_deg=float(np.rad2deg(np.ptp(actual[-500:],axis=0)).max()),
                target_angle=spectrum(target,dt),actual_angle=spectrum(actual,dt),actual_velocity=spectrum(velocity,dt),requested_torque=spectrum(torque,dt),
                velocity_source='true500Hz qvel' if feedback is not None else '500Hz position finite difference')
            if feedback is not None and 'velnoise' in sid:
                error=float(np.abs(feedback[:,i,:,1]-feedback[:,i,:,0]-feedback[:,i,:,2]).max())
                assert error<1e-5
                row['feedback_identity_max_error_rad_s']=error
                row['injected_noise_std_rad_s']=float(feedback[:,i,:,2].std())
                if sid=='armature_x2_velnoise_0.2_h26':
                    if noise_reference is None:noise_reference=feedback[:,i,:,2].copy()
                    checks.append(dict(checkpoint=run['checkpoint'],shared_noise_exact=np.array_equal(noise_reference,feedback[:,i,:,2])))
            rows.append(row)
    assert all(c['shared_noise_exact'] for c in checks)
    result=dict(rows=rows,shared_noise_checks=checks,physics_steps=0,model_forwards=0,
        interpretation='5Hz descriptive band only; physical feedback hypotheses, not measured real-robot noise/delay. Same x2 armature across policies.')
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 500Hz速度反馈对照','', '| 模型 | 条件，0.26m | 腿速主频Hz | 腿速≥5Hz能量占比 | 请求力矩波动RMS Nm | 末1秒关节峰峰值° |', '|---|---|---:|---:|---:|---:|']
    for r in rows:
        if r['sample_id'] not in ('armature_x2_h26','armature_x2_velnoise_0.2_h26','armature_x2_veldelay_6ms_h26'):continue
        lines.append(f'| {Path(r["checkpoint"]).stem} | {r["sample_id"]} | {r["actual_velocity"]["peak_hz"]:.2f} | {r["actual_velocity"]["fraction_above5hz"]:.4f} | {r["requested_torque"]["rms"]:.3f} | {r["last_second_angle_peak_to_peak_deg"]:.3f} |')
    lines+=['','没有将噪声或延迟写入训练/H7。当前只是共同参数候选的仿真检验，不能凭文字描述认定同时匹配三个实机现象。']
    (args.output/'README.md').write_text('\n'.join(lines)+'\n')
