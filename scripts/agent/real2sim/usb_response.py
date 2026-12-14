"""real2sim / usb response. Run with python -m scripts.agent real2sim <action>."""
import argparse
import json
import shutil
from pathlib import Path


def analyze_usb_pd_gap():
    """Audit recorded PD200 sim-to-real differences using frozen GPU evidence; no integration."""
    from contextlib import redirect_stdout
    import io

    import numpy as np
    from scipy.signal import welch
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from ct_mjlab.fudan_ppo_walk.policy import load_policy
    from .analyze_usb_pd500 import decode, NAMES
    from .replay_usb_pd_targets import sha, write

    ORDER = ('lf', 'lr', 'lw', 'rf', 'rr', 'rw')
    LEGS = [0, 1, 3, 4]
    COL = {name: i for i, name in enumerate(NAMES)}


    def signals(rows):
        get = lambda name: rows[:, COL[name]]
        obs = np.stack([get(f'obs_{i}') for i in range(25)], axis=1)
        g = obs[:, 3:6].copy()
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        angles = np.rad2deg(np.c_[np.arctan2(-g[:, 1], -g[:, 2]), np.arcsin(g[:, 0].clip(-1, 1))])
        return dict(obs=obs, command=obs[:, 6:9]/[2., .25, 5.], angles=angles,
                    **{field: np.stack([get(field+'_'+name) for name in ORDER], axis=1)
                       for field in ('current', 'target', 'velocity_rad_s', 'pd_model_nm', 'request_firmware_nm')})


    def motion(current, target, velocity, torque, angles, fs=200.):
        q = np.rad2deg(current[:, LEGS]); f, power = welch(q, fs=fs, axis=0, nperseg=min(len(q), round(2*fs)))
        df = f[1]-f[0]
        _, target_power = welch(np.rad2deg(target[:, LEGS]), fs=fs, axis=0, nperseg=min(len(q), round(2*fs)))
        _, wheel_power = welch(velocity[:, [2, 5]], fs=fs, axis=0, nperseg=min(len(q), round(2*fs)))
        spectrum_band = (f >= .5) & (f < 15)
        bands = {f'{lo:g}-{hi:g}Hz': np.sqrt(power[(f >= lo) & (f < hi)].sum(axis=0)*df).tolist()
                 for lo, hi in ((.5, 3), (3, 10), (10, 50))}
        return dict(leg_peak_to_peak_deg=np.ptp(q, axis=0).tolist(),
                    leg_error_mean_deg=np.rad2deg((target-current)[:, LEGS].mean(axis=0)).tolist(),
                    leg_error_RMS_deg=np.rad2deg(np.sqrt(np.mean((target-current)[:, LEGS]**2, axis=0))).tolist(),
                    leg_band_RMS_deg=bands,
                    leg_target_band_3_10Hz_RMS_deg=np.sqrt(target_power[(f >= 3) & (f < 10)].sum(axis=0)*df).tolist(),
                    leg_target_dominant_Hz=f[spectrum_band][np.argmax(target_power[spectrum_band], axis=0)].tolist(),
                    wheel_speed_dominant_Hz=f[spectrum_band][np.argmax(wheel_power[spectrum_band], axis=0)].tolist(),
                    spectrum_resolution_Hz=float(df),
                    wheel_speed_RMS_rad_s=np.sqrt(np.mean(velocity[:, [2, 5]]**2, axis=0)).tolist(),
                    wheel_speed_mean_rad_s=velocity[:, [2, 5]].mean(axis=0).tolist(),
                    wheel_target_RMS_rad_s=np.sqrt(np.mean(target[:, [2, 5]]**2, axis=0)).tolist(),
                    wheel_request_RMS_Nm=np.sqrt(np.mean(torque[:, [2, 5]]**2, axis=0)).tolist(),
                    roll_pitch_mean_deg=angles.mean(axis=0).tolist(), roll_pitch_peak_to_peak_deg=np.ptp(angles, axis=0).tolist())


    def audit(path, policy, metadata, output):
        x, sessions, decoding = decode(path)
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite telemetry: {path}')
        t = (x[:, 0]-x[0, 0])/1e6
        valid = (x[:, COL['pd_valid']] == 1) & (x[:, COL['obs_valid']] == 1) & (x[:, COL['warmup']] == 0)
        d = x[valid]; tv = t[valid]; s = signals(d); control = metadata['control']
        dt = np.diff(tv)
        if np.any(dt <= 0):
            raise ValueError(f'Nonmonotonic telemetry: {path}')
        report = dict(source=path.name, sha256=sha(path), rows=len(x), valid_rows=len(d), duration_s=float(t[-1]), decoding=decoding,
                      PD_dt_us_quantiles=np.quantile(dt*1e6, [0, .5, .95, 1]).tolist(),
                      sequence_gaps=int(np.count_nonzero(np.diff(d[:, 1]) != 1)),
                      board_drop_counter_increment=int(d[-1, COL['board_drops']]-d[0, COL['board_drops']]),
                      roll_pitch_min_deg=s['angles'].min(axis=0).tolist(), roll_pitch_max_deg=s['angles'].max(axis=0).tolist(),
                      observation_publish_to_PD_age_ms_quantiles=np.quantile(d[:, 0]/1000-d[:, COL['obs_publish_ms']], [0, .5, .95, 1]).tolist(),
                      command_min=s['command'].min(axis=0).tolist(), command_max=s['command'].max(axis=0).tolist(),
                      controller={}, zero_segments=[])
        report['constant_value_runs'] = {}
        for name, data in (('gyro_observation', s['obs'][:, :3]), ('gravity_observation', s['obs'][:, 3:6]),
                           ('leg_position_feedback', s['current'][:, LEGS])):
            changed = np.r_[True, np.any(data[1:] != data[:-1], axis=1) | (dt > .02)]
            starts = np.flatnonzero(changed); ends = np.r_[starts[1:], len(data)]
            lengths = tv[ends-1]-tv[starts]; longest = int(np.argmax(lengths))
            report['constant_value_runs'][name] = dict(initial_constant_s=float(lengths[0]),
                longest_constant_s=float(lengths[longest]), longest_start_end_s=[float(tv[starts[longest]]), float(tv[ends[longest]-1])],
                unique_values_first3s=int(len(np.unique(data[tv < tv[0]+3], axis=0))))
        for i, name in enumerate(ORDER):
            wheel = i in (2, 5); limit = 3.9 if wheel else 40.
            kp = control['wheel_stiffness'] if wheel else control['leg_stiffness']
            kd = control['wheel_damping'] if wheel else control['leg_damping']
            error = s['target'][:, i]-s['current'][:, i]; v = s['velocity_rad_s'][:, i]; torque = s['pd_model_nm'][:, i]
            expected = np.clip(kp*error-kd*v, -limit, limit); free = abs(torque) < limit-1e-4
            matrix = error[free, None] if wheel else np.c_[error[free], -v[free]]
            fit = np.linalg.lstsq(matrix, torque[free], rcond=None)[0]
            firmware = s['request_firmware_nm'][:, i]
            scale = float(np.dot(torque, firmware)/np.dot(torque, torque))
            report['controller'][name] = dict(fitted_PD=fit.tolist(), formula_max_error_Nm=float(abs(torque-expected).max()),
                                             saturation_fraction=float((~free).mean()), firmware_over_model_request=scale,
                                             firmware_mapping_max_error=float(abs(firmware-scale*torque).max()))
        unique = np.flatnonzero(np.r_[True, np.diff(d[:, COL['obs_sequence']]) != 0])
        obs = s['obs'][unique].astype('float32'); ud = d[unique]; ut = tv[unique]
        ids = np.arange(4, len(obs)-1)
        consecutive = (np.diff(ud[:, COL['obs_sequence']]) == 1) & (np.diff(ud[:, 2]) == 0)
        consecutive &= (np.diff(ut) < .03) & (sessions[valid][unique][1:] == sessions[valid][unique][:-1])
        ids = np.asarray([i for i in ids if consecutive[i-4:i+1].all()], dtype=int)
        history = np.stack([obs[i-4:i+1].reshape(-1) for i in ids])
        with torch.inference_mode():
            prediction, estimate = policy.act_inference(torch.from_numpy(obs[ids]), torch.from_numpy(history))
        prediction = prediction.numpy().clip(-100, 100); actual = obs[ids+1, 19:25]; difference = prediction-actual
        mapped = actual.astype('float64').copy()
        mapped[:, LEGS] = np.asarray(control['nominal_leg_positions'])+actual[:, LEGS]*control['leg_position_scale']
        mapped[:, [2, 5]] = np.clip(actual[:, [2, 5]]*control['wheel_velocity_scale'], -control['max_wheel_velocity'], control['max_wheel_velocity'])
        report['policy'] = dict(reconstructed_frames=len(ids), RMS_action_error=float(np.sqrt(np.mean(difference**2))),
                                max_action_error=float(abs(difference).max()),
                                matching_fraction=float(np.all(abs(difference) <= 1e-4+1e-4*abs(actual), axis=1).mean()),
                                target_mapping_max_error=abs(mapped-s['target'][unique[ids]]).max(axis=0).tolist(),
                                policy_dt_us_quantiles=np.quantile(np.diff(ut)*1e6, [0, .5, .95, 1]).tolist())
        # 观测与同次PD角的时间匹配仅作相对年龄诊断，不冒充完整链路延迟。
        obsq = obs[:, 9:13]+np.asarray(control['nominal_leg_positions'])
        lag_ms = np.arange(31); lag_errors = []
        use = (ut >= tv[0]+.04) & (ut <= tv[-1]-.04)
        for lag in lag_ms:
            interpolated = np.stack([np.interp(ut[use]-lag/1000, tv, s['current'][:, i]) for i in LEGS], axis=1)
            lag_errors.append(np.sqrt(np.mean((obsq[use]-interpolated)**2, axis=0)))
        lag_errors = np.asarray(lag_errors)
        report['relative_observation_alignment'] = dict(best_lag_ms_per_leg=lag_ms[np.argmin(lag_errors, axis=0)].tolist(),
            best_RMS_deg_per_leg=np.rad2deg(lag_errors.min(axis=0)).tolist(),
            limitation='Observation pose versus contemporaneous PD pose only; source sensor timestamp, actual inference completion and motor current arrival are absent.')
        zero = valid & (abs(x[:, COL['obs_6']]) < 1e-5) & (abs(x[:, COL['obs_7']]) < 1e-5)
        boundaries = np.r_[0, np.flatnonzero(np.diff(zero))+1, len(x)]
        windows = []
        for first, end in zip(boundaries[:-1], boundaries[1:]):
            duration = t[end-1]-t[first]
            if not zero[first] or duration < 1.2:
                continue
            ids0 = np.arange(first, end); ids0 = ids0[t[ids0] >= t[first]+1.]
            z = signals(x[ids0]); flat = bool(np.max(np.ptp(z['current'][:, LEGS], axis=0)) < 1e-6)
            item = dict(start_s=float(t[first]), end_s=float(t[end-1]), duration_s=float(duration), discard_first_s=1.,
                        command_height_min_max=[float(z['command'][:, 2].min()), float(z['command'][:, 2].max())],
                        frozen_joint_positions=flat,
                        **motion(z['current'], z['target'], z['velocity_rad_s'], z['pd_model_nm'], z['angles']))
            item['steady_comparison_eligible'] = bool(duration >= 3 and not flat and abs(z['angles']).max() <= 10
                and np.allclose(z['command'][:, 2], .22))
            report['zero_segments'].append(item)
            if item['steady_comparison_eligible']:
                windows.append((item, t[ids0], z))
        # 离线复算的估速只用于展示，不能作为实测机身速度。
        np.savez_compressed(output/(path.stem+'-policy.npz'), time_s=ut[ids], predicted_action=prediction,
                            recorded_next_previous_action=actual, estimated_velocity=estimate.numpy())
        return report, (tv, s), windows


    def reference(root):
        protocol = json.loads((root/'gpu/protocol.json').read_text())
        with np.load(root/'motor-pd200.npz') as saved:
            values = saved['values'].copy(); times = saved['time'].copy()
            if saved['fields'].tolist() != ['target', 'actual', 'velocity', 'torque'] or saved['motor_order'].tolist() != list(ORDER):
                raise ValueError('GPU motor field ordering differs')
        reports = []
        for j, sample in enumerate(protocol['samples']):
            if sample['case']['category'] != 'zero':
                continue
            mask = times >= 25.; a = values[mask, j].reshape(-1, 4, 6)
            path = root/'gpu/traces'/(sample['id']+'.npz')
            with np.load(path) as trace:
                rp = np.stack([np.interp(times[mask], trace['time'], trace['roll_pitch_deg'][:, k]) for k in (0, 1)], axis=1)
            reports.append(dict(id=sample['id'], command_height_m=sample['case']['segments'][0]['command'][2],
                                window_s=[25., 30.], **motion(a[:, 1], a[:, 0], a[:, 2], a[:, 3], rp), trace_sha256=sha(path)))
        return dict(source=str(root.resolve()), motor_sha256=sha(root/'motor-pd200.npz'), samples=reports,
                    limitation='Same frozen checkpoint, nominal GPU zero command; real initial state, support, bias and prior commands differ. Descriptive comparison, not paired causal proof.')


    def plot(output, reports, traces, windows):
        fig, axes = plt.subplots(len(reports), 3, figsize=(15, 12), squeeze=False)
        for j, ((t, s), report) in enumerate(zip(traces, reports)):
            axes[j, 0].plot(t, s['command'][:, 0], label='vx m/s')
            axes[j, 0].plot(t, s['command'][:, 1], label='yaw rad/s')
            axes[j, 1].plot(t, s['angles'][:, 0], label='roll')
            axes[j, 1].plot(t, s['angles'][:, 1], label='pitch from observation')
            for k, name in zip((2, 5), ('left', 'right')):
                axes[j, 2].plot(t, s['velocity_rad_s'][:, k], label=name, lw=.6)
            for segment in report['zero_segments']:
                for ax in axes[j]:
                    ax.axvspan(segment['start_s'], segment['end_s'], color='green', alpha=.08)
            axes[j, 0].set_ylabel(f'Part {j+1}')
            for ax in axes[j]:
                ax.grid(alpha=.2); ax.legend(fontsize=7, loc='upper right')
        for ax, title in zip(axes[0], ('Commands / shaded: zero command', 'Observation tilt (deg)', 'Measured wheel speed (rad/s)')):
            ax.set_title(title)
        for ax in axes[-1]:
            ax.set_xlabel('Seconds within original file')
        fig.tight_layout(); fig.savefig(output/'overview.png', dpi=140); plt.close(fig)
        if windows:
            label, item, t, s = max(windows, key=lambda row: row[1]['duration_s'])
            fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
            for ax, k in zip(axes.flat, range(6)):
                scale = 1. if k in (2, 5) else 180/np.pi
                actual = s['velocity_rad_s'][:, k] if k in (2, 5) else s['current'][:, k]
                ax.plot(t, actual*scale, label='Measured')
                ax.plot(t, s['target'][:, k]*scale, label='Target', alpha=.8)
                ax.set_title(ORDER[k]+(' (rad/s)' if k in (2, 5) else ' (deg)')); ax.grid(alpha=.2); ax.legend(fontsize=8)
            for ax in axes[-1]:
                ax.set_xlabel('Seconds within original file')
            fig.suptitle(f'{label}, zero command, first 1s discarded; static leg error also exists in simulation')
            fig.tight_layout(); fig.savefig(output/'zero-command-tracking.png', dpi=150); plt.close(fig)


    def plot_frequency(output, windows, gpu_root):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        groups = [(label.split('-')[2], s) for label, _, _, s in windows]
        protocol = json.loads((gpu_root/'gpu/protocol.json').read_text())
        index = next(i for i, s in enumerate(protocol['samples']) if s['id'] == 'zero_0_0_0.22__50001')
        with np.load(gpu_root/'motor-pd200.npz') as a:
            times = a['time'][a['time'] >= 25]; values = a['values'][a['time'] >= 25, index].reshape(-1, 4, 6)
        with np.load(gpu_root/'gpu/traces/zero_0_0_0.22__50001.npz') as a:
            angles = np.stack([np.interp(times, a['time'], a['roll_pitch_deg'][:, k]) for k in (0, 1)], axis=1)
        groups.append(('GPU 25-30s', dict(target=values[:, 0], velocity_rad_s=values[:, 2], angles=angles)))
        for label, data in groups:
            signals0 = (np.rad2deg(data['target'][:, 3]), data['velocity_rad_s'][:, 2], data['angles'][:, 1])
            for ax, signal in zip(axes, signals0):
                f, power = welch(signal, fs=200, nperseg=min(len(signal), 400))
                ax.semilogy(f, np.maximum(power, 1e-12), label=label, lw=1.2)
        for ax, title in zip(axes, ('Right-front leg TARGET (deg^2/Hz)', 'Left wheel measured speed ((rad/s)^2/Hz)', 'Pitch: real obs / GPU state (deg^2/Hz)')):
            ax.set_xlim(.5, 15); ax.set_title(title, fontsize=10); ax.set_xlabel('Hz'); ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.suptitle('Same model and 0.22m zero command; different initial state/prior commands, not paired physics')
        fig.tight_layout(); fig.savefig(output/'frequency-gap.png', dpi=150); plt.close(fig)


    def main():
        p = argparse.ArgumentParser(analyze_usb_pd_gap.__doc__)
        p.add_argument('--logs', type=Path, required=True); p.add_argument('--checkpoint', type=Path, required=True)
        p.add_argument('--gpu-reference', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
        args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False); torch.set_num_threads(1)
        gpu_plan = json.loads((args.gpu_reference/'plan.json').read_text())
        if gpu_plan['sha256'] != sha(args.checkpoint) or sha(gpu_plan['checkpoint']) != gpu_plan['sha256']:
            raise ValueError('GPU checkpoint differs')
        with redirect_stdout(io.StringIO()):
            policy, metadata = load_policy(args.checkpoint, 'cpu')
        reports = []; traces = []; windows = []
        for path in sorted(args.logs.glob('*.bin')):
            report, trace, found = audit(path, policy, metadata, args.output)
            reports.append(report); traces.append(trace)
            windows += [(path.stem, *item) for item in found]
        gpu = reference(args.gpu_reference)
        result = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha(args.checkpoint),
                      control=metadata['control'], control_timing=metadata['control_timing'], training_disturbances=metadata['disturbances'],
                      sessions=reports, GPU_reference=gpu, physics_steps=0, training_updates=0,
                      offline_policy_frames=sum(r['policy']['reconstructed_frames'] for r in reports),
                      limitations=['Requested torque is not measured output torque/current.',
                                   'Body translation, body height, support/contact and raw unbiased IMU are not recorded.',
                                   'Short mixed-command zero segments do not establish full30s parking acceptance.',
                                   'Observation publish age is not total sensor/action latency.'])
        write(args.output/'summary.json', result)
        plot(args.output, reports, traces, windows)
        plot_frequency(args.output, windows, args.gpu_reference)
        print(json.dumps(dict(output=str(args.output), policy_frames=result['offline_policy_frames'],
                              max_action_error=max(r['policy']['max_action_error'] for r in reports),
                              steady_zero_windows=len(windows), GPU_reference=gpu['samples']), indent=2))

    main()


def localize_usb_response_onset():
    """Locate first observable replay discrepancies; do not infer motor faults from ordering."""

    import mujoco
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .replay_usb_pd_targets import sha,write

    p=argparse.ArgumentParser(localize_usb_response_onset.__doc__);p.add_argument('--experiment',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output;out.mkdir(exist_ok=False);root=a.experiment;run=root/'wheel-mechanics-validation-01'
    source=root/'mujoco-target-replay-01/inputs.npz'
    with np.load(source) as f:real={k:f[k].copy() for k in f.files}
    plan=json.loads((run/'plan.json').read_text())
    with np.load(run/'traces.npz') as f:v=f['motor_velocity'].copy();q=f['qpos'].copy();request=f['request'].copy();starts=f['starts'].copy()
    model=mujoco.MjModel.from_binary_path(str(root/'mujoco-target-replay-01/model.mjb'));data=mujoco.MjData(model)
    qi=np.asarray([int(model.joint('robot/'+name).qposadr[0]) for name in ('lf0','lf00','lfwheel','rf0','rf00','rfwheel')]);legs=[0,1,3,4];wheels=[2,5];n=len(starts)
    horizons=[0,1,2,5,10,25,50,100];rows=[]
    for j,c in enumerate(plan['profiles']):
        row=dict(profile=c,horizons=[])
        for k in horizons:
            e=v[k,j*n:(j+1)*n]-real['velocity'][starts+k]
            eq=np.rad2deg(q[k,j*n:(j+1)*n][:,qi[legs]]-real['current'][starts+k][:,legs]);dv=real['velocity'][starts+k]-real['velocity'][starts]
            row['horizons'].append(dict(elapsed_ms=k*2,velocity_error_RMS_rad_s=np.sqrt(np.mean(e**2,axis=0)).tolist(),
                observed_delta_velocity_RMS_rad_s=np.sqrt(np.mean(dv**2,axis=0)).tolist(),
                leg_position_error_RMS_deg=np.sqrt(np.mean(eq**2,axis=0)).tolist(),
                maximum_velocity_error_rad_s=float(abs(e).max()),maximum_leg_position_error_deg=float(abs(eq).max())))
        rows.append(row)
    # 只做初态运动学检查：主动关节、闭链销点位置与相对速度是否自洽，不推进CPU物理。
    with np.load(root/'short-window-final-01/trajectories.npz') as f:initial_v=f['initial_qvel'][:n].copy()
    closure=[];closure_speed=[]
    for i in range(n):
        data.qpos[:]=q[0,i];mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
        for side in ('left','right'):
            for pin in (1,2):
                first=model.site(f'robot/{side}_rear_pin{pin}').id;second=model.site(f'robot/{side}_front_pin{pin}').id
                j1=np.zeros((3,model.nv));j2=np.zeros_like(j1);mujoco.mj_jacSite(model,data,j1,None,first);mujoco.mj_jacSite(model,data,j2,None,second)
                closure.append(float(np.linalg.norm(data.site_xpos[first]-data.site_xpos[second])))
                closure_speed.append(float(np.linalg.norm((j1-j2)@initial_v[i])))
    initial_torque_error=float(abs(request[0,:n]-real['recorded_torque'][starts]).max())
    w=int(np.flatnonzero(starts==8500)[0]);example=[]
    for k in horizons:
        example.append(dict(elapsed_ms=k*2,simulated_delta_velocity_rad_s=(v[k,w]-v[0,w]).tolist(),
            observed_delta_velocity_rad_s=(real['velocity'][8500+k]-real['velocity'][8500]).tolist(),velocity_error_rad_s=(v[k,w]-real['velocity'][8500+k]).tolist()))
    alignment=json.loads((root/'early-torque-alignment-01/result.json').read_text());shift_rows=[]
    for part in ('first16s','last8s'):
        for ms in (2,10,20):
            b=next(e for e in alignment['rows'][0]['errors'] if e['part']==part and e['time_ms']==ms)
            for group,metric in (('wheels','wheels_RMS_rad_s'),('legs','legs_RMS_rad_s'),('all','legs_RMS_rad_s')):
                choices=[(r['profile'],next(e for e in r['errors'] if e['part']==part and e['time_ms']==ms)) for r in alignment['rows'] if r['profile']['group']==group or r['profile']['offset_ms']==0]
                best=min(choices,key=lambda x:x[1][metric]);shift_rows.append(dict(part=part,elapsed_ms=ms,group=group,best_offset_ms=best[0]['offset_ms'],
                    legs_error_ratio=best[1]['legs_RMS_rad_s']/b['legs_RMS_rad_s'],wheels_error_ratio=best[1]['wheels_RMS_rad_s']/b['wheels_RMS_rad_s']))
    write(out/'summary.json',dict(motor_order=['lf0','lf00','lfwheel','rf0','rf00','rfwheel'],rows=rows,window17_example=example,
        initial_request_error_Nm=initial_torque_error,initial_pin_closure_max_m=max(closure),initial_pin_relative_speed_max_m_s=max(closure_speed),
        alignment_best_by_group=shift_rows,limitations=['2ms is logging/simulation resolution, not a causal ordering of real motor faults.',
        'Motor sample age/current and base translation not measured; cannot separate drive response, plant forces and exact initial support.',
        'IMU is100Hz held data; no sub-10ms attitude onset ranking. Shift selection uses already-inspected single-session data.'],
        new_physics_steps=0,training_updates=0,source_sha256={str(path):sha(path) for path in (source,run/'traces.npz',root/'early-torque-alignment-01/result.json')}))
    np.savez_compressed(out/'window17.npz',time_ms=np.arange(101)*2,real_velocity=real['velocity'][8500:8601],sim_velocity=v[:,w],request=real['recorded_torque'][8500:8600])
    fig,axes=plt.subplots(3,2,figsize=(11,8),sharex=True)
    for i,ax in enumerate(axes.flat):
        ax.plot(np.arange(11)*2,real['velocity'][8500:8511,i]-real['velocity'][8500,i],label='Measured',color='black',lw=2)
        ax.plot(np.arange(11)*2,v[:11,w,i]-v[0,w,i],label='Original replay',color='#008bc4',lw=1.5)
        ax.set_title(['Left-front leg','Left-rear leg','Left wheel','Right-front leg','Right-rear leg','Right wheel'][i]);ax.grid(alpha=.25);ax.set_ylabel('Change in speed (rad/s)');ax.legend(fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Elapsed time (ms)')
    fig.suptitle('First20ms of log17.000s window / same initial joint positions and speeds\nMotor-axis signs retained; recorded torque input, no policy inference',fontsize=11);fig.tight_layout();fig.savefig(out/'early-response.png',dpi=150);plt.close(fig)
    shutil.copy2(__file__,out/'source.py');print(json.dumps(dict(initial_request_error_Nm=initial_torque_error,initial_pin_closure_max_m=max(closure),initial_pin_relative_speed_max_m_s=max(closure_speed),example10ms=example[3]),indent=2))


def probe_usb_torque_alignment():
    """GPU early-response diagnostic: source-row alignment hypotheses, not real delay fitting."""
    import time

    import numpy as np
    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import DisturbanceConfig
    from ct_mjlab.envs.chuanliantui.huananhu_action import HuananhuPdAction
    from .replay_usb_pd_targets import sha,write

    p=argparse.ArgumentParser(probe_usb_torque_alignment.__doc__);p.add_argument('--experiment',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output;out.mkdir(exist_ok=False);torch.set_num_threads(1)
    source=a.experiment/'mujoco-target-replay-01/inputs.npz';initial=a.experiment/'short-window-final-01/trajectories.npz'
    with np.load(source) as f:inputs={k:f[k].copy() for k in f.files}
    with np.load(initial) as f:
        all_starts=f['starts'];valid=all_starts>=5;starts=all_starts[valid];n=len(starts)
        q0=f['qpos'][0,:len(all_starts)][valid].copy();v0=f['initial_qvel'][:len(all_starts)][valid].copy()
    profiles=[dict(group='all',offset_ms=0)]+[dict(group=group,offset_ms=ms) for group in ('all','wheels','legs') for ms in (-10,-6,-2,2,6,10)]
    write(out/'plan.json',dict(profiles=profiles,starts_s=(starts*.002).tolist(),duration_s=.02,
        meaning='Negative offset uses earlier logged requests; positive offset uses future requests ONLY to diagnose timestamp/measurement alignment, never a deployable controller.',
        limitations='Velocity sample age and actual motor current/shaft torque unmeasured; lower error after shifting does not identify physical lag.',
        selection='Report group-wise fit/validation errors; no automatic adoption or training.',source_sha256=sha(source),initial_sha256=sha(initial)))
    shutil.copy2(__file__,out/'source.py')
    cfg=FudanWalkCfg();cfg.control.leg_stiffness=60.;cfg.control.leg_damping=2.;cfg.control.wheel_stiffness=.1
    env=FudanEnv(n*len(profiles),seed=30001,randomized=False,disturbances=DisturbanceConfig(),cfg=cfg)
    try:
        sim=env.env.sim;action=env.action;device=env.device;vids=action._motor_v_adr;qids=action._motor_q_adr
        motors=[sim.mj_model.actuator('robot/'+name+'_motor').id for name in ('lf0','lf00','lfwheel','rf0','rf00','rfwheel')]
        sim.data.qpos.copy_(torch.tensor(np.tile(q0,(len(profiles),1)),device=device,dtype=torch.float32));sim.data.qvel.copy_(torch.tensor(np.tile(v0,(len(profiles),1)),device=device,dtype=torch.float32))
        sim.data.ctrl.zero_();sim.forward();env.env.scene.update(dt=0.)
        velocities=[sim.data.qvel[:,vids].cpu().numpy().copy()];positions=[sim.data.qpos.cpu().numpy().copy()];written=[];max_error=0.;began=time.time()
        for step in range(10):
            action.process_actions(torch.zeros(env.num_envs,6,device=device));HuananhuPdAction.apply_actions(action)
            requests=[]
            for c in profiles:
                r=inputs['recorded_torque'][starts+step].copy();ids={'all':list(range(6)),'legs':[0,1,3,4],'wheels':[2,5]}[c['group']]
                shifted=inputs['recorded_torque'][starts+step+c['offset_ms']//2]
                r[:,ids]=shifted[:,ids];requests.append(r)
            request=torch.tensor(np.concatenate(requests),device=device,dtype=torch.float32)
            action._entity.set_joint_effort_target(request,joint_ids=action._physical_joint_ids);env.env.scene.write_data_to_sim()
            max_error=max(max_error,float(abs(sim.data.ctrl[:,motors]-request).max()));written.append(sim.data.ctrl[:,motors].cpu().numpy().copy())
            sim.step();env.env.scene.update(dt=.002);velocities.append(sim.data.qvel[:,vids].cpu().numpy().copy());positions.append(sim.data.qpos.cpu().numpy().copy())
        v=np.asarray(velocities);q=np.asarray(positions);assert np.isfinite(v).all() and np.isfinite(q).all() and max_error==0
        np.savez_compressed(out/'traces.npz',motor_velocity=v,qpos=q,request=np.asarray(written),starts=starts)
        rows=[]
        for j,c in enumerate(profiles):
            row=dict(profile=c,errors=[])
            for step in (1,5,10):
                error=v[step,j*n:(j+1)*n]-inputs['velocity'][starts+step]
                for part,mask in (('first16s',starts<8000),('last8s',starts>=8000)):
                    e=error[mask];row['errors'].append(dict(time_ms=step*2,part=part,
                        per_motor_RMS_rad_s=np.sqrt(np.mean(e**2,axis=0)).tolist(),legs_RMS_rad_s=float(np.sqrt(np.mean(e[:,[0,1,3,4]]**2))),wheels_RMS_rad_s=float(np.sqrt(np.mean(e[:,[2,5]]**2)))))
            rows.append(row)
        write(out/'result.json',dict(complete=True,backend='mujoco_warp_gpu',worlds=env.num_envs,steps_per_world=10,wall_s=time.time()-began,request_write_error_Nm=max_error,rows=rows,training_updates=0,policy_forwards=0,adopted=False))
        print(json.dumps(dict(complete=True,worlds=env.num_envs,steps_per_world=10,request_write_error_Nm=max_error)))
    finally:env.close()


def render_usb_joint_error():
    """Render saved GPU torque-replay error beside measured-joint reconstruction."""

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from scipy.spatial.transform import Rotation,Slerp
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    from .replay_usb_pd_targets import PoseSolver,sha,write

    p=argparse.ArgumentParser(render_usb_joint_error.__doc__);p.add_argument('--experiment',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    replay=a.experiment/'wheel-torque-short-replay-01';original=a.experiment/'mujoco-target-replay-01'
    profiles=json.loads((replay/'plan.json').read_text())['profiles']
    selected=profiles.index(dict(mode='recorded_torque',initial='rolling',tau_ms=0))
    with np.load(replay/'traces.npz') as f:
        starts=f['starts'];window=int(np.flatnonzero(starts==8500)[0]);world=selected*len(starts)+window
        simulated=f['qpos'][:,world].copy()
    with np.load(original/'inputs.npz') as f:inputs={k:f[k].copy() for k in f.files}
    ticks=8500+np.arange(len(simulated));times=ticks*.002
    model=mujoco.MjModel.from_binary_path(str(original/'model.mjb'));disable_model_sameframe_shortcuts(model)
    qi=int(model.joint('robot/rf0').qposadr[0]);model.vis.global_.offwidth=640;model.vis.global_.offheight=480
    # 只改变渲染颜色，标出右前主动杆；不修改或推进任何物理轨迹。
    body=int(model.body('robot/rf0').id)
    for i in np.flatnonzero(model.geom_bodyid==body):model.geom_matid[i]=-1;model.geom_rgba[i]=[1.,.38,.05,1.]
    reference_times=inputs['reference_indices']*.002
    quaternions=Slerp(reference_times,Rotation.from_quat(inputs['reference_qpos'][:,[4,5,6,3]]))(times).as_quat()[:,[3,0,1,2]]
    wheel_positions=np.stack([np.interp(times,reference_times,inputs['reference_qpos'][:,int(model.joint('robot/'+name).qposadr[0])]) for name in ('lfwheel','rfwheel')],axis=1)
    solver=PoseSolver();measured=[];closure=[]
    for k,tick in enumerate(ticks):
        motors=inputs['current'][tick].copy();motors[[2,5]]=wheel_positions[k]
        pose,error=solver.solve(motors);measured.append(solver.ground(pose,quaternions[k]));closure.append(error)
    measured=np.asarray(measured);actual=np.rad2deg(inputs['current'][ticks,3]);predicted=np.rad2deg(simulated[:,qi]);error=abs(predicted-actual)
    assert np.max(abs(np.rad2deg(measured[:,qi])-actual))<1e-9
    expected=json.loads((replay/'maximum-joint-errors.json').read_text())['rows'][selected]
    assert abs(float(error[-1])-expected['max_absolute_error_deg'])<1e-4
    np.savez_compressed(out/'displayed-poses.npz',time_s=times,measured_qpos=measured,simulated_qpos=simulated,measured_rf0_deg=actual,simulated_rf0_deg=predicted,error_deg=error)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
    title=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',25)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    camera=mujoco.MjvCamera();camera.distance=1.3;camera.elevation=-12.
    # 两栏采用同一右侧视角，避免各自跟随姿态把角度差隐藏掉。
    yaw=Rotation.from_quat(quaternions[0,[1,2,3,0]]).as_euler('xyz')[2]
    camera.azimuth=-90+np.rad2deg(yaw)
    option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
    data=mujoco.MjData(model);rendered=[]
    with mujoco.Renderer(model,width=640,height=480) as renderer:
        for k in range(len(times)):
            canvas=Image.new('RGB',(1280,672),'#18212b');draw=ImageDraw.Draw(canvas)
            draw.text((14,45),f'Log t={times[k]:.3f}s | elapsed={k*.002:.3f}s | rf0 angle difference={error[k]:.2f} deg',font=title,fill='#ffcd72')
            for col,(pose,label,angle) in enumerate(((measured[k],'MEASURED JOINTS - pose reconstruction',actual[k]),(simulated[k],'GPU REPLAY - recorded torque requests',predicted[k]))):
                data.qpos[:]=pose;mujoco.mj_forward(model,data);camera.lookat[:]=[pose[0],pose[1],.20]
                renderer.update_scene(data,camera=camera,scene_option=option);panel=Image.fromarray(renderer.render().copy());d=ImageDraw.Draw(panel)
                d.rectangle((0,0,640,90),fill='#18212b');d.text((12,5),label,font=font,fill='white')
                d.text((12,33),f'Right-front joint rf0 = {angle:+.2f} deg',font=title,fill='#ff9b43')
                d.text((12,65),'XY fixed, Z from geometry; body pose partly reconstructed' if col==0 else 'Original parameters; no added wheel lag; no policy feedback',font=small,fill='#bfc9d2')
                canvas.paste(panel,(640*col,90))
            draw=ImageDraw.Draw(canvas);draw.text((14,577),'Orange = right-front link. Left is reconstructed telemetry, not camera footage.',font=font,fill='white')
            draw.text((14,605),'Each side uses its own body pose. Real root translation/height were not measured.',font=font,fill='#ffcd72')
            draw.text((14,633),'Torque requests are replayed as recorded; simulated errors do not trigger new policy corrections.',font=small,fill='#bfc9d2')
            rendered.append(canvas)
    videos=[]
    for filename,stride,label in (('normal.mp4',10,'1x NORMAL'),('slow-10x.mp4',1,'0.1x SPEED / 10x SLOW MOTION')):
        frames=0
        with imageio.get_writer(out/filename,fps=50,codec='libx264',quality=8) as writer:
            # 运动段之后单独标注2秒定格，不把定格误称成持续运动。
            sequence=[(k,False) for k in range(0,len(times),stride)]+[(len(times)-1,True)]*100
            for k,hold in sequence:
                frame=rendered[k].copy();draw=ImageDraw.Draw(frame)
                draw.text((14,9),('END FRAME HOLD (2 seconds)' if hold else label)+' | source window 17.000-17.200s',font=title,fill='white')
                writer.append_data(np.asarray(frame));frames+=1
                if hold and frames==len(sequence):frame.save(out/'endpoint.png')
        reader=imageio.get_reader(out/filename);meta=reader.get_meta_data();decoded=sum(1 for _ in reader);reader.close()
        assert decoded==frames and meta['fps']==50 and abs(meta['duration']-frames/50)<.03
        videos.append(dict(file=filename,frames=frames,fps=50,duration_s=frames/50,motion_speed=.1 if stride==1 else 1.,end_hold_s=2,sha256=sha(out/filename),full_decode_passed=True))
    write(out/'report.json',dict(profile=profiles[selected],window_start_s=17.,window_end_s=17.2,
        measured_end_deg=float(actual[-1]),simulated_end_deg=float(predicted[-1]),absolute_error_deg=float(error[-1]),videos=videos,
        source_sha256={str(x):sha(x) for x in (replay/'traces.npz',original/'inputs.npz',original/'model.mjb')},
        real_root_position_measured=False,reference_attitude_interpolation='Slerp between archived50Hz IMU-derived poses',
        new_physics_steps=0,policy_forwards=0,training_updates=0))
    shutil.copy2(__file__,out/'render-source.py');print(json.dumps(dict(error_deg=float(error[-1]),videos=videos),indent=2))


def summarize_usb_wheel_mechanics():
    """Summarize frozen wheel-mechanics comparison without new physics or fitting."""

    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .replay_usb_pd_targets import write,sha

    p=argparse.ArgumentParser(summarize_usb_wheel_mechanics.__doc__);p.add_argument('--experiment',type=Path,required=True);a=p.parse_args()
    root=a.experiment;run=root/'wheel-mechanics-validation-01';out=run/'review';out.mkdir(exist_ok=False)
    result=json.loads((run/'result.json').read_text());plan=json.loads((run/'plan.json').read_text());parameters=json.loads((run/'actual-wheel-parameters.json').read_text())
    original=json.loads(Path('resources/robots/chuanliantui_new_1/mjlab/wheel_mechanical.json').read_text())
    source=root/'mujoco-target-replay-01/inputs.npz'
    with np.load(source) as f:measured=f['current'][:,[0,1,3,4]].copy();real_wheel=f['velocity'][:,[2,5]].copy()
    qids=np.asarray(json.loads((root/'mujoco-target-replay-01/gpu-report.json').read_text())['motor_qpos_indices'])[[0,1,3,4]]
    with np.load(run/'traces.npz') as f:starts=f['starts'].copy();q=f['qpos'].copy();v=f['motor_velocity'].copy()
    n=len(starts);ticks=starts[None,:]+np.arange(101)[:,None];ratios=[];maxima=[];actual=[]
    for j,c in enumerate(plan['profiles']):
        physical={}
        for field in ('armature','damping','frictionloss'):
            data=np.asarray(parameters[field])[j*n:(j+1)*n]
            expected=np.asarray(original[field])*c['parameters'].get(field+'_scale',1.)
            assert np.allclose(data,expected,rtol=1e-6,atol=1e-8)
            physical[field]=data[0].tolist()
        actual.append(dict(profile=c,physical=physical))
        error=np.rad2deg(q[:,j*n:(j+1)*n][:,:,qids]-measured[ticks]);k,w,axis=np.unravel_index(abs(error[1:]).argmax(),error[1:].shape);k+=1
        maxima.append(dict(profile=c,max_joint_error_deg=float(abs(error[k,w,axis])),joint=['lf0','lf00','rf0','rf00'][axis],record_time_s=float(ticks[k,w]*.002)))
    for r in result['rows']:
        c=r['profile']
        if c['parameters']['name']=='baseline':continue
        base=next(row for row in result['rows'] if row['profile']['mode']==c['mode'] and row['profile']['initial']==c['initial'] and row['profile']['parameters']['name']=='baseline')
        for part in ('first16s','last8s'):
            ratio={key:r[part][key]/base[part][key] for key in ('wheel_RMS_rad_s','leg_RMS_deg','gravity_RMS_deg','pitch_RMS_deg','roll_RMS_deg')}
            ratios.append(dict(mode=c['mode'],initial=c['initial'],part=part,ratios=ratio,
                diagnostic_pass=ratio['wheel_RMS_rad_s']<=.9 and max(ratio[k] for k in ratio if k!='wheel_RMS_rad_s')<=1.05,
                all_metrics_improved=all(value<=1 for value in ratio.values())))
    report=dict(scope='Frozen candidate across four initial-state assumptions and both logged-torque/PD-target modes; already inspected single real session, not independent hardware validation',
        rows=result['rows'],ratios=ratios,maximum_joint_errors=maxima,actual_parameters=actual,
        diagnostic_passed=sum(r['diagnostic_pass'] for r in ratios),strict_all_improved=sum(r['all_metrics_improved'] for r in ratios),comparisons=len(ratios),
        wheel_improvement_percent_range=[100*(1-max(r['ratios']['wheel_RMS_rad_s'] for r in ratios)),100*(1-min(r['ratios']['wheel_RMS_rad_s'] for r in ratios))],
        new_physics_steps=0,training_updates=0,adopted=False,source_sha256={str(path):sha(path) for path in (run/'result.json',run/'traces.npz',source)})
    write(out/'summary.json',report);shutil.copy2(__file__,out/'source.py')
    window=int(np.flatnonzero(starts==8500)[0]);time=17+np.arange(101)*.002
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for axis,(ax,label,motor) in enumerate(zip(axes,['Left wheel','Right wheel'],[2,5])):
        ax.plot(time,real_wheel[8500:8601,axis],color='black',lw=2,label='Measured')
        for name,color,text in [('baseline','#008bc4','Original'),('J0.75_F2_D1','#e16d18','Armature x0.75 / friction x2')]:
            j=next(j for j,c in enumerate(plan['profiles']) if c['mode']=='recorded_torque' and c['initial']=='rolling' and c['parameters']['name']==name)
            ax.plot(time,v[:,j*n+window,motor],color=color,lw=1.6,label=text)
        ax.set_title(label);ax.set_ylabel('Wheel speed (rad/s)');ax.grid(alpha=.25);ax.legend(fontsize=9,ncol=3)
    axes[-1].set_xlabel('Time in valid log (s)');fig.suptitle('Recorded torque / frozen mechanical candidate / 17.0-17.2 s\nNo torque scaling, added delay or response lag; original wheel-axis signs',fontsize=11)
    fig.tight_layout();fig.savefig(out/'wheel-window.png',dpi=150);plt.close(fig)
    print(json.dumps({key:report[key] for key in ('diagnostic_passed','strict_all_improved','comparisons','wheel_improvement_percent_range')},indent=2))
    print(json.dumps([r for r in maxima if r['profile']['initial']=='rolling'],indent=2))
