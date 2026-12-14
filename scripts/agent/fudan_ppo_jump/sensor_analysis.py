"""fudan_ppo_jump / sensor analysis. Run with python -m scripts.agent fudan_ppo_jump <action>."""
import argparse
import json
from pathlib import Path


def diagnose_real022_timing():
    """对已核验Jump022日志补查反馈停更先后、阶段事件与成功仿真初态。"""
    import zipfile

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    from .analyze_real022 import read_csv, matrix, LEGS
    from .probe_takeoff_work import ROOT, write_json


    def run(source_report, output):
        source = json.loads(source_report.read_text())
        output.mkdir(parents=True, exist_ok=False)
        records = []
        with zipfile.ZipFile(source['source']) as archive:
            for session in source['sessions']:
                name = session['name']
                stair = read_csv(archive, name+'/h7-stair.csv')
                net = read_csv(archive, name+'/model-input-actions.csv')
                pd = read_csv(archive, name+'/h7-pd.csv')
                times = stair['h7_us']
                for episode in [e for e in source['episodes'] if e['session'] == name]:
                    start = episode['start_board_us']
                    result = dict(label=episode['label'], phase_observations=[])
                    for phase in episode['observed_phases']:
                        at = start+phase['at_ms']*1000
                        j = min(int(np.searchsorted(times, at)), len(times)-1)
                        n = int(np.argmin(abs(net['board_time_us']-at)))
                        before = (times >= at-30000) & (times <= at)
                        acceleration = np.linalg.norm(matrix(stair, ['acc_x_g', 'acc_y_g', 'acc_z_g'])[before], axis=1)
                        result['phase_observations'].append(dict(**phase,
                            geometric_sample_offset_ms=float((times[j]-at)/1000),
                            leg_length_m=[float(stair[k+'_length_m'][j]) for k in ('left', 'right')],
                            leg_length_rate_m_s=[float(stair[k+'_length_rate_m_s'][j]) for k in ('left', 'right')],
                            support_force_estimate_N=float(net['support_force_n'][n]),
                            previous30ms_min_accel_g=float(acceleration.min())))
                    delay = episode['first_fault_after_ms']
                    if delay is not None:
                        fault = start+delay*1000
                        j = int(np.searchsorted(times, fault, side='right'))-1
                        freezes = []
                        for motor in LEGS:
                            feedback = matrix(stair, ['angle_rad_'+motor, 'velocity_rad_s_'+motor, 'feedback_nm_'+motor])
                            k = j
                            while k > 0 and np.array_equal(feedback[k-1], feedback[j]):
                                k -= 1
                            freezes.append(dict(motor=motor, constant_feedback_from_ms=float((times[k]-start)/1000),
                                constant_duration_before_fault_ms=float((fault-times[k])/1000),
                                last_triplet=feedback[j].tolist()))
                        result.update(fault_after_ms=delay, feedback_freeze=freezes)
                    records.append(result)
        sim_root = ROOT/'artifacts/fudan_ppo_jump/20261123-height022-01/v0_h0.22'
        cases = json.loads((sim_root/'probe/cases.json').read_text())
        metadata = json.loads((sim_root/'metadata.json').read_text())
        qadr = np.asarray(metadata['motor_qadr'])[[0, 1, 3, 4]]
        rows = []
        for case in cases:
            with np.load(sim_root/'probe'/f'start{case["id"]:02d}.npz') as raw:
                first = case['jumps'][0]
                lift = round(first['takeoff_s']*1000)
                rows.append(dict(case=case['id'], initial_leg_length_m=raw['length'][2000].tolist(),
                    minimum_leg_length_m=raw['length'][2000:lift].min(0).tolist(),
                    takeoff_leg_length_m=raw['length'][lift].tolist(),
                    takeoff_after_ms=lift-2000, flight_ms=first['airtime_s']*1000,
                    handoff_after_ms=int(np.flatnonzero(raw['mode'])[-1]+1)*10-2000,
                    max_target_error_before_takeoff_rad=abs(raw['target'][2000:lift]-raw['qpos_pre'][2000:lift, qadr]).max(0).tolist()))
        comparison = {key: np.median([r[key] for r in rows], axis=0).tolist() for key in rows[0] if key != 'case'}
        write_json(output/'result.json', dict(source_report=str(source_report.resolve()),
            archive_sha256=source['archive_sha256'], real_episodes=records, simulation_cases=rows,
            simulation_medians=comparison, optimizer_updates=0, physics_steps=0,
            scope='Reported triplet constancy precedes fault. No individual receive timestamp or driver error code is present, so physical failure mechanism remains unconfirmed.'))
        plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        fault_rows = [r for r in records if 'fault_after_ms' in r]
        fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
        for i, row in enumerate(fault_rows):
            for side, color, offset in [('lf', 'C0', -.12), ('lr', 'C1', .12)]:
                f = next(x for x in row['feedback_freeze'] if x['motor'] == side)
                begin = f['constant_feedback_from_ms']
                ax.plot([begin, row['fault_after_ms']], [i+offset]*2, color=color, lw=4,
                        label=('左前反馈不变' if side == 'lf' else '左后反馈不变') if i == 0 else None)
                ax.scatter([begin], [i+offset], color=color)
                ax.text((begin+row['fault_after_ms'])/2, i+offset-.10,
                        f'{f["constant_duration_before_fault_ms"]:.1f} ms', ha='center', fontsize=9)
            ax.plot([row['fault_after_ms']]*2, [i-.28, i+.28], color='red', lw=2,
                    label='fault=4 / 撤销出力许可' if i == 0 else None)
        ax.set_yticks(range(len(fault_rows)), [r['label'] for r in fault_rows])
        ax.set_xlabel('相对本次首个Jump推理的时间 / ms')
        ax.set_title('左侧反馈先停止变化，随后报故障')
        ax.legend(loc='lower left', fontsize=9)
        ax.grid(axis='x', alpha=.2)
        ax.set_xlim(140, 550)
        fig.savefig(output/'fault-timing.png', dpi=160)
        plt.close(fig)
        print(json.dumps(dict(simulation_medians=comparison, faults=fault_rows), ensure_ascii=False))

    parser = argparse.ArgumentParser(description=diagnose_real022_timing.__doc__)
    parser.add_argument('--source-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.source_report, args.output)


def estimate_imu_height():
    """按现有H7竖直投影对实机IMU双积分，保留漂移与初值敏感性。"""
    import re
    import zipfile

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.integrate import cumulative_trapezoid
    from scipy.spatial.transform import Rotation

    from .analyze_real022 import read_csv, matrix
    from .probe_takeoff_work import ROOT, write_json
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha

    GRAVITY = 9.81


    def vertical_acceleration(quaternion, acceleration_g):
        # 复用大机 Attitude_Accel_Vertical 的轴映射，零比力时应得到向下的-g。
        rotation = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]])
        specific_world = rotation.apply(acceleration_g*np.array([1., -1., -1.]))
        return (specific_world[:, 2]-1.)*GRAVITY


    def integrate(time, acceleration, bias, anchor_s=-.2):
        anchor = int(np.searchsorted(time, anchor_s))
        velocity = cumulative_trapezoid(acceleration-bias, time, initial=0.)
        velocity -= velocity[anchor]  # 假设起跳前这一时刻的竖直速度为0。
        height = cumulative_trapezoid(velocity, time, initial=0.)
        height -= np.interp(0., time, height)
        return velocity, height, anchor


    def check_math():
        time = np.linspace(0., 1., 201)
        rotation = Rotation.from_euler('xyz', np.c_[.4*time, -.3*time, time])
        quaternion = rotation.as_quat()[:, [3, 0, 1, 2]]
        gravity_body = rotation.inv().apply(np.tile([0., 0., 1.], (len(time), 1)))
        static = vertical_acceleration(quaternion, gravity_body*[1., -1., -1.])
        freefall = vertical_acceleration(quaternion, np.zeros((len(time), 3)))
        velocity, height, _ = integrate(time, np.full(len(time), 2.), 0., 0.)
        assert abs(static).max() < 1e-12
        assert abs(freefall+GRAVITY).max() < 1e-12
        assert abs(velocity[-1]-2.) < 1e-12 and abs(height[-1]-1.) < 1e-12
        return dict(rotated_stationary_max_accel_error=float(abs(static).max()),
                    freefall_accel=-GRAVITY, constant_accel_final_velocity=float(velocity[-1]),
                    constant_accel_final_displacement=float(height[-1]))


    def run(archive_path, output):
        output.mkdir(parents=True, exist_ok=False)
        checks = check_math()
        result = dict(archive_sha256=sha(archive_path), math_checks=checks, trials=[],
            gravity_m_s2=GRAVITY, method='H7 big-machine quaternion projection; pre-trigger mean bias; two trapezoidal integrals.',
            bias_window_s=[-.9, -.2], zero_vertical_velocity_anchor_s=-.2,
            height_reference='IMU position at first Jump inference, relative height zero.',
            constraints='No landing height or velocity constraint; no ground clamp; no filtering to force return.',
            limitations=['Velocity initialization is assumed, not measured.',
                'IMU lever arm to body origin/COM is unknown; relative IMU displacement approximates body translation.',
                'Bias, attitude error and impact sampling cause accumulated drift. Sensitivity bands are not confidence intervals.',
                'Reference projection is current local H7 source; deployed firmware identity is not independently established.'],
            projection_source=str(ROOT/'deployment/H7_RL/imcalib/Algorithm/estimation/Attitude_Algorithm.c'),
            projection_source_sha256=sha(ROOT/'deployment/H7_RL/imcalib/Algorithm/estimation/Attitude_Algorithm.c'))
        arrays = {'archive_sha256': np.array(result['archive_sha256'])}
        plots = []
        with zipfile.ZipFile(archive_path) as archive:
            numbers = sorted(int(re.fullmatch(r'试次(\d+)-H7反馈\.csv', n)[1]) for n in archive.namelist()
                             if re.fullmatch(r'试次(\d+)-H7反馈\.csv', n))
            for number in numbers:
                data = read_csv(archive, f'试次{number}-H7反馈.csv')
                t = data['rel_s']
                assert np.all(np.diff(t) > 0) and np.diff(t).max() < .01
                assert np.ptp(data['board_us']-t*1e6) < 1.
                q = matrix(data, ['quat_'+str(j) for j in range(4)])
                a = matrix(data, ['acc_g_'+str(j) for j in range(3)])
                assert np.isfinite(q).all() and np.isfinite(a).all()
                az = vertical_acceleration(q, a)
                quiet = (t >= -.9) & (t < -.2)
                bias = float(az[quiet].mean())
                velocity, height, anchor = integrate(t, az, bias)
                family = []
                for lo, hi in ((-.9, -.5), (-.5, -.2), (-.9, -.2)):
                    mask = (t >= lo) & (t < hi)
                    for start in (-.4, -.2, 0.):
                        _, alternative, _ = integrate(t, az, float(az[mask].mean()), start)
                        family.append(alternative)
                family = np.asarray(family)
                jump_window = (t >= 0) & (t <= 1.)
                candidates = np.flatnonzero(jump_window)
                peak = int(candidates[np.argmax(height[jump_window])])
                peaks = family[:, jump_window].max(axis=1)
                summary = dict(trial=number, samples=len(t), time_span_s=[float(t[0]), float(t[-1])],
                    initial_bias_m_s2=bias, initial_accel_std_m_s2=float(az[quiet].std()),
                    zero_velocity_anchor_actual_s=float(t[anchor]),
                    relative_height_peak_first_second_m=float(height[peak]), peak_time_s=float(t[peak]),
                    peak_range_under_baseline_choices_m=[float(peaks.min()), float(peaks.max())],
                    final_relative_height_m=float(height[-1]), final_velocity_m_s=float(velocity[-1]),
                    maximum_sample_gap_ms=float(np.diff(t).max()*1000),
                    maximum_input_accel_norm_g=float(np.linalg.norm(a, axis=1).max()))
                result['trials'].append(summary)
                prefix = f'trial{number}_'
                for name, value in dict(board_us=data['board_us'], relative_s=t, height_m=height,
                    velocity_m_s=velocity, acceleration_m_s2=az, corrected_acceleration_m_s2=az-bias,
                    baseline_sensitivity_min_m=family.min(0), baseline_sensitivity_max_m=family.max(0)).items():
                    arrays[prefix+name] = value
                plots.append((number, t, az-bias, velocity, height, family))
        np.savez_compressed(output/'height.npz', **arrays)
        write_json(output/'report.json', result)
        plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        fig, axes = plt.subplots(4, 1, figsize=(11, 12), constrained_layout=True)
        for number, t, az, velocity, height, family in plots:
            label = f'试次{number}'
            short = (t >= -.2) & (t <= 1.)
            axes[0].plot(t[short], az[short], label=label, lw=1)
            axes[1].plot(t[short], velocity[short], label=label)
            line, = axes[2].plot(t[short], height[short]*100, label=label)
            axes[2].fill_between(t[short], family[:, short].min(0)*100, family[:, short].max(0)*100,
                                 color=line.get_color(), alpha=.13)
            axes[3].plot(t, height*100, label=label)
        for axis, ylabel in zip(axes, ('竖直加速度 / m/s²', '积分竖直速度 / m/s', '短窗相对高度 / cm', '全程相对高度 / cm')):
            axis.set_ylabel(ylabel);axis.grid(alpha=.2);axis.legend();axis.axhline(0, color='grey', lw=.7)
            axis.set_xlabel('相对首次Jump推理 / s')
        axes[0].set_title('按现有H7坐标映射去重力后积分；初速度假设为0')
        axes[2].set_title('阴影为基准窗口/初值时刻敏感性，非统计置信区间', fontsize=11)
        axes[3].set_title('保留落地后漂移，未强制归零', fontsize=11)
        fig.savefig(output/'height-estimate.png', dpi=150);plt.close(fig)
        print(json.dumps(result['trials'], ensure_ascii=False, indent=2))

    parser = argparse.ArgumentParser(description=estimate_imu_height.__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.output)
