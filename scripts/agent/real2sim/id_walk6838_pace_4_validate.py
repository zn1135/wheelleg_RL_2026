"""Validate frozen candidates, report every regression, and compare integration steps."""
import copy
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco_warp
import numpy as np
from scipy import signal
import torch
import warp
from ct_mjlab.envs.chuanliantui.model import MODEL_XML
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import record

from scripts.agent.real2sim.id_walk6838_pace_0_prepare import (
    H7_ORDER, MODEL, ROOT, RUN, SHA, audit_frozen, load_frozen, parser, sha, write_json,
)
from scripts.agent.real2sim.id_walk6838_pace_1_precheck import band_response
from scripts.agent.real2sim.id_walk6838_pace_2_baseline import (
    PARAMETERS_P1, PARAMETERS_P2, Replay, TRACE, Windows, pack_traces, summarize, window_split,
)
from scripts.agent.real2sim.id_walk6838_pace_3_fit import read_json

MAIN = ('nominal', 'P1_command', 'P1_torque', 'P2')
COLORS = dict(nominal='#737c89', P1_command='#d97706', P1_torque='#2563eb', P2='#08917f')
METRICS = {
    'hip_angle_pooled_rmse_deg': '四髋角 °', 'hip_angle_rmse_deg': '分轴髋角 °',
    'hip_speed_rmse_rad_s': '髋速 rad/s', 'hip_torque_rmse_Nm': 'PD 力矩 N·m',
    'hip_applied_vs_logged_pd_rmse_Nm': '执行力矩对实录 PD N·m',
    'leg_length_rmse_mm': '腿长 mm', 'hip_to_wheel_rmse_mm': '髋轮投影 mm',
    'roll_pitch_rmse_deg': 'Roll/Pitch °', 'gyro_rmse_rad_s': '陀螺仪 rad/s',
    'filtered_gyro_x_rmse_rad_s': '8 Hz 滤波后 GX rad/s',
    'wheel_unsaturated_rad_s': '轮速未限幅 rad/s', 'wheel_saturated_rad_s': '轮速限幅 rad/s',
}


def candidate_set(frozen, parent_branch):
    nominal, command, torque, extended = [frozen[name] for name in MAIN]
    parent = frozen[f'P1_{parent_branch}']
    no_delay = copy.deepcopy(parent)
    no_delay['delay_ms'] = 0.
    no_bias = copy.deepcopy(parent)
    no_bias['bias_rad'] = [0.] * 4
    variants = {}
    for name, keys in (
        ('P2_spring_only', PARAMETERS_P2[:3]), ('P2_body_only', PARAMETERS_P2[3:]),
        ('P2_spring_bias_only', ('spring_bias_N',)), ('P2_Ixx_only', ('body_Ixx_scale',)),
    ):
        variant = copy.deepcopy(parent)
        variant['extra'].update({key: extended['extra'][key] for key in keys})
        variants[name] = variant
    return dict(nominal=nominal, P1_command=command, P1_torque=torque, P2=extended,
                P1_no_delay=no_delay, P1_no_bias=no_bias, **variants)


def item(row, key):
    if key in row:
        return row[key]
    group = 'unsaturated' if key == 'wheel_unsaturated_rad_s' else 'saturated'
    return row['wheel_speed_rmse_rad_s'][group]


def weights(row, key):
    if key == 'wheel_unsaturated_rad_s':
        return row['samples'] * (1. - np.asarray(row['wheel_sat_real_fraction']))
    if key == 'wheel_saturated_rad_s':
        return row['samples'] * np.asarray(row['wheel_sat_real_fraction'])
    return row['samples']


def comparable(value):
    return np.atleast_1d(np.asarray(value, dtype=float))


def scalar_or_list(x):
    vals = [float(v) if np.isfinite(v) else None for v in x]
    return vals[0] if len(vals) == 1 else vals


def compared(rows, baseline):
    assert [r['id'] for r in rows] == [r['id'] for r in baseline]
    m = {}
    for key in METRICS:
        a = np.stack([comparable(item(row, key)) for row in rows])
        b = np.stack([comparable(item(row, key)) for row in baseline])
        weight = np.stack([np.broadcast_to(weights(row, key), (a.shape[1],)) for row in rows])
        known = np.isfinite(a) & np.isfinite(b)
        delta = a - b
        better, worse = known & (delta < -1e-6), known & (delta > 1e-6)
        same = known & ~better & ~worse
        denom = np.where(known, weight, 0.).sum(axis=0)
        a_pool = np.sqrt(np.nansum(a*a*weight, axis=0) / np.where(denom > 0, denom, np.nan))
        b_pool = np.sqrt(np.nansum(b*b*weight, axis=0) / np.where(denom > 0, denom, np.nan))
        m[key] = dict(pooled=scalar_or_list(a_pool), nominal_pooled=scalar_or_list(b_pool),
                      pooled_delta=scalar_or_list(a_pool - b_pool),
                      window_counts=dict(better=better.sum(axis=0).tolist(), worse=worse.sum(axis=0).tolist(),
                                         tied=same.sum(axis=0).tolist(), missing=(~known).sum(axis=0).tolist()),
                      per_window_delta={r['id']: scalar_or_list(delta[i]) for i, r in enumerate(rows)})
    return dict(metrics=m, divergent_windows=[r['id'] for r in rows if r['diverged']],
                knee_limit_windows=[r['id'] for r in rows if r['knee_limit_overrun_rad'] > 0.],
                key_safety_failure_windows=[r['id'] for r in rows if r['diverged'] or r['initial_ik_rejected'] or
                                            r['knee_limit_overrun_rad'] > .010 or r['closure_max_m'] > .02],
                closure_max_mm=1000 * max(r['closure_max_m'] for r in rows))


def high_diagnostics(inputs, traces):
    t = inputs.time_s
    result, spectra = {}, {}
    common_real = inputs.real['gyro'][:, :, 0]
    for name, trace in traces.items():
        rows = []
        for part in sorted({w['part'] for w in inputs.windows}):
            runs = []
            for i, window in enumerate(inputs.windows):
                flag = (t[:, i] >= 15.) & (t[:, i] < 30.) & inputs.valid[:, i]
                if window['part'] == part and flag.sum() >= 100:
                    runs.append((i, flag))
            if not runs:
                continue
            power_real, power_sim, cross, n = [0.] * 4
            individual = []
            for i, flag in runs:
                ref, sim = common_real[flag, i], trace[flag, i, 33]
                high = band_response(ref[:, None], sim[:, None], [(.5, 3.), (8., 14.)],
                                     nperseg=min(400, len(ref)))
                opts = dict(fs=200., nperseg=min(400, len(ref)), nfft=400, detrend='constant')
                freq, a = signal.welch(ref, **opts)
                _, b = signal.welch(sim, **opts)
                _, c = signal.csd(ref, sim, **opts)
                power_real = power_real + len(ref)*a
                power_sim = power_sim + len(ref)*b
                cross = cross + len(ref)*c
                n += len(ref)
                band = (freq >= 8) & (freq <= 14)
                ratio = high['8-14Hz']['amplitude_ratio'][0]
                peak_real = float(freq[band][np.argmax(a[band])])
                peak_sim = float(freq[band][np.argmax(b[band])])
                fall = bool((abs(trace[flag, i, TRACE['roll_pitch']]).max() > np.pi/3.)
                            or (trace[flag, i, 37].min() < .09))
                enough = ratio is not None and .5 <= ratio <= 2.
                individual.append(dict(id=inputs.windows[i]['id'], peak_real_hz=peak_real,
                                       peak_sim_hz=peak_sim, enough_amplitude=enough,
                                       within_1_hz=abs(peak_real-peak_sim) <= 1., fall=fall,
                                       passed=not fall and enough and abs(peak_real-peak_sim) <= 1.,
                                       bands=high))
            power_real, power_sim, cross = power_real/n, power_sim/n, cross/n
            rpm = []
            for lo, hi in [(.5, 3.), (8., 14.)]:
                band = (freq >= lo) & (freq <= hi)
                refl = np.sqrt(power_real[band].sum() * (freq[1] - freq[0]))
                siml = np.sqrt(power_sim[band].sum() * (freq[1] - freq[0]))
                rpm.append(dict(band_hz=[lo, hi], real_rms_rad_s=float(refl), sim_rms_rad_s=float(siml),
                                amplitude_ratio=float(siml/refl),
                                phase_sim_minus_real_deg=float(np.angle(cross[band].sum(), deg=True)),
                                coherence=float(abs(cross[band].sum())**2 /
                                                (power_real[band].sum() * power_sim[band].sum())),
                                peak_real_hz=float(freq[band][np.argmax(power_real[band])]),
                                peak_sim_hz=float(freq[band][np.argmax(power_sim[band])])))
            rows.append(dict(part=part, windows=individual, evaluated_seconds=n / 200., bands=rpm))
            spectra[(name, part)] = (freq, power_real, power_sim)
        result[name] = rows
    return result, spectra


def plot_reference(inputs, traces, labels, mode, plot_dir):
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': .22})
    groups = [('low', 'holdout1'), ('rise', 'fit2'), ('high', 'holdout3'), ('descent', 'holdout4')]
    for key, identifier in groups:
        i = labels.index(identifier)
        take = inputs.valid[:, i]
        t = inputs.time_s[take, i]
        fig, ax = plt.subplots(5, 2, figsize=(12, 12), sharex=True, layout='constrained')
        series = []
        for axis, hip in enumerate(H7_ORDER[:4]):
            series.extend([(ax[axis, 0], inputs.real['hip'][take, i, axis], axis, np.rad2deg(1), f'{hip} angle (deg)'),
                           (ax[axis, 1], inputs.real['pd'][take, i, axis], 16+axis, 1., f'{hip} PD torque (Nm)')])
        series.extend([(ax[4, 0], inputs.real['hip_to_wheel'][take, i, 0], 30, 1000., 'Hip-to-wheel projection (mm)'),
                       (ax[4, 1], inputs.real['leg'][take, i, 0], 28, 1000., 'Leg length (mm)')])
        for axes, y, index, scale, title in series:
            axes.plot(t, scale*y, color='#161719', lw=1.25, label='Real')
            for name in MAIN:
                axes.plot(t, scale*traces[name][take, i, index], color=COLORS[name], lw=.85, label=name)
            if index == 28:
                axes.plot(t, 1000*inputs.real['leg'][take, i, 1], color='#161719', lw=1.25, ls='--')
                for name in MAIN:
                    axes.plot(t, 1000*traces[name][take, i, 29], color=COLORS[name], lw=.85, ls='--')
                title += ', right dashed'
            axes.set_ylabel(title)
        ax[0, 0].legend(ncol=3, loc='best', fontsize=8)
        ax[4, 0].set_xlabel('Board time since takeover (s)')
        ax[4, 1].set_xlabel('Board time since takeover (s)')
        fig.suptitle(f'Mode {mode} | {key} | {identifier}')
        fig.savefig(plot_dir / f'mode_{mode}_{key}_joints_and_loads.png', dpi=135)
        plt.close(fig)


def plot_high(inputs, traces, mode, plot_dir, spectra):
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), layout='constrained')
    raw = inputs.raw
    t = raw['feedback_s']
    m = (t >= 15) & (t < 30)
    ax[0].plot(t[m], raw['gyro'][m, 0], color='#161719', lw=1, label='Real, 200 Hz')
    for name in MAIN:
        for i in range(len(inputs.windows)):
            t = inputs.time_s[:, i]
            mask = (t >= 15.) & (t < 30.) & inputs.valid[:, i]
            if mask.any():
                ax[0].plot(t[mask], traces[name][mask, i, 33], color=COLORS[name], lw=.85)
        ax[0].plot([], [], label=name, color=COLORS[name])
    ax[0].legend(ncol=5)
    ax[0].set(xlabel='Board time (s)', ylabel='Raw gyro x (rad/s)', title='15–30 s | Each simulated window starts independently')
    for target, part in zip(ax[1:], ('fit', 'holdout'), strict=True):
        f, real, _ = spectra[('nominal', part)]
        target.semilogy(f, real, color='#161719', label='Real on matched windows')
        for name in MAIN:
            f, _, sim = spectra[(name, part)]
            target.semilogy(f, sim, lw=1., color=COLORS[name], label=name)
        target.axvspan(8, 14, color='#2b3a67', alpha=.1)
        target.set(xlim=(0, 25), xlabel='Frequency (Hz)', ylabel='PSD ((rad/s)²/Hz)', title=part.capitalize())
    fig.suptitle(f'Mode {mode} | High regime raw gyro x and power spectral density')
    fig.savefig(plot_dir / f'mode_{mode}_high_roll_psd.png', dpi=145)
    plt.close(fig)


def plot_bands(high, mode, plot_dir):
    fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True, layout='constrained')
    for col, part in enumerate(('fit', 'holdout')):
        for i, name in enumerate(MAIN):
            bands = next(row['bands'] for row in high[name] if row['part'] == part)
            dx = (i-1.5)*.17
            ax[0, col].bar(np.arange(2)+dx, [entry['amplitude_ratio'] for entry in bands], width=.16,
                          color=COLORS[name], label=name)
            ax[1, col].bar(np.arange(2)+dx, [entry['phase_sim_minus_real_deg'] for entry in bands], width=.16,
                          color=COLORS[name])
        ax[0, col].axhline(1., color='#161719', lw=.8)
        ax[1, col].axhline(0., color='#161719', lw=.8)
        ax[0, col].set(title=part.capitalize(), ylabel='Amplitude ratio')
        ax[1, col].set(ylabel='Phase difference (deg)', xticks=[0, 1], xticklabels=['0.5–3 Hz', '8–14 Hz'], ylim=(-180, 180))
    ax[0, 0].legend(ncol=2)
    fig.suptitle(f'Mode {mode} | Raw gyro x band response, 15–30 s')
    fig.savefig(plot_dir / f'mode_{mode}_gyro_bands.png', dpi=145)
    plt.close(fig)


def plot_wheels(inputs, traces, labels, mode, plot_dir):
    fig, ax = plt.subplots(4, 2, figsize=(12, 9), sharex='col', layout='constrained')
    for col, identifier in enumerate(('holdout4', 'stress1')):
        i = labels.index(identifier)
        take = inputs.valid[:, i]
        t = inputs.time_s[take, i]
        for wheel in range(2):
            rate, torque = ax[2*wheel:2*wheel+2, col]
            shade = inputs.wheel_sat[take, i, wheel]
            for axes in (rate, torque):
                axes.fill_between(t, 0, 1, where=shade, step='mid', transform=axes.get_xaxis_transform(),
                                  color='#a855f7', alpha=.15, label='Real saturated')
            rate.plot(t, inputs.real['velocity'][take, i, 4+wheel], color='#161719', label='Real')
            torque.plot(t, inputs.real['pd'][take, i, 4+wheel], color='#161719')
            for name in MAIN:
                rate.plot(t, traces[name][take, i, 8+wheel], color=COLORS[name], lw=.8, label=name)
                torque.plot(t, traces[name][take, i, 20+wheel], color=COLORS[name], lw=.8)
            torque.axhline(3.9, ls=':', lw=1., color='k')
            torque.axhline(-3.9, ls=':', lw=1., color='k')
            side = ('Left', 'Right')[wheel]
            rate.set_ylabel(f'{side} speed (rad/s)')
            torque.set_ylabel(f'{side} PD torque (Nm)')
        ax[0, col].set_title(identifier)
        ax[3, col].set_xlabel('Board time (s)')
    ax[0, 0].legend(ncol=3, fontsize=8)
    fig.suptitle(f'Mode {mode} | Wheels and recorded ±3.9 Nm saturation')
    fig.savefig(plot_dir / f'mode_{mode}_wheels.png', dpi=140)
    plt.close(fig)


def plot_joint_bands(rows, mode, plot_dir):
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout='constrained')
    labels = (*H7_ORDER[:4], 'Hip-to-wheel')
    for col, (window, band, title) in enumerate((
        ('fit2', '0.5-3Hz', 'Height rise · 0.5–3 Hz'),
        ('holdout3', '8-14Hz', 'High holdout · 8–14 Hz'),
    )):
        for i, name in enumerate(MAIN):
            frequency = next(row['frequency'] for row in rows[name] if row['id'] == window)
            delta = (i - 1.5) * .18
            x = np.arange(len(labels)) + delta
            for axes, key in ((ax[0, col], 'amplitude_ratio'), (ax[1, col], 'phase_sim_or_feedback_minus_reference_deg')):
                y = frequency['hip'][band][key] + frequency['hip_to_wheel'][band][key]
                axes.bar(x, np.array(y, dtype=float), width=.17, color=COLORS[name], label=name)
        ax[0, col].axhline(1., color='#161719', lw=.8)
        ax[1, col].axhline(0., color='#161719', lw=.8)
        ax[0, col].set(title=title, ylabel='Amplitude ratio')
        ax[1, col].set(ylabel='Phase difference (deg)', xticks=np.arange(len(labels)), xticklabels=labels, ylim=(-180, 180))
    ax[0, 0].legend(ncol=2)
    fig.suptitle(f'Mode {mode} | Encoder and hip-to-wheel band response')
    fig.savefig(plot_dir / f'mode_{mode}_joint_bands.png', dpi=145)
    plt.close(fig)


def format_values(value, decimals=2):
    if isinstance(value, list):
        return '/'.join(format_values(x, decimals) for x in value)
    return '缺测' if value is None else f'{value:.{decimals}f}'


def report(out, runs, frozen, stage0, stage1, stage2, stage3, convergence):
    parent = stage3['p2']['parent']
    lines = ['# WALK 6838 闭环 Real-to-Sim 辨识', '',
             'Mode A 重放实录目标，仿真用自身反馈计算 PD。Mode B 只重放实录命令，由冻结策略闭环控制。'
             '窗口以板端时间切分。候选选择和灵敏度分析只使用 Fit，留出和压力窗由冻结参数复跑。', '',
             '## 接口与实录检查', '',
             f'- {stage0["package_members_sha_verified"]} 个交接成员 SHA-256 匹配。模型 SHA-256 为 `{SHA}`，前后权重张量逐值一致，Adam 调用 0 次。',
             f'- {stage0["rows"]["model"]} 帧推理最大误差 {stage0["inference_action_error"]["max_abs"]:.3g}，RMSE {stage0["inference_action_error"]["rmse"]:.3g}。实录有效 PD 重算最大误差 {stage0["pd_error_nm"]["max_abs"]:.3g} N·m。',
             f'- 8 Hz 一阶低通复算的观测最大误差 {stage0["gyro_obs_error_after_settling"]["max_abs"]:.3g}，−2° 重力投影最大误差 {stage0["gravity_error_pitch_minus2deg"]["max_abs"]:.3g}。发布和首次 PD 采用 P50 分别 {stage0["publish_p50_us"]/1000:.3f} / {stage0["first_pd_p50_us"]/1000:.3f} ms。',
             '- 控制与推理的 reset_count=26。反馈 CSV 的同名列全为 0，以板端时间对齐。排除两热步和首个无效控制帧后剩 9099 帧。', '',
             '| Fit 高度命令 m | 低动态样本 | 弹簧名义力 N 左/右 | 实测减静载模型 N·m LF/LR/RF/RR | 未平衡俯仰矩 RMS N·m |',
             '|---|---:|---|---|---:|']
    for row in stage1['static_fit_only']:
        lines.append(f'| {row["h_cmd_m"]:.3f} | {row["independent_samples"]} | '
                     f'{format_values(row.get("mean_spring_force_N"))} | {format_values(row.get("residual_mean_nm"))} | '
                     f'{format_values(row.get("remaining_pitch_moment_rmse_Nm"))} |')
    lines.extend(['', '静载用名义质量和左右轮仅承受竖向力的假设。未平衡俯仰矩和后髋残差随高度变化，'
                  '气弹簧力、机身重心和未测轮地力均能产生类似效应。低动态窗口仍有行走载荷。', '',
                  '| 髋 | 未平移 RMSE N·m | 最优纯平移 ms / RMSE N·m | 延迟＋一阶惯性 ms / ms | 增益 / 偏置 N·m |',
                  '|---|---:|---|---|---|'])
    for row in stage1['full_record_latency']['axis']:
        best = row['best_raw_lag']
        lines.append(f'| {row["hip"]} | {row["raw_lag_scan"][0]["rmse_nm"]:.2f} | {best["delay_ms"]} / {best["rmse_nm"]:.2f} | '
                     f'{row["delay_ms"]:.2f} / {row["time_constant_ms"]:.2f} | {row["gain"]:.3f} / {row["offset_nm"]:.3f} |')
    lines.extend(['', '这是下发到回传的往返响应，给前向执行延迟提供上界参考。', '',
                  '## 冻结参数', '',
                  '四髋顺序 LF/LR/RF/RR。位置偏置使用 `q_sim − q_real − bias`，PD 和策略读取同一编码器坐标。'
                  '共同延迟作用于四髋。指令分支按 5 ms PD 节拍延迟目标，力矩分支按物理步延迟限幅后的力矩。'
                  'Mode B 两分支均保留独立的 4 ms 策略输入到首次 PD 采用时序。', '',
                  '| 参数 | Nominal | P1 指令 | P1 力矩 | P2 |', '|---|---|---|---|---|'])
    for key in (*PARAMETERS_P1, 'delay_ms', 'delay_mode', *PARAMETERS_P2):
        values = [frozen[name].get(key, frozen[name]['extra'].get(key)) for name in MAIN]
        lines.append(f'| {key} | ' + ' | '.join(v if isinstance(v, str) else format_values(v, 5) for v in values) + ' |')
    lines.extend(['',
                  f'P2 固定 P1 {parent} 的参数后搜索 7 个扩展参数。Fit 损失由 P1 的 A/B '
                  f'{stage3["p2"]["parent_costs"]["A"]:.4f}/{stage3["p2"]["parent_costs"]["B"]:.4f} '
                  f'到 P2 的 {stage3["p2"]["chosen"]["costs"]["A"]:.4f}/{stage3["p2"]["chosen"]["costs"]["B"]:.4f}。'
                  f'双模式同向改善判定为 **{"通过" if stage3["p2_improves_both_modes"] else "未通过"}**。', '',
                  '## Fit、Holdout、Stress 和半步长', '',
                  '误差按可用采样数合并。每个候选单元格列出相对 Nominal 的改善窗数及退化窗数，分轴指标用斜线区分。'
                  '轮速限幅组按实录掩码计入。逐窗误差、同值、缺测和全套消融见 [stage4_validation.json](stage4_validation.json)。', ''])
    for mode in ('A', 'B'):
        rolling = [row['hip_angle_pooled_rmse_deg'] for row in stage2['results'][mode]['windows'] if row['part'] == 'holdout']
        stopped = [row['hip_angle_pooled_rmse_deg'] for row in stage2['results'][mode+'_vx0']['windows'] if row['part'] == 'holdout']
        lines.append(f'- Mode {mode} 名义初速敏感度（六个 Holdout 窗平均四髋角 RMSE）'
                     f'从滚动估计初速的 {np.mean(rolling):.2f}° 到零初速的 {np.mean(stopped):.2f}°。')
    lines.append('')
    for dt, modes in runs.items():
        for mode, result in modes.items():
            lines.extend([f'### {dt} ms · Mode {mode}', ''])
            for part, groups in result['summary'].items():
                lines.extend([f'**{part}**', '',
                              '| 指标 | Nominal | P1 指令 | P1 力矩 | P2 |', '|---|---|---|---|---|'])
                for key in METRICS:
                    base = groups['nominal']['metrics'][key]['pooled']
                    cells = [format_values(base)]
                    for name in MAIN[1:]:
                        record = groups[name]['metrics'][key]
                        c = record['window_counts']
                        counts = '/'.join(f'{a}优{b}退' for a, b in zip(c['better'], c['worse']))
                        cells.append(f'{format_values(record["pooled"])} ({counts})')
                    lines.append(f'| {METRICS[key]} | ' + ' | '.join(cells) + ' |')
                lines.append('| 硬惩罚窗数 | ' + ' | '.join(str(len(groups[name]['key_safety_failure_windows'])) for name in MAIN) + ' |')
                lines.append('')
    for mode in ('A', 'B'):
        order = convergence[mode]['holdout']
        lines.append(f'Mode {mode} 的 Holdout 四髋角 RMSE 在 1 ms 从低到高为 {" → ".join(order["1.0"])}，'
                     f'0.5 ms 为 {" → ".join(order["0.5"])}。')
    lines.extend(['', '## 分频段与 10 Hz 滚转', '',
                  '摆幅比为仿真除以实录，越接近 1 越吻合。相位差为仿真相对实录的相角。相干性低时相角仅供诊断。'
                  '高位对照按独立窗计算功率谱。复现判据为同一高位窗内峰频差 ≤1 Hz、原始 GX 摆幅比 0.5–2 且对应片段未发散。', '',
                  '| 积分 ms | 模式 | 组别 | 候选 | 0.5–3 Hz 比 / 相位° | 8–14 Hz 比 / 相位° | 主峰 Hz 实/仿 | 匹配窗 |',
                  '|---|---|---|---|---|---|---|---|'])
    for dt, modes in runs.items():
        for mode, result in modes.items():
            for name in MAIN:
                for high in result['high_gyro'][name]:
                    if high['part'] != 'holdout':
                        continue
                    lo, hi = high['bands']
                    n = sum(row['passed'] for row in high['windows'])
                    lines.append(f'| {dt} | {mode} | {high["part"]} | {name} | '
                                 f'{lo["amplitude_ratio"]:.2f} / {lo["phase_sim_minus_real_deg"]:.1f} | '
                                 f'{hi["amplitude_ratio"]:.2f} / {hi["phase_sim_minus_real_deg"]:.1f} | '
                                 f'{hi["peak_real_hz"]:.1f} / {hi["peak_sim_hz"]:.1f} | {n}/{len(high["windows"])} |')
    lines.extend(['', '真实指令中的周期成分可通过 Mode A 传递，Mode B 的复现才跟自主闭环有关。'
                  '高位窗部分起点已存在振荡，即使匹配也只能证明后续响应相符。关节摆幅、相位和相干性按窗和频段保存在 JSON。', '',
                  '## 局部可辨识性与补录', '',
                  '信息矩阵用 Fit 残差有限差分近似，衡量参数微调对可观测信号的影响。'
                  '局部响应和两种子重复性只能说明当前模型附近的约束。接触状态切换及缺少外力测量限制了物理归因。', ''])
    for name, data in [('P1 指令', stage3['p1']['command']), ('P1 力矩', stage3['p1']['torque']), ('P2', stage3['p2'])]:
        audit = data['local_sensitivity']
        strong = [p['parameter'] for p in audit['parameters'] if p['classification'] == 'locally sensitive with consistent seeds']
        weak = [p['parameter'] for p in audit['parameters'] if p['classification'] != 'locally sensitive with consistent seeds']
        lines.append(f'- **{name}** 近似秩 {audit["numerical_rank_relative_1e3"]}/{audit["dimension"]}。'
                     f'局部敏感且种子接近项为 {"、".join(strong) if strong else "无"}。'
                     f'弱约束、共线、临界失败或离散时序项为 {"、".join(weak) if weak else "无"}。')
    lines.extend(['', '本数据为轮触地的自由机身行走，缺独立地速、世界位置、接触力、驱动电压/电流及逐电机 CAN 接收时间戳。'
                  '初始前向速度取轮速滚动估计，初始机高由轮底几何推算，地面采用 μ=0.8 的平地。'
                  '参数属于这组模型假设下的等效值。闭环回放不构成统一运动验收或真机验证。', '',
                  '优先按 [PACE 关节采集接口](../../../docs/interfaces/20261108-pace-joint-capture.md) 补录固定机身、双腿悬空同 PD 扫频。'
                  '按该接口先完成守卫预检，再独立录制拟合和验证序列。保持每次真机与仿真 PD 相同，记录控制周期、目标、实际请求、反馈角/速/矩和反馈时间戳。'
                  '另在有已知支撑载荷的夹具上静置保持四个高度，记录实际滑杆长度、腿长和左右支撑力，有条件可单独测左右弹簧力–位移。'
                  '用新扫频段的摆幅/相位与两种子跨段一致性判断辨识有效，用多高度保持的残差是否收敛判断弹簧与静载分解。', '',
                  '### 复跑', '',
                  '```bash',
                  *[f'mjlab_training/.venv/bin/python -m scripts.agent.real2sim.id_walk6838_pace_{stage}' for stage in
                    ('0_prepare', '1_precheck', '2_baseline', '3_fit', '4_validate')],
                  '```', '',
                  '第 0 阶段支持 `--zip`，各阶段支持 `--output`。图见 [plots/](plots/)。'])
    (out / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    out = parser(__doc__).parse_args().output
    stage0, stage1, stage2, stage3 = [read_json(out / name) for name in
        ('stage0_audit.json', 'stage1_precheck.json', 'stage2_baseline.json', 'stage3_fit.json')]
    assert stage3['weight_tensors_unchanged'] and stage3['adam_step_calls'] == 0
    frozen_file = out / 'candidates_frozen.json'
    frozen_sha = sha(frozen_file.read_bytes())
    frozen = read_json(frozen_file)
    assert frozen['p1_sha256'] == stage3['p1_frozen_sha256'] == sha((out / 'p1_frozen.json').read_bytes())
    assert frozen['P2'] == stage3['p2']['chosen']['parameters']
    assert frozen['nominal'] == stage2['baseline_parameters']
    assert sha(MODEL_XML.read_bytes()) == stage2['xml_sha256']
    assert record('mechanical') == stage2['wheel_profile']
    source = read_json(RUN / 'source_sha256.json')
    checked = [MODEL_XML.relative_to(ROOT).as_posix(),
               MODEL_XML.with_name('wheel_mechanical.json').relative_to(ROOT).as_posix()]
    checked += [f'mjlab_training/src/ct_mjlab/envs/chuanliantui/{name}'
                for name in ('model.py', 'gas_spring.py', 'huananhu_action.py')]
    assert all(sha((ROOT / path).read_bytes()) == source[path] for path in checked)
    for mode in ('command', 'torque'):
        assert frozen[f'P1_{mode}'] == stage3['p1'][mode]['chosen']['parameters']
    split = read_json(out / 'window_split.json')['windows']
    assert split == window_split()
    settings = candidate_set(frozen, stage3['p2']['parent'])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    policy, control, before = load_frozen('cuda:0')
    plot_dir = out / 'plots'
    plot_dir.mkdir(exist_ok=True)
    runs = {}
    with patch('torch.optim.Adam.step', side_effect=AssertionError('Frozen policy')) as guard:
        for dt in (.001, .0005):
            label = f'{1000*dt:.1f}'
            inputs = Windows(out, [w for w in split if dt == .001 or w['part'] != 'stress'])
            replay = Replay(inputs, len(settings), dt, policy, control)
            labels = [w['id'] for w in inputs.windows]
            runs[label], traces = {}, {}
            for mode in ('A', 'B'):
                trace, rejected, audit = replay.simulate(list(settings.values()), mode)
                candidate_trace = {name: trace[:, i] for i, name in enumerate(settings)}
                per_window = {name: summarize(inputs, trace[:, i], rejected[i]) for i, name in enumerate(settings)}
                aggregate = {}
                for part in sorted({w['part'] for w in inputs.windows}):
                    reference = [row for row in per_window['nominal'] if row['part'] == part]
                    aggregate[part] = {
                        name: compared([row for row in rows if row['part'] == part], reference)
                        for name, rows in per_window.items()}
                high, spectra = high_diagnostics(inputs, candidate_trace)
                if dt == .001:
                    plot_reference(inputs, candidate_trace, labels, mode, plot_dir)
                    plot_high(inputs, candidate_trace, mode, plot_dir, spectra)
                    plot_bands(high, mode, plot_dir)
                    plot_joint_bands(per_window, mode, plot_dir)
                    plot_wheels(inputs, candidate_trace, labels, mode, plot_dir)
                runs[label][mode] = dict(invariants=audit, summary=aggregate, windows=per_window, high_gyro=high)
                traces.update({f'{mode}_{name}': t for name, t in candidate_trace.items()})
                print(f'{label} ms {mode} validation complete ({audit["elapsed_s"]:.1f} s)', flush=True)
            pack_traces(out / f'validation_{label}ms_traces.npz', inputs, traces)
            del replay
        invariant = audit_frozen(policy, before, guard)
    assert sha(frozen_file.read_bytes()) == frozen_sha and sha(MODEL.read_bytes()) == SHA
    convergence = {}
    metric_convergence = {}
    for mode in ('A', 'B'):
        convergence[mode] = {}
        metric_convergence[mode] = {}
        for part in ('fit', 'holdout'):
            order, changes = {}, {}
            for label in runs:
                m = runs[label][mode]['summary'][part]
                delta = {name: m[name]['metrics']['hip_angle_pooled_rmse_deg']['pooled_delta'] for name in MAIN}
                order[label] = sorted(MAIN, key=delta.get)
                changes[label] = delta
            convergence[mode][part] = dict(**order, ranking_same=order['1.0'] == order['0.5'],
                                           improvement_sign_same={name: bool(np.sign(changes['1.0'][name])
                                               == np.sign(changes['0.5'][name])) for name in MAIN},
                                           pooled_delta_deg=changes)
            metric_convergence[mode][part] = {}
            for name in MAIN[1:]:
                unstable_metrics = {}
                for key in METRICS:
                    delta = [comparable(runs[label][mode]['summary'][part][name]['metrics'][key]['pooled_delta'])
                             for label in ('1.0', '0.5')]
                    sign_diff = np.isfinite(delta[0]) & np.isfinite(delta[1]) & (np.sign(delta[0]) != np.sign(delta[1]))
                    if sign_diff.any():
                        unstable_metrics[key] = np.flatnonzero(sign_diff).tolist()
                metric_convergence[mode][part][name] = unstable_metrics
    write_json(out / 'stage4_validation.json', dict(
        **invariant, candidate_freeze_sha256=frozen_sha, input_sha256=sha((out / 'prepared_dataset.npz').read_bytes()),
        engine=dict(mujoco_warp=getattr(mujoco_warp, '__version__', 'bundled'), warp=warp.__version__,
                    cuda_device=torch.cuda.get_device_name(0)),
        script_sha256={path.name: sha(path.read_bytes()) for path in
                       sorted(Path(__file__).parent.glob('id_walk6838_pace_[0-4]_*.py'))},
        reference_matches_checkpoint_source={path: source[path] for path in checked},
        modes='A: measured 200Hz target with simulated PD feedback; B: commands only with frozen policy and history.',
        evaluation_step_ms=[1., .5], pd_period_ms=5., policy_period_ms=10., simulation_parameters=settings,
        timestep_convergence=convergence, half_step_error_direction_flips=metric_convergence, results=runs))
    report(out, runs, frozen, stage0, stage1, stage2, stage3, convergence)
    print(out / 'RESULTS.md', flush=True)


if __name__ == '__main__':
    main()
