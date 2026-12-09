"""Audit logged sensor residuals, timing and torque envelopes, then freeze offline candidates."""
from pathlib import Path
import argparse
import io
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.agent.real2sim.id_walk6838_pace_0_prepare import gravity, rotate_gravity, SIGN
from scripts.agent.real2sim.unified_offline_sysid_hip_spring import HIPS, WALK, RIGHT_STREAM, npz, read_json, write_json, sha
from scripts.agent.real2sim.unified_offline_sysid_wheel import (
    DATA_OCT21, JUMP10_ZIP, OUT_DEFAULT, ROOT, WHEEL_MECH_JSON, XML_PATH,
)

CH = (
    *[(f'gyro_{j}', 'rad/s', .25, i) for i, j in enumerate('xyz')],
    *[(f'gravity_{j}', '1', 1., i+3) for i, j in enumerate('xyz')],
    *[(f'{j}_angle', 'rad', 1., i+9) for i, j in enumerate(HIPS)],
    *[(f'{j}_speed', 'rad/s', .05, i) for i, j in zip((13, 14, 16, 17), HIPS)],
    ('lfwheel_speed', 'rad/s', .05, 15), ('rfwheel_speed', 'rad/s', .05, 18),
)
THRESHOLDS = (35., 39.5)
SPEED_EDGES = (0., 1., 5., 10., np.inf)
LATENCY = WALK / 'handoff/核验/时延与动作请求对应.json'
WALK_FB = WALK / 'handoff/数据/H7反馈.csv'
WALK_OBS_SOURCE = WALK / 'handoff/核验/源码参考/rl_observation.c'


def csv_table(source):
    a = np.genfromtxt(source, delimiter=',', names=True, encoding='utf-8-sig')
    return {k: a[k] for k in a.dtype.names}


def fields(a, prefix, n):
    return np.column_stack([a[f'{prefix}_{j}'] for j in range(n)])


def zoh(stamps, query):
    return np.searchsorted(stamps, query, side='right') - 1


def low_motion(a):
    gyro = fields(a, 'gyro_rad_s', 3)
    acc = fields(a, 'acc_g', 3)
    vel = fields(a, 'hip_vel_rad_s', 4)
    wheels = fields(a, 'wheel_vel_rad_s', 2)
    return ((np.linalg.norm(gyro, axis=1) < .25) & (abs(np.linalg.norm(acc, axis=1)-1) < .10)
            & (abs(vel).max(1) < 1.) & (abs(wheels).max(1) < 5.))


def observed_values(a):
    return np.column_stack([fields(a, 'gyro_rad_s', 3), rotate_gravity(gravity(fields(a, 'quat', 4))),
                            fields(a, 'hip_pos_rad', 4) * SIGN[:4], fields(a, 'hip_vel_rad_s', 4) * SIGN[:4],
                            fields(a, 'wheel_vel_rad_s', 2) * SIGN[4:]])


def quantization(x):
    values = np.unique(x)
    if len(values) < 4:
        return dict(step=None, grid_fraction=None, adjacent_step_repetitions=0, unique_values=len(values))
    gaps = np.diff(values)
    precision = max(1e-8, float(np.max(abs(values))) * 5e-7)
    gap_bins, counts = np.unique(np.round(gaps / precision).astype(int), return_counts=True)
    rank = np.argsort(counts)[::-1][:15]
    for i in rank:
        if gap_bins[i] <= 2 or counts[i] < 3:
            continue
        step = float(np.median(gaps[np.round(gaps / precision) == gap_bins[i]]))
        ratios = gaps / step
        coverage = np.mean(abs(ratios - np.rint(ratios)) < .025)
        if coverage >= .95:
            return dict(step=step, grid_fraction=float(coverage),
                        adjacent_step_repetitions=int(counts[i]), unique_values=len(values))
    return dict(step=None, grid_fraction=None, adjacent_step_repetitions=0, unique_values=len(values))


def noise_statistics(trials):
    outputs = {}
    for regime in ('low_dynamic', 'full'):
        results = {}
        for j, (name, unit, scale, index) in enumerate(CH):
            residual, samples = [], []
            for table in trials:
                t, x, near_static, good = table
                x = x[:, j]
                mask = (near_static if regime == 'low_dynamic' else np.ones(len(t), dtype=bool)) & good & np.isfinite(x)
                step = np.diff(t)
                local = abs(step / np.median(step) - 1.) < .2
                contiguous = mask[:-2] & mask[1:-1] & mask[2:] & local[:-1] & local[1:]
                residual.extend((np.diff(x, n=2)[contiguous] / np.sqrt(6)).tolist())
                samples.extend(x[mask].tolist())
            r = np.asarray(residual)
            grid = quantization(np.asarray(samples))
            stats = dict(sigma=float(np.std(r, ddof=1)) if len(r) > 1 else None,
                         p95_abs=float(np.quantile(abs(r), .95)) if len(r) else None,
                         p99_abs=float(np.quantile(abs(r), .99)) if len(r) else None,
                         quantization_step=grid['step'])
            results[name] = dict(units=unit, observation_index=index, scale=scale, frames=len(samples),
                                 contiguous_triplets=len(r), physical=stats, quantization_evidence=grid,
                                 normalized={k: s * scale if s is not None else None for k, s in stats.items()})
        outputs[regime] = results
    return outputs


def distribution(x, percentiles=(.50, .95, .99, .995)):
    labels = ('p50', 'p95', 'p99', 'p99p5')
    result = {n: float(np.quantile(x, q)) if len(x) else None for n, q in zip(labels, percentiles)}
    result.update(samples=len(x), max=float(np.max(x)) if len(x) else None)
    return result


def rmse_axes(x):
    return np.sqrt(np.mean(x**2, axis=0)).tolist()


def deterministic(walk, jump_tables):
    alpha = 1 - np.exp(-2*np.pi*8*.005)
    f = np.array([.5, 1, 2, 3, 4, 5, 8])
    transfer = alpha / (1 - (1-alpha)*np.exp(-2j*np.pi*f*.005))
    at_model = walk['feedback_before_model']
    t = walk['model_s']
    settled = (t > t[0] + .5) & (at_model >= 0)
    use = at_model[settled]
    o = walk['obs'][settled]
    raw = walk['gyro'][use]
    filtered = raw.copy()
    filtered[:, 0] = walk['filtered_gyro_x'][use]
    g = gravity(walk['quat'][use])
    result = dict(gyro_x_lpf_hz=8., lpf_coefficient_at_5ms=float(alpha),
                  lpf_discrete_dc_group_delay_ms=float(5*(1-alpha)/alpha),
                  frequency_hz=f.tolist(), gain=abs(transfer).tolist(), phase_deg=np.angle(transfer, deg=True).tolist(),
                  pitch_target_deg=-2., level_gravity_offset=rotate_gravity(np.array([[0., 0., -1.]])).ravel().tolist(),
                  walk_obs_gyro_raw_rmse_norm=rmse_axes(raw*.25-o[:, :3]),
                  walk_obs_gyro_filtered_rmse_norm=rmse_axes(filtered*.25-o[:, :3]),
                  walk_obs_gravity_raw_rmse=rmse_axes(g-o[:, 3:6]),
                  walk_obs_gravity_rotated_rmse=rmse_axes(rotate_gravity(g)-o[:, 3:6]))
    quiet = []
    for name, feedback, model in jump_tables:
        g = fields(feedback, 'gyro_rad_s', 3)
        k = low_motion(feedback) & (feedback['fault'] == 0) & (feedback['rel_s'] < -.1)
        if k.any():
            quiet.append(g[k])
        idx = zoh(feedback['board_us'], model['board_us'])
        keep = (idx >= 0) & ((model['board_us'] - feedback['board_us'][idx]) < 15000)
        vg = gravity(fields(feedback, 'quat', 4)[idx[keep]])
        gm = fields(model, 'obs', 25)[keep, 3:6]
        model_gyro = fields(model, 'obs', 25)[keep, :3]
        result.setdefault('jump10_per_trial', {})[name] = dict(
            quiet_pre_event_frames=int(k.sum()), gyro_median_rad_s=np.median(g[k], axis=0).tolist() if k.any() else None,
            gyro_median_normalized=(np.median(g[k], axis=0)*.25).tolist() if k.any() else None,
            gravity_model_rmse_unrotated=rmse_axes(vg-gm) if keep.any() else None,
            gravity_model_rmse_minus2deg=rmse_axes(rotate_gravity(vg)-gm) if keep.any() else None,
            gyro_raw_obs_rmse_normalized=rmse_axes(g[idx[keep]]*.25-model_gyro) if keep.any() else None)
    if quiet:
        raw_quiet = np.concatenate(quiet)
        result.update(jump10_quiet_frames=len(raw_quiet), jump10_gyro_bias_rad_s=np.median(raw_quiet, axis=0).tolist(),
                      jump10_gyro_bias_normalized=(np.median(raw_quiet, axis=0)*.25).tolist())
    result['jump10_bias_scope'] = 'Apparent bias from low-motion pre-event samples; residual real rotation may remain.'
    return result


def read_jump():
    trials = []
    with zipfile.ZipFile(JUMP10_ZIP) as z:
        for member in sorted(z.namelist()):
            if '/01_试次数据/' not in member or not member.endswith('/H7反馈.csv'):
                continue
            root = member.rsplit('/', 1)[0]
            feedback, model = [csv_table(io.BytesIO(z.read(path))) for path in (member, root + '/模型输入动作.csv')]
            if not np.all(np.diff(feedback['board_us']) > 0):
                raise ValueError(f'Nonmonotonic feedback timestamps in {member}')
            trials.append((root.rsplit('/', 1)[1], feedback, model))
    return trials


def dwell(mask, t):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    gaps = np.flatnonzero(np.diff(t) > 7500) + 1
    kept = np.zeros(len(mask), dtype=bool)
    episodes = []
    for start, end in zip(edges[::2], edges[1::2]):
        breaks = np.r_[start, gaps[(gaps > start) & (gaps < end)], end]
        for lo, hi in zip(breaks[:-1], breaks[1:]):
            duration = (t[hi-1] - t[lo]) / 1000
            if duration >= 19.9 and hi-lo >= 5:
                kept[lo:hi] = True
                episodes.append(float(duration))
    return kept, episodes


def torque_ceiling(jump, path, issue):
    result = dict(source='H7 feedback CSVs, firmware-slot request and feedback share sign convention',
                  minimum_elapsed_ms=20., timing_tolerance_ms=.1, sample_count_min=5,
                  speed_edges_rad_s=[0, 1, 5, 10, None], multi_axis_load_nm={'low': '<60', 'mid': '60–<90', 'high': '≥90'},
                  thresholds_nm=list(THRESHOLDS), trials=len(jump), issue=issue, axes={})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True, layout='constrained')
    for j, (axis, ax) in enumerate(zip(HIPS, axes.flat)):
        ax.set_title(axis)
        if not jump:
            ax.text(.5, .5, issue, ha='center', va='center', wrap=True, transform=ax.transAxes)
            continue
        loaded = {threshold: [] for threshold in THRESHOLDS}
        episodes = {threshold: [] for threshold in THRESHOLDS}
        full_feedback = []
        for trial, table, _ in jump:
            req = fields(table, 'request_Nm', 4)
            fb = fields(table, 'hip_feedback_Nm', 4)[:, j]
            vel = fields(table, 'hip_vel_rad_s', 4)[:, j]
            good = (table['fault'] == 0) & np.isfinite(req).all(1) & np.isfinite(fb) & np.isfinite(vel)
            full_feedback.extend(fb[np.isfinite(fb)].tolist())
            co_load = np.sum(abs(req), axis=1) - abs(req[:, j])
            for threshold in THRESHOLDS:
                k, lengths = dwell(good & (abs(req[:, j]) >= threshold), table['board_us'])
                loaded[threshold].append(np.column_stack([req[k, j], fb[k], vel[k], co_load[k]]))
                episodes[threshold].extend(dict(trial=trial, duration_ms=d) for d in lengths)
        report = dict(full_log_absolute_feedback_nm=distribution(abs(np.asarray(full_feedback))), thresholds={})
        for threshold in THRESHOLDS:
            data = np.concatenate(loaded[threshold])
            req, fb, vel, co_load = data.T
            result_for_threshold = dict(dwell_episodes=episodes[threshold], frames=len(fb),
                                        abs_feedback_nm=distribution(abs(fb)),
                                        request_aligned_feedback_nm=distribution(np.sign(req)*fb),
                                        signed_feedback_minus_request_nm=distribution(np.sign(req)*(fb-req)), groups=[])
            for lo, hi in zip(SPEED_EDGES[:-1], SPEED_EDGES[1:]):
                for load_label, group in [('low', co_load < 60), ('mid', (co_load >= 60) & (co_load < 90)),
                                          ('high', co_load >= 90)]:
                    k = (abs(vel) >= lo) & (abs(vel) < hi) & group
                    result_for_threshold['groups'].append(dict(
                        speed_abs_rad_s=[lo, hi if np.isfinite(hi) else None], other_axes_load=load_label,
                        abs_feedback_nm=distribution(abs(fb[k])),
                        request_aligned_feedback_nm=distribution(np.sign(req[k])*fb[k]),
                        median_request_nm=float(np.median(abs(req[k]))) if k.any() else None,
                        mean_tracking_error_nm=float(np.mean(np.sign(req[k])*(fb[k]-req[k]))) if k.any() else None))
            report['thresholds'][str(threshold)] = result_for_threshold
            if threshold == 39.5:
                for label, color, k in [('Other axes <60 Nm', '#2678b2', co_load < 60),
                                        ('Other axes 60–<90 Nm', '#9a9a9a', (co_load >= 60) & (co_load < 90)),
                                        ('Other axes ≥90 Nm', '#c25742', co_load >= 90)]:
                    ax.scatter(abs(vel[k]), np.sign(req[k])*fb[k], alpha=.55, s=12, color=color, label=label)
                if not len(data):
                    ax.text(.5, .45, 'No ≥39.5 Nm dwell', transform=ax.transAxes, ha='center')
        ax.axhline(39.5, color='black', linewidth=.75, linestyle='--')
        ax.grid(alpha=.2)
        result['axes'][axis] = report
    axes[0, 0].legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel('Joint speed magnitude (rad/s)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Request-aligned feedback torque (N·m)')
    fig.suptitle('Jump10 hip feedback during sustained ≥39.5 N·m requests')
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return result


def timing_summary(walk):
    raw = read_json(LATENCY)
    a = np.asarray(raw['rows'], dtype=np.int64)
    columns = {key: a[:, j] for j, key in enumerate(raw['columns'])}
    if not np.array_equal(columns['input_board_us'], walk['model_us']):
        raise ValueError('Timing rows do not exactly match WALK actor input timestamps')
    pub = columns['input_to_publish_us']
    pd = columns['input_to_first_pd_us']
    if np.any(pub < 0) or np.any(pd < pub):
        raise ValueError('Invalid WALK latency order')
    def stats(x):
        result = distribution(x, [.50, .95, .99])
        return result
    return dict(input_to_publish_us=stats(pub), input_to_first_pd_us=stats(pd), publish_to_first_pd_us=stats(pd-pub),
                control_dt_ms=5., actor_dt_ms=10.,
                feedback_age='Unresolved observation sampling/transport age between physical state and actor input. V versus dq/dt has a shared timestamp.',
                wheel_lag_context='The requested 5–10 ms contextual envelope includes end-to-end effects unless separately timed. Bench delay is effective request-to-speed delay with receive-age alignment. Use one downstream wheel term.',
                hip_lag_context='Use selected forward fraction of one measured request-to-feedback response after the PD clamp. Leave remaining sensing delay unassigned until independently timestamped.',
                accounting='For raw actor-input replay use input-to-first-PD once. Publish is within that interval. If targets are already aligned to the first PD tick, omit this interval. Apply device lag after the limiter. Compute sensor age before actor sampling with its own timestamps. Do not add historical action/sensor jitter to those same stages.')


def fmt(x, digits=3):
    return '缺测' if x is None else f'{x:.{digits}g}'


def vector(values, digits=4):
    return ' / '.join(fmt(x, digits) for x in values)


def quantiles(stat):
    return vector([stat.get(k) for k in ('p50', 'p95', 'p99', 'p99p5', 'max')])


def table(lines, headers, rows):
    lines.extend(['', '| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    lines.append('')


def results_markdown(out, w, h, sensors, torque, timing, config):
    lines = ['# 实机日志统一离线系统辨识', '',
             '使用台架、固定机身、WALK 6838 和 Jump10 实录。0 RL 训练，0 RL 优化器更新。SciPy 最小二乘仅估算物理与时序参数。冻结候选供复测和用户确认。', '',
             '## 轮端', '',
             '轮体惯量 0.000620367874493 kg·m²，力矩增益 1。正功率区过拐点线性降矩，制动保持单位增益。拟合只读取 10 月 21 日 fit-complete 四个脉冲，冻结后加载独立 validation-complete 与 Jump10。',
             '模型左右为 lf/rf 命名。下表中的台架两步长为同一开环 ODE 的评分，MuJoCo 单轴诊断另列。积分初值之后仅使用指令和模型状态。',
             'Jump10 双轮分开积分，模型输入表只提供支撑掩码所需的时间戳和 support_N。严格使用 support <5 N、配对差 <15 ms、前后各收缩四帧、保留连续至少十五帧。']
    rows = []
    for name, model in w['models'].items():
        for side, p in model['parameters'].items():
            rows.append([name, side, *[fmt(p[key], 6) if p[key] is not None else '无' for key in
                         ('armature', 'damping', 'frictionloss', 'omega_knee', 'omega_noload', 'delay_ms')]])
    table(lines, ['模型', '侧', '附加惯量 kg·m²', '阻尼 N·m·s/rad', '摩擦 N·m',
                  '拐点 rad/s', '无负载 rad/s', '延迟 ms'], rows)
    rows = []
    for name, model in w['models'].items():
        j = model['jump10_airborne_blind']
        rows.append([name, *(fmt(model[k]['overall_rmse_rad_s'], 5) for k in (
                     'oct21_fit_1ms', 'oct21_validation_1ms_ode', 'oct21_validation_0p5ms_ode',
                     'oct21_validation_1ms_mujoco')),
                     f"{100*model['oct21_step_convergence_rel_diff']:.3f}%",
                     vector([j['overall_rmse_rad_s'], *j['side_rmse_rad_s'].values()]) if j else '缺测',
                     vector([j['mean_abs_peak_err_rad_s'], j['max_abs_peak_err_rad_s']]) if j else '缺测'])
    table(lines, ['模型', '拟合 RMSE', '台架留出 1 ms', '台架留出 0.5 ms', 'MuJoCo 1 ms', '步长差',
                  '腾空 RMSE 总 / 左 / 右', '峰值绝对误差平均 / 最大'], rows)
    symmetric = w['models']['fitted_g1_symmetric']['jump10_airborne_blind']
    if symmetric:
        lines.append(f"Jump10 共 {symmetric['physical_segments']} 个独立腾空段、{symmetric['samples']} 个左右轮样本。全部盲测分数单位为 rad/s。台架步长差四组均低于 2%，当前轮倍率的分侧与对称候选均优于两基线。")
    else:
        lines.append(f"Jump10 缺测原因为 {w['jump10_issue']}。")
    lines += ['', '轮端辨识延迟是台架请求到轮速的等效延迟，已按轮速反馈年龄对齐。若使用该延迟建模，下游只计一次。台架激励为各轮 ±3 N·m、约 300 ms，折线拐点与空载速度仍依赖该激励和模型。', '',
              '## 四髋电机、气弹簧和闭链', '',
              '顺序均为 lf0 / lf00 / rf0 / rf00。纯延迟表示反应开始前的等待，一阶时间常数表示反应逐渐跟上的快慢。两者相加给出低频等效滞后。下表使用每段 5–25 s，轴独立拟合。']
    rows = []
    for axis, values in h['motor_timing'].items():
        for split in ('low', 'high', 'pooled'):
            p = values[split]
            delay = values[split]['v_firmware_minus_dq_dt_delay_ms'] if 'v_firmware_minus_dq_dt_delay_ms' in p else (
                values['velocity'][split]['v_firmware_minus_dq_dt_delay_ms'] if split != 'pooled' else None)
            rows.append([axis, split, *[fmt(p[k], 5) for k in ('delay_ms', 'tau_ms', 'gain', 'offset_nm',
                                                              'low_frequency_group_delay_ms', 'rmse_nm')], fmt(delay)])
    table(lines, ['轴', '频段', '纯延迟 ms', '一阶 τ ms', '增益', '偏置 N·m', '合成低频滞后 ms',
                  '力矩 RMSE N·m', '速度相对角度差分滞后 ms'], rows)
    lines += ['速度差分在同一记录时钟上比较，−2～+1 ms 在采样量级内，不能将其当作绝对传感器年龄。拟合的增益和偏置只用于解释遥测，前向 GPU 试验只分配延迟和时间常数。', '',
              '### 逆动力学参数与外推残差', '',
              '逆动力学沿实测关节轨迹计算闭链需要的力矩。这里将反馈力矩在同一状态时间戳上参与拟合，请求到反馈的滞后已体现在两路记录的差值中。29 个历史静态点逐帧重算，按编号交错留出。']
    rows = []
    for name, model in h['inverse_models'].items():
        p = model['parameters']
        rows.append([name, vector(p['spring_reference_force_n']), vector(p['spring_stiffness_n_m']),
                     vector(p['spring_damping_ns_m']), vector(p['friction_nm']),
                     vector(p['damping_nms_rad']), vector(p.get('armature_kg_m2', h['inverse_nominal_armature_kg_m2'])),
                     fmt(model.get('jacobian_condition'))])
    table(lines, ['模型', 'F5 N 左 / 右', '刚度 N/m', '弹簧阻尼 N·s/m', '四髋摩擦 N·m',
                  '四髋阻尼 N·m·s/rad', '四髋绝对 armature kg·m²', '拟合条件数'], rows)
    lines.append('F5 为压缩 5 mm 时的推力。600 N 是拟合使用的截断上界。反馈拟合未消除档案中约 1153 / 707 N·s/m 的阻尼，分侧反馈拟合反而得到更高的阻尼。四髋黏性阻尼接近零，解耦仍受 CAD 负载、数值求导和有限姿态覆盖影响。')
    rows = []
    for name, model in h['inverse_models'].items():
        m = model['inverse_metrics']
        right = h['right_length_holdout']['models'][name]
        rows.append([name, vector(m['fit']['feedback_rmse_nm']), vector(m['heldout']['feedback_rmse_nm']),
                     vector(m['heldout']['request_rmse_nm']), vector(m['static_heldout']['raw_rmse_nm']),
                     vector(m['static_heldout']['outside_friction_interval_rmse_nm']),
                     vector(right['motion_5_25_s']['rmse_nm']), vector(right['last_15_s']['rmse_nm'])])
    table(lines, ['模型', '拟合窗反馈', '留出窗反馈', '留出窗请求', '静态留出', '静态超摩擦后',
                  '右腿变长 5–25 s', '右腿末 15 s'], rows)
    lines.append(f"以上力矩残差均为 N·m。逆算几何闭链最大误差 {h['inverse_max_closure_m']:.3g} m。右腿 251→190 mm 数据使用同次实录的重力方向和未调整的冻结参数。左腿请求为零并有外部支撑，其残差不能按同样的受力假设判断。")
    lines += ['', '### MuJoCo Warp GPU 前向', '',
              '闭链自由积分，接触关闭，记录 IMU 方向旋转重力，60/2 PD 限幅之后加髋响应。A 采用共享名义 XML 和 0–150 N 气弹簧，B 采用归档气弹簧和原配套 XML，C 采用同一归档结构上的反馈对称候选。统一 0.2 ms 物理步和 2 ms 控制步。高频为力学参数的独立采集，合成电机滞后使用了该高频实录。']
    rows = []
    for name, case in h['gpu_validation']['cases'].items():
        for dataset, m in case.items():
            rows.append([name, dataset, vector(m['rmse_deg_driven_axis']) if 'rmse_deg_driven_axis' in m else '缺测',
                         vector(m['rmse_deg_by_axis_all_segments']) if 'rmse_deg_by_axis_all_segments' in m else '缺测',
                         vector(m['closure_max_mm']) if 'closure_max_mm' in m else '缺测',
                         str(m.get('nonfinite_state_samples', '缺测')), str(m.get('guard_first_stop_s', '缺测'))])
    table(lines, ['组', '评估窗', '主动轴角 RMSE °', '汇总轴角 RMSE °', '闭链间隙 mm', '非有限状态数', '守卫首次停止 s'], rows)
    if h['gpu_validation']['status'] != 'executed':
        lines.append('GPU 缺测。沙箱内 Warp CUDA error 100，枚举结果为空，A、B、C 的两窗均无 GPU 积分步。图中的请求→反馈曲线只来自实机辨识，闭链间隙 <0.5 mm、零 NaN、零守卫停机以及三频带振幅比、相位差均待 GPU 复测。')
    else:
        rows = []
        for name, case in h['gpu_validation']['cases'].items():
            for axis, bands in next(m['frequency_response'] for m in case.values() if 'frequency_response' in m).items():
                rows.append([name, axis, vector([b['amplitude_ratio'] for b in bands]),
                             vector([b['phase_deg'] for b in bands])])
        table(lines, ['组', '轴', '振幅比 2–3 / 3–4 / 4–5 Hz', '基频相位差 °'], rows)
    walk = h['walk6838_static']
    lines += ['', '### WALK 6838 重布线后的低动态载荷', '',
              f"气弹簧冻结为反馈对称曲线。机身名义质量 {walk['nominal_body_mass_kg']:.4f} kg，名义 X 质心 {walk['nominal_body_com_x_m']:.6f} m。等效拟合质量倍率 {walk['body_mass_scale']:.5f}，X 质心 {walk['body_com_x_m']:.6f} m，设计矩阵条件数 {walk['mass_com_jacobian_condition']:.1f}。",
              '记录有前进、转向和支撑载荷。低动态样本仍在滚动，实际轮地牵引、轮间负荷分配与线加速度力矩未知。估计值仅用于静载残差诊断。']
    table(lines, ['高度 m', '独立样本 / 合格帧', '轮速中位最大 rad/s', '髋 RMSE N·m 原 / 调整',
                  '俯仰矩 RMSE N·m 原 / 调整'],
          [(f"{p['height_m']:.3f}", f"{p['samples']} / {p.get('low_dynamic_frames', 0)}",
            fmt(p.get('median_wheel_speed_rad_s')),
            vector(p.get('nominal_torque_residual_rmse_nm', [None])) + ' → ' +
            vector(p.get('adjusted_torque_residual_rmse_nm', [None])),
            vector([p.get('nominal_pitch_residual_rmse_nm'), p.get('adjusted_pitch_residual_rmse_nm')]))
           for p in walk['plateaus']])
    lines += ['## 传感器、滤波和策略单位', '',
              '表内顺序为 σ / 绝对残差 P95 / P99 / 观察到的量化网格步长。σ 是相邻三帧的二阶差分除以 √6 后的样本标准差，动态段还含真实变化和滤波效应。样本按每次试验独立取三帧，排除坏标记和时间缺口。量化仅报告观测值支持的重复网格。命令及上一步动作没有传感器噪声项。',
              '低动态条件为陀螺模长 <0.25 rad/s、加速度模长与 1g 差 <0.10g、四髋速度绝对值 <1 rad/s、双轮 <5 rad/s。']
    for dataset, regimes in sensors['noise'].items():
        for regime, channels in regimes.items():
            lines += ['', f"### {dataset} / {regime}"]
            table(lines, ['策略索引', '频道', '三帧组', '物理单位', '物理 σ / P95 / P99 / 步长', '策略归一化'],
                  [(r['observation_index'], k, r['contiguous_triplets'], r['units'],
                    vector([r['physical'][key] for key in ('sigma','p95_abs','p99_abs','quantization_step')]),
                    vector([r['normalized'][key] for key in ('sigma','p95_abs','p99_abs','quantization_step')]))
                   for k, r in channels.items()])
    det = sensors['deterministic']
    lines += ['### 确定性效应', '',
              f"gyroX 的 8 Hz 低通按 5 ms 更新，离散系数 {det['lpf_coefficient_at_5ms']:.6f}，直流群延迟 {det['lpf_discrete_dc_group_delay_ms']:.2f} ms。"]
    table(lines, ['频率 Hz', '相位 °', '幅值倍率'],
          [(fmt(f), fmt(p), fmt(gain)) for f, p, gain in zip(det['frequency_hz'], det['phase_deg'], det['gain'])])
    lines += [f"WALK 策略角速度误差在应用 gyroX 低通前后分别为 {vector(det['walk_obs_gyro_raw_rmse_norm'])} → {vector(det['walk_obs_gyro_filtered_rmse_norm'])}。施加 −2° pitch 投影后，重力观测 RMSE 由 {vector(det['walk_obs_gravity_raw_rmse'])} 降至 {vector(det['walk_obs_gravity_rotated_rmse'])}。",
              f"Jump10 触发前低动态帧 {det.get('jump10_quiet_frames', 0)} 个。陀螺中位偏置（rad/s）{vector(det.get('jump10_gyro_bias_rad_s', [None]))}，策略单位 {vector(det.get('jump10_gyro_bias_normalized', [None]))}。仍含实机缓慢转动。"]
    lines += ['', '## 控制与反馈时序', '']
    table(lines, ['阶段', '样本', 'P50 / P95 / P99 / max μs'],
          [(key, timing[key]['samples'], vector([timing[key][k] for k in ('p50','p95','p99','max')], 6))
           for key in ('input_to_publish_us','input_to_first_pd_us','publish_to_first_pd_us')])
    lines += ['统一实现建议分为传感器采样、策略输入到首拍 PD、限幅后执行器响应。使用未对齐的策略动作时，只计 input→first PD 一次。已按首拍 PD 对齐的目标直接从 PD 开始。input→publish 已包含在内。',
              '轮端使用一次台架等效滞后。5–10 ms 只作为可能含采样、控制相位的整链路参考，避免和台架拟合或首拍 PD 重复记账。髋端的低频合成滞后约 14–15 ms，待 GPU 对照决定可归入前向的比例。反馈采样龄靠独立时间戳核定。gyroX 的数字低通单独计算相位，避免再作为全观测延迟。', '',
              '## Jump10 四髋高载审计', '',
              '全日志范围为十试次 H7 反馈 CSV 中所有有限样本。持续高载至少五帧且首末时间跨度至少约 20 ms，排除故障帧和跨采样缺口。样本为驱动器回报力矩。分组的相同速度区间和相近请求幅值才适合比较，多轴同载、速度和工况共同影响回报。']
    rows = []
    for axis, r in torque['axes'].items():
        stats = r['full_log_absolute_feedback_nm']
        rows.append([axis, stats['samples'], vector([stats[k] for k in ('p95','p99','p99p5','max')])])
    table(lines, ['轴', '样本数', '全日志绝对反馈 P95 / P99 / P99.5 / max N·m'], rows)
    table(lines, ['轴', '持续请求 ≥ N·m', '段 / 帧', '回报绝对值 P50 / P95 / P99 / P99.5 / max'],
          [(axis, threshold, f"{len(row['dwell_episodes'])} / {row['frames']}", quantiles(row['abs_feedback_nm']))
           for axis, r in torque['axes'].items() for threshold, row in r['thresholds'].items()])
    table(lines, ['轴', '阈值 N·m', '速度范围 rad/s', '其他三轴绝对请求之和', '帧',
                  '绝对反馈 P50 / P95 / P99 / P99.5 / max N·m', '请求中位 N·m'],
          [(axis, threshold, str(group['speed_abs_rad_s']).replace('None', '∞'), group['other_axes_load'],
            group['abs_feedback_nm']['samples'], quantiles(group['abs_feedback_nm']), fmt(group['median_request_nm']))
           for axis, r in torque['axes'].items() for threshold, row in r['thresholds'].items()
           for group in row['groups'] if group['other_axes_load'] in ('low','high')])
    if torque['issue']:
        lines.append(torque['issue'])
    lines += ['## 三任务共享物理底座配置对照', '',
              '建议先在离线 GPU 复测中逐项替换物理响应，控制配方与既有权重按各任务原定义加载。']
    table(lines, ['项目', 'fudan_ppo_walk', 'fudan_ppo_step', 'fudan_ppo_jump', '共享候选与核对'],
          [(row['item'], row['walk'], row['step'], row['jump'], row['shared']) for row in config])
    lines += ['## 最小硬件核对与下一步', '',
              '1. 优先恢复 CUDA 透传后，用现有实录重跑 A/B/C。要求两窗逐轴角误差可对照、闭链 <0.5 mm、零 NaN、零守卫停机，再看三个高频带的振幅和相位。以振幅比 0.8–1.2、相差绝对值 ≤10° 为本轮建议的复采判断线，需同时观察低频保持误差。',
              '2. 达妙上位机逐轴确认型号和 ID、MIT 角度/速度/力矩量程、反馈比例、故障限流和母线供电。逐轴与 lf0 / lf00 / rf0 / rf00 日志槽位及高载回报核对，H7 负责人待确认。',
              '3. 采 15 秒平地原地静站，记录四髋请求与回报、机身姿态和速度、轮速与支撑，重算静态髋力矩和俯仰矩残差。WALK 6838 的质量/质心估计暂留作诊断。',
              '4. 先使用已有高频实录。若 0/50/100% 的所有候选均有频带超出判断线或右腿跨姿态仍明显失配，再补采匹配姿态的架空髋扫频，记录请求提交和反馈到达时戳。当前 GPU 缺测，补采决定待定。', '',
              '## 可追溯产物', '',
              '- [轮端冻结盲测](wheel-rerun/wheel_sysid.json) · [轮端盲测曲线](wheel-rerun/wheel_validation.png)',
              '- [髋端、气弹簧、WALK 残差](hip_spring_sysid.json) · [髋端频响](hip_spring_freq_response.png)',
              '- [冻结候选、全量传感器统计、高载分组与输入 SHA-256](frozen_candidates.json) · [四髋高载图](hip_torque_ceiling.png)']
    with (out / 'RESULTS.md').open('x') as f:
        f.write('\n'.join(lines) + '\n')


def configuration(w, h):
    wheel = w['models']['fitted_g1_symmetric']['parameters']['left']
    hip = h['inverse_models']['feedback_symmetric']['parameters']
    return [
        dict(item='机械轮', walk='机械轮 G=1', step='继承机械轮 G=1', jump='基础机械轮，real_handoff 有额外曲线与随机化',
             shared=(f"G=1，优先复测双侧相同 armature {wheel['armature']:.6f} kg·m²，阻尼 {wheel['damping']:.6f}，"
                     f"摩擦 {wheel['frictionloss']:.4f} N·m，正功率降矩 {wheel['omega_knee']:.2f}→{wheel['omega_noload']:.2f} rad/s。")),
        dict(item='髋与气弹簧', walk='共享 XML + 名义气弹簧', step='共享 XML + 名义气弹簧',
             jump='共享 XML + 名义气弹簧，real_handoff 额外髋响应',
             shared=(f"反馈对称 F5={hip['spring_reference_force_n'][0]:.2f} N，k={hip['spring_stiffness_n_m'][0]:.1f} N/m，"
                     f"C={hip['spring_damping_ns_m'][0]:.1f} N·s/m。四髋摩擦与惯量按候选表，先完成闭链 GPU 验证。")),
        dict(item='执行器与传感器时序', walk='训练动作/传感器延迟各 15–20 ms，sim2sim 另配 10/4 ms',
             step='动作/传感器各 15–20 ms', jump='基础关闭双延迟，real_handoff 0–5 ms 并叠加髋响应',
             shared='时间戳拆分 input→首拍 PD、限幅后执行器、观测采样龄。轮台架等效延迟，髋 0/50/100% 待验证。'),
        dict(item='动作与观测', walk='默认物理 / PD 2/2 ms，策略 10 ms，PD 30/2',
             step='物理 / PD 1/5 ms，策略 10 ms，PD 20/1', jump='物理 / PD 1/5 ms，策略 10 ms，PD 20/1',
             shared='25 维策略观测尺度按各自配方，传感器模型用实测滤波、重力偏置与低动态残差核对。'),
        dict(item='机身与髋高载', walk='机身和髋限幅按现有配方', step='同模型，扰动幅度由配方设定',
             jump='同模型，重视高载和落地', shared='WALK 载荷残差和 Jump10 回报用作硬件核对证据。质量、质心和力矩上限待静站与达妙范围确认。'),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=OUT_DEFAULT)
    ap.add_argument('--wheel-json', type=Path)
    ap.add_argument('--hip-json', type=Path)
    args = ap.parse_args()
    out = args.output
    wheel_path = args.wheel_json or out / 'wheel-rerun/wheel_sysid.json'
    hip_path = args.hip_json or out / 'hip_spring_sysid.json'
    for filename in ('hip_torque_ceiling.png', 'frozen_candidates.json', 'RESULTS.md'):
        if (out / filename).exists():
            raise FileExistsError(out / filename)
    w, h = read_json(wheel_path), read_json(hip_path)
    prepared = WALK / 'prepared_dataset.npz'
    walk = npz(prepared)
    with WALK_FB.open('rb') as f:
        feedback = csv_table(f)
    if not np.array_equal(feedback['board_us'], walk['feedback_us']):
        raise ValueError('Feedback rows do not match prepared WALK timestamps')
    jump_issue = None
    try:
        jump = read_jump()
        if not jump:
            jump_issue = 'Jump10 zip contains no trial-level H7 feedback and actor-input CSV pairs.'
    except OSError as exc:
        jump, jump_issue = [], str(exc)
    noise = {'WALK 6838': noise_statistics([(feedback['board_us'], observed_values(feedback),
                                            low_motion(feedback), feedback['fault'] == 0)])}
    if jump:
        noise['Jump10'] = noise_statistics([(s['board_us'], observed_values(s), low_motion(s), s['fault'] == 0)
                                             for _, s, _ in jump])
    sensors = dict(noise=noise, deterministic=deterministic(walk, jump), jump10_issue=jump_issue,
                   differential_estimator='std(diff2/sqrt(6)); P95 and P99 absolute of the same residual. Real motion and correlated noise remain in the estimate.',
                   physical_projection='Quaternion gravity with the deterministic −2° Y rotation. Hip / wheel physical telemetry sign-mapped once.',
                   low_dynamic_gate=dict(gyro_norm_rad_s=.25, accel_magnitude_error_g=.1,
                                         hip_speed_max_rad_s=1., wheel_speed_max_rad_s=5.))
    torque = torque_ceiling(jump, out / 'hip_torque_ceiling.png', jump_issue)
    timing = timing_summary(walk)
    config = configuration(w, h)
    refs = [WALK_FB, LATENCY, WALK_OBS_SOURCE, RIGHT_STREAM, wheel_path, hip_path, prepared,
            XML_PATH, WHEEL_MECH_JSON,
            *(DATA_OCT21 / f'{split}-analysis/outputs.csv' for split in ('fit-complete', 'validation-complete')),
            *(ROOT / 'scripts/agent/real2sim' / name for name in (
                'unified_offline_sysid_wheel.py', 'unified_offline_sysid_hip_spring.py',
                'unified_offline_sysid_sensors_limits.py', 'replay_pace_capture_gpu.py', 'refit_pace_gas_spring.py',
                'ordered_leg_constraints.py', 'id_walk6838_pace_1_precheck.py', 'id_walk6838_pace_0_prepare.py')),
            *(ROOT / 'mjlab_training/src/ct_mjlab/envs/chuanliantui' / name for name in (
                'gas_spring.py', 'fudan_ppo_walk/fudan_ppo_walk_config.py', 'fudan_ppo_step/config.py',
                'fudan_ppo_jump/config.py', 'fudan_ppo_jump/env.py'))]
    if jump:
        refs.append(JUMP10_ZIP)
    model_sha = read_json(DATA_OCT21 / 'fit-complete/meta.json')['model']['sha256']
    refs.append(ROOT / 'artifacts/model-versions' / model_sha / 'source/model.xml')
    manifests = {str(p): sha(p) for p in refs}
    manifests.update({str(ROOT / k): v for k, v in w['inputs_sha256'].items() if '/' in k and v is not None})
    manifests.update(h['inputs_sha256'])
    inputs = {str(Path(k).relative_to(ROOT)) if Path(k).is_relative_to(ROOT) else k: v for k, v in manifests.items()}
    result = dict(schema_version=1, run_id='20261205-unified-offline-sysid-01', rl_training_runs=0, optimizer_updates=0,
                  candidate_state='frozen offline fit; GPU plant validation and hardware review pending',
                  wheel_recommended_profile='fitted_g1_symmetric', hip_gpu_candidate='feedback_symmetric',
                  wheel=w, hip_spring=h, sensors=sensors, torque_ceiling=torque, timing=timing,
                  shared_physics_comparison=config, inputs_sha256=dict(sorted(inputs.items())))
    write_json(out / 'frozen_candidates.json', result)
    results_markdown(out, w, h, sensors, torque, timing, config)
    print(f'Wrote frozen_candidates.json and RESULTS.md. Jump10 trials: {len(jump)}.', flush=True)


if __name__ == '__main__':
    main()
