"""Render the numeric SYSID-3000 diagnostics without modifying prior results."""
import numpy as np

from scripts.agent.real2sim.sysid3000_log_replay import PLANTS

LABELS={'specified_5_to_7':'指定 5–7 s','measured_max_band':'实测最强带内窗','height_210_250':'正常高度切换',
        'middle_neutral':'中位停走','dynamic_drive_turn':'动态行进／转向'}
SHORT=dict(zip(PLANTS,('13.4 kg nominal','17.10 kg refit180','17.10 kg + CoM + Stage 0'),strict=True))


def fmt(x,n=3):
    return '—' if x is None else f'{x:.{n}f}'


def pair(xs,n=2):
    return '／'.join(fmt(x,n) for x in xs)


def frf(row):
    return f"{row['gain']:.3f} ∠{row['phase_deg']:+.1f}°"


def report(out,d):
    p=d['proof']; scan=d['window_scan']; rp=d['replay']; C=d['mechanical']
    strongest=scan['strongest_two_seconds_from_active_start_s']
    band=scan['rms_rad_s']
    a=rp['specified_5_to_7'][PLANTS[2]]
    b=rp['measured_max_band'][PLANTS[2]]
    st=rp['middle_neutral'][PLANTS[2]]
    realband=a['measured_gyro']['band_rms_rad_s']
    simband=a['simulation_gyro']['band_rms_rad_s']
    realhz=a['measured_gyro']['peak_8_13_hz']
    simhz=a['simulation_gyro']['peak_8_13_hz']
    multiple=realband/max(simband,1e-15)
    lines=['# SYSID-3000 真机实录闭环诊断','',
        f"最新刚体底座未复现真机横滚振荡。有效 RL {p['span_s']:.6f} s，指定 5.00–7.00 s 的 8–13 Hz 横滚 RMS 为实机 **{realband:.4f}**、仿真 **{simband:.4f} rad/s**，实测／仿真为 **{multiple:.2f}×**。",
        f"按 H7 的有效 RL 起点计时，扫描得到最强 2 秒窗实际从 **{strongest:.3f} s** 开始，实机 RMS **{band:.3f} rad/s**、带内主峰 **{scan['peak_hz']:.2f} Hz**。报告同时保留指定窗与更强窗。",
        '',
        '## A. 部署复算与策略频响','',
        f"ZIP SHA-256 `{p['zip_sha256']}`。CRC 和 {p['manifest_entries']} 个清单成员长度核对通过。模型 `{p['model_tag']}`，PT `{p['checkpoint_sha256']}`，ONNX `{p['onnx_sha256']}`。",
        '',
        '| 7396 帧逐帧比对 | 最大绝对误差 | 平均绝对误差 | NaN／Inf | >1e-4 动作元素数 |',
        '|---|---:|---:|---:|---:|']
    for key,label in (('onnx_vs_field','ONNX CPU FP32 对实录'),('torch_vs_field','PyTorch FP32 对实录'),('torch_vs_onnx','PyTorch 对 ONNX')):
        q=d['inference'][key]
        lines.append(f"| {label} | {q['max_abs_error']:.4e} | {q['mean_abs_error']:.4e} | {q['nonfinite_values']} | {q['count_abs_error_above_1e_4']} |")
    lines+=['',f"H7 独立重算原始陀螺 X/Y/Z、重力投影、四髋角及关节速度。陀螺最大误差 {max(p['h7_gyro_max_abs_error_rad_s']):.2e} rad/s，重力 {p['h7_gravity_max_abs_error']:.2e}，髋角去常数中心后的最大残差 {max(p['h7_joint_center_max_residual_rad']):.2e} rad，速度归一化最大残差 {max(p['h7_velocity_normalized_max_abs_error']):.2e}。历史移位、最后帧和前动作的最大误差依次为 {p['history_shift_max_abs_error']:.2e}、{p['history_last_frame_max_abs_error']:.2e}、{p['previous_action_max_abs_error']:.2e}。",
        f"陀螺样本至请求时钟差中位数 {p['gyro_cache_age_us'][1]/1000:.3f} ms。髋目标公式逐拍拟合 RMS {p['hip_target_fit_best_rms_rad']:.2e} rad，可同样匹配的额外对齐量 {p['hip_target_extra_delay_equivalent_ms']} ms。对于这批记录，可排除已记录张量的明显拼接、缩放和推理错位。绝对 IMU 标定及实际接地、摩擦仍需独立测量。",
        f"PD 遥测中的观测字段为缓存值。按同序号的首条 PD 行硬拼，最大差 {p['pd_observation_same_header_id_max_abs_error']:.2f}。对齐到缓存更新的 +{p['pd_observation_cache_paired_offset_rows']} 条 PD 行后，能配对的 {p['pd_observation_cache_match_rows']} 帧 25 个字段最大差为 {p['pd_observation_cache_max_abs_error']:.2e}。尾帧缺少后继 PD 行，已包含在 7396 帧推理和独立原始传感量核对中。",
        '',
        '频响采用相同实录状态锚点。对当前 gyro X 与 history 中五个等时帧加幅值 0.02 rad/s 的正负正弦，输入归一化系数 0.25，冻结关节反馈、其它观察和前动作。前／后差动为模型坐标下 LF+RF／LR+RR。固定关节状态时 PD 力矩增量为动作增量的 10 倍，量纲 N·m。表中为 24 锚点的复平均，其余频点和分位数见 JSON。',
        '',
        '| 指定窗模型 | 频率 Hz | 前髋动作增益 ∠相位 | 后髋动作增益 ∠相位 | 前／后等效 PD 增益 N·m/(rad/s) |',
        '|---|---:|---:|---:|---:|']
    f=np.asarray(d['policy_frequency_hz'])
    for name in ('SYSID-3000','Walk-4000','A0-3000'):
        q=d['policy_frf'][name]['specified_5_to_7']
        for hz in (9.,9.9,10.,11.):
            i=int(np.argmin(abs(f-hz)))
            ga=q['action_gain'][i]; ph=q['phase_deg'][i]
            lines.append(f"| {name} | {f[i]:.1f} | {ga[0]:.3f} ∠{ph[0]:+.1f}° | {ga[1]:.3f} ∠{ph[1]:+.1f}° | {pair(q['frozen_position_pd_nm_gain'][i])} |")
    sel=(f>=9.)&(f<=11.)
    for name in LABELS.keys():
        new=np.asarray(d['policy_frf']['SYSID-3000'][name]['action_gain'])[sel]
        old=np.asarray(d['policy_frf']['Walk-4000'][name]['action_gain'])[sel]
        ratio=(np.mean(new,axis=0)/np.mean(old,axis=0))
        lines+= [f"{LABELS[name]} 9–11 Hz 频点平均增益相对 Walk-4000，前／后分支为 {pair(ratio,3)} 倍，对应 {pair(20*np.log10(ratio),2)} dB。"]
    lines+=['', '## B. 同窗闭环 GPU 回放','',
         '按实录观测历史与归一化遥控指令初始化后闭环推进，1／5／10 ms。位姿由实录关节角、IMU 与闭链重建，水平速度初值用轮速估计。两个实车质量组保留历史口径的 15 ms 轮动作 FIFO 和 2.713 ms 轮端请求延迟，观测按本段可测缓存年龄取 4 ms。最新组髋绕过前置 FIFO，使用冻结的 Stage 0 前／后滞后；full 组维持旧髋 FIFO。名义组使用机械轮和名义弹簧。地面摩擦是既有仿真设定，保护绳、地面与实测接触状态未独立标定。',
         '',
         '| 窗口 | 评分区间 s | 指令 vx 范围 m/s | yaw 范围 rad/s | 策略高度指令范围 mm |',
         '|---|---|---:|---:|---:|']
    for w in d['windows']:
        lo,hi=w['score_command_min'],w['score_command_max']
        lines.append(f"| {LABELS[w['id']]} | {pair(w['score_s'],3)} | {pair([lo[0],hi[0]])} | {pair([lo[1],hi[1]])} | {pair([lo[2]*1000,hi[2]*1000],1)} |")
    lines+=['',
         '高度采用同口径髋轴到两轮轴中心在机体系向下方向的投影。表中高度误差相对策略输入的高度指令，括号内为真机均差／MAE。原始遥控腿长指令口径单列在 JSON。轮速表为全样本双轮合并 RMSE，未饱和逐轮数值也保留。',
         '',
         '| 窗口 | 底座 | 髋角 ° | 腿长 mm | 高度均差／MAE mm | 高度对实机 RMSE mm | 横滚／俯仰 ° | 轮速 rad/s | 轮速代理 RMS 真／仿 m/s |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,group in rp.items():
        for plant,q in group.items():
            sh=q['simulation_height_error_vs_actor_mm'];rh=q['measured_height_error_vs_actor_mm']
            lines.append(f"| {LABELS[key]} | {SHORT[plant]} | {q['hip_pooled_rmse_deg']:.2f} | {q['leg_pooled_rmse_mm']:.2f} | {pair([sh['mean'],sh['mae']])} ({pair([rh['mean'],rh['mae']])}) | {q['height_vs_real_rmse_mm']:.2f} | {pair(q['roll_pitch_deg'])} | {q['wheel_all_rmse_rad_s']:.2f} | {pair([q['measured_wheel_proxy_rms_m_s'],q['simulation_wheel_proxy_rms_m_s']],3)} |")
    lines+=['','最新底座的低频残差使用零相位 8 Hz 低通对误差评分，保留偏置。三组全部评分在 JSON。','',
            '| 窗口 | 髋角 ° | 腿长 mm | 高度 mm | 横滚／俯仰 ° | 双轮 rad/s |',
            '|---|---:|---:|---:|---:|---:|']
    for key,group in rp.items():
        q=group[PLANTS[2]]['lowpass_8hz_error_rms']
        lines.append(f"| {LABELS[key]} | {q['hip_deg']:.2f} | {q['leg_mm']:.2f} | {q['height_mm']:.2f} | {pair([q['roll_deg'],q['pitch_deg']])} | {q['wheel_rad_s']:.2f} |")
    lines+=['','| 窗口 | 底座 | 真机 RMS／峰频 rad/s、Hz | 仿真 RMS／峰频 rad/s、Hz |',
            '|---|---|---:|---:|']
    for key,group in rp.items():
        for plant,q in group.items():
            g=q['measured_gyro'];s=q['simulation_gyro']
            lines.append(f"| {LABELS[key]} | {SHORT[plant]} | {g['band_rms_rad_s']:.4f}／{g['peak_8_13_hz']:.2f} | {s['band_rms_rad_s']:.4f}／{s['peak_8_13_hz']:.2f} |")
    lines+=['',f"指定窗主频为真机 {realhz:.2f} Hz、仿真 {simhz:.2f} Hz。最强窗则为 {b['measured_gyro']['band_rms_rad_s']:.4f}／{b['simulation_gyro']['band_rms_rad_s']:.4f} rad/s。两秒窗 Welch 的零填充显示网格为 0.05 Hz，实际分辨率仍受窗口长度限制。",
         f"中位停车在最长前进／偏航同时回零的窗口内，按 2 s 稳定门控评分。真机轮速代理 RMS **{st['measured_wheel_proxy_rms_m_s']:.4f} m/s**，最新仿真 **{st['simulation_wheel_proxy_rms_m_s']:.4f} m/s**。交接包同一静止工况的 RMS **{p['raw_parking_windows'][-1]['settled_wheel_speed_rms_m_s']:.4f} m/s**，峰值 **{p['raw_parking_windows'][-1]['settled_wheel_speed_peak_m_s']:.4f} m/s**。当前文件未复核到 0.179 m/s 是这一稳定窗 RMS。轮速代理包含打滑影响，没有独立地速，因此这些结果不足以把残差归为纯策略行为。",
         '', '## C. 差动矩、刚体探针与条件性环路估计','',
         '前／后差动用模型坐标下两轴矩之和。实录和刚体闭环计算对应的 H1 表观频响，表中增益单位为 (rad/s)/(N·m)。刚体另做同初态的前／后独立正负多正弦力矩注入，峰频点在 8–12 Hz，按成对差分估计二输入响应，减少闭环双路相关的影响。实机目前只有闭环实录，独立机械传递函数不能单独由 H1 判定。',
         '',
         '| 窗口 | Hz | 实车前／后 H1 | 刚体前／后 H1 | 实／仿 H1 倍数 | 刚体受控探针前／后 | 实车主模相干 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for w,result in C.items():
        for row in result['rows']:
            hz=row['hz']
            if hz not in (8.,8.5,9.,9.5,9.9,10.,10.5,11.,11.5,12.): continue
            lines.append(f"| {LABELS[w]} | {hz:.1f} | {'／'.join(map(frf,row['real_pair_H1']))} | {'／'.join(map(frf,row['rigid_closed_loop_pair_H1']))} | {pair(row['real_over_rigid_pair_gain'])} | {'／'.join(map(frf,row['rigid_probe_mechanical']))} | {row['real_mode_coherence']:.2f} |")
    for w,result in C.items():
        for i,name in enumerate(('前','后')):
            credible=[r for r in result['rows'] if r['real_pair_H1'][i]['coherence']>=.5]
            if credible:
                q=max(credible,key=lambda r:r['real_pair_H1'][i]['gain'])
                lines.append(f"{LABELS[w]} {name}髋相干性至少 0.5 的最大实测表观增益在 {q['hz']:.2f} Hz，{frf(q['real_pair_H1'][i])}。")
    lines+=['',
            '取实测差动矩的主复模态，合成策略频响、PD 10 N·m／动作、Stage 0、实测缓存年龄、10 ms 保持和额外传输假设。表中相位是实际回传相位，正反馈临界为 0°。相位裕度只对已验证的开环单位增益交越定义。这里的交越及角度仅是模型估计。',
            '',
            '| 窗口 | Hz | 模型 | 回传幅值／dB | 回传相位 | 离 0° | 条件衰减至单位增益 dB |',
            '|---|---:|---|---:|---:|---:|---:|']
    for w,result in C.items():
        for row in result['rows']:
            if row['hz'] not in (9.9,10.): continue
            for name,q in row['conditional_loop_return'].items():
                z=q['return_complex']
                lines.append(f"| {LABELS[w]} | {row['hz']:.1f} | {name} | {z['gain']:.3f}／{q['return_gain_db']:+.2f} | {z['phase_deg']:+.1f}° | {q['distance_from_positive_return_phase_deg']:.1f}° | {q['needed_attenuation_db_if_uniform']:.2f} |")
    lines+=['']
    for w,result in C.items():
        ninth=next(r for r in result['rows'] if r['hz']==9.9)
        q=ninth['conditional_loop_return']['SYSID-3000']
        z=q['return_using_measured_actuator_h1']
        lines.append(f"{LABELS[w]} 9.9 Hz 的实测请求→反馈前／后髋 H1 为 {'／'.join(map(frf,ninth['measured_request_to_feedback_h1']))}。用该实测在环替代值重算，SYSID-3000 回传幅值 {z['gain']:.3f}、相位 {z['phase_deg']:+.1f}°。Stage 0 估计的传输相位范围为 {pair(q['return_phase_vs_extra_transport_deg'],1)}°，取实测对齐等效区间下界、中点和上界。")
        for name,r in result['conditional_band'].items():
            crossings=r['apparent_unity_crossings']
            text='，'.join(f"{x['hz']:.2f} Hz／{x['apparent_phase_margin_deg']:+.1f}°" for x in crossings) or '8–12 Hz 内无估计交越'
            lines.append(f"{LABELS[w]} {name} 的估计交越和条件相位裕度为 {text}。相干点最不利衰减量 {r['max_estimated_attenuation_db_in_coherent_points']:.2f} dB。")
    key=next(r for r in C['measured_max_band']['rows'] if r['hz']==9.9)
    q=key['conditional_loop_return']['SYSID-3000']
    lines+=['',f"最强窗的 9.9 Hz 估计幅值距离单位增益仍有 **{-q['return_gain_db']:.2f} dB**。这个固定其它观测、只沿陀螺通道的线性模型解释不了现场振荡。缺少真实开环单位增益交越和多输入独立激励，无法给出保证消除自激的衰减 dB 或实际相位裕度。观测历史、腿位反馈、轮地和保护绳接触等耦合仍可能贡献闭环增益。"]
    old=d['unpaired_old4000_full_main_window']
    if old:
        old_rms=old['power_8_13']**.5
        lines+=['',f"旧 Walk-4000 无低通历史主窗带内 RMS 为 {old_rms:.3f} rad/s。新日志指定窗和最强窗分别为其 {realband/old_rms:.1%} 和 {band/old_rms:.1%}。录制条件与选窗不匹配，35–50% 的因果改善量无法由此确认。"]
    lines+=['','优先在同一腿长、同初态、零前进／偏航指令下，用前后髋独立小扰动测真机开环频响。要求同时复现幅相与 0.05 m/s 停车判据，再据独立交越设计 8–12 Hz 衰减。当前条件性 dB 估计只适合作为离线消融起点。',
            '', '[逐窗原始 GPU 轨迹](gpu-replay-traces.npz) · [全部机器可读结果](metrics.json)',
            '', '诊断期间业务源码、磁盘 XML、训练权重和部署资产保持原状，优化器更新为 0。 [Git 状态](git-status-short.txt)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
