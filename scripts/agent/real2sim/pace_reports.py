"""real2sim / pace reports. Run with python -m scripts.agent real2sim <action>."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def fit_pace_precheck_load():
    """Fit local conservative load and dissipative resistance from PACE prechecks; no stepping."""

    import mujoco
    import numpy as np
    from scipy.optimize import lsq_linear
    from scipy.signal import savgol_filter

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    import real2sim_huananhu as mirror
    from ct_mjlab.envs.chuanliantui.gas_spring import gas_spring_force

    parser = argparse.ArgumentParser(fit_pace_precheck_load.__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--paired', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reference = json.loads((args.reference / 'report.json').read_text())
    for path, digest in reference['source_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Nominal reference source changed')
    config = next(Path(p) for p in reference['source_sha256'] if p.endswith('machine_config.c'))
    if hashlib.sha256((args.paired / 'paired-inputs.npz').read_bytes()).hexdigest() != reference['paired_npz_sha256']:
        raise ValueError('Paired data identity mismatch')
    pose = mirror.MirrorPose(args.reference / 'model.xml', config)
    model, data = pose.model, pose.data
    model.geom_contype[:] = model.geom_conaffinity[:] = 0
    mq = np.array([model.joint(name).qposadr[0] for name in mirror.MOTORS[:4]])
    mv = np.array([model.joint(name).dofadr[0] for name in mirror.MOTORS[:4]])
    wheels = [model.joint(name).dofadr[0] for name in mirror.MOTORS[4:]]
    passive = [i for i in range(model.nv) if i not in list(mv) + wheels]
    sq = [model.joint(s + '_spring2_joint').qposadr[0] for s in ('left', 'right')]
    sv = [model.joint(s + '_spring2_joint').dofadr[0] for s in ('left', 'right')]
    springs = [model.actuator(s + '_gas_spring_motor').id for s in ('left', 'right')]
    with np.load(args.paired / 'paired-inputs.npz') as source:
        paired = {key: source[key] for key in source.files}
    records = []
    max_closure = max_tangent_error = max_velocity_error = 0.
    for axis in range(4):
        ix = np.flatnonzero((paired['stage'] == 0) & (paired['axis'] == axis))[::5]
        if len(ix) != 3000:
            raise ValueError('Expected a complete30s segment sampled every10ms')
        q = pose.sign[:4] * (paired['q_firmware'][ix] - pose.zero)
        # 平滑只服务离线求导；GPU仍读取原始2ms目标、位置和初态。
        smooth = savgol_filter(q, 11, 3, axis=0)
        positions = []
        for angles in smooth:
            for side in (0, 1):
                if not pose._solve_leg(side, angles[2 * side:2 * side + 2]):
                    raise ValueError('Measured pose does not close')
            positions.append(data.qpos.copy())
            max_closure = max(max_closure, max(pose.residual_m))
        positions = np.asarray(positions)
        velocity = savgol_filter(positions, 11, 3, deriv=1, delta=.01, axis=0)
        acceleration = savgol_filter(positions, 11, 3, deriv=2, delta=.01, axis=0)
        drive = savgol_filter(paired['request_firmware'][ix] * pose.sign[:4], 11, 3, axis=0)
        dynamic, holding = [], []
        inertia = np.zeros(model.nv)
        for qfull, vfull, afull in zip(positions, velocity, acceleration):
            data.qpos[:] = qfull
            data.qvel[:] = vfull
            data.ctrl[:] = 0.
            data.ctrl[springs] = gas_spring_force(qfull[sq], vfull[sv])
            mujoco.mj_forward(model, data)
            mask = data.efc_type[:data.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
            jac = data.efc_J.reshape(data.nefc, model.nv)[mask]
            tangent = np.zeros((model.nv, 4))
            tangent[mv] = np.eye(4)
            tangent[passive], _, rank, _ = np.linalg.lstsq(jac[:, passive], -jac[:, mv], rcond=None)
            if rank != len(passive):
                raise ValueError('Closed-chain tangent is singular')
            max_tangent_error = max(max_tangent_error, float(abs(jac @ tangent).max()))
            max_velocity_error = max(max_velocity_error, float(abs(jac @ vfull).max()))
            mujoco.mj_mulM(model, data, inertia, afull)
            nominal = data.qfrc_bias - data.qfrc_passive - data.qfrc_actuator
            dynamic.append(tangent.T @ (inertia + nominal))
            holding.append(tangent.T @ nominal)
        records.append(dict(axis=axis, time_s=np.arange(3000) * .01, q=positions[:, mq],
                            v=velocity[:, mv], drive=drive, nominal=np.asarray(dynamic),
                            residual=drive - np.asarray(dynamic), holding=np.asarray(holding)))
        print(json.dumps({'inverse_axis': axis, 'samples': len(ix)}), flush=True)
    q = np.concatenate([r['q'] for r in records])
    v = np.concatenate([r['v'] for r in records])
    residual = np.concatenate([r['residual'] for r in records])
    times = np.tile(np.arange(3000) * .01, 4)
    # 训练与留出时段之间留1秒，远大于0.11秒平滑窗，避免求导泄漏。
    train_time = (times >= 5.5) & (times < 14.5)
    test_time = (times >= 15.5) & (times < 24.5)
    qref = np.mean(q[train_time], axis=0)
    matrix = np.zeros((len(q), 4, 18))
    for joint in range(4):
        matrix[:, joint, joint] = 1.
        matrix[:, joint, 4 + joint] = q[:, joint] - qref[joint]
        matrix[:, joint, 10 + joint] = np.sign(v[:, joint])
        matrix[:, joint, 14 + joint] = v[:, joint]
    for side in range(2):
        x, y = 2 * side, 2 * side + 1
        matrix[:, x, 8 + side] = q[:, y] - qref[y]
        matrix[:, y, 8 + side] = q[:, x] - qref[x]
    moving = abs(v) > .03
    train = train_time[:, None] & moving
    test = test_time[:, None] & moving
    weights = np.broadcast_to(1 / np.sqrt(np.maximum(train.sum(0), 1)), train.shape)
    design, target = matrix[train] * weights[train, None], residual[train] * weights[train]
    regularizer = np.zeros((6, 18))
    regularizer[:, 4:10] = .02 * np.eye(6)
    low = np.r_[np.full(4, -15.), np.full(6, -30.), np.zeros(8)]
    high = np.r_[np.full(4, 15.), np.full(6, 30.), np.full(8, 10.)]
    robust = np.ones(len(target))
    for _ in range(6):
        fit = lsq_linear(np.vstack((design * robust[:, None], regularizer)),
                         np.r_[target * robust, np.zeros(6)], bounds=(low, high), tol=1e-11, max_iter=200)
        error = matrix[train] @ fit.x - residual[train]
        scale = max(.15, 1.4826 * np.median(abs(error - np.median(error))))
        robust = np.sqrt(np.minimum(1., 2 * scale / np.maximum(abs(error), 1e-12)))
    x = fit.x
    stiffness = np.diag(x[4:8])
    stiffness[0, 1] = stiffness[1, 0] = x[8]
    stiffness[2, 3] = stiffness[3, 2] = x[9]
    prediction = matrix @ x
    metrics = {}
    for name, mask in (('train_moving', train), ('heldout_moving', test)):
        metrics[name] = dict(samples=mask.sum(0).tolist(),
                             nominal_rmse_nm=[float(np.sqrt(np.mean(residual[mask[:, j], j] ** 2))) for j in range(4)],
                             fitted_rmse_nm=[float(np.sqrt(np.mean((prediction - residual)[mask[:, j], j] ** 2))) for j in range(4)])
    parameters = dict(model='local_conservative_load_plus_coulomb_viscous',
                      reference_q_model_rad=qref.tolist(), bias_nm=x[:4].tolist(),
                      stiffness_nm_rad=stiffness.tolist(), friction_nm=x[10:14].tolist(),
                      damping_nms_rad=x[14:18].tolist())
    report = dict(scope='Conditional inverse-load fit from low-frequency prechecks; requires independent free GPU replay',
                  parameters=parameters, metrics=metrics, training_segment_time_s=[5.5, 14.5],
                  heldout_segment_time_s=[15.5, 24.5], smoothing_window_s=.11,
                  regularization_stiffness=.02, max_pose_closure_m=max_closure,
                  max_virtual_work_error=max_tangent_error, max_velocity_constraint_error=max_velocity_error,
                  paired_npz_sha256=reference['paired_npz_sha256'], source_sha256=reference['source_sha256'],
                  new_gpu_environment_steps=0, policy_training_updates=0,
                  limitations=['Effective local correction, not an isolated spring or motor calibration',
                               'Static friction at zero velocity is an interval; quiet samples not fitted as zero friction',
                               'Heldout time comes from the same recording, not an independent physical experiment',
                               'Mass, geometry, signs, zeros, PD and nominal spring remain fixed'])
    if max_closure >= 1e-6 or max_tangent_error >= 1e-6:
        raise ValueError('Inverse geometry checks failed')
    (args.output / 'parameters.json').write_text(json.dumps(parameters, indent=2) + '\n')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'inverse.npz', q=q, v=v, time_s=times, residual_nm=residual,
                        predicted_nm=prediction, matrix=matrix, train=train, heldout=test)
    print(json.dumps(report, indent=2), flush=True)


def pace2_020rad_report():
    """Summarize immutable PACE2 artifacts, including every scored improvement and regression."""
    from collections import Counter

    import numpy as np

    from scripts.agent.real2sim.pace2_020rad import OUT, load_json, sha, write_json
    from scripts.agent.real2sim.pace2_020rad_validate import BASE, CONFIGS, FIELDS, complex_error


    def parameter_summary(fit):
        rows={}
        for name in ('C1','C2'):
            configs=[c for c in fit['finalists'] if c['name'].startswith(name+'_')]
            keys=('armature','damping','friction')
            summary={k:np.stack([c[k] for c in configs]) for k in keys}
            for k in ('force','stiffness','damping','bias'):
                summary['spring_'+k]=np.stack([c['spring'][k] for c in configs])
            rows[name]={k:dict(min=v.min(axis=0).tolist(),max=v.max(axis=0).tolist()) for k,v in summary.items()}
        return rows


    def profile_summary(fit):
        results=[]
        data=fit['inertia_profiles']
        for c,axes in dict.fromkeys((p['candidate'],tuple(p['axes'])) for p in data):
            group=[p for p in data if p['candidate']==c and tuple(p['axes'])==axes]
            x=np.array([p['armature'] for p in group]);y=np.array([complex_error(p) for p in group])
            m=int(np.argmin(y));it=x[y<=1.05*y[m]]
            curv=None
            if 0<m<len(x)-1:
                a,b,d=x[m-1:m+2];u,v,w=y[m-1:m+2]
                curv=float(2*((w-v)/(d-b)-(v-u)/(b-a))/(d-a))
            results.append(dict(candidate=c,axes=axes,minimum_sample=float(x[m]),minimum_loss=float(y[m]),
                                within_5pct_sample_hull=[float(it.min()),float(it.max())],within_5pct_count=len(it),
                                local_curvature_per_J_squared=curv,grid_end_min=m in (0,len(x)-1),
                                time_domain_minimum_sample=min(group,key=lambda r:r['conditional_loss'])['armature']))
        return results


    def comparisons(v,out):
        md=['# 冻结逐项得失','','数值为候选减对照，负数代表误差下降。四轴顺序 LF / LR / RF / RR，腿长顺序左／右。','']
        grouped={}
        for row in v['all_deltas']:
            key=(row['candidate'],row['reference'])
            grouped.setdefault(key,[]).append(row)
        counts={}
        for (cand,base),rows in grouped.items():
            md+=['## '+cand+' 对 '+base,'',
                 '| 样本 | 角 RMSE ° | 保持漂移误差 ° | 腿长 RMSE mm | 请求矩 RMSE N·m | 反馈矩 RMSE N·m |',
                 '|---|---|---|---|---|---|']
            for r in rows:
                vals=[' / '.join(f'{v:+.4f}' for v in r['deltas'][k]) for k in FIELDS]
                md.append('| '+' | '.join([r['trial'],*vals])+' |')
                for k in FIELDS:
                    key=f'{cand} vs {base}'
                    counter=counts.setdefault(key,{}).setdefault(k,Counter())
                    counter.update('improved' if x< -1e-6 else 'regressed' if x>1e-6 else 'equal' for x in r['deltas'][k])
            md.append('')
        md+=['## 反扫频带与缺测','',
             '| 样本与频带 Hz | 名义 | refit180 | refit180+链路 | C1 | C2 |','|---|---|---|---|---|---|']
        by={(r['name'],r['config']):r for r in v['cases']}
        for s in dict.fromkeys(r['name'] for r in v['cases']):
            for i,band in enumerate(by[s,BASE[0]]['bands']):
                line=[s+f" {band['freq_hz'][0]:g}–{band['freq_hz'][1]:g}"]
                for c in CONFIGS:
                    b=by[s,c]['bands'][i]
                    line.append('INSUFFICIENT_MOTION_SNR' if b['gain'] is None else f"{b['gain']:.3f} / {b['phase_deg']:+.2f}°"+(' ✓' if b['passed'] else ''))
                md.append('| '+' | '.join(line)+' |')
        (out/'validation-deltas.md').write_text('\n'.join(md)+'\n')
        return counts


    def fmt(values):
        return ' / '.join(f'{v:.5g}' for v in values)


    def main():
        p=argparse.ArgumentParser(pace2_020rad_report.__doc__);p.add_argument('--output',type=Path,default=OUT);out=p.parse_args().output
        a,b,c,f,v,g=(load_json(out/name) for name in ('stage0_audit.json','stage1_snr_delay.json','stage2_baseline.json',
                        'stage3_fit_candidates.json','stage4_validation.json','gravity_sensitivity.json'))
        assert f['frozen_sha256']==v['frozen_sha256']==sha(out/'frozen_parameters.json')
        spread=parameter_summary(f);profiles=profile_summary(f);counts=comparisons(v,out)
        write_json(out/'fit-and-validation-summary.json',dict(seed_envelopes=spread,conditional_profiles=profiles,delta_counts=counts))
        vh=v['summary']['validation_high'];vl=v['summary']['validation_low']
        high=[vh[n]['both_pass'] for n in ('C1','C2')]
        low=[vl[n]['both_pass'] for n in ('C1','C2')]
        old_rr={r['config']:r for r in v['cases'] if r['name']=='old_validation_high_RR'}
        rows=['# 旧车 PACE 2.0 0.20 rad 联合辨识', '',
              f'**建议保留 XML 的 0.03159 kg·m²，暂缓调整 Walk 的惯量、阻尼和既有摩擦 DR。** '
              f'C1／C2 独立高频反扫幅相联合通过 {high[0]}/{high[1]} 个（各 12 个），低频为 {low[0]}/{low[1]} 个（各 {vl["C1"]["scored"]} 个可评分）。'
              'C2 的 fit 损失更低，但新高频主动轴角 RMSE 与 C1 接近，且两组低频相位仍未解决。','',
              'C1 和 C2 都能形成可测的惯量曲率，方向却依赖模型结构与目标函数。左前 C1 的时域最优方向偏大，C2 的冻结方向偏小，C2 左前、左后的纯幅相损失在网格下界取最小值。'
              'C2 左前阻尼贴零、两侧弹簧速度阻力相对历史曲线接近翻倍，分项参数仍存在互相补偿。优先单独核对两侧弹簧伸缩阻力和低速换向，再用原两组反扫检验惯量方向能否在共同的弹簧模型下统一。','',
              f"旧反扫 RR 的实测扫频峰峰值为 {old_rr['C1']['measured_angle_pp_deg']:.3f}°，C1／C2 为 {old_rr['C1']['simulated_angle_pp_deg']:.3f}°／{old_rr['C2']['simulated_angle_pp_deg']:.3f}°。"
              '两候选压低了无摩擦基线的大摆，但该轴的微动仍明显过大。','',
              '## 输入与物理门槛','',
              f"交接包 SHA-256 为 `{a['archive_sha256']}`，{a['members_verified']} 个成员校验一致。共 {a['frames']:,} 拍，v5 低频与 v6 高频按组和主动轴独立起算，不拼接时钟。关节矩、腿长矩和总请求的最大误差分别为 "+fmt([a['maxima'][k] for k in ('tau_joint_nm','tau_len_nm','tau_request_nm')])+' N·m。腿长最大差 '+f"{a['maxima']['length_reconstruction_m']:.4g} m，目标波形 {a['maxima']['target_waveform_rad']:.4g} rad。"+'正式帧无故障、饱和和非有限值。 [输入审计](stage0_audit.json)','',
              '### SNR 与闭环力矩链路','',
              '| 新采样组 | 有效频带 | 最小幅值 ° 峰峰 | 最小 SNR dB | 最小 Welch 相干性 |','|---|---:|---:|---:|---:|']
        for group,count in b['usable_bands'].items():
            bands=[r for k,rs in b['motion'].items() if k.startswith(group+'_') for r in rs]
            rows.append(f"| {group} | {count}/12 | {min(r['fundamental_pp_deg'] for r in bands):.3f} | {min(r['snr_db'] for r in bands):.2f} | {min(r['coherence'] for r in bands):.4f} |")
        rows+=['','高频使用 1024 点周期 Hann Welch、50% 重叠、线性去趋势、输入功率加权。低频 FFT 解析度不足以分出独立带内频点时取最近可解析频点，并保留实际评分分母。目标和反馈的幅相均按实录 chirp 的局部谐波估计。 [逐带数据](stage1_snr_delay.json)','',
               '| 轴 | 纯延迟 ms | 一阶 ms | 综合 ms | 上轮综合 ms | 差值 ms |','|---|---:|---:|---:|---:|---:|']
        for ax,d in b['delay_by_scope']['all'].items():
            old=b['previous_2ms_equivalent_ms'][ax]; summed=d['equivalent_low_frequency_ms']
            rows.append(f"| {ax} | {d['pure_delay_ms']:.2f} | {d['first_order_ms']:.2f} | {summed:.2f} | {old:.2f} | {summed-old:+.2f} |")
        rows+=['','综合值取低频等效 τd+τ1。两项相关性接近 −1，纯延迟为零的轴撞到下界。上表是本批高频按激励轴汇总的描述性结果，上一轮的频率和幅值口径也不同。搜索固定采用新 fit-only 链路。','',
               '### GPU 基线与台架微动','',
               '| 模型 | 新高频幅比范围 | 新高频相差范围 ° | 反扫高频联合通过 |','|---|---:|---:|---:|']
        for name in BASE:
            cases=[r for r in c['cases'] if r['config']==name and '_high_' in r['name']]
            gain=[d['gain'] for r in cases for d in r['bands'] if d['gain'] is not None]
            phase=[d['phase_deg'] for r in cases for d in r['bands'] if d['phase_deg'] is not None]
            bins=[d for r in cases if r['name'].startswith('validation') for d in r['bands']]
            rows.append(f"| {name} | {min(gain):.2f}–{max(gain):.2f} | {min(phase):+.2f} 到 {max(phase):+.2f} | {sum(d['passed'] is True for d in bins)}/12 |")
        rotation=max(r['body_rotation_peak_deg'] for r in a['cases'] if r['layout']==2026120606)
        gravity=max(r['gravity_rotation_peak_deg'] for r in a['cases'] if r['layout']==2026120606)
        gd=[r['gravity_held_at_start_rmse_deg']-r['recorded_gravity_rmse_deg'] for r in g['rows']]
        rows+=['',f'固定基座 MuJoCo Warp CUDA，0.2 ms 积分、2 ms 控制，逐拍用实录四元数把世界重力转回机体系。新高频姿态最大旋转 {rotation:.3f}°，重力方向最大变化 {gravity:.3f}°。冻结后保持首拍重力的独立诊断中，主动轴角 RMSE 相对逐拍重力的最大绝对变化为 {max(abs(x) for x in gd):.4f}°。固定基座模型未包含台架平移和转动惯性。基线幅比偏大不能单独区分惯量、阻尼和摩擦。 [基线](stage2_baseline.json) · [台架微动诊断](gravity_sensitivity.json)','',
               '## Fit-only 参数','',
               '三个种子按实录首态分窗做有界回放搜索，再在完整八段正扫上选择。C1 将惯量、阻尼各压成前／后两对，C2 放开逐轴惯量、阻尼和左右弹簧偏置、轴向阻尼倍率。弹簧刚度沿用 refit180。四轴摩擦均逐轴拟合。','',
               '| 候选 | 冻结参数 | LF／LR／RF／RR，或左／右 | 跨种子最小值 | 跨种子最大值 |','|---|---|---|---|---|']
        for candidate in f['frozen']:
            n=candidate['name']
            for k,unit in (('armature','kg·m²'),('damping','N·m·s/rad'),('friction','N·m'),('spring_force','N @ 5 mm'),
                           ('spring_stiffness','N/m'),('spring_bias','N'),('spring_damping','N·s/m')):
                value=candidate[k] if k in candidate else candidate['spring'][k.removeprefix('spring_')]
                rows.append(f"| {n} | {k} ({unit}) | {fmt(value)} | {fmt(spread[n][k]['min'])} | {fmt(spread[n][k]['max'])} |")
        rows+=['',f"完整 fit 六组候选损失依次为 {fmt(f['finalist_fit_loss'])}，顺序为 C1 三种子、C2 三种子。 [搜索与冻结](stage3_fit_candidates.json)",'',
               '| 条件惯量剖面 | 幅相残差最小点 kg·m² | 5% 残差带采样外包 kg·m² | 局部二阶差分 | 时域损失最小点 kg·m² |','|---|---:|---:|---:|---:|']
        for r in profiles:
            curv='边界' if r['local_curvature_per_J_squared'] is None else f"{r['local_curvature_per_J_squared']:.3g}"
            rows.append(f"| {r['candidate']} {'/'.join(r['axes'])} | {r['minimum_sample']:.5f} | {fmt(r['within_5pct_sample_hull'])} | {curv} | {r['time_domain_minimum_sample']:.5f} |")
        rows+=['','剖面用完整 fit 高频数据扫描 0.005–0.10 kg·m²，按有效频带复数相对响应与 1 的均方差计算幅相残差。表内区间固定其他参数，宽度受采样网格影响；单个采样点不能宣称真实置信区间。 [惯量剖面图](armature_profiles.png)','',
               '## 冻结后的独立验收','',
               '| 验证组 | 模型 | 主动髋角 RMSE ° | 保持漂移 ° | 腿长 RMSE mm | 请求／反馈矩 N·m | 幅／相／联合 |','|---|---|---:|---:|---:|---:|---|']
        for group,group_rows in v['summary'].items():
            for n,m in group_rows.items():
                rows.append(f"| {group} | {n} | {m['axes_rmse_deg']:.3f} | {m['drift_deg']:.3f} | {m['length_mm']:.3f} | {m['request_nm']:.3f} / {m['feedback_nm']:.3f} | {m['gain_pass']}/{m['phase_pass']}/{m['both_pass']}，有效 {m['scored']}/{m['total']} |")
        rows+=['',f"冻结后调参 0 次，全部回放最大闭链误差 {max(r['closure_mm'] for r in v['cases']):.6f} mm。旧 0.06／0.05 rad 仅作为死区迁移诊断。",
               '', '| 旧高频段 | 实测摆幅峰峰 ° | refit180_link | C1 | C2 |', '|---|---:|---:|---:|---:|']
        lookup={(r['name'],r['config']):r for r in v['cases']}
        for group in ('old_fit_high','old_validation_high'):
            for axis in ('LF','LR','RF','RR'):
                trial=group+'_'+axis
                data=[lookup[trial,c] for c in ('refit180_link','C1','C2')]
                rows.append('| '+trial+' | '+' | '.join(f'{x:.3f}' for x in [data[0]['measured_angle_pp_deg'],*(r['simulated_angle_pp_deg'] for r in data)])+' |')
        rows+=['',
               '[逐段逐轴全部改善与退化](validation-deltas.md) · [冻结验收原始数据](stage4_validation.json) · [新高频时域](validation_high_time.png) · [高频幅相](validation_high_response.png) · [低频时域](validation_low_time.png)','',
               '复现时在仓库根设置 `PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1`，用仓库虚拟环境依次运行 `scripts.agent.real2sim.pace2_020rad 0/1/2`（分别执行三次）、`pace2_020rad_fit`、`pace2_020rad_validate`、`pace2_020rad_report`。各阶段用同一个新 `--output`。分支 26_wheelleg，0 RL 更新，未提交或推送。 [工作区状态](git-status.txt) · [受保护路径](protected-status.txt) · [复现哈希](repro.sha256)']
        (out/'RESULTS.md').write_text('\n'.join(rows)+'\n')

    main()


def report_pace_capture_replay():
    """Independently check saved PACE GPU replay targets, PD and measured inputs; no steps."""

    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / 'sim2sim'))
    from real2sim_huananhu import load_mapping

    parser = argparse.ArgumentParser(report_pace_capture_replay.__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--paired', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = json.loads((args.run / 'report.json').read_text())
    for source, digest in report['source_sha256'].items():
        if hashlib.sha256(Path(source).read_bytes()).hexdigest() != digest:
            raise ValueError('Replay source has changed')
    if hashlib.sha256((args.paired / 'paired-inputs.npz').read_bytes()).hexdigest() != report['paired_npz_sha256']:
        raise ValueError('Paired input identity mismatch')
    config = next(Path(p) for p in report['source_sha256'] if p.endswith('machine_config.c'))
    sign, zero = load_mapping(config)
    with np.load(args.run / 'replay.npz') as source:
        saved = {key: source[key] for key in source.files}
    with np.load(args.paired / 'paired-inputs.npz') as source:
        paired = {key: source[key] for key in source.files}
    if any(not np.isfinite(value).all() for value in saved.values()):
        raise ValueError('Nonfinite replay data')
    initial_error = float(abs(saved['simulated'][0] - saved['real'][0]).max())
    pd_error = target_error = truth_error = 0.
    rows = []
    times = saved['time_s']
    if not np.array_equal(times, np.arange(len(times)) * .002):
        raise ValueError('Replay time grid changed')
    segments = report.get('segments', [dict(stage=0, axis=axis) for axis in range(4)])
    for world, segment in enumerate(segments):
        axis = segment['axis']
        label = ('LF', 'LR', 'RF', 'RR')[axis]
        ix = np.flatnonzero((paired['stage'] == segment['stage']) & (paired['axis'] == axis))
        if len(ix) != len(times):
            raise ValueError('Replay length does not match recorded segment')
        target = sign[:4] * (paired['target_firmware'][ix] - zero)
        truth = sign[:4] * (paired['q_firmware'][ix] - zero)
        target_error = max(target_error, float(abs(target - saved['target'][:, world]).max()))
        truth_error = max(truth_error, float(abs(truth - saved['real'][:, world]).max()))
        expected = np.clip(paired['kp'][ix, None] * (target - saved['simulated'][:, world])
                           - paired['kd'][ix, None] * saved['velocity'][:, world],
                           -paired['limit'][ix, None], paired['limit'][ix, None])
        stop = report['first_model_guard_stop_s'][world]
        if stop is not None:
            expected[times >= stop] = 0.
        pd_error = max(pd_error, float(abs(expected - saved['request_nm'][:, world]).max()))
        error = saved['simulated'][:, world, axis] - truth[:, axis]
        hold = (times >= 2) & (times < 4)
        moving = (times >= 5) & (times < 25)
        bias = float(np.median(error[hold]))
        rows.append(dict(joint=label, full_window_rmse_deg=float(np.degrees(np.sqrt(np.mean(error ** 2)))),
                         holding_bias_deg=float(np.degrees(bias)),
                         moving_rmse_after_holding_bias_removal_deg=float(np.degrees(np.sqrt(np.mean((error[moving] - bias) ** 2))))))
    if initial_error > 1e-6 or target_error > 1e-12 or truth_error > 1e-12 or pd_error > 1e-4:
        raise ValueError('Saved GPU replay failed target/truth/PD reconstruction')
    if np.max(report['max_pin_error_mm']) >= .1:
        raise ValueError('Replay closure exceeds0.1mm')
    load_error = 0.
    spring_error = 0.
    parameters = report.get('effective_load_parameters')
    gas_candidate = parameters is not None and parameters.get('model') == 'gas_spring_linear_with_joint_resistance'
    if gas_candidate:
        expected_force = np.clip(np.asarray(parameters['spring_reference_force_n'])
                                 + (np.maximum(.01 - saved['slide_position_m'], 0.) - .005) * parameters['spring_stiffness_n_m']
                                 - saved['slide_velocity_m_s'] * parameters['spring_damping_ns_m'],
                                 0., parameters['spring_force_limit_n'])
        spring_error = float(abs(expected_force - saved['spring_force_n']).max())
        load_error = float(abs(saved['applied_load_nm']).max())
        if spring_error > 1e-4 or load_error > 1e-8:
            raise ValueError('Gas force mismatch or unexpected independent joint load')
    elif parameters is not None:
        stiffness = np.asarray(parameters['stiffness_nm_rad'])
        if not np.allclose(stiffness, stiffness.T) or min(parameters['friction_nm'] + parameters['damping_nms_rad']) < 0:
            raise ValueError('Nonconservative stiffness or negative resistance')
        expected_load = -(np.asarray(parameters['bias_nm'])
                          + (saved['simulated'] - parameters['reference_q_model_rad']) @ stiffness.T)
        load_error = float(abs(expected_load - saved['applied_load_nm']).max())
        if load_error > 1e-5:
            raise ValueError('Applied conservative load reconstruction mismatch')
    result = dict(passed=True, initial_pose_max_error_rad=initial_error,
                  recorded_target_max_error_rad=target_error, recorded_truth_max_error_rad=truth_error,
                  simulated_pd_max_error_nm=pd_error, active_axis_metrics=rows,
                  applied_load_max_error_nm=load_error,
                  gas_spring_force_max_error_n=spring_error,
                  new_gpu_environment_steps=0,
                  limitation='Bias removal is an analysis metric only; physical zero/calibration unchanged. Numeric integrity checks do not establish independent physical acceptance.')
    (args.output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def report_pace_lowfreq_fit():
    """Compare baseline/fitted PACE free replays on predefined train and heldout windows."""

    import numpy as np

    parser = argparse.ArgumentParser(report_pace_lowfreq_fit.__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--fitted', type=Path, required=True)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    old_report = json.loads((args.baseline / 'report.json').read_text())
    new_report = json.loads((args.fitted / 'report.json').read_text())
    fit = json.loads((args.fit / 'report.json').read_text())
    if any(old_report[key] != new_report[key] for key in ('source_sha256', 'raw_prefix_sha256', 'paired_npz_sha256')):
        raise ValueError('Different inputs or protected model sources')
    if new_report['effective_load_parameters_sha256'] != hashlib.sha256((args.fit / 'parameters.json').read_bytes()).hexdigest():
        raise ValueError('Different load candidate from the frozen fit')
    parameters = json.loads((args.fit / 'parameters.json').read_text())
    with np.load(args.fit / 'inverse.npz') as source:
        inverse = {key: source[key] for key in source.files}
    direct = (np.asarray(parameters['bias_nm'])
              + (inverse['q'] - parameters['reference_q_model_rad']) @ np.asarray(parameters['stiffness_nm_rad']).T
              + np.sign(inverse['v']) * parameters['friction_nm']
              + inverse['v'] * parameters['damping_nms_rad'])
    inverse_error = float(abs(direct - inverse['predicted_nm']).max())
    if inverse_error > 1e-10:
        raise ValueError('Fit parameter reconstruction mismatch')
    for name, window in (('train', fit['training_segment_time_s']), ('heldout', fit['heldout_segment_time_s'])):
        expected = ((inverse['time_s'] >= window[0]) & (inverse['time_s'] < window[1]))[:, None] & (abs(inverse['v']) > .03)
        if not np.array_equal(expected, inverse[name]):
            raise ValueError('Fit/heldout sample mask changed')
    if np.any(inverse['train'] & inverse['heldout']):
        raise ValueError('Fit/heldout samples overlap')
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(args.fitted / 'model.xml'))
    asset = next(path for path in new_report['source_sha256'] if path.endswith('.xml'))
    original = mujoco.MjModel.from_xml_path(asset)
    for axis, name in enumerate(('lf0', 'lf00', 'rf0', 'rf00')):
        idx, prior = model.joint(name).dofadr[0], original.joint(name).dofadr[0]
        if abs(model.dof_frictionloss[idx] - parameters['friction_nm'][axis]) > 1e-5:
            raise ValueError('Native friction does not match candidate')
        if abs(model.dof_damping[idx] - original.dof_damping[prior] - parameters['damping_nms_rad'][axis]) > 1e-5:
            raise ValueError('Native damping does not match candidate')
    with np.load(args.baseline / 'replay.npz') as source:
        old = {key: source[key] for key in source.files}
    with np.load(args.fitted / 'replay.npz') as source:
        new = {key: source[key] for key in source.files}
    for key in ('time_s', 'real', 'target'):
        if not np.array_equal(old[key], new[key]):
            raise ValueError('Target, truth or time changed')
    if any(stop is not None for stop in new_report['first_model_guard_stop_s']):
        raise ValueError('Candidate replay triggered its model guard')
    rows = []
    errors = [np.degrees(saved['simulated'] - saved['real']) for saved in (old, new)]
    for axis, label in enumerate(('LF', 'LR', 'RF', 'RR')):
        row = dict(joint=label)
        for name, window in (('train', fit['training_segment_time_s']), ('heldout', fit['heldout_segment_time_s']), ('full', [0, 30])):
            mask = (new['time_s'] >= window[0]) & (new['time_s'] < window[1])
            values = [error[mask, axis, axis] for error in errors]
            rmse = [float(np.sqrt(np.mean(value ** 2))) for value in values]
            row[name] = dict(baseline_rmse_deg=rmse[0], fitted_rmse_deg=rmse[1],
                             fitted_max_error_deg=float(abs(values[1]).max()),
                             improvement_percent=100 * (1 - rmse[1] / rmse[0]))
        rows.append(row)
    heldout = np.array([[row['heldout'][name] for row in rows] for name in ('baseline_rmse_deg', 'fitted_rmse_deg')])
    summary = dict(scope='Same-input four30s free GPU replays; heldout time not used in parameter fitting',
                   inverse_parameter_reconstruction_max_error_nm=inverse_error,
                   fit_heldout_masks_verified=True, native_resistance_parameters_verified=True,
                   joints=rows, heldout_joint_balanced_rmse_deg=np.sqrt(np.mean(heldout ** 2, axis=1)).tolist(),
                   candidate_all_coupled_joints_full_rmse_deg=np.sqrt(np.mean(errors[1] ** 2, axis=0)).tolist(),
                   sample_uses_unshifted_angles=True, physical_zero_changed=False,
                   new_gpu_environment_steps=0, policy_training_updates=0,
                   limitations=['Same recording and local posture range; not independent trajectory/general motion acceptance',
                                'Effective local load and resistance, not identified physical spring/motor components'])
    (args.output / 'report.json').write_text(json.dumps(summary, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for axis, row in enumerate(rows):
        ax = axes[axis]
        for window, color, label in ((fit['training_segment_time_s'], 'gray', 'Fit window'),
                                      (fit['heldout_segment_time_s'], 'green', 'Heldout window')):
            ax.axvspan(*window, color=color, alpha=.07, label=label)
        ax.plot(new['time_s'], np.degrees(new['real'][:, axis, axis]), color='black', label='Real')
        ax.plot(old['time_s'], np.degrees(old['simulated'][:, axis, axis]), color='tab:orange', alpha=.7, label='Nominal')
        ax.plot(new['time_s'], np.degrees(new['simulated'][:, axis, axis]), color='tab:blue', label='Fitted')
        ax.set_ylabel(row['joint'] + ' (deg)')
        ax.grid(alpha=.25)
        ax.set_title('Heldout RMSE: %.3f -> %.3f deg' % (row['heldout']['baseline_rmse_deg'], row['heldout']['fitted_rmse_deg']), fontsize=10)
    axes[0].legend(fontsize=8, ncol=5)
    axes[-1].set_xlabel('Segment time (s)')
    fig.suptitle('Measured PACE prechecks: local load/resistance fit, no angle offset removal')
    fig.tight_layout()
    fig.savefig(args.output / 'comparison.png', dpi=140)
    print(json.dumps(summary, indent=2), flush=True)


def report_pace_precheck():
    """Verify saved PACE precheck targets/PD and summarize boundary hits; no physics steps."""

    import numpy as np

    from scripts.agent.real2sim import precheck_pace_capture as precheck

    parser=argparse.ArgumentParser(report_pace_precheck.__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    report=json.loads((args.run/'report.json').read_text())
    with np.load(args.run/'traces.npz') as saved:
        times,q,v,torque,targets=[saved[k] for k in ('time_s','q','v','request_nm','target_rad')]
    assert np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(targets).all()
    curve_error=pd_error=0.
    for i,scenario in enumerate(report['scenarios']):
        center=np.array(scenario['target_center_rad'])
        expected=np.broadcast_to(center,targets[:,i].shape).copy()
        # 独立重写窗口和线性扫频公式，核对保存目标的参数与起止约束。
        segments=range(len(report['stages'])*4) if report.get('continuous_sequence') else [0]
        for segment in segments:
            stage=report['stages'][segment//4] if report.get('continuous_sequence') else next(s for s in report['stages'] if s[0]==scenario['stage'])
            axis=segment%4 if report.get('continuous_sequence') else ('LF','LR','RF','RR').index(scenario['axis'])
            local=times-30.*segment-5.;active=(local>=0)&(local<=20.)
            phase=2*np.pi*(stage[2]*local+(stage[3]-stage[2])*local**2/40.)
            ramp=np.clip(np.minimum(local,20.-local)/2.,0.,1.)
            envelope=6*ramp**5-15*ramp**4+10*ramp**3
            expected[:,axis]+=np.where(active,stage[1]*envelope*np.sin(phase),0.)
        curve_error=max(curve_error,float(abs(expected-targets[:,i]).max()))
        stop=scenario['result']['first_violation']
        before=times<stop['time_s'] if stop else np.ones(len(times),bool)
        expected_tau=np.clip(report['kp']*(targets[:,i]-q[:,i])-report['kd']*v[:,i],-report['torque_limit_nm'],report['torque_limit_nm'])
        if before.any():pd_error=max(pd_error,float(abs(expected_tau[before]-torque[before,i]).max()))
        assert not stop or np.max(abs(torque[~before,i]))==0.
        bound=max(s[1] for s in report['stages']) if report.get('continuous_sequence') else stage[1]
        assert abs(targets[:,i]-center).max()<=bound+1e-7
        assert abs(targets[0,i]-center).max()<1e-8 and abs(targets[-1,i]-center).max()<1e-8
    assert curve_error<1e-9 and pd_error<1e-4
    for source,digest in report['source_sha256'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest
    stages={}
    names=['full_sequence'] if report.get('continuous_sequence') else [s[0] for s in report['stages']]
    for name in names:
        rows=[s for s in report['scenarios'] if s['stage']==name]
        stages[name]=dict(cases=len(rows),limits_passed=sum(s['result']['limits_passed'] for s in rows),
            boundary_hits=sum(s['result']['first_violation'] is not None for s in rows),
            buffer_entries=sum(s['result'].get('first_buffer_entry') is not None for s in rows),
            peak_request_nm=max(s['result']['peak_request_nm'] for s in rows),
            peak_speed_rad_s=max(s['result']['max_abs_speed_rad_s'] for s in rows),
            saturated_cases=sum(s['result']['saturated_control_steps']>0 for s in rows))
    result=dict(numeric_integrity_passed=True,target_formula_max_error_rad=curve_error,pd_max_error_nm=pd_error,
        stages=stages,new_environment_steps=0,hardware_ready=False,
        limitation='Synthetic model assumptions; not hardware acceptance')
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3 if report.get('continuous_sequence') else len(report['stages']),2,figsize=(11,9),sharex=True,squeeze=False)
    plot_stages=([report['stages'][0]]*3 if report.get('continuous_sequence') else report['stages'])
    for row,(name,*_) in enumerate(plot_stages):
        for col,joint in enumerate(('LF','LR')):
            i=row if report.get('continuous_sequence') else next(i for i,s in enumerate(report['scenarios']) if s['stage']==name and s['axis']==joint
                   and s['starting_length_m']==.265 and s['spring_assumption']=='shared_model')
            scenario=report['scenarios'][i];axis=('LF','LR','RF','RR').index(joint)
            stop=scenario['result']['first_violation'];mask=times<=stop['time_s'] if stop else np.ones(len(times),bool)
            ax=axes[row,col]
            ax.plot(times,np.degrees(targets[:,i,axis]),ls='--',color='tab:blue',label='Target')
            ax.plot(times[mask],np.degrees(q[mask,i,axis]),color='tab:orange',label='Simulated')
            if stop:ax.axvline(stop['time_s'],color='red',label='Boundary stop')
            title=scenario['spring_assumption'] if report.get('continuous_sequence') else name
            ax.set_title(title+' / '+joint);ax.set_ylabel('Joint angle (deg)');ax.grid(alpha=.2)
            if row==0:ax.legend(fontsize=8)
            if row==2:ax.set_xlabel('Time (s)')
    fig.suptitle('PACE '+report.get('profile','doubled')+': synthetic265mm start')
    fig.tight_layout();fig.savefig(args.output/'targets-and-response.png',dpi=140)
    print(json.dumps(result,indent=2))
