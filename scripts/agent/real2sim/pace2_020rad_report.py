"""Summarize immutable PACE2 artifacts, including every scored improvement and regression."""
import argparse
from collections import Counter
from pathlib import Path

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
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,default=OUT);out=p.parse_args().output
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


if __name__=='__main__':
    main()
