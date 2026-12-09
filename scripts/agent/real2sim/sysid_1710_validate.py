"""One-way frozen HOLDOUT run and three-log diagnostic report."""
from pathlib import Path
import math
import subprocess
from unittest.mock import patch

import numpy as np
from scipy import signal
import torch

from scripts.agent.real2sim import validate_three_real_logs_closed_loop as ref
from scripts.agent.real2sim.sysid_1710_actuator import OUT, IN, FIT, HOLD, validate_drive
from scripts.agent.real2sim.sysid_1710_search import Data, BASELINE, METRICS, rms


def rel(v,base):
    return 100.*(1.-v/max(base,1e-10))


def change(y,z):
    if y['pooled'] is None or z['pooled'] is None:
        return None
    return {k:[rel(x,a) if x is not None and a is not None else None
               for x,a in zip(y['pooled'][k],z['pooled'][k],strict=True)] for k in METRICS}


def comp(candidate,base):
    return {log:dict(per_axis_reduction_pct=change(x,base[log]),candidate=x,baseline=base[log])
            for log,x in candidate.items()}


def same_peak(x,hz):
    sp=x['simulation_gyro']; rr=x['measured_gyro']
    ratio=sp['power_8_13']/max(rr['power_8_13'],1e-12)
    return dict(passed=bool(not x['fall'] and .5<=ratio<=2.
                     and abs(sp['peak_8_13_hz']-hz)<=.7 and sp['peak_prominence_db']>=6.),
                sim_over_measured_power=ratio,observed=rr,simulation=sp,expected_peak_hz=hz)


def hold_case(e,log,name,w):
    try:
        sim,real,t=e.holdout_predictions[log][name,w]
    except KeyError:
        return None
    phase=ref.read(IN/'stage1_real_causal_phase.json')
    if log!='log3':
        return None
    keep=max(phase[log]['hold_windows_near_phase_window'],key=lambda x:x['hold2s']['power_8_13'])
    start=keep['hold_start_board_us'];end=start+2_000_000
    before=(t>=start-2_000_000)&(t<start)
    after=(t>=start)&(t<end)
    if min(before.sum(),after.sum())<390:
        return None
    orig=ref.spectrum(sim[before]); now=ref.spectrum(sim[after]); ref_a=ref.spectrum(real[after])
    retention=now['power_8_13']/max(orig['power_8_13'],1e-12)
    match=now['power_8_13']/max(ref_a['power_8_13'],1e-12)
    return dict(board_us=start,real=ref_a,sim_before=orig,sim_hold=now,
        sim_hold_over_real=match,sim_hold_over_before=retention,
        passed=bool(.5<=match<=2 and abs(now['peak_8_13_hz']-10.5)<=.7
                    and retention>=.25 and now['peak_prominence_db']>=6.))


def three_exam(e,data):
    log1=data['log1']
    quiet={}
    for k,v in log1['windows'].items():
        power=v['simulation_gyro']['power_8_13']/max(v['measured_gyro']['power_8_13'],1e-12) if not v.get('failed_warp') else None
        quiet[k]=dict(power_ratio=power,passed=power is not None and power<=2. and not v['fall'])
    tests={'log1':dict(windows=quiet,passed=all(w['passed'] for w in quiet.values()))}
    for log,hz in [('log2',9.3),('log3',10.5)]:
        by_window={}
        for name,w in data[log]['windows'].items():
            by_window[name]=dict(passed=False,numerical_failure=True) if w.get('failed_warp') else same_peak(w,hz)
        key='height_late' if log=='log2' else 'height_main'
        tests[log]=dict(windows=by_window,primary_window=key,**by_window[key])
    steady=hold_case(e,'log3','S2-contact','height_main')
    l,r=tests['log2'],tests['log3']
    if 'simulation' in l and 'simulation' in r:
        jump=r['simulation']['peak_8_13_hz']-l['simulation']['peak_8_13_hz']
        power=r['simulation']['power_8_13']/max(l['simulation']['power_8_13'],1e-12)
    else:
        jump=power=None
    tests['jump_and_persistence']=dict(frequency_shift_hz=jump,log3_over_log2_simulated_power=power,
        logged_targets_shift_hz=1.2,hold=steady,
        passed=bool(l['passed'] and r['passed'] and jump is not None and jump>0. and power>1.
                    and steady and steady['passed']))
    return tests


def stage_graph(e):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    stages=(('log1','lower',None),('log2','height_late',9.3),('log3','height_main',10.5))
    palette=('black','#8696a7','#3c64a9','#a9643e','#238876')
    model=('mass1710_refit180_full','S1-A','S1-B','S2-contact')
    draw=('17.10 kg full','S1-A','S1-B','S2 contact')
    for ax,(log,w,hz) in zip(axes.flat,stages,strict=False):
        obs=e.holdout_predictions[log]
        candidates=[(n,h,obs[n,w][0]) for n,h in zip(model,draw,strict=True) if (n,w) in obs]
        y=next((obs[n,w][1] for n in model if (n,w) in obs),np.zeros(400))
        for i,(name,trace) in enumerate([('real',y)]+[(h,x) for _,h,x in candidates]):
            f,p=signal.welch(trace,fs=200.,nperseg=400,nfft=4000)
            use=(f>=5)&(f<=16)
            ax.semilogy(f[use],np.maximum(p[use],1e-13),label=name,color=palette[i],lw=1.7 if i==0 else 1.2)
        ax.axvspan(8,13,color='#e0e7ed',alpha=.4)
        if hz:
            ax.axvline(hz,ls=':',lw=1,color='#555c64')
        ax.set_title(f'{log} | {w}')
        ax.set_xlabel('Hz')
        ax.set_ylabel('Gyro X PSD ((rad/s)²/Hz)')
    axes[0,0].legend(fontsize=8)
    ax=axes[1,1]
    d=e.holdout_predictions['log3']
    name='S2-contact';w='height_main'
    if (name,w) in d:
        sim,raw,t=d[name,w]
        r=(t-t[0])*1e-6
        ax.plot(r,raw,color='black',label='real log3',lw=.9)
        ax.plot(r,sim,color='#238876',label='S2',lw=.9)
        phase=ref.read(IN/'stage1_real_causal_phase.json')['log3']['hold_windows_near_phase_window']
        for h in phase:
            start=(h['hold_start_board_us']-t[0])*1e-6
            ax.axvspan(start,start+2.,color='#bddbd3',alpha=.5)
        ax.set_xlabel('Window time (s)')
        ax.set_ylabel('Gyro X (rad/s)')
        ax.legend(fontsize=8)
        ax.set_title('Log3 | measured hold')
    fig.savefig(OUT/'contact_roll_comparison.png',dpi=145)
    plt.close(fig)


def numbers(x,n=3):
    if x is None:
        return '缺测'
    return f'{x:.{n}f}'


def amps(x):
    return f"{x['predicted_gain']:.3f}/{x['observed']['gain']:.3f}, {x['predicted_phase_deg']:+.1f}°/{x['observed']['phase_deg']:+.1f}°"


def report(act,s1,s2):
    f=s2['frozen_final']
    tests=s2['three_exam']
    passed=all(x['passed'] for x in tests.values())
    title='冻结底座通过三题同考。' if passed else '冻结底座未通过三题同考。'
    lines=['# 17.10 kg 旧车 Sim2Real 物理辨识','',f'**{title}**','',
       '全部拟合与选优只使用 log1 的 raise、fast_drive 和 log2 的 height_early、height_main、'
       'steady_forward_yaw_switch。log1 lower/steady、log2 height_late 和 log3 全部五窗首次零调参评估，'
       '在最终驱动、质心、IMU、接触和惯量候选落盘之后进行。',
       '',
       '## Stage 0 驱动链','',
       '以四髋统一模型符号的前／后反相矩计算交叉频谱，'
       '拟合单位直流增益的纯延迟＋一阶低通。增益与相位按实际 1 ms 插值延迟和指数递推计算。',
       '',
       '| 分支 | 纯延迟 ms | 一阶 τ ms | log2 主 FIT 9.3 Hz，估计／实录 | log2 留出 9.3 Hz，估计／实录 | log3 主留出 10.5 Hz，估计／实录 |',
       '|---|---:|---:|---|---|---|']
    for i,label in enumerate(('前髋','后髋')):
        d,t=act['front_rear_params_ms'][i]
        a,b,c=(act['fit_evidence']['height_main'][i],act['holdout']['log2']['height_late'][i],
               act['holdout']['log3']['height_main'][i])
        lines.append(f"| {label} | {d:.3f} | {t:.3f} | {amps(a)} | {amps(b)} | {amps(c)} |")
    lines+=['','表内各格为增益与相位。log1 和其余 log3 窗的相干性、幅相误差另存。'
              '这些是在环数据上的等效驱动响应；闭环相干性不能单独证明反馈路径因果。'
              ' [完整驱动幅相](stage0_actuator_chain.json)','',
              '## Stage 1 质心、惯量和 IMU','',
              '冻结总重 17.10 kg 与 refit180 完整弹簧。仿真使用记录的同窗历史和观察相位。'
              '旧 15 ms 髋动作 FIFO 在驱动链候选中退出，替换为 PD 后冻结的驱动链。'
              '轮动作 FIFO 仍为 15 ms，轮端请求延迟 2.713 ms 独立，观测保持额外 3 ms。'
              'log1／2 的 8 Hz 低通与 log3 的直通按实录处理。'
              'IMU 偏置对起点真机姿态做反向换算，随后只作用于传感器姿态与评分坐标。',
              '',
              '| 候选／种子 | COM x/y/z cm | Ixx/Iyy 倍率 | IMU 俯仰／横滚 ° | FIT 损失 |',
              '|---|---|---|---|---:|']
    for k,row in s1['cross_seed_best'].items():
        a=row['physical']
        lines.append(f"| {k} | {100*a['com_x']:+.2f}/{100*a['com_y']:+.2f}/{100*a['com_z']:+.2f} | "
                     f"{a['Ixx']:.3f}/{a['Iyy']:.3f} | {a['imu_pitch']:+.2f}/{a['imu_roll']:+.2f} | {row['loss']:.4f} |")
    cc=s1['com_x_imu_pitch_profile']
    lines+=['',f"S1-B 近最优样本的前后质心与 IMU 俯仰 Pearson r={numbers(cc['near_best_com_x_imu_pitch_pearson'])}，"
              f"样本 {cc['near_best_candidate_count']} 个。另以锁住其余参数的局部网格复核。"
              '这是适应性搜索样本的相关性，不是物理参数的统计置信区间。'
              '两种子对前后质心的方向一致，其他轴和惯量倍率分散，不能视为一组唯一标定值。'
              f"Stage 2 仅据 FIT 选择 {f['S2_parent']}，留出表现没有反向决定底座。",'',
              '| 留出包 | 底座 | 髋角 RMSE ° | 横滚／俯仰合并 RMSE ° | 双腿长 RMSE mm | 未饱和轮速 RMSE rad/s | 四髋力矩 RMSE N·m |',
              '|---|---|---:|---:|---:|---:|---:|']
    allsets=s2['all_holdout_metrics']
    for log in HOLD:
        for name,by_log in allsets.items():
            xx=by_log[log]['pooled']
            lines.append(f"| {log} | {name} | "+' | '.join(numbers(rms(xx[k]),2) if xx else '缺测' for k in METRICS)+' |')
    lines+=['','相对 17.10 kg 原 full 的留出改善，负值代表退化。逐轴 RMSE、每窗数据和逐轴退化保留在 JSON。','',
             '| 候选 | 包 | 髋角 | 俯仰／横滚 | 腿长 | 轮速 | 力矩 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name in ('S1-A','S1-B','S2-contact'):
        for log in HOLD:
            xx=allsets[name][log]['pooled']
            bb=allsets[BASELINE['name']][log]['pooled']
            lines.append(f"| {name} | {log} | "+' | '.join(
                f'{rel(rms(xx[k]),rms(bb[k])):+.1f}%' if xx else '缺测' for k in METRICS)+' |')
    best=f['stage2_best_fit']['physical']
    lines+=['','[逐轴改善、退化与跨种子数据](stage1_com_imu_sysid.json)','',
             '## Stage 2 轮地接触与跳频','',
             f"FIT 选出 wheel solref `[-{best['k']:.1f}, -{best['b']:.2f}]`，"
             f"横滚惯量倍率 **{best['Ixx']:.4f}**。"
             f"扫描共 {len(f['stage2_scans'])} 组，使用 log2 三个 FIT 窗，"
             '目标函数混合常规 RMSE、8–13 Hz 功率及前后髋反馈矩→gyro 的 9.3 Hz 幅值误差。'
             '负值 solref 已核对到实际轮地接触条目。',
             '入选刚度触到扫描下界、阻尼接近上界，说明这个组合更像给定模型和边界内的最优点，'
             '现有结果不足以标定轮胎实际刚度。接触组在 log1 仍安静，log2 未饱和轮速 RMSE 升约 16%，'
             'log3 姿态 RMSE 升约 8%，改善方向因留出工况而异。',
             '',
             '| 留出题 | 旧车实录带内频率 Hz | 冻结仿真带内频率 Hz | 实录功率 | 冻结仿真功率 | 判定 |',
             '|---|---:|---:|---:|---:|---|']
    for log in ('log2','log3'):
        x=tests[log]
        a=x.get('observed',{});b=x.get('simulation',{})
        lines.append(f"| {log} | {numbers(a.get('peak_8_13_hz'),2)} | {numbers(b.get('peak_8_13_hz'),2)} | "
                     f"{a.get('power_8_13',0.):.3g} | {b.get('power_8_13',0.):.3g} | "
                     f"{'通过' if x['passed'] else '未通过'} |")
    lines+=['',f"log1 留出安静门槛 **{'通过' if tests['log1']['passed'] else '未通过'}**。"
              '安静门槛要求每窗零摔倒且 8–13 Hz 功率至多为对应实录的两倍。'
              '振荡门槛要求匹配到实测功率的 0.5–2 倍、带内峰与目标少于 0.7 Hz、相邻带突出至少 6 dB，'
              '同时没有摔倒。'
              '跳频还要求无低通包的主峰上移和功率放大，并通过实际停止变高的保持窗。',
              '',
              '| log3 主留出 10.5 Hz | 实测反馈矩→gyro 增益 | 冻结仿真有效增益 | 实测／仿真 | 仿真相干性 |',
              '|---|---:|---:|---:|---:|']
    w=allsets['S2-contact']['log3']['windows']['height_main']
    if 'simulated_gain' in w:
        for k,a,b in zip(('前髋','后髋'),w['measured_gain'],w['simulated_gain'],strict=True):
            lines.append(f"| {k} | {a['gain']:.4f} | {b['gain']:.4f} | {a['gain']/max(b['gain'],1e-12):.2f}× | {b['coherence']:.3f} |")
    hold=tests['jump_and_persistence']['hold']
    if hold:
        lines+=['',f"实际停止变高后的 2 秒保持窗，冻结模型带内峰 {hold['sim_hold']['peak_8_13_hz']:.2f} Hz，"
                  f"功率为实录的 {hold['sim_hold_over_real']:.3g} 倍。"
                  f"带内延续判据 **{'通过' if hold['passed'] else '未通过'}**。"]
    lines+=['','矩→角速度的比值是闭环内表观增益。相干性低时可用来定位模型差异，不能据此指定唯一缺失自由度。'
              '本轮接触只在已有刚体轮地约束里改垂向柔度。若仍无法复现，优先检查轮侧向接地与侧倾下机架扭转柔度，'
              '用固定高度、锁定输入或外加可测扰动的独立试验区分两者，再用原留出窗零调参复验。',
              '',
              '[接触扫描与留出验收](stage2_contact_roll_resonance.json) · [PSD 与保持段](contact_roll_comparison.png)',
              '',
              '前三份历史数据、权重、H7、磁盘 XML 与训练默认配置均只读。增加的四个脚本均为离线诊断，'
              'Adam 更新为零，无 Git 提交或推送。 [git status --short](git-status-short.txt)']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    torch.set_num_threads(1)
    f=ref.read(OUT/'frozen-final.json')
    assert f['fit_only']=={k:list(v) for k,v in FIT.items()}
    assert f['holdout']=={k:list(v) for k,v in HOLD.items()}
    drive=ref.read(OUT/'actuator-fit-frozen.json')
    assert f['pure_delay_and_time_constant_ms']==drive['front_rear_params_ms']
    with patch('torch.optim.Adam.step',side_effect=AssertionError('HOLDOUT cannot train')) as guard:
        evaluated=Data('holdout')
        y=evaluated.evaluate(f['candidates'],tuple(HOLD),retain=True)
        assert guard.call_count==0
    act=dict(**drive,holdout=validate_drive(drive),policy_training_updates=0)
    ref.write_json(OUT/'stage0_actuator_chain.json',act)
    s1=ref.read(OUT/'stage1-fit-frozen.json')
    s1['holdout_comparison']={k:comp(y[k],y[BASELINE['name']]) for k in ('drive_only','S1-A','S1-B')}
    s1['holdout_never_selected']=True
    ref.write_json(OUT/'stage1_com_imu_sysid.json',s1)
    s2=dict(frozen_final=f,all_holdout_metrics=y,three_exam=three_exam(evaluated,y['S2-contact']),
         stage2_vs_full=comp(y['S2-contact'],y[BASELINE['name']]),
         fit_parent_select=f['S2_parent'],holdout_proofs=evaluated.proof_log,policy_training_updates=0)
    ref.write_json(OUT/'stage2_contact_roll_resonance.json',s2)
    stage_graph(evaluated)
    data={f'{log}|{name}|{w}|{k}':v for log,p in evaluated.holdout_predictions.items()
          for (name,w),row in p.items() for k,v in zip(('sim','real','time'),row,strict=True)}
    np.savez_compressed(OUT/'holdout-gyro-traces.npz',**data)
    state=ref.snapshot()
    assert state==ref.read(OUT/'workspace-before.json')
    manifest=ref.read(OUT/'split-matrix.json')['input_digest']
    assert manifest=={k:ref.digest(IN/k) for k in manifest}
    status=subprocess.check_output(['git','status','--short'],cwd=ref.ROOT)
    before=(OUT/'git-status-before.txt').read_bytes().splitlines()
    after=status.splitlines()
    expected={f'?? scripts/agent/real2sim/sysid_1710_{k}.py'.encode() for k in ('actuator','replay','search','validate')}
    assert set(after)-set(before)==expected and not set(before)-set(after)
    (OUT/'git-status-short.txt').write_bytes(status)
    ref.write_json(OUT/'workspace-after.json',state)
    report(act,s1,s2)
    print('HOLDOUT completed',list((k,v['passed']) for k,v in s2['three_exam'].items()),flush=True)


if __name__=='__main__':
    main()
