"""从同初态的直连仿真记录复核松键后的前冲、停稳、回滑、俯仰和支撑。"""
import argparse
import json
from pathlib import Path

import numpy as np

from ct_mjlab.playback.cli import assess
from scripts.agent.fudan_ppo_walk.score_v2 import load_window
from scripts.agent.motion.assess import THRESHOLDS


def measure(directory):
    result = assess(directory, 'supermimic_walk6000')
    row, = result['samples']
    case = row['case']
    if (case['id'] != 'brake' or not (row['complete'] or row['terminated']) or row['numerical_failure']
            or result['optimizer_updates'] or not result['backend_verified']):
        raise ValueError(f'Expected a full or explicitly terminated GPU brake trial: {directory}')
    with np.load(directory/'traces/brake.npz', allow_pickle=False) as raw:
        data = dict(raw)
    seg = case['segments'][-1]
    start = seg['start']
    t = data['time']
    dt = t[1]-t[0]
    i = round(start/dt)
    failed = bool(data['terminated'].any())
    if len(t)<=i or (failed and not data['terminated'][-1]) or len(t)!=len(data['commands'])*10+1:
        raise ValueError('No valid braking interval')
    if (seg['command'][:2] != [0.,0.] or case['segments'][1]['command'][0] <= 0.
            or not np.isclose(dt, .001) or data['commands'][round(start/.01):,:2].any()):
        raise ValueError('Expected straight forward motion followed by a full stop')
    # 正前方为世界 +x，距离取停车后最远点，回滚不能抵消先前的前冲。
    x = data['position'][i:,0].astype(float)-data['position'][i,0]
    speed = np.linalg.norm(data['linear_world'][i:,:2],axis=1)
    pitch = data['roll_pitch_deg'][i:,1]
    limit = THRESHOLDS['parking_horizontal_peak_m_s']
    # 从此时到观察结束持续达标，并且至少还可观测一秒。
    last_bad = np.flatnonzero(speed > limit)
    stable = int(last_bad[-1]+1) if len(last_bad) else 0
    settled = not failed and stable+round(1./dt) < len(speed)
    support = load_window(data, i, len(t)-1, 'brake', dt)
    stop_tick = round(start/.01)
    v = data['internal_vx']
    auto = 'stop_decel_profile' in result
    rate = float(data['brake_limit_m_s2'][stop_tick]) if auto else result.get('stop_decel_m_s2', 1.2)
    ref_zero = np.flatnonzero(abs(v[stop_tick:]) < 1.e-6)
    change = v[stop_tick-1]-v[stop_tick]
    target = data['brake_target_m_s'][stop_tick] if auto else 0.
    if not np.isclose(change, np.clip(v[stop_tick-1]-target,-rate*.01,rate*.01), atol=2.e-7):
        raise ValueError('Recorded internal reference does not match brake setting')
    return dict(checkpoint=result['checkpoint_sha256'], iteration=result['iterations'],
                cohort=result['cohort_sha256'], trace=row['trajectory_sha256'],
                height_m=seg['command'][2], speed_command_m_s=case['segments'][1]['command'][0],
                stop_profile=result.get('stop_decel_profile','fixed'),
                stop_decel_m_s2=rate, release_speed_m_s=float(speed[0]),
                forward_excursion_m=float(x.max()) if not failed else None,
                observed_before_failure_m=float(x.max()) if failed else None,
                rollback_m=float(np.max(np.maximum.accumulate(x)-x)) if not failed else None,
                first_reference_zero_s=float((ref_zero[0]+1)*.01) if len(ref_zero) else None,
                settled_s=float(stable*dt) if settled else None,
                final_second_peak_m_s=float(speed[-round(1./dt)-1:-1].max()) if not failed else None,
                original_stop_window_peak_m_s=float(speed[round(.8/dt):round(1.8/dt)].max()) if len(speed)>1800 else None,
                pitch_forward_deg=float(pitch.max().clip(min=0.)),
                pitch_back_deg=float((-pitch).max().clip(min=0.)),
                base_contact_N=float(data['base_contact'][i:].max()),
                wheel_support=bool(support['passed']), terminated=failed,
                termination_after_stop_s=float(t[-1]-start) if failed else None,
                passed=row['passed'], failed_checks=row['failure_reasons'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recordings',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    rows = [measure(d) for d in args.recordings]
    if len({(r['checkpoint'],r['iteration']) for r in rows}) != 1:
        p.error('Use one fixed model')
    for h in sorted({r['height_m'] for r in rows}):
        group = [r for r in rows if r['height_m']==h]
        fixed = sorted(r['stop_decel_m_s2'] for r in group if r['stop_profile']=='fixed')
        if (len({r['cohort'] for r in group}) != 1 or (fixed and fixed!=[1.2,3.,4.])
                or len(group)-len(fixed)>1):
            p.error(f'Missing rate or different initial states, commands or physics at {h} m')
        for r in sorted(group,key=lambda a:a['stop_decel_m_s2']):
            print(h, r['stop_decel_m_s2'], 'm', r['forward_excursion_m'],
                  'seconds', r['settled_s'], 'forward_deg',round(r['pitch_forward_deg'],3),
                  'terminated',r['terminated'], 'support', r['wheel_support'], 'passed', r['passed'])
    with args.output.open('x') as f:
        json.dump(rows,f,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
