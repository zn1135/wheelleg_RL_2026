"""fudan_ppo_step / run review. Run with python -m scripts.agent fudan_ppo_step <action>."""
import argparse
import hashlib
import json
import time
from pathlib import Path


def review_checkpoints():
    """冻结百轮存档，评估 200 mm GPU 九例与原生平地切模六例。"""
    import os
    import re
    from tempfile import TemporaryDirectory

    import numpy as np
    import torch

    from .launch_training import sha, write
    from .review_restart import REGIONAL_CHECKPOINT, native_trial, stairs


    def read(path):
        return json.loads(path.read_text())


    def native_cases(checkpoint, output, surface='flat'):
        tick = int(checkpoint.stem.split('_')[-1])
        folder = output/f'native-{surface}-{tick}'
        protocol = dict(checkpoint_sha256=sha(checkpoint), walk_sha256=sha(REGIONAL_CHECKPOINT),
                        surface=surface, waits=[0., 1.], seeds=[1, 2, 3],
                        stop_check_from_s=.2, stop_timeout_s=3., optimizer_updates=0)
        if not folder.exists():
            # 六例与索引一起发布。中途退出时下次从该存档重做。
            with TemporaryDirectory(dir=output) as work:
                recording = Path(work)/'recording'
                recording.mkdir()
                rows = []
                for wait in protocol['waits']:
                    for seed in protocol['seeds']:
                        rows.append(native_trial(checkpoint, surface, wait, seed,
                            recording/f'wait-{wait:g}-seed-{seed}.npz',
                            stop_check_from_s=.2, stop_timeout_s=3.))
                write(recording/'cases.json', dict(protocol=protocol, cases=rows))
                recording.rename(folder)
        cache = read(folder/'cases.json')
        if cache['protocol'] != protocol:
            raise ValueError(f'原生缓存协议或模型不同，请使用新输出目录 {folder}')
        rows = cache['cases']
        cases = [(r['t_to_up_s'], r['seed']) for r in rows
                 if r['iterations'] == tick and r['surface'] == surface]
        if len(rows) != 6 or sorted(cases) != [(w, s) for w in protocol['waits'] for s in protocol['seeds']]:
            raise ValueError(f'原生六例不完整 {folder}')
        for wait, seed in cases:
            with np.load(folder/f'wait-{wait:g}-seed-{seed}.npz') as trace:
                if not np.isfinite(trace['data']).all():
                    raise ValueError(f'原生轨迹存在非有限值 {folder}, wait={wait}, seed={seed}')
        return rows


    def stair_scores(folder, digest):
        protocol = read(folder/'protocol.json')
        audit = read(folder/'audit/audit.json')
        expected = dict(backend='mujoco_warp_gpu', source_sha256=digest, seconds=20.,
                        command_height_m=.35, high_speed=True, settle_s=0., ramp_s=0.,
                        optimizer_updates=0, friction=[.4, .8, 1.2], max_approach_speed=3.,
                        action_delay_steps=[15]*48, sensor_delay_steps=[15]*48)
        if (any(protocol[k] != v for k, v in expected.items()) or not audit['passed']
                or not audit['trace_hashes_and_metrics_recomputed'] or audit['cases'] != 48):
            raise ValueError(f'GPU 存档、协议或轨迹审计不匹配 {folder}')
        metrics = read(folder/'metrics.json')
        cases = protocol['cases']
        if len(cases) != 48 or len(metrics) != 48 or any(
                any(row[k] != v for k, v in case.items()) for case, row in zip(cases, metrics)):
            raise ValueError(f'GPU 工况与评分不匹配 {folder}')
        target = [r for r in metrics if r['height'] == .2 and r['speed'] == 2.]
        expected_cases = {(a, m) for a in (0., -10., 10.) for m in (.4, .8, 1.2)}
        if (len(target) != 9 or {r['id'] for r in target} !=
                {f'forward_h0.200_v2.00_a{a:+.0f}_mu{m:.2f}' for a, m in expected_cases}):
            raise ValueError(f'200 mm 固定速度九例不完整 {folder}')
        durations = []
        peaks = []
        for row in target:
            if row['task_score']['passed']:
                durations.append(row['valid_duration_s'])
            case = row['id']
            path = folder/'traces'/f'{case}.npz'
            if sha(path) != protocol['trace_sha256'][case]:
                raise ValueError(f'轨迹指纹不符 {path}')
            with np.load(path) as tr:
                # 沿用 v11 审计，避开刚松开前进键时仍以约 2 m/s 行驶的制动瞬间。
                zero = tr['valid'] & (tr['command'][:, :2] == 0).all(1)
                ticks = np.flatnonzero(zero)
                if ticks.size:
                    window = slice(ticks[0]+50, ticks[0]+200)
                    if zero[window].sum() == 150:
                        peaks.append(float(np.linalg.norm(tr['linear_world'][window, :2], axis=1).max()))
        return dict(passed=len(durations), durations_s=durations, peak_cases=len(peaks),
                    median_peak_m_s=float(np.median(peaks)) if peaks else None)


    def score_native(rows):
        results = []
        for r in rows:
            first = r['first_start']['sustained_1_9_onset_s'] if r['walk_settled'] else None
            stop = r['stop_observation_s'] if first is not None and r['stopped_before_restart'] else None
            restart = r['restart']['sustained_1_9_onset_s'] if stop is not None else None
            results.append(dict(wait_s=r['t_to_up_s'], seed=r['seed'], walk_settled=r['walk_settled'],
                first_s=first, stop_s=stop, restart_s=restart, peak_vx_m_s=r['first_start']['peak_vx_m_s']))
        return results


    def summary(tick, gpu, native):
        cases = score_native(native)
        return dict(iterations=tick, stairs=gpu, flat=cases,
                    all_passed=gpu['passed'] == 9 and all(r['restart_s'] is not None for r in cases))


    def timing(values, total):
        if not values:
            return f'0/{total}'
        if min(values) == max(values):
            return f'{len(values)}/{total} · {min(values):.2f}'
        return f'{len(values)}/{total} · {min(values):.2f}–{max(values):.2f}'


    def table(rows):
        lines = ['用时单位为秒。登台从场景开始计至成功回合结束。平地起步、再起步计至首个连续 0.10 s 达速窗口的起点；'
                 '停稳计至首个连续 0.20 s 达标窗口的终点。六例均留在分母中。',
                 '', '| 存档 | 登台停车 | 首次起步 | 停稳 | 再起步 | 零速峰值中位数 m/s | 三项全过 |',
                 '|---|---|---|---|---|---|---|']
        for row in rows:
            stair, flat = row['stairs'], row['flat']
            cells = [row['iterations'], timing(stair['durations_s'], 9)]
            for key, prereq in [('first_s', None), ('stop_s', 'first_s'), ('restart_s', 'stop_s')]:
                value = timing([r[key] for r in flat if r[key] is not None], 6)
                missing = sum(r[prereq] is None for r in flat) if prereq else 0
                cells.append(value + (f'（{missing}例前提不成立）' if missing else ''))
            peak = stair['median_peak_m_s']
            cells.extend([f'{peak:.3f}（{stair["peak_cases"]}/9）' if peak is not None else '—',
                          '是' if row['all_passed'] else '—'])
            lines.append('| ' + ' | '.join(map(str, cells)) + ' |')
        failed = [(row['iterations'], r) for row in rows for r in row['flat'] if r['first_s'] is None]
        if failed:
            lines.extend(['', '首次起步未通过的工况，峰值取首次 2.50 秒行驶段。', '',
                          '| 存档 | 等待 s | 种子 | 行驶峰值 m/s | 停稳 | 再起步 |',
                          '|---|---|---|---|---|---|'])
            for tick, r in failed:
                peak = r['peak_vx_m_s']
                speed = '—' if peak is None else f'{peak:.4f}'
                lines.append(f"| {tick} | {r['wait_s']:g} | {r['seed']} | {speed} | 前提不成立 | 前提不成立 |")
        return '\n'.join(lines)+'\n'


    def run(log_dir, output, reuse_stairs=None):
        checkpoints = sorted((p for p in log_dir.glob('model_*.pt')
                              if re.fullmatch(r'model_\d+', p.stem) and int(p.stem[6:]) % 100 == 0),
                             key=lambda p: int(p.stem[6:]))
        if not checkpoints:
            raise ValueError(f'未找到百轮 model_<轮数>.pt 存档 {log_dir}')
        output.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        results = []
        for checkpoint in checkpoints:
            tick = int(checkpoint.stem[6:])
            digest = sha(checkpoint)
            native = native_cases(checkpoint, output)
            folder = output/f'stair-{tick}'
            if not folder.exists():
                prior = reuse_stairs/folder.name if reuse_stairs else None
                if prior and prior.is_dir():
                    gpu = stair_scores(prior, digest)
                    folder.symlink_to(os.path.relpath(prior.resolve(), output.resolve()), target_is_directory=True)
                else:
                    with TemporaryDirectory(dir=output) as work:
                        recording = Path(work)/folder.name
                        stairs(checkpoint, recording, time.time()+1800)
                        gpu = stair_scores(recording, digest)
                        recording.rename(folder)
            else:
                gpu = stair_scores(folder, digest)
            results.append(dict(checkpoint_sha256=digest, **summary(tick, gpu, native)))
        # 仅在全目录完成后发布汇总；中断后可复用已完成的单项。
        with TemporaryDirectory(dir=output) as work:
            scratch = Path(work)
            write(scratch/'checkpoints.json', dict(checkpoints=results, optimizer_updates=0))
            (scratch/'checkpoints.md').write_text(table(results))
            for name in ('checkpoints.json', 'checkpoints.md'):
                (scratch/name).replace(output/name)
        return results

    parser = argparse.ArgumentParser(description=review_checkpoints.__doc__)
    parser.add_argument('--log-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-stairs', type=Path, help='已有 stair-<轮数> GPU 审计目录的父目录')
    args = parser.parse_args()
    print(table(run(args.log_dir, args.output, args.reuse_stairs)))


def review_contact_effect():
    """Recheck frozen v7 GPU evidence and paired flat results; no physics or learning."""
    import math

    import imageio.v2 as imageio
    import numpy as np

    from .diagnose_reverse import summarize
    from .evaluate import score

    ROOT = Path(__file__).resolve().parents[3]


    from scripts.agent.shared.files import sha256 as sha


    def compare(old, new):
        """跨主机三角函数允许微小舍入差；布尔判定、字段和样本必须完全相同。"""
        if isinstance(old, dict):
            assert old.keys() == new.keys()
            return max((compare(old[key], new[key]) for key in old), default=0.)
        if isinstance(old, list):
            assert len(old) == len(new)
            return max((compare(a, b) for a, b in zip(old, new)), default=0.)
        if isinstance(old, float):
            assert math.isclose(old, new, rel_tol=1e-6, abs_tol=1e-5), (old, new)
            return abs(old - new)
        assert old == new, (old, new)
        return 0.


    def main():
        parser = argparse.ArgumentParser(review_contact_effect.__doc__)
        parser.add_argument('--recording', type=Path, required=True)
        parser.add_argument('--input-manifest', type=Path, required=True)
        parser.add_argument('--checkpoint', type=Path, required=True)
        parser.add_argument('--baseline', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        expected = json.loads(args.input_manifest.read_text())['files']
        # 复算前确认评分实现仍是远程训练时封存的版本。
        sources = ['scripts/agent/fudan_ppo_step/diagnose_reverse.py',
                   'scripts/agent/fudan_ppo_step/evaluate.py', 'scripts/agent/motion/assess.py']
        assert all(sha(ROOT / name) == expected[name] for name in sources)
        evidence = args.recording / 'evidence'
        protocols, metrics, roundoff = [], [], []
        for name, checkpoint in [('baseline', args.baseline), ('candidate', args.checkpoint)]:
            folder = evidence / name
            protocol = json.loads((folder / 'protocol.json').read_text())
            audit = json.loads((evidence / f'audit-{name}' / 'audit.json').read_text())
            assert audit['passed'] and protocol['optimizer_updates'] == 0
            assert protocol['all_networks_unchanged'] and protocol['all_finite']
            assert protocol['source_sha256'] == sha(checkpoint)
            assert sha(folder / 'source_diagnose_reverse.py') == protocol['script_sha256']
            step = protocol['recipe']['step']
            rows = []
            for case in protocol['cases']:
                path = folder / 'traces' / (case['id'] + '.npz')
                assert sha(path) == protocol['trace_sha256'][case['id']]
                with np.load(path, allow_pickle=False) as trace:
                    row = summarize(case, trace)
                    if case['height'] > 0:
                        row['task_score'] = score(dict(id=case['id'], mode='up', height=case['height']),
                            trace, duration=protocol['seconds'], max_approach_speed=protocol['max_approach_speed'],
                            allow_temporary_support=step.get('allow_temporary_support', False),
                            landing_clearance_m=step.get('landing_clearance_m', .45))
                rows.append(row)
            roundoff.append(compare(json.loads((folder / 'metrics.json').read_text()), rows))
            protocols.append(protocol)
            metrics.append(rows)
        assert protocols[0]['cases'] == protocols[1]['cases']
        assert protocols[0]['recipe'] == protocols[1]['recipe']
        assert protocols[0]['source_fingerprint'] == protocols[1]['source_fingerprint']
        differences = []
        for case in protocols[0]['cases']:
            with np.load(evidence / 'baseline/traces' / (case['id'] + '.npz')) as old, \
                 np.load(evidence / 'candidate/traces' / (case['id'] + '.npz')) as new:
                delta = float(np.abs(old['initial'] - new['initial']).max())
            differences.append(dict(id=case['id'], height_m=case['height'], max_abs=delta,
                                    within_tolerance=delta < 2e-6))
        groups = []
        for height in sorted({r['height'] for r in metrics[0] if r['height'] > 0}):
            group = dict(height_m=height)
            for name, rows in zip(('baseline', 'candidate'), metrics):
                selected = [r for r in rows if r['height'] == height]
                group[name] = dict(total=len(selected), landed=sum(r['landed'] for r in selected),
                    task_passed=sum(r['task_score']['passed'] for r in selected),
                    strict_parked=sum(r['parked'] for r in selected),
                    online_parked=sum(r['stop_reason'] == 'parked' for r in selected))
            groups.append(group)
        flat = json.loads((args.recording / 'local-flat-acceptance/acceptance.json').read_text())
        baseline = json.loads((args.recording / 'local-baseline-acceptance/acceptance.json').read_text())
        for name, local in [('flat47', flat), ('baseline-flat47', baseline)]:
            remote = json.loads((evidence / name / 'acceptance/acceptance.json').read_text())
            roundoff.append(compare(remote['samples'], local['samples']))
            assert local['cohort_sha256'] == remote['cohort_sha256']
            runtime = json.loads((evidence / name / 'runtime-audit.json').read_text())
            assert runtime['passed'] and runtime['optimizer_updates'] == 0 and runtime['complete_traces'] == 47
        assert flat['total'] == baseline['total'] == 47
        assert flat['cohort_sha256'] == baseline['cohort_sha256']
        videos = []
        for folder in sorted(evidence.glob('video-*')):
            media = json.loads((folder / 'media.json').read_text())
            video = folder / 'replay-1x.mp4'
            assert sha(video) == media['video_sha256']
            with imageio.get_reader(video) as reader:
                assert reader.get_meta_data()['fps'] == media['fps']
                frames = sum(1 for _ in reader)
            assert frames == media['frames']
            videos.append(dict(directory=folder.name, case=media['case'], frames=frames,
                               duration_s=media['duration_s'], full_decode_passed=True))
        result = dict(evidence_verified=True, groups=groups, initial_tolerance=2e-6,
            numeric_recompute_tolerance=dict(relative=1e-6, absolute=1e-5,
                max_abs_difference=max(roundoff), discrete_decisions_exact=True),
            initial_differences=differences, all_initials_within_tolerance=all(r['within_tolerance'] for r in differences),
            flat_before=baseline['technical_passed'], flat_after=flat['technical_passed'],
            flat_total=47, flat_comparison=flat['comparison'], videos=videos,
            physics_steps=0, model_forwards=0, optimizer_updates=0, full_task_accepted=False,
            scope='Paired forward 20/50/200mm, three speeds/angles/frictions; not full stair matrix or arena acceptance.')
        with args.output.open('x') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        print(json.dumps(dict(groups=groups, flat_before=result['flat_before'], flat_after=result['flat_after'],
                             all_initials_within_tolerance=result['all_initials_within_tolerance']), ensure_ascii=False))

    main()


def review_fast_effect():
    """Bind paired high-speed GPU recordings, original walking regression and decoded videos; no learning."""
    import imageio.v2 as imageio
    import numpy as np


    from scripts.agent.shared.files import sha256 as sha


    def write(path,value):
        path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


    def main():
        parser=argparse.ArgumentParser(review_fast_effect.__doc__);parser.add_argument('--recording',type=Path,required=True)
        parser.add_argument('--report-initial-mismatches',action='store_true',
            help='Retain and report initial-condition tolerance failures; never treats them as passed pairing')
        args=parser.parse_args();root=args.recording
        protocols=[json.loads((root/name/'protocol.json').read_text()) for name in ('baseline','candidate')]
        assert protocols[0]['cases']==protocols[1]['cases']
        for name,protocol in zip(('baseline','candidate'),protocols):
            audit_name='audit-baseline-final' if name=='baseline' else 'audit-candidate'
            assert json.loads((root/audit_name/'audit.json').read_text())['passed']
            assert protocol['high_speed'] and protocol['max_approach_speed']==3.
            assert protocol['command_height_m']==.35 and protocol['settle_s']==protocol['ramp_s']==0.
            assert protocol['all_networks_unchanged'] and protocol['optimizer_updates']==0
            assert sha(Path(protocol['source_checkpoint']))==protocol['source_sha256']
        difference=0.;ray_misses=[0,0];first_contacts=[];initial_differences=[]
        for case in protocols[0]['cases']:
            starts=[]
            for index,(name,protocol) in enumerate(zip(('baseline','candidate'),protocols)):
                path=root/name/'traces'/(case['id']+'.npz')
                assert sha(path)==protocol['trace_sha256'][case['id']]
                with np.load(path) as trace:
                    starts.append(trace['initial'])
                    valid=trace['valid'].astype(bool);n=int(valid.sum())
                    assert n>0 and valid[:n].all() and not valid[n:].any()
                    ray_misses[index]+=int(not trace['terrain_valid'][:n].all())
                    if case['height']==.2 and case['angle']==0 and case['friction']==.8:
                        # 高速从t=0直接接近，首接触统计不能跳过原低速诊断的1s静止窗。
                        force=trace['force'][:n].reshape(-1,2);side=trace['side_sub'][:n].reshape(-1).astype(bool)
                        tt=(np.arange(len(force))+1)*.001;event=np.flatnonzero((force>1).any(-1)|side)
                        first=float(tt[event[0]]) if len(event) else None
                        v=np.repeat(trace['linear_world'][:n],10,axis=0)
                        window=(tt>=first-.2)&(tt<=first-.05) if first is not None else np.zeros(len(tt),bool)
                        first_contacts.append(dict(model=name,case=case['id'],command_speed_m_s=case['speed'],first_contact_s=first,
                            precontact_horizontal_speed_m_s=float(np.linalg.norm(v[window,:2],axis=-1).mean()) if window.any() else None,
                            nonwheel_peak_N=force.max(0).tolist()))
            delta=float(abs(starts[0]-starts[1]).max());difference=max(difference,delta)
            initial_differences.append(dict(case=case['id'],height=case['height'],max_abs_difference=delta,
                                           within_predeclared_tolerance=delta<2e-6))
        # 保留未达到初态比较门槛的样本，不放宽门槛；目标200mm另列。
        target_pairing=all(row['within_predeclared_tolerance'] for row in initial_differences if row['height']==.2)
        if not args.report_initial_mismatches:assert target_pairing
        metrics=[json.loads((root/name/'metrics.json').read_text()) for name in ('baseline','candidate')]
        groups=[]
        for height in sorted({r['height'] for r in metrics[0] if r['height']>0}):
            selected=[[r for r in rows if r['height']==height] for rows in metrics]
            groups.append(dict(height_m=height,cases=len(selected[0]),
                landed_before=sum(r['landed'] for r in selected[0]),landed_after=sum(r['landed'] for r in selected[1]),
                task_passed_before=sum(r['task_score']['passed'] for r in selected[0]),
                task_passed_after=sum(r['task_score']['passed'] for r in selected[1])))
        flat=json.loads((root/'flat47/acceptance/acceptance.json').read_text())
        assert flat['total']==47 and len(flat['comparison']['retained'])+len(flat['comparison']['regressed'])==47
        videos=[]
        for name in ('candidate','baseline'):
            folder=root/f'video-{name}-200mm-clear';path=folder/'replay-1x.mp4'
            media=json.loads((folder/'media.json').read_text());reader=imageio.get_reader(path)
            frames=sum(1 for _ in reader);reader.close()
            assert frames==media['frames'] and sha(path)==media['video_sha256']
            videos.append(dict(model=name,frames=frames,duration_s=frames/media['fps'],video_sha256=sha(path)))
        by_speed=[]
        for height in sorted({r['height'] for r in metrics[0] if r['height']>0}):
            for speed in sorted({r['speed'] for r in metrics[0] if r['height']==height}):
                selected=[[r for r in rows if r['height']==height and r['speed']==speed] for rows in metrics]
                by_speed.append(dict(height_m=height,command_speed_m_s=speed,cases=len(selected[0]),
                    landed_before=sum(r['landed'] for r in selected[0]),landed_after=sum(r['landed'] for r in selected[1]),
                    task_passed_before=sum(r['task_score']['passed'] for r in selected[0]),
                    task_passed_after=sum(r['task_score']['passed'] for r in selected[1])))
        write(root/'review.json',dict(passed=True,groups=groups,by_speed=by_speed,first_contacts=first_contacts,
            initial_max_abs_difference=difference,missing_terrain_cases_before_after=ray_misses,
            initial_comparison_tolerance=2e-6,initial_differences=initial_differences,
            all_initials_within_tolerance=all(row['within_predeclared_tolerance'] for row in initial_differences),
            target_200mm_pairing_passed=target_pairing,
            initial_mismatches_reported_without_waiver=args.report_initial_mismatches,
            flat_passed=flat['technical_passed'],flat_total=47,flat_comparison=flat['comparison'],videos=videos,
            optimizer_updates=0,new_physics_steps=0,full_task_accepted=False,
            case_grid=dict(cases_per_model=len(protocols[0]['cases']),
                heights_m=sorted({c['height'] for c in protocols[0]['cases'] if c['height']>0}),
                command_speeds_m_s=sorted({c['speed'] for c in protocols[0]['cases']}),
                angles_deg=sorted({c['angle'] for c in protocols[0]['cases']}),
                frictions=sorted({c['friction'] for c in protocols[0]['cases']})),
            scope='Frozen direct-command forward platform cases in the recorded case_grid, .35m height, nominal parameters,15ms delays; not full randomized or low-speed acceptance.'))
        print(json.dumps(dict(groups=groups,first_contacts=first_contacts,flat_passed=flat['technical_passed'],videos=videos),ensure_ascii=False))

    main()


def review_fixed200_turn_effect():
    """离线复核4200轮GPU证据、初态配对与1倍速视频；不推进物理。"""
    import subprocess

    import numpy as np


    from scripts.agent.shared.files import sha256 as sha


    def write(path,value):
        with path.open('x') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


    def review(root):
        from scripts.agent.motion.acceptance import compare_baseline
        from .review_final3200 import pair,detail
        assert json.loads((root/'execution.json').read_text())['passed']
        receipt=json.loads((root/'input-receipt.json').read_text())
        results={};protocols={}
        for model in ('3200','4200'):
            folder=root/f'stairs-{model}'
            p=json.loads((folder/'protocol.json').read_text());protocols[model]=p
            assert p['source_sha256']==receipt['checkpoints'][model]==sha(p['source_checkpoint'])
            assert p['all_finite'] and p['all_networks_unchanged'] and p['optimizer_updates']==0
            assert json.loads((folder/'audit/audit.json').read_text())['passed']
            metrics=json.loads((folder/'metrics.json').read_text())
            for case in p['cases']:
                assert sha(folder/'traces'/(case['id']+'.npz'))==p['trace_sha256'][case['id']]
            chosen=[r for r in metrics if r['height']>0]
            turns=json.loads((root/f'turns-{model}/acceptance.json').read_text())
            turn_metrics=json.loads((root/f'turns-{model}/metrics.json').read_text())
            assert json.loads((root/f'turns-{model}/receipt.json').read_text())['checkpoint_sha256']==receipt['checkpoints'][model]
            for row in turn_metrics:
                assert sha(root/f'turns-{model}/traces'/(row['id']+'.npz'))==row['trace_sha256']
            results[model]=dict(stairs_total=len(chosen),stairs_landed=sum(r['landed'] for r in chosen),
                stairs_full_parked=sum(r['task_score']['passed'] for r in chosen),
                stairs_strict_parked=sum(r['parked'] for r in chosen),
                by_speed=[dict(speed=v,total=len(batch),full_parked=sum(r['task_score']['passed'] for r in batch))
                    for v in (.3,1.,2.5) for batch in [[r for r in chosen if r['speed']==v]]],
                turns=[dict(height=h,category=category,total=len(batch),passed=sum(r['passed'] for r in batch),
                    yaw_mae_mean=float(np.mean([r['yaw_mae'] for r in batch])))
                    for h in (.26,.35) for category in ('spin','turn','zero')
                    for batch in [[r for r in turn_metrics if r['height']==h and r['id'].startswith(category+'_')]]],
                turn_details=turn_metrics,
                stair_details=[detail(folder,case,next(r for r in metrics if r['id']==case['id']))
                               for case in p['cases'] if case['height']>0])
            protocols['turn'+model]=turns
        pairing=pair(root/'stairs-3200',root/'stairs-4200',protocols['3200'],protocols['4200'])
        turn_comparison=compare_baseline(protocols['turn4200'],protocols['turn3200'])['comparison']
        old={r['id']:r for r in results['3200']['stair_details']}
        new={r['id']:r for r in results['4200']['stair_details']}
        flat=json.loads((root/'flat47/acceptance/acceptance.json').read_text())
        assert flat['total']==47 and json.loads((root/'flat47/runtime-audit.json').read_text())['passed']
        # 将已采集的27例交统一入口，保留完整矩阵缺测标记。
        p=protocols['4200'];folder=root/'stairs-4200'
        samples=[dict(id=c['id'],mode='up',height=c['height'],speed=c['speed'],
            angle_deg=c['angle'],friction=c['friction'],reverse=False) for c in p['cases'] if c['height']>0]
        cohort=hashlib.sha256()
        for sample in samples:
            with np.load(folder/'traces'/(sample['id']+'.npz')) as trace:
                initial=trace['initial'].copy();initial[:3]-=trace['origin'];cohort.update(initial.tobytes())
            cohort.update(np.array(sample['friction'],dtype=np.float32).tobytes())
        write(folder/'step-protocol.json',dict(task='fudan_ppo_step',backend='mujoco_warp_gpu',samples=samples,
            duration_s=20.,dt=.01,recipe=p['recipe'],checkpoint_sha256=receipt['checkpoints']['4200'],
            cohort_sha256=cohort.hexdigest(),trace_sha256=p['trace_sha256'],source_fingerprint=p['source_fingerprint'],
            source_protocol_sha256=sha(folder/'protocol.json'),optimizer_updates=0))
        write(root/'flat47/gpu/step-policy-receipt.json',dict(checkpoint_sha256=receipt['checkpoints']['4200'],
            optimizer_updates=0,source_plan_sha256=sha(root/'flat47/plan.json')))
        repository=Path(__file__).resolve().parents[3]
        with (root/'unified-acceptance.log').open('x') as stream:
            subprocess.run([str(repository/'scripts/mjlab.sh'),'accept','--task','fudan_ppo_step',
                '--recording',str(folder),'--output',str(root/'unified-acceptance'),
                '--flat-recording',str(root/'flat47/gpu'),'--flat-baseline',
                str(repository/'artifacts/fudan_ppo_step/20261117-v7-effect200-01/evidence/baseline-flat47/gpu')],
                cwd=repository,stdout=stream,stderr=subprocess.STDOUT,check=True)
        unified=json.loads((root/'unified-acceptance/acceptance.json').read_text())
        assert unified['technical_passed']==results['4200']['stairs_full_parked']
        assert not unified['step_matrix_complete'] and not unified['full_task_accepted']
        result=dict(evidence_verified=True,models=results,stair_pairing=pairing,turn_comparison=turn_comparison,
            stairs_lost=[key for key,row in old.items() if row['full_parked'] and not new[key]['full_parked']],
            stairs_gained=[key for key,row in old.items() if not row['full_parked'] and new[key]['full_parked']],
            flat_passed=flat['technical_passed'],flat_total=47,flat_comparison=flat['comparison'],
            flat_cohort_sha256=flat['cohort_sha256'],optimizer_updates=0,
            full_task_accepted=False,not_tested=['randomized_full_population','full_downstairs_matrix','full_arena','hardware'])
        write(root/'review.json',result)
        print(json.dumps(dict(models={key:{k:v for k,v in val.items() if k not in ('stair_details','turn_details')}
                             for key,val in results.items()},flat_passed=flat['technical_passed'],
                             stair_initials_matched=pairing['all_initials_matched']),ensure_ascii=False))


    def video(root,case):
        import imageio.v2 as imageio
        import mujoco
        from PIL import Image,ImageDraw
        from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
        output=root/'video-turn';output.mkdir(exist_ok=False)
        panels=[]
        try:
            for model in ('3200','4200'):
                folder=root/f'turns-{model}'
                mj=mujoco.MjModel.from_binary_path(str(folder/'fixtures/model.mjb'))
                disable_model_sameframe_shortcuts(mj)
                mj.vis.global_.offwidth=640;mj.vis.global_.offheight=480
                data=mujoco.MjData(mj);cam=mujoco.MjvCamera()
                cam.distance=1.6;cam.azimuth=90.;cam.elevation=-45.
                with np.load(folder/'traces'/(case+'.npz')) as saved:trace={k:saved[k] for k in saved.files}
                panels.append((model,mj,data,cam,trace,mujoco.Renderer(mj,width=640,height=480)))
            path=output/'turn-1x.mp4';fps=25;frames=375
            with imageio.get_writer(path,fps=fps,codec='libx264',quality=7,macro_block_size=None) as writer:
                for frame in range(frames):
                    t=frame/fps;canvas=Image.new('RGB',(1280,480),'#18212b')
                    for col,(label,mj,data,cam,tr,renderer) in enumerate(panels):
                        i=min(len(tr['qpos'])-1,round(t/.01));k=min(len(tr['time'])-1,round(t/.001))
                        data.qpos[:]=tr['qpos'][i];mujoco.mj_kinematics(mj,data)
                        cam.lookat[:]=data.qpos[:3]+[0.,0.,.05]
                        renderer.update_scene(data,camera=cam)
                        panel=Image.fromarray(renderer.render());pen=ImageDraw.Draw(panel)
                        pen.rectangle((0,0,640,64),fill='#18212b')
                        pen.text((8,5),f'STEP {label} | GPU replay 1x | h=0.35m | t={t:.2f}s',fill='white')
                        pen.text((8,25),f'yaw cmd={0.5 if t<7 else 0.:.2f}, actual={tr["angular_body"][k,2]:+.2f} rad/s',fill='white')
                        canvas.paste(panel,(640*col,0))
                    writer.append_data(np.asarray(canvas))
                    if frame in (0,150,374):canvas.save(output/f'key-{frame:03d}.png')
            with imageio.get_reader(path) as reader:
                assert reader.get_meta_data()['fps']==fps and sum(1 for _ in reader)==frames
            write(output/'media.json',dict(video_sha256=sha(path),frames=frames,fps=fps,duration_s=15.,
                case=case,trace_sha256={model:sha(root/f'turns-{model}/traces'/(case+'.npz')) for model in ('3200','4200')},
                physics_steps=0,optimizer_updates=0))
        finally:
            for panel in panels:panel[-1].close()


    def media(root):
        import imageio.v2 as imageio
        rows=[]
        for folder,filename in (('video-turn','turn-1x.mp4'),('video-stair','replay-1x.mp4')):
            meta=json.loads((root/folder/'media.json').read_text());path=root/folder/filename
            assert sha(path)==meta['video_sha256']
            with imageio.get_reader(path) as reader:
                assert reader.get_meta_data()['fps']==meta['fps']
                count=sum(1 for _ in reader)
            assert count==meta['frames']
            if folder=='video-turn':
                for model,digest in meta['trace_sha256'].items():
                    assert sha(root/f'turns-{model}/traces'/(meta['case']+'.npz'))==digest
            else:
                assert sha(root/'stairs-4200/traces'/(meta['case']+'.npz'))==meta['trace_sha256']
            rows.append(dict(file=str(path),frames=count,fps=meta['fps'],full_decode_passed=True))
        write(root/'media-audit.json',dict(passed=True,videos=rows,physics_steps=0,optimizer_updates=0))

    parser=argparse.ArgumentParser(review_fixed200_turn_effect.__doc__)
    parser.add_argument('mode',choices=('review','video','media'))
    parser.add_argument('--recording',type=Path,required=True)
    parser.add_argument('--case',default='spin_v+0_y+0.5_h0.35')
    args=parser.parse_args()
    if args.mode=='review':review(args.recording)
    elif args.mode=='video':video(args.recording,args.case)
    else:media(args.recording)


def review_small_yaw():
    """5200轮结束后执行GPU回归，保留4200基线，不自动换模。"""
    import subprocess

    import numpy as np

    from .launch_training import ROOT, PYTHON, sha, write
    from .prepare_small_yaw import SOURCE_SHA

    BASELINE=ROOT/'artifacts/fudan_ppo_step/20261118-v8-effect4200-01'


    def compare(old, new):
        from scripts.agent.motion.acceptance import compare_baseline
        old_turn=json.loads((old/'turns/acceptance.json').read_text())
        new_turn=json.loads((new/'turns/acceptance.json').read_text())
        turns=compare_baseline(new_turn,old_turn)['comparison']
        new_rows=json.loads((new/'turns/metrics.json').read_text())
        old_rows={r['id']:r for r in json.loads((old/'turns/metrics.json').read_text())}
        focus=[dict(id=r['id'],command=r['yaw'],actual_yaw=r['actual_yaw_mean'],
            old_yaw_mae=old_rows[r['id']]['yaw_mae'],yaw_mae=r['yaw_mae'],passed=r['passed'])
            for r in new_rows if r['height']==.35 and r['vx']==0 and abs(r['yaw']) in (.5,1.)]
        assert sorted(r['command'] for r in focus)==[-1.,-.5,.5,1.]
        flat=json.loads((new/'flat47/acceptance/acceptance.json').read_text())
        assert flat['total']==47 and len(flat['comparison']['retained'])+len(flat['comparison']['regressed'])==47
        left,right=old/'stairs',new/'stairs'
        p,q=[json.loads((folder/'protocol.json').read_text()) for folder in (left,right)]
        for key in ('cases','seconds','command_height_m','high_speed','max_approach_speed',
                    'action_delay_steps','sensor_delay_steps','friction'):
            assert p[key]==q[key],key
        initial_max=0.
        for case in p['cases']:
            traces=[folder/'traces'/(case['id']+'.npz') for folder in (left,right)]
            for path,protocol in zip(traces,(p,q)):
                assert sha(path)==protocol['trace_sha256'][case['id']]
            with np.load(traces[0]) as a,np.load(traces[1]) as b:
                initial_max=max(initial_max,float(abs(a['initial']-b['initial']).max()))
        assert initial_max<2e-6
        a,b=[{r['id']:r for r in json.loads((folder/'metrics.json').read_text()) if r['height']==.2}
             for folder in (left,right)]
        assert a.keys()==b.keys() and len(a)==27 and sum(r['task_score']['passed'] for r in a.values())==24
        lost=[key for key in a if a[key]['task_score']['passed'] and not b[key]['task_score']['passed']]
        strict_lost=[key for key in a if a[key]['parked'] and not b[key]['parked']]
        eligible=not lost and not turns['regressed'] and not flat['comparison']['regressed'] and all(
            r['passed'] and r['yaw_mae']<=.10 for r in focus)
        return dict(candidate_eligible_on_this_subset=eligible,full_task_accepted=False,
            focused_turns=focus,old_turn_regressions=turns['regressed'],initial_max=initial_max,
            stair_regressions=lost,strict_stair_regressions_diagnostic=strict_lost,
            stair_passed=sum(r['task_score']['passed'] for r in b.values()),stair_total=27,
            flat_passed=flat['technical_passed'],flat_regressions=flat['comparison']['regressed'],optimizer_updates=0)


    def monitor(run,output,deadline):
        from .check import source_fingerprint
        output.mkdir(parents=True,exist_ok=False)
        state=output/'status.json'
        budget=json.loads((run/'budget.json').read_text())
        assert (budget['initial_iterations'],budget['iterations'],budget['num_envs'])==(4200,5200,4096)
        write(state,dict(status='waiting_for_5200'))
        try:
            while time.time()<deadline:
                path=run/'status.json'
                if path.exists():
                    try:status=json.loads(path.read_text())
                    except json.JSONDecodeError:status={}
                    if status.get('status')=='completed':break
                    if status.get('status')=='failed':raise RuntimeError(status)
                time.sleep(20)
            else:raise TimeoutError('Waiting for training audit timed out')
            assert source_fingerprint()==budget['source_fingerprint'], 'Evaluation source changed since training launch'
            audit=json.loads((run/'training-audit.json').read_text());checkpoint=Path(audit['checkpoint'])
            assert audit['passed'] and audit['iterations']==5200 and sha(checkpoint)==audit['checkpoint_sha256']
            for folder in ('turns','stairs'):
                assert json.loads((BASELINE/f'{folder}-4200/protocol.json').read_text())[
                    'checkpoint_sha256' if folder=='turns' else 'source_sha256']==SOURCE_SHA
            old=output/'baseline';old.mkdir()
            for folder in ('turns','stairs'):
                (old/folder).symlink_to(BASELINE/f'{folder}-4200',target_is_directory=True)
            write(state,dict(status='evaluating',checkpoint=str(checkpoint),optimizer_updates=0))
            end=time.time()+1800
            def run_check(name,argv):
                with (output/f'{name}.log').open('x') as stream:
                    subprocess.run(argv,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                        check=True,timeout=max(1,end-time.time()))
            for mode in ('turns','stairs'):
                run_check(mode,[str(PYTHON),'-m','scripts.agent.fudan_ppo_step.evaluate_fixed200_turn_effect',
                    mode,'--checkpoint',str(checkpoint),'--output',str(output/mode),'--deadline',str(end)])
            run_check('flat47',[str(PYTHON),'-m','scripts.agent.fudan_ppo_step.inspect_training',
                'flat','--run',budget['log_dir'],'--checkpoint',str(checkpoint),'--output',str(output/'flat47')])
            run_check('accept',[str(ROOT/'scripts/mjlab.sh'),'accept','--task','fudan_ppo_walk',
                '--recording',str(output/'flat47/gpu'),'--output',str(output/'flat47/acceptance'),
                '--baseline',str(BASELINE/'flat47/acceptance/acceptance.json')])
            assert json.loads((output/'stairs/audit/audit.json').read_text())['passed']
            assert json.loads((output/'flat47/runtime-audit.json').read_text())['passed']
            assert sha(checkpoint)==audit['checkpoint_sha256'] and source_fingerprint()==budget['source_fingerprint']
            result=compare(old,output)
            write(output/'review.json',dict(checkpoint_sha256=audit['checkpoint_sha256'],**result))
            write(state,dict(status='evaluated',**result))
        except Exception as exc:
            write(state,dict(status='failed',error=repr(exc),restarted_training=False))
            raise

    p=argparse.ArgumentParser(review_small_yaw.__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True)
    args=p.parse_args();monitor(args.run.resolve(),args.output.resolve(),args.deadline)
