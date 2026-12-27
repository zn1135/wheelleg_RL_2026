"""只读核验本轮 Kaggle 从零训练与 G4 续训的权重、预热、更新次数和时间上限。"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

from ct_mjlab.supermimic_walk6000 import CAUSAL_CONTRACT
from ct_mjlab.supermimic_walk6000.stage2 import CLEAN_CONTRACT
from ct_mjlab.utils.reward_yaml import load_reward_section


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path, hashes, *, resumed=False):
    assert digest(path) == hashes[path.name]
    data = torch.load(path, map_location='cpu', weights_only=True)
    assert data['contract'] == CLEAN_CONTRACT and data['world_contract'] == CAUSAL_CONTRACT
    assert data['support_cfg'] == load_reward_section('supermimic_walk6000', 'support')
    assert data['collector'] is None and data['world_init'] is None and data['warm_error'] is None
    cfg = data['args']
    assert cfg['clean_baseline'] and cfg['clean_low_cmd'] and cfg['privileged_critic']
    assert not (cfg['init_world'] or cfg['init_walk6000_actor'] or cfg['collector_mix'] or cfg['collector_mix_min'])
    assert cfg['actor_updates'] == 2000 and cfg['seconds'] == (2404 if resumed else 5400)
    assert cfg['resume'] == ('stage2_1000.pt' if resumed else None)
    assert cfg['num_envs'] == 4096 and cfg['buffer_steps'] == 256 and cfg['batch'] == 512 and cfg['horizon'] == 24
    assert cfg['seed'] == 71 and cfg['world_updates'] == 4 and cfg['wm_only_iters'] == (0 if resumed else 800)
    actor, world = data['actor_updates'], data['world_updates']
    assert data['critic_updates'] == actor <= cfg['actor_updates']
    assert world == data['warmup_updates'] + actor * cfg['world_updates']
    for key in ('actor', 'critic', 'world'):
        assert all(torch.isfinite(t).all() for t in data[key].values())
        opt = data['optimizers'][key]
        updates = data[key + '_updates']
        if not updates:
            assert not opt['state']
            continue
        assert set(opt['state']) == set(opt['param_groups'][0]['params'])
        for slot in opt['state'].values():
            assert slot['step'].item() == updates
            assert torch.isfinite(slot['exp_avg']).all() and torch.isfinite(slot['exp_avg_sq']).all()
    return data


def identical(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def scalars(run, first, end):
    events = EventAccumulator(str(run), size_guidance={'scalars': 0}).Reload()
    metrics = {}
    for tag in events.Tags()['scalars']:
        rows = events.Scalars(tag)
        values = np.array([row.value for row in rows])
        assert np.isfinite(values).all()
        if tag == 'stage2/collector_mix':
            assert (values == 0.).all()
        if tag == 'stage2/max_abs_action':
            assert values.max() <= 3.
        metrics[tag] = dict(count=len(rows), first_step=rows[0].step, last_step=rows[-1].step,
                            first_mean=values[:10].mean(), last_mean=values[-10:].mean(), maximum=values.max())
    if first == 1:
        assert metrics['warmup/world']['count'] == 800
    else:
        assert 'warmup/world' not in metrics
    for key in ('world', 'actor', 'critic', 'collector_mix'):
        m = metrics['stage2/' + key]
        assert m['first_step'] == first and m['last_step'] == end and m['count'] == end - first + 1
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kaggle', type=Path, required=True)
    p.add_argument('--g4', type=Path, required=True)
    p.add_argument('--experiment', type=Path, required=True)
    args = p.parse_args()
    output = args.experiment / 'audit.json'
    if output.exists() or not __debug__:
        p.error('Use a new output path and enable assertions')
    torch.set_num_threads(1)
    t4, g4 = args.experiment / 'kaggle', args.experiment / 'g4'
    receipt = json.loads((t4 / 'checks/receipt.json').read_text())
    assert receipt['phase'] == 'handoff' and receipt['handoff_actor'] == 1000 and receipt['exit_code'] == -2
    assert receipt['training_started'] and receipt['check_aligned'] and receipt['check_repairs']
    assert receipt['input_sha256'] == digest(args.experiment / 'dataset/walk-input.bin')
    assert digest(t4 / 'source.sha256') == digest(g4 / 'source.sha256') == digest(args.experiment / 'source.sha256')
    for base, prefix in [(t4, 'check_'), (g4, '')]:
        for name in ('aligned', 'repairs'):
            pre = json.loads((base / 'checks' / (prefix + name + '.json')).read_text())
            assert pre['passed'] and pre['adam_updates'] == 0
        assert pre['physical']['transitions'] == 409600
    t4_sha = receipt['models']
    start, warm, handoff = [check(args.kaggle / n, t4_sha) for n in ('initial.pt', 'warmup.pt', 'stage2_1000.pt')]
    assert start['transitions'] == start['actor_updates'] == start['world_updates'] == 0
    assert warm['actor_updates'] == 0 and warm['world_updates'] == 3200
    assert handoff['actor_updates'] == 1000 and handoff['world_updates'] == 7200
    assert warm['transitions'] == 4096 * (32 + 800) and handoff['transitions'] == 4096 * (32 + 800 + 1000)
    for key in ('actor', 'critic'):
        assert identical(start[key], warm[key]) and not identical(start[key], handoff[key])
    assert not identical(start['world'], warm['world'])
    for k in ('inputs.count', 'targets.count'):
        assert start['world'][k].item() == 0
    assert (g4 / 'exit.code').read_text().strip() == '0'
    text = (g4 / 'continue.log').read_text()
    assert 'stage2_1000.pt: OK' in text and 'G4_TRAINING_COMPLETE' in text
    assert t4_sha['stage2_1000.pt'] in (g4 / 'continue.sh').read_text()
    g4_sha = {}
    for line in (g4 / 'output.sha256').read_text().splitlines():
        sha, filename = line.split('  ', 1)
        assert digest(args.g4 / Path(filename).name) == sha
        g4_sha[Path(filename).name] = sha
    final = check(args.g4 / 'final.pt', g4_sha, resumed=True)
    cfg, updates = final['args'], final['actor_updates']
    assert final['warmup_updates'] == 3200 and updates > 1000
    assert all(cfg[k] == handoff['args'][k] for k in cfg if k not in ('resume', 'wm_only_iters', 'seconds', 'log_dir'))
    assert torch.equal(final['order'], handoff['order'])
    assert all(not identical(final[k], handoff[k]) for k in ('actor', 'world', 'critic'))
    counts = {}
    for count in range(500, updates + 1, 500):
        resume = count > 1000
        saved = check((args.g4 if resume else args.kaggle) / f'stage2_{count}.pt',
                      g4_sha if resume else t4_sha, resumed=resume)
        assert saved['actor_updates'] == count
        if count == updates:
            assert all(identical(saved[k], final[k]) for k in ('actor', 'world', 'critic'))
        counts[count] = saved['world_updates']
    t4_log = (t4 / 'checks/training.log').read_text()
    elapsed = re.findall(r'^actor=(\d+) elapsed=([\d.]+)s', t4_log, re.M)
    assert elapsed[-1][0] == '1000'
    t4_time = float(elapsed[-1][1])
    # 跨机交接时将存档后至进程停机核验的整个区间也保守扣除。
    handoff_time = receipt['stopped_time'] - receipt['checkpoint_time']
    match = re.search(r'finished actor=(\d+) elapsed=([\d.]+)s', text)
    assert match and int(match[1]) == updates and 0 < float(match[2]) <= cfg['seconds']
    assert updates == cfg['actor_updates'] or float(match[2]) > cfg['seconds'] - 120
    assert 0 <= handoff_time and t4_time + handoff_time + cfg['seconds'] <= 5400
    assert final['transitions'] in [4096 * (64 + 800 + updates + i) for i in (0, 1)]
    result = dict(scratch_verified=True, handoff_verified=True, budget_verified=True,
                  source_sha256=digest(g4 / 'source.sha256'), t4_seconds=t4_time,
                  handoff_allowance_seconds=handoff_time, g4_seconds=float(match[2]),
                  budget_used_seconds=t4_time + handoff_time + float(match[2]),
                  actor_updates=updates, critic_updates=updates, world_updates=final['world_updates'],
                  warmup_updates=warm['world_updates'], transitions=final['transitions'],
                  recorded_checkpoint_counts=counts, t4_metrics=scalars(args.kaggle, 1, 1000),
                  g4_metrics=scalars(args.g4, 1001, updates), t4_sha=t4_sha, g4_sha=g4_sha)
    with output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print({k: v for k, v in result.items() if not k.endswith(('metrics', 'sha'))})


if __name__ == '__main__':
    main()
