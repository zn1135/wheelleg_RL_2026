"""只读核对第 2000 步和第 3500 步两次续训的输入、预检、优化器、曲线与预算。"""
import argparse
import json
from pathlib import Path
import re

import torch

from ct_mjlab.supermimic_walk6000.stage2 import CAUSAL_CONTRACT, CLEAN_CONTRACT, HEIGHT_CONTRACT
from ct_mjlab.utils.reward_yaml import load_reward_section
from scripts.agent.supermimic_walk6000.audit_scratch import digest, identical, scalars


def verify_model(path, start, count):
    data = torch.load(path, map_location='cpu', weights_only=True)
    initial = start['actor_updates']
    height = initial == 3500
    assert initial in (2000, 3500) and start['contract'] == CLEAN_CONTRACT
    assert data['contract'] == (HEIGHT_CONTRACT if height else CLEAN_CONTRACT)
    if height:
        assert data['height_start_cfg'] == load_reward_section('supermimic_walk6000', 'height_start')
    assert data['world_contract'] == start['world_contract'] == CAUSAL_CONTRACT
    assert list(data['layout'].items()) == list(start['layout'].items())
    assert data['support_cfg'] == start['support_cfg'] == load_reward_section('supermimic_walk6000', 'support')
    assert data['stability_cfg'] == load_reward_section('supermimic_walk6000', 'stability')
    assert torch.equal(data['order'], start['order'])
    assert data['collector'] is None and data['world_init'] is None and data['warm_error'] is None
    assert data['actor_updates'] == data['critic_updates'] == count
    assert data['warmup_updates'] == start['warmup_updates'] == 3200
    assert data['world_updates'] == start['world_updates'] + (count - initial) * 4
    expected = start['transitions'] + (count - initial + 32) * 4096
    assert data['transitions'] == expected or (path.name == 'final.pt' and data['transitions'] == expected + 4096)
    cfg = data['args']
    assert cfg['resume'] == f'stage2_{initial}.pt' and cfg['actor_updates'] == initial + 2000 and cfg['seconds'] == 3600
    assert cfg['wm_only_iters'] == 0 and cfg['world_updates'] == 4 and cfg['save_interval'] == (125 if height else 250)
    assert cfg.get('height_start', False) == height
    assert cfg['actor_lr'] == (1.5e-5 if height else 4e-5) and cfg['exploration_std'] == .1 and cfg['batch'] == 2048
    allowed = ('resume', 'actor_updates', 'seconds', 'log_dir', 'save_interval', 'actor_lr', 'exploration_std', 'batch', 'height_start')
    assert all(v == start['args'][k] for k, v in cfg.items() if k not in allowed)
    for name in ('actor', 'world', 'critic'):
        assert not identical(data[name], start[name])
        assert all(torch.isfinite(x).all() for x in data[name].values())
        opt = data['optimizers'][name]
        assert opt['param_groups'][0]['lr'] == (cfg['actor_lr'] if name == 'actor' else start['optimizers'][name]['param_groups'][0]['lr'])
        assert set(opt['state']) == set(opt['param_groups'][0]['params'])
        for state in opt['state'].values():
            assert state['step'].item() == data[name + '_updates']
            assert torch.isfinite(state['exp_avg']).all() and torch.isfinite(state['exp_avg_sq']).all()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, required=True)
    args = parser.parse_args()
    root, run = args.experiment, args.run
    if not __debug__ or (root/'audit.json').exists():
        parser.error('Use a new output with assertions enabled')
    torch.set_num_threads(1)
    g4 = root/'g4'
    initial_sha = digest(args.initial)
    initial = {
        'a69fe82f237d41c101a9bc48b7ff510265a55aa84206fb6974f372d2d04f8860': 2000,
        'aba8a59237e44bc2c8d78e336ad4d00e783b1adef0d25de9bfdffb6b5c4b9cff': 3500,
    }[initial_sha]
    start = torch.load(args.initial, map_location='cpu', weights_only=True)
    assert start['actor_updates'] == initial and start['world_updates'] == 3200 + initial * 4
    assert (g4/'exit.code').read_text().strip() == (g4/'checks/exit.code').read_text().strip() == '0'
    assert digest(root/'source.sha256') == digest(g4/'source.sha256')
    for line in (root/'source.sha256').read_text().splitlines():
        sha, filename = line.split('  ', 1)
        assert digest(root/'verified-source'/filename) == sha
    reports = ([root/'pre/verify01/height.json', g4/'checks/height.json'] if initial == 3500 else
               [root/'pre/local03/check_stability.json', g4/'checks/stability.json'])
    for path in reports:
        pre = json.loads(path.read_text())
        assert pre['passed'] and pre['adam_updates'] == 0 and pre['checkpoint_sha256'] == initial_sha
        if initial == 3500:
            assert pre['height_start_cfg'] == load_reward_section('supermimic_walk6000', 'height_start')
            assert pre['replay']['weights_and_adam_equal'] and pre['replay']['action_max_error'] < 2.e-5
            for trial in ('immediate','rest_to_drive'):
                assert pre[trial]['ground'] == 0 and pre[trial]['completed'] == pre[trial]['height_within_30mm'] == 512
        else:
            assert pre['stability'] == load_reward_section('supermimic_walk6000', 'stability')
    assert 'Blackwell' in pre['device']
    for name in ('aligned', 'repairs'):
        pre = json.loads((g4/'checks'/(name + '.json')).read_text())
        assert pre['passed'] and pre['adam_updates'] == 0
    assert pre['physical']['transitions'] == 409600
    log = (g4/'continue.log').read_text()
    assert 'G4_TRAINING_COMPLETE' in log and 'G4_READY' in log and f'stage2_{initial}.pt: OK' in log
    match = re.search(r'finished actor=(\d+) elapsed=([\d.]+)s', log)
    count, elapsed = int(match[1]), float(match[2])
    assert initial < count <= initial + 2000 and 0 < elapsed <= 3600
    assert count == initial + 2000 or elapsed > 3480
    hashes = {}
    for line in (g4/'output.sha256').read_text().splitlines():
        sha, filename = line.split('  ', 1)
        assert Path(filename).parent == run and digest(Path(filename)) == sha
        hashes[Path(filename).name] = sha
    final = verify_model(run/'final.pt', start, count)
    interval = final['args']['save_interval']
    for step in range(initial + interval, count + 1, interval):
        name = f'stage2_{step}.pt'
        assert name in hashes
        model = verify_model(run/name, start, step)
        if step == count:
            assert all(identical(model[k], final[k]) for k in ('actor','critic','world'))
    assert 'final.pt' in hashes and all(f.name in hashes for f in run.iterdir() if f.is_file())
    report = dict(initial_sha256=initial_sha, source_sha256=digest(root/'source.sha256'),
                  initial_actor=initial, initial_world=start['world_updates'], actor=count, critic=final['critic_updates'],
                  world=final['world_updates'], added_actor=count-initial, added_world=final['world_updates']-start['world_updates'],
                  transitions=final['transitions'], added_transitions=final['transitions']-start['transitions'],
                  elapsed=elapsed, budget_ok=True, resume_ok=True, output_hashes=hashes,
                  metrics=scalars(run, initial + 1, count))
    with (root/'audit.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print({k:v for k,v in report.items() if k not in ('metrics','output_hashes')})


if __name__ == '__main__':
    main()
