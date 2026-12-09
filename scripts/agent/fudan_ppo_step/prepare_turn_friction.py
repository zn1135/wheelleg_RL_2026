"""Migrate v13 5800 to v14 and verify Warp friction at both bounds."""
import argparse
import copy
from pathlib import Path
import time

import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import (
    FRICTION_RECIPE, SYMMETRIC_RECIPE, FudanStepCfg, recipe_record,
)
from .launch_training import ROOT, sha, write
from .remote_training import same_state

SOURCE = ROOT/'logs/mjlab/fudan_ppo_step/20261204_v13_symmetric_wait_turn_5700_to6700_01/model_5800.pt'
SOURCE_SHA = '59d4c896f30bce41696c2ec2afce91c799065819c8a30678a32ba81fffbc8e80'


def prepare(output):
    assert sha(SOURCE) == SOURCE_SHA
    saved = torch.load(SOURCE, map_location='cpu', weights_only=False)
    assert saved['task'] == 'fudan_ppo_step' and not saved['partial_update']
    assert (saved['iterations'], saved['num_envs'], saved['transitions']) == (5800, 4096, 5800*4096*48)
    assert saved['primary_updates'] == saved['encoder_updates'] == 116000
    for key in ('optimizer_state_dict', 'encoder_optimizer_state_dict'):
        assert {int(item['step']) for item in saved[key]['state'].values()} == {116000}
    before = saved['training_recipe']
    assert before == recipe_record(FudanStepCfg(SYMMETRIC_RECIPE))
    expected = copy.deepcopy(before)
    expected['domain_rand'].update(friction_range=[.4,.95], ground_friction_range=[.4,.95])
    expected['step'].update(version=FRICTION_RECIPE, zero_vx_nominal_state_scale=-2.5,
        flat_turn_of_non_restart_probability=.45, flat_spin_yaw_magnitude=[.5,2.],
        flat_drive_turn_yaw_magnitude=[.5,1.2], flat_turn_height_probability=.75)
    assert expected == recipe_record(FudanStepCfg(FRICTION_RECIPE))
    diff = {f'{section}.{key}': dict(before=before[section].get(key), after=expected[section].get(key))
            for section in ('domain_rand','step')
            for key in sorted(before[section].keys() | expected[section].keys())
            if before[section].get(key) != expected[section].get(key)}
    migration = dict(source=str(SOURCE), source_sha256=SOURCE_SHA, previous_migration=saved.get('recipe_migration'),
        before_recipe=before, after_recipe=expected, physical_episodes_reinitialized=True, learning_state_reset=False)
    output.mkdir(parents=True, exist_ok=False)
    path = output/'resume5800_turn_friction.pt'
    torch.save(dict(saved, training_recipe=expected, recipe_migration=migration), path)
    restored = torch.load(path, map_location='cpu', weights_only=False)
    assert same_state(restored['training_recipe'], expected) and same_state(restored['recipe_migration'], migration)
    unchanged = sorted(saved.keys() - {'training_recipe','recipe_migration'})
    assert restored.keys() == saved.keys()
    for key in unchanged:
        assert same_state(restored[key], saved[key]), key
    write(output/'v13-v14-diff.json', diff)
    write(output/'migration.json', dict(migration, passed=True, derived_sha256=sha(path), unchanged_keys=unchanged,
        num_envs=4096, iterations=5800, transitions=saved['transitions'], primary_updates=116000,
        encoder_updates=116000, optimizer_updates=0))


def check_random_friction(env, frames):
    bounds = env.cfg.domain_rand.ground_friction_range
    assert bounds == env.cfg.domain_rand.friction_range
    low, high = bounds
    values = env.env._fudan_parameters['friction']
    assert ((values>=low-1e-6)&(values<=high+1e-6)).all()
    hits = [frame for frame in frames if frame['contacts']]
    worlds = set().union(*(set(frame['contact_worlds']) for frame in hits))
    assert worlds == set(range(env.num_envs))
    actual = [min(frame['contact_range'][0] for frame in hits), max(frame['contact_range'][1] for frame in hits)]
    assert low-1e-6 <= actual[0] < actual[1] <= high+1e-6
    error = max(frame['max_error'] for frame in hits)
    assert error < 1e-6
    return dict(configured_range=bounds, sampled_range=[float(values.min()),float(values.max())],
                sampled_distinct_values=int(values.unique().numel()), warp_contact_range=actual,
                worlds_with_contacts=len(worlds), contacts=sum(frame['contacts'] for frame in hits),
                max_contact_parameter_error=error)


@torch.inference_mode()
def check_friction_endpoints(cfg, deadline):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.env import StepEnv
    from .check import contact_friction

    rows = []
    for endpoint in cfg.domain_rand.ground_friction_range:
        probe_cfg = copy.deepcopy(cfg)
        probe_cfg.domain_rand.ground_friction_range = [endpoint,endpoint]
        probe_cfg.domain_rand.friction_range = [endpoint,endpoint]
        env = StepEnv(20, cfg=probe_cfg, randomized=True, seed=716)
        try:
            env.reset()
            action = torch.zeros_like(env.action.raw_action)
            frames = []
            worlds = set()
            for _ in range(60):
                if time.time() >= deadline:
                    raise TimeoutError('Fixed friction GPU probe exceeded deadline')
                env.step(action, auto_reset=False, resample=False)
                result = contact_friction(env, include_range=True)
                frames.append(result)
                worlds.update(result['contact_worlds'])
                if len(worlds)==env.num_envs:
                    break
            row = check_random_friction_endpoint(env, frames, worlds, endpoint)
            rows.append(row)
        finally:
            env.close()
    return rows


def check_random_friction_endpoint(env, frames, worlds, endpoint):
    assert worlds == set(range(env.num_envs))
    assert not env.contacts.capacity_overflow.any()
    values = env.env._fudan_parameters['friction']
    assert float((values-endpoint).abs().max()) < 1e-6
    actual = [frame['contact_range'] for frame in frames if frame['contacts']]
    low, high = min(bounds[0] for bounds in actual), max(bounds[1] for bounds in actual)
    error = max(abs(low-endpoint), abs(high-endpoint))
    assert error < 1e-6
    return dict(endpoint=endpoint, sample_parameter=float(values[0]), warp_contact_range=[low,high],
        worlds_with_contacts=len(worlds), physics_steps=int(env.contacts.total_ticks),
        max_endpoint_error=error, max_contact_parameter_error=max(frame['max_error'] for frame in frames),
        capacity_overflow=False, optimizer_updates=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
