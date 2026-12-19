"""从 v11 的 5700 轮完整迁移，验证 v13 零速奖励、平地转向采样及三类对齐统计。"""
import argparse
import copy
import math
from pathlib import Path
from unittest.mock import patch

import torch
from mjlab.utils.lab_api.math import quat_apply
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import FudanStepCfg, SYMMETRIC_RECIPE, recipe_record
from .launch_training import ROOT, sha, write
from .remote_training import same_state

SOURCE = ROOT/'logs/mjlab/fudan_ppo_step/20261119_restart_v11_4096_resume5200_to6200_01/model_5700.pt'
SOURCE_SHA = '48dc6db7287a8aa683a82ba5411bf1e10dddcd7d4e259c8b32f922130a7091f4'


def prepare(output):
    assert sha(SOURCE) == SOURCE_SHA
    saved = torch.load(SOURCE, map_location='cpu', weights_only=False)
    assert saved['task'] == 'fudan_ppo_step' and not saved['partial_update']
    assert (saved['iterations'], saved['num_envs'], saved['transitions']) == (5700, 4096, 5700*4096*48)
    assert saved['primary_updates'] == saved['encoder_updates'] == 114000
    before = saved['training_recipe']
    assert before == recipe_record(FudanStepCfg())
    expected = copy.deepcopy(before)
    assert expected['step'].pop('restart_stable_s') == .20
    expected['step'].update(version=SYMMETRIC_RECIPE, restart_pause_s=[1.5, 3.], flat_spawn_yaw_deg=0.,
        flat_boundary_timeout=True, down_lane_until_edge=True, traversing_requires_motion_command=True,
        zero_vx_nominal_state_scale=-1., flat_turn_of_non_restart_probability=.4,
        flat_spin_yaw_magnitude=[.5, 1.5], flat_drive_turn_yaw_magnitude=[.3, .6])
    assert expected == recipe_record(FudanStepCfg(SYMMETRIC_RECIPE))
    old, new = before['step'], expected['step']
    diff = {key: dict(before=old.get(key), after=new.get(key)) for key in sorted(old.keys() | new.keys())
            if old.get(key) != new.get(key)}
    migration = dict(source=str(SOURCE), source_sha256=SOURCE_SHA, previous_migration=saved.get('recipe_migration'),
        before_recipe=before, after_recipe=expected, physical_episodes_reinitialized=True, learning_state_reset=False)
    output.mkdir(parents=True, exist_ok=False)
    path = output/'resume5700_symmetric_wait_turn.pt'
    derived = dict(saved, training_recipe=expected, recipe_migration=migration)
    torch.save(derived, path)
    restored = torch.load(path, map_location='cpu', weights_only=False)
    assert same_state(derived, restored)
    preserved = sorted(saved.keys() - {'training_recipe', 'recipe_migration'})
    assert all(same_state(saved[key], restored[key]) for key in preserved)
    write(output/'v11-v13-diff.json', diff)
    write(output/'migration.json', dict(migration, passed=True, derived_sha256=sha(path), unchanged_keys=preserved,
        num_envs=4096, iterations=5700, transitions=saved['transitions'], primary_updates=114000, encoder_updates=114000, optimizer_updates=0))


@torch.no_grad()
def check_turn_sampling(env):
    ids = torch.arange(env.num_envs, device=env.device)
    flat = env.modes == 0
    step = env.cfg.step
    resamples = 512
    commands, modes, stops = [], [], []
    for _ in range(resamples):
        env.resample(ids)
        commands.append(env.commands.clone())
        modes.append(env.command_mode.clone())
        stops.append(env.stop_command_step.clone())
    commands, modes, stops = map(torch.stack, (commands, modes, stops))
    speed, yaw, height = commands.unbind(-1)
    waiting = modes == env.WAIT_TO_START
    assert env.cfg.rewards.scales['tracking_ang_vel'] == 1.
    assert not hasattr(step, 'focus_yaw_reward_multiplier')
    assert (yaw[:, ~flat] == 0).all()
    assert (speed[:, ~flat] == torch.where(waiting[:, ~flat], 0., 2.)).all()
    assert not waiting[:, env.modes == 2].any()
    assert ((speed[waiting] == 0.) & (yaw[waiting] == 0.)).all()
    ordinary = flat & ~waiting
    turn = yaw != 0.
    assert not (turn & ~ordinary).any() and (modes[turn] == 0).all()
    spin = turn & (speed == 0.)
    drive_turn = turn & (speed == 2.)
    assert torch.equal(spin | drive_turn, turn)
    heights = {}
    signed_ranges = {}
    target_tall = getattr(step, 'flat_turn_height_probability', .5)
    for name, mask, (low, high) in (('spin', spin, step.flat_spin_yaw_magnitude),
                                    ('drive_turn', drive_turn, step.flat_drive_turn_yaw_magnitude)):
        values = yaw[mask]
        assert (values > 0).any() and (values < 0).any()
        assert ((values.abs() >= low) & (values.abs() <= high)).all()
        tall = height[mask].eq(.35)
        low_stance = (height[mask] >= .22) & (height[mask] <= .30)
        assert tall.any() and low_stance.any() and (tall | low_stance).all()
        heights[name] = float(tall.float().mean())
        signed_ranges[name] = [float(values.min()),float(values.max())]
        if hasattr(step, 'flat_turn_height_probability'):
            assert abs(heights[name]-target_tall) < .085
            # 均匀抽样不要求恰好抽到端点，两侧须实际接近配置上限。
            assert float(values.min()) < -high+.05 and float(values.max()) > high-.05
            assert abs(float((values>0).float().mean())-.5) < .10
    assert ((modes == 1) & ordinary & ~turn).any()
    assert ((modes == 2) & ordinary & (stops <= 500)).any()
    long_cruise = (modes == 2) & ordinary & (stops == round(step.flat_cruise_s/env.dt))
    assert long_cruise.any() and (speed[long_cruise] == 2.).all() and (yaw[long_cruise] == 0.).all()
    share = float(turn.sum()/ordinary.sum())
    spin_share = float(spin.sum()/turn.sum())
    wait_share = float(waiting[:, flat].float().mean())
    assert abs(share-step.flat_turn_of_non_restart_probability)<.06 and abs(spin_share-.5)<.08 and abs(wait_share-.5)<.06
    env.reset()
    return dict(resamples=resamples, flat_wait_fraction=wait_share, turn_of_non_restart_fraction=share,
        spin_of_turn_fraction=spin_share, turn_fraction_all_envs=float(turn.float().mean()),
        spin_fraction_all_envs=float(spin.float().mean()), drive_turn_fraction_all_envs=float(drive_turn.float().mean()),
        spin_abs_yaw_range=[float(yaw[spin].abs().min()), float(yaw[spin].abs().max())],
        drive_turn_abs_yaw_range=[float(yaw[drive_turn].abs().min()), float(yaw[drive_turn].abs().max())],
        signed_yaw_ranges=signed_ranges, tall_fraction_by_turn=heights,
        tall_fraction_all_turns=float(height[turn].eq(.35).float().mean()),
        stairs_yaw_zero=True, flat_stand_and_stop_and_cruise_preserved=True, turn_reward_scale=1.)


@torch.no_grad()
def check_symmetric(env, runner):
    env.reset()
    up = (env.modes == 1).nonzero().flatten()
    flat = (env.modes == 0).nonzero().flatten()
    wait, approach, parked = up[:3]
    rest, drive, clipped, invalid = flat[:4]
    zero = torch.stack((wait, parked, rest))
    env.commands[:, :2] = 0.
    env.commands[torch.stack((approach, drive)), 0] = 2.
    env.crossed.zero_()
    env.crossed[parked] = True
    edge = env.env.scene.env_origins[:, 0]+env.cfg.step.approach_distance[1]
    env.position = env.position.clone()
    env.position[up, 0] = edge[up]+.4
    env.position[wait, 0] = edge[wait]-1.2
    env.position[approach, 0] = edge[approach]-.3
    env.linear[:, 2] = .2
    env.gravity[:, 0] = .2
    env.gravity[:, 1] = .1
    env.height = env.commands[:, 2]-.02
    env.ray_failed.zero_()
    env.ray_failed[invalid] = True
    # 在机体系构造两侧髋到轮的方向，包含普通错腿和触及截断的错腿。
    data = env.env.sim.data
    legs = torch.zeros_like(data.xpos[:, env.wheel_ids])
    angles = torch.full_like(env.height, .60)
    angles[clipped] = 1.4
    legs[:, :, 2] = -.25
    legs[:, 0, 0] = .25*angles.tan()
    quat = env.robot.data.root_link_quat_w
    directions = quat_apply(quat[:, None].expand(-1, 2, -1).reshape(-1, 4), legs.reshape(-1, 3))
    data.xpos[:, env.wheel_ids] = data.xanchor[:, env.hip_ids]+directions.reshape_as(legs)
    _, terms = env.reward()
    def check(value, expected):
        torch.testing.assert_close(value, torch.full_like(value, expected), atol=1e-6, rtol=1e-5)
    dt = env.dt
    stronger = max(-dt, env.cfg.step.zero_vx_nominal_state_scale * .60**2 * dt)
    check(terms['nominal_state'][zero], stronger)
    check(terms['nominal_state'][drive], -.1*.60**2*dt)
    check(terms['nominal_state'][clipped], -dt)
    normal_turn = hasattr(env.cfg.step, 'flat_turn_height_probability')
    spin_yaw = 2. if normal_turn else .5
    drive_yaw = 1. if normal_turn else .5
    for sign in (-1., 1.):
        env.commands[rest, 1] = sign*spin_yaw
        env.commands[drive, 1] = sign*drive_yaw
        _, turning = env.reward()
        check(turning['nominal_state'][rest], stronger)
        check(turning['nominal_state'][drive], -.1*.60**2*dt)
    env.commands[rest, 1] = spin_yaw
    env.commands[clipped, 1] = spin_yaw
    _, spinning = env.reward()
    check(spinning['nominal_state'][clipped], -dt)
    env.commands[rest, 1] = 0.
    check(terms['lin_vel_z'][zero], -2*.2**2*dt)
    check(terms['orientation'][zero], -10*(.2**2+.1**2)*dt)
    check(terms['orientation'][approach], -10*.1**2*dt)
    check(terms['base_height'][zero], math.exp(-.02**2/env.cfg.rewards.height_sigma)*dt)
    for name in ('nominal_state', 'base_height', 'base_height_enhance', 'lin_vel_z'):
        check(terms[name][approach], 0.)
    check(terms['reference_motion'][zero], 0.)
    assert all(term[invalid] == 0 for term in terms.values())
    # 原配方增强项的权重为零，临时赋非零值以独立检验掩码。
    with patch.dict(env.cfg.rewards.scales, base_height_enhance=1.):
        _, probe = env.reward()
        check(probe['base_height_enhance'][wait], math.expm1(-.02**2/(10*env.cfg.rewards.height_sigma))*dt)
        check(probe['base_height_enhance'][approach], 0.)

    # 每桶一个已满 75 拍的样本；74 拍的其他样本不应混入均值。
    indices = torch.stack((rest, wait, parked))
    env.zero_command_ticks.fill_(74)
    env.zero_command_ticks[indices] = 75
    local = torch.zeros_like(data.xpos[:, 0])
    local[:, 1] = .4
    local[indices, 0] = local.new_tensor([.03, -.12, .04])
    data.xpos[:, env.wheel_ids[0]] = data.xpos[:, env.wheel_ids[1]]+quat_apply(quat, local)
    env.align_totals.zero_()
    env._record_alignment()
    runner.log_task_metrics()
    runner.writer.flush()
    events = EventAccumulator(str(runner.log_dir)).Reload()
    measured = {}
    for bucket, dx in zip(('flat', 'pre_step', 'crossed'), (.03, .12, .04)):
        for field, expected in [('samples', 1), ('wheel_dx_m', dx), ('aligned_fraction', float(dx <= .05))]:
            key = f'Align/{bucket}_{field}'
            measured[key] = events.Scalars(key)[-1].value
            assert math.isclose(measured[key], expected, abs_tol=2e-6), key
    assert not env.align_totals.any()
    env.reset()
    return dict(zero_vx_symmetric=True, in_place_spin_uses_stronger_penalty=True,
                tested_zero_vx_scale=env.cfg.step.zero_vx_nominal_state_scale, tested_spin_yaw_rad_s=spin_yaw, moving_traversal_free=not hasattr(env.cfg.step, 'handoff_s'), near_edge_parking_checked=True,
                height_enhance_mask_checked=True, clipped_and_invalid_checked=True, tensorboard=measured)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
