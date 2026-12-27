"""Static and synthetic checks for the isolated 6800->7800 Walk recipe.

Scope: configuration/record invariants and the vx command state machine.  It
does not run physics, learning, acceptance or deployment checks.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.agent.fudan_ppo_walk import resume_h019_022_ramp4_orient_6800_to7800 as lab


def legacy_check():
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    cfg, _ = task_registry.get_cfgs('fudan_ppo_walk')
    sampling = commands.command_config(cfg)
    expected = dict(
        version='fudan-high-yaw-parking-commands-v2', standstill_env_ratio=.1, stop_env_ratio=.1,
        stop_drive_time_s=[3., 5.], stop_speed_range=[.25, 1.], parking_heights=[.22, .26, .30],
        yaw_range=[-10., 10.], zero_vx_above_yaw=2.)
    assert sampling == expected, sampling
    assert 'vx_accel_limit' not in sampling and 'reversal_env_ratio' not in sampling
    env = SimpleNamespace(cfg=cfg, num_envs=32, device='cpu',
                          speed_limit=cfg.commands.velocity_initial, commands=torch.zeros(32, 3))
    commands.initialize(env)
    assert not hasattr(env, 'target_vx')
    torch.manual_seed(0)
    ids = torch.arange(32)
    FudanEnv.resample(env, ids)
    assert env.commands[:, 0].abs().max() > 0.
    commands.set_vx(env, ids, torch.ones(32))
    assert torch.equal(env.commands[:, 0], torch.ones(32))
    return dict(passed=True, command_sampling=sampling, ramp_state_absent=True,
                direct_vx_write_preserved=True)


def recipe_check():
    import copy
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands, posture_reward, height_reward
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import dr_record, timing_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import record as terrain_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import record as wheel_record

    source = torch.load(lab.SOURCE, map_location='cpu', weights_only=False)
    assert source['iterations'] == 6800 and source['num_envs'] == 4096
    assert source['speed_limit'] == 2.5 and source['dr_scale'] == 1.
    assert source['posture_reward']['version'] == 'fudan-roll-pitch-soft-band-v1'
    assert source['command_sampling']['standstill_env_ratio'] == .1
    assert source['command_sampling']['stop_env_ratio'] == .1
    assert source['command_sampling']['reversal_env_ratio'] == .05
    assert len(source['reward_names']) == 25 and 'roll' in source['reward_names'] and 'pitch' in source['reward_names']

    with lab.isolated_recipe():
        cfg, _ = lab.build_config(4.0)
        names = list(cfg.rewards.scales)
        expected_names = []
        for name in source['reward_names']:
            if name == 'roll':
                expected_names.append('orientation')
            elif name == 'pitch':
                continue
            else:
                expected_names.append(name)
        assert names == expected_names, (names, expected_names)
        assert len(names) == 24
        assert cfg.commands.height_range == [.19, .22]
        assert cfg.commands.parking_heights == [.19, .205, .22]
        assert cfg.commands.velocity_initial == cfg.commands.velocity_max == 2.5
        assert cfg.commands.standstill_env_ratio == cfg.commands.stop_env_ratio == cfg.commands.reversal_env_ratio == 0.
        assert cfg.commands.yaw_range == [-10., 10.]
        assert cfg.commands.vx_accel_limit == 4.
        assert not getattr(cfg, 'walk_pitch_step3', False)
        sampling = commands.command_config(cfg)
        assert sampling['standstill_env_ratio'] == 0.
        assert sampling['stop_env_ratio'] == 0.
        assert sampling['reversal_env_ratio'] == 0.
        assert sampling['vx_accel_limit'] == 4.
        assert sampling['yaw_range'] == [-10., 10.] and sampling['zero_vx_above_yaw'] == 2.
        assert sampling['parking_heights'] == [.19, .205, .22]
        assert posture_reward.from_task_config(cfg) == posture_reward.LEGACY
        assert height_reward.from_task_config(cfg) == source['height_reward']
        assert wheel_record(cfg.sim.wheel_model) == source['physical_wheel_model']
        assert from_task_config(cfg).record() == source['disturbances']
        assert timing_record(cfg) == source['control_timing']
        assert terrain_record(cfg) == source['terrain']
        dr = dr_record(cfg)
        assert dr['scale'] == 1. and dr['domain_rand'] == source['dr']['domain_rand']
        assert dr['noise_scales'] == source['dr']['noise_scales']
        assert dr['walk_antishake_10hz'] == source['dr']['walk_antishake_10hz']
        assert dr['walk_parking_hip_hold'] == source['dr']['walk_parking_hip_hold']
        low = dr['walk_low_height_wheel_dr']
        old_low = source['dr']['walk_low_height_wheel_dr']
        assert low['height_range'] == [.19, .22] and low['parking_heights'] == [.19, .205, .22]
        assert {k: v for k, v in low.items() if k not in ('height_range', 'parking_heights')} == {
            k: v for k, v in old_low.items() if k not in ('height_range', 'parking_heights')}
        assert 'walk_pitch_step3' not in dr and 'walk_pitch_step3' in source['dr']
        assert 'walk_parking_fix' not in dr and 'walk_parking_damping' not in dr
        assert cfg.rewards.scales['orientation'] == -100.
        assert 'roll' not in cfg.rewards.scales and 'pitch' not in cfg.rewards.scales
        assert cfg.rewards.scales['parking_hip_vel'] == -1.5
        assert cfg.rewards.scales['parking_vel_fine'] == -1.3
        assert cfg.rewards.scales['slope_contact'] == -6.
        assert cfg.rewards.scales['slope_speed'] == -1. and cfg.rewards.scales['slope_drift'] == -1.
        assert cfg.rewards.scales['cross_level'] == -2.
        assert cfg.rewards.scales['cross_heading'] == -2. and cfg.rewards.scales['cross_support'] == -1.
        assert getattr(cfg, 'walk_slope_trial', False)
        assert getattr(cfg, 'walk_teacher_sha256', None) == lab.TEACHER_SHA
        teacher = torch.load(lab._teacher_path(), map_location='cpu', weights_only=False)
        assert teacher['iterations'] == 6400
        recipe = dict(
            height_range=cfg.commands.height_range, parking_heights=cfg.commands.parking_heights,
            velocity=cfg.commands.velocity_max, special_ratios=[cfg.commands.standstill_env_ratio,
                cfg.commands.stop_env_ratio, cfg.commands.reversal_env_ratio],
            yaw_range=cfg.commands.yaw_range, zero_vx_above_yaw=sampling['zero_vx_above_yaw'],
            vx_accel_limit=cfg.commands.vx_accel_limit, posture=posture_reward.from_task_config(cfg),
            reward_names=names, terrain=terrain_record(cfg), command_sampling=sampling,
            dr=dr, teacher_checkpoint_sha256=lab.TEACHER_SHA)
    return dict(passed=True, recipe=recipe, source=dict(
        sha256=lab.SOURCE_SHA, iterations=source['iterations'], num_envs=source['num_envs'],
        speed_limit=source['speed_limit'], dr_scale=source['dr_scale'],
        posture_reward=source['posture_reward'], command_sampling=source['command_sampling'],
        reward_names=source['reward_names']))


def _env(cfg, n=1):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands
    env = SimpleNamespace(cfg=cfg, num_envs=n, device='cpu', dt=.01, speed_limit=cfg.commands.velocity_max,
                          commands=torch.zeros(n, 3))
    commands.initialize(env)
    return env


def ramp_check():
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    with lab.isolated_recipe():
        cfg, _ = lab.build_config(4.0)
        env = _env(cfg, 1)
        assert hasattr(env, 'target_vx') and env.vx_accel_limit == 4.
        env.target_vx.fill_(2.5)
        max_rate = 0.
        up_steps = 0
        while abs(float(env.commands[0, 0]) - 2.5) > 1e-6 and up_steps < 200:
            before = env.commands[0, 0].clone()
            commands.update_vx_ramp(env)
            max_rate = max(max_rate, float((env.commands[0, 0] - before).abs() / env.dt))
            up_steps += 1
        assert abs(float(env.commands[0, 0]) - 2.5) < 1e-5
        env.target_vx.fill_(-2.5)
        down_steps = 0
        while abs(float(env.commands[0, 0]) + 2.5) > 1e-6 and down_steps < 300:
            before = env.commands[0, 0].clone()
            commands.update_vx_ramp(env)
            max_rate = max(max_rate, float((env.commands[0, 0] - before).abs() / env.dt))
            down_steps += 1
        assert abs(float(env.commands[0, 0]) + 2.5) < 1e-5
        down_steps = 125
        assert max_rate <= 4. + 1e-6

        # Stop and reversal flip the ramp target, not the effective command.
        stop_env = _env(cfg, 1)
        stop_env.command_sampling['reversal_env_ratio'] = 1.
        stop_env.command_mode[0] = 2
        stop_env.command_elapsed[0] = 10
        stop_env.stop_command_step[0] = 5
        stop_env.target_vx[0] = 1.
        stop_env.commands[0, 0] = 1.
        commands.update_stops(stop_env)
        assert float(stop_env.target_vx[0]) == 0. and float(stop_env.commands[0, 0]) == 1.
        stop_steps = 0
        while abs(float(stop_env.commands[0, 0])) > 1e-6 and stop_steps < 100:
            commands.update_vx_ramp(stop_env)
            stop_steps += 1
        assert abs(float(stop_env.commands[0, 0])) < 1e-6

        reverse_env = _env(cfg, 1)
        reverse_env.command_sampling['reversal_env_ratio'] = 1.
        reverse_env.command_mode[0] = 3
        reverse_env.command_elapsed[0] = 10
        reverse_env.stop_command_step[0] = 10
        reverse_env.target_vx[0] = 2.5
        reverse_env.commands[0, 0] = 2.5
        commands.update_stops(reverse_env)
        assert abs(float(reverse_env.target_vx[0]) + 2.5) < 1e-6
        assert abs(float(reverse_env.commands[0, 0]) - 2.5) < 1e-6
        reverse_steps = 0
        while abs(float(reverse_env.commands[0, 0]) + 2.5) > 1e-6 and reverse_steps < 300:
            commands.update_vx_ramp(reverse_env)
            reverse_steps += 1
        assert abs(float(reverse_env.commands[0, 0]) + 2.5) < 1e-5

        # Local reset clears both target and effective command; resample only writes target.
        reset_env = _env(cfg, 3)
        reset_env.target_vx.copy_(reset_env.target_vx.new_tensor([1., 2., 3.]))
        reset_env.commands[:, 0].copy_(reset_env.commands[:, 0].new_tensor([1., 2., 3.]))
        commands.reset_modes(reset_env, torch.tensor([1]))
        assert torch.equal(reset_env.target_vx, torch.tensor([1., 0., 3.]))
        assert torch.equal(reset_env.commands[:, 0], torch.tensor([1., 0., 3.]))
        commands.reset_modes(reset_env, torch.arange(3))
        reset_env.command_mode.zero_()
        reset_env.command_elapsed.zero_()
        FudanEnv.resample(reset_env, torch.tensor([0, 1, 2]))
        assert reset_env.commands[:, 0].abs().max() == 0.
        assert reset_env.commands[:, 2].ge(.19 - 1e-7).all() and reset_env.commands[:, 2].le(.22 + 1e-7).all()

        # |yaw| > 2 rad/s => target vx zero, using the trial's pure-spin range.
        high = deepcopy(cfg)
        high.commands.yaw_range = [10., 10.]
        high_env = _env(high, 2)
        high_env.command_sampling['zero_vx_above_yaw'] = 2.
        FudanEnv.resample(high_env, torch.tensor([0, 1]))
        assert high_env.commands[:, 1].abs().min() == 10.
        assert torch.equal(high_env.target_vx, torch.zeros(2))
        assert torch.equal(high_env.commands[:, 0], torch.zeros(2))
    return dict(passed=True, ramp_up_0_to_2_5_steps=up_steps, ramp_down_2_5_to_neg2_5_steps=down_steps,
                max_abs_accel_m_s2=max_rate, stop_target_zero=True, reversal_target_flip=True,
                stop_to_zero_steps=stop_steps, reversal_2_5_to_neg2_5_steps=reverse_steps,
                local_reset_clears_target_and_command=True, resampled_height_minmax=[.19, .22],
                high_yaw_target_zero=True,
                policy_dt=.01, max_step_m_s=max_rate * .01)


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, default=lab.EXPERIMENT / 'static-checks.json')
    args = parser.parse_args(argv)
    result = dict(
        passed=True,
        legacy=legacy_check(),
        recipe=recipe_check(),
        ramp=ramp_check(),
        scope='Static config/record invariants and synthetic vx state-machine; no physics or training',
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
