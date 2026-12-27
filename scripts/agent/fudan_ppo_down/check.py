"""Down gate comparison, physics check and PPO capacity without optimizer updates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
from unittest.mock import PropertyMock, patch

import mujoco
import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_down.config import (
    PROFILE, TASK, V4_RECIPE, V14_SOURCE, V14_SOURCE_SHA, FudanDownCfg, recipe_record,
)
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale, timing_record
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from .measure_arena_lip_drop import ROOT

DOWN = PROFILE.parent
SRC = ROOT / 'mjlab_training/src/ct_mjlab'


def source_fingerprint():
    # Bind training to the checked Down implementation and the shared runtime dependencies.
    paths = [*DOWN.glob('*.py'), PROFILE, SRC / 'scripts/train.py', SRC / 'envs/chuanliantui/direct_can.py',
        SRC / 'envs/chuanliantui/tasks.py', SRC / 'rsl_rl/runners/fudan_on_policy_runner.py',
        SRC / 'rsl_rl/algorithms/fudan_ppo.py', SRC / 'rsl_rl/algorithms/symmetry.py',
        *(SRC / 'envs/chuanliantui/fudan_ppo_walk').glob('*.py'),
        *(SRC / 'envs/chuanliantui/fudan_ppo_step').glob('*.py'),
        *(ROOT / "resources/robots/chuanliantui_new_1/mjlab").glob("*.xml"),
        *(ROOT / "resources/robots/chuanliantui_new_1/mjlab").glob("wheel*.json"),
        Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def weight_sha(policy):
    digest = hashlib.sha256()
    for name, value in policy.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def check_geometry(env):
    model = env.env.sim.mj_model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    terrain_body = model.body('terrain').id
    rgba = model.geom_rgba.copy()
    model.geom_rgba[model.geom_bodyid != terrain_body, 3] = 0.
    profile = env.cfg.down.profile
    rows = []
    try:
        for column in (1, 2):
            for level, shape in enumerate(env.cfg.down.levels()):
                low, lip, drop, depth = shape
                spawn = env.terrain.terrain_origins[level, column].cpu().numpy()
                approach = low + drop - lip
                thickness = profile['lip_thickness_m'] if lip else 0.
                distance = profile['approach_length_m'] - .22 if column == 1 else .64
                edge = float(spawn[0]) + thickness + distance
                y = float(spawn[1])
                floor_edge = edge+depth
                samples = [('spawn', spawn[0], y, approach),
                    ('approach', edge-thickness-.005, y, approach),
                    ('edge_inside', edge-.005, y, low+drop),
                    ('edge_outside', edge+.005, y, low),
                    ('second_edge_apron', floor_edge-.005, y, low),
                    ('second_edge_floor', floor_edge+.005, y, 0.),
                    ('flat_extension', floor_edge+env.cfg.down.floor_extension_m, y, 0.)]
                for dy in (-.5, .5):
                    samples.extend([('apron_flank', floor_edge-.005, y+dy, low),
                                    ('ground_flank', floor_edge+.005, y+dy, 0.)])
                for name, x, yy, expected in samples:
                    origin = np.array([x, yy, 2.])
                    dist = mujoco.mj_ray(model, data, origin, np.array([0., 0., -1.]), groups, True, -1, None)
                    assert dist >= 0 and abs(2. - dist - expected) <= .002, (column, level, name, dist, expected)
                    rows.append(dict(level=level, spawn_column=column, point=name, z_m=2.-dist,
                                     expected_z_m=expected))
    finally:
        # Restore the original visibility when verifying a live scene.
        model.geom_rgba[:] = rgba
    return rows



@torch.inference_mode()
def check_apron_contact(env):
    # Release an upright robot above each of the two legal landing surfaces.
    highest = env.terrain.terrain_levels == len(env.geometry) - 1
    ids = torch.stack([((env.modes == mode) & highest).nonzero().flatten()[0] for mode in (1, 2)])
    env.reset_idx(ids)
    profile = env.cfg.down.profile
    data = env.env.sim.data
    origin = env.terrain.env_origins[ids]
    release_x = origin.new_tensor([.39, profile['landing_depth_m']+.6])
    release_z = origin.new_tensor([profile['low_platform_m'], 0.])
    data.qpos[ids, 0] = origin[:, 0] + env.edge_from_spawn[ids] + release_x
    data.qpos[ids, 1] = origin[:, 1]
    data.qpos[ids, 2] = env.action.reset_root_height[ids] + release_z + .06
    data.qvel[ids] = 0.
    env.env.sim.forward()
    env.env.scene.update(dt=0.)
    env.env.sim.sense()
    env.previous_position[ids] = env.robot.data.root_link_pos_w[ids]
    env._update_state(ids)
    start = env.position[ids, 2].clone()
    supported = torch.zeros(len(ids), dtype=torch.bool, device=env.device)
    formal_floor = torch.zeros_like(supported)
    peak_fall = torch.zeros(len(ids), device=env.device)
    zero = torch.zeros(env.num_envs, 6, device=env.device)
    for tick in range(35):
        _, _, _, done, info, _ = env.step(zero, auto_reset=False, resample=False)
        if tick == 0:
            assert not done[ids].any() and not info['down_field_exit'][ids].any()
        assert info['terrain_valid'][ids].all()
        in_surface = ((env.support_height[ids] - release_z[:, None]).abs() < .025).all(-1)
        supported |= env.contacts.supported[ids].all(-1) & in_surface
        formal_floor |= info['down_on_final_floor'][ids]
        peak_fall = torch.maximum(peak_fall, start - env.position[ids, 2])
    assert supported.all() and (peak_fall > .015).all(), (supported.tolist(), peak_fall.tolist())
    assert not formal_floor[0] and formal_floor[1], formal_floor.tolist()
    return dict(world_ids=ids.tolist(), surfaces=['low_apron', 'outside_floor'],
        dual_wheel_contact=supported.tolist(), peak_root_fall_m=peak_fall.tolist(),
        policy_steps=35, outside_floor_entry_nonterminal=True, formal_floor=formal_floor.tolist())


@torch.inference_mode()
def check_handoff_rule(env):
    cmd, gravity, angular, bottom, ticks, glitches = (
        x.clone() for x in (env.commands, env.gravity, env.angular, env.bottom_out,
                            env.handoff_ticks, env.handoff_glitch_ticks))
    try:
        course = env.cfg.down
        env.commands[:, 0] = course.handoff_target_m_s
        env.gravity[:] = env.gravity.new_tensor([0., 0., -1.])
        env.angular.zero_()
        env.bottom_out.zero_()
        env.handoff_ticks.zero_()
        env.handoff_glitch_ticks.zero_()
        velocity = torch.zeros_like(env.gravity)
        velocity[:, 0] = env.commands[:, 0]
        acceleration = torch.zeros_like(env.commands[:, 0])
        good = torch.ones_like(env.handoff_ticks, dtype=torch.bool)
        floor = good.clone()
        def advance(clean, velocity, acceleration, terminated):
            return env.update_handoff(clean, velocity, acceleration, terminated,
                                      floor_zone=floor, on_final_floor=clean & floor)

        need = math.ceil(course.handoff_s / env.dt)
        assert need == 50 and course.handoff_soft_glitch_ticks == 2
        for _ in range(49):
            assert not advance(good, velocity, acceleration, ~good).any()
        assert advance(good, velocity, acceleration, ~good).all()

        env.handoff_ticks.fill_(49)
        clean = good.clone()
        clean[0] = False
        velocity[1, 0] += course.handoff_speed_error_m_s + .01
        acceleration[2] = course.handoff_accel_m_s2 + .1
        angle = math.radians(6.)
        env.gravity[3] = env.gravity.new_tensor([0., math.sin(angle), -math.cos(angle)])
        terminated = ~good
        terminated[4] = True
        env.bottom_out[5] = True
        floor[6] = False
        # 硬中断要把之前已经积累的软计数也清掉。
        env.handoff_glitch_ticks[3:6] = 2
        for n in (1, 2, 3):
            result = advance(clean, velocity, acceleration, terminated)
            assert not result[:7].any() and result[7:].all()
            assert (env.handoff_ticks[:3] == (49 if n < 3 else 0)).all()
            assert (env.handoff_glitch_ticks[:3] == n).all()
            assert (env.handoff_ticks[3:7] == 0).all() and (env.handoff_glitch_ticks[3:7] == 0).all()

        env.handoff_ticks[0] = 49
        env.handoff_glitch_ticks[0] = 2
        result = advance(good, velocity, acceleration, terminated)
        assert result[0] and env.handoff_ticks[0] == 50 and env.handoff_glitch_ticks[0] == 0
        env.reset_idx(torch.arange(3, device=env.device))
        assert (env.handoff_ticks[:3] == 0).all() and (env.handoff_glitch_ticks[:3] == 0).all()
        return dict(required_good_steps=need, glitch_limit=2,
                    soft_checks=['lost_contact', 'speed_error', 'acceleration'],
                    soft_hold_ticks=[49, 49, 0],
                    hard_checks=['roll_over_5deg', 'terminated', 'bottom_out', 'left_final_floor_zone'],
                    hard_clears_both_counters=True, good_step_recovers_and_advances=True,
                    env_reset_clears_both_counters=True)
    finally:
        env.commands.copy_(cmd)
        env.gravity.copy_(gravity)
        env.angular.copy_(angular)
        env.bottom_out.copy_(bottom)
        env.handoff_ticks = ticks
        env.handoff_glitch_ticks = glitches


def check_fixed_levels(env):
    labels = torch.where(env.modes == 0, 0, env.terrain.terrain_levels + 1)
    counts = torch.bincount(labels, minlength=5).tolist()
    flat_frac = float(getattr(env.cfg.down, 'flat_env_fraction', .2))
    quotas = [env.num_envs * flat_frac, *(env.num_envs * (1. - flat_frac) * w for w in env.cfg.down.fixed_level_weights)]
    expected = [math.floor(q) for q in quotas]
    order = sorted(range(len(quotas)), key=lambda i: quotas[i] - expected[i], reverse=True)
    for i in order[:env.num_envs - sum(expected)]:
        expected[i] += 1
    assert counts == expected, (counts, expected)
    before = torch.bincount(labels[env.modes == 1], minlength=5)
    middle = torch.bincount(labels[env.modes == 2], minlength=5)
    assert (before-middle).abs().amax() <= 1
    assert abs(int(before.sum()-middle.sum())) <= 1
    return dict(flat=counts[0], down_by_level=counts[1:], before_by_level=before[1:].tolist(),
                middle_by_level=middle[1:].tolist())


@torch.inference_mode()
def check_lip_and_stall(env):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv

    ids = (env.modes != 0).nonzero().flatten()[:5]
    flat_id = (env.modes == 0).nonzero().flatten()[0]
    gravity = env.gravity.clone()
    env.crossed.zero_()
    env.past_lip.zero_()
    env.crossing_ticks.zero_()
    env.base_hit.zero_()
    env.reflex.reset(torch.arange(env.num_envs,device=env.device))
    env.stall_ticks.zero_()
    env.gravity[:] = env.gravity.new_tensor([.20,.15,-math.sqrt(1-.20**2-.15**2)])
    positions = env.position.new_full((env.num_envs,2), -.25)
    lateral = torch.zeros_like(positions)
    assert env.cfg.down.transition_before_edge_m == .18
    assert env.cfg.down.approach_lin_vel_z == -4.
    assert env.cfg.rewards.scales['down_approach_airborne'] == -15.
    velocity, support, height = env.linear.clone(), env.contacts.supported.clone(), env.height.clone()
    env.linear[:,2] = .25
    env.height.copy_(env.commands[:,2])
    env.contacts.supported.fill_(True)
    env.contacts.supported[ids[0],0] = False
    env.contacts.supported[ids[1],1] = False
    with patch.object(env, 'wheel_section', return_value=(positions,lateral)):
        env.contacts.curb_contact_latched.zero_()
        env.contacts.approach_grounded.zero_()
        motor = env.velocity.clone()
        env.velocity.fill_(1.)
        _, initial = env.reward()
        assert not initial['down_approach_airborne'].any() and not initial['down_approach_leg_vel'].any()
        env.contacts.approach_grounded.fill_(True)
        _, outside = env.reward()
        env.velocity[:, (2,5)] = 100.
        _, wheels = env.reward()
        assert (outside['down_approach_leg_vel'][ids] < 0).all()
        torch.testing.assert_close(outside['down_approach_leg_vel'], wheels['down_approach_leg_vel'])
        assert not outside['down_curb_lift'].any()
        env.velocity.copy_(motor)
        positions[:] = -.215
        env.contacts.curb_contact_latched.copy_(env.modes != 0)
        env.contacts.base_step_peak.zero_()
        with patch.object(env,'wheel_lift',return_value=env.height*0.+.15):
            _, inside = env.reward()
            assert not inside['down_approach_leg_vel'].any()
            assert inside['down_curb_lift'].max().isclose(env.height.new_tensor(.02))
            env.past_lip.copy_(env.modes != 0)
            assert not env.reward()[1]['down_curb_lift'].any()
            env.past_lip.zero_()
        env.contacts.curb_contact_latched.zero_()
    env.linear.copy_(velocity)
    env.contacts.supported.copy_(support)
    env.height.copy_(height)
    for key, pre, during in [('base_height', 5., .6), ('lin_vel_z', -.25, -.0625*.12)]:
        torch.testing.assert_close(outside[key][ids], torch.full_like(outside[key][ids], pre*env.dt))
        torch.testing.assert_close(inside[key][ids], torch.full_like(inside[key][ids], during*env.dt))
    air = outside['down_approach_airborne']
    torch.testing.assert_close(air[ids[:2]], torch.full_like(air[ids[:2]], -.15))
    assert not air[ids[2:]].any() and not inside['down_approach_airborne'].any()
    env.gravity.copy_(gravity)
    assert (outside['pitch'][ids] < 0).all() and (outside['roll'][ids] < 0).all()
    torch.testing.assert_close(inside['pitch'][ids], outside['pitch'][ids]*.05)
    torch.testing.assert_close(inside['roll'], outside['roll'])
    torch.testing.assert_close(inside['pitch'][env.modes==0], outside['pitch'][env.modes==0])

    # Substitute only the prior physics result. The production DownEnv.step
    # awards the bonus, checks terminal guards, and latches it per world.
    buffers = (env.handoff_ticks, env.handoff_glitch_ticks, env.crossing_ticks, env.stall_ticks, env.episode_steps)
    counter_snapshots = [t.clone() for t in buffers]
    cmd_snapshot = env.commands.clone()
    obs, critic = env.observations()
    base = env.position.new_full((env.num_envs,), .05)
    terminal = torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    env.prelip_base_hit.zero_()
    env.base_hit.zero_()
    env.lip_clear_awarded.zero_()
    env.contacts.failed.zero_()
    env.bottom_out.zero_()
    env.ray_failed.zero_()
    env.episode_steps.zero_()
    positions[:] = -.22
    positions[ids[:4]] = .03
    env.position[:] = env.terrain.env_origins
    env.position[:,0] += env.edge_from_spawn + .2
    terminal[ids[2]] = True
    bonus = env.cfg.rewards.scales['down_lip_clear'] * env.dt

    def physics_result(*args,**kwargs):
        env.contacts.clean_step[ids[1]] = False
        env.contacts.downstream_hit[ids[3]] = True
        env.contacts.step_contact[ids[4]] = True
        return obs,critic,base,terminal.clone(),dict(time_outs=torch.zeros_like(terminal),terms={'down_approach_airborne': torch.zeros_like(env.episode_steps, dtype=torch.float32)}),env.history

    zero = env.position.new_zeros((env.num_envs,6))
    # The real velocity property returns a freshly computed tensor on each read.
    fixture_velocity = torch.zeros_like(env.robot.data.root_link_lin_vel_w)
    with patch.object(FudanEnv,'step',side_effect=physics_result), patch.object(
            env, 'wheel_section', return_value=(positions,lateral)), patch.object(
            type(env.robot.data), 'root_link_lin_vel_w', new_callable=PropertyMock,
            return_value=fixture_velocity):
        _,_,first,done,info,_ = env.step(zero,auto_reset=False,resample=False)
        term = info['terms']['down_lip_clear']
        assert torch.isfinite(term).all() and torch.isfinite(first).all()
        expected = torch.zeros_like(base)
        expected[ids[0]] = bonus
        torch.testing.assert_close(term,expected)
        penalty = torch.zeros_like(base)
        penalty[ids[3]] = -1.5
        torch.testing.assert_close(info['terms']['down_bottom_once'], penalty)
        torch.testing.assert_close(first,base+expected+penalty)
        assert done[ids[2:4]].all() and not done[ids[4]]
        _,_,second,_,again,_ = env.step(zero,auto_reset=False,resample=False)
        torch.testing.assert_close(again['terms']['down_lip_clear'],torch.zeros_like(base))
        torch.testing.assert_close(again['terms']['down_bottom_once'],torch.zeros_like(base))
        torch.testing.assert_close(second,base)
        env.reset_idx(ids[:1])
        assert not env.lip_clear_awarded[ids[0]]

        # Verify pre-lip approach stall termination: grace window, timeout, recovery,
        # and exemption on flat or after passing the lip.
        course = env.cfg.down
        grace = round(course.stall_grace_s / env.dt)
        limit = math.ceil(course.stall_timeout_s / env.dt)
        env.past_lip.zero_()
        env.past_lip[ids[1]] = True
        env.stall_ticks.zero_()
        env.contacts.failed.zero_()
        env.bottom_out.zero_()
        env.ray_failed.zero_()
        terminal.zero_()
        positions[:] = -.60
        env.commands[:, 0] = 1.0
        # Inside grace period: never counts as stalling.
        env.episode_steps[:] = grace
        _, _, _, done_g, info_g, _ = env.step(zero, auto_reset=False, resample=False)
        assert env.stall_ticks[ids[0]] == 0 and not info_g['down_approach_stall'].any()
        # Past grace period, one tick short of limit -> not terminal; next tick -> terminal.
        env.episode_steps[:] = grace + 1
        env.stall_ticks[ids[0]] = limit - 2
        _, _, _, done_pre, info_pre, _ = env.step(zero, auto_reset=False, resample=False)
        assert env.stall_ticks[ids[0]] == limit - 1 and not done_pre[ids[0]] and not info_pre['down_approach_stall'][ids[0]]
        assert env.stall_ticks[ids[1]] == 0 and env.stall_ticks[flat_id] == 0
        _, _, _, done_hit, info_hit, _ = env.step(zero, auto_reset=False, resample=False)
        assert done_hit[ids[0]] and info_hit['down_approach_stall'][ids[0]] and not info_hit['time_outs'][ids[0]]
        assert not info_hit['down_approach_stall'][ids[1]] and not info_hit['down_approach_stall'][flat_id]
        # Speed recovery resets stall_ticks.
        fixture_velocity[ids[0], 0] = 0.5
        _, _, _, done_rec, info_rec, _ = env.step(zero, auto_reset=False, resample=False)
        assert env.stall_ticks[ids[0]] == 0 and not done_rec[ids[0]] and not info_rec['down_approach_stall'][ids[0]]
        env.reset_idx(ids[:1])
        assert env.stall_ticks[ids[0]] == 0
    env.commands.copy_(cmd_snapshot)
    for name,snapshot in zip(('handoff_ticks','handoff_glitch_ticks','crossing_ticks','stall_ticks','episode_steps'),counter_snapshots):
        getattr(env,name).copy_(snapshot)
    return dict(approach_air_penalty=-.15, approach_lin_vel_z=-4., base_height=5., first_window_pitch_factor=.05,roll_factor=1.,window_test_m=[-.25,-.215],
                milestone_reward=bonus,max_progress_reward_per_tick=env.cfg.rewards.scales['down_progress']*env.dt*env.cfg.down.approach_progress_cap_m_s,
                stall_grace_s=env.cfg.down.stall_grace_s, stall_min_speed_fraction=env.cfg.down.stall_min_speed_fraction,
                stall_timeout_s=env.cfg.down.stall_timeout_s,
                no_bonus_on=['unclean', 'fall', 'bottom_out', 'before_edge', 'flat', 'duplicate'],
                reset_rearms=True, short_pre_edge_scuff_nonterminal=True,
                continued_contact_limits_s=[env.cfg.down.contact_timeout_s,env.cfg.down.support_timeout_s],
                downstream_nonwheel_terminal=True, approach_stall_terminal=True, first_bottom_penalty=-1.5,
                repeated_bottom_penalty=0.)


@torch.inference_mode()
def check_v5_handoff_event(env):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv

    ids = torch.arange(env.num_envs, device=env.device)
    env.reset_idx(ids)
    apron = (env.terrain.terrain_levels == 2).nonzero().flatten()[0]
    outside, bottom, false_floor = (env.terrain.terrain_levels == 3).nonzero().flatten()[:3]
    obs, critic = env.observations()
    env.commands[:, 0] = env.cfg.down.handoff_target_m_s
    env.gravity[:] = env.gravity.new_tensor([0., 0., -1.])
    env.angular.zero_()
    env.contacts.failed.zero_()
    env.position[:] = env.terrain.env_origins
    env.position[:, 0] += env.edge_from_spawn + .5
    env.support_height[:] = env.geometry[env.terrain.terrain_levels, 0, None]
    env.support_height[torch.stack((outside, bottom, false_floor))] = 0.
    x = env.position.new_full((env.num_envs, 2), .35)
    y = torch.zeros_like(x)
    # 左侧收窄处已经越沿，中线处相同的 x 还在低台内。
    y[outside, 0] = -.48 * env.cfg.down.profile['width_m']
    x[outside] = x.new_tensor([.55, .83])
    x[bottom] = .85
    x[false_floor] = x.new_tensor([.55, .83])
    velocity = torch.zeros_like(env.gravity)
    velocity[:, 0] = env.commands[:, 0]
    baseline = torch.zeros_like(env.commands[:, 0])
    healthy = baseline.bool()
    zero = obs.new_zeros((env.num_envs, 6))
    trigger_bottom = False

    def physics_result(*_args, **_kwargs):
        env.contacts.downstream_hit[bottom] = trigger_bottom
        return obs, critic, baseline, healthy.clone(), dict(time_outs=healthy.clone(), terms={'down_approach_airborne': torch.zeros_like(env.episode_steps, dtype=torch.float32)}), env.history

    with patch.object(FudanEnv, 'step', side_effect=physics_result), patch.object(
            env, 'wheel_section', return_value=(x, y)), patch.object(
            type(env.robot.data), 'root_link_lin_vel_w', new_callable=PropertyMock, return_value=velocity):
        for _ in range(49):
            _, _, _, done, info, _ = env.step(zero, auto_reset=False, resample=False)
            assert not done.any() and not info['terms']['down_handoff_success'].any()
        trigger_bottom = True
        _, _, _, done, info, _ = env.step(zero, auto_reset=False, resample=False)
        assert info['down_v2_reached'][apron] and not done[apron] and not done[false_floor]
        assert info['down_on_final_floor'][outside] and not info['down_on_final_floor'][bottom]
        assert not info['down_on_final_floor'][apron] and not info['down_on_final_floor'][false_floor]
        assert done[outside] and done[bottom] and info['down_success'].sum() == 1
        assert info['terms']['down_handoff_success'][outside] == 2.5
        assert info['terms']['down_handoff_success'].sum() == 2.5
        assert info['terms']['down_bottom_once'][bottom] == -1.5
        assert env.handoff_ticks[apron] == 0 and env.handoff_ticks[bottom] == 0
        _, _, _, _, again, _ = env.step(zero, auto_reset=False, resample=False)
        assert not again['down_success'].any() and not again['terms']['down_handoff_success'].any()
        assert not again['terms']['down_bottom_once'].any()
    env.reset_idx(ids)
    assert not env.handoff_awarded.any() and not env.v2_reached.any() and not env.v2_handoff_ticks.any()
    return dict(mid_apron_50_ticks_v2_only=True, one_wheel_within_taper_rejected=True,
                final_floor_award_step=50, final_floor_one_time_bonus=2.5, repeated_handoff_bonus=0.,
                concurrent_first_bottom_blocks_success=True, repeated_bottom_penalty=0., reset_rearms=True)


@torch.inference_mode()
def check_v5_tracking(env):
    down = env.modes != 0
    x = env.position.new_full((env.num_envs, 2), .35)
    y = torch.zeros_like(x)
    env.commands[:, 0] = .45
    env.support_height[:] = env.geometry[env.terrain.terrain_levels, 0, None]
    env.contacts.clean_step.fill_(True)
    env.contacts.floor_step.fill_(True)
    env.previous_position.copy_(env.position)
    env.previous_position[:, 0] -= .01
    velocity = torch.zeros_like(env.gravity)

    with patch.object(env, 'wheel_section', return_value=(x, y)), patch.object(
            type(env.robot.data), 'root_link_lin_vel_w', new_callable=PropertyMock, return_value=velocity):
        velocity[:, 0] = env.commands[:, 0] + .3
        _, fast = env.reward()
        velocity[:, 0] = env.commands[:, 0] - .3
        _, slow = env.reward()
        torch.testing.assert_close(slow['tracking_lin_vel_enhance'][down], 2 * fast['tracking_lin_vel_enhance'][down])
        assert (fast['tracking_lin_vel_enhance'][down] < 0).all()
        assert not fast['down_support'].any() and not slow['down_support'].any()
        velocity[:, 0] = env.commands[:, 0] - .2
        _, supported = env.reward()
        assert (supported['down_support'][down] > 0).all()
        assert not supported['down_progress'].any()
        expected = env.cfg.rewards.scales['down_mid_progress'] * env.dt * .45
        torch.testing.assert_close(supported['down_mid_progress'][down],
                                   torch.full_like(velocity[down, 0], expected))
        env.contacts.clean_step.fill_(False)
        _, airborne = env.reward()
        assert not airborne['down_mid_progress'].any() and not airborne['down_support'].any()
        env.contacts.clean_step.fill_(True)
        x[:] = env.geometry[env.terrain.terrain_levels, 3, None] + .1
        env.support_height.zero_()
        _, floor = env.reward()
        assert not floor['down_mid_progress'].any() and (floor['down_support'][down] > 0).all()
    return dict(slow_error_m_s=-.3, fast_error_m_s=.3, slow_penalty_multiplier=2.,
                speed_outside_band_has_no_support_reward=True, stable_mid_progress_per_tick=expected,
                airborne_progress_and_support_zero=True, final_floor_has_support_only=True)


@torch.inference_mode()
def check_v6_clearance(env):
    course = env.cfg.down
    assert course.base_clearance_m == .06 and course.handoff_target_m_s == .30
    assert course.command_deceleration_m_s2 == 1. and env.cfg.rewards.scales['down_mid_progress'] == 1.5
    gaps = env.position.new_tensor([.08, .06, .059, .03, .0, -.01])
    penalty = env.clearance_penalty(gaps)
    assert (penalty[:2] == 0).all() and (penalty[2:] < 0).all()
    assert penalty[2] > penalty[3] > penalty[4] and torch.isclose(penalty[4], penalty[5])
    assert env.base_clearance().isfinite().all()
    return dict(clearance_m=gaps.tolist(), penalty=penalty.tolist(), mid_progress=1.5,
                handoff_target_m_s=.30, deceleration_m_s2=1.)


@torch.inference_mode()
def check_v7_spawn(env):
    from scipy.spatial import ConvexHull

    ids = torch.arange(env.num_envs, device=env.device)
    down = env.modes != 0
    sim = env.env.sim
    model = sim.mj_model
    samples = []
    distances = []
    minimum = float('inf')
    robot = set(env.robot.indexing.body_ids.tolist())
    meshes = {}
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] not in robot or not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
            continue
        mid = model.geom_dataid[gid]
        assert mid >= 0
        start = model.mesh_vertadr[mid]
        pts = model.mesh_vert[start:start+model.mesh_vertnum[mid]]
        meshes[gid] = torch.tensor(pts[ConvexHull(pts).vertices].T.copy(),device=env.device)
    assert meshes
    for _ in range(6 if env.num_envs == 20 else 1):
        env.reset_idx(ids)
        sim.forward()
        q = sim.data.qpos
        assert q.isfinite().all() and sim.data.qvel.isfinite().all()
        yaw = 2 * torch.atan2(q[:, 6], q[:, 3]).rad2deg()
        assert (yaw[~down] == 0.).all()
        samples.append(yaw[down])
        sim.sense()
        for name in ('down_scan','down_support'):
            assert (env.env.scene[name].data.distances >= 0).all()
        levels, types = env.terrain.terrain_levels, env.modes
        nominal = env.terrain.terrain_origins[levels,types,0]
        inside = nominal + torch.where(types==1, env.cfg.down.profile['approach_length_m']-.22, .64)
        distance = inside - q[:,0]
        thickness = (env.geometry[levels,1]>0) * env.cfg.down.profile['lip_thickness_m']
        torch.testing.assert_close(distance[down], (env.edge_from_spawn-thickness)[down], atol=5e-6, rtol=0.)
        distances.append(distance[down])
        # 直接投影当前姿态下每个碰撞网格，检查出生面和前方高坎。
        origin = env.terrain.env_origins
        for gid, vertices in meshes.items():
            xyz = sim.data.geom_xmat[:,gid].reshape(-1,3,3) @ vertices
            xyz += (sim.data.geom_xpos[:,gid] - origin)[:,:,None]
            minimum = min(minimum, float(xyz[:,2].amin()))
            assert (xyz[down,0].amax(-1) < env.edge_from_spawn[down] - env.cfg.down.profile['lip_thickness_m']).all()
    distances = torch.cat(distances)
    lower, upper = env.cfg.down.spawn_distance_m
    assert distances.min() >= lower-5e-6 and distances.max() <= upper+5e-6
    bins = torch.histc(distances, bins=5, min=lower, max=upper)
    assert bins.min() > 0 and distances.unique().numel() > .95*distances.numel()
    angles = torch.cat(samples)
    if hasattr(env.cfg.down, 'yaw_start_range_deg'):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_down.env import down_yaw_range_deg
        lo, hi = down_yaw_range_deg(env.cfg.down, getattr(env.env, '_down_yaw_iteration', 0))
        assert minimum >= 0 and angles.abs().min() >= lo - 1e-4 and angles.abs().max() <= hi + 1e-4
        assert not (angles == 0).any() and (angles < 0).any() and (angles > 0).any()
    else:
        assert minimum >= 0 and angles.abs().max() <= 15.00001
        assert (angles == 0).any() and angles.min() < -10 and angles.max() > 10
    return dict(spawn_min_m=float(distances.min()), spawn_max_m=float(distances.max()),
                histogram=bins.tolist(), rays_valid=True, min_deg=float(angles.min()), max_deg=float(angles.max()), flat_zero=True,
                negative=int((angles < 0).sum()), positive=int((angles > 0).sum()),
                straight=int((angles == 0).sum()), total=len(angles), min_clearance_m=minimum,
                collision_meshes=len(meshes))


@torch.inference_mode()
def check_v9_prelip(env):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv

    ids = torch.arange(env.num_envs, device=env.device)
    env.reset_idx(ids)
    hit, safe = (env.modes != 0).nonzero().flatten()[:2]
    x = env.position.new_full((env.num_envs,2), -1.2)
    y = torch.zeros_like(x)
    env.contacts.failed.zero_()
    env.commands[:,0] = env.cfg.down.handoff_target_m_s
    velocity = torch.zeros_like(env.gravity)
    velocity[:,0] = env.commands[:,0]
    env.gravity[:] = velocity.new_tensor([0.,0.,-1.])
    env.angular.zero_()
    env.support_height.zero_()
    obs,critic = env.observations()
    zero = torch.zeros_like(env.episode_steps,dtype=torch.bool)
    def prior(*args, **kwargs):
        env.contacts.base_step_peak[hit] = 700.
        env.contacts.base_step_peak[safe] = 1.
        return obs,critic,velocity[:,1],zero.clone(),dict(time_outs=zero.clone(),terms={'down_approach_airborne': torch.zeros_like(env.episode_steps, dtype=torch.float32)}),env.history

    def step():
        return env.step(obs.new_zeros((env.num_envs,6)),auto_reset=False,resample=False)[2:5]

    with patch.object(env,'wheel_section',return_value=(x,y)), patch.object(
            env,'base_clearance',return_value=velocity[:,0]*0.+.03), patch.object(
            type(env.robot.data),'root_link_lin_vel_w',new_callable=PropertyMock,return_value=velocity), patch.object(
            FudanEnv,'step',side_effect=prior):
        env.contacts.step_contact[hit] = True
        env.contacts.downstream_hit.zero_()
        _, terms = env.reward()
        assert terms['down_base_clearance'][hit] < 0 and terms['down_bottom'][hit] < 0
        env.contacts.entered_drop[hit] = True
        env.contacts.downstream_hit[hit] = True
        _, terms = env.reward()
        assert terms['down_base_clearance'][hit] < 0 and terms['down_bottom'][hit] < 0
        env.contacts.entered_drop[hit] = False
        assert not terms['down_base_clearance'][env.modes==0].any()
        reward,done,info = step()
        assert done[hit] and not info['time_outs'][hit] and reward[hit] == -1.5
        assert info['down_base_hit'][hit] and not done[safe] and reward[safe] == 0.
        assert step()[0][hit] == 0.
        assert env.prelip_base_hit[hit] and not env.prelip_base_hit[safe]
        assert 'down_prelip_base_once' not in step()[2]['terms']
        x.fill_(1.7)
        _,_,info = step()
        assert info['terms']['down_lip_clear'][hit] == 0. and info['terms']['down_lip_clear'][safe] == 1.
        for _ in range(49):
            reward,done,info = step()
        assert done[hit] and done[safe] and not info['down_success'][hit] and info['down_success'][safe]
        assert reward[hit] == 0. and reward[safe] == 2.5
        env.contacts.failed.zero_()
        after = (env.modes != 0).nonzero().flatten()[2]
        assert env.past_lip[after]
        def post(*args, **kwargs):
            result = prior()
            env.contacts.base_step_peak[after] = 1.01
            env.contacts.downstream_hit[after] = True
            return result
        with patch.object(FudanEnv,'step',side_effect=post):
            reward,done,info = step()
            assert done[after] and not info['time_outs'][after] and reward[after] == -1.5
            assert env.base_hit[after] and not env.prelip_base_hit[after]
    env.reset_idx(ids)
    assert not env.prelip_base_hit.any() and not env.base_hit.any()
    return dict(clearance_before_edge=True, clearance_after_edge=True, threshold_N=1, first_penalty=-1.5, duplicate=0.,
                hit_awards=[0.,0.], post_lip_penalty=-1.5, clean_awards=[1.,2.5], reset_clears=True)


def start_viewer(env, port):
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene
    viewer = viser.ViserServer(host='127.0.0.1', port=port, label='Down 20-env GPU precheck')
    sim = env.env.sim
    scene = MjlabViserScene(viewer, sim.mj_model, env.num_envs,
                           sim_model=sim.model, expanded_fields=sim.expanded_fields)
    scene.show_only_selected = False
    scene.create_scene_gui(camera_distance=4., show_debug_viz_control=False)
    print(f'http://127.0.0.1:{viewer.get_port()}', flush=True)
    return viewer, scene


def check_reflex_contract(env):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_down.reflex import DownReflex
    from ct_mjlab.fudan_ppo_walk.contract import LEGS

    controller = DownReflex(2, env.device, env.cfg.down, env.cfg.normalization,
                            env.cfg.control.leg_position_scale)
    obs = env.position.new_zeros((2,25))
    obs[:, 6] = 2.
    obs[:, 15] = .9
    obs[:, 18] = -.9
    for _ in range(19):
        assert not controller.observe(obs).any()
    obs[:, 15] = .2
    obs[:, 1] = .25
    obs[1, 7] = .4 * env.cfg.normalization.command[1]
    controller.observe(obs)
    assert controller.fired.tolist() == [True, False]
    angles = controller.mix(obs[:, :6] * 0.)
    torch.testing.assert_close(angles[0,list(LEGS)],controller.increment)
    assert not angles[:,[2,5]].any()
    samples = [float(controller.blend[0])]
    for _ in range(13):
        samples.append(float(controller.observe(obs)[0]))
    assert samples[-1]==0. and sum(v>0. for v in samples)==13
    assert all(a>=b for a,b in zip(samples,samples[1:]))
    return dict(attack_hold_release=samples,wheels_unchanged=True,command_veto=True)

@torch.inference_mode()
def check_v13_contact_recovery(env):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv

    ids = torch.arange(env.num_envs, device=env.device)
    env.reset_idx(ids)
    hit, clean, sustained, low, over = (env.terrain.terrain_levels == 3).nonzero().flatten()[:5]
    down = env.modes != 0
    course = env.cfg.down
    # Isolate reward logic from contact dynamics; the main rollout uses GPU contacts.
    env.ray_failed.zero_()
    env.gravity[:] = env.gravity.new_tensor([0., 0., -1.])
    env.angular.zero_()
    env.support_height.zero_()
    env.position.copy_(env.terrain.env_origins)
    env.commands[down, 0] = course.handoff_target_m_s
    velocity = torch.zeros_like(env.gravity)
    velocity[:, 0] = env.commands[:, 0]
    x = env.position.new_full((env.num_envs, 2), -.25)
    y = torch.zeros_like(x)
    obs, critic = env.observations()
    absolute_force = 251.
    contact = True
    AFTER = False

    def tick(*args, **kwargs):
        env.contacts.base_step_peak[hit] = absolute_force
        env.contacts.peak[hit,0] = max(float(env.contacts.peak[hit,0]), absolute_force)
        env.contacts.step_contact[hit] = contact
        env.contacts.clean_step[hit] = not contact
        env.contacts.downstream_hit[hit] = contact and AFTER
        reward, terms = env.reward()
        empty = torch.zeros_like(down)
        return obs, critic, reward, empty, dict(time_outs=empty.clone(),terms=terms), env.history

    def step():
        return env.step(obs.new_zeros((env.num_envs,6)),auto_reset=False,resample=False)[2:5]

    with patch.object(env,'wheel_section',return_value=(x,y)), patch.object(
            FudanEnv,'step',side_effect=tick), patch.object(
            type(env.robot.data),'root_link_lin_vel_w',new_callable=PropertyMock,return_value=velocity):
        _, done, info = step()
        assert not done[hit] and info['down_base_hit'][hit] and not info['time_outs'][hit]
        assert info['down_prelip_base_hit'][hit]
        scale = float(env.cfg.rewards.scales['down_base_force'])
        def expected_force(f):
            return scale * env.dt * min(max((f - course.contact_threshold_N) / course.base_force_scale_N, 0.), 1.)
        force_term = info['terms']['down_base_force'][hit]
        torch.testing.assert_close(force_term, force_term.new_tensor(expected_force(251.)))
        if 'down_base_force_step' in info['terms']:
            torch.testing.assert_close(info['terms']['down_base_force_step'][hit], force_term.new_tensor(-.05))
            absolute_force = 50.
            assert float(step()[2]['terms']['down_base_force_step'][hit]) == 0.
            absolute_force = 51.
            torch.testing.assert_close(step()[2]['terms']['down_base_force_step'][hit], force_term.new_tensor(-.05))
        assert not info['terms']['down_base_force'][~down].any()
        assert not {'down_approach_airborne','down_approach_leg_vel','down_bottom_once'}.intersection(info['terms'])
        absolute_force = 1500.
        x.fill_(.35)
        AFTER = True
        _, done, info = step()
        assert not done[hit] and info['down_bottom_out'][hit]
        pressure = info['terms']['down_base_force'][hit]
        torch.testing.assert_close(pressure, pressure.new_tensor(expected_force(1500.)))
        torch.testing.assert_close(info['terms']['down_lip_clear'][clean], pressure.new_tensor(1.50))

        absolute_force = 0.
        contact = False
        x.fill_(1.7)
        env.contacts.peak[low, 0] = 200.
        env.contacts.peak[over, 0] = 201.
        env.base_hit[torch.stack((low,over))] = True
        env.contacts.failed[sustained] = True
        for _ in range(round(course.handoff_s / env.dt)):
            _, done, info = step()
        assert done[hit] and info['down_success'][hit]
        assert done[clean] and info['down_success'][clean]
        assert done[sustained] and not info['down_success'][sustained]
        assert done[low] and info['down_success'][low]
        assert done[over] and info['down_success'][over]
        torch.testing.assert_close(info['terms']['down_handoff_success'][low],pressure.new_tensor(3.00))
        torch.testing.assert_close(info['terms']['down_handoff_success'][over],pressure.new_tensor(2.50))
        torch.testing.assert_close(info['terms']['down_handoff_success'][hit],pressure.new_tensor(2.50))
        torch.testing.assert_close(info['terms']['down_handoff_success'][clean],pressure.new_tensor(3.75))
    env.reset_idx(ids)
    yaw_check = None
    if hasattr(course, 'yaw_start_range_deg'):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_down.env import down_yaw_range_deg
        r0 = down_yaw_range_deg(course, 0)
        rm = down_yaw_range_deg(course, course.yaw_curriculum_iters // 2)
        r1 = down_yaw_range_deg(course, course.yaw_curriculum_iters)
        assert r0 == tuple(float(v) for v in course.yaw_start_range_deg)
        assert r1 == tuple(float(v) for v in course.yaw_end_range_deg)
        assert r1[0] > 0 and r0[0] > r1[0] and r0[1] > r1[1]
        yaw_check = dict(iter_0=list(r0), iter_mid=list(rm), iter_end=list(r1),
                         curriculum_iters=course.yaw_curriculum_iters, straight_fraction=course.straight_fraction)
    return dict(contact_recovery=True, prelip_251_N_penalty=float(force_term),
                down_1500_N_penalty=float(pressure), no_reflex=env.reflex is None,
                yaw_curriculum=yaw_check,
                normal_handoff_bonus=2.50, low_impact_handoff_bonus=3.00, clean_handoff_bonus=3.75, persistent_contact_terminal=True)


def run(args, report):
    mode, count = args.mode, 20 if args.mode == 'physics' else 4096
    cfg, ppo = task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg, args.dr_scale)
    torch.set_num_threads(1)
    torch.manual_seed(ppo.seed)
    device = args.device
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    report.update(kind='down_gpu_precheck' if mode == 'physics' else 'down_gpu_capacity',
        recipe=recipe_record(cfg), num_envs=count, optimizer_updates=0, passed=False,
        source_fingerprint=source_fingerprint(), device=torch.cuda.get_device_name(device),
        timing=timing_record(cfg), initial_gpu_free_total_bytes=list(torch.cuda.mem_get_info(device)))
    checkpoint = args.checkpoint or Path(V14_SOURCE)
    if sha(checkpoint) != V14_SOURCE_SHA:
        raise ValueError('Step v18 initialization fingerprint differs')
    env, _ = task_registry.make_env(TASK, env_cfg=cfg, train_cfg=ppo, num_envs=count, device=device)
    viewer = None
    try:
        initial_levels = env.terrain.terrain_levels.clone()
        initial_modes = env.modes.clone()
        report['fixed_levels'] = check_fixed_levels(env)
        report['v7_spawn'] = check_v7_spawn(env)
        report['type_counts'] = torch.bincount(env.modes, minlength=3).tolist()
        if mode == 'physics':
            report['compiled_geometry_rays'] = check_geometry(env)
            if args.viewer:
                viewer, scene = start_viewer(env, args.port)
        with tempfile.TemporaryDirectory(prefix='down-zero-learning-') as temporary:
            runner, _ = task_registry.make_alg_runner(env, TASK, train_cfg=ppo,
                log_dir=Path(temporary), device=device)
            try:
                transfer = runner.initialize_from_ppo(checkpoint)
                assert ppo.algorithm.symmetry_loss_coef == runner.alg.symmetry_loss_coef == 1.
                assert 'down_prelip_base_once' not in cfg.rewards.scales
                report['symmetry_loss_coef'] = runner.alg.symmetry_loss_coef
                before = weight_sha(runner.policy)
                assert before == '0dc150c3f465d4a4effba825e60ffa89f8c64a1337f5dda1925653a97fdc2f3a'
                assert transfer['task_iterations']==0 and transfer['optimizers']=='fresh'
                report.update(initialization_sha256=transfer['sha256'], transfer=transfer,
                    weights_sha256_before=before)
                gradients = dict(primary_updates=0, encoder_updates=0)
                report['backward_batches'] = gradients

                def inspect_gradient(optimizer, counter):
                    tensors = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
                    assert tensors and torch.stack([t.isfinite().all() for t in tensors]).all(), counter
                    gradients[counter] += 1

                clean_support, contact, invalid = (torch.zeros(count, device=device, dtype=torch.bool) for _ in range(3))
                started = time.monotonic()
                with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('zero-learning check')):
                    with torch.inference_mode():
                        obs, critic, history = runner.initialize_rollout()
                        assert (obs.shape, history.shape, critic.shape) == ((count, 25), (count, 125), (count, 141))
                        down = env.modes != 0
                        assert env.stage1 and env.reflex is None
                        report['reflex_disabled'] = env.reflex is None
                        speeds, heights = env.commands[down, 0], env.commands[down, 2]
                        assert (speeds >= .9).all() and (speeds <= 1.5).all()
                        assert cfg.down.fixed_level_weights == (.05,.15,.35,.45)
                        assert cfg.rewards.scales['base_height'] == 2.
                        assert cfg.down.approach_height_range_m == (.30,.35)
                        assert ((env.commands[~down,2] >= .22) & (env.commands[~down,2] <= .30)).all()
                        assert (heights >= .30).all() and (heights <= .35).all()
                        report['observed_initial_approach_range_m_s'] = [float(speeds.min()),float(speeds.max())]
                        report['observed_initial_height_range_m'] = [float(heights.min()),float(heights.max())]
                        lip_events = torch.zeros((),device=device,dtype=torch.long)
                        steps = runner.num_steps_per_env if mode == 'capacity' else args.steps
                        for tick in range(steps):
                            frame_start = time.monotonic()
                            if mode == 'capacity':
                                action = runner.alg.act(obs, history, critic)
                            else:
                                action, _ = runner.policy.act_inference(obs, history)
                            assert action.shape == (count, 6)
                            obs, critic, reward, done, info, history = env.step(action)
                            assert all(x.isfinite().all() for x in (obs, critic, history, reward, env.terrain_samples))
                            invalid |= ~info['terrain_valid']
                            milestone = info['terms']['down_lip_clear']
                            bonus_val = cfg.rewards.scales['down_lip_clear'] * env.dt
                            assert ((milestone==0.) | torch.isclose(milestone, milestone.new_tensor(bonus_val))
                                    | torch.isclose(milestone, milestone.new_tensor(1.2*bonus_val))
                                    | torch.isclose(milestone, milestone.new_tensor(1.5*bonus_val))).all()
                            assert all(term.isfinite().all() for term in info['terms'].values())
                            lip_events += (milestone>0.).sum()
                            clean_support |= env.contacts.supported.all(-1) & ~env.contacts.step_contact
                            contact |= env.contacts.step_contact
                            if mode == 'capacity':
                                runner.alg.process_env_step(reward, done, info, obs)
                            elif viewer and tick % 3 == 0:
                                scene.update(env.env.sim.data)
                                time.sleep(max(0., .03 - (time.monotonic() - frame_start)))
                        if mode == 'capacity':
                            runner.alg.compute_returns(torch.cat((critic, runner.policy.encode(history)), -1))
                    report['rollout_seconds'] = time.monotonic() - started
                    report['rollout_lip_clear_events'] = int(lip_events)
                    report['rollout_completed_down_episodes'] = env.attempts.tolist()
                    report['rollout_outcomes_by_level'] = {
                        key: getattr(env, key).tolist() for key in ('completions', 'v2_completions',
                            'final_floor_arrivals', 'bottom_outs', 'bottom_base', 'bottom_legs')}
                    assert (env.bottom_base <= env.bottom_outs).all() and (env.bottom_legs <= env.bottom_outs).all()
                    assert (env.completions <= env.final_floor_arrivals).all()
                    if mode == 'capacity':
                        runner.alg.optimizer_step = inspect_gradient
                        losses = runner.alg.update()
                        symmetry = dict(actor=runner.alg.last_symmetry_loss,
                                        encoder=runner.alg.last_encoder_symmetry_loss)
                        assert all(math.isfinite(v) and v > 0 for v in symmetry.values()), symmetry
                        report['symmetry_losses'] = symmetry
                        expected = ppo.algorithm.num_mini_batches * ppo.algorithm.num_learning_epochs
                        assert all(math.isfinite(v) for v in losses) and set(gradients.values()) == {expected}
                        report.update(losses=list(losses), transitions=steps*count,
                            minibatch_size=steps*count//ppo.algorithm.num_mini_batches)
                assert not runner.alg.optimizer.state and not runner.alg.extra_optimizer.state
                assert runner.primary_updates == runner.encoder_updates == 0
                if mode == 'physics':
                    report['v13_s1'] = check_v13_contact_recovery(env)
                    with patch.object(runner.writer, 'add_scalar') as write_scalar, patch.object(
                            env, 'attempts', env.attempts.clamp_min(1)):
                        runner.log_task_metrics()
                    tags = {call.args[0] for call in write_scalar.call_args_list}
                    new_tags = ('base_peak_p50_N', 'base_peak_p90_N', 'prelip_base_fraction', 'clean_full_fraction', 'bottom_base_link_count', 'bottom_leg_count', 'final_floor_fraction', 'v2_handoff_fraction')
                    assert all(any(tag.endswith(name) for tag in tags) for name in new_tags)
                    report['tensorboard_tags_checked_with_nonzero_denominator'] = sorted(tag for tag in tags if tag.endswith(new_tags))
                assert torch.equal(initial_levels,env.terrain.terrain_levels) and torch.equal(initial_modes,env.modes)
                report['fixed_levels_unchanged_after_rollout_and_resets'] = True
                after = weight_sha(runner.policy)
                report.update(weights_sha256_after=after, weights_unchanged=before == after,
                    adam_state_empty=True, rollout_steps=steps, physics_steps=env.contacts.total_ticks,
                    contact_peak_global=int(env.contacts.global_contact_peak),
                    constraint_peak_per_env=int(env.contacts.constraint_peak),
                    warp_contact_capacity_global=int(env.env.sim.wp_data.contact.geom.shape[0]),
                    warp_constraint_capacity_per_env=int(env.env.sim.wp_data.efc.force.shape[1]),
                    capacity_overflow=bool(env.contacts.capacity_overflow.any()),
                    ray_failure_worlds=int(invalid.sum()), clean_dual_wheel_support_worlds=int(clean_support.sum()),
                    nonwheel_contact_worlds=int(contact.sum()),
                    peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    gpu_free_total_bytes=list(torch.cuda.mem_get_info(device)))
                assert before == after and sha(checkpoint) == transfer['sha256']
                assert not report['capacity_overflow'] and not report['ray_failure_worlds']
                assert report['contact_peak_global'] > 0 and report['clean_dual_wheel_support_worlds'] > 0
                report['passed'] = True
            finally:
                runner.writer.close()
    finally:
        if viewer:
            viewer.stop()
        env.close()


@torch.inference_mode()
def gate_batch(policy, cfg, old_course, device, seed, sampled):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_down.env import DownEnv

    torch.manual_seed(seed)
    action_rng = torch.Generator(device=device).manual_seed(10000 + seed)
    env = DownEnv(num_envs=64, seed=seed, device=device, randomized=True, cfg=cfg)
    try:
        # Put all 64 worlds on Level 0, with equal samples from both obstacle spawn modes.
        env.terrain.terrain_types[:32] = 1
        env.terrain.terrain_types[32:] = 2
        env.terrain.terrain_levels.zero_()
        ids = torch.arange(env.num_envs, device=device)
        env.reset_idx(ids)
        # Verify the same applied resets, sampled commands, and plant before the shared
        # zero-action warm-up. GPU contact reductions can differ bitwise after integration.
        initial = hashlib.sha256()
        for tensor in (env.env.sim.data.qpos, env.env.sim.data.qvel, env.commands,
                       env.env.sim.model.body_mass, env.env.sim.model.body_ipos,
                       env.env.sim.model.geom_friction):
            initial.update(tensor.cpu().numpy().tobytes())
        obs, critic, _, _, _, history = env.step(torch.zeros(env.num_envs, 6, device=device))

        active = torch.ones_like(ids, dtype=torch.bool)
        success_tick = torch.full((2, env.num_envs), -1, device=device, dtype=torch.long)
        best_ticks = torch.zeros_like(success_tick)
        terminal_tick = torch.full_like(ids, -1)
        bottom_tick = torch.full_like(ids, -1)
        old_ticks = torch.zeros_like(ids)
        post_edge = torch.zeros_like(ids)
        names = ('clean', 'upright', 'speed_error', 'lateral_speed', 'vertical_speed',
                 'yaw_rate', 'acceleration')
        passes = torch.zeros(2, len(names), device=device, dtype=torch.long)
        pass_denominator = torch.zeros((), device=device, dtype=torch.long)
        v2_update = env.update_handoff

        def shadow_gates(clean, velocity, acceleration, terminated):
            nonlocal old_ticks, pass_denominator
            post = active & env.past_lip
            post_edge.add_(post)
            pass_denominator += post.sum()
            old = env.handoff_conditions(velocity, acceleration, old_course)
            new = env.handoff_conditions(velocity, acceleration, cfg.down)
            for i, conditions in enumerate((old, new)):
                flags = torch.stack((clean, *conditions.values()))
                passes[i] += (flags & post).sum(dim=1)
            old_valid = clean & ~terminated & ~env.bottom_out
            for allowed in old.values():
                old_valid &= allowed
            old_ticks = torch.where(old_valid, old_ticks + 1, 0)
            new_success = v2_update(clean, velocity, acceleration, terminated)
            old_success = old_ticks >= math.ceil(old_course.handoff_s / env.dt)
            pending = active & (success_tick < 0)
            best_ticks.copy_(torch.where(pending,
                torch.maximum(best_ticks, torch.stack((old_ticks, env.handoff_ticks))), best_ticks))
            new_wins = pending & torch.stack((old_success, new_success))
            assert not (new_wins[1] & (~clean | ~new['upright'] | env.bottom_out | terminated)).any()
            success_tick[new_wins] = tick
            # Both counters see the identical GPU trajectory through the first physical terminal.
            return torch.zeros_like(terminated)

        with patch.object(env, 'update_handoff', side_effect=shadow_gates):
            for tick in range(1, env.max_episode_length + 2):
                if sampled:
                    policy.update_distribution(obs, history)
                    action = torch.normal(policy.action_mean, policy.action_std, generator=action_rng)
                else:
                    action, _ = policy.act_inference(obs, history)
                action = action.masked_fill(~active[:, None], 0.)
                obs, critic, reward, done, info, history = env.step(action, auto_reset=False)
                finite = (obs, critic, reward, history, action, env.env.sim.data.qpos,
                          env.env.sim.data.qvel, env.terrain_samples)
                assert all(x.isfinite().all() for x in finite)
                first_bottom = active & info['down_bottom_out'] & (bottom_tick < 0)
                bottom_tick[first_bottom] = tick
                terminal_tick[active & done] = tick
                active &= ~done
                if not active.any():
                    break

        assert not active.any() and not env.contacts.capacity_overflow.any()
        outcomes = []
        for i in range(env.num_envs):
            outcomes.append(dict(world=i, spawn='before' if i < 32 else 'middle',
                terminal_tick=int(terminal_tick[i]), bottom_tick=int(bottom_tick[i]),
                post_edge_ticks=int(post_edge[i]), success_ticks=success_tick[:, i].tolist(),
                max_good_ticks=best_ticks[:, i].tolist()))
        return dict(seed=seed, pre_warmup_state_sha256=initial.hexdigest(), cases=outcomes,
                    post_edge_samples=int(pass_denominator), condition_names=names,
                    condition_pass_counts=passes.tolist(), warp_overflow=False)
    finally:
        env.close()


def gate_ab(args, report):
    from dataclasses import replace
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.runner import validate_source
    from ct_mjlab.fudan_ppo_walk.policy import load_policy

    path = args.checkpoint
    if path is None:
        raise ValueError('gate-ab requires --checkpoint for the frozen v1 Down run')
    seeds = args.seed or [1, 2]
    torch.set_num_threads(1)
    source_sha = sha(path)
    policy, saved = load_policy(path, device=args.device)
    policy.requires_grad_(False)
    cfg = FudanDownCfg(real_plant_training=True, recipe=V4_RECIPE)
    assert args.dr_scale == 1. and torch.device(args.device).type == 'cuda'
    configure_dr_scale(cfg, args.dr_scale)
    validate_source(saved, cfg)
    old_recipe = saved['training_recipe']
    assert saved['task'] == TASK and old_recipe['down']['version'] == 'rmuc2027-measured-center-v1'
    changed = ('handoff_s', 'handoff_speed_error_m_s', 'handoff_lateral_speed_m_s',
               'handoff_vertical_speed_m_s', 'handoff_accel_m_s2')
    # Historical gate-ab only compares v1 vs v2; put the non-gate recipe
    # back to the frozen source values before collecting those trajectories.
    cfg.down.curriculum = old_recipe['down']['curriculum']
    cfg.down.transition_before_edge_m = old_recipe['down']['transition_before_edge_m']
    cfg.down.transition_pitch_scale = 1.
    cfg.down.approach_speed_min_m_s = .35
    cfg.down.approach_progress_cap_m_s = 1.
    cfg.down.stall_timeout_s = 0.
    cfg.commands.velocity_initial = old_recipe['commands']['velocity_initial']
    cfg.commands.velocity_max = old_recipe['commands']['velocity_max']
    cfg.rewards.scales['down_progress'] = old_recipe['rewards']['scales']['down_progress']
    cfg.rewards.scales['down_lip_clear'] = 0.
    old_course = replace(cfg.down, **{name: old_recipe['down'][name] for name in changed},
                         handoff_soft_glitch_ticks=0)
    expected = recipe_record(cfg)
    for name in changed:
        expected['down'][name] = old_recipe['down'][name]
    expected['down']['version'] = old_recipe['down']['version']
    for name in ('handoff_soft_glitch_ticks','fixed_level_weights','transition_pitch_scale',
                 'approach_speed_min_m_s','approach_progress_cap_m_s','stall_grace_s',
                 'stall_min_speed_fraction','stall_timeout_s'):
        del expected['down'][name]
    del expected['rewards']['scales']['down_lip_clear']
    assert expected == old_recipe, 'Gate comparison must keep all non-gate settings'
    before = weight_sha(policy)
    report.update(kind='down_level0_gate_ab', randomized=True, dr_scale=1., worlds_per_batch=64,
                  seeds=seeds, checkpoint=str(path), checkpoint_sha256=source_sha, optimizer_updates=0,
                  weights_sha256_before=before, gates=['v1', 'v2'], modes={},
                  source_fingerprint=source_fingerprint(),
                  protocol='Paired scores on the same Level 0 trajectory up to its first physical termination. '
                           'Per-condition rates include common post-outer-edge steps, without censoring at gate success. '
                           'The two action modes share hashed reset/plant samples before the zero-action warm-up; '
                           'GPU contact integration need not be bitwise identical across launches.')
    initial_hashes = []
    for sampled, name in ((False, 'deterministic'), (True, 'exploration')):
        batches = [gate_batch(policy, cfg, old_course, args.device, seed, sampled) for seed in seeds]
        hashes = [b['pre_warmup_state_sha256'] for b in batches]
        if sampled:
            assert hashes == initial_hashes, 'The two action modes must receive the same resets and plant before warm-up'
        else:
            initial_hashes = hashes
        cases = [c for b in batches for c in b['cases']]
        denominator = sum(b['post_edge_samples'] for b in batches)
        assert denominator
        old_only = sum(c['success_ticks'][0] >= 0 > c['success_ticks'][1] for c in cases)
        new_only = sum(c['success_ticks'][1] >= 0 > c['success_ticks'][0] for c in cases)
        delta = old_only + new_only
        p = sum(math.comb(delta, i) for i in range(new_only, delta+1)) / (2**delta)
        gates = {}
        for index, gate in enumerate(report['gates']):
            successes = sum(c['success_ticks'][index] >= 0 for c in cases)
            bottom = sum(c['bottom_tick'] >= 0 and
                         (c['success_ticks'][index] < 0 or c['bottom_tick'] <= c['success_ticks'][index])
                         for c in cases)
            peaks = [c['max_good_ticks'][index] for c in cases]
            gates[gate] = dict(successes=successes, success_fraction=successes/len(cases),
                bottom_outs_before_decision=bottom, bottom_out_fraction_before_decision=bottom/len(cases),
                mean_max_handoff_ticks=float(np.mean(peaks)), max_handoff_ticks=max(peaks),
                condition_pass_fraction={flag: sum(b['condition_pass_counts'][index][k] for b in batches)/denominator
                                         for k, flag in enumerate(batches[0]['condition_names'])})
        followup = [c for c in cases if c['success_ticks'][1] >= 0]
        later_bottom = sum(c['success_ticks'][1] < c['bottom_tick'] <= c['success_ticks'][1] + 50
                           for c in followup)
        report['modes'][name] = dict(attempts=len(cases), gates=gates,
            post_edge_samples=denominator, finite_trajectories=len(cases),
            baseline_only_successes=old_only, candidate_only_successes=new_only,
            paired_exact_one_sided_p=p, full_episode_bottom_outs=sum(c['bottom_tick'] >= 0 for c in cases),
            candidate_post_success_bottom_outs_within_0_5s=later_bottom,
            candidate_full_0_5s_followup=sum(c['terminal_tick'] >= c['success_ticks'][1] + 50 for c in followup),
            batches=batches)
        print(name, json.dumps(dict(gates=gates, old_only=old_only, new_only=new_only, p=p), ensure_ascii=False),
              flush=True)
    after = weight_sha(policy)
    assert before == after and sha(path) == source_sha
    result = report['modes']['exploration']
    improvement = result['gates']['v2']['success_fraction'] - result['gates']['v1']['success_fraction']
    report.update(weights_sha256_after=after, weights_unchanged=True,
                  exploration_gain_fraction=improvement,
                  deadlock_relief=(improvement >= .05 and result['paired_exact_one_sided_p'] < .05), passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('physics', 'capacity', 'gate-ab'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--seed', type=int, action='append', help='Gate comparison seed (repeatable)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--dr-scale', type=float, default=1.)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--port', type=int, default=8098)
    args = parser.parse_args()
    if args.steps < 200 or (args.viewer and args.mode != 'physics'):
        parser.error('20-world physics uses at least 200 steps; viewer is only available for physics')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        report = {}
        try:
            if args.mode == 'gate-ab':
                gate_ab(args, report)
            else:
                run(args, report)
        except BaseException as error:
            report.update(passed=False, error=repr(error))
            raise
        finally:
            json.dump(report, stream, indent=2)
            stream.write('\n')
            print(json.dumps({k: v for k, v in report.items() if k not in (
                'source_fingerprint', 'recipe', 'compiled_geometry_rays', 'modes')}), flush=True)


if __name__ == '__main__':
    main()
