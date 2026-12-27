"""20-world GPU setup and 4096-world full PPO backward with both Adam steps blocked."""
import argparse
import json
import math
from pathlib import Path
import tempfile
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_up.config import PROFILE, ROUND2C, ROUND2C_SHA, TASK, recipe_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_up.env import YAW_ZONES
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    REAL_CAR_TRAINING_PLANT, configure_dr_scale, timing_record,
)
from ct_mjlab.fudan_ppo_walk.export import export
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from scripts.agent.fudan_ppo_down.check import weight_sha
from scripts.agent.fudan_ppo_down.measure_arena_lip_drop import ROOT
from scripts.agent.fudan_ppo_step.remote_training import same_state

SRC = ROOT / 'mjlab_training/src/ct_mjlab'
ROBOT = ROOT / 'resources/robots/chuanliantui_new_1/mjlab'


def source_fingerprint():
    robot_code = SRC / 'envs/chuanliantui'
    paths = [
        *PROFILE.parent.glob('*.py'), PROFILE, Path(__file__).resolve(),
        SRC / 'scripts/train.py', robot_code / 'tasks.py', robot_code / 'fudan_ppo_down/env.py',
        *(robot_code / 'fudan_ppo_walk').glob('*.py'),
        *(robot_code / 'fudan_ppo_step').glob('*.py'),
        *(robot_code / name for name in ('pd_action.py', 'huananhu_action.py', 'gas_spring.py', 'direct_can.py')),
        *(SRC / 'fudan_ppo_walk').glob('*.py'),
        *SRC.glob('rsl_rl/**/fudan*.py'), *ROBOT.glob('*.xml'), *ROBOT.glob('*.json'),
    ]
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths)}


def extrema(values):
    return [values.amin().item(), values.amax().item()]


def within(values, bounds):
    lo, hi = bounds
    assert values.isfinite().all() and (values >= lo - 1e-6).all() and (values <= hi + 1e-6).all(), extrema(values)


def check_plant(env):
    from ct_mjlab.envs.chuanliantui.direct_can import VERSION, NOISE, legacy
    d = env.cfg.domain_rand
    # 审计实际模型字段与共享底座的配置、缓冲区和执行器限制。
    before = legacy(env.cfg).domain_rand
    for key, value in REAL_CAR_TRAINING_PLANT.items():
        assert json.dumps(getattr(before, key)) == json.dumps(value), key
    assert d.direct_can == VERSION and env.cfg.normalization.noise_scales == NOISE
    assert env.action.delay_legs and env.action.disturbances.action_steps.eq(5).all()
    sim, act = env.env.sim, env.action
    assert timing_record(env.cfg) == {'physics_dt': .001, 'pd_dt': .005, 'policy_dt': .01}
    assert sim.mj_model.opt.timestep == env.env.physics_dt == .001 and env.dt == .01
    assert act.cfg.pd_decimation == 5 and act.hip_torque_response_enabled
    p = env.env._fudan_parameters
    base = act._base_id
    nominal_mass = sim.get_default_field('body_mass')[base]
    nominal_com = sim.get_default_field('body_ipos')[base]
    added_mass = p['base_mass'] - nominal_mass
    within(added_mass, d.added_mass_range)
    actual_mass = sim.model.body_mass[:, base]
    within(actual_mass / p['base_mass'], d.mass_scale_range)
    body_mass = sim.model.body_mass[:, env.robot.indexing.body_ids].sum(-1)
    com = sim.model.body_ipos[:, base] - nominal_com
    torch.testing.assert_close(com, p['com'], atol=1e-6, rtol=0.)
    within(com - com.new_tensor(d.com_offset), d.com_range)
    hip_dofs = act._motor_v_adr[[0, 1, 3, 4]]
    hip_friction = sim.model.dof_frictionloss[:, hip_dofs]
    within(hip_friction, d.hip_friction_range)
    delay, tau = act.hip_torque_delays_ms, act.hip_torque_time_constants_ms
    for i in (0, 1):
        group = act._hip_response_groups == i
        within(delay[:, group], d.hip_torque_delay_ms[i])
        within(tau[:, group], d.hip_torque_tau_ms[i])
    torch.testing.assert_close(act._hip_torque_ticks + act._hip_torque_fraction, delay)
    torch.testing.assert_close(act._hip_torque_alpha, -torch.expm1(-1. / tau))
    spring = sim.data.ctrl[:, act._spring_ids]
    assert act.cfg.spring_force_limit_n == 250.
    spring_limit = sim.mj_model.actuator_ctrlrange[act._spring_ids.cpu().numpy(), 1]
    assert (spring_limit == 250.).all()
    within(spring, (0., 250.))
    assert spring.max() > 100.
    within(act._spring_force_common_bias, d.spring_force_bias_range)
    within(act._spring_force_bias - act._spring_force_common_bias, d.spring_force_bias_diff_range)
    return dict(added_mass_before_random_scale_kg=extrema(added_mass), applied_total_mass_kg=extrema(body_mass),
        applied_base_mass_kg=extrema(actual_mass), com_offset_x_y_z_m=[extrema(com[:, i]) for i in range(3)],
        hip_friction_Nm=extrema(hip_friction), hip_delay_ms_by_group=[
            extrema(delay[:, act._hip_response_groups == i]) for i in range(2)],
        hip_tau_ms_by_group=[extrema(tau[:, act._hip_response_groups == i]) for i in range(2)],
        spring_common_bias_N=extrema(act._spring_force_common_bias), spring_ctrl_N=extrema(spring),
        spring_limit_N=act.cfg.spring_force_limit_n)


def check_warp_friction(env, seen):
    import warp as wp
    sim = env.env.sim
    contacts = sim.wp_data.contact
    count = int(wp.to_torch(sim.wp_data.nacon)[0])
    if not count:
        return 0
    pairs = wp.to_torch(contacts.geom)[:count]
    worlds = wp.to_torch(contacts.worldid)[:count]
    body_ids = torch.as_tensor(sim.mj_model.geom_bodyid.copy(), dtype=torch.long, device=env.device)
    mask = (body_ids[pairs.long().clamp_min(0)] == sim.mj_model.body('terrain').id).any(-1)
    worlds = worlds[mask].long()
    expected = env.env._fudan_parameters['friction'][worlds, None]
    actual = wp.to_torch(contacts.friction)[:count, :2][mask]
    torch.testing.assert_close(actual, expected.expand_as(actual), atol=1e-6, rtol=0.)
    seen[worlds] = actual[:, 0]
    return len(worlds)


def place_wheels(env, local_x, height, local_y=0.):
    # 在 GPU 实际模型摆放探针姿势，读取下一次传感结果。
    ids = torch.arange(env.num_envs, device=env.device)
    sim = env.env.sim
    root = env.robot.data.default_root_state.clone()
    root[:, :3] = env.terrain.env_origins
    root[:, 2] += env.action.reset_root_height + height
    root[:, 7:] = 0.
    env.robot.write_root_state_to_sim(root, env_ids=ids)
    sim.forward()
    center = sim.data.xpos[:, env.wheel_ids].mean(1)
    root[:, 0] += env.terrain.env_origins[:, 0] + local_x - center[:, 0]
    root[:, 1] += env.terrain.env_origins[:, 1] + local_y - center[:, 1]
    env.robot.write_root_state_to_sim(root, env_ids=ids)
    sim.forward()
    env.env.scene.update(dt=0.)
    sim.sense()
    env._update_state()


def check_rays(env, seen):
    first, second, top, depth = env.geometry.unbind(-1)
    zero = torch.zeros_like(first)
    profile = env.cfg.up.profile
    assert sha(ROOT / profile['measurement_path']) == profile['measurement_sha256']
    torch.testing.assert_close(env.geometry[env.tier == 4, :3],
        env.geometry.new_tensor(profile['cumulative_heights_m']).expand((env.tier == 4).sum().item(), -1))
    probes = (
        ('floor', -.06, zero, 0.),
        ('step1', depth / 2, first, 0.),
        ('step2', depth * 1.5, second, 0.),
        ('summit', env.top_start + .30, top, 0.),
        ('outside_stairs', depth / 2, zero, -.99),
        ('wide_summit', env.top_start + .55, top, -.88),
        ('buffer', env.top_end - .08, top, 0.),
        ('rim', env.top_end + .08, top + profile['rear_rim_height_m'], 0.),
    )
    bounds = {}
    for name, x, height, local_y in probes:
        actual_height = height * env.stairs
        place_wheels(env, x, actual_height, local_y)
        assert not env.ray_failed.any(), name
        torch.testing.assert_close(env.support_height, actual_height[:, None].expand_as(env.support_height),
                                   atol=.0015, rtol=0., msg=name)
        _, critic = env.observations()
        assert env.terrain_samples.shape == (env.num_envs, 77)
        expected = (env.position[:, 2, None] - env.terrain_samples - .5).clamp(-1., 1.) * 5.
        torch.testing.assert_close(critic[:, 46:123], expected)
        if name == 'floor':
            assert (env.terrain_samples[env.stairs].amax(-1) > .05).all()
        bounds[name] = dict(support_z_m=extrema(env.support_height[env.stairs]), num_worlds=env.num_envs)
        if name in ('floor', 'step1', 'step2', 'summit'):
            env.reset_idx(torch.arange(env.num_envs, device=env.device))
            place_wheels(env, -.32 if name == 'floor' else x, actual_height + .025)
            supported = torch.zeros_like(env.stairs)
            for _ in range(24):
                env.env.step(torch.zeros_like(env.action.raw_action))
                env._update_state()
                right_surface = ((env.support_height - actual_height[:, None]).abs() <= .012).all(-1)
                supported |= env.contacts.supported.all(-1) & right_surface
                check_warp_friction(env, seen)
            bounds[name]['dual_support_worlds'] = int(supported.sum())
            assert supported[env.stairs].all(), (name, supported.tolist())
    return bounds


def check_commands_and_gates(env):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_up.env import CROSSING_PAUSE
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    course = env.cfg.up
    discounts = {'nominal_state': .50, 'pitch': .70, 'ang_vel_xy': .80}
    assert env.cfg.rewards.scales['nominal_state'] == -2.5
    relative = env.position - env.terrain.env_origins
    within(-relative[:, 0], course.approach_distance_m)
    yaw = torch.rad2deg(torch.atan(env.approach_tangent))
    within(yaw, (-15., 15.))
    within(relative[:, 1] - relative[:, 0] * env.approach_tangent, (-.081, .081))
    assert not env.lane_exit(*env.wheel_section()).any()
    sampled = env.sample_yaw(8192)
    within(sampled, env.cfg.commands.yaw_range)
    fractions = (sampled != 0).float().mean(0)
    assert ((fractions - course.turn_fraction).abs() < .025).all()
    assert (sampled.amin(0) < -.48).all() and (sampled.amax(0) > .48).all()
    within(env.cruise[env.stairs], (.65, 1.15))
    assert env.cfg.commands.velocity_initial == env.cfg.commands.velocity_max == 1.15
    within(env.cruise[~env.stairs], (0., 1.2))
    within(env.commands[env.stairs, 2], (.30, .35))
    within(env.commands[~env.stairs, 2], (.26, .35))

    approach = env.geometry.new_full((env.num_envs,2), -.50)
    env.yaw_request.fill_(.42)
    env.alignment_ticks[env.stairs] = 95
    env.episode_steps.fill_(94)
    env.update_commands(approach)
    within(env.commands[env.stairs, 0], (.35, .70))
    assert (env.commands[:, 1] == .42).all()
    env.episode_steps.fill_(95)
    env.update_commands(approach)
    assert torch.equal(env.commands[:, 0], env.cruise)
    env.progress_mark -= 1.
    _, terms = env.reward()
    assert not terms['up_progress'].any()
    torch.testing.assert_close(env.progress_mark, env.position[:, 0])
    env.contacts.step_contact.fill_(True)
    for location in (-.31, env.depth*.5, env.depth*1.5, env.top_start+.11):
        place_wheels(env, location, .6)
        x, _ = env.wheel_section()
        env.update_commands(x)
        assert (env.commands[env.stairs, 1] == 0.).all()
        assert env.crossing_window(x).equal(env.stairs)
        env.linear[:, 2] = .9
        env.gravity[:] = env.gravity.new_tensor([.23, .15, -.96])
        env.angular[:, :2] = env.angular.new_tensor([.8, -.6])
        env.height.copy_(env.commands[:, 2]-.025)
        _, full = FudanEnv.reward(env)
        original_support = env.contacts.supported.clone()
        assert (full['base_height'] > 0.).all()
        for left, right in ((True, True), (False, False), (True, False), (False, True)):
            env.contacts.supported[:, 0] = left
            env.contacts.supported[:, 1] = right
            _, gated = env.reward()
            expected = full['base_height'].clone()
            if not (left and right):
                expected[env.stairs] = 0.
            torch.testing.assert_close(gated['base_height'], expected, rtol=0., atol=0.)
        env.contacts.supported.copy_(original_support)
        _, terms = env.reward()
        for key, fraction in discounts.items():
            # 同一物理状态分别计算原始值与折扣值，排除 0 除以 0 的假通过。
            assert (full[key][env.stairs] < 0.).any() and (full[key][~env.stairs] < 0.).any()
            torch.testing.assert_close(terms[key][env.stairs], full[key][env.stairs]*fraction, atol=1e-9, rtol=1e-6)
            torch.testing.assert_close(terms[key][~env.stairs], full[key][~env.stairs], atol=1e-9, rtol=1e-6)
        for term in CROSSING_PAUSE:
            assert (terms[term][env.stairs] == 0.).all(), term
        assert (terms['roll'] < 0.).all()
        assert (terms['collision'][~env.stairs] < 0.).all()
    speed = env.commands[:, 0].clone()
    env.update_commands((env.top_start + .13)[:, None].expand(-1, 2))
    torch.testing.assert_close(env.commands[env.stairs, 0], speed[env.stairs] - .03)
    torch.testing.assert_close(env.commands[env.stairs, 1], torch.full_like(speed[env.stairs], .15))

    env.contacts.side_step.copy_(env.stairs)
    env.reflex_ticks.zero_()
    env.side_previous.zero_()
    wheel_z = env.previous_wheel_z.clone()
    for tick in range(19):
        guidance = env.lift_reflex(env.stairs, wheel_z + .005*(tick+1))
        if tick < 18:
            assert (guidance[env.stairs] > 0.).all()
        else:
            assert not guidance.any()
    assert env.reflex_seen.equal(env.stairs)
    env.stage.zero_()
    failed = torch.zeros_like(env.stairs)
    support = torch.zeros_like(env.support)
    for i in range(3):
        support.zero_()
        support[:, 0, i] = env.stairs
        assert not any(event.any() for event in env.advance_stages(support, failed))
        support[:, 1, i] = env.stairs
        assert env.advance_stages(support, failed)[i].equal(env.stairs)
        assert not any(event.any() for event in env.advance_stages(support, failed))
    env.gravity[:] = env.gravity.new_tensor([0., 0., -1.])
    env.angular.zero_()
    velocity = torch.zeros_like(env.linear)
    velocity[:, 0] = env.commands[:, 0] = course.handoff_target_m_s
    accel = torch.zeros_like(speed)
    need = math.ceil(course.handoff_s / env.dt)
    assert need == 50
    for _ in range(need-1):
        assert not env.update_handoff(env.stairs, velocity, accel, failed).any()
    assert not env.update_handoff(env.stairs, velocity, accel+5., failed).any()
    assert not env.handoff_ticks.any()
    for _ in range(need-1):
        assert not env.update_handoff(env.stairs, velocity, accel, failed).any()
    assert env.update_handoff(env.stairs, velocity, accel, failed).equal(env.stairs)
    assert not env.update_handoff(failed, velocity, accel, failed).any()
    assert not env.handoff_ticks.any()
    # 真实一步确认长接触标记只会使平地提前失败。
    env.reset_idx(torch.arange(env.num_envs, device=env.device))
    env.contacts.failed.fill_(True)
    _, _, _, done, _, _ = env.step(torch.zeros_like(env.action.raw_action), auto_reset=False)
    assert done.equal(~env.stairs)
    return dict(spawn_distance_m=extrema(-relative[:, 0]), spawn_yaw_deg=extrema(yaw),
        turn_fraction_sample=dict(zip(YAW_ZONES, fractions.tolist())), alignment_to_runup=True,
        three_stages_ordered_and_once=True, continuous_crossing_pause=list(CROSSING_PAUSE),
        crossing_discounts_verified=discounts, outside_discount=1., dual_support_height_gate_verified=True,
        strict_handoff_ticks=need, lift_window_ticks=18, contact_termination_flat_only=True)


def check_kinematics(cfg):
    """Solve all passive pin/spring coordinates at fixed base orientation without stepping."""
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import ResetGeometry
    from ct_mjlab.envs.chuanliantui.model import ACTUATED_JOINTS

    solver = ResetGeometry()
    nominal = np.array([solver.baseline[n] for n in ACTUATED_JOINTS])
    legs = [0, 1, 3, 4]
    np.testing.assert_allclose(nominal[legs], cfg.control.nominal_leg_positions, atol=1e-8)
    action = np.array(cfg.up.ff_action)
    assert cfg.control.leg_position_scale == .5

    def measure(gain):
        target = nominal.copy()
        target[legs] += cfg.control.leg_position_scale * gain * action[legs]
        pose = solver.solve(target)
        assert pose['closed_chain_residual_m'] < 1e-8
        base = solver.data.body('base_link')
        return np.array([(solver.data.body(name).xpos-base.xpos) @ base.xmat.reshape(3, 3)
                         for name in ('lfwheel', 'rfwheel')])

    start = measure(0.)
    axes = solver.data.xaxis[[solver.model.joint(n).id for n in ('lfwheel', 'rfwheel')]]
    forward = axes[:, 1] * action[[2, 5]]
    assert (action[[2, 5]] == 0.).all() and (forward == 0.).all()
    full = measure(1.) - start
    scaled = measure(cfg.up.k_ff) - start
    path = np.stack([measure(t)-start for t in np.linspace(0., 1., 15)])
    assert np.all((full[:, 2] >= .150) & (full[:, 2] <= .210))
    assert np.all(np.diff(path[:, :, 2], axis=0) > 0.)
    assert abs(path[:, 0, 2] - path[:, 1, 2]).max() < 1e-5
    assert abs(path[:, :, 0]).max() < .005
    return dict(action=action.tolist(), delta_leg_rad=(action[legs]*.5).tolist(),
        wheel_forward_action=forward.tolist(), nominal_wheel_xyz_m=start.tolist(),
        dz_m=full[:, 2].tolist(), dx_m=full[:, 0].tolist(), k_ff=cfg.up.k_ff,
        scaled_dz_m=scaled[:, 2].tolist(), max_sweep_abs_dx_m=float(abs(path[:, :, 0]).max()),
        scope='MuJoCo closed-chain kinematics relative to base_link, not a dynamic lift measurement')


def check_feedforward(runner):
    env = runner.env
    from ct_mjlab.envs.chuanliantui.fudan_ppo_up.config import training_gain
    assert len(env.ff_wave) == 24 and env.k_ff == .70
    assert not env.ff_vector[[2, 5]].any()
    schedule = [training_gain(i) for i in range(2500, 3501)]
    np.testing.assert_allclose(schedule, np.linspace(.70, .20, 1001), atol=1e-12, rtol=0.)
    assert training_gain(2499) == .70 and training_gain(3501) == .20
    assert env.ff_wave[0] == env.ff_wave[-1] == 0.
    assert runner.alg.symmetry_loss_coef == 0.
    obs, critic, history = runner.initialize_rollout()
    x = env.geometry.new_full((env.num_envs, 2), -.05)
    env.contacts.side_step.fill_(True)
    assert not env.advance_feedforward(x - 1.).any()
    assert env.advance_feedforward(x).equal(env.stairs)
    # 覆盖上一级脉冲尚有三拍时已经晋级的情形。脉冲结束后下一沿立刻可用。
    for start_stage in (0, 1):
        env.stage[env.stairs] = start_stage
        env.ff_ticks.zero_()
        env.ff_cooldown.zero_()
        assert env.advance_feedforward(x).equal(env.stairs)
        assert (env.ff_trigger_stage[env.stairs] == start_stage).all()
        for tick in range(24):
            if tick == 21:
                support = torch.zeros_like(env.support)
                support[:, :, start_stage] = env.stairs[:, None]
                env.advance_stages(support, torch.zeros_like(env.stairs))
            assert not env.advance_feedforward(x).any()
        assert not env.ff_ticks.any() and not env.ff_cooldown.any()
        assert env.advance_feedforward(x).equal(env.stairs)
        assert (env.ff_trigger_stage[env.stairs] == start_stage+1).all()
    waveform = []
    for tick in range(24):
        factor = .70 * .5 * (1.-math.cos(2.*math.pi*tick/23))
        expected = factor * env.ff_vector * env.stairs[:, None]
        torch.testing.assert_close(env.feedforward_action(), expected)
        assert not env.feedforward_action()[:, [2, 5]].any()
        waveform.append(factor)
        assert not env.advance_feedforward(x).any()
    for tick in range(4):
        assert (env.ff_cooldown[env.stairs] == 4-tick).all()
        assert not env.feedforward_action().any() and not env.advance_feedforward(x).any()
    assert env.advance_feedforward(x).equal(env.stairs)
    # 同一拍有单轮支撑、双轮承重及失败三类样本，只有成功晋级的环境能消除旧冷却。
    stairs = env.stairs.nonzero().flatten()
    promoted, single, failed, expiring = stairs[:4]
    blocked = torch.zeros_like(env.stairs)
    blocked[failed] = True
    for level in (1, 2, 3):
        env.ff_ticks.zero_()
        env.ff_ticks[expiring] = 1
        env.ff_cooldown[stairs] = 3
        env.ff_cooldown[expiring] = 0
        env.stage[stairs] = level-1
        support = torch.zeros_like(env.support)
        support[stairs[:4], :, level-1] = True
        support[single, 1, level-1] = False
        env.ff_trigger_stage[expiring] = level-1
        env.advance_stages(support, blocked)
        assert env.ff_cooldown[promoted] == 0
        assert env.ff_cooldown[single] == env.ff_cooldown[failed] == 3
        assert (env.ff_cooldown[stairs[4:]] == 3).all()
        triggered = env.advance_feedforward(x)
        assert bool(triggered[promoted]) == (level < 3)
        assert not triggered[single] and not triggered[failed] and not triggered[expiring]
        assert env.ff_cooldown[expiring] == 0
    env.stage.zero_()
    env.ff_cooldown.zero_()
    env.ff_ticks[env.stairs] = 15
    env.k_ff = 0.
    assert not env.feedforward_action().any()
    env.k_ff = .70
    offset = env.feedforward_action()
    action = runner.alg.act(obs, history, critic)
    policy = action.clone()
    obs, critic, reward, done, info, history = env.step(action, auto_reset=False)
    runner.alg.process_env_step(reward, done, info, obs)
    torch.testing.assert_close(env.action._raw_actions, (policy+offset).clamp(-100.,100.))
    assert torch.equal(action, policy) and torch.equal(runner.alg.storage.actions[0], policy)
    assert torch.equal(env.previous[:, :, 0], policy) and torch.equal(obs[:, -6:], policy)
    assert torch.equal(history[:, -6:], policy) and torch.equal(critic[:, 22:28], policy)
    runner.alg.storage.clear()
    env.reset_idx(torch.arange(env.num_envs, device=env.device))
    assert not any(v.any() for v in (env.ff_ticks, env.ff_cooldown, env.ff_count,
                                      env.action.feedforward, env.action.raw_action))
    assert (env.ff_trigger_stage == -1).all()
    return dict(physical_action_verified=True, ppo_and_last_action_policy_only=True,
                k_ff=.70, annealing_verified=True, gains_2500_to_3500_every_100=schedule[::100],
                wheel_ff_zero=True, duration_ticks=24, cooldown_ticks=4, waveform=waveform, stage_reset=True,
                exact_zero_endpoints=True, mid_pulse_promotion_no_cooldown=True,
                same_tick_retrigger=True, failed_and_single_wheel_cooldown_preserved=True,
                promotion_at_pulse_end_verified=True)


def check_logging(runner):
    runner.log_task_metrics()
    runner.writer.flush()
    rows = [json.loads(line) for line in (runner.log_dir / 'episodes.jsonl').read_text().splitlines()]
    assert rows and any(row['level'] == 0 for row in rows) and any(row['level'] > 0 for row in rows)
    assert all(0. <= row['nonwheel_contact_rate'] <= 1. and row['nonwheel_contact_peak_N'] >= 0. for row in rows)
    assert all(row['step1_pass'] >= row['step2_pass'] >= row['step3_pass'] >= row['handoff'] for row in rows)
    tags = EventAccumulator(str(runner.log_dir)).Reload().Tags()['scalars']
    required = ('Up/yaw_approach_mae_rad_s', 'Up/yaw_flat_mae_rad_s', 'Up/active_nonwheel_contact_peak_N')
    assert all(tag in tags for tag in required), tags
    assert 'Up/k_ff' in tags and any(t.endswith('/ff_trigger_rate') for t in tags)
    assert all(r['k_ff'] == .70 and r['ff_trigger_rate'] == float(r['ff_count'] > 0) for r in rows)
    for key in ('step1_pass', 'step2_pass', 'step3_pass', 'handoff', 'side_contact', 'contact_failed'):
        assert any(tag.endswith(f'/{key}_fraction') for tag in tags)
    return dict(episodes_jsonl_rows=len(rows), tags=tags)


def check_interface(runner, output):
    checkpoint = runner.save('model_zero_update_interface_check.pt')
    policy, saved = load_policy(checkpoint)
    assert saved['iterations'] == saved['primary_updates'] == saved['encoder_updates'] == 0
    for key, value in runner.policy.state_dict().items():
        assert torch.equal(value.cpu(), policy.state_dict()[key]), key
    with tempfile.TemporaryDirectory(dir=output, prefix='interface-') as temporary:
        exported = Path(temporary) / 'export'
        export(checkpoint, exported)
        interface = json.loads((exported / 'interface.json').read_text())
    assert interface['input'] == {'obs': [1, 25], 'obs_history': [1, 125]}
    assert interface['output'] == {'actions': [1, 6]}
    assert interface['pd_dt_s'] == .005 and interface['policy_dt_s'] == .010
    return interface


def check(args, report):
    count = 20 if args.mode == 'physics' else 4096
    cfg, ppo = task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg, args.dr_scale)
    device = args.device
    torch.set_num_threads(1)
    torch.manual_seed(ppo.seed)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    checkpoint = args.checkpoint or ROUND2C
    source_sha = sha(checkpoint)
    if args.checkpoint is None:
        assert source_sha == ROUND2C_SHA
    report.update(kind='up_gpu_precheck' if args.mode == 'physics' else 'up_gpu_capacity',
        passed=False, optimizer_updates=0, num_envs=count, source_fingerprint=source_fingerprint(),
        recipe=recipe_record(cfg), initialization_sha256=source_sha, timing=timing_record(cfg),
        device=torch.cuda.get_device_name(device), initial_gpu_free_total_bytes=list(torch.cuda.mem_get_info(device)))
    expected_counts = [3, 4, 5, 5, 3] if count == 20 else [614, 819, 1024, 1024, 615]
    viewer = None
    env, _ = task_registry.make_env(TASK, env_cfg=cfg, train_cfg=ppo, num_envs=count, device=device)
    try:
        assert torch.bincount(env.tier, minlength=5).tolist() == expected_counts
        report['worlds_flat_then_tiers_1_to_4'] = expected_counts
        orig_levels, orig_types = (getattr(env.terrain, key).clone() for key in ('terrain_levels', 'terrain_types'))
        with tempfile.TemporaryDirectory(dir=args.output, prefix=f'{args.mode}-') as temporary:
            runner, _ = task_registry.make_alg_runner(env, TASK, train_cfg=ppo,
                log_dir=Path(temporary), device=device)
            try:
                resume = args.mode == 'capacity' and source_sha == ROUND2C_SHA
                if resume:
                    runner.load(checkpoint)
                    report['restoration'] = runner.restoration
                    assert runner.iteration == 2500 and runner.primary_updates == runner.encoder_updates == 50000
                    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                    for key in ('optimizer_state_dict', 'encoder_optimizer_state_dict'):
                        states = saved[key]['state']
                        assert states and all(float(item['step']) == 50000 for item in states.values())
                        assert all(item['exp_avg'].isfinite().all() and item['exp_avg_sq'].isfinite().all()
                                   for item in states.values())
                else:
                    report['transfer'] = runner.initialize_from_ppo(checkpoint)
                counters = (runner.iteration, runner.transitions, runner.primary_updates, runner.encoder_updates)
                source_policy, _ = load_policy(checkpoint, device=device)
                assert all(torch.equal(value, source_policy.state_dict()[key])
                           for key, value in runner.policy.state_dict().items())
                del source_policy
                before = weight_sha(runner.policy)
                gradients = dict(primary_updates=0, encoder_updates=0)
                memory_free = []
                seen = torch.full((count,), -1., device=device)

                def inspect_gradient(optimizer, counter):
                    tensors = [param.grad for group in optimizer.param_groups for param in group['params']
                               if param.grad is not None]
                    assert tensors and torch.stack([tensor.isfinite().all() for tensor in tensors]).all(), counter
                    gradients[counter] += 1
                    memory_free.append(torch.cuda.mem_get_info(device)[0])

                with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('Adam update forbidden in setup')):
                    with torch.inference_mode():
                        if args.mode == 'physics':
                            report['kinematics'] = check_kinematics(cfg)
                            report['feedforward'] = check_feedforward(runner)
                            runner.initialize_rollout()
                            report['shared_plant'] = check_plant(env)
                            report['commands_and_gates'] = check_commands_and_gates(env)
                            report['gpu_surface_rays'] = check_rays(env, seen)
                            if args.viewer:
                                from scripts.agent.fudan_ppo_down.check import start_viewer
                                viewer, scene = start_viewer(env, args.port)
                        obs, critic, history = runner.initialize_rollout()
                        if resume:
                            assert env.k_ff == .6995
                            report['first_rollout_k_ff'] = env.k_ff
                        assert (obs.shape, critic.shape, history.shape) == ((count, 25), (count, 141), (count, 125))
                        assert env.cfg.normalization.command == [2., .25, 5.]
                        assert torch.equal(obs, history[:, -25:])
                        assert torch.equal(obs[:, 6:9], critic[:, 9:12])
                        if args.mode == 'capacity':
                            aligned = env.alignment_ticks[env.stairs]
                            fraction = (aligned > 0).float().mean().item()
                            assert .22 < fraction < .28
                            within(aligned[aligned > 0], (75, 125))
                            assert not env.lane_exit(*env.wheel_section()).any()
                            report['alignment_fraction'] = fraction
                            report['sampled_turn_fraction'] = dict(zip(YAW_ZONES, (env.yaw_request != 0.).float().mean(0).tolist()))
                        torch.cuda.synchronize(device)
                        started = time.monotonic()
                        steps = runner.num_steps_per_env if args.mode == 'capacity' else args.steps
                        finite = torch.ones((), device=device, dtype=torch.bool)
                        invalid = torch.zeros(count, device=device, dtype=torch.bool)
                        clean = torch.zeros_like(invalid)
                        events = torch.zeros(4, device=device, dtype=torch.long)
                        term_min = obs.new_full((len(cfg.rewards.scales),), float('inf'))
                        term_max = obs.new_full((len(cfg.rewards.scales),), -float('inf'))
                        for tick in range(steps):
                            frame_start = time.monotonic()
                            if args.mode == 'capacity':
                                action = runner.alg.act(obs, history, critic)
                            else:
                                action, _ = runner.policy.act_inference(obs, history)
                            assert action.shape == (count, 6)
                            obs, critic, reward, done, info, history = env.step(action)
                            terms = torch.stack([info['terms'][key] for key in cfg.rewards.scales])
                            finite &= torch.stack([value.isfinite().all() for value in
                                (obs, critic, history, action, terms, reward, env.terrain_samples)]).all()
                            term_min = torch.minimum(term_min, terms.amin(-1))
                            term_max = torch.maximum(term_max, terms.amax(-1))
                            torch.testing.assert_close(reward, terms.sum(0), atol=1e-6, rtol=1e-5)
                            assert torch.equal(obs, history[:, -25:])
                            invalid |= ~info['terrain_valid']
                            clean |= env.contacts.supported.all(-1) & ~env.contacts.step_contact
                            events += torch.stack([info[key].sum() for key in ('up_step1', 'up_step2', 'up_step3', 'up_success')])
                            if args.mode == 'capacity':
                                runner.alg.process_env_step(reward, done, info, obs)
                                assert torch.equal(runner.alg.storage.actions[tick], action)
                            elif tick % 20 == 0:
                                check_warp_friction(env, seen)
                            if viewer and tick % 3 == 0:
                                scene.update(env.env.sim.data)
                                time.sleep(max(0., .03 - (time.monotonic() - frame_start)))
                        if args.mode == 'capacity':
                            runner.alg.compute_returns(torch.cat((critic, runner.policy.encode(history)), -1))
                        torch.cuda.synchronize(device)
                        report['rollout_seconds'] = time.monotonic() - started
                        assert bool(finite) and not invalid.any()
                        assert clean.any() and not env.contacts.capacity_overflow.any()
                        report.update(rollout_steps=steps, physics_steps=env.contacts.total_ticks,
                            transitions=steps * count, rollout_transitions_per_s=steps * count / report['rollout_seconds'],
                            actual_rollout_pass_events=dict(zip(('step1', 'step2', 'step3', 'handoff'), events.tolist())),
                            reward_term_range=dict(zip(cfg.rewards.scales, zip(term_min.tolist(), term_max.tolist()))),
                            ray_failure_worlds=int(invalid.sum()), clean_dual_wheel_support_worlds=int(clean.sum()))
                    memory_free.append(torch.cuda.mem_get_info(device)[0])
                    if args.mode == 'capacity':
                        runner.alg.optimizer_step = inspect_gradient
                        started = time.monotonic()
                        losses = runner.alg.update()
                        torch.cuda.synchronize(device)
                        expected = ppo.algorithm.num_mini_batches * ppo.algorithm.num_learning_epochs
                        assert all(math.isfinite(v) for v in losses) and set(gradients.values()) == {expected}
                        report.update(backward_seconds=time.monotonic() - started, backward_batches=gradients,
                            losses=list(losses), minibatch_size=steps * count // ppo.algorithm.num_mini_batches)
                    else:
                        assert (seen >= 0.).all(), seen.tolist()
                        within(seen, cfg.domain_rand.ground_friction_range)
                        report['warp_actual_contact_friction'] = dict(worlds=count, sampled_range=extrema(seen),
                            configured_range=cfg.domain_rand.ground_friction_range,
                            atol_vs_assigned_mu=1e-6, target_surfaces=['floor', 'step1', 'step2', 'summit'])
                        report['episode_logging'] = check_logging(runner)
                        report['deployment_interface'] = check_interface(runner, args.output)
                assert counters == (runner.iteration, runner.transitions, runner.primary_updates, runner.encoder_updates)
                if resume:
                    for key, opt in (('optimizer_state_dict', runner.alg.optimizer),
                                     ('encoder_optimizer_state_dict', runner.alg.extra_optimizer)):
                        assert same_state(saved[key]['state'], opt.state_dict()['state'])
                    report['adam_moments_and_steps_unchanged'] = True
                    report['lr_after_dry_scheduler'] = runner.alg.learning_rate
                else:
                    assert not runner.alg.optimizer.state and not runner.alg.extra_optimizer.state
                assert torch.equal(orig_levels, env.terrain.terrain_levels)
                assert torch.equal(orig_types, env.terrain.terrain_types)
                after = weight_sha(runner.policy)
                assert before == after and sha(checkpoint) == source_sha
                sim = env.env.sim.wp_data
                report.update(all_network_parameters_exactly_equal_source=True, adam_state_empty=not resume,
                    weights_sha256_before=before, weights_sha256_after=after,
                    contact_peak_global=int(env.contacts.global_contact_peak),
                    constraint_peak_per_env=int(env.contacts.constraint_peak),
                    warp_contact_capacity_global=int(sim.contact.geom.shape[0]),
                    warp_constraint_capacity_per_env=int(sim.efc.force.shape[1]),
                    capacity_overflow=bool(env.contacts.capacity_overflow.any()),
                    peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    minimum_sampled_gpu_free_bytes=min(memory_free), passed=True)
            finally:
                runner.writer.close()
    finally:
        if viewer:
            viewer.stop()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('physics', 'capacity'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dr-scale', type=float, default=1.)
    parser.add_argument('--steps', type=int, default=920)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--port', type=int, default=8794)
    args = parser.parse_args()
    if torch.device(args.device).type != 'cuda' or not torch.cuda.is_available():
        parser.error('MuJoCo Warp GPU is required')
    if args.mode == 'physics' and args.steps < 920:
        parser.error('Physics check requires >=920 policy steps to include complete episodes')
    if args.viewer and args.mode != 'physics':
        parser.error('--viewer applies to the 20-environment physics check')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / ('precheck.json' if args.mode == 'physics' else 'capacity4096.json')
    report = dict(passed=False)
    with path.open('x') as stream:
        try:
            check(args, report)
        except BaseException:
            report.update(passed=False, error=traceback.format_exc())
            raise
        finally:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
    print(f'{path}: passed')


if __name__ == '__main__':
    main()
