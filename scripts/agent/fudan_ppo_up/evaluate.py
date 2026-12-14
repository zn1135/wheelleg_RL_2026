"""Frozen 100 Hz highland evaluation on MuJoCo Warp, with 1 ms contact accounting."""
import argparse
from collections import Counter
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_up.config import TASK, SOURCE_SHA, ROUND2C_SHA, RECIPE, recipe_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_up.env import YAW_ZONES
from ct_mjlab.envs.chuanliantui.fudan_ppo_up.runner import CRITIC_HEIGHTS
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale, timing_record
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from scripts.agent.fudan_ppo_down.check import weight_sha
from .check import source_fingerprint


FLAT_YAW = (-.50, -.25, .25, .50)
FLAT_SPEED = (.30, .70, 1.10)
FLAT_HEIGHT = (.26, .30, .35)
FIELDS = ('cmd_vx', 'cmd_yaw', 'cmd_height', 'world_vx', 'world_vy', 'world_vz', 'yaw_rate',
          'gravity_x', 'gravity_y', 'gravity_z', 'left_x', 'right_x', 'left_y', 'right_y',
          'left_z', 'right_z', 'left_surface', 'right_surface', 'left_loaded', 'right_loaded',
          'side_contact', 'nonwheel_ticks', 'peak_N', 'clean_step', 'stage', 'handoff_ticks',
          'reflex_seen', 'contact_failed', 'up_success', 'up_failure', 'timeout', 'lane_exit',
          'field_exit', 'top_exit', 'fallen', 'terrain_valid', 'approach', 'flat', 'summit',
          'ff_trigger', 'ff_gain', 'policy_lf0', 'exec_lf0',
          'policy_lfwheel', 'policy_rfwheel', 'exec_lfwheel', 'exec_rfwheel', 'pitch_rate')


def save_json(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def set_flat_commands(env, obs, history, fixed, *, initial=False):
    ids, yaw, speed, height = fixed
    if not len(ids):
        return
    if initial:
        env.cruise[ids] = speed
        env.commands[ids, 0] = speed
        env.commands[ids, 2] = height
    env.commands[ids, 1] = torch.where(env.episode_steps[ids] < round(env.cfg.up.flat_brake_s/env.dt), yaw, 0.)
    scaled = env.commands[ids] * env.command_scale
    obs[ids, 6:9] = scaled
    frames = history.view(env.num_envs, 5, 25)
    if initial:
        frames[ids, :, 6:9] = scaled[:, None]
    else:
        frames[ids, -1, 6:9] = scaled


def capture_step(env, command, zones, info):
    x, y = env.wheel_section()
    z = env.env.sim.data.xpos[:, env.wheel_ids, 2]
    return torch.column_stack((command, env.robot.data.root_link_lin_vel_w, env.angular[:, 2], env.gravity,
        x, y, z, env.support_height, env.contacts.supported, env.contacts.side_step,
        env.contacts.nonwheel_ticks, env.contacts.peak.amax(-1), env.contacts.clean_step,
        env.stage, env.handoff_ticks, env.reflex_seen, env.contacts.failed,
        info['up_success'], info['up_failure'], info['time_outs'], info['up_lane_exit'],
        info['up_field_exit'], info['up_top_exit'], info['up_fallen'], info['terrain_valid'], zones,
        info['ff_trigger'], env.action.feedforward[:, 0]/env.ff_vector[0],
        env.action.raw_action[:, 0], env.action._raw_actions[:, 0],
        env.action.raw_action[:, [2, 5]], env.action._raw_actions[:, [2, 5]], env.angular[:, 1]))


def pulse_masks(stage, triggered, duration, cooldown):
    """Replay the timer at contact processing, including the promotion on the same tick."""
    t = np.arange(len(stage))
    previous = np.maximum.accumulate(np.where(triggered, t, -100000))
    previous = np.r_[-100000, previous[:-1]]
    trigger_stage = stage[previous.clip(min=0)]
    age = t - previous
    pulse = age <= duration
    cooling = (age > duration) & (age <= duration+cooldown) & (stage == trigger_stage)
    return pulse, cooling


def score_episode(index, level, trace, geometry, course, initial_velocity, dt):
    """Independently reconstruct passage and the uninterrupted handoff from the GPU trace."""
    columns = {name: trace[:, i] for i, name in enumerate(FIELDS)}
    x = trace[:, FIELDS.index('left_x'):FIELDS.index('right_x')+1]
    surface = trace[:, FIELDS.index('left_surface'):FIELDS.index('right_surface')+1]
    loaded = trace[:, FIELDS.index('left_loaded'):FIELDS.index('right_loaded')+1] > 0
    depth = geometry[3]
    landing = np.zeros_like(x, dtype=np.int32)
    if level:
        edges = [0., depth, 2*depth, 2*depth + course.profile['summit_depth_m']]
        for i, height in enumerate(geometry[:3]):
            valid = ((x >= edges[i] + course.edge_margin_m) & (x < edges[i+1] - course.edge_margin_m)
                     & (abs(surface - height) <= course.support_height_tolerance_m) & loaded)
            landing[valid] = i+1
    failed = columns['up_failure'].astype(bool)
    timeout = columns['timeout'].astype(bool)
    reached = np.minimum(landing[:, 0], landing[:, 1])
    reached[failed | timeout] = 0
    stage = np.maximum.accumulate(reached)
    np.testing.assert_array_equal(stage, columns['stage'])
    velocity = trace[:, 3:6]
    acceleration = np.linalg.norm(np.diff(velocity[:, :2], axis=0,
        prepend=initial_velocity[None, :2]), axis=1) / dt
    roll = np.abs(np.arctan2(-columns['gravity_y'], -columns['gravity_z']))
    pitch = np.abs(np.arcsin(np.clip(columns['gravity_x'], -1., 1.)))
    stable = ((reached == 3) & (x.min(axis=1) >= 2*depth + course.handoff_depth_m)
        & (columns['clean_step'] > 0) & (abs(columns['cmd_vx'] - course.handoff_target_m_s) <= .10)
        & (abs(velocity[:, 0] - course.handoff_target_m_s) <= course.handoff_speed_error_m_s)
        & (abs(velocity[:, 1]) <= course.handoff_lateral_speed_m_s)
        & (abs(velocity[:, 2]) <= course.handoff_vertical_speed_m_s)
        & (abs(columns['yaw_rate']) <= course.handoff_yaw_rate_rad_s)
        & (acceleration <= course.handoff_accel_m_s2)
        & (np.maximum(roll, pitch) <= np.deg2rad(course.handoff_angle_deg)))
    ticks = np.arange(1, len(trace)+1)
    streak = ticks - np.maximum.accumulate(np.where(stable, 0, ticks))
    np.testing.assert_array_equal(streak, columns['handoff_ticks'])
    handoff = bool(streak[-1] >= round(course.handoff_s/dt))
    assert handoff == bool(columns['up_success'][-1])
    reason = 'handoff' if handoff else ('flat_complete' if not level else 'timeout')
    if failed[-1]:
        reason = next((name for name in ('fallen', 'lane_exit', 'top_exit', 'field_exit')
                       if columns[name][-1]), 'contact' if columns['terrain_valid'][-1] else 'ray_failure')
    peak = float(columns['peak_N'][-1])
    expected_gain = np.zeros(len(trace))
    window = np.hanning(round(course.ff_duration_s/dt)) * course.k_ff
    triggers = np.flatnonzero(columns['ff_trigger'])
    assert not len(triggers) or course.k_ff > 0.
    pulse, cooling = pulse_masks(stage, columns['ff_trigger'], len(window), round(course.ff_cooldown_s/dt))
    eligible = ((level > 0) & (stage < 3) & (columns['side_contact'] > 0)
                & (x.max(axis=1) >= -course.crossing_before_m)
                & (x.min(axis=1) < 2*depth + course.crossing_after_m))
    np.testing.assert_array_equal(eligible & ~pulse & ~cooling & (course.k_ff > 0), columns['ff_trigger'])
    for trigger in triggers:
        start = trigger + 1
        end = min(start+len(window), len(trace))
        expected_gain[start:end] = window[:end-start]
    np.testing.assert_allclose(columns['ff_gain'], expected_gain, atol=1e-6)
    row = dict(env=index, level=int(level), duration_s=len(trace)*dt, outcome=reason,
        step1_pass=bool(stage[-1]>=1), step2_pass=bool(stage[-1]>=2), step3_pass=bool(stage[-1]>=3),
        handoff=handoff, best_handoff_ticks=int(streak.max()), max_dual_wheel_x_m=float(x.min(axis=1).max()),
        side_contact=bool(columns['side_contact'].any()), lift_trigger=bool(columns['reflex_seen'].any()),
        k_ff=course.k_ff, ff_count=len(triggers), ff_trigger_rate=float(len(triggers)>0),
        contact_failed=bool(columns['contact_failed'].any()), nonwheel_contact_peak_N=peak,
        nonwheel_contact_ticks=int(columns['nonwheel_ticks'][-1]),
        nonwheel_contact_rate=float(columns['nonwheel_ticks'][-1]/(10*len(trace))))
    for zone in YAW_ZONES:
        mask = (columns[zone] > 0) & (columns['cmd_yaw'] != 0)
        error = abs(columns['cmd_yaw'] - columns['yaw_rate'])
        row[f'yaw_{zone}_samples'] = int(mask.sum())
        row[f'yaw_{zone}_mae_rad_s'] = float(error[mask].mean()) if mask.any() else None
    return row


def aggregate(rows):
    count = len(rows)
    summary = dict(episodes=count, outcome_counts=dict(Counter(row['outcome'] for row in rows)))
    for key in ('step1_pass', 'step2_pass', 'step3_pass', 'handoff', 'side_contact', 'lift_trigger', 'contact_failed'):
        amount = sum(row[key] for row in rows)
        summary[key] = dict(count=amount, fraction=amount/count)
    summary['nonwheel_contact_rate'] = float(np.mean([r['nonwheel_contact_rate'] for r in rows]))
    summary['ff_trigger_rate'] = sum(r['ff_trigger_rate'] for r in rows)/count
    summary['ff_trigger_count'] = sum(r['ff_count'] for r in rows)
    summary['nonwheel_episode_fraction'] = sum(r['nonwheel_contact_ticks'] > 0 for r in rows)/count
    peaks = [r['nonwheel_contact_peak_N'] for r in rows]
    summary['nonwheel_contact_peak_N'] = max(peaks)
    summary['nonwheel_episode_peak_p95_N'] = float(np.percentile(peaks, 95))
    for zone in YAW_ZONES:
        key, n = f'yaw_{zone}_mae_rad_s', f'yaw_{zone}_samples'
        samples = sum(row[n] for row in rows)
        summary[n] = samples
        summary[key] = sum(row[key]*row[n] for row in rows if row[n])/samples if samples else None
    return summary


def video_cases(rows):
    selected = {}
    for tier in (3, 4):
        cohort = [r for r in rows if r['level'] == tier]
        successes = [r for r in cohort if r['handoff']]
        failures = [r for r in cohort if not r['handoff']]
        if successes:
            median = np.median([r['duration_s'] for r in successes])
            selected[f'level{tier}_handoff'] = min(successes, key=lambda r: abs(r['duration_s']-median))
        if failures:
            typical = Counter(r['outcome'] for r in failures).most_common(1)[0][0]
            group = [r for r in failures if r['outcome']==typical]
            median = np.median([r['max_dual_wheel_x_m'] for r in group])
            selected[f'level{tier}_failure'] = min(group, key=lambda r: abs(r['max_dual_wheel_x_m']-median))
            if not successes:
                best = max(failures, key=lambda r: (r['step3_pass'], r['step2_pass'], r['step1_pass'],
                                                     r['best_handoff_ticks'], r['max_dual_wheel_x_m']))
                if best['env'] != selected[f'level{tier}_failure']['env']:
                    selected[f'level{tier}_best_attempt'] = best
    return selected


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(1)
    seed = 20261211
    torch.manual_seed(seed)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    device = 'cuda:0'
    cfg, ppo = task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg, 1.)
    count = 4096
    fingerprint = sha(args.checkpoint)
    policy, saved = load_policy(args.checkpoint, device=device)
    assert saved['task'] == TASK and saved['training_recipe'] == recipe_record(cfg)
    assert saved['critic_observation'] == CRITIC_HEIGHTS and saved['control_timing'] == timing_record(cfg)
    assert saved['transfer']['sha256'] == SOURCE_SHA and not saved['partial_update']
    assert saved['resume_from']['sha256'] == ROUND2C_SHA and saved['resume_from']['iterations'] == 2500
    assert saved['iterations'] == 3500 and saved['k_ff'] == .20 and saved['num_envs'] == 4096
    assert saved['primary_updates'] == saved['encoder_updates'] == 70000
    policy.requires_grad_(False)
    initial_weights = weight_sha(policy)
    cfg.up.k_ff = args.k_ff
    protocol = dict(task=TASK, recipe=RECIPE, backend='mujoco_warp_gpu', device=torch.cuda.get_device_name(device),
        checkpoint=str(args.checkpoint), checkpoint_sha256=fingerprint, iteration=int(saved['iterations']),
        seed=seed, worlds=count, sample_rule='first episode per world, retain all early failures',
        physical_randomization='full real_car_training_plant and observation noise, no sampled policy action',
        timing=timing_record(cfg), evaluation_config=recipe_record(cfg),
        fixed_flat_yaw_rad_s=FLAT_YAW, fixed_flat_velocity_m_s=FLAT_SPEED, fixed_flat_height_m=FLAT_HEIGHT,
        cohort='frozen_ff_on' if args.k_ff else 'frozen_ff_off', k_ff=args.k_ff,
        trace_fields=FIELDS, video_selection='median-duration handoff, median progress of modal failure, best attempt when no handoff',
        source_fingerprint=source_fingerprint(), evaluation_script_sha256=sha(Path(__file__)))
    save_json(output / 'protocol.json', protocol)
    env, _ = task_registry.make_env(TASK, env_cfg=cfg, train_cfg=ppo, num_envs=count, seed=seed, device=device)
    try:
        mujoco.mj_saveModel(env.env.sim.mj_model, str(output / 'scene.mjb'))
        obs, _, history = env.reset()
        all_ids = torch.arange(count, device=device)
        assert (env.episode_steps == 1).all()
        env.contacts.reset(all_ids)
        env.yaw_error_sum.zero_()
        env.yaw_error_count.zero_()
        flat = all_ids[~env.stairs]
        fixed = (flat, env.commands.new_tensor(FLAT_YAW)[flat % len(FLAT_YAW)],
            env.commands.new_tensor(FLAT_SPEED)[(flat // len(FLAT_YAW)) % len(FLAT_SPEED)],
            env.commands.new_tensor(FLAT_HEIGHT)[(flat // (len(FLAT_YAW)*len(FLAT_SPEED))) % len(FLAT_HEIGHT)])
        set_flat_commands(env, obs, history, fixed, initial=True)
        period = round(cfg.up.turn_period_s / env.dt)
        origin = env.terrain.env_origins.cpu().numpy().copy()
        initial_v = env.robot.data.root_link_lin_vel_w.cpu().numpy().copy()
        geometry = env.geometry.cpu().numpy()
        levels = env.tier.cpu().numpy()
        parameters = env.env._fudan_parameters
        states = dict(origin=origin, geometry=geometry, level=levels, initial_velocity=initial_v,
            initial_qpos=env.env.sim.data.qpos.cpu().numpy().copy(), initial_qvel=env.env.sim.data.qvel.cpu().numpy().copy(),
            first_command=env.commands.cpu().numpy().copy(), cruise=env.cruise.cpu().numpy().copy(),
            yaw_request=env.yaw_request.cpu().numpy().copy(), initial_history=history.cpu().numpy().copy(),
            nominal_offset=env.action.nominal_offset.cpu().numpy(), kp_scale=env.action.kp_scale.cpu().numpy(),
            kd_scale=env.action.kd_scale.cpu().numpy(), motor_strength=env.action.motor_strength.cpu().numpy(),
            align_ticks=env.alignment_ticks.cpu().numpy().copy(), friction=parameters['friction'].cpu().numpy(),
            mass=env.env.sim.model.body_mass[:, env.robot.indexing.body_ids].sum(-1).cpu().numpy(),
            com=parameters['com'].cpu().numpy(), action_delay=env.action.disturbances.action_steps.cpu().numpy().copy(),
            sensor_delay=env.action.disturbances.sensor_steps.cpu().numpy().copy(),
            spring_bias=env.action._spring_force_bias.cpu().numpy().copy(),
            hip_delay=env.action.hip_torque_delays_ms.cpu().numpy().copy(),
            hip_tau=env.action.hip_torque_time_constants_ms.cpu().numpy().copy())
        np.savez_compressed(output / 'initial.npz', **states)
        active = torch.ones(count, device=device, dtype=torch.bool)
        lengths = torch.zeros(count, device=device, dtype=torch.long)
        horizon = env.max_episode_length
        trace = np.zeros((horizon, count, len(FIELDS)), dtype=np.float32)
        poses = np.zeros((horizon, count, env.env.sim.mj_model.nq), dtype=np.float32)
        for tick in range(horizon):
            # 按拍独立播种。终止样本的复位不得改变在途样本的噪声和 0.75 s 转向重抽索引。
            torch.cuda.manual_seed(seed + tick + 1)
            env.episode_steps[~active] = tick+1 if (tick+2) % period == 0 else 1
            command = env.commands.clone()
            zones = env.yaw_zones(env.wheel_section()[0])
            action, _ = policy.act_inference(obs, history)
            action[~active] = 0.
            obs, _, reward, done, info, history = env.step(action, auto_reset=False)
            assert torch.equal(history[:, -6:], action.clamp(-100., 100.))
            assert torch.equal(env.action._raw_actions, (action+env.action.feedforward).clamp(-100., 100.))
            assert torch.equal(env.action._raw_actions[:, [2, 5]], action[:, [2, 5]].clamp(-100., 100.))
            sample = capture_step(env, command, zones, info)
            assert torch.isfinite(sample).all() and torch.isfinite(reward).all()
            sample[~active] = 0.
            trace[tick] = sample.cpu().numpy()
            poses[tick] = torch.where(active[:, None], env.env.sim.data.qpos, 0.).cpu().numpy()
            lengths += active
            active &= ~done
            if not active.any():
                break
            # Completed worlds cannot re-enter the denominator or contaminate survivors.
            if done.any():
                env.reset_idx(done.nonzero().flatten())
            set_flat_commands(env, obs, history, fixed)
            if (tick+1) % 100 == 0:
                print(f'{tick+1}/{horizon} policy steps, {int(active.sum())} first episodes active', flush=True)
        assert not active.any() and not env.contacts.capacity_overflow.any()
        assert initial_weights == weight_sha(policy) and sha(args.checkpoint) == fingerprint
        lengths = lengths.cpu().numpy()
        rows = [score_episode(i, levels[i], trace[:n, i], geometry[i], cfg.up, initial_v[i], env.dt)
                for i, n in enumerate(lengths)]
        with (output / 'episodes.jsonl').open('x') as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
        np.savez_compressed(output / 'traces.npz', fields=FIELDS, length=lengths, data=trace[:tick+1],
                            qpos=poses[:tick+1])
        candidates = video_cases(rows)
        videos = {}
        for name, row in candidates.items():
            idx = row['env']
            last = lengths[idx]
            frames = np.concatenate((states['initial_qpos'][idx:idx+1], poses[:last, idx]))
            np.savez_compressed(output / f'{name}.npz', qpos=frames, trace=trace[:last, idx],
                                fields=FIELDS, origin=origin[idx])
            videos[name] = dict(env=idx, level=row['level'], outcome=row['outcome'], duration_s=row['duration_s'])
        groups = {str(k): aggregate([r for r in rows if r['level']==k]) for k in sorted(set(levels.tolist()))}
        report = dict(checkpoint_sha256=fingerprint, iterations=saved['iterations'], weights_sha256=initial_weights, k_ff=args.k_ff,
            frozen_weights_unchanged=True, optimizer_updates=0, episode_count=len(rows), levels=groups,
            selected_replays=videos, contact_peak_global=int(env.contacts.global_contact_peak),
            constraint_peak_per_env=int(env.contacts.constraint_peak), capacity_overflow=False,
            physics_steps=env.contacts.total_ticks, trace_sha256=sha(output/'traces.npz'),
            trace_recomputed_milestones_and_handoff=True, full_task_accepted=False)
        report['flat_by_yaw'] = {str(yaw): aggregate([rows[i] for i in flat.cpu().tolist()
            if states['first_command'][i, 1] == yaw]) for yaw in FLAT_YAW}
        save_json(output / 'summary.json', report)
        print(json.dumps(groups), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--k-ff', type=float, choices=(.20, 0.), required=True)
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
