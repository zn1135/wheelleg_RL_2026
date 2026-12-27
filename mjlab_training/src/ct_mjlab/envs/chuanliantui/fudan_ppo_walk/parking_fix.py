"""Explicit training-only Walk parking rewards, command range and pitch inertia."""

import torch

from ct_mjlab.fudan_ppo_walk.contract import MOTORS


HEIGHT_RANGE = (.175, .30)
PARKING_HEIGHTS = (.186, .22, .26, .30)
PARKING_RATIO = .15
ZERO_COMMAND_LIMIT = .01
SPEED_SIGMA = .01
PITCH_INERTIA_RANGE = (.85, 1.60)
WHEELS = tuple(MOTORS.index(name) for name in ('lfwheel', 'rfwheel'))
REWARD_SCALES = dict(parking_pitch_rate=-1.5, parking_lin_vel=1.,
                     parking_wheel_vel=-.005, parking_wheel_action_rate=-.05)


def configure(cfg, enabled):
    if enabled and getattr(cfg, 'walk_parking_hip_hold', False):
        raise ValueError('--walk-parking-hip-hold and --walk-parking-fix are mutually exclusive')
    if enabled and getattr(cfg, "walk_parking_damping", False):
        raise ValueError("--walk-parking-damping and --walk-parking-fix are mutually exclusive")
    if enabled and getattr(cfg, 'walk_pitch_step3', False):
        raise ValueError('--walk-pitch-step3 and --walk-parking-fix are mutually exclusive')
    posture = vars(cfg).pop('_walk_step3_posture', None)
    if posture is not None:
        cfg.rewards.pitch_soft_range_deg, cfg.rewards.pitch_inner_penalty_ratio = posture
        cfg.rewards.scales.pop('pitch_rate')
        vars(cfg.commands).pop('reversal_env_ratio', None)
        vars(cfg.rewards).pop('parking_settle_delay_s')
    original = vars(cfg).pop('_walk_parking_commands', None)
    if original is not None:
        vars(cfg.commands).update(original)
        for name in REWARD_SCALES:
            cfg.rewards.scales.pop(name, None)
        vars(cfg.domain_rand).pop('base_pitch_inertia_scale_range')
    vars(cfg).pop('walk_parking_fix', None)
    if not enabled or getattr(cfg, 'dr_scale', 1.) == 0.:
        return
    commands = dict(height_range=list(HEIGHT_RANGE), parking_heights=list(PARKING_HEIGHTS),
                    standstill_env_ratio=PARKING_RATIO, stop_env_ratio=PARKING_RATIO)
    if getattr(cfg, 'walk_low_height_wheel_dr', False):
        commands.update(parking_heights=[.186, .23824, .30], stop_speed_range=[.25, cfg.commands.velocity_max])
        cfg.commands.reversal_env_ratio = .10
        cfg._walk_step3_posture = (cfg.rewards.pitch_soft_range_deg, cfg.rewards.pitch_inner_penalty_ratio)
        cfg.rewards.pitch_soft_range_deg = [0., 5.]
        cfg.rewards.pitch_inner_penalty_ratio = .05
        cfg.rewards.parking_settle_delay_s = 1.5
        cfg.rewards.scales['pitch_rate'] = -.15
    cfg._walk_parking_commands = {name: getattr(cfg.commands, name) for name in commands}
    vars(cfg.commands).update(commands)
    cfg.domain_rand.base_pitch_inertia_scale_range = list(PITCH_INERTIA_RANGE)
    cfg.rewards.scales.update(REWARD_SCALES)
    cfg.walk_parking_fix = True


def record(cfg):
    if not getattr(cfg, 'walk_parking_fix', False):
        return None
    return dict(version='fudan-walk-parking-fix-v1',
                commands={name: getattr(cfg.commands, name) for name in cfg._walk_parking_commands},
                zero_command_abs_limit=ZERO_COMMAND_LIMIT, speed_sigma=SPEED_SIGMA,
                full_pitch_penalty_at_zero_command=not hasattr(cfg.rewards, 'parking_settle_delay_s'),
                base_pitch_inertia_scale_range=cfg.domain_rand.base_pitch_inertia_scale_range,
                reward_weights={name: cfg.rewards.scales[name] for name in REWARD_SCALES})


def zero_command(commands):
    return (commands[:, :2].abs() < ZERO_COMMAND_LIMIT).all(dim=-1)


def advance_zero_steps(env):
    # 在重采样之前计入刚执行完的指令，切零当拍不算已驻停一拍。
    ordinary_zero = (env.command_mode == 0) & zero_command(env.commands)
    env.zero_command_steps.add_(1).mul_(ordinary_zero)


def parking_active(env):
    zero = zero_command(env.commands)
    if not hasattr(env, 'zero_command_steps'):
        return zero
    delay = round(env.cfg.rewards.parking_settle_delay_s / env.dt)
    hold = env.command_mode == 1
    stopped = (env.command_mode == 2) & (env.command_elapsed >= env.stop_command_step + delay)
    ordinary = (env.command_mode == 0) & (env.zero_command_steps >= delay)
    return zero & (hold | stopped | ordinary)


def rewards(env, action, active=None):
    zero = parking_active(env) if active is None else active
    return dict(
        parking_pitch_rate=zero * env.angular[:, 1].square(),
        parking_lin_vel=zero * torch.exp(-env.linear[:, :2].square().sum(-1) / SPEED_SIGMA),
        parking_wheel_vel=zero * env.velocity[:, WHEELS].square().sum(-1),
        parking_wheel_action_rate=zero * (action[:, WHEELS] - env.previous[:, WHEELS, 0]).square().sum(-1),
    )
