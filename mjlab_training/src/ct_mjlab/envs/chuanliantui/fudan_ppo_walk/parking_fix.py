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
    if enabled and getattr(cfg, 'walk_low_height_wheel_dr', False):
        raise ValueError('Low-height wheel DR and parking fix are mutually exclusive')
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
                full_pitch_penalty_at_zero_command=True,
                base_pitch_inertia_scale_range=cfg.domain_rand.base_pitch_inertia_scale_range,
                reward_weights={name: cfg.rewards.scales[name] for name in REWARD_SCALES})


def zero_command(commands):
    return (commands[:, :2].abs() < ZERO_COMMAND_LIMIT).all(dim=-1)


def rewards(env, action):
    zero = zero_command(env.commands)
    return dict(
        parking_pitch_rate=zero * env.angular[:, 1].square(),
        parking_lin_vel=zero * torch.exp(-env.linear[:, :2].square().sum(-1) / SPEED_SIGMA),
        parking_wheel_vel=zero * env.velocity[:, WHEELS].square().sum(-1),
        parking_wheel_action_rate=zero * (action[:, WHEELS] - env.previous[:, WHEELS, 0]).square().sum(-1),
    )
