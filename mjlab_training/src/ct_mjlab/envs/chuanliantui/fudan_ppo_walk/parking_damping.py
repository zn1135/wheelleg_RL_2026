"""Optional training-only damping at low body speed under a zero command."""

from ct_mjlab.utils.reward_yaml import load_reward_section

COMMAND_LIMIT = .05
SPEED_LIMIT = .50
SIGMA = .05
CONFIRM_STEPS = 35
WHEELS = (2, 5)
NAMES = ('parking_wheel_action_rate', 'parking_vel_fine')


def configure(cfg, enabled):
    if enabled and getattr(cfg, 'walk_parking_hip_hold', False):
        raise ValueError('--walk-parking-hip-hold and --walk-parking-damping are mutually exclusive')
    if enabled and getattr(cfg, 'walk_parking_fix', False):
        raise ValueError('--walk-parking-damping and --walk-parking-fix are mutually exclusive')
    if vars(cfg).pop('walk_parking_damping', False):
        for name in NAMES:
            cfg.rewards.scales.pop(name)
    if enabled and getattr(cfg, 'dr_scale', 1.) != 0.:
        weights = load_reward_section('fudan_ppo_walk', 'conditional_additions', 'parking_damping')
        cfg.rewards.scales.update({name: weights[name] for name in NAMES})
        cfg.walk_parking_damping = True


def record(cfg):
    return dict(version='fudan-walk-parking-damping-v1', command_limit=COMMAND_LIMIT,
                body_xy_speed_limit=SPEED_LIMIT, confirm_steps=CONFIRM_STEPS, sigma_m_s=SIGMA, wheel_indices=list(WHEELS),
                reward_weights={name: cfg.rewards.scales[name] for name in NAMES})


def eligible(commands, linear):
    return (commands[:, :2].abs() < COMMAND_LIMIT).all(1) & (linear[:, :2].norm(dim=1) < SPEED_LIMIT)


def advance(env):
    # Require sustained low speed so a brief zero crossing during braking does not count.
    env.damping_steps.add_(1).masked_fill_(~eligible(env.commands, env.linear), 0)


def active(env):
    return env.damping_steps >= CONFIRM_STEPS


def rewards(env, action):
    mask = active(env)
    delta = action[:, WHEELS] - env.previous[:, WHEELS, 0]
    speed_sq = env.linear[:, :2].square().sum(1)
    return dict(parking_wheel_action_rate=mask * delta.square().sum(1),
                parking_vel_fine=mask * (-speed_sq / SIGMA**2).expm1().neg())
