"""Training-only hip stabilization after sustained low-speed parking."""

import torch

from ct_mjlab.fudan_ppo_walk.contract import LEGS
from ct_mjlab.utils.reward_yaml import load_reward_section
from . import parking_damping as gate

NAMES = ('parking_hip_vel', 'parking_vel_fine')


def configure(cfg, enabled):
    if enabled and (getattr(cfg, 'walk_parking_fix', False) or getattr(cfg, 'walk_parking_damping', False)):
        raise ValueError('--walk-parking-hip-hold is mutually exclusive with parking fix and damping')
    if vars(cfg).pop('walk_parking_hip_hold', False):
        for name in NAMES:
            cfg.rewards.scales.pop(name)
    if enabled and getattr(cfg, 'dr_scale', 1.) != 0.:
        weights = load_reward_section('fudan_ppo_walk', 'conditional_additions', 'parking_hip_hold')
        cfg.rewards.scales.update({name: weights[name] for name in NAMES})
        cfg.walk_parking_hip_hold = True


def record(cfg):
    return dict(version='fudan-walk-parking-hip-hold-v1', command_limit=gate.COMMAND_LIMIT,
                body_xy_speed_limit=gate.SPEED_LIMIT, confirm_steps=gate.CONFIRM_STEPS,
                sigma_m_s=gate.SIGMA, hip_indices=list(LEGS), wheel_differences_when_active=False,
                fine_limit_dt=abs(cfg.rewards.scales['parking_vel_fine']),
                reward_weights={name: cfg.rewards.scales[name] for name in NAMES})


def apply_rewards(env, action, raw):
    mask = gate.active(env)
    # 原有两项差分也含双轮，仅在停车确认后改成四髋差分。
    hip_delta = action[:, LEGS] - env.previous[:, LEGS, 0]
    raw['action_rate'] = torch.where(mask, hip_delta.square().sum(1), raw['action_rate'])
    raw['dof_acc'] = torch.where(mask, env.acceleration[:, LEGS].square().sum(1), raw['dof_acc'])
    raw['parking_hip_vel'] = mask * raw['dof_vel']  # dof_vel 已是四髋角速度平方和
    speed_sq = env.linear[:, :2].square().sum(1)
    raw['parking_vel_fine'] = mask * (-speed_sq / gate.SIGMA**2).expm1().neg()
