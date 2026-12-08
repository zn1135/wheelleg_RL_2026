"""Explicit training-only roll gyro perturbation and action-smoothing recipe."""

import math

import torch


FREQUENCY_HZ = (8., 12.)
AMPLITUDE_RAD_S = (0., 1.8)
PROBABILITY = .7
SMOOTHNESS_SCALE = 1.5
REWARD_NAMES = ('action_rate', 'action_smooth')


def configure(cfg, enabled):
    original = vars(cfg).pop('_walk_antishake_rewards', None)
    if original is not None:
        cfg.rewards.scales.update(original)
    vars(cfg).pop('walk_antishake_10hz', None)
    if enabled and getattr(cfg, 'dr_scale', 1.) != 0.:
        cfg.walk_antishake_10hz = True
        cfg._walk_antishake_rewards = {k: cfg.rewards.scales[k] for k in REWARD_NAMES}
        for name, weight in cfg._walk_antishake_rewards.items():
            cfg.rewards.scales[name] = SMOOTHNESS_SCALE * weight


def record(cfg):
    if not getattr(cfg, 'walk_antishake_10hz', False):
        return None
    return dict(frequency_hz=list(FREQUENCY_HZ), amplitude_rad_s=list(AMPLITUDE_RAD_S),
                enabled_probability=PROBABILITY, random_phase_rad=[0., math.tau],
                reward_multiplier=SMOOTHNESS_SCALE,
                reward_weights={k: cfg.rewards.scales[k] for k in REWARD_NAMES})


class RollGyroPerturbation:
    def __init__(self, env):
        self.frequency = torch.zeros(env.num_envs, device=env.device)
        self.amplitude = torch.zeros_like(self.frequency)
        self.phase = torch.zeros_like(self.frequency)
        self.start_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, ids, step):
        sample = torch.rand((4, len(ids)), device=self.frequency.device)
        f0, f1 = FREQUENCY_HZ
        a0, a1 = AMPLITUDE_RAD_S
        self.frequency[ids] = f0 + (f1 - f0) * sample[0]
        self.amplitude[ids] = (a0 + (a1 - a0) * sample[1]) * (sample[2] < PROBABILITY)
        self.phase[ids] = math.tau * sample[3]
        self.start_step[ids] = step

    def value(self, step, dt):
        elapsed = (step - self.start_step) * dt
        return self.amplitude * torch.sin(math.tau * self.frequency * elapsed + self.phase)
