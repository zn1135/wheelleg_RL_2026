"""100 Hz Down reflex operating only on the shared Actor observation."""
import torch

from ct_mjlab.fudan_ppo_walk.contract import LEGS


class DownReflex:
    def __init__(self, count, device, course, normalization, leg_scale):
        self.course = course
        self.command_scale = torch.tensor(normalization.command, device=device)
        self.wheel_scale = torch.tensor([.06, -.06], device=device) / normalization.joint_velocity
        # Left shaft is positive forward, right shaft is negative forward.
        self.gyro_scale = 1. / normalization.angular_velocity
        self.increment = torch.tensor(course.reflex_arc_rad, device=device) * (course.reflex_gain / leg_scale)
        self.history = torch.zeros(2, count, 3, device=device)
        self.previous_command = torch.zeros(count, 2, device=device)
        self.armed_ticks = torch.zeros(count, dtype=torch.long, device=device)
        self.block = torch.zeros_like(self.armed_ticks)
        self.cooldown = torch.zeros_like(self.block)
        self.remaining = torch.zeros_like(self.block)
        self.fired = torch.zeros_like(self.block, dtype=torch.bool)
        self.blend = torch.zeros(count, device=device)
        self.total_ticks = sum(course.reflex_pulse_ticks)

    def reset(self, ids):
        self.history[:, ids] = 0.
        self.previous_command[ids] = 0.
        for buf in (self.armed_ticks, self.block, self.cooldown, self.remaining, self.fired, self.blend):
            buf[ids] = 0

    @property
    def active(self):
        return self.remaining > 0

    def observe(self, observation, enabled=None):
        """Advance once per policy inference and return the pulse amplitude."""
        cfg = self.course
        if enabled is None:
            enabled = torch.ones_like(self.fired)
        command = observation[:, 6:8] / self.command_scale[:2]
        change = command - self.previous_command
        jump = (change[:, 0] < -cfg.reflex_cmd_drop) | (change[:, 1].abs() > cfg.reflex_yaw_jump)
        self.block.copy_(torch.where(jump, cfg.reflex_block_ticks, (self.block - 1).clamp_min(0)))
        self.previous_command.copy_(command)
        forward = (command[:, 0] >= cfg.reflex_min_cmd) & enabled
        self.armed_ticks.copy_(torch.where(forward, self.armed_ticks + 1, 0))
        wheel = observation[:, [15, 18]] * self.wheel_scale
        gyro = observation[:, 1] * self.gyro_scale
        drop = (self.history[:, :, :2] - wheel).amax((0, 2))
        rise = gyro - self.history[:, :, 2].amin(0)
        self.history[0].copy_(self.history[1])
        self.history[1, :, :2] = wheel
        self.history[1, :, 2] = gyro
        self.cooldown.sub_(1).clamp_min_(0)
        self.fired.copy_((self.armed_ticks >= cfg.reflex_arm_ticks) & (self.block == 0)
                         & (self.cooldown == 0) & (drop >= cfg.reflex_wheel_drop)
                         & (rise >= cfg.reflex_gyro_rise) & (gyro >= cfg.reflex_gyro_min))
        self.cooldown.masked_fill_(self.fired, cfg.reflex_cooldown_ticks)
        self.remaining.sub_(1).clamp_min_(0)
        self.remaining.masked_fill_(self.fired, self.total_ticks)
        self.remaining.masked_fill_(~enabled, 0)
        rise_ticks, _, release_ticks = cfg.reflex_pulse_ticks
        age = self.total_ticks - self.remaining
        attack = ((age + 1) / rise_ticks).clamp(0., 1.)
        release = (self.remaining / release_ticks).clamp(0., 1.)
        self.blend.copy_(attack.square() * (3. - 2.*attack) * release.square() * (3. - 2.*release))
        return self.blend

    def mix(self, actions):
        combined = actions.clone()
        combined[:, LEGS] += self.blend[:, None] * self.increment
        return combined
