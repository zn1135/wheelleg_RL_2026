"""Step v20 的训练奖励。只读训练真值，不扩展策略输入。"""
import math

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse


def leg_geometry(data, wheel_ids, hip_ids, quaternion):
    delta = data.xpos[:, wheel_ids] - data.xanchor[:, hip_ids]
    q = quaternion[:, None, :].expand(-1, 2, -1)
    local = quat_apply_inverse(q.reshape(-1, 4), delta.reshape(-1, 3)).reshape(-1, 2, 3)
    # 与 Walk nominal_state 使用同一髋锚点。腿长只计机体矢状面，不含轮轴横向偏移。
    x, z = local[..., 0], local[..., 2]
    return torch.atan2(x, -z), torch.sqrt(x.square()+z.square())


def excess_squared(delta, deadband):
    return (delta.abs()-deadband).clamp_min(0.).square()


def handoff_rewards(env, dist, nominal):
    cfg, dt = env.cfg.step, env.dt
    scales = env.cfg.rewards.scales
    theta, length = leg_geometry(env.env.sim.data, env.wheel_ids, env.hip_ids, env.robot.data.root_link_quat_w)
    swing = theta[:, 0]-theta[:, 1]
    gap = length[:, 0]-length[:, 1]
    vx = env.commands[:, 0]
    align = env.crossed | (vx.abs() < 1.e-6)
    approach = (env.modes == 1) & ~align
    # 只管接触前最后一段，轮心接近沿面后立即撤掉速度带，避免鼓励撞沿。
    lead = dist.amax(dim=1)
    before_edge = approach & (lead >= -.50) & (lead < -.065)
    lo, hi = cfg.approach_band_mps
    error = env.linear[:, 0]-vx
    outside = (error-hi).clamp_min(0.)+(lo-error).clamp_min(0.)

    window = (env.crossed & (env.commands[:, :2].abs().amax(-1) < 1.e-6)
              & (env.handoff_ticks < round(cfg.handoff_s/dt)))
    support = env.contacts.top_all_substeps & env.normal_support & (dist >= cfg.landing_clearance_m).all(1)
    support &= ((env.support_height-cfg.heights[1]).abs() <= .01).all(1)
    env.handoff_loaded = window & support
    env.handoff_limited = window & (env.action.torques[:, env.action._wheel_action_ids].abs() >= 3.9-1.e-4).all(1)
    streak = ((env.handoff_support_ticks+1) / round(cfg.handoff_support_s/dt)).clamp_max(1.)
    pitch = torch.asin(env.gravity[:, 0].clamp(-1., 1.))
    roll = torch.atan2(-env.gravity[:, 1], -env.gravity[:, 2])
    angle = math.radians(cfg.parking_angle_deg)
    rate = math.radians(cfg.handoff_rate_deg_s)
    raw = dict(
        split_swing=excess_squared(swing, cfg.split_swing_rad)*approach,
        split_length=excess_squared(gap, cfg.split_length_m)*approach,
        align_length=gap.square()*align,
        handoff_support=env.handoff_loaded*(.25+.75*streak),
        handoff_unloaded=window & ~support,
        handoff_tilt=(pitch.square()+roll.square())/angle**2*window,
        handoff_rate=env.angular[:, :2].square().sum(1)/rate**2*window,
        # 连续两个策略采样点均双轮限幅才扣分，单拍峰值不扣。
        handoff_saturation=env.handoff_limited & (env.handoff_limit_ticks > 0),
        approach_band=outside.square()*before_edge,
    )
    terms = {k:(value*scales[k]*dt).clamp(-dt,dt) for k,value in raw.items()}
    terms['nominal_state'] = torch.where(
        align, (swing.square()*cfg.zero_vx_nominal_state_scale*dt).clamp(-dt,dt), nominal)
    return terms
