"""Opt-in A6400 drop/slope continuation course. No new actor inputs.

The module is imported only when ``walk_slope_trial`` is enabled.  It keeps
the 0.85/0/0.15 flat/drop/slope split and the slope/cross rewards from the
source checkpoint, while height commands stay inside ``commands.height_range``.
"""
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands


def layout(env, fraction):
    # Keep the same flat prefix throughout each 48-step rollout.
    n = env.num_envs
    if not hasattr(env, 'slope_rng'):
        env.slope_rng = torch.Generator(device=env.device).manual_seed(env.cfg.seed)
    count = round(n * fraction)
    env.flat_count = n - count
    ids = torch.arange(n, device=env.device)
    rank = n - 1 - ids
    env._region_kind = (rank >= 0).long() * (rank < count).long() * 2
    if not hasattr(env, '_region_spawns'):
        env._region_spawns = torch.zeros((n, 3), device=env.device)
    env._region_spawns[:env.flat_count, 1] = -12.
    env.cross = (rank < count) & (rank % 2 == 0)
    env.heading_sign = torch.where(rank % 4 == 0, 1., -1.)
    rank = rank // 2
    env.slope_grade = ((rank % 5 + 1) // 2).clamp(max=2)
    # 20 routes, repeated with all five grade slots.
    slot = (rank // 5 + (rank % 5) * 7) % 20
    env.slope_down = ((slot >= 7) & (slot < 10)) | (slot >= 13)
    env.slope_stop = slot >= 10


def origins(env, ids):
    ix = ids[env._region_kind[ids] == 2]
    if not len(ix):
        return
    grade = env.slope_grade[ix]
    down = env.slope_down[ix]
    dist = torch.empty(len(ix), device=env.device).uniform_(.8, 3., generator=env.slope_rng)
    top = 1.5 * torch.tan(torch.deg2rad((grade + 1) * 5.))
    cross = env.cross[ix]
    x = torch.where(cross, .75, torch.where(down, 1.5 + dist, -dist))
    env._region_spawns[ix] = torch.stack((x, 28. + 8 * grade, torch.where(cross, .5 * top, down * top)), 1)


def tilt_start(env, ids, root, action):
    # 先让两轮贴合真实坡面，航向沿等高线，不从水平悬空状态跌落。
    cross = env.cross[ids] & (env._region_kind[ids] == 2)
    alpha = torch.deg2rad(5. * (env.slope_grade[ids] + 1))
    y = env.heading_sign[ids]
    c = torch.cos(alpha / 2) * .5 ** .5
    s = -torch.sin(alpha / 2) * .5 ** .5
    root[cross, 3:7] = torch.stack((c, s * y, s, c * y), 1)[cross]
    root[cross, 2] += (action.reset_root_height[ids] * (1 / torch.cos(alpha) - 1))[cross]


def start(e, ids):
    w = e.env
    ix = ids[w._region_kind[ids] == 2]
    if not len(ix):
        return
    e.command_mode[ix] = 0
    e.slope_start[ix] = e.total_steps
    e.slope_latched[ix] = False
    e.slope_still[ix] = 0
    u = torch.rand(len(ix), device=e.device, generator=w.slope_rng)
    r = torch.rand(len(ix), device=e.device, generator=w.slope_rng)
    speed = torch.where((u < .3) | w.slope_stop[ix], .5 + r,
                        torch.where(u < .7, 1.5 + r, torch.full_like(r, 2.5)))
    speed = speed.clamp(max=float(e.cfg.commands.velocity_max))
    commands.set_vx(e, ix, torch.where(w.slope_down[ix], -speed, speed))
    e.commands[ix, 1] = 0.
    # Height was already sampled from commands.height_range by resample().
    cross = w.cross[ix]
    commands.set_vx(e, ix[cross], 0.)
    e.slope_driving[ix] = ~cross


def update(e):
    w = e.env
    on = w._region_kind == 2
    entered = torch.where(w.slope_down, e.position[:, 0] <= 1.1, e.position[:, 0] >= .4)
    brake = on & w.slope_stop & entered
    e.slope_driving &= ~brake
    stopped = on & ~e.slope_driving
    e.commands[stopped, 1] = 0.
    commands.set_vx(e, stopped, 0.)


def finish(e):
    w = e.env
    progress = torch.where(w.slope_down, -e.position[:, 0], e.position[:, 0] - 1.5)
    age = (e.total_steps - e.slope_start) * e.dt
    passed = (~w.slope_stop) & (progress > 1.3)
    # 坡上停车至少留足 6 秒，避免长期留在坡后的平地。
    cross_end = (age > 8.) | ((e.position[:, 0] - .75).abs() > .54)
    return ((w._region_kind == 2)
            & torch.where(w.cross, cross_end, passed | (age > 14.) | ((e.position[:, 1] - w._region_spawns[:, 1]).abs() > 3.5)))


def terms(e, out):
    on = e.env._region_kind == 2
    scales = e.cfg.rewards.scales
    contact = e.env.scene['undesired_contact'].data.force_history
    frac = (contact.norm(dim=-1) > 3.).any(dim=1).float().mean(dim=1)
    # 记录 10 个物理子步的擦碰，短促接触也给足惩罚。
    out['slope_contact'] = on * torch.sqrt(frac) * scales['slope_contact'] * e.dt
    stop = on & ~e.slope_driving & (e.commands[:, :2].abs().amax(-1) < .05)
    speed = e.env.sim.data.qvel[:, :2].norm(dim=1)
    active = stop & (e.damping_steps >= 35)
    out['slope_speed'] = active * (-(speed / .05).square()).expm1().neg() * scales['slope_speed'] * e.dt
    e.slope_still.add_(1).masked_fill_(~(stop & (speed <= .05)), 0)
    latch = (e.slope_still >= 20) & ~e.slope_latched
    e.slope_ref.copy_(torch.where(latch[:, None], e.position[:, :2], e.slope_ref))
    e.slope_latched.logical_or_(latch).logical_and_(stop)
    dist = (e.position[:, :2] - e.slope_ref).norm(dim=1)
    out['slope_drift'] = e.slope_latched * ((dist - .02) / .08).clamp(0., 1.) * scales['slope_drift'] * e.dt

    cross = on & e.env.cross
    q0, q1, q2, q3 = e.env.sim.data.qpos[:, 3:7].unbind(1)
    hx = 1 - 2 * (q2.square() + q3.square())
    hy = 2 * (q0 * q3 + q1 * q2)
    heading = torch.atan2(hx, hy * e.env.heading_sign)
    roll = torch.atan2(-e.gravity[:, 1], -e.gravity[:, 2])
    loads = -e.env.scene['wheel_contact'].data.force[:, :, 2]
    # 侧倾与航向单独打分，约束仅用于训练，不改变演员输入。
    out['cross_level'] = cross * (roll / .26).square().clamp(max=2.) * scales['cross_level'] * e.dt
    out['cross_heading'] = cross * (heading / .26).square().clamp(max=2.) * scales['cross_heading'] * e.dt
    out['cross_support'] = cross * (1. - loads.amin(1) / 30.).clamp(0., 1.) * scales['cross_support'] * e.dt
