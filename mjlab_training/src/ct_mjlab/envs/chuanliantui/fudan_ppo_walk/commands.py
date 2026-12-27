"""Task-specific parking command sampling, separate from policy/physical control."""
import math
import torch
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import policy_dt
LEGACY_COMMAND_SAMPLING = dict(version='fudan-uniform-commands-v1', standstill_env_ratio=0.0, stop_env_ratio=0.0)
HIGH_YAW_ZERO_VX_ABOVE = 2.  # 超过原转向范围时只给原地转向指令。
DEMO_MODE = 4
SHORT_STOP_MODE = 5
# 19 cm 仿真演示，按 10 ms 策略步记录（持续步数、前向 m/s、偏航 rad/s）。
DEMO_SEGMENTS = ((160, 0., 0.), (380, 2.5, 0.), (180, 0., 0.), (260, 0., 1.5),
                 (320, 2.5, .65), (250, -2.5, 0.), (200, 0., 0.))


def _reversal_ratio(sampling):
    if isinstance(sampling, dict):
        return float(sampling.get('reversal_env_ratio', 0.) or 0.)
    return float(getattr(sampling, 'reversal_env_ratio', 0.) or 0.)


def _reversal_active(sampling):
    return _reversal_ratio(sampling) > 0.


def configure_height_range(task, bounds):
    if bounds is None:
        return
    lo, hi = bounds
    if not 0. < lo < hi < math.inf:
        raise ValueError('--walk-height-range requires finite 0 < MIN < MAX in metres')
    task.commands.height_range = [lo, hi]
    # 静止、停车也使用新范围的低、中、高三档，避免混入原来的高位指令。
    task.commands.parking_heights = [lo, round((lo + hi) / 2, 8), hi]
    task.walk_height_range = True


def configure_demo(task, *, short_stop=False):
    cfg = task.commands
    if (task.terrain.mode != 'plane' or policy_dt(task) != .01 or task.env.episode_length_s < 17.5
            or not cfg.height_range[0] <= .19 <= cfg.height_range[1] or cfg.velocity_max < 2.5
            or (getattr(cfg, 'vx_accel_limit', None) is not None and not short_stop)):
        raise ValueError('--walk-demo requires 19 cm flat Walk, 2.5 m/s and --walk-short-stop when using a ramp')
    cfg.demo_env_ratio = .2
    cfg.velocity_initial = 2.5
    if short_stop:
        cfg.short_stop_env_ratio = .25
        cfg.yaw_range = [-3., 3.]


def command_config(task_cfg=None):
    task = FudanWalkCfg() if task_cfg is None else task_cfg
    cfg = task.commands
    a, b = (cfg.standstill_env_ratio, cfg.stop_env_ratio)
    r = getattr(cfg, 'reversal_env_ratio', 0.)
    d = getattr(cfg, 'demo_env_ratio', 0.)
    short = getattr(cfg, 'short_stop_env_ratio', 0.)
    if not all((math.isfinite(x) and 0 <= x <= 1 for x in (a, b, r, d, short))) or a + b + r + d + short > 1:
        raise ValueError('Walk episode ratios must be in [0,1] and sum to at most 1')
    for name in ('stop_drive_time_s', 'stop_speed_range'):
        value = getattr(cfg, name)
        if len(value) != 2 or not all((math.isfinite(x) for x in value)) or (not 0 < value[0] <= value[1]):
            raise ValueError(f'Invalid {name}')
    if cfg.stop_drive_time_s[1] >= task.env.episode_length_s:
        raise ValueError('Driving interval must leave time to park in a20s episode')
    if r:
        if cfg.stop_speed_range[1] > cfg.velocity_max or cfg.velocity_max < 1.5 or task.env.episode_length_s <= 4.:
            raise ValueError('Reversal speeds must fit the command limit and leave more than 4 seconds')
    elif cfg.stop_speed_range[1] > task.commands.velocity_initial:
        raise ValueError('Stopping speed must fit the initial2m/s curriculum')
    if not cfg.parking_heights or not all((math.isfinite(x) and task.commands.height_range[0] <= x <= task.commands.height_range[1] for x in cfg.parking_heights)):
        lo, hi = task.commands.height_range
        raise ValueError(f'Parking heights must stay in the {lo:g}–{hi:g} m range')
    result = dict(
        version='fudan-parking-commands-v1',
        standstill_env_ratio=a,
        stop_env_ratio=b,
        stop_drive_time_s=list(cfg.stop_drive_time_s),
        stop_speed_range=list(cfg.stop_speed_range),
        parking_heights=list(cfg.parking_heights)
    )
    if hasattr(cfg, 'reversal_env_ratio'):
        result.update(reversal_env_ratio=float(cfg.reversal_env_ratio))
    if getattr(task, 'walk_height_range', False):
        result['height_range'] = list(cfg.height_range)
    if d:
        result.update(demo_env_ratio=d, demo_height=.19, demo_segments=[list(row) for row in DEMO_SEGMENTS])
    if max(abs(value) for value in cfg.yaw_range) > HIGH_YAW_ZERO_VX_ABOVE:
        result.update(version='fudan-high-yaw-parking-commands-v2',
            yaw_range=list(cfg.yaw_range), zero_vx_above_yaw=HIGH_YAW_ZERO_VX_ABOVE)
    if r:
        result.update(version='fudan-high-yaw-reversal-commands-v3', reversal_env_ratio=r,
                      reversal_drive_time_s=[2., 4.], reversal_speed_range=[1.5, cfg.velocity_max], full_reversal_ratio=.25)
    if short:
        # 每 5 秒重做一次短促加速和急停，按第一次给速后的相对时间刹车。
        result.update(version='fudan-short-stop-v1', short_stop_env_ratio=short,
                      short_stop_cycle_ticks=500, short_stop_wait_ticks=160,
                      short_stop_drive_ticks=[100,120], short_stop_speed_range=[2.,2.5],
                      short_stop_full_ratio=.5, short_stop_forward_ratio=.75)
        for segment in result['demo_segments']:
            if segment[1] == 0. and segment[2] != 0.:
                segment[2] = math.copysign(3., segment[2])
    limit = getattr(cfg, 'vx_accel_limit', None)
    if limit is not None:
        limit = float(limit)
        if not math.isfinite(limit) or limit <= 0.:
            raise ValueError('vx_accel_limit must be finite and positive')
        result['vx_accel_limit'] = limit
    return result


def set_vx(env, ids, values):
    """Write the commanded vx into the ramp target, or directly when ramp is off."""
    values = torch.as_tensor(values, device=env.device, dtype=env.commands.dtype)
    if hasattr(env, 'target_vx'):
        env.target_vx[ids] = values
    else:
        env.commands[ids, 0] = values


def get_vx(env, ids):
    return env.target_vx[ids] if hasattr(env, 'target_vx') else env.commands[ids, 0]


def update_vx_ramp(env):
    """Move the effective vx toward target_vx by at most vx_accel_limit*policy_dt."""
    if not hasattr(env, 'target_vx'):
        return None
    limit = float(getattr(env, 'vx_accel_limit', 0.))
    if not math.isfinite(limit) or limit <= 0.:
        raise ValueError('vx_accel_limit must be finite and positive')
    dt = getattr(env, 'dt', None)
    if dt is None:
        dt = policy_dt(getattr(env, 'cfg', None))
    # 留出极小的 float32 舍入余量，保证写入后的相邻指令差不超过 limit*dt。
    step = torch.as_tensor(limit * float(dt), dtype=env.commands.dtype, device=env.commands.device)
    for _ in range(32):
        step = torch.nextafter(step, torch.zeros_like(step))
    delta = (env.target_vx - env.commands[:, 0]).clamp(-step, step)
    env.commands[:, 0].add_(delta)
    return delta


def initialize(env, cfg=None):
    env.command_sampling = command_config(getattr(env, 'cfg', None)) if cfg is None else cfg
    env.command_mode = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env.command_elapsed = torch.zeros_like(env.command_mode)
    env.stop_command_step = torch.zeros_like(env.command_mode)
    if env.command_sampling.get('demo_env_ratio', 0.):
        h = env.command_sampling['demo_height']
        env.demo_commands = env.commands.new_tensor([
            [vx, yaw, h] for steps, vx, yaw in env.command_sampling['demo_segments'] for _ in range(steps)])
    if env.command_sampling.get('short_stop_env_ratio', 0.):
        env.short_stop_speed = env.commands.new_zeros(env.num_envs)
        env.short_stop_ticks = torch.zeros_like(env.command_mode)
    if _reversal_active(env.command_sampling):
        env.zero_command_steps = torch.zeros_like(env.command_mode)
    limit = env.command_sampling.get('vx_accel_limit')
    if limit is not None:
        limit = float(limit)
        if not math.isfinite(limit) or limit <= 0.:
            raise ValueError('vx_accel_limit must be finite and positive')
        env.vx_accel_limit = limit
        env.target_vx = torch.zeros(env.num_envs, dtype=env.commands.dtype, device=env.device)
        env.commands[:, 0] = 0.

def reset_modes(env, ids):
    env.command_mode[ids] = 0
    env.command_elapsed[ids] = 0
    env.stop_command_step[ids] = 0
    if hasattr(env, 'target_vx'):
        env.target_vx[ids] = 0.
        env.commands[ids, 0] = 0.
    if hasattr(env, 'zero_command_steps'):
        env.zero_command_steps[ids] = 0
    cfg = env.command_sampling
    a, b = (cfg['standstill_env_ratio'], cfg['stop_env_ratio'])
    r = cfg.get('reversal_env_ratio', 0.)
    d = cfg.get('demo_env_ratio', 0.)
    short = cfg.get('short_stop_env_ratio', 0.)
    if a + b + r + d + short == 0:
        return
    draw = torch.rand(len(ids), device=env.device)
    env.command_mode[ids[draw < a]] = 1
    stop = ids[(draw >= a) & (draw < a + b)]
    env.command_mode[stop] = 2
    if d:
        env.command_mode[ids[(draw >= a + b + r) & (draw < a + b + r + d)]] = DEMO_MODE
    if short:
        start = a + b + r + d
        selected = ids[(draw >= start) & (draw < start + short)]
        env.command_mode[selected] = SHORT_STOP_MODE
        lo, hi = cfg['short_stop_speed_range']
        speed = torch.empty(len(selected), device=env.device).uniform_(lo, hi)
        speed[torch.rand_like(speed) < cfg['short_stop_full_ratio']] = hi
        env.short_stop_speed[selected] = torch.where(
            torch.rand_like(speed) < cfg['short_stop_forward_ratio'], speed, -speed)
        begin, end = cfg['short_stop_drive_ticks']
        env.short_stop_ticks[selected] = torch.randint(begin, end+1, (len(selected),), device=env.device)
    if len(stop):
        seconds = torch.empty(len(stop), device=env.device).uniform_(*cfg['stop_drive_time_s'])
        env.stop_command_step[stop] = torch.ceil(seconds / policy_dt(getattr(env, 'cfg', None))).long()

    if r:
        reverse = ids[(draw >= a + b) & (draw < a + b + r)]
        env.command_mode[reverse] = 3
        seconds = torch.empty(len(reverse), device=env.device).uniform_(*cfg['reversal_drive_time_s'])
        env.stop_command_step[reverse] = torch.ceil(seconds / policy_dt(env.cfg)).long()

def apply_parking_commands(env, ids):
    parking = ids[env.command_mode[ids] != 0]
    if len(parking):
        heights = env.commands.new_tensor(env.command_sampling['parking_heights'])
        env.commands[parking, 2] = heights[torch.randint(len(heights), (len(parking),), device=env.device)]
    if hasattr(env, 'demo_commands'):
        demo = ids[env.command_mode[ids] == DEMO_MODE]
        set_vx(env, demo, env.demo_commands[0, 0])
        env.commands[demo, 1:] = env.demo_commands[0, 1:]
    if hasattr(env, 'short_stop_speed'):
        short = ids[env.command_mode[ids] == SHORT_STOP_MODE]
        set_vx(env, short, 0.)
        env.commands[short, 1] = 0.
    hold = ids[env.command_mode[ids] == 1]
    env.commands[hold, 1] = 0.0
    set_vx(env, hold, 0.0)
    stop = ids[env.command_mode[ids] == 2]
    if len(stop):
        lo, hi = env.command_sampling['stop_speed_range']
        if _reversal_active(env.command_sampling):
            hi = min(hi, env.speed_limit)
        speed = torch.empty(len(stop), device=env.device).uniform_(min(lo, hi), hi)
        direction = torch.where(torch.rand(len(stop), device=env.device) < 0.5, -1.0, 1.0)
        set_vx(env, stop, speed * direction)
        env.commands[stop, 1] = 0.0

    if _reversal_active(env.command_sampling):
        reverse = ids[env.command_mode[ids] == 3]
        lo, hi = env.command_sampling['reversal_speed_range']
        hi = min(hi, env.speed_limit)
        speed = torch.empty(len(reverse), device=env.device).uniform_(min(lo, hi), hi)
        # 连续均匀采样不会抽到端点，显式保留满幅反向。
        speed[torch.rand_like(speed) < env.command_sampling['full_reversal_ratio']] = hi
        set_vx(env, reverse, torch.where(torch.rand_like(speed) < .5, -speed, speed))
        env.commands[reverse, 1] = 0.

def update_stops(env):
    if hasattr(env, 'demo_commands'):
        # 按各自复位后的时间推进，完成整套后保持停车至回合结束。
        index = env.command_elapsed.clamp_max(len(env.demo_commands) - 1)
        demo = env.command_mode == DEMO_MODE
        values = env.demo_commands[index]
        # 目标先切换，实际前后指令由 step 中的 update_vx_ramp 统一更新一次。
        vx = get_vx(env, slice(None))
        vx.copy_(torch.where(demo, values[:, 0], vx))
        env.commands[:, 1:] = torch.where(demo[:, None], values[:, 1:], env.commands[:, 1:])
    if hasattr(env, 'short_stop_speed'):
        cfg = env.command_sampling
        phase = env.command_elapsed.remainder(cfg['short_stop_cycle_ticks']) - cfg['short_stop_wait_ticks']
        driving = (phase >= 0) & (phase < env.short_stop_ticks)
        short = env.command_mode == SHORT_STOP_MODE
        # 松键时目标立即归零，启用限幅时保留当前车速指令，逐拍减速。
        vx = get_vx(env, slice(None))
        vx.copy_(torch.where(short, env.short_stop_speed * driving, vx))
    stop = (env.command_mode == 2) & (env.command_elapsed >= env.stop_command_step)
    env.commands[stop, 1] = 0.0
    set_vx(env, stop, 0.0)
    if _reversal_active(env.command_sampling):
        reverse = (env.command_mode == 3) & (env.command_elapsed == env.stop_command_step)
        set_vx(env, reverse, -get_vx(env, reverse).clamp(-env.speed_limit, env.speed_limit))
