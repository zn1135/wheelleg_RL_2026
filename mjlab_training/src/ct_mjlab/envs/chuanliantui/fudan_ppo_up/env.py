"""入口 A 三级连续爬梯、逐级轮支撑与 Walk 交接判定。"""
import math

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RayCastSensorCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT

from ..fudan_ppo_down.env import randomize_down as randomize_terrain
from ..fudan_ppo_step.contacts import ContactMonitor, sample_contacts
from ..fudan_ppo_step.terrain import ElevatedGrid
from ..fudan_ppo_walk.fudan_ppo_walk import FudanEnv, PhysicalAction, make_env_cfg, reset_pose
from .config import FudanUpCfg, TASK
from .terrain import UpSectionCfg


YAW_ZONES = ('approach', 'flat', 'summit')
CROSSING_PAUSE = ('tracking_lin_vel', 'tracking_lin_vel_enhance',
                  'lin_vel_z', 'tracking_ang_vel',
                  'tracking_ang_vel_enhance', 'collision')
CROSSING_DISCOUNTS = {'nominal_state': .50, 'pitch': .70, 'ang_vel_xy': .80}


def reset_up_pose(env, ids):
    reset_pose(env, ids)
    if ids is None:
        ids = torch.arange(env.num_envs, device=env.device)
    course = env.cfg._fudan_task_cfg.up
    root = env.scene['robot'].data.default_root_state[ids].clone()
    root[:, :3] = env.scene.env_origins[ids]
    distance = torch.empty_like(root[:, 0]).uniform_(*course.approach_distance_m)
    yaw = torch.empty_like(distance).uniform_(-math.radians(course.spawn_yaw_deg), math.radians(course.spawn_yaw_deg))
    root[:, 0] -= distance
    # 斜向朝向延伸到一级入口中心，另加 ±8 cm 横向误差。
    root[:, 1] += torch.empty_like(distance).uniform_(*course.spawn_y_m) - distance * yaw.tan()
    root[:, 2] += env.action_manager.get_term('pd').reset_root_height[ids]
    root[:, 3:7] = 0.
    root[:, 3], root[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
    root[:, 7:] = 0.
    env.scene['robot'].write_root_state_to_sim(root, env_ids=ids)


class UpPhysicalAction(PhysicalAction):
    """PD 和两条延迟链读取执行动作，观测与动作正则项读取策略动作。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.policy_action = torch.zeros_like(self._raw_actions)
        self.feedforward = torch.zeros_like(self._raw_actions)

    @property
    def raw_action(self):
        return self.policy_action

    def process_actions(self, actions):
        clip = self.cfg.task_cfg.normalization.clip
        self.policy_action.copy_(actions.clamp(-clip, clip))
        super().process_actions(actions + self.feedforward)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.policy_action[env_ids] = 0.
        self.feedforward[env_ids] = 0.


class UpContactMonitor(ContactMonitor):
    def __init__(self, env, course):
        super().__init__(env, course)
        self.clean_step = torch.ones_like(self.step_contact)
        self.nonwheel_ticks = torch.zeros_like(self.ticks)
        self.side_step = torch.zeros_like(self.step_contact)
        self.side_seen = torch.zeros_like(self.step_contact)

    def reset(self, ids):
        super().reset(ids)
        self.nonwheel_ticks[ids] = 0
        self.clean_step[ids] = False
        self.side_step[ids] = False
        self.side_seen[ids] = False

    def update(self):
        force = super().update()
        nonwheel = force > self.cfg.contact_threshold_N
        self.nonwheel_ticks += nonwheel
        # 保留本策略拍任意一个 1 ms 子步的轮侧碰撞。
        self.side_step |= self.side_contact
        self.side_seen |= self.side_contact
        self.clean_step &= self.supported.all(-1) & ~self.side_contact & ~nonwheel
        return force


def make_up_env_cfg(cfg, *, randomized, num_envs, seed, disturbances):
    physics = make_env_cfg(play=not randomized, task_cfg=cfg, disturbances=disturbances)
    physics.actions['pd'].class_type = UpPhysicalAction
    physics.scene.num_envs, physics.seed = num_envs, seed
    course = cfg.up
    physics.sim.nconmax, physics.sim.njmax = course.contact_capacity, course.constraint_capacity
    terrain = physics.scene.terrain
    terrain.terrain_type = 'generator'
    terrain.max_init_terrain_level = 0
    terrain.materials = terrain.textures = terrain.geoms = ()
    terrain.terrain_generator = TerrainGeneratorCfg(seed=seed, curriculum=True, border_width=2.,
        size=course.patch_size, num_rows=len(course.levels()), color_scheme='none',
        sub_terrains={
            'flat': UpSectionCfg(course=course, flat=True, proportion=course.fixed_fractions[0]),
            'up': UpSectionCfg(course=course, flat=False, proportion=1. - course.fixed_fractions[0]),
        })
    physics.events['reset_pose'] = EventTermCfg(func=reset_up_pose, mode='reset')
    if randomized:
        physics.events['fudan_randomization'] = EventTermCfg(func=randomize_terrain, mode='startup')
    sensors = []
    for name, pattern, slots in (('step_base', '^base_link$', 1),
            ('step_legs', '^[lr]f(0|1|00|01|02|03)$', 1), ('step_wheels', '^(lfwheel|rfwheel)$', 4)):
        sensors.append(ContactSensorCfg(name=name,
            primary=ContactMatch(mode='body', pattern=pattern, entity='robot'),
            secondary=ContactMatch(mode='body', pattern='terrain'),
            fields=('found', 'force', 'pos', 'normal', 'tangent'),
            reduce='maxforce', num_slots=slots, global_frame=True))
    for name, frame, size in (
        ('up_scan', ObjRef(type='body', name='base_link', entity='robot'), (1., .6)),
        ('up_support', tuple(ObjRef(type='body', name=n, entity='robot') for n in ('lfwheel', 'rfwheel')), (0., 0.)),
    ):
        sensors.append(RayCastSensorCfg(name=name, frame=frame,
            pattern=ElevatedGrid(size=size, resolution=.1),
            ray_alignment='yaw' if name == 'up_scan' else 'world',
            max_distance=3., include_geom_groups=(0,)))
    physics.scene.sensors = tuple(sensors)
    physics.metrics['up_contacts'] = MetricsTermCfg(func=sample_contacts, per_substep=True, reduce='max')
    return physics


class UpEnv(FudanEnv):
    task_name = TASK

    def __init__(self, num_envs=4096, seed=1, device='cuda:0', randomized=True,
                 cfg=None, reset_contract=RESET_CONTRACT, disturbances=None):
        if torch.device(device).type != 'cuda':
            raise ValueError('Up uses MuJoCo Warp GPU physics')
        cfg = FudanUpCfg(real_plant_training=randomized) if cfg is None else cfg
        physics = ManagerBasedRlEnv(make_up_env_cfg(cfg, randomized=randomized,
            num_envs=num_envs, seed=seed, disturbances=disturbances), device=device)
        try:
            super().__init__(num_envs=num_envs, seed=seed, device=device, randomized=randomized,
                cfg=cfg, reset_contract=reset_contract, physics_env=physics, disturbances=disturbances)
        except BaseException:
            physics.close()
            raise

        self.terrain = physics.scene.terrain
        ids = torch.arange(num_envs, device=device)
        quotas = [num_envs * p for p in cfg.up.fixed_fractions]
        counts = [math.floor(q) for q in quotas]
        remainder_order = sorted(range(len(counts)), key=lambda i: (quotas[i] - counts[i], i), reverse=True)
        for i in remainder_order[:num_envs - sum(counts)]:
            counts[i] += 1
        self.tier = torch.bucketize(ids, ids.new_tensor(counts).cumsum(0), right=True)
        self.stairs = self.tier > 0
        self.terrain.terrain_types.copy_(self.stairs.long())
        self.terrain.terrain_levels.copy_((self.tier - 1).clamp_min(0))
        self.terrain.env_origins[:] = self.terrain.terrain_origins[
            self.terrain.terrain_levels, self.terrain.terrain_types]
        self.geometry = self.commands.new_tensor(cfg.up.levels())[self.terrain.terrain_levels]
        self.depth = self.geometry[:, 3]
        self.top_start = 2 * self.depth
        self.top_end = self.top_start + cfg.up.profile['summit_depth_m']
        self.stage = torch.zeros_like(ids)
        self.handoff_ticks = torch.zeros_like(ids)
        self.reflex_ticks = torch.zeros_like(ids)
        self.reflex_seen = torch.zeros_like(self.stairs)
        self.side_previous = torch.zeros_like(self.stairs)
        self.k_ff = cfg.up.k_ff if randomized else 0.
        self.ff_ticks = torch.zeros_like(ids)
        self.ff_trigger_stage = torch.full_like(ids, -1)
        self.ff_cooldown = torch.zeros_like(ids)
        self.ff_count = torch.zeros_like(ids)
        self.ff_vector = self.commands.new_tensor(cfg.up.ff_action)
        self.ff_wave = torch.hann_window(round(cfg.up.ff_duration_s / self.dt), periodic=False, device=device)
        self.support_ticks = ids.new_zeros((num_envs, 2))
        self.alignment_ticks = torch.zeros_like(ids)
        self.ray_failed = torch.zeros_like(self.stairs)
        self.progress_mark = torch.zeros_like(self.commands[:, 0])
        self.height_mark = torch.zeros_like(self.progress_mark)
        self.previous_wheel_z = self.commands.new_zeros((num_envs, 2))
        self.approach_tangent = torch.zeros_like(self.progress_mark)
        self.alignment_speed = torch.zeros_like(self.progress_mark)
        self.cruise = torch.zeros_like(self.progress_mark)
        self.yaw_request = self.commands.new_zeros((num_envs, len(YAW_ZONES)))
        self.yaw_error_sum = torch.zeros_like(self.yaw_request)
        self.yaw_error_count = torch.zeros_like(self.yaw_request, dtype=torch.long)
        self.episode_records = []
        self.collect_episodes = False
        self.contacts = UpContactMonitor(physics, cfg.up)
        physics._step_contacts = self.contacts
        self.command_scale = self.commands.new_tensor(cfg.normalization.command)
        self.command_sampling.update(version='fudan-up-highland-3step-commands-v1',
            terrain_env_fraction=list(cfg.up.fixed_fractions),
            turn_fraction=cfg.up.turn_fraction, yaw_range_rad_s=list(cfg.commands.yaw_range))

    def reset_idx(self, ids):
        if not len(ids):
            return
        self.contacts.reset(ids)
        self.stage[ids] = 0
        self.handoff_ticks[ids] = 0
        self.reflex_ticks[ids] = 0
        self.reflex_seen[ids] = self.side_previous[ids] = False
        self.ff_ticks[ids] = self.ff_cooldown[ids] = self.ff_count[ids] = 0
        self.ff_trigger_stage[ids] = -1
        self.support_ticks[ids] = 0
        self.yaw_error_sum[ids] = self.yaw_error_count[ids] = 0
        super().reset_idx(ids)
        self.ray_failed[ids] = False
        self.progress_mark[ids] = self.position[ids, 0]
        quat = self.robot.data.root_link_quat_w[ids]
        self.approach_tangent[ids] = (2 * torch.atan2(quat[:, 3], quat[:, 0])).tan()
        z = self.env.sim.data.xpos[ids[:, None], self.wheel_ids, 2]
        self.previous_wheel_z[ids] = z
        self.height_mark[ids] = z.mean(-1)

    def sample_yaw(self, count):
        values = self.commands.new_empty((count, len(YAW_ZONES))).uniform_(*self.cfg.commands.yaw_range)
        return values * (torch.rand_like(values) < self.cfg.up.turn_fraction)

    def resample(self, ids):
        course = self.cfg.up
        stairs = self.stairs[ids]
        draw = self.commands.new_empty(len(ids))
        align = stairs & (draw.uniform_(0., 1.) < course.low_speed_fraction)
        duration = draw.uniform_(*course.alignment_time_s) / self.dt
        self.alignment_ticks[ids] = torch.where(align, duration.round().long(), 0)
        self.alignment_speed[ids] = draw.uniform_(*course.alignment_speed_m_s)
        self.cruise[ids] = torch.where(stairs, draw.clone().uniform_(*course.runup_speed_m_s),
                                      draw.uniform_(*course.flat_speed_m_s))
        self.yaw_request[ids] = self.sample_yaw(len(ids))
        self.commands[ids, 0] = torch.where(align, self.alignment_speed[ids], self.cruise[ids])
        self.commands[ids, 1] = torch.where(stairs, self.yaw_request[ids, 0], self.yaw_request[ids, 1])
        self.commands[ids, 2] = torch.where(stairs, draw.clone().uniform_(*self.cfg.commands.height_range),
                                          draw.uniform_(.26, self.cfg.commands.height_range[1]))

    def _update_state(self, ids=None):
        super()._update_state(ids)
        if not hasattr(self, 'contacts'):
            return
        scan, support = (self.env.scene[name].data for name in ('up_scan', 'up_support'))
        missed = (scan.distances < 0.).any(-1) | (support.distances < 0.).any(-1)
        self.terrain_samples = scan.hit_pos_w[..., 2].nan_to_num()
        self.support_height = support.hit_pos_w[..., 2].nan_to_num()
        selection = slice(None) if ids is None else ids
        self.ray_failed[selection] |= missed[selection]
        self.height[selection] = self.position[selection, 2] - self.support_height[selection].mean(-1)

    def observations(self):
        obs, critic = super().observations()
        norm = self.cfg.normalization
        heights = self.position[:, 2, None] - self.terrain_samples
        critic[:, 46:123] = (heights - norm.height_center).clamp(-1., 1.) * norm.height_scale
        return obs, critic

    def wheel_section(self):
        return (self.env.sim.data.xpos[:, self.wheel_ids] - self.terrain.env_origins[:, None]).unbind(-1)[:2]

    def crossing_window(self, x):
        course = self.cfg.up
        return (self.stairs & (x.amax(-1) >= -course.crossing_before_m)
                & (x.amin(-1) < self.top_start + course.crossing_after_m))

    def target_support(self, x):
        course = self.cfg.up
        margin = course.edge_margin_m
        depth, summit = self.depth[:, None], self.top_start[:, None]
        on_face = torch.stack((
            (x >= margin) & (x < depth - margin),
            (x >= depth + margin) & (x < summit - margin),
            (x >= summit + margin) & (x < self.top_end[:, None] - margin),
        ), dim=-1)
        correct_height = (self.support_height[..., None] - self.geometry[:, None, :3]).abs()
        loaded = self.contacts.supported & self.stairs[:, None]
        return on_face & (correct_height <= course.support_height_tolerance_m) & loaded[..., None]

    def lift_reflex(self, crossing, wheel_z):
        eligible = crossing & (self.stage < 3)
        # 持续顶住同一立面只开一次窗，新的碰撞才允许重新触发。
        trigger = eligible & self.contacts.side_step & ~self.side_previous & (self.reflex_ticks == 0)
        self.reflex_seen |= trigger
        self.side_previous.copy_(self.contacts.side_step)
        ticks = round(self.cfg.up.lift_reflex_s / self.dt)
        self.reflex_ticks = torch.where(trigger, ticks, self.reflex_ticks)
        rising = ((wheel_z - self.previous_wheel_z) / self.dt).clamp(0., 1.).mean(-1)
        guidance = rising * eligible * (self.reflex_ticks > 0)
        self.reflex_ticks = torch.where(eligible, (self.reflex_ticks - 1).clamp_min(0), 0)
        self.previous_wheel_z.copy_(wheel_z)
        return guidance

    def feedforward_action(self):
        # 本拍使用前一拍结束时已知的碰撞。24 个离散采样点包含两个零端点。
        index = (len(self.ff_wave) - self.ff_ticks).clamp_max(len(self.ff_wave)-1)
        weight = self.ff_wave[index] * (self.ff_ticks > 0) * self.k_ff
        return weight[:, None] * self.ff_vector

    def advance_feedforward(self, x):
        eligible = self.crossing_window(x) & (self.stage < 3) & self.contacts.side_step
        trigger = eligible & (self.ff_ticks == 0) & (self.ff_cooldown == 0) & (self.k_ff > 0.)
        self.ff_trigger_stage = torch.where(trigger, self.stage, self.ff_trigger_stage)
        # 晋级后允许原脉冲正常结束，但它的冷却只属于触发时所在的台阶。
        same_stage = self.stage == self.ff_trigger_stage
        cooldown = same_stage.long() * round(self.cfg.up.ff_cooldown_s / self.dt)
        self.ff_cooldown = torch.where(self.ff_ticks == 1, cooldown, (self.ff_cooldown - 1).clamp_min(0))
        self.ff_ticks = torch.where(trigger, len(self.ff_wave), (self.ff_ticks - 1).clamp_min(0))
        self.ff_count += trigger
        return trigger

    def reward(self):
        _, terms = super().reward()
        x, _ = self.wheel_section()
        crossing = self.crossing_window(x)
        scales = self.cfg.rewards.scales
        terms['collision'] = scales['collision'] * self.dt * self.contacts.step_contact
        for name in CROSSING_PAUSE:
            terms[name].masked_fill_(crossing, 0.)
        # 爬梯时只在双轮同时承重的拍上恢复原站高奖励。
        terms['base_height'].masked_fill_(crossing & ~self.contacts.supported.all(-1), 0.)
        for name, factor in CROSSING_DISCOUNTS.items():
            terms[name] *= torch.where(crossing, factor, 1.)

        # 只奖励向前和向上刷新过的最远位置，后退重冲和原地跳动不能重复计分。
        wheel_z = self.env.sim.data.xpos[:, self.wheel_ids, 2]
        course = self.cfg.up
        in_climb = self.stairs & (self.stage < 3) & (x.amax(-1) >= -course.crossing_before_m)
        forward = (self.position[:, 0] - self.progress_mark).clamp(0., self.dt * course.runup_speed_m_s[1])
        height = wheel_z.mean(-1)
        ascent = (height - self.height_mark).clamp(0., .04)
        self.progress_mark = torch.where(in_climb, torch.maximum(self.progress_mark, self.position[:, 0]),
                                         self.position[:, 0])
        self.height_mark = torch.where(in_climb, torch.maximum(self.height_mark, height), height)
        advancing = self.stairs & (self.stage < 3)
        terms['up_progress'] = scales['up_progress'] * (forward + 1.5 * ascent) * in_climb
        terms['up_lift_reflex'] = scales['up_lift_reflex'] * self.dt * self.lift_reflex(crossing, wheel_z)

        self.support = self.target_support(x)
        target = self.support.gather(2, self.stage.clamp_max(2)[:, None, None].expand(-1, 2, 1)).squeeze(-1)
        budget = round(self.cfg.up.support_reward_s / self.dt)
        credited = target & advancing[:, None] & (self.support_ticks < budget)
        self.support_ticks += credited
        terms['up_support'] = scales['up_support'] * self.dt * credited.float().mean(-1)
        return torch.stack(list(terms.values())).sum(0), terms

    def advance_stages(self, support, failed):
        # 双轮在更高台面着地也算越过中间台阶。飞过沿口但尚未承重时不计分。
        landed = support.long().argmax(-1) + 1
        landed = torch.where(support.any(-1), landed, 0).amin(-1)
        previous = self.stage
        self.stage = torch.where(failed, previous, torch.maximum(previous, landed))
        advanced = self.stage > previous
        self.support_ticks[advanced] = 0
        self.ff_cooldown[advanced] = 0
        return tuple((previous < level) & (self.stage >= level) for level in (1, 2, 3))

    def update_handoff(self, clean_top, velocity, acceleration, terminated):
        course = self.cfg.up
        roll = torch.atan2(-self.gravity[:, 1], -self.gravity[:, 2]).abs()
        pitch = self.gravity[:, 0].clamp(-1., 1.).asin().abs()
        stable = (clean_top & ~terminated & (self.stage == 3)
                  & (torch.maximum(roll, pitch) <= math.radians(course.handoff_angle_deg))
                  & ((self.commands[:, 0] - course.handoff_target_m_s).abs() <= .10)
                  & ((velocity[:, 0] - course.handoff_target_m_s).abs() <= course.handoff_speed_error_m_s)
                  & (velocity[:, 1].abs() <= course.handoff_lateral_speed_m_s)
                  & (velocity[:, 2].abs() <= course.handoff_vertical_speed_m_s)
                  & (self.angular[:, 2].abs() <= course.handoff_yaw_rate_rad_s)
                  & (acceleration <= course.handoff_accel_m_s2))
        self.handoff_ticks = torch.where(stable, self.handoff_ticks + 1, 0)
        return self.handoff_ticks >= math.ceil(course.handoff_s / self.dt)

    def yaw_zones(self, x):
        approach = self.stairs & (x.amax(-1) < -self.cfg.up.crossing_before_m)
        summit = self.stairs & (x.amin(-1) >= self.top_start + self.cfg.up.crossing_after_m)
        return torch.stack((approach, ~self.stairs, summit), -1)

    def update_commands(self, x):
        course = self.cfg.up
        period = round(course.turn_period_s / self.dt)
        redraw = (self.episode_steps.remainder(period) == 0).nonzero().flatten()
        self.yaw_request[redraw] = self.sample_yaw(len(redraw))
        zones = self.yaw_zones(x)
        yaw = self.yaw_request.clone()
        yaw[:, 2].clamp_(-course.handoff_command_yaw_rad_s, course.handoff_command_yaw_rad_s)
        self.commands[:, 1] = (yaw * zones).sum(-1)
        on_top = self.stairs & (x.amin(-1) >= self.top_start)
        braking = on_top | (~self.stairs & (self.episode_steps >= round(course.flat_brake_s / self.dt)))
        target = torch.where(self.stairs, course.handoff_target_m_s, 0.)
        speed = self.commands[:, 0]
        delta = (target - speed).clamp(-course.command_deceleration_m_s2 * self.dt,
                                     course.command_deceleration_m_s2 * self.dt)
        approach = torch.where(self.episode_steps < self.alignment_ticks, self.alignment_speed, self.cruise)
        self.commands[:, 0] = torch.where(braking, speed + delta, approach)

    def record_episodes(self, ids, success, failure):
        force = self.contacts.peak[ids].amax(-1)
        rate = self.contacts.nonwheel_ticks[ids] / self.contacts.ticks[ids].clamp_min(1)
        values = torch.column_stack((ids, self.tier[ids], self.stage[ids], success[ids], failure[ids],
            self.contacts.failed[ids], self.contacts.side_seen[ids], self.reflex_seen[ids], self.ff_count[ids],
            rate, force, self.episode_steps[ids], self.yaw_error_sum[ids], self.yaw_error_count[ids])).tolist()
        for idx, tier, stage, passed, failed, contact_failed, side, reflex, ff_count, rate, force, ticks, *yaw in values:
            row = dict(env=int(idx), level=int(tier), step1_pass=stage >= 1, step2_pass=stage >= 2,
                step3_pass=stage >= 3, handoff=bool(passed), failed=bool(failed),
                contact_failed=bool(contact_failed), side_contact=bool(side), lift_trigger=bool(reflex),
                ff_trigger_rate=float(ff_count > 0), ff_count=int(ff_count), k_ff=self.k_ff,
                nonwheel_contact_rate=rate, nonwheel_contact_peak_N=force, policy_ticks=int(ticks))
            for zone, error, samples in zip(YAW_ZONES, yaw[:len(YAW_ZONES)], yaw[len(YAW_ZONES):]):
                row[f'yaw_{zone}_samples'] = int(samples)
                row[f'yaw_{zone}_mae_rad_s'] = error / samples if samples else None
            self.episode_records.append(row)

    def lane_exit(self, x, y):
        # 斜向出生时通道沿接近方向延伸，一级沿起按固定通道约束双轮。
        reference = x.clamp_max(0.) * self.approach_tangent[:, None]
        stairs_out = (y - reference).abs().amax(-1) > self.cfg.up.lane_half_width_m
        return torch.where(self.stairs, stairs_out, y.abs().amax(-1) > 1.65)

    def step(self, actions, *, auto_reset=True, resample=True):
        self.contacts.step_contact.zero_()
        self.contacts.step_speed_peak.zero_()
        self.contacts.side_step.zero_()
        self.contacts.clean_step.fill_(True)
        self.action.feedforward.copy_(self.feedforward_action())
        previous_velocity = self.robot.data.root_link_lin_vel_w.clone()
        zones = self.yaw_zones(self.wheel_section()[0]) & (self.commands[:, 1, None] != 0.)
        obs, critic, reward, done, info, history = super().step(actions, auto_reset=False, resample=False)
        if self.contacts.capacity_overflow.any():
            raise RuntimeError('Up simulation contact/constraint capacity overflow')
        course = self.cfg.up
        x, y = self.wheel_section()
        relative = self.position - self.terrain.env_origins
        lane_out = self.lane_exit(x, y)
        field_out = (relative[:, 0] < -course.first_edge_m + .55) | (relative[:, 0] > 4.8)
        ran_off_top = self.stairs & (x.amax(-1) >= self.top_end - course.edge_margin_m)
        fallen = self.fail_ticks > self.cfg.env.fail_ticks
        failure = self.ray_failed | (~self.stairs & self.contacts.failed) | lane_out | field_out | ran_off_top | fallen
        first, second, third = self.advance_stages(self.support, done | failure)
        ff_trigger = self.advance_feedforward(x)
        velocity = self.robot.data.root_link_lin_vel_w
        acceleration = ((velocity[:, :2] - previous_velocity[:, :2]) / self.dt).norm(dim=-1)
        clean_top = self.contacts.clean_step & self.support[:, :, 2].all(-1) & (
            x.amin(-1) >= self.top_start + course.handoff_depth_m)
        success = self.update_handoff(clean_top, velocity, acceleration, done | failure)
        flat_timeout = ~self.stairs & (self.episode_steps >= round(course.flat_duration_s / self.dt))
        done |= success | failure | flat_timeout
        info['time_outs'] = (info['time_outs'] | flat_timeout) & ~failure & ~success
        self.yaw_error_sum += (self.angular[:, 2] - self.commands[:, 1]).abs()[:, None] * zones
        self.yaw_error_count += zones

        for name, event in (('up_step1', first), ('up_step2', second), ('up_step3', third), ('up_handoff', success)):
            bonus = self.cfg.rewards.scales[name] * self.dt * event
            info['terms'][name] = bonus
            reward += bonus
        reward = reward.masked_fill(self.ray_failed, 0.)
        info['terms'] = {name: term.masked_fill(self.ray_failed, 0.) for name, term in info['terms'].items()}
        info.update(up_step1=first, up_step2=second, up_step3=third, up_success=success, up_failure=failure,
                    ff_trigger=ff_trigger,
                    up_lane_exit=lane_out, up_field_exit=field_out, up_top_exit=ran_off_top, up_fallen=fallen,
                    up_clean_top=clean_top, up_handoff_ticks=self.handoff_ticks.clone(), terrain_valid=~self.ray_failed)
        if resample:
            self.update_commands(x)
        if auto_reset and done.any():
            ids = done.nonzero().flatten()
            if self.collect_episodes:
                self.record_episodes(ids, success, failure)
            self.reset_idx(ids)
            self.env.sim.forward()
            self.env.scene.update(dt=0.)
            self.env.sim.sense()
            self._update_state(ids)
            reset_obs, reset_critic = self.observations()
            # 复位时只取新回合的带噪观测，其他环境沿用已经入历史的同一帧。
            obs[ids], critic[ids] = reset_obs[ids], reset_critic[ids]
            self.history[ids] = self._history_frame[ids].repeat(1, 5)
            self._history_needs_fill[ids] = False
        if resample:
            command = (self.commands * self.command_scale).clamp(-self.cfg.normalization.clip, self.cfg.normalization.clip)
            obs[:, 6:9] = command
            critic[:, 9:12] = command
            history[:, -19:-16] = command
        return obs, critic, reward, done, info, history
