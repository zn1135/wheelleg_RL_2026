"""保留实体控制和训练历史，单独处理下台地形、落地判定和课程。"""
import math

import numpy as np
import torch
from scipy.spatial import ConvexHull
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RayCastSensorCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from ..fudan_ppo_step.contacts import ContactMonitor, sample_contacts
from ..fudan_ppo_step.terrain import ElevatedGrid
from ..fudan_ppo_walk.fudan_ppo_walk import FudanEnv, make_env_cfg, randomize
from ct_mjlab.fudan_ppo_walk.contract import LEGS, RESET_CONTRACT

from .config import FudanDownCfg, RECIPE, TASK, V4_RECIPE, V6_RECIPE, V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE
from .reflex import DownReflex
from .terrain import DownSectionCfg


@requires_model_fields('body_mass', 'body_inertia', 'body_ipos', 'geom_friction',
                       'geom_solref', 'dof_frictionloss', recompute=RecomputeLevel.set_const)
def randomize_down(env, env_ids):
    model = env.sim.mj_model
    terrain = model.body('terrain').id
    env._terrain_friction_ids = torch.tensor([g for g in range(model.ngeom)
        if model.geom_bodyid[g] == terrain and (model.geom_contype[g] or model.geom_conaffinity[g])],
        device=env.device)
    randomize(env, env_ids)



class DownContactMonitor(ContactMonitor):
    """在 1 ms 物理采样上累计整个策略拍的清洁支撑和沿后非轮接触。"""

    def __init__(self, env):
        super().__init__(env.env, env.cfg.down)
        if hasattr(self, 'top_all_substeps'):
            # Step v20 的固定 200 mm 台面子步统计不适用于 Down 多级地形。
            del self.top_all_substeps
        self.down = env
        self.curb_contact_latched = torch.zeros_like(self.step_contact)
        self.approach_grounded = torch.zeros_like(self.step_contact)
        self.clean_step = torch.ones_like(self.step_contact)
        self.downstream_hit = torch.zeros_like(self.step_contact)
        self.entered_drop = torch.zeros_like(self.step_contact)
        self.base_step_peak = torch.zeros_like(self.step_speed_peak)
        self.floor_step = torch.ones_like(self.step_contact)
        self.first_bottom_parts = torch.zeros_like(self.count, dtype=torch.bool)

    def reset(self, ids):
        super().reset(ids)
        self.entered_drop[ids] = False
        self.curb_contact_latched[ids] = False
        self.approach_grounded[ids] = False

    def update(self):
        force = super().update()
        self.base_step_peak = torch.maximum(self.base_step_peak, self.env.scene['step_base'].data.force.norm(dim=-1).amax(-1))
        x, _ = self.down.wheel_section()
        self.entered_drop |= (self.down.modes != 0) & (x.amax(-1) > 0.)
        hot = force > self.cfg.contact_threshold_N
        if self.down.final_floor_handoff:
            # 同一物理拍中首碰的机身和腿杆可以同时计数。
            first = self.entered_drop & hot & ~self.downstream_hit & ~self.down.bottom_out
            self.first_bottom_parts |= first[:, None] & (self.streak > 0.)
            if self.down.stage1:
                self.down.bottom_parts_ever |= self.entered_drop[:, None] & (self.streak > 0.)
            wheels = self.env.scene['step_wheels'].data
            if self.down.cfg.down_recipe in (V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE):
                task = self.down
                self.approach_grounded |= self.supported.all(-1)
                rise = task.geometry[task.terrain.terrain_levels, 1]
                thickness = self.cfg.profile['lip_thickness_m']
                origin = task.terrain.env_origins
                cx = wheels.pos[...,0] - (origin[:,0] + task.edge_from_spawn)[:,None]
                touch = ((wheels.found > 0) & (wheels.force.norm(dim=-1) > 1.)
                         & (cx >= -thickness-.010) & (cx <= .010)
                         & (wheels.pos[...,2] > origin[:,2,None]+.001)).any(-1)
                front = x.amax(-1)
                near = front >= -(thickness + self.cfg.wheel_radius_m + .030)
                self.curb_contact_latched |= ((task.modes != 0) & ~task.past_lip & near
                                              & (touch | (rise == 0) | (front >= -thickness)))
            floor_contact = ((wheels.found > 0) & (wheels.force.norm(dim=-1) > self.cfg.contact_threshold_N)
                             & (wheels.normal[..., 2].abs() > .7) & (wheels.pos[..., 2].abs() <= .015))
            self.floor_step &= floor_contact.reshape(self.env.num_envs, 2, 4).any(-1).all(-1)
        self.downstream_hit |= self.entered_drop & hot
        self.clean_step &= self.supported.all(-1) & ~self.side_contact & ~hot
        return force


def down_yaw_range_deg(course, iteration=0):
    if not hasattr(course, 'yaw_start_range_deg'):
        return 0., float(course.reset_yaw_deg)
    steps = max(1, int(course.yaw_curriculum_iters))
    progress = min(max(float(iteration) / steps, 0.), 1.)
    lo = course.yaw_start_range_deg[0] + progress * (course.yaw_end_range_deg[0] - course.yaw_start_range_deg[0])
    hi = course.yaw_start_range_deg[1] + progress * (course.yaw_end_range_deg[1] - course.yaw_start_range_deg[1])
    return float(lo), float(hi)


def randomize_down_yaw(env, env_ids):
    course = env.cfg._fudan_task_cfg.down
    ids = env_ids[env.scene.terrain.terrain_types[env_ids] != 0]
    if hasattr(course, 'yaw_start_range_deg'):
        lo, hi = down_yaw_range_deg(course, getattr(env, '_down_yaw_iteration', 0))
        mag = torch.empty(len(ids), device=env.device).uniform_(lo, hi)
        sign = torch.where(torch.rand(len(ids), device=env.device) < .5, -1., 1.)
        angles = sign * mag
    else:
        angles = torch.empty(len(ids), device=env.device).uniform_(-course.reset_yaw_deg, course.reset_yaw_deg)
        angles[torch.rand_like(angles) < course.straight_fraction] = 0.
    half = angles.deg2rad() * .5
    quat = env.sim.data.qpos[ids, 3:7].clone()
    quat[:, 0], quat[:, 3] = half.cos(), half.sin()
    env.sim.data.qpos[ids, 3:7] = quat


def make_down_env_cfg(cfg, *, randomized, num_envs, seed, disturbances):
    physics = make_env_cfg(play=not randomized, task_cfg=cfg, disturbances=disturbances)
    physics.scene.num_envs, physics.seed = num_envs, seed
    course = cfg.down
    physics.sim.nconmax, physics.sim.njmax = course.contact_capacity, course.constraint_capacity
    terrain = physics.scene.terrain
    terrain.terrain_type = 'generator'
    terrain.max_init_terrain_level = 0
    terrain.materials = terrain.textures = terrain.geoms = ()
    terrain.terrain_generator = TerrainGeneratorCfg(seed=seed, curriculum=True,
        border_width=2., size=course.patch_size, num_rows=len(course.levels()), num_cols=3,
        color_scheme='none', sub_terrains={
            mode: DownSectionCfg(mode=mode, course=course, proportion=weight)
            for mode, weight in (('flat', .2), ('before', .4), ('middle', .4))})
    if randomized:
        physics.events['fudan_randomization'] = EventTermCfg(func=randomize_down, mode='startup')
        if cfg.down_recipe in (V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE):
            physics.events['down_yaw'] = EventTermCfg(func=randomize_down_yaw, mode='reset')
    sensors = []
    for name, pattern, slots in (('step_base', '^base_link$', 1),
            ('step_legs', '^[lr]f(0|1|00|01|02|03)$', 1), ('step_wheels', '^(lfwheel|rfwheel)$', 4)):
        sensors.append(ContactSensorCfg(name=name, primary=ContactMatch(mode='body', pattern=pattern, entity='robot'),
            secondary=ContactMatch(mode='body', pattern='terrain'),
            fields=('found', 'force', 'pos', 'normal', 'tangent'),
            reduce='maxforce', num_slots=slots, global_frame=True))
    for name, frame, size in (
        ('down_scan', ObjRef(type='body', name='base_link', entity='robot'), (1., .6)),
        ('down_support', tuple(ObjRef(type='body', name=n, entity='robot') for n in ('lfwheel', 'rfwheel')), (0., 0.)),
    ):
        sensors.append(RayCastSensorCfg(name=name, frame=frame,
            pattern=ElevatedGrid(size=size, resolution=.1), ray_alignment='yaw' if name == 'down_scan' else 'world',
            max_distance=3., include_geom_groups=(0,)))
    physics.scene.sensors = tuple(sensors)
    physics.metrics['down_contacts'] = MetricsTermCfg(func=sample_contacts, per_substep=True, reduce='max')
    return physics


class DownEnv(FudanEnv):
    task_name = TASK

    def __init__(self, num_envs=4096, seed=1, device='cuda:0', randomized=True,
                 cfg=None, reset_contract=RESET_CONTRACT, disturbances=None):
        if torch.device(device).type != 'cuda':
            raise ValueError('Down uses MuJoCo Warp GPU physics')
        cfg = FudanDownCfg(real_plant_training=randomized) if cfg is None else cfg
        self.final_floor_handoff = cfg.down_recipe != V4_RECIPE
        self.stage1 = cfg.down_recipe in (V13_S1_RECIPE, V14_RECIPE, RECIPE)
        physics = ManagerBasedRlEnv(make_down_env_cfg(cfg, randomized=randomized, num_envs=num_envs,
                                    seed=seed, disturbances=disturbances), device=device)
        try:
            super().__init__(num_envs=num_envs, seed=seed, device=device, randomized=randomized,
                cfg=cfg, reset_contract=reset_contract, physics_env=physics, disturbances=disturbances)
        except BaseException:
            physics.close()
            raise
        self.terrain = physics.scene.terrain
        ids = torch.arange(num_envs, device=device)
        groups = ids * 5 // num_envs
        self.terrain.terrain_types.copy_(torch.where(groups < 1, 0, torch.where(groups < 3, 1, 2)))
        self.terrain.terrain_levels.zero_()
        flat_frac = float(getattr(cfg.down, 'flat_env_fraction', .2))
        if not cfg.down.curriculum:
            # Largest-remainder rounding keeps the requested overall proportions.
            quotas = [num_envs * flat_frac, *(num_envs * (1. - flat_frac) * w for w in cfg.down.fixed_level_weights)]
            counts = [math.floor(q) for q in quotas]
            order = sorted(range(len(quotas)), key=lambda i: quotas[i]-counts[i], reverse=True)
            for i in order[:num_envs-sum(counts)]:
                counts[i] += 1
            boundaries = ids.new_tensor(counts).cumsum(0)
            levels = torch.bucketize(ids, boundaries, right=True)-1
            # Alternate the spawn type within and across tiers, including odd-sized tiers.
            self.terrain.terrain_types.copy_(torch.where(levels < 0, 0, 1+(ids-counts[0]).remainder(2)))
            self.terrain.terrain_levels.copy_(levels.clamp_min(0))
        self.geometry = torch.tensor(cfg.down.levels(), device=device, dtype=torch.float32)
        self.attempts = torch.zeros(len(self.geometry), device=device, dtype=torch.long)
        self.completions = torch.zeros_like(self.attempts)
        self.bottom_outs = torch.zeros_like(self.attempts)
        self.obstacle_started = torch.zeros(num_envs, device=device, dtype=torch.bool)
        if self.stage1:
            # 1 N 起，后续为 10 N 一箱，最后一箱保留 >= 10000 N 的峰值。
            self.bottom_parts_ever = torch.zeros((num_envs,2),device=device,dtype=torch.bool)
            self.base_peak_histogram = torch.zeros((len(self.geometry), 1002), device=device, dtype=torch.long)
        self.approach_air_count = torch.zeros_like(self.attempts)
        self.prelip_base_count = torch.zeros_like(self.attempts)
        self.clean_full_count = torch.zeros_like(self.attempts)
        self.bottom_base = torch.zeros_like(self.attempts)
        self.bottom_legs = torch.zeros_like(self.attempts)
        self.final_floor_arrivals = torch.zeros_like(self.attempts)
        self.v2_completions = torch.zeros_like(self.attempts)
        self.approach_stalls = torch.zeros_like(self.attempts)
        self.edge_from_spawn = torch.zeros(num_envs, device=device)
        self.crossed = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.past_lip = torch.zeros_like(self.crossed)
        self.approach_air = torch.zeros_like(self.crossed)
        self.prelip_base_hit = torch.zeros_like(self.crossed)
        self.base_hit = torch.zeros_like(self.crossed)
        self.lip_clear_awarded = torch.zeros_like(self.crossed)
        self.bottom_out = torch.zeros_like(self.crossed)
        self.final_floor_reached = torch.zeros_like(self.crossed)
        self.v2_reached = torch.zeros_like(self.crossed)
        self.handoff_awarded = torch.zeros_like(self.crossed)
        self.ray_failed = torch.zeros_like(self.crossed)
        self.landing_ticks = torch.zeros_like(ids)
        self.handoff_ticks = torch.zeros_like(ids)
        self.handoff_glitch_ticks = torch.zeros_like(ids)
        self.v2_handoff_ticks = torch.zeros_like(ids)
        self.v2_handoff_glitch_ticks = torch.zeros_like(ids)
        self.crossing_ticks = torch.zeros_like(ids)
        self.stall_ticks = torch.zeros_like(ids)
        self._set_origins(ids)
        if cfg.down_recipe in (V6_RECIPE, V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE):
            model = physics.sim.mj_model
            body = model.body('robot/base_link').id
            (self.base_geom,) = np.flatnonzero((model.geom_bodyid == body) &
                ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
            mesh = model.geom_dataid[self.base_geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            hull = vertices[ConvexHull(vertices).vertices]
            self.base_vertices = torch.tensor(hull.T.copy(), device=device)
        self.contacts = DownContactMonitor(self)
        self.reflex = (DownReflex(num_envs, device, cfg.down, cfg.normalization, cfg.control.leg_position_scale)
                       if cfg.down_recipe == V12_RECIPE else None)
        physics._step_contacts = self.contacts
        self.env._down_yaw_iteration = 0
        self.command_sampling.update(version='fudan-down-center-handoff-commands-v2',
            terrain_env_fraction=[flat_frac, (1. - flat_frac) / 2., (1. - flat_frac) / 2.], fixed_level_weights=list(cfg.down.fixed_level_weights),
            approach_speed_m_s=[cfg.down.approach_speed_min_m_s, cfg.commands.velocity_max],
            handoff_speed_m_s=cfg.down.handoff_target_m_s)
        if self.final_floor_handoff:
            self.command_sampling.update(version='fudan-down-center-handoff-commands-v5',
                                         approach_height_m=list(cfg.down.approach_height_range_m))

    def set_yaw_iteration(self, iteration):
        self.env._down_yaw_iteration = int(iteration)
        return down_yaw_range_deg(self.cfg.down, iteration)

    @property
    def modes(self):
        return self.terrain.terrain_types

    def _set_origins(self, ids):
        levels = self.terrain.terrain_levels[ids]
        types = self.modes[ids]
        self.terrain.env_origins[ids] = self.terrain.terrain_origins[levels, types]
        thickness = (self.geometry[levels, 1] > 0) * self.cfg.down.profile['lip_thickness_m']
        offset = torch.where(types == 1,
            thickness + self.cfg.down.profile['approach_length_m'] - .22, thickness + .64)
        if self.cfg.down_recipe in (V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE) and self.randomized:
            # 地形不动，出生原点移动量和到外沿的距离变化相反。
            distance = torch.empty_like(offset).uniform_(*self.cfg.down.spawn_distance_m)
            sampled = torch.where(types != 0, thickness + distance, offset)
            self.terrain.env_origins[ids, 0] += offset - sampled
            offset = sampled
        self.edge_from_spawn[ids] = offset

    def resample(self, ids):
        flat = ids[self.modes[ids] == 0]
        super().resample(flat)
        down = ids[self.modes[ids] != 0]
        self.commands[down, 0] = torch.empty(len(down), device=self.device).uniform_(
            self.cfg.down.approach_speed_min_m_s, self.cfg.commands.velocity_max)
        self.commands[down, 1] = 0.
        heights = self.cfg.down.approach_height_range_m if self.final_floor_handoff else (.24, .35)
        self.commands[down, 2] = torch.empty(len(down), device=self.device).uniform_(*heights)

    def reset_idx(self, ids):
        if not len(ids):
            return
        self._set_origins(ids)
        self.contacts.reset(ids)
        self.obstacle_started[ids] = False
        if self.stage1:
            self.bottom_parts_ever[ids] = False
        if self.reflex is not None:
            self.reflex.reset(ids)
        self.crossed[ids] = False
        self.past_lip[ids] = False
        self.approach_air[ids] = False
        self.prelip_base_hit[ids] = False
        self.base_hit[ids] = False
        self.lip_clear_awarded[ids] = False
        self.bottom_out[ids] = False
        self.final_floor_reached[ids] = False
        self.v2_reached[ids] = False
        self.handoff_awarded[ids] = False
        self.ray_failed[ids] = False
        self.landing_ticks[ids] = 0
        self.handoff_ticks[ids] = 0
        self.handoff_glitch_ticks[ids] = 0
        self.v2_handoff_ticks[ids] = 0
        self.v2_handoff_glitch_ticks[ids] = 0
        self.crossing_ticks[ids] = 0
        self.stall_ticks[ids] = 0
        super().reset_idx(ids)
        self.ray_failed[ids] = False

    def _update_state(self, ids=None):
        super()._update_state(ids)
        if not hasattr(self, 'contacts'):
            return
        scan = self.env.scene['down_scan'].data
        support = self.env.scene['down_support'].data
        missed = (scan.distances < 0.).any(-1) | (support.distances < 0.).any(-1)
        # 扫描异常只用于终止；保持本拍 Actor/历史以及终止张量有限。
        self.terrain_samples = scan.hit_pos_w[..., 2].nan_to_num()
        self.support_height = support.hit_pos_w[..., 2].nan_to_num()
        local_height = self.position[:, 2] - self.support_height.mean(-1)
        if ids is None:
            self.ray_failed |= missed
            self.height = local_height
        else:
            self.ray_failed[ids] |= missed[ids]
            self.height[ids] = local_height[ids]

    def observations(self):
        obs, critic = super().observations()
        heights = self.position[:, 2, None] - self.terrain_samples
        critic[:, 46:123] = (heights - self.cfg.normalization.height_center).clamp(-1., 1.) * self.cfg.normalization.height_scale
        return obs, critic

    def wheel_section(self):
        wheels = self.env.sim.data.xpos[:, self.wheel_ids] - self.terrain.env_origins[:, None]
        return wheels[..., 0] - self.edge_from_spawn[:, None], wheels[..., 1]

    def second_edge_x(self, y):
        """中间平台外缘在每个轮心横向位置的 x，坐标原点为第一外沿。"""
        profile = self.cfg.down.profile
        half = profile['width_m'] / 2
        left_x, left_y = profile['apron_taper']['left']
        right_x, right_y = profile['apron_taper']['right']
        depth = self.geometry[self.terrain.terrain_levels, 3, None]
        left = (left_y - y).clamp_min(0.) / (left_y + half)
        right = (y - right_y).clamp_min(0.) / (half - right_y)
        taper = left * (depth - left_x) + right * (depth - right_x)
        return depth - torch.where(self.terrain.terrain_levels[:, None] == len(self.geometry)-1, taper, 0.)

    def final_floor_zone(self, x, y):
        inside = (y.abs() <= self.cfg.down.profile['width_m']/2).all(-1)
        past = (x > self.second_edge_x(y) + .015).all(-1)
        floor = (self.support_height.abs() <= self.cfg.down.final_floor_tolerance_m).all(-1)
        return (self.modes != 0) & inside & past & floor & ~self.ray_failed

    def base_clearance(self):
        # 碰撞凸包最低点与投影下最高台面的保守净空，包含两侧收窄边缘。
        sim = self.env.sim.data
        rotation = sim.geom_xmat[:, self.base_geom].reshape(-1, 3, 3)
        vertices = rotation @ self.base_vertices + sim.geom_xpos[:, self.base_geom, :, None]
        x = vertices[:, 0] - (self.terrain.env_origins[:, 0] + self.edge_from_spawn)[:, None]
        y = vertices[:, 1] - self.terrain.env_origins[:, 1, None]
        low, rise, drop, _ = self.geometry[self.terrain.terrain_levels].unbind(-1)
        profile = self.cfg.down.profile
        left = y.amin(-1)
        right = y.amax(-1)
        in_lane = (left <= profile['width_m']/2) & (right >= -profile['width_m']/2)
        rear, front = x.amin(-1), x.amax(-1)
        # 各平台用纵向投影区间，收口处取底盘横向范围内最靠外的边。
        edge = self.second_edge_x(torch.stack((left, right, left.clamp_min(0.).minimum(right)), -1))
        above_mid = (front >= 0.) & (rear <= edge.amax(-1))
        thickness = (rise > 0.) * profile['lip_thickness_m']
        above_upper = (rear <= 0.) & (front >= -thickness - profile['approach_length_m'])
        upper = low + drop - torch.where(front < -thickness, rise, 0.)
        surface = torch.where(above_upper, upper, torch.where(above_mid, low, 0.))
        return vertices[:, 2].amin(-1) - torch.where(in_lane, surface, 0.)

    def clearance_penalty(self, clearance_m):
        target = self.cfg.down.base_clearance_m
        shortage = ((target - clearance_m) / target).clamp(0., 1.)
        return self.cfg.rewards.scales['down_base_clearance'] * self.dt * shortage.square()

    def window_open(self, x):
        if self.stage1:
            return self.obstacle_started | self.contacts.curb_contact_latched | (x.amax(-1) >= -self.cfg.down.transition_before_edge_m)
        if self.cfg.down_recipe in (V11_RECIPE, V12_RECIPE):
            latched = self.contacts.curb_contact_latched
            return latched if self.reflex is None else latched | self.reflex.active
        return x.amax(-1) >= -self.cfg.down.transition_before_edge_m

    def wheel_lift(self):
        z = self.env.sim.data.xpos[:, self.wheel_ids, 2].amin(-1)
        return z - self.terrain.env_origins[:,2] - self.cfg.down.wheel_radius_m

    def reward(self):
        _, terms = super().reward()
        course = self.cfg.down
        x, y = self.wheel_section()
        down = self.modes != 0
        transient = (down & self.window_open(x)
                     & (x.amin(-1) < course.transition_after_edge_m) & ~self.crossed
                     & (self.crossing_ticks < round(1.5 / self.dt)))
        apron_end = self.geometry[self.terrain.terrain_levels, 3]
        second_edge = (x.amin(-1) < apron_end+.40) & (x.amax(-1) > apron_end-.18)
        transient |= down & self.past_lip & second_edge & ~self.contacts.clean_step
        if self.stage1:
            transient = down & self.window_open(x) & ~self.final_floor_reached
            terms['base_height'] *= torch.where(down, 1., 2.5)
        for name in ('base_height', 'lin_vel_z', 'nominal_state'):
            terms[name] *= torch.where(transient, .12, 1.)
        terms['pitch'] *= torch.where(transient, course.transition_pitch_scale, 1.)
        scales = self.cfg.rewards.scales
        if self.stage1:
            terms['roll'] *= torch.where(transient, course.transition_reward_scale, 1.)
            excess = (self.height - self.commands[:, 2] - course.excessive_height_m).clamp(0., .15) / .15
            terms['down_excessive_height'] = scales['down_excessive_height'] * self.dt * excess.square() * ~transient
            impact = ((self.contacts.base_step_peak-course.contact_threshold_N) / course.base_force_scale_N).clamp(0., 1.)
            terms['down_base_force'] = scales['down_base_force'] * self.dt * impact * down
            if self.cfg.down_recipe == V14_RECIPE:
                above_step = self.contacts.base_step_peak > course.base_force_step_N
                terms['down_base_force_step'] = scales['down_base_force_step'] * self.dt * (above_step & down)
        if self.cfg.down_recipe in (V10_RECIPE, V11_RECIPE, V12_RECIPE):
            before = down & ~self.past_lip & ~self.window_open(x)
            # 接近段按共享底座原项放大，避免高速跳动时又被原限幅截断。
            vertical = terms["lin_vel_z"] * (course.approach_lin_vel_z / scales["lin_vel_z"])
            terms['lin_vel_z'] = torch.where(before, vertical, terms['lin_vel_z'])
            if self.cfg.down_recipe in (V11_RECIPE, V12_RECIPE):
                before = before & self.contacts.approach_grounded
                leg_cost = self.velocity[:, LEGS].square().sum(-1)
                terms['down_approach_leg_vel'] = (leg_cost * scales['down_approach_leg_vel']).clamp_min(-1.) * self.dt * before
                rise = self.geometry[self.terrain.terrain_levels, 1]
                curb = (transient & ~self.past_lip & (x.amin(-1) <= .015) & (rise > 0)
                        & ~self.base_hit & (self.contacts.base_step_peak <= course.contact_threshold_N))
                for name in ('tracking_lin_vel', 'tracking_lin_vel_enhance'):
                    terms[name] *= torch.where(curb, course.curb_tracking_scale, 1.)
                lift = (self.wheel_lift() / (rise + .03)).clamp(0., 1.)
                terms['down_curb_lift'] = scales['down_curb_lift'] * self.dt * lift * curb
            air = before & ~self.contacts.supported.all(-1)
            terms['down_approach_airborne'] = air * (scales['down_approach_airborne'] * self.dt)
        progress = (self.position[:, 0] - self.previous_position[:, 0]) / self.dt
        approach = down & ~self.crossed
        if self.final_floor_handoff:
            past_lip = self.past_lip | (x.amin(-1) > .015)
            approach &= ~past_lip
            low_height = self.geometry[self.terrain.terrain_levels, 0, None]
            mid_platform = ((x <= self.second_edge_x(y)).all(-1)
                            & ((self.support_height - low_height).abs() <= course.final_floor_tolerance_m).all(-1))
            after_lip = (down & past_lip & (x.amin(-1) > .015) & self.contacts.clean_step
                         & (y.abs() <= course.profile['width_m']/2).all(-1)
                         & (~self.bottom_out | self.stage1) & ~self.ray_failed)
            clean_mid = after_lip & mid_platform
            clean_top = clean_mid | (after_lip & self.contacts.floor_step & self.final_floor_zone(x, y))
            error = self.robot.data.root_link_lin_vel_w[:, 0] - self.commands[:, 0]
            # 对同样大小的跟踪误差，速度过慢时把增强惩罚加倍。
            penalty = torch.expm1(-error.square() / self.cfg.rewards.tracking_enhance_sigma)
            penalty = (penalty * scales['tracking_lin_vel_enhance'] * self.dt).clamp(-self.dt, 0.)
            penalty *= torch.where(error < -course.handoff_speed_error_m_s, course.slow_tracking_weight, 1.)
            terms['tracking_lin_vel_enhance'] = torch.where(clean_top, penalty, terms['tracking_lin_vel_enhance'])
            terms['down_mid_progress'] = (scales['down_mid_progress'] * self.dt
                                         * progress.clamp_min(0.).minimum(self.commands[:, 0].clamp_min(0.)) * clean_mid)
            clean_support = clean_top & (error.abs() <= course.handoff_speed_error_m_s)
        else:
            clean_support = (self.crossed & self.contacts.supported.all(-1)
                             & ~self.contacts.side_contact & ~self.contacts.step_contact)
        if self.stage1:
            for name in ('tracking_lin_vel', 'tracking_lin_vel_enhance'):
                terms[name] *= torch.where(transient, course.transition_reward_scale, 1.)
        terms['down_progress'] = scales['down_progress'] * self.dt * progress.clamp(-1., course.approach_progress_cap_m_s) * approach
        terms['down_support'] = scales['down_support'] * self.dt * clean_support
        if self.cfg.down_recipe in (V6_RECIPE, V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE):
            active = down & (self.contacts.entered_drop | self.past_lip)
            if self.cfg.down_recipe in (V7_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE):
                active |= down & (x.amax(-1) >= course.clearance_start_m)
            terms['down_base_clearance'] = self.clearance_penalty(self.base_clearance()) * active
        contact = self.contacts.step_contact
        if self.cfg.down_recipe == V8_RECIPE:
            # 路线 B 只给进入落差后的非轮碰撞扣分，平地保留原规则。
            contact = torch.where(down, self.contacts.downstream_hit, contact)
        terms['down_bottom'] = scales['down_bottom'] * self.dt * contact
        return torch.stack(list(terms.values())).sum(0), terms

    def handoff_conditions(self, velocity, acceleration, course):
        roll = torch.atan2(-self.gravity[:, 1], -self.gravity[:, 2]).abs()
        pitch = self.gravity[:, 0].clamp(-1., 1.).asin().abs()
        return dict(
            upright=torch.maximum(roll, pitch) <= math.radians(course.handoff_angle_deg),
            speed_error=(velocity[:, 0] - self.commands[:, 0]).abs() <= course.handoff_speed_error_m_s,
            lateral_speed=velocity[:, 1].abs() <= course.handoff_lateral_speed_m_s,
            vertical_speed=velocity[:, 2].abs() <= course.handoff_vertical_speed_m_s,
            yaw_rate=self.angular[:, 2].abs() <= course.handoff_yaw_rate_rad_s,
            acceleration=acceleration <= course.handoff_accel_m_s2,
        )

    def advance_handoff(self, clean, conditions, hard, ticks, glitches):
        course = self.cfg.down
        stable = clean & ~hard
        for allowed in conditions.values():
            stable &= allowed
        soft = ~hard & ~stable
        glitches = torch.where(soft, glitches + 1, 0)
        # 软抖动只暂停累计。姿态超限、砸底和终止立即清零。
        clear = hard | (glitches > course.handoff_soft_glitch_ticks)
        ticks = torch.where(clear, 0, ticks + stable.long())
        return stable & (ticks >= math.ceil(course.handoff_s / self.dt)), ticks, glitches

    def update_handoff(self, clean, velocity, acceleration, terminated, *, floor_zone=None, on_final_floor=None):
        conditions = self.handoff_conditions(velocity, acceleration, self.cfg.down)
        hard = terminated | ~conditions['upright']
        hard |= self.contacts.step_contact if self.stage1 else self.bottom_out
        if self.final_floor_handoff:
            v2, self.v2_handoff_ticks, self.v2_handoff_glitch_ticks = self.advance_handoff(
                clean, conditions, hard, self.v2_handoff_ticks, self.v2_handoff_glitch_ticks)
            self.v2_reached |= v2
            clean = on_final_floor
            hard = hard | ~floor_zone
        success, self.handoff_ticks, self.handoff_glitch_ticks = self.advance_handoff(
            clean, conditions, hard, self.handoff_ticks, self.handoff_glitch_ticks)
        return success

    def observe_reflex(self, obs, history, critic=None, *, enabled=None):
        # Expose the temporary command before inference and append the same value to history.
        if self.reflex is not None:
            blend = self.reflex.observe(obs, enabled=enabled)
            height = self.cfg.down.reflex_height_m * self.cfg.normalization.command[2]
            obs[:, 8].lerp_(obs[:, 8].new_full((self.num_envs,), height), blend)
            history[:, -17] = obs[:, 8]
            if critic is not None:
                critic[:, 11] = obs[:, 8]

    def step(self, actions, *, auto_reset=True, resample=True):
        if self.reflex is not None:
            actions = self.reflex.mix(actions)
        self.contacts.base_step_peak.zero_()
        self.contacts.step_contact.zero_()
        self.contacts.step_speed_peak.zero_()
        self.contacts.clean_step.fill_(True)
        self.contacts.downstream_hit.zero_()
        self.contacts.floor_step.fill_(True)
        self.contacts.first_bottom_parts.zero_()
        previous_velocity = self.robot.data.root_link_lin_vel_w.clone()
        obs, critic, reward, done, info, history = super().step(actions, auto_reset=False, resample=False)
        if self.contacts.capacity_overflow.any():
            raise RuntimeError('Down simulation contact/constraint capacity overflow')
        course = self.cfg.down
        x, y = self.wheel_section()
        down = self.modes != 0
        if self.cfg.down_recipe in (V10_RECIPE, V11_RECIPE, V12_RECIPE):
            self.approach_air |= info['terms']['down_approach_airborne'] < 0
        self.crossing_ticks += down & self.window_open(x)
        if self.stage1:
            self.obstacle_started |= down & self.window_open(x)
        in_lane = (y.abs() <= course.profile['width_m']/2).all(-1)
        clear = down & (x.amin(-1) > .015)
        # 本拍先结算 1 ms 首碰，再更新双轮越沿标志，避免同拍撞击漏记。
        if self.cfg.down_recipe in (V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE):
            hit = down & ~self.past_lip & (self.contacts.base_step_peak > course.contact_threshold_N)
            first = hit & ~self.prelip_base_hit
            self.prelip_base_hit |= hit
            info['down_prelip_base_hit'] = self.prelip_base_hit.clone()
            if self.cfg.down_recipe == V7_RECIPE:
                penalty = first * (self.cfg.rewards.scales['down_prelip_base_once'] * self.dt)
                info['terms']['down_prelip_base_once'] = penalty
                reward = reward + penalty
        if self.cfg.down_recipe in (V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE):
            base = down & (self.contacts.base_step_peak > course.contact_threshold_N)
            first_base = base & ~self.base_hit
            self.base_hit |= base
            info['down_base_hit'] = self.base_hit.clone()
        self.past_lip |= clear
        first_bottom = self.contacts.downstream_hit & ~self.bottom_out
        self.bottom_out |= self.contacts.downstream_hit
        # 低台、第二沿后地面都有效。越过低台外沿不会单独结束回合。
        clean = clear & in_lane & self.contacts.clean_step & ~self.ray_failed
        self.landing_ticks = torch.where(clean, self.landing_ticks + 1, 0)
        self.crossed |= self.landing_ticks >= math.ceil(course.landing_s / self.dt)
        lane_exit = down & ~in_lane
        relative = self.position - self.terrain.env_origins
        course_x = relative[:, 0] - torch.where(down, self.edge_from_spawn, 0.) + course.edge_x
        field_out = (course_x <= .55) | (course_x >= course.patch_size[0]-.55)
        flat_out = ~down & (field_out | (relative[:, 1].abs() >= 1.45))
        velocity = self.robot.data.root_link_lin_vel_w
        grace_ticks = round(course.stall_grace_s / self.dt)
        stall_limit = math.ceil(course.stall_timeout_s / self.dt)
        stalling = (down & ~self.past_lip & (self.episode_steps > grace_ticks)
                    & (self.commands[:, 0] >= course.approach_speed_min_m_s)
                    & (velocity[:, 0] < self.commands[:, 0] * course.stall_min_speed_fraction))
        self.stall_ticks = torch.where(stalling, self.stall_ticks + 1, 0)
        approach_stall = (stall_limit > 0) & (self.stall_ticks >= stall_limit)
        # ContactMonitor permits brief scratches before the edge; only sustained
        # contact fails there. Downstream non-wheel contact and prolonged pre-lip
        # approach stalls are immediately terminal so the policy cannot farm survival reward.
        hard_failure = self.ray_failed | self.contacts.failed | lane_exit | (down & field_out) | approach_stall
        if not self.stage1:
            hard_failure |= self.bottom_out
        if self.cfg.down_recipe in (V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE):
            hard_failure |= self.base_hit
            clean &= ~self.base_hit
            # 同拍底盘和杆件同时碰撞只扣一次，沿前底盘接触不混入沿后砸底计数。
            first_bottom = first_base | (first_bottom & ~self.base_hit)
        eligible = ~self.prelip_base_hit if self.cfg.down_recipe == V7_RECIPE else down
        first_clean_clear = clean & eligible & ~self.lip_clear_awarded & ~done & ~hard_failure
        self.lip_clear_awarded |= first_clean_clear
        lip_bonus = first_clean_clear * (self.cfg.rewards.scales['down_lip_clear'] * self.dt)
        if self.stage1:
            clean_multiplier = torch.where(~self.base_hit & ~self.bottom_out, course.clean_bonus_multiplier, 1.)
            if self.cfg.down_recipe in (V14_RECIPE, RECIPE):
                base_peak = torch.maximum(self.contacts.peak[:,0], self.contacts.base_step_peak)
                low_impact = base_peak <= course.low_impact_N
                clean_multiplier = torch.where(low_impact & (clean_multiplier == 1.),
                                               course.low_impact_bonus_multiplier, clean_multiplier)
            lip_bonus *= clean_multiplier
        info['terms']['down_lip_clear'] = lip_bonus
        reward = reward + lip_bonus
        acceleration = ((velocity[:, :2] - previous_velocity[:, :2]) / self.dt).norm(dim=-1)
        if self.final_floor_handoff:
            floor_zone = self.final_floor_zone(x, y)
            on_final_floor = floor_zone & clean & self.contacts.floor_step & (~self.bottom_out | self.stage1)
            self.final_floor_reached |= on_final_floor
            success = self.update_handoff(clean, velocity, acceleration, done | hard_failure,
                                          floor_zone=floor_zone, on_final_floor=on_final_floor)
            success &= ~self.handoff_awarded
            self.handoff_awarded |= success
            scales = self.cfg.rewards.scales
            handoff_bonus = (success & eligible) * (scales['down_handoff_success'] * self.dt)
            if self.stage1:
                handoff_bonus *= clean_multiplier
            else:
                bottom_penalty = first_bottom * (scales['down_bottom_once'] * self.dt)
                info['terms']['down_bottom_once'] = bottom_penalty
                reward = reward + bottom_penalty
            info['terms']['down_handoff_success'] = handoff_bonus
            reward = reward + handoff_bonus
            info.update(down_on_final_floor=on_final_floor, down_v2_reached=self.v2_reached.clone(),
                        down_v2_handoff_ticks=self.v2_handoff_ticks.clone())
        else:
            success = self.update_handoff(clean, velocity, acceleration, done | hard_failure)
        done |= success | hard_failure | flat_out
        info['time_outs'] = (info['time_outs'] | flat_out) & ~hard_failure & ~success & ~(self.fail_ticks > self.cfg.env.fail_ticks)
        reward = reward.masked_fill(self.ray_failed, 0.)
        info['terms'] = {name: value.masked_fill(self.ray_failed, 0.) for name, value in info['terms'].items()}
        if self.cfg.down_recipe in (V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE):
            # 缺测拍屏蔽普通奖励，仍保留真实首撞罚分。
            missed = self.ray_failed & first_base
            reward = torch.where(missed, bottom_penalty, reward)
            info['terms']['down_bottom_once'] = torch.where(missed, bottom_penalty, info['terms']['down_bottom_once'])
        if self.reflex is not None:
            info['down_reflex_fired'] = self.reflex.fired.clone()
            info['down_reflex_active'] = self.reflex.active.clone()
        info.update(down_success=success, down_crossed=self.crossed.clone(),
                    down_bottom_out=self.bottom_out.clone(), down_approach_stall=approach_stall,
                    down_lane_exit=lane_exit, down_field_exit=down & field_out,
                    down_clean_support=clean, down_handoff_ticks=self.handoff_ticks.clone(),
                    terrain_valid=~self.ray_failed)
        if resample:
            flat = ((~down) & (self.episode_steps.remainder(self.cfg.commands.resampling_steps) == 0)).nonzero().flatten()
            self.resample(flat)
            speed = self.commands[:, 0]
            target = speed.clamp(max=course.handoff_target_m_s)
            next_speed = torch.maximum(speed-course.command_deceleration_m_s2*self.dt, target)
            self.commands[:, 0] = torch.where(self.past_lip, next_speed, speed)
        if auto_reset and done.any():
            ids = done.nonzero().flatten()
            scored = (done & down).nonzero().flatten()
            levels = self.terrain.terrain_levels[scored]
            self.attempts.scatter_add_(0, levels, torch.ones_like(levels))
            if self.stage1:
                peak = self.contacts.peak[scored, 0]
                bucket = torch.where(peak<=1., 0, (peak/10.).long().clamp(0,1000)+1)
                linear = levels*self.base_peak_histogram.shape[1]+bucket
                self.base_peak_histogram.view(-1).scatter_add_(0, linear, torch.ones_like(linear))
            if self.cfg.down_recipe in (V10_RECIPE, V11_RECIPE, V12_RECIPE):
                self.approach_air_count.scatter_add_(0, levels, self.approach_air[scored].long())
            self.completions.scatter_add_(0, levels, success[scored].long())
            self.bottom_outs.scatter_add_(0, levels, self.bottom_out[scored].long())
            self.approach_stalls.scatter_add_(0, levels, approach_stall[scored].long())
            if self.final_floor_handoff:
                if self.cfg.down_recipe in (V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE):
                    full = self.final_floor_reached & ~self.bottom_out & ~self.prelip_base_hit & ~self.base_hit
                    self.clean_full_count.scatter_add_(0, levels, full[scored].long())
                    self.prelip_base_count.scatter_add_(0, levels, self.prelip_base_hit[scored].long())
                self.final_floor_arrivals.scatter_add_(0, levels,
                    (self.final_floor_reached & (~self.bottom_out | self.stage1))[scored].long())
                self.v2_completions.scatter_add_(0, levels, self.v2_reached[scored].long())
                parts = self.bottom_parts_ever if self.stage1 else self.contacts.first_bottom_parts
                self.bottom_base.scatter_add_(0, levels, parts[scored, 0].long())
                self.bottom_legs.scatter_add_(0, levels, parts[scored, 1].long())
            if course.curriculum:
                promote = success[scored]
                self.terrain.terrain_levels[scored] = (levels + torch.where(promote, 1, -1)).clamp(0, len(self.geometry)-1)
            self.reset_idx(ids)
            self.env.sim.forward()
            self.env.scene.update(dt=0.)
            self.env.sim.sense()
            self._update_state(ids)
            # 只替换新回合。其他车辆的带噪观测已经写入各自的历史。
            reset_obs, reset_critic = self.observations()
            obs[ids], critic[ids] = reset_obs[ids], reset_critic[ids]
            self.history[ids] = self._history_frame[ids].repeat(1, 5)
            self._history_needs_fill[ids] = False
        if resample:
            command = self.commands * self.commands.new_tensor(self.cfg.normalization.command)
            obs[:, 6:9] = command
            critic[:, 9:12] = command
            self.history[:, -19:-16] = command
        if auto_reset:
            self.observe_reflex(obs, self.history, critic)
        return obs, critic, reward, done, info, self.history
