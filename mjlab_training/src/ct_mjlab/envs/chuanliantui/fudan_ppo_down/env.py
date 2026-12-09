"""保留实体控制和训练历史，单独处理下台地形、落地判定和课程。"""
import math

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RayCastSensorCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from ..fudan_ppo_step.contacts import ContactMonitor, sample_contacts
from ..fudan_ppo_step.terrain import ElevatedGrid
from ..fudan_ppo_walk.fudan_ppo_walk import FudanEnv, make_env_cfg, randomize
from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT

from .config import FudanDownCfg, TASK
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
        self.down = env
        self.clean_step = torch.ones_like(self.step_contact)
        self.downstream_hit = torch.zeros_like(self.step_contact)
        self.entered_drop = torch.zeros_like(self.step_contact)

    def reset(self, ids):
        super().reset(ids)
        self.entered_drop[ids] = False

    def update(self):
        force = super().update()
        x, _ = self.down.wheel_section()
        self.entered_drop |= (self.down.modes != 0) & (x.amax(-1) > 0.)
        hot = force > self.cfg.contact_threshold_N
        self.downstream_hit |= self.entered_drop & hot
        self.clean_step &= self.supported.all(-1) & ~self.side_contact & ~hot
        return force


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
        if not cfg.down.curriculum:
            # Largest-remainder rounding keeps the requested overall proportions.
            quotas = [num_envs*.2, *(num_envs*.8*w for w in cfg.down.fixed_level_weights)]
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
        self.approach_stalls = torch.zeros_like(self.attempts)
        self.edge_from_spawn = torch.zeros(num_envs, device=device)
        self.crossed = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.past_lip = torch.zeros_like(self.crossed)
        self.lip_clear_awarded = torch.zeros_like(self.crossed)
        self.bottom_out = torch.zeros_like(self.crossed)
        self.ray_failed = torch.zeros_like(self.crossed)
        self.landing_ticks = torch.zeros_like(ids)
        self.handoff_ticks = torch.zeros_like(ids)
        self.handoff_glitch_ticks = torch.zeros_like(ids)
        self.crossing_ticks = torch.zeros_like(ids)
        self.stall_ticks = torch.zeros_like(ids)
        self._set_origins(ids)
        self.contacts = DownContactMonitor(self)
        physics._step_contacts = self.contacts
        self.command_sampling.update(version='fudan-down-center-handoff-commands-v2',
            terrain_env_fraction=[.2, .4, .4], fixed_level_weights=list(cfg.down.fixed_level_weights),
            approach_speed_m_s=[cfg.down.approach_speed_min_m_s, cfg.commands.velocity_max],
            handoff_speed_m_s=cfg.down.handoff_target_m_s)

    @property
    def modes(self):
        return self.terrain.terrain_types

    def _set_origins(self, ids):
        levels = self.terrain.terrain_levels[ids]
        types = self.modes[ids]
        self.terrain.env_origins[ids] = self.terrain.terrain_origins[levels, types]
        thickness = (self.geometry[levels, 1] > 0) * self.cfg.down.profile['lip_thickness_m']
        self.edge_from_spawn[ids] = torch.where(types == 1,
            thickness + self.cfg.down.profile['approach_length_m'] - .22, thickness + .64)

    def resample(self, ids):
        flat = ids[self.modes[ids] == 0]
        super().resample(flat)
        down = ids[self.modes[ids] != 0]
        self.commands[down, 0] = torch.empty(len(down), device=self.device).uniform_(
            self.cfg.down.approach_speed_min_m_s, self.cfg.commands.velocity_max)
        self.commands[down, 1] = 0.
        self.commands[down, 2] = torch.empty(len(down), device=self.device).uniform_(.24, .35)

    def reset_idx(self, ids):
        if not len(ids):
            return
        self._set_origins(ids)
        self.contacts.reset(ids)
        self.crossed[ids] = False
        self.past_lip[ids] = False
        self.lip_clear_awarded[ids] = False
        self.bottom_out[ids] = False
        self.ray_failed[ids] = False
        self.landing_ticks[ids] = 0
        self.handoff_ticks[ids] = 0
        self.handoff_glitch_ticks[ids] = 0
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

    def reward(self):
        _, terms = super().reward()
        course = self.cfg.down
        x, _ = self.wheel_section()
        down = self.modes != 0
        transient = (down & (x.amax(-1) >= -course.transition_before_edge_m)
                     & (x.amin(-1) < course.transition_after_edge_m) & ~self.crossed
                     & (self.crossing_ticks < round(1.5 / self.dt)))
        apron_end = self.geometry[self.terrain.terrain_levels, 3]
        second_edge = (x.amin(-1) < apron_end+.40) & (x.amax(-1) > apron_end-.18)
        transient |= down & self.past_lip & second_edge & ~self.contacts.clean_step
        for name in ('base_height', 'lin_vel_z', 'nominal_state'):
            terms[name] *= torch.where(transient, .12, 1.)
        terms['pitch'] *= torch.where(transient, course.transition_pitch_scale, 1.)
        scales = self.cfg.rewards.scales
        progress = (self.position[:, 0] - self.previous_position[:, 0]) / self.dt
        terms['down_progress'] = scales['down_progress'] * self.dt * progress.clamp(-1., course.approach_progress_cap_m_s) * (down & ~self.crossed)
        clean_support = self.contacts.supported.all(-1) & ~self.contacts.side_contact & ~self.contacts.step_contact
        terms['down_support'] = scales['down_support'] * self.dt * (self.crossed & clean_support)
        terms['down_bottom'] = scales['down_bottom'] * self.dt * self.contacts.step_contact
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

    def update_handoff(self, clean, velocity, acceleration, terminated):
        course = self.cfg.down
        conditions = self.handoff_conditions(velocity, acceleration, course)
        hard = terminated | ~conditions.pop('upright') | self.bottom_out
        stable = clean & ~hard
        for allowed in conditions.values():
            stable &= allowed
        soft = ~hard & ~stable
        self.handoff_glitch_ticks = torch.where(soft, self.handoff_glitch_ticks + 1, 0)
        # 软抖动只暂停累计。姿态超限、砸底和终止立即清零。
        clear = hard | (self.handoff_glitch_ticks > course.handoff_soft_glitch_ticks)
        self.handoff_ticks = torch.where(clear, 0, self.handoff_ticks + stable.long())
        return stable & (self.handoff_ticks >= math.ceil(course.handoff_s / self.dt))

    def step(self, actions, *, auto_reset=True, resample=True):
        self.contacts.step_contact.zero_()
        self.contacts.step_speed_peak.zero_()
        self.contacts.clean_step.fill_(True)
        self.contacts.downstream_hit.zero_()
        previous_velocity = self.robot.data.root_link_lin_vel_w.clone()
        obs, critic, reward, done, info, history = super().step(actions, auto_reset=False, resample=False)
        if self.contacts.capacity_overflow.any():
            raise RuntimeError('Down simulation contact/constraint capacity overflow')
        course = self.cfg.down
        x, y = self.wheel_section()
        down = self.modes != 0
        self.crossing_ticks += down & (x.amax(-1) >= -course.transition_before_edge_m)
        in_lane = (y.abs() <= course.profile['width_m']/2).all(-1)
        clear = down & (x.amin(-1) > .015)
        self.past_lip |= clear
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
        hard_failure = self.ray_failed | self.contacts.failed | self.bottom_out | lane_exit | (down & field_out) | approach_stall
        first_clean_clear = clean & ~self.lip_clear_awarded & ~done & ~hard_failure
        self.lip_clear_awarded |= first_clean_clear
        lip_bonus = first_clean_clear * (self.cfg.rewards.scales['down_lip_clear'] * self.dt)
        info['terms']['down_lip_clear'] = lip_bonus
        reward = reward + lip_bonus
        acceleration = ((velocity[:, :2] - previous_velocity[:, :2]) / self.dt).norm(dim=-1)
        success = self.update_handoff(clean, velocity, acceleration, done | hard_failure)
        done |= success | hard_failure | flat_out
        info['time_outs'] = (info['time_outs'] | flat_out) & ~hard_failure & ~success & ~(self.fail_ticks > self.cfg.env.fail_ticks)
        reward = reward.masked_fill(self.ray_failed, 0.)
        info['terms'] = {name: value.masked_fill(self.ray_failed, 0.) for name, value in info['terms'].items()}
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
            self.completions.scatter_add_(0, levels, success[scored].long())
            self.bottom_outs.scatter_add_(0, levels, self.bottom_out[scored].long())
            self.approach_stalls.scatter_add_(0, levels, approach_stall[scored].long())
            if course.curriculum:
                promote = success[scored]
                self.terrain.terrain_levels[scored] = (levels + torch.where(promote, 1, -1)).clamp(0, len(self.geometry)-1)
            self.reset_idx(ids)
            self.env.sim.forward()
            self.env.scene.update(dt=0.)
            self.env.sim.sense()
            self._update_state(ids)
            obs, critic = self.observations()
            self.history[ids] = self._history_frame[ids].repeat(1, 5)
            self._history_needs_fill[ids] = False
        if resample:
            command = self.commands * self.commands.new_tensor(self.cfg.normalization.command)
            obs[:, 6:9] = command
            critic[:, 9:12] = command
            self.history[:, -19:-16] = command
        return obs, critic, reward, done, info, self.history
