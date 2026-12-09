"""Flat-ground Jump policy and physical instrumentation for the obstacle replay."""
from dataclasses import replace
import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv, PhysicalAction, make_env_cfg
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import FITTED_G1_SYMMETRIC
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.landing import Landing, install_landing_metrics
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import (BAR_DEPTH, BAR_HALF_WIDTH, BAR_X, EXTEND, FLIGHT_HEIGHT,
                     HEIGHTS, TASK, TUCK, jump_config, without_clean_contact)

CLEAN_CONTACT_BONUSES = ('flight', 'encourage_jump', 'line_z', 'leg_tuck',
                         'takeoff_extend', 'base_height_flight', 'wheel_peak_gain')


def sensor(name, bodies, secondary, *, found_only=False):
    return ContactSensorCfg(name=name, primary=ContactMatch(mode='body', entity='robot', pattern=bodies),
        secondary=ContactMatch(mode='geom', pattern=secondary),
        fields=('found',) if found_only else ('force',), reduce='maxforce' if found_only else 'netforce')


def capture_substep(physics):
    # 取每次物理积分后的接触，避免漏掉一次策略步内短暂碰条或机身触地。
    env = getattr(physics, '_jump_trace_env', None)
    if env is not None:
        sample = env.trace_frame()
        env.substeps.append(sample)
        return sample[:, 20]
    return physics.sim.data.qpos[:, 0] * 0.


def capture_clean_contact(physics):
    env = getattr(physics, '_jump_clean_contact_env', None)
    if env is not None:
        force = physics.scene['jump_ground'].data.force.norm(dim=-1)
        env.clean_contact_hits |= force > env.clean_contact['force_threshold_n']
    return physics.sim.data.qpos[:, 0] * 0.


class RealHandoffAction(PhysicalAction):
    """Limit PD requests first, then simulate only the extra forward plant lag."""

    def __init__(self, cfg, env):
        super().__init__(cfg,env)
        self.handoff = cfg.task_cfg.sim.jump_handoff
        n = self.num_envs
        self.hip_delay = torch.zeros((n,4),dtype=torch.long,device=self.device)
        self.hip_tau = self._torques.new_zeros((n,4))
        self.hip_alpha = torch.ones_like(self.hip_tau)
        self.hip_fifo = self._torques.new_zeros((self.handoff['hip_delay_ms'][1]+1,n,4))
        self.hip_head = 0
        self.applied_hip = torch.zeros_like(self.hip_tau)
        self.adopted_hip_target = self.nominal_positions[:,self._leg_action_ids].clone()
        self.legacy_wheel_overlay = ('wheel_noload' in self.handoff and
                                     cfg.task_cfg.sim.wheel_model != FITTED_G1_SYMMETRIC)
        if self.legacy_wheel_overlay:
            self.wheel_noload = self._torques.new_full((n,2),torch.inf)
            self.disturbances.action_steps.zero_()
            self.disturbances.sensor_steps.zero_()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self,'hip_fifo'):
            return
        ids = self._env_ids if env_ids is None else self._env_ids[env_ids]
        self.hip_fifo[:,ids] = 0.
        self.applied_hip[ids] = 0.
        self.adopted_hip_target[ids] = self.nominal_positions[ids][:,self._leg_action_ids]
        if (self.cfg.reference_randomization and not self.hip_torque_response_enabled
                and getattr(self.cfg.task_cfg, 'dr_scale', 1.) != 0.):
            self.hip_delay[ids] = self.sample_ms('hip_delay_ms',len(ids))
            self.hip_tau[ids] = self.sample_ms('hip_tau_ms',len(ids)).to(self.hip_tau.dtype)
            self.hip_alpha[ids] = -torch.expm1(-1./self.hip_tau[ids])
        if self.cfg.reference_randomization and self.legacy_wheel_overlay:
            self.wheel_noload[ids] = self.wheel_noload.new_empty((len(ids),2)).uniform_(*self.handoff['wheel_noload'])
            late = torch.rand(len(ids),device=self.device)>=self.handoff['immediate_action_fraction']
            self.disturbances.action_steps[ids] = late.long()*self.cfg.pd_decimation
            self.disturbances.sensor_steps[ids] = torch.randint(6,(len(ids),),device=self.device)

    def sample_ms(self, key, count):
        lo,hi = self.handoff[key]
        return torch.randint(lo,hi+1,(count,4),device=self.device)

    def apply_actions(self):
        adopted = self._pd_tick == 0
        super().apply_actions()
        legs,wheels = self._leg_action_ids,self._wheel_action_ids
        if adopted:
            center = self._reference_pos[:,legs]
            self.adopted_hip_target.copy_(
                (self.nominal_positions[:,legs]+self.cfg.leg_position_scale*self._control_actions[:,legs])
                .clamp(center-3.14,center+3.14))
        if self.hip_torque_response_enabled:
            self.applied_hip.copy_(self._motor_response_torque[:,legs])
        else:
            self.hip_head = (self.hip_head+1)%len(self.hip_fifo)
            self.hip_fifo[self.hip_head].copy_(self._torques[:,legs])
            slots = (self.hip_head-self.hip_delay)%len(self.hip_fifo)
            delayed = self.hip_fifo.gather(0,slots.unsqueeze(0)).squeeze(0)
            self.applied_hip.add_(self.hip_alpha*(delayed-self.applied_hip))
            self._motor_response_torque[:,legs] = self.applied_hip
            self._entity.set_joint_effort_target(self.applied_hip, joint_ids=self._physical_joint_ids[legs])
        if self.legacy_wheel_overlay:
            velocity = self._env.sim.data.qvel[:,self._motor_v_adr[wheels]]
            wheel_torque = self._torques[:,wheels]
            fraction = ((1.-velocity.abs()/self.wheel_noload)/.15).clamp(0.,1.)
            effort = wheel_torque*torch.where(wheel_torque*velocity>0.,fraction,1.)
            self._motor_response_torque[:,wheels] = effort
            self._entity.set_joint_effort_target(effort, joint_ids=self._physical_joint_ids[wheels])


class JumpEnv(FudanEnv):
    task_name = TASK

    def __init__(self, num_envs=20, seed=1, device='cuda:0', randomized=True,
                 cfg=None, bar_height=None, record_flat=False, **kwargs):
        cfg = jump_config() if cfg is None else cfg
        if not randomized or getattr(cfg, 'dr_scale', 1.) == 0.:
            cfg = without_clean_contact(cfg)
        self.clean_contact = getattr(cfg.rewards, 'clean_contact', None)
        physical = make_env_cfg(play=not randomized, task_cfg=cfg)
        self.real_handoff = getattr(cfg.sim,'jump_handoff',None)
        if self.real_handoff is not None:
            physical.actions['pd'] = replace(physical.actions['pd'],class_type=RealHandoffAction)
        physical.scene.num_envs, physical.seed = num_envs, seed
        sensors = [sensor('jump_wheel', '^(lfwheel|rfwheel)$', 'terrain'),
                   sensor('jump_ground', '^(base_link|[lr]f(0|1|00|01|02|03))$', 'terrain')]
        if bar_height is not None:
            if bar_height not in HEIGHTS:
                raise ValueError('Unsupported bar height')
            def add_bar(spec):
                spec.body('terrain').add_geom(name='jump_bar', type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(BAR_DEPTH/2, BAR_HALF_WIDTH, bar_height/2),
                    pos=(BAR_X + BAR_DEPTH/2, 0., bar_height/2), rgba=(.9,.32,.08,1.))
            physical.scene.spec_fn = add_bar
            sensors.append(sensor('jump_bar_touch', '.*', 'jump_bar', found_only=True))
        self.has_bar = bar_height is not None
        if self.has_bar or record_flat:
            physical.scene.env_spacing = 0.
            physical.scene.terrain.env_spacing = 0.
            physical.metrics['jump_trace'] = MetricsTermCfg(func=capture_substep, per_substep=True, reduce='last')
        landing_cfg = getattr(cfg.rewards,'landing',None)
        if landing_cfg:
            install_landing_metrics(physical)
        if self.clean_contact is not None:
            physical.metrics['jump_clean_contacts'] = MetricsTermCfg(
                func=capture_clean_contact, per_substep=True, reduce='last')
        physical.scene.sensors = tuple(sensors)
        physics = ManagerBasedRlEnv(physical, device=device)
        try:
            super().__init__(num_envs, seed, device, randomized, physics_env=physics, cfg=cfg, **kwargs)
            self.wheel_meshes = [self._collision_mesh(body) for body in ('lfwheel','rfwheel')]
            if self.real_handoff is not None:
                self.speed_limit = cfg.commands.velocity_max
                self.command_bucket = torch.zeros(num_envs,dtype=torch.long,device=device)
                sim = self.env.sim
                self.wheel_dofs = self.action._motor_v_adr[self.action._wheel_action_ids]
                if self.action.legacy_wheel_overlay:
                    sim.expand_model_fields(('dof_armature',))
                    self.nominal_wheel_armature = sim.model.dof_armature[:,self.wheel_dofs].clone()
                    self.wheel_armature_scale = torch.ones_like(self.nominal_wheel_armature)
                    if randomized:
                        scale = self.wheel_armature_scale.new_empty((num_envs,1)).uniform_(*self.real_handoff['wheel_armature'])
                        side = self.wheel_armature_scale.new_empty((num_envs,2)).uniform_(*self.real_handoff['wheel_asymmetry'])
                        self.set_wheel_armature(scale*side)
        except BaseException:
            physics.close()
            raise
        self.last_contact = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
        self.air_integral = self.height.new_zeros(num_envs)
        self.grounded = self.height.new_zeros(num_envs, dtype=torch.bool)
        self.in_jump = self.grounded.clone()
        self.landing_ticks = self.episode_steps.clone()
        self.flight_ticks = self.episode_steps.clone()
        self.peak_clearance = self.height.new_zeros(num_envs)
        self.totals = self.height.new_zeros(5, dtype=torch.float64)
        self.landing = Landing(self,landing_cfg) if landing_cfg else None
        self.train_peak = 'wheel_peak_gain' in cfg.rewards.scales
        if self.train_peak:
            self.highest_landed_peak = self.height.new_zeros(())
        if self.clean_contact is not None:
            self.clean_contact_hits = torch.zeros_like(self.ground_contacts()[1], dtype=torch.bool)
            self.clean_contact_chassis = self._collision_mesh('base_link')
            physics._jump_clean_contact_env = self
        self.substeps = []
        if self.has_bar or record_flat:
            physics._jump_trace_env = self

    def set_wheel_armature(self, scale):
        self.wheel_armature_scale.copy_(scale)
        self.env.sim.model.dof_armature[:,self.wheel_dofs] = self.nominal_wheel_armature*self.wheel_armature_scale
        self.env.sim.recompute_constants(RecomputeLevel.set_const)

    def resample(self, ids):
        if self.real_handoff is None:
            return super().resample(ids)
        cuts = self.commands.new_tensor(self.cfg.commands.handoff_buckets).cumsum(0)[:-1]
        bucket = torch.bucketize(torch.rand(len(ids),device=self.device),cuts)
        self.command_bucket[ids] = bucket
        values = self.commands.new_empty((len(ids),3))
        cruise = self.cfg.commands.velocity_initial
        values[:,0].uniform_(-cruise,cruise)
        values[:,1].uniform_(*self.cfg.commands.yaw_range)
        values[:,2].uniform_(*self.cfg.commands.height_range)
        values[bucket==0] = self.commands.new_tensor([0.,0.,.22])
        low = bucket==1
        values[low,:2] = self.commands.new_empty((len(ids),2)).uniform_(-.35,.35)[low]
        fast = bucket==3
        values[fast,0] = self.commands.new_empty((len(ids),)).uniform_(cruise,self.speed_limit)[fast]
        self.commands[ids] = values

    def _collision_mesh(self, body):
        model = self.env.sim.mj_model
        bid = model.body('robot/' + body).id
        (gid,) = np.flatnonzero((model.geom_bodyid == bid) &
                                ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
        mid = model.geom_dataid[gid]
        start = model.mesh_vertadr[mid]
        pts = model.mesh_vert[start:start + model.mesh_vertnum[mid]]
        # 垂直投影最低点必在凸包上。
        verts = torch.tensor(pts[ConvexHull(pts).vertices].copy(),device=self.device).T.contiguous()
        return gid,verts

    def mesh_bottom(self, mesh):
        gid,verts = mesh
        sim = self.env.sim.data
        rotation_z = sim.geom_xmat[:,gid].reshape(-1,3,3)[:,2]
        return sim.geom_xpos[:,gid,2] + (rotation_z @ verts).amin(-1)

    def wheel_bottom(self):
        return torch.stack([self.mesh_bottom(mesh) for mesh in self.wheel_meshes],-1)

    def ground_contacts(self):
        wheels = self.env.scene['jump_wheel'].data.force[:, :, 2].abs() > 1.
        other = self.env.scene['jump_ground'].data.force.norm(dim=-1)
        return wheels, other

    def local_legs(self):
        delta = self.env.sim.data.xpos[:,self.wheel_ids]-self.env.sim.data.xanchor[:,self.hip_ids]
        quat = self.robot.data.root_link_quat_w[:,None].expand(-1,2,-1)
        return quat_apply_inverse(quat.reshape(-1,4),delta.reshape(-1,3)).reshape(-1,2,3)

    def handoff_state(self):
        min_leg = self.local_legs()[:,:,(0,2)].norm(dim=-1).amin(1)
        pitch = self.gravity[:,0].clamp(-1.,1.).asin()
        roll = torch.atan2(-self.gravity[:,1],-self.gravity[:,2])
        return torch.stack((min_leg,pitch,self.angular[:,1],roll),dim=1)

    def trace_frame(self):
        wheels, other = self.ground_contacts()
        sim = self.env.sim.data
        bar_touch = ((self.env.scene['jump_bar_touch'].data.found > 0).any(1, keepdim=True)
                     if self.has_bar else torch.zeros_like(wheels[:, :1]))
        return torch.cat((sim.xpos[:, self.wheel_ids].flatten(1), self.wheel_bottom(),
            wheels.float(), other.amax(-1, keepdim=True), self.robot.data.projected_gravity_b,
            self.robot.data.root_link_pos_w, self.robot.data.root_link_lin_vel_w,
            bar_touch,
            self.robot.data.root_link_lin_vel_b[:, :1], self.robot.data.root_link_ang_vel_b[:, 2:3]), 1)

    def reset_idx(self, ids):
        super().reset_idx(ids)
        for item in (self.last_contact, self.air_integral, self.grounded, self.in_jump,
                     self.landing_ticks, self.flight_ticks, self.peak_clearance):
            item[ids] = 0
        if self.landing is not None:
            self.landing.reset(ids)
        if self.clean_contact is not None:
            self.clean_contact_hits[ids] = False

    def track_jumps(self, contact, flight, vz, other, bottom):
        # 先双轮承重，再向上脱离地面；出生下落不能产生起跳事件。
        clean = (other.amax(-1) <= .1) & (self.gravity[:, 2] < -.9)
        takeoff = self.grounded & flight & (vz > 0) & clean & ~self.in_jump
        self.grounded = torch.where(flight | ~clean, False, self.grounded | contact.all(-1))
        self.in_jump |= takeoff
        self.flight_ticks += (self.in_jump & flight).long()
        clearance = bottom.amin(-1) - self.env.scene.env_origins[:, 2]
        self.peak_clearance = torch.where(self.in_jump & flight,
            torch.maximum(self.peak_clearance, clearance), self.peak_clearance)
        landed = self.in_jump & ~flight
        if self.train_peak:
            best = torch.where(landed & clean, self.peak_clearance, 0.).amax()
            torch.maximum(self.highest_landed_peak, best, out=self.highest_landed_peak)
        self.totals += torch.stack((takeoff.sum(), landed.sum(),
            (self.flight_ticks * self.dt * landed).sum(), (self.peak_clearance * landed).sum(),
            ((self.landing_ticks == 99) & contact.all(-1) & clean).sum()))
        self.landing_ticks = torch.where(landed & clean, 1,
            torch.where((self.landing_ticks > 0) & contact.all(-1) & clean, self.landing_ticks+1, 0))
        self.in_jump &= flight & clean
        self.flight_ticks *= self.in_jump
        self.peak_clearance *= self.in_jump

    def apply_clean_contact(self, raw, other, supported):
        cfg = self.clean_contact
        hits = self.clean_contact_hits | (other > cfg['force_threshold_n'])
        self.clean_contact_hits.zero_()
        dirty = hits.any(-1)
        raw['collision'] = hits.sum(-1).clamp_max(cfg['max_penalized_bodies'])
        for name in raw:
            if (name in CLEAN_CONTACT_BONUSES or name.startswith('landing_')) and self.cfg.rewards.scales.get(name, 0.) > 0.:
                raw[name] = torch.where(dirty, raw[name].clamp_max(0.), raw[name])
        # 只在支撑或擦地时拉开底盘间隙，保留空中的正常收腿。
        clearance = self.mesh_bottom(self.clean_contact_chassis) - self.env.scene.env_origins[:, 2]
        target = cfg['clearance_m']
        shortage = ((target - clearance) / target).clamp(0., 1.)
        raw['nonwheel_clearance'] = shortage.square() * (supported.any(-1) | dirty)

    def reward(self):
        contact, other = self.ground_contacts()
        supported = contact | self.last_contact
        self.last_contact.copy_(contact)
        flight = ~supported.any(-1)
        vz = self.robot.data.root_link_lin_vel_w[:, 2]
        local = self.local_legs()
        length = local[:, :, (0, 2)].norm(dim=-1)
        theta = torch.atan2(local[:, :, 0], -local[:, :, 2])
        vx_err = (self.linear[:, 0] - self.commands[:, 0]).square()
        yaw_err = (self.angular[:, 2] - self.commands[:, 1]).square()
        # 按上游实际乘法顺序：积分在腾空拍清零，并非普通的腾空计时器。
        first_contact = (self.air_integral > 0) & ~flight
        self.air_integral += self.dt * self.height.clamp(0., .50)
        encourage = .15 * ((self.air_integral - 5e-5) * first_contact + vz.clamp_min(0.))
        self.air_integral *= ~flight
        bottom = self.wheel_bottom()
        previous_peak = self.peak_clearance
        self.track_jumps(contact, flight, vz, other, bottom)
        raw = dict(tracking_lin_vel=2 * torch.exp(-vx_err/.25),
            tracking_lin_vel_enhance=2 * (torch.exp(-vx_err/2.5)-1),
            tracking_ang_vel=torch.exp(-yaw_err/.25), flight=flight.float(),
            encourage_jump=encourage, line_z=vz.clamp_min(0.) * flight,
            leg_tuck=torch.exp(-4*(length-TUCK).abs().sum(-1)) * flight,
            takeoff_extend=torch.exp(-4*(length-EXTEND).abs().sum(-1)) * (~flight & (vz > .15)),
            base_height_flight=torch.exp(-6*(self.height-FLIGHT_HEIGHT).abs()) * flight,
            nominal_state=(theta[:, 0]-theta[:, 1]).square()+10*(length[:, 0]-length[:, 1]).square(),
            pen_theta_no0=theta.square().sum(-1), orientation=self.gravity[:, :2].square().sum(-1),
            ang_vel_xy=self.angular[:, :2].square().sum(-1), torques=self.action.torques.square().sum(-1),
            collision=(other > .1).sum(-1),
            action_rate=(self.action.raw_action-self.previous[:, :, 0]).square().sum(-1))
        if self.landing is not None:
            if self.train_peak:
                # 检查策略拍内的每次物理接触，短时触地和反弹都不计高度进步。
                clean_flight = self.in_jump & ~self.landing.wheel_this_step.any(-1)
                clean_flight &= self.landing.body_this_step <= 1.
                peak_gain = (self.peak_clearance.square() - previous_peak.square()).clamp_min(0.)
            if self.real_handoff is not None:
                airborne = self.in_jump & ~self.landing.wheel_this_step.any(-1) & (self.landing.body_this_step<=.1)
                airborne &= self.landing.buffer==0
                limit = (self.commands[:,0].abs()/self.real_handoff['wheel_radius_m']+8.).clamp(45.,60.)
                wheel = self.env.sim.data.qvel[:,self.wheel_dofs].abs()
                excess = (wheel-limit[:,None]).clamp_min(0.)/25.
                raw['air_wheel_excess'] = excess.square().mean(-1).clamp_max(1.)*airborne
            landing,descending,buffering = self.landing.rewards(contact,vz,length,bottom)
            raw.update(landing)
            raw['leg_tuck'] *= ~descending & ~buffering
            for name in ('flight','base_height_flight','line_z','encourage_jump','takeoff_extend'):
                raw[name] *= ~buffering
            if self.train_peak:
                raw['wheel_peak_gain'] = peak_gain * (clean_flight & ~buffering)
        if self.clean_contact is not None:
            self.apply_clean_contact(raw, other, supported)
        terms = {name: (raw[name]*scale).clamp(-2.5, 2.5)*self.dt
                 for name, scale in self.cfg.rewards.scales.items()}
        if self.clean_contact is not None:
            # 触地数量已限幅，保留独立的 -9 权重，避免旧裁剪抵消增罚。
            terms['collision'] = raw['collision'] * self.cfg.rewards.scales['collision'] * self.dt
        return torch.stack(tuple(terms.values())).sum(0), terms
