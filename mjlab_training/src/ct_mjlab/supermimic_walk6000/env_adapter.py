import hashlib
import json
from dataclasses import replace

import torch

from ct_mjlab.envs.chuanliantui.model import MODEL_XML
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import (
    low_height_wheel_dr, parking_hip_hold, pitch_step3, roll_antishake, wheel_physics)
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import command_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import DisturbanceConfig, from_task_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    FudanWalkCfg, configure_dr_scale, dr_record, timing_record, section_dict)
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record
from ct_mjlab.supermimic.motion import physical47_from_full64
from ct_mjlab.supermimic.networks import ACTION_CLIP
from ct_mjlab.utils.reward_yaml import load_reward_section
from .support import MIN_HEIGHT, TILT_COS, WheelSupport, ground_failure, stability_terms
from .world_model import HIP_DELAY, WHEEL_LIMIT

XML_SHA = 'ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11'
WHEELS = [2, 5]


def walk_config(metadata, low_cmd=False):
    # 旧 SuperMimic 的物理由存档自带的时序选择，不继承新 PPO 的默认值。
    cfg = FudanWalkCfg(hip_spring_dr=True, direct_can=False)
    configure_dr_scale(cfg, 1.)
    cfg.domain_rand.ground_friction_range = [.4, 1.2]
    roll_antishake.configure(cfg, True)
    low_height_wheel_dr.configure(cfg, True)
    pitch_step3.configure(cfg, True)
    parking_hip_hold.configure(cfg, True)
    if (hashlib.sha256(MODEL_XML.read_bytes()).hexdigest() != XML_SHA
            or cfg.sim.wheel_model != wheel_physics.FITTED_G1_SYMMETRIC or cfg.terrain.mode != 'plane'):
        raise ValueError('Walk XML, terrain or wheel model mismatch')
    if metadata is None:
        roll_antishake.configure(cfg, False)
        parking_hip_hold.configure(cfg, False)
        domain = cfg.domain_rand
        for name in ('added_mass_range', 'mass_scale_range', 'kp_range', 'kd_range', 'motor_strength_range',
                     'nominal_offset_range', 'com_range', 'ground_friction_range', 'hip_friction_range',
                     'wheel_friction_range', 'restitution_range', 'spring_force_bias_range',
                     'spring_force_bias_diff_range'):
            setattr(domain, name, [sum(getattr(domain, name)) / 2] * 2)
        for name in ('hip_torque_delay_ms', 'hip_torque_tau_ms'):
            setattr(domain, name, [[sum(pair) / 2] * 2 for pair in getattr(domain, name)])
        domain.delay_ms_range = [10., 10.]
        domain.sensor_delay_ms_range = [0., 0.]
        cfg.normalization.noise_scales = [0.] * 25
        if low_cmd:
            cfg.commands.velocity_initial = .5
            cfg.commands.velocity_max = .5
            cfg.commands.yaw_range = [-.5, .5]
            cfg.commands.stop_speed_range = [.1, .5]
            cfg.commands.reversal_env_ratio = 0.
        return cfg
    for key, value in dict(dr=dr_record(cfg), control=section_dict(cfg.control),
                           control_timing=timing_record(cfg), command_sampling=command_config(cfg),
                           disturbances=from_task_config(cfg).record(), wheel_response=response_record(cfg),
                           physical_wheel_model=wheel_physics.record(cfg.sim.wheel_model)).items():
        if json.loads(json.dumps(value)) != json.loads(json.dumps(metadata[key])):
            raise ValueError(f'Walk 6000 mismatch: {key}: {value} vs {metadata[key]}')
    return cfg


class Adapter(FudanEnv):
    terminal = None
    support = None

    def physics_cfg_factory(self, **kwargs):
        cfg = FudanEnv.physics_cfg_factory(**kwargs)
        if self.clean:
            # 保留本次 10 个物理子步的轮载与非轮接触，不改变共享环境的传感器。
            cfg.scene.sensors = tuple(replace(s, history_length=10)
                                      if s.name in ('wheel_contact', 'undesired_contact') else s
                                      for s in cfg.scene.sensors)
            if self.low_cmd:
                # 与 wheelbipe 的 make_world 一致，减小远离原点时的接触数值误差。
                cfg.scene.env_spacing = 2.
        return cfg

    def __init__(self, collector, num_envs, seed, device, mode='full', low_cmd=False, *, evaluation_plant=None):
        self.clean = mode == 'clean'
        self.low_cmd = self.clean and low_cmd
        cfg = walk_config(None if self.clean else collector.metadata, low_cmd=self.low_cmd)
        if evaluation_plant is not None:
            if not self.clean:
                raise ValueError('Fixed playback requires clean mode')
            cfg.evaluation_plant = evaluation_plant
            cfg.env.reset_velocity_range = [0., 0.]
        disturbances = None
        if self.clean and evaluation_plant is None:
            disturbances = DisturbanceConfig(action_delay=True, action_delay_ms=(10., 10.))
        elif mode not in ('clean', 'full'):
            disturbances = DisturbanceConfig(action_delay=mode == 'probe', action_delay_ms=(0., 20.))
        # 仍走训练物理入口，play 模式会移除实车配重与弹簧。
        super().__init__(num_envs, seed, device, randomized=mode in ('full', 'clean'), cfg=cfg, disturbances=disturbances)
        self.collector = collector
        self.speed_limit = cfg.commands.velocity_max if self.clean else collector.metadata['speed_limit']
        model = self.env.sim.mj_model
        if (model.nq, model.nv) != (25, 24) or self.action._motor_q_adr[WHEELS].tolist() != [9, 14]:
            raise ValueError('Unexpected Walk motion layout')
        self.ground = model.geom('terrain').id
        self.geoms = [next(index for index in range(model.ngeom) if model.geom_bodyid[index] == body
                           and (model.geom_contype[index] or model.geom_conaffinity[index]))
                      for body in self.wheel_ids.tolist()]
        self.action_history = torch.zeros(num_envs, 18, device=device)
        self.obs, _, self.frames = self.reset()
        self.layout = {key: value.reshape(num_envs, -1).shape[1] for key, value in self.fields().items()}
        offset = sum(list(self.layout.values())[:list(self.layout).index('solref')])
        if offset != 67 or sum(self.layout.values()) != 82:
            raise ValueError(f'Unexpected contact or parameter layout: {self.layout}')
        if (not torch.equal(self.params()[:, HIP_DELAY], self.fields()['hip_delay_ms'])
                or cfg.control.max_wheel_velocity / cfg.control.wheel_velocity_scale != WHEEL_LIMIT):
            raise ValueError('Walk hip delay or wheel limit mismatch')

    def enable_support(self, height_start=False):
        if not self.clean or self.env.physics_dt != .001 or self.dt != .01 or self.cfg.control.pd_decimation != 5:
            raise ValueError('Support training requires the clean 1/5/10 ms environment')
        self.support_cfg = load_reward_section('supermimic_walk6000', 'support')
        if self.low_cmd:
            self.stability_cfg = load_reward_section('supermimic_walk6000', 'stability')
            self.cfg.rewards.scales['dof_vel'] = self.stability_cfg['leg_velocity']
        if height_start and (not self.low_cmd or self.cfg.normalization.command != [2., .25, 5.]):
            raise ValueError('Height control requires the calibrated clean low-speed observations')
        if not hasattr(self, '_base_height_sigma'):
            self._base_height_sigma = self.cfg.rewards.height_sigma
        self.height_start_cfg = load_reward_section('supermimic_walk6000', 'height_start') if height_start else None
        self.cfg.rewards.height_sigma = (self.height_start_cfg['height_sigma'] if height_start
                                         else self._base_height_sigma)
        self.support = WheelSupport(self.num_envs, self.device)
        self.base_index = self.env.scene['undesired_contact'].primary_names.index('base_link')
        self.weight = self.env.sim.model.body_mass.sum(-1).expand(self.num_envs) * 9.81

    def reward(self):
        total, terms = super().reward()
        if self.support is not None:
            # history 第 0 项为最新子步，竖直向上的轮载在传感器中为负。
            force = self.env.scene['wheel_contact'].data.force_history
            ratios = -force[..., 2].sum(1).flip(1) / self.weight[:, None]
            loss, sustained = self.support.update(ratios)
            contact = self.env.scene['undesired_contact'].data.force_history
            self.grounded = ground_failure(contact, self.weight, self.base_index)
            self.unloaded = self.grounded | sustained
            self.failed = self.unloaded | (self.height < MIN_HEIGHT) | (-self.gravity[:, 2] < TILT_COS)
            terms['support_loss'] = self.dt * self.support_cfg['loss_scale'] * loss
            terms['termination'] = self.dt * self.support_cfg['termination_scale'] * self.failed
            total = total + terms['support_loss'] + terms['termination']
            if self.low_cmd:
                extra = stability_terms(self.stability_cfg, self.commands, self.height,
                                        self.env.sim.data.qvel[:, :2], ratios.mean(1) - 1., self.dt)
                terms.update(extra)
                total = total + sum(extra.values())
        return total, terms

    def step(self, actions, *, auto_reset=True, resample=True):
        if self.support is None:
            return super().step(actions, auto_reset=auto_reset, resample=resample)
        obs, critic, reward, done, extras, frames = super().step(
            actions.clamp(-ACTION_CLIP, ACTION_CLIP), auto_reset=auto_reset, resample=resample)
        lost = self.failed & ~done
        if auto_reset and lost.any():
            # 原 step 已处理翻倒和超时。额外失载只复位命中的世界，并填入复位后的五帧。
            ids = lost.nonzero().flatten()
            self.reset_idx(ids)
            obs, critic = self.observations()
            frames[ids] = self._history_frame[ids].repeat(1, 5)
            self._history_needs_fill[ids] = False
        extras['unloaded'] = self.unloaded
        extras['time_outs'] = extras['time_outs'] & ~self.failed
        return obs, critic, reward, done | self.failed, extras, frames

    def motion(self):
        data = self.env.sim.data
        state = torch.cat((data.qpos.clone(), data.qvel.clone()), -1)
        state[:, :3] -= self.env.scene.env_origins
        return physical47_from_full64(state)

    def fields(self):
        model, action = self.env.sim.model, self.action

        def batch(value, rank):
            return value if value.ndim == rank else value.expand(self.num_envs, *value.shape)

        friction = batch(model.geom_friction, 3)
        common = getattr(action, '_spring_force_common_bias', action._spring_force_bias[:, :1])
        zeros = common.expand(-1, 4) * 0
        motor = action.wheel_motor
        return dict(nominal=action.nominal_positions, kp=action.position_gains, kd=action.velocity_gains,
                    strength=action.motor_strength, mass=batch(model.body_mass, 2)[:, self.robot.indexing.body_ids],
                    com=batch(model.body_ipos, 3)[:, action._base_id],
                    inertia=batch(model.body_inertia, 3)[:, action._base_id],
                    wheel_friction=friction[:, self.geoms], ground_friction=friction[:, self.ground, 0],
                    joint_friction=batch(model.dof_frictionloss, 2)[:, action._motor_v_adr],
                    spring_common=common, spring_diff=action._spring_force_bias - common,
                    action_delay_ms=action.disturbances.action_steps, sensor_delay_ms=action.disturbances.sensor_steps,
                    solref=batch(model.geom_solref, 3)[:, self.geoms[0]],
                    hip_delay_ms=getattr(action, 'hip_torque_delays_ms', zeros),
                    hip_tau_ms=getattr(action, 'hip_torque_time_constants_ms', zeros),
                    spring_damping=action.spring_damping, wheel_delay_ms=motor.delay_steps + motor.delay_fraction,
                    wheel_tau_ms=motor.tau_s * 1000, spring_limit=common.new_full(common.shape, action.cfg.spring_force_limit_n))

    def params(self):
        return torch.cat([value.reshape(self.num_envs, -1) for value in self.fields().values()], -1)

    def reset_idx(self, ids):
        if self.terminal is not None:
            self.terminal[ids] = self.motion()[ids]
        if self.support is not None:
            self.support.reset(ids)
        super().reset_idx(ids)

    @torch.no_grad()
    def collect(self, action=None):
        if action is None:
            action = self.collector.act(self.obs, self.frames)
        if self.support is not None:
            action = action.clamp(-ACTION_CLIP, ACTION_CLIP)
        row = dict(motion47=self.motion(), params=self.params(), action=action,
                   action_history=self.action_history, age=self.episode_steps[:, None].float())
        self.terminal = torch.empty_like(row['motion47'])
        self.obs, _, _, done, extras, self.frames = self.step(action)
        endpoint = torch.where(done[:, None], self.terminal, self.motion())
        self.terminal = None
        self.action_history = torch.cat((action, self.action_history[:, :12]), -1)
        self.action_history[done] = 0
        return dict(**row, next_motion47=endpoint, done=done, failure=done & ~extras['time_outs'])
