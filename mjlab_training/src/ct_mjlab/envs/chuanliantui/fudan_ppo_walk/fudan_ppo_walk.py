"""mjlab physics with a separate Fudan task loop, no legacy command or reward path."""
from dataclasses import dataclass, field, replace
from functools import partial
import math
import re
import numpy as np
import torch
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from ct_mjlab.envs.chuanliantui.huananhu_env_cfg import make_huananhu_env_cfg
from ct_mjlab.envs.chuanliantui.huananhu_action import HuananhuPdAction, HuananhuPdActionCfg
from ct_mjlab.envs.chuanliantui.pd_action import ChuanliantuiPdAction
from ct_mjlab.envs.chuanliantui.gas_spring import SPRING_FORCE_LIMIT
from ct_mjlab.envs.chuanliantui.model import GAS_SPRING_ACTUATORS
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.reset_geometry import ResetGeometry, nominal_reset_pose
from ct_mjlab.fudan_ppo_walk.contract import MOTORS, LEGS, RESET_CONTRACT, RESET_V2_CONTRACT
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    FudanWalkCfg, policy_dt, episode_steps, without_real_car_training_plant,
)
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import DisturbanceConfig, DisturbanceState, SENSOR_SLOTS, from_task_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands as command_sampling
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import posture_reward
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import WheelMotorResponse
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import wheel_physics
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.roll_antishake import RollGyroPerturbation

@dataclass(kw_only=True)
class PhysicalActionCfg(HuananhuPdActionCfg):
    class_type: type = field(default_factory=lambda: PhysicalAction)
    task_cfg: object = None
    reference_randomization: bool = True
    disturbances: DisturbanceConfig = field(default_factory=from_task_config)

class PhysicalAction(HuananhuPdAction):
    disturbance_type = DisturbanceState
    delay_legs = False

    def __init__(self, cfg, env):
        if cfg.task_cfg is None:
            cfg = replace(cfg, task_cfg=FudanWalkCfg())
        super().__init__(
            replace(
                cfg,
                motor_randomization=False,
                randomize_delays=False,
                action_delay_s=0.0,
                nominal_leg_offset_range=(0.0, 0.0),
                ground_start_hold_s=0.0
            ),
            env
        )
        self.cfg = cfg
        task = cfg.task_cfg or FudanWalkCfg()
        self.direct_scale = 0.
        if cfg.disturbances.direct_can:
            from ..direct_can import DirectFeedback
            if task.sim.dt != .001 or cfg.pd_decimation != 5 or task.control.decimation != 10:
                raise ValueError('Direct CAN requires 1/5/10 ms control periods')
            self.delay_legs = True
            self.disturbance_type = DirectFeedback
            if cfg.reference_randomization:
                self.direct_scale = getattr(task, 'dr_scale', 1.)
        if cfg.reference_randomization:
            self.kp_scale.uniform_(*task.domain_rand.kp_range)
            self.kd_scale.uniform_(*task.domain_rand.kd_range)
            self.motor_strength.uniform_(*task.domain_rand.motor_strength_range)
            self.nominal_offset.uniform_(*task.domain_rand.nominal_offset_range)
            self._nominal_pos.add_(self.nominal_offset)
        self.last_sample_q = env.sim.data.qpos[:, self._motor_q_adr].clone()
        self.sample_velocity = torch.zeros_like(self.last_sample_q)
        self.substep_rows = []
        self.record_substeps = False
        self.rebuild_reset_poses()
        self.disturbances = self.disturbance_type(
            cfg.disturbances,
            self.num_envs,
            self.device,
            env.cfg.seed if env.cfg.seed is not None else 1,
            physics_dt=task.sim.dt
        )
        self.disturbances.reset(slice(None), self.sensor_frame())
        self._base_id = int(env.sim.mj_model.body('robot/base_link').id)
        self.push_force_scale = torch.zeros(self.num_envs, device=self.device)
        self.wheel_motor = WheelMotorResponse(self,task.sim)

    def sensor_frame(self):
        q = self._env.sim.data.qpos
        gravity = quat_apply_inverse(q[:, 3:7], q.new_tensor([0.0, 0.0, -1.0]).expand(self.num_envs, -1))
        return torch.cat(
            (
                self._env.sim.data.qvel[:, 3:6] * self.cfg.task_cfg.normalization.angular_velocity,
                gravity,
                (q[:, self._motor_q_adr] - self.nominal_positions)[:, LEGS],
                self.sample_velocity * self.cfg.task_cfg.normalization.joint_velocity
            ),
            -1
        )

    # PD按配置保持力矩，延迟队列和被动弹簧仍逐物理步推进。
    def apply_actions(self):
        if self.cfg.disturbances.action_delay:
            self._control_actions.copy_(self.disturbances.action(self._raw_actions))
            if self.hip_torque_response_enabled and not self.delay_legs:
                legs = self._leg_action_ids
                self._control_actions[:, legs] = self._raw_actions[:, legs]
        super().apply_actions()
        if self.wheel_motor.enabled:
            wheels=self._wheel_action_ids
            ctrl=self.wheel_motor.apply(self._motor_response_torque[:,wheels],
                self._env.sim.data.qvel[:,self._motor_v_adr[wheels]])
            self._entity.set_joint_effort_target(ctrl,joint_ids=self._physical_joint_ids[wheels])
        if self.cfg.disturbances.pushes or self.disturbances.has_episode_wrench:
            quat = self._env.sim.data.qpos[:, 3:7]
            wrench = self.disturbances.wrench(quat)
            if self.cfg.disturbances.pushes:
                wrench[:, :3] += self.disturbances.force(quat, self.push_force_scale)
            self._env.sim.data.xfrc_applied[:, self._base_id] = wrench

    def rebuild_reset_poses(self):
        solver = ResetGeometry()
        poses = [solver.solve(row) for row in self.nominal_positions.detach().cpu().numpy()]
        names = self._entity.joint_names
        self.reset_joint_positions = torch.tensor(
            [[p['joint_positions'][name] for name in names] for p in poses],
            dtype=self._nominal_pos.dtype,
            device=self.device
        )
        self.reset_root_height = torch.tensor([p['height'] for p in poses], dtype=self._nominal_pos.dtype, device=self.device)

    def _ground_hold(self):
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def process_actions(self, actions):
        # 每个策略拍只抽一次七路年龄。Up 的前馈和 Jump 的落地控制仍走各自的动作类。
        if self.direct_scale:
            self.disturbances.draw(self.direct_scale)
        self._raw_actions.copy_(actions.clamp(-self.cfg.task_cfg.normalization.clip, self.cfg.task_cfg.normalization.clip))
        self._control_actions.copy_(self._raw_actions)
        self.substep_rows.clear()

    def reset(self, env_ids=None):
        ChuanliantuiPdAction.reset(self, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._share_spring_force_bias(ids)
        self._motor_response_torque[ids] = 0.0
        self._reset_hip_torque_response(ids)
        if hasattr(self,'wheel_motor'):self.wheel_motor.reset(ids)
        self.action_delay_steps[ids] = 0
        self.wheel_action_delay_steps[ids] = 0
        if hasattr(self, 'last_sample_q'):
            self.last_sample_q[ids] = self._env.sim.data.qpos[ids][:, self._motor_q_adr]
            self.sample_velocity[ids] = 0.0
        if hasattr(self, 'disturbances'):
            self.disturbances.reset(ids, self.sensor_frame())
            if self.cfg.disturbances.pushes or self.disturbances.has_episode_wrench:
                self._env.sim.data.xfrc_applied[ids, self._base_id] = 0.0

def current_sensors(env):
    return env.scene['robot'].data.projected_gravity_b

def sample_substep(env):
    action = env.action_manager.get_term('pd')
    q = env.sim.data.qpos[:, action._motor_q_adr]
    action.sample_velocity.copy_((q - action.last_sample_q + math.pi).remainder(2 * math.pi).sub(math.pi) / env.physics_dt)
    action.last_sample_q.copy_(q)
    if action.cfg.disturbances.sensor_delay:
        action.disturbances.sample(action.sensor_frame())
    if action.record_substeps:
        from ct_mjlab.fudan_ppo_walk.measurement import gpu_row
        action.substep_rows.append(gpu_row(env).clone())
    return action.sample_velocity.abs().amax(-1)

def reset_pose(env, env_ids):
    robot = env.scene['robot']
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    root = robot.data.default_root_state[env_ids].clone()
    action = env.action_manager.get_term('pd')
    root[:, :3] = env.scene.env_origins[env_ids]
    root[:, 2] += action.reset_root_height[env_ids]
    if getattr(env.cfg._fudan_task_cfg, 'walk_slope_trial', False):
        from .slope_trial import tilt_start
        tilt_start(env, env_ids, root, action)
    root[:, 7:13] = torch.empty(len(env_ids), 6, device=env.device).uniform_(*env.cfg._fudan_task_cfg.env.reset_velocity_range)
    robot.write_root_state_to_sim(root, env_ids=env_ids)
    robot.write_joint_state_to_sim(
        action.reset_joint_positions[env_ids],
        torch.zeros_like(robot.data.default_joint_vel[env_ids]),
        env_ids=env_ids
    )

@requires_model_fields(
    'body_mass',
    'body_inertia',
    'body_ipos',
    'geom_friction',
    'geom_solref',
    'dof_frictionloss',
    recompute=RecomputeLevel.set_const
)
def randomize(env, env_ids):
    robot = env.scene['robot']
    model = env.sim.mj_model
    n = env.num_envs
    device = env.device
    domain = env.cfg._fudan_task_cfg.domain_rand
    ids = robot.indexing.body_ids
    base = int(ids[robot.body_names.index('base_link')])
    mass = env.sim.get_default_field('body_mass')[ids].expand(n, -1).clone()
    local = robot.body_names.index('base_link')
    nominal_base_mass = mass[0, local].clone()
    add = torch.empty(n, device=device).uniform_(*domain.added_mass_range)
    mass[:, local] += add
    scale = torch.empty_like(mass).uniform_(*domain.mass_scale_range)
    com = torch.empty(n, 3, device=device).uniform_(*domain.com_range)
    com += com.new_tensor(getattr(domain, 'com_offset', (0., 0., 0.)))
    ground_friction = getattr(domain, 'ground_friction_range', None)
    buckets = torch.empty(domain.friction_buckets, device=device).uniform_(
        *(domain.friction_range if ground_friction is None else ground_friction))
    friction = buckets[torch.randint(domain.friction_buckets, (n,), device=device)]
    restitution = torch.empty(n, device=device).uniform_(*domain.restitution_range)
    env.sim.model.body_mass[:, ids] = mass * scale
    inertia = env.sim.get_default_field('body_inertia')[ids]
    if getattr(domain, 'scale_base_inertia_for_added_mass', False):
        inertia = inertia.expand(n, -1, -1).clone()
        inertia[:, local] *= (mass[:, local] / nominal_base_mass)[:, None]
    env.sim.model.body_inertia[:, ids] = inertia * scale[..., None]
    env.sim.model.body_ipos[:, base] = env.sim.get_default_field('body_ipos')[base] + com
    geoms = torch.tensor(
        [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in set(ids.tolist())],
        device=device
    )
    if ground_friction is None:
        env.sim.model.geom_friction[:, geoms, 0] = ((friction + 0.5) * 0.5)[:, None]
    else:
        # 机器人priority=1：两侧使用同一系数，避免只改地面却被机器人覆盖。
        # 生成地形任务可提供完整碰撞集合；旧平地仍走原单geom路径。
        terrain = getattr(env, '_terrain_friction_ids', None)
        if terrain is None:
            terrain = model.geom('terrain').id
        env.sim.model.geom_friction[:, geoms, 0] = friction[:, None]
        env.sim.model.geom_friction[:, terrain, 0] = friction if isinstance(terrain, int) else friction[:, None]
    effective = (restitution + 0.5) * 0.5
    log_e = effective.log()
    zeta = -log_e / (math.pi ** 2 + log_e.square()).sqrt()
    env.sim.model.geom_solref[:, geoms] = torch.stack((torch.full_like(zeta, -10000.0), -200 * zeta), -1)[:, None, :]
    hip_friction = getattr(domain, 'hip_friction_range', (0., 0.))
    if any(hip_friction):
        hip_dofs = [model.joint(f'robot/{MOTORS[i]}').dofadr[0] for i in LEGS]
        env.sim.model.dof_frictionloss[:, hip_dofs] = torch.empty(n, 4, device=device).uniform_(*hip_friction)
    env._fudan_parameters = dict(base_mass=mass[:, local], com=com, friction=friction, restitution=restitution)
    if getattr(env.cfg._fudan_task_cfg, 'walk_low_height_wheel_dr', False):
        from .low_height_wheel_dr import WHEEL_AXES
        wheel_dofs = [model.joint(f'robot/{name}').dofadr[0] for name in WHEEL_AXES]
        wheel_friction = torch.empty(n, 2, device=device).uniform_(*domain.wheel_friction_range)
        env.sim.model.dof_frictionloss[:, wheel_dofs] = wheel_friction
        env._fudan_parameters['wheel_friction_nm'] = wheel_friction
    if getattr(env.cfg._fudan_task_cfg, 'walk_parking_fix', False):
        pitch_scale = torch.empty(n, device=device).uniform_(*domain.base_pitch_inertia_scale_range)
        env.sim.model.body_inertia[:, base, 1] *= pitch_scale
        env._fudan_parameters['base_pitch_inertia_scale'] = pitch_scale


def spring_force_spec(spec_fn, limit):
    spec = spec_fn()
    for name in GAS_SPRING_ACTUATORS:
        actuator = spec.actuator(name)
        actuator.ctrlrange[:] = (0., limit)
        actuator.forcerange[:] = (0., limit)
    return spec


def make_env_cfg(*, play=False, disturbances=None, task_cfg=None):
    task = FudanWalkCfg() if task_cfg is None else task_cfg
    if play:
        task = without_real_car_training_plant(task)
    cfg = make_huananhu_env_cfg(play=True)
    if getattr(task, 'walk_slope_trial', False):
        # A6400 slope trial uses 10 substeps for the contact-penalty history.
        cfg.scene.sensors = tuple(
            replace(sensor, history_length=10) if sensor.name == 'undesired_contact' else sensor
            for sensor in cfg.scene.sensors)
    wheel_physics.record(task.sim.wheel_model)
    if task.sim.wheel_model in wheel_physics.MECHANICAL_PROFILES:
        if task.sim.wheel_motor_gain != 1. or task.sim.wheel_motor_torque_limit_nm is not None:
            raise ValueError('Mechanical wheels require unit output gain and the existing torque cap')
        cfg.scene.entities['robot'].spec_fn = (wheel_physics.mechanical_spec if task.sim.wheel_model == 'mechanical'
                                               else partial(wheel_physics.mechanical_spec, task.sim.wheel_model))
    spring_bias = (0., 0.) if play else tuple(getattr(task.domain_rand, 'spring_force_bias_range', (0., 0.)))
    spring_diff = (0., 0.) if play else tuple(getattr(task.domain_rand, 'spring_force_bias_diff_range', (0., 0.)))
    spring_limit = (getattr(task.domain_rand, 'spring_force_limit_n', SPRING_FORCE_LIMIT)
                    if any(spring_bias + spring_diff) else SPRING_FORCE_LIMIT)
    if spring_limit != SPRING_FORCE_LIMIT:
        robot = cfg.scene.entities['robot']
        robot.spec_fn = partial(spring_force_spec, robot.spec_fn, spring_limit)
    cfg.scene.num_envs = task.env.play_num_envs if play else task.env.num_envs
    cfg.sim.mujoco.timestep = task.sim.dt
    cfg.decimation = task.control.decimation
    cfg.episode_length_s = task.env.episode_length_s
    cfg._fudan_task_cfg = task
    cfg.commands = {}
    cfg.curriculum = {}
    cfg.rewards = {}
    cfg.terminations = {}
    cfg.events = {'reset_pose': EventTermCfg(func=reset_pose, mode='reset')}
    if not play:
        cfg.events['fudan_randomization'] = EventTermCfg(func=randomize, mode='startup')
    original = cfg.actions['pd']
    zero_hip_response = ((0., 0.), (0., 0.))
    cfg.actions = {'pd': PhysicalActionCfg(
        entity_name='robot',
        nominal_leg_positions=task.control.nominal_leg_positions,
        task_cfg=task,
        leg_stiffness=task.control.leg_stiffness,
        leg_damping=task.control.leg_damping,
        leg_position_scale=task.control.leg_position_scale,
        wheel_velocity_scale=task.control.wheel_velocity_scale,
        max_wheel_velocity=task.control.max_wheel_velocity,
        wheel_stiffness=task.control.wheel_stiffness,
        wheel_damping=task.control.wheel_damping,
        pd_decimation=getattr(task.control, 'pd_decimation', 1),
        hip_torque_delay_ms=zero_hip_response if play else getattr(task.domain_rand, 'hip_torque_delay_ms', zero_hip_response),
        hip_torque_tau_ms=zero_hip_response if play else getattr(task.domain_rand, 'hip_torque_tau_ms', zero_hip_response),
        motor_randomization=False,
        randomize_delays=False,
        action_delay_s=0.0,
        ground_start_hold_s=0.0,
        spring_force_bias_range=spring_bias,
        spring_force_bias_diff_range=spring_diff,
        spring_force_limit_n=spring_limit,
        standup_landing_gate=False,
        standup_pushes=False,
        reference_randomization=not play,
        disturbances=disturbances or from_task_config(task),
        fitted_leg_load=task.sim.fitted_leg_load
    )}
    cfg.observations = {'actor': ObservationGroupCfg(
        terms={'sensors': ObservationTermCfg(func=current_sensors)},
        concatenate_terms=True,
        enable_corruption=False,
        nan_policy='error'
    )}
    cfg.metrics = {'motor_sampling': MetricsTermCfg(func=sample_substep, per_substep=True, reduce='last')}
    pose = nominal_reset_pose()
    initial = cfg.scene.entities['robot'].init_state
    initial.pos = (0.0, 0.0, pose['height'])
    initial.joint_pos = {f'^{re.escape(name)}$': value for name, value in pose['joint_positions'].items()}
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import configure
    configure(cfg, task)
    if hasattr(task, 'evaluation_plant'):
        from ct_mjlab.playback.plant import install
        install(cfg, task.evaluation_plant)
    return cfg

def pitch_gate(pitch_deg, gate_lo_deg=5., gate_hi_deg=10.):
    return ((gate_hi_deg - pitch_deg.abs()) / (gate_hi_deg - gate_lo_deg)).clamp(0., 1.)


class FudanEnv:
    physics_cfg_factory = staticmethod(make_env_cfg)
    wheel_profile_factory = staticmethod(wheel_physics.record)

    def __init__(
        self,
        num_envs=512,
        seed=1,
        device='cuda:0',
        randomized=True,
        physics_env=None,
        reset_contract=RESET_CONTRACT,
        disturbances=None,
        cfg=None
    ):
        if reset_contract not in (RESET_CONTRACT, RESET_V2_CONTRACT):
            raise ValueError('Unsupported PD-centred reset/history contract')
        self.cfg = FudanWalkCfg() if cfg is None else cfg
        if not randomized:
            self.cfg = without_real_car_training_plant(self.cfg)
        self.posture_reward_profile = posture_reward.from_task_config(self.cfg)
        self.wheel_physics_profile = self.wheel_profile_factory(self.cfg.sim.wheel_model)
        self.dt = policy_dt(self.cfg)
        self.max_episode_length = episode_steps(self.cfg)
        self.reset_contract = reset_contract
        from mjlab.envs import ManagerBasedRlEnv
        physics_cfg = self.physics_cfg_factory(play=not randomized, disturbances=disturbances, task_cfg=self.cfg)
        physics_cfg.scene.num_envs = num_envs
        physics_cfg.seed = seed
        if (physics_env is None and self.cfg.terrain.mode == 'drop_slope'
                and getattr(self.cfg, 'walk_slope_trial', False)):
            # 单格地形的关卡恒为 0。隔离 mjlab 的随机抽取，保持与 A6400 平地相同的启动随机流。
            from mjlab.terrains.terrain_entity import TerrainEntity
            from unittest.mock import patch
            original = TerrainEntity._compute_env_origins_curriculum
            def isolated(terrain, *args, **kwargs):
                with torch.random.fork_rng(devices=[device]):
                    return original(terrain, *args, **kwargs)
            with patch.object(TerrainEntity, '_compute_env_origins_curriculum', isolated):
                self.env = ManagerBasedRlEnv(physics_cfg, device=device)
        else:
            self.env = ManagerBasedRlEnv(physics_cfg, device=device) if physics_env is None else physics_env
        num_envs, device = (self.env.num_envs, self.env.device)
        self.num_envs, self.device = (num_envs, device)
        self.robot = self.env.scene['robot']
        self.action = self.env.action_manager.get_term('pd')
        self.disturbance_config = self.action.cfg.disturbances
        if disturbances is not None and self.disturbance_config != disturbances:
            raise ValueError('Wrapped physics environment has a different disturbance configuration')
        self.update_push_scale()
        self.randomized = randomized
        self.commands = torch.zeros(num_envs, 3, device=device)
        self.history = torch.zeros(num_envs, 125, device=device)
        self._history_needs_fill = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.previous = torch.zeros(num_envs, 6, 2, device=device)
        self.previous_vel = torch.zeros(num_envs, 6, device=device)
        self.previous_position = torch.zeros(num_envs, 3, device=device)
        self.fail_ticks = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.sums = torch.zeros(num_envs, 2, device=device)
        self.speed_limit = self.cfg.commands.velocity_initial
        self.episode_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.total_steps = 0
        if (randomized and getattr(self, 'task_name', 'fudan_ppo_walk') == 'fudan_ppo_walk'
                and getattr(self.cfg, 'walk_antishake_10hz', False) and getattr(self.cfg, 'dr_scale', 1.) != 0.):
            self._roll_antishake = RollGyroPerturbation(self)
        command_sampling.initialize(self)
        if getattr(self.cfg, 'walk_slope_trial', False) and self.cfg.terrain.mode == 'drop_slope':
            self.slope_start = torch.zeros_like(self.command_mode, dtype=torch.long)
            self.slope_ref = torch.zeros((num_envs, 2), device=device)
            self.slope_still = torch.zeros_like(self.slope_start)
            self.slope_latched = torch.zeros_like(self.slope_start, dtype=torch.bool)
            self.slope_driving = torch.ones_like(self.slope_latched)
        if getattr(self.cfg, 'walk_parking_hip_hold', False) or getattr(self.cfg, "walk_parking_damping", False):
            self.damping_steps = torch.zeros_like(self.command_mode)
        ids, _ = self.robot.find_joints(('lf0', 'lf1', 'rf0', 'rf1'), preserve_order=True)
        self.front_q = self.robot.indexing.joint_q_adr[ids]
        model = self.env.sim.mj_model
        joint_ids = [model.joint(f'robot/{name}').id for name in ('lf0', 'lf1', 'rf0', 'rf1')]
        limits = torch.tensor(model.jnt_range[joint_ids], device=device, dtype=torch.float32)
        mid = limits.mean(-1)
        half = (limits[:, 1] - limits[:, 0]) * self.cfg.rewards.soft_limit_half_span
        self.front_limits = torch.stack((mid - half, mid + half), -1)
        self.hip_ids = torch.tensor([model.joint('robot/' + n).id for n in ('lf0', 'rf0')], device=device)
        self.wheel_ids = torch.tensor([model.body('robot/' + n).id for n in ('lfwheel', 'rfwheel')], device=device)
        self.previous_position.copy_(self.robot.data.root_link_pos_w)
        self._update_state()

    def update_push_scale(self):
        if self.disturbance_config.pushes:
            mass = self.env.sim.model.body_mass[..., self.action._base_id].mean()
            self.action.push_force_scale.fill_(float(mass) * self.disturbance_config.max_push_vel / self.cfg.sim.dt)

    def resample(self, ids):
        ids = ids[(self.command_mode[ids] == 0) | (self.command_elapsed[ids] == 0)]
        command_sampling.set_vx(
            self, ids, torch.empty(len(ids), device=self.device).uniform_(-self.speed_limit, self.speed_limit))
        self.commands[ids, 1] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.commands.yaw_range)
        self.commands[ids, 2] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.commands.height_range)
        if getattr(self.cfg, 'walk_slope_trial', False) and self.cfg.terrain.mode == 'drop_slope':
            # 普通行驶 ±2 rad/s，另留 20% 普通采样给纯自转。
            yaw = self.commands[ids, 1]
            self.commands[ids, 1] = torch.where(yaw.abs() > 8., yaw.sign() * 10., yaw * .25)
        threshold = self.command_sampling.get('zero_vx_above_yaw')
        if threshold is not None:
            # 高速转向取消前后速度，低速行驶转弯及停车计划保持。
            high_yaw = ids[self.commands[ids, 1].abs() > threshold]
            command_sampling.set_vx(self, high_yaw, 0.)
        command_sampling.apply_parking_commands(self, ids)

    def reset_idx(self, ids):
        if len(ids) == 0:
            return
        if (
            self.total_steps % self.max_episode_length == 0
            and (
                self.sums[ids, 0].mean() / self.max_episode_length > self.cfg.commands.curriculum_threshold * self.dt
                and self.sums[ids, 1].mean() / self.max_episode_length > self.cfg.commands.curriculum_threshold * self.dt * self.cfg.commands.curriculum_yaw_factor
            )
        ):
            self.speed_limit = min(
                self.cfg.commands.velocity_max,
                self.speed_limit + self.cfg.commands.velocity_increment
            )
        self.env.reset(env_ids=ids)
        command_sampling.reset_modes(self, ids)
        if getattr(self.cfg, 'walk_fast_approach', False):
            # Only the flat strip keeps standstill/stop. Keep the scheduled reversal clock.
            mode = self.command_mode[ids]
            self.command_mode[ids[(self.env._region_kind[ids] != 0) & ((mode == 1) | (mode == 2))]] = 0
        self.resample(ids)
        if self.cfg.terrain.mode == 'drop_slope':
            if getattr(self.cfg, 'walk_slope_trial', False):
                from .slope_trial import start
                start(self, ids)
            else:
                from .drop_slope import approach
                approach(self, ids)
        self.previous[ids] = 0.0
        if hasattr(self, "damping_steps"):
            self.damping_steps[ids] = 0
        self.previous_vel[ids] = 0.0
        self.fail_ticks[ids] = 0
        self.sums[ids] = 0.0
        self.episode_steps[ids] = 0
        if hasattr(self, '_roll_antishake'):
            self._roll_antishake.reset(ids, self.total_steps)
        # fresh reset先刷新速度参考并清动作；其他环境的历史不动。
        self.previous_position[ids] = self.robot.data.root_link_pos_w[ids]
        self._update_state(ids)
        if hasattr(self.action, 'disturbances'):
            self.action.disturbances.sensors[:, ids] = self.action.sensor_frame()[ids]
        if self.reset_contract == RESET_V2_CONTRACT:
            self.history[ids] = self.frame()[ids].repeat(1, 5)
        else:
            self._history_needs_fill[ids] = True

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        # 只推进一次零动作10ms热步，之后由runner随机首轮进度。
        obs, critic, _, _, _, history = self.step(torch.zeros(self.num_envs, 6, device=self.device))
        return (obs, critic, history)

    def _update_state(self, ids=None):
        d = self.robot.data
        position = d.root_link_pos_w
        velocity = self.action.sample_velocity
        values = dict(
            position=position,
            linear=quat_apply_inverse(d.root_link_quat_w, (position - self.previous_position) / self.dt),
            angular=d.root_link_ang_vel_b,
            gravity=d.projected_gravity_b,
            height=position[:, 2] - self.env.scene.env_origins[:, 2],
            velocity=velocity,
            acceleration=(self.previous_vel - velocity) / self.dt
        )
        for name, value in values.items():
            if ids is None or not hasattr(self, name):
                setattr(self, name, value.clone())
            else:
                getattr(self, name)[ids] = value[ids]
        if self.cfg.terrain.mode in ('regions', 'drop_slope'):
            from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import ground_state
            height, self.terrain_invalid = ground_state(self)
            if ids is None:
                self.height.copy_(height)
            else:
                self.height[ids] = height[ids]
            if self.cfg.observations.critic_height_scan:
                from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import scan_state
                self.terrain_samples, missed = scan_state(self)
                self.terrain_invalid |= missed

    def frame(self):
        q = self.env.sim.data.qpos[:, self.action._motor_q_adr]
        return torch.cat(
            (
                self.angular * self.cfg.normalization.angular_velocity,
                self.gravity,
                self.commands * torch.tensor(self.cfg.normalization.command, device=self.device),
                (q - self.action.nominal_positions)[:, LEGS],
                self.velocity * self.cfg.normalization.joint_velocity,
                self.action.raw_action
            ),
            -1
        )

    def observations(self):
        clean = self.frame()
        heights = self.height[:, None].expand(-1, 77)
        if self.cfg.observations.critic_height_scan:
            heights = self.position[:, 2, None] - self.terrain_samples
        heights = ((heights - self.cfg.normalization.height_center).clamp(-1., 1.)
                   * self.cfg.normalization.height_scale)
        p = getattr(self.env, '_fudan_parameters', None)
        if p is None:
            mass = torch.zeros(self.num_envs, 1, device=self.device)
            com = torch.zeros(self.num_envs, 3, device=self.device)
            friction = torch.full_like(mass, 0.5)
            restitution = torch.full_like(mass, 0.5)
        else:
            mass = (p['base_mass'] - p['base_mass'].mean())[:, None]
            com = p['com']
            friction = p['friction'][:, None]
            restitution = p['restitution'][:, None]
        critic = torch.cat(
            (
                self.linear * self.cfg.normalization.command[0],
                clean,
                self.previous[:, :, 0],
                self.previous[:, :, 1],
                self.acceleration * self.cfg.normalization.acceleration,
                heights,
                self.action.torques * self.cfg.normalization.torques,
                mass,
                com,
                self.action.nominal_offset,
                friction,
                restitution
            ),
            -1
        ).clamp(-self.cfg.normalization.clip, self.cfg.normalization.clip)
        obs = clean.clone()
        if getattr(self, 'disturbance_config', DisturbanceConfig()).sensor_delay:
            obs[:, SENSOR_SLOTS] = self.action.disturbances.observed()
        if hasattr(self, '_roll_antishake'):
            # Only the actor gyro channel is perturbed, after sensor transport.
            obs[:, 0] += self._roll_antishake.value(self.total_steps, self.dt) * self.cfg.normalization.angular_velocity
        if self.randomized:
            scales = obs.new_tensor(self.cfg.normalization.noise_scales)
            noise = (torch.rand_like(obs) * 2 - 1) * scales
            if hasattr(self, 'noise_mask'):
                noise *= self.noise_mask[:, None]
            obs += noise
        clipped = obs.clamp(-self.cfg.normalization.clip, self.cfg.normalization.clip)
        self._history_frame = obs if self.reset_contract == RESET_V2_CONTRACT else clipped
        return (clipped, critic)

    def reward(self):
        error = (self.commands[:, 0] - self.linear[:, 0]).square()
        yaw_error = (self.commands[:, 1] - self.angular[:, 2]).square()
        delta = self.env.sim.data.xpos[:, self.wheel_ids] - self.env.sim.data.xanchor[:, self.hip_ids]
        quaternion = self.robot.data.root_link_quat_w[:, None, :].expand(-1, 2, -1)
        local = quat_apply_inverse(quaternion.reshape(-1, 4), delta.reshape(-1, 3)).reshape(-1, 2, 3)
        theta = torch.atan2(local[:, :, 0], -local[:, :, 2])
        q = self.env.sim.data.qpos[:, self.front_q]
        limit = ((self.front_limits[:, 0] - q).clamp_min(0.0) + (q - self.front_limits[:, 1]).clamp_min(0.0)).sum(-1)
        action = self.action.raw_action
        active = None
        if getattr(self.cfg, 'walk_parking_fix', False):
            from .parking_fix import parking_active, rewards
            active = parking_active(self)
        raw = dict(
            tracking_lin_vel=torch.exp(-error / self.cfg.rewards.tracking_sigma),
            tracking_lin_vel_enhance=torch.exp(-error / self.cfg.rewards.tracking_enhance_sigma) - 1.0,
            tracking_ang_vel=torch.exp(-yaw_error / self.cfg.rewards.tracking_sigma),
            tracking_ang_vel_enhance=torch.exp(-yaw_error / self.cfg.rewards.tracking_enhance_sigma) - 1.0,
            base_height=torch.exp(-(self.height - self.commands[:, 2]).square() / self.cfg.rewards.height_sigma),
            nominal_state=(theta[:, 0] - theta[:, 1]).square(),
            lin_vel_z=self.linear[:, 2].square(),
            ang_vel_xy=self.angular[:, :2].square().sum(-1),
            **posture_reward.penalties(self, active),
            dof_vel=self.velocity[:, LEGS].square().sum(-1),
            dof_acc=self.acceleration.square().sum(-1),
            torques=self.action.torques.square().sum(-1),
            action_rate=(action - self.previous[:, :, 0]).square().sum(-1),
            action_smooth=(action[:, LEGS] - 2 * self.previous[:, LEGS, 0] + self.previous[:, LEGS, 1]).square().sum(-1),
            collision=torch.zeros_like(error),
            dof_pos_limits=limit
        )
        if getattr(getattr(self.cfg, 'step', None), 'reward_profile', None) == 'fudan-upstairs3':
            # 复旦上台阶3以高度增强替代转向增强，主项放大后再做逐项裁剪。
            del raw['tracking_ang_vel_enhance']
            raw['base_height'] *= 1.5
            raw['base_height_enhance'] = torch.exp(-(self.height-self.commands[:, 2]).square()
                                                    / (10*self.cfg.rewards.height_sigma)) - 1.
        if hasattr(self.cfg, 'walk_pitch_gate'):
            limits = self.cfg.walk_pitch_gate
            pitch_deg = self.gravity[:, 0].clamp(-1., 1.).asin().rad2deg()
            gate = pitch_gate(pitch_deg, limits['gate_lo_deg'], limits['gate_hi_deg'])
            raw['tracking_lin_vel'] *= gate
        if active is not None:
            raw.update(rewards(self, action, active))
            if 'pitch_rate' in self.cfg.rewards.scales:
                raw['pitch_rate'] = ~active * self.angular[:, 1].square()
        if getattr(self.cfg, "walk_parking_damping", False):
            from . import parking_damping
            raw.update(parking_damping.rewards(self, action))
        if getattr(self.cfg, 'walk_parking_hip_hold', False):
            from . import parking_hip_hold
            parking_hip_hold.apply_rewards(self, action, raw)
        # 组合配方或纯 pitch_step3 的 pitch 使用独立限幅。
        terms = {k: posture_reward.step3_pitch_term(v, self.cfg.rewards.scales[k], self.dt)
            if k == 'pitch' and ('pitch_rate' in raw or getattr(self.cfg, 'walk_pitch_step3', False)) else (v * self.cfg.rewards.scales[k] * self.dt).clamp(
            -self.dt, self.dt * self.cfg.rewards.scales[k] if k=='base_height' else self.dt) for k, v in raw.items()}
        if getattr(self.cfg, 'walk_parking_hip_hold', False):
            # 速度项自身有界，保留完整指数曲线，避免在 0.06 m/s 附近截平。
            terms['parking_vel_fine'] = raw['parking_vel_fine'] * self.cfg.rewards.scales['parking_vel_fine'] * self.dt
        if getattr(self.cfg, 'walk_drop_contact', False):
            # Only the drop lane uses the non-wheel contact impulse penalty.
            force = self.env.scene['undesired_contact'].data.force_history
            hit = force.norm(dim=-1).amax(dim=(1, 2)) > 3.
            terms['collision'] = (hit & (self.env._region_kind == 1)) * self.cfg.rewards.scales['collision'] * self.dt
        if getattr(self.cfg, 'walk_slope_trial', False) and self.cfg.terrain.mode == 'drop_slope':
            from .slope_trial import terms as slope_terms
            slope_terms(self, terms)
        self.sums[:, 0] += terms['tracking_lin_vel']
        self.sums[:, 1] += terms['tracking_ang_vel']
        return (torch.stack(list(terms.values())).sum(0), terms)

    def step(self, actions, *, auto_reset=True, resample=True):
        if not torch.isfinite(actions).all():
            raise FloatingPointError('Non-finite policy action')
        self.env.step(actions)
        if self.cfg.terrain.mode in ('regions', 'drop_slope') and self.env.sim.wp_data.overflow.numpy().any():
            raise RuntimeError('Regional terrain GPU contact/constraint capacity overflow')
        self.total_steps += 1
        self.episode_steps += 1
        if hasattr(self, 'zero_command_steps'):
            from .parking_fix import advance_zero_steps
            advance_zero_steps(self)
        self.command_elapsed += 1
        self._update_state()
        if not torch.isfinite(self.env.sim.data.qpos).all() or not torch.isfinite(self.env.sim.data.qvel).all():
            raise FloatingPointError('Non-finite physical state')
        if resample:
            due = self.episode_steps.remainder(self.cfg.commands.resampling_steps) == 0
            if getattr(self.cfg, 'walk_slope_trial', False) and self.cfg.terrain.mode == 'drop_slope':
                from . import slope_trial
                due &= self.env._region_kind == 0
                slope_trial.update(self)
            self.resample(due.nonzero().flatten())
            command_sampling.update_stops(self)
        command_sampling.update_vx_ramp(self)
        bad = self.gravity[:, 2] > self.cfg.env.terminal_gravity_z
        self.fail_ticks = torch.where(bad, self.fail_ticks + 1, 0)
        timeout = self.episode_steps > self.max_episode_length
        done = (self.fail_ticks > self.cfg.env.fail_ticks) | timeout
        if hasattr(self, "damping_steps"):
            from . import parking_damping
            parking_damping.advance(self)
        reward, terms = self.reward()
        if self.cfg.terrain.mode in ('regions', 'drop_slope'):
            done |= self.terrain_invalid
            timeout &= ~self.terrain_invalid
            self.sums[self.terrain_invalid, 0] -= terms['tracking_lin_vel'][self.terrain_invalid]
            self.sums[self.terrain_invalid, 1] -= terms['tracking_ang_vel'][self.terrain_invalid]
            terms = {k: v.masked_fill(self.terrain_invalid, 0.) for k, v in terms.items()}
            reward = torch.stack(list(terms.values())).sum(0)
        if (getattr(self.cfg, 'walk_slope_trial', False) and self.cfg.terrain.mode == 'drop_slope'
                and auto_reset and resample):
            from . import slope_trial
            done |= slope_trial.finish(self)
        if auto_reset and done.any():
            self.reset_idx(done.nonzero().flatten())
        obs, critic = self.observations()
        # 原FIFO只推进一帧；v2保存裁剪前帧，v3保存当前带噪裁剪帧。
        self.history = torch.cat((self.history[:, 25:], self._history_frame), -1)
        if self.reset_contract == RESET_CONTRACT:
            self.history[self._history_needs_fill] = self._history_frame[self._history_needs_fill].repeat(1, 5)
            self._history_needs_fill.zero_()
        self.previous[:, :, 1] = self.previous[:, :, 0]
        self.previous[:, :, 0] = self.action.raw_action
        self.previous_vel.copy_(self.velocity)
        self.previous_position.copy_(self.position)
        return (obs, critic, reward, done, {'time_outs': timeout, 'terms': terms}, self.history)

    def close(self):
        self.env.close()
