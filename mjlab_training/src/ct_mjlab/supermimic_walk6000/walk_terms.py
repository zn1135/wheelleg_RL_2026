from types import SimpleNamespace

import torch
from torch.nn.functional import smooth_l1_loss
from mjlab.utils.lab_api.math import quat_apply_inverse

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import parking_damping
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv, LEGS
from ct_mjlab.supermimic.kinematics import RobotKinematics, quat_rotate
from ct_mjlab.supermimic.motion import expand_motion47_to_full64
from .env_adapter import WHEELS
from .support import MIN_HEIGHT, TILT_COS, SupportGeometry, stability_terms
from .world_model import causal_actions


def dense_tracking(command, vx, yaw, dt, vx_weight, yaw_weight):
    return -dt * (
        vx_weight * smooth_l1_loss(vx, command[:, 0], reduction='none', beta=.5)
        + yaw_weight * smooth_l1_loss(yaw, command[:, 1], reduction='none', beta=1.))


class WalkTerms:
    def __init__(self, env):
        self.cfg, self.dt = env.cfg, env.dt
        self.profile = env.posture_reward_profile
        self.front_q, self.front_limits = env.front_q, env.front_limits
        self.motor_q = env.action._motor_q_adr
        self.motor_v = env.action._motor_v_adr + 23
        self.limit = env.action._effort_limits
        self.reference = env.action.reference_positions.reshape(-1, 6)[0]
        self.control = env.action.cfg
        model = env.env.sim.mj_model
        self.fk = RobotKinematics(model).float().to(env.device)
        self.wheels = env.wheel_ids
        self.support = None
        if env.support is not None:
            self.support = SupportGeometry(model, self.wheels, env.device)
            self.support_cfg = env.support_cfg
        self.stability_cfg = getattr(env, 'stability_cfg', None)
        self.soft_height = env.height_start_cfg['soft_height_m'] if getattr(env, 'height_start_cfg', None) else .01
        if self.stability_cfg is not None:
            # 低速 clean 配方固定了各部件质量与机身质心，包含实车配重。
            fields = env.fields()
            mass = self.fk.body_pos.new_zeros(model.nbody)
            mass[env.robot.indexing.body_ids] = fields['mass'][0]
            self.mass_fraction = mass / mass.sum()
            self.center_offsets = self.fk.body_ipos.clone()
            self.center_offsets[env.action._base_id] = fields['com'][0]
        self.hips = env.hip_ids
        self.bodies = torch.as_tensor(model.jnt_bodyid.copy(), device=env.device)[self.hips]
        self.down = env.gravity.new_tensor([0., 0., -1.])
        self.scale = env.gravity.new_tensor(env.cfg.normalization.command)
        assert self.dt == .01 and self.cfg.env.terminal_gravity_z == -.1

    def gravity(self, motion):
        return quat_apply_inverse(motion[:, 3:7], self.down.expand(len(motion), -1))

    def load_delta(self, motion):
        # 时间维包含起点。两轮支撑时，合力相对车重的偏差约为整车质心竖直加速度 / g。
        full = expand_motion47_to_full64(motion.flatten(0, 1))
        pos, rot, _, _ = self.fk(full[:, :25], full[:, 25:49])
        centers = pos + quat_rotate(rot, self.center_offsets)
        height = (centers[..., 2] * self.mass_fraction).sum(-1).view(motion.shape[:2])
        return torch.diff(height, n=2, dim=0) / (9.81 * self.dt**2)

    def stability(self, motion, command):
        delta = self.load_delta(motion)
        # 得到第三帧后才能算第一段加速度。首拍不借用上一回合的位置。
        delta = torch.cat((torch.zeros_like(delta[:1]), delta))
        return stability_terms(self.stability_cfg, command, motion[1:, :, 2], motion[1:, :, 23:25],
                               delta, self.dt)

    def sample_motor(self, motion, previous_q):
        # 复现末个 1 ms 子步的角度累加与差分，保留浮点舍入。
        current = previous_q + motion[:, self.motor_v] * .001
        delta = (current - previous_q + torch.pi).remainder(2 * torch.pi) - torch.pi
        return delta / .001, current

    def frame(self, motion, params, command, action, velocity=None):
        norm = self.cfg.normalization
        joints = expand_motion47_to_full64(motion)[:, self.motor_q]
        if velocity is None:
            velocity = motion[:, self.motor_v]
        return torch.cat((motion[:, 26:29] * norm.angular_velocity, self.gravity(motion),
                          command * self.scale, (joints - params[:, :6])[:, LEGS],
                          velocity * norm.joint_velocity, action), -1)

    def torque(self, motion, params, action, history):
        control = self.control
        joints = expand_motion47_to_full64(motion)[:, self.motor_q]
        speed = motion[:, self.motor_v]
        target = (params[:, :6] + control.leg_position_scale * action).clamp(
            self.reference - 3.14, self.reference + 3.14)
        torque = params[:, 6:12] * (target - joints) - params[:, 12:18] * speed
        delayed = causal_actions(params, action, history, legacy=self.support is None)[1][:, WHEELS]
        wheel = (delayed * control.wheel_velocity_scale).clamp(
            -control.max_wheel_velocity, control.max_wheel_velocity)
        ratio = control.wheel_stiffness / (control.wheel_stiffness + control.wheel_damping)
        torque[:, WHEELS] = params[:, 12:18][:, WHEELS] * (wheel * ratio - speed[:, WHEELS])
        return (torque * params[:, 18:24]).clamp(-self.limit, self.limit)

    def reward(self, before, motion, params, command, action, history, previous_vel, parking,
               velocity=None, dense_vx=0., dense_yaw=0.):
        full = expand_motion47_to_full64(motion)
        position, rotation, _, _ = self.fk(full[:, :25], full[:, 25:49])
        anchors = position[:, self.bodies] + quat_rotate(
            rotation[:, self.bodies], self.fk.jnt_pos[self.hips].expand(len(full), -1, -1))
        quat = motion[:, 3:7]
        linear = quat_apply_inverse(quat, (motion[:, :3] - before[:, :3]) / self.dt)
        if velocity is None:
            velocity = motion[:, self.motor_v]
        gravity = self.gravity(motion)
        safe = torch.where(gravity[:, 1:].norm(dim=-1, keepdim=True) < 1e-4,
                           self.down, gravity.clamp(-.9999999, .9999999))
        # 用独立张量复用 Walk 的奖励、停车计数和限幅，不写仿真器。
        data = SimpleNamespace(qpos=full[:, :25], xpos=position, xanchor=anchors)
        state = SimpleNamespace(
            env=SimpleNamespace(sim=SimpleNamespace(data=data)), cfg=self.cfg, dt=self.dt,
            robot=SimpleNamespace(data=SimpleNamespace(root_link_quat_w=quat)),
            hip_ids=[0, 1], wheel_ids=self.wheels, front_q=self.front_q, front_limits=self.front_limits,
            commands=command, linear=linear, angular=motion[:, 26:29], gravity=safe,
            height=motion[:, 2], velocity=velocity, acceleration=(previous_vel - velocity) / self.dt,
            posture_reward_profile=self.profile, damping_steps=parking.clone(),
            action=SimpleNamespace(raw_action=action, torques=self.torque(motion, params, action, history)),
            previous=history[:, :12].reshape(-1, 2, 6).transpose(1, 2), sums=linear.new_zeros(len(full), 2))
        if getattr(self.cfg, 'walk_parking_hip_hold', False):
            parking_damping.advance(state)
        reward, terms = FudanEnv.reward(state)
        if dense_vx or dense_yaw:
            reward = reward + dense_tracking(command, linear[:, 0], state.angular[:, 2], self.dt,
                                             dense_vx, dense_yaw)
        margins = torch.stack(((self.cfg.env.terminal_gravity_z - gravity[:, 2]) / .03,
                               (motion[:, 2] - .03) / .01, (1. - motion[:, 2]) / .05,
                               (12. - linear.norm(dim=-1)) / .5,
                               (30. - state.angular.norm(dim=-1)) / 2))
        survival = margins.sigmoid().prod(0)
        if self.support is not None:
            # 想象轨迹没有真实轮载。离地、穿地或机身/腿触地时保留恢复方向的梯度。
            shortage, clearance = self.support.measure(position, rotation, self.support_cfg)
            # 模仿原版 soft_termination，接近失败时保留梯度，触地后快速截断未来回报。
            safe_pose = (torch.sigmoid((motion[:, 2] - MIN_HEIGHT) / self.soft_height)
                         * torch.sigmoid((-gravity[:, 2] - TILT_COS) / .02)
                         * torch.sigmoid((clearance - .002) / .001))
            terms['support_loss'] = self.dt * self.support_cfg['loss_scale'] * shortage
            terms['termination'] = self.dt * self.support_cfg['termination_scale'] * (1. - safe_pose)
            reward = reward + terms['support_loss'] + terms['termination']
            survival = survival * safe_pose * (1. - .1 * shortage)
        return reward, terms, survival, state.damping_steps
