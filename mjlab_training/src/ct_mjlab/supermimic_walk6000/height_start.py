"""低速策略的内部参考状态。只读取 25 维观测，不访问仿真真值。"""
import torch

from ct_mjlab.wheel_odometry import WHEEL_ODOMETRY


def height_from_hips(obs):
    # 固定标定的串联腿闭链。角度相对 PD 中心，左右镜像，前后髋求差消除共同摆角。
    flex = ((obs[:, 9] - obs[:, 10] - obs[:, 11] + obs[:, 12]) * .25).clamp(0., .6)
    # 由 ResetGeometry.solve 在 0.1～0.6 rad 标定，减去复位离地余量。
    return ((.13479691 * flex - .05725852) * flex - .28684338) * flex + .33710113


class HeightStart:
    """真实采集与推理保存五拍速度参考及一个髋补偿，想象从回放中逐拍展开。"""

    def __init__(self, cfg):
        self.speed_step = cfg['acceleration_m_s2'] * .01 * 2.  # 10 ms 控制，vx 观测放大两倍。
        self.gain = cfg['height_gain'] * .01
        self.state = None

    def reset(self, done=None):
        if done is None:
            self.state = None
        elif self.state is not None:
            self.state = self.state.masked_fill(done[:, None], 0.)

    def advance(self, obs, previous, trim):
        # 外部指令和评分目标始终不变，只限制网络内部速度参考的每拍变化。
        target = obs[:, 6:7]
        vx = target.clamp(previous - self.speed_step, previous + self.speed_step)
        error = height_from_hips(obs)[:, None] - obs[:, 8:9] / 5.
        trim = (trim + self.gain * error.clamp(-.04, .04)).clamp(-.8, .95)
        return torch.cat((obs[:, :6], vx, obs[:, 7:]), 1), trim

    def prepare(self, obs, frames):
        if self.state is None:
            self.state = obs.new_zeros(len(obs), 6)
        private, trim = self.advance(obs, self.state[:, 4:5], self.state[:, 5:6])
        self.state = torch.cat((self.state[:, 1:5], private[:, 6:7], trim), 1)
        network_frames = frames.clone()
        network_frames[:, 6::25] = self.state[:, :5]
        return private, network_frames, trim

    @staticmethod
    def correct(action, trim):
        # 收腿时前后髋相反、左右腿镜像。两轮保持网络输出。
        left, right = action[:, :3], action[:, 3:]
        return torch.cat((left[:, :1] + trim, left[:, 1:2] - trim, left[:, 2:],
                          right[:, :1] - trim, right[:, 1:2] + trim, right[:, 2:]), 1)


class WheelFeedback(HeightStart):
    """仅用于冻结策略。由五帧轮速估算前速，不读机身真实速度。"""

    def __init__(self, cfg, *, limited):
        super().__init__(cfg)
        # v2 减小起步时积累的补偿，v1 保留已验证的原始行为。
        self.speed_gain, self.error_limit = (.85, .06) if limited else (1.2, .2)

    def reset(self, done=None):
        super().reset(done)
        if done is None:
            self.bias = None
        elif self.state is not None:
            self.bias = self.bias.masked_fill(done, 0.)

    def prepare(self, obs, frames):
        target = obs[:, 6] / 2.
        if self.state is None:
            self.bias = torch.zeros_like(target)
        else:
            # 直接换向时清除旧方向的补偿。
            self.bias = self.bias.masked_fill(target * self.state[:, 4] < 0., 0.)
        recent = frames.reshape(-1, 5, 25)
        # 两轮轴向相反，关节速度观测放大系数为 0.05。
        speed = (recent[:, :, 15] - recent[:, :, 18]).mean(1) * (.5 * WHEEL_ODOMETRY['radius_m'] / .05)
        error = target - speed
        moving = target.abs() > .05
        following = (target * speed > 0.) & (error.abs() < .28)
        delta = self.speed_gain * .01 * error.clamp(-self.error_limit, self.error_limit)
        self.bias = torch.where(moving, (self.bias + following * delta).clamp(-.2, .2), 0.)
        # 停车时清除巡航补偿，抑制轮子回摆，仍经过同一个起步限速器。
        brake = (-.2 * speed).clamp(-.08, .08)
        adjusted = obs.clone()
        adjusted[:, 6] = 2. * (target + torch.where(moving, self.bias, brake))
        return super().prepare(adjusted, frames)
