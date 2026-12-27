"""平地实测轮载与想象中的可微离地距离。"""
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

MIN_HEIGHT = .16  # 机身底面约 0.145 m，低位正常行驶的实测最小根高 0.175 m。
TILT_COS = .766  # 参考轮腿版约 40°。


def stability_terms(cfg, command, height, velocity_xy, load_delta, dt):
    # 采用参考版的指数和二次项。停车用水平速度的模，不能靠倒滑或侧滑得分。
    parking = (command[..., :2] == 0.).all(-1)
    speed_sq = velocity_xy.square().sum(-1)
    fine = -torch.expm1(-speed_sq / cfg['parking_width_m_s']**2)
    height_error = (height - command[..., 2]).clamp(-.15, .15)
    return dict(
        height_error=dt * cfg['height_error'] * height_error.square(),
        load_variation=dt * cfg['load_variation'] * load_delta.clamp(-.6, .6).square(),
        parking_speed=dt * parking * (cfg['parking_speed'] * fine
                                      + cfg['parking_speed_sq'] * speed_sq.clamp_max(.25)))


def ground_failure(force, weight, base_index):
    """[环境, 部件, 物理子步, xyz]。趴地不等起步宽限，轮子悬空另计时。"""
    base = force[:, base_index].norm(dim=-1).amax(1)
    other_support = (-force[..., 2]).clamp_min(0.).sum(1).amax(1)
    return (base > 1.) | (other_support > .2 * weight)


class WheelSupport:
    """逐毫秒计算 20 ms 轮载均值，起步 500 ms 后连续失载 100 ms 判失败。"""

    def __init__(self, num_envs, device):
        self.previous = torch.zeros(num_envs, 19, device=device)
        self.age = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.streak = torch.zeros_like(self.age)
        self.ticks = torch.arange(1, 11, device=device)

    def reset(self, ids):
        self.previous[ids] = 0.
        self.age[ids] = 0
        self.streak[ids] = 0

    def update(self, ratios):
        history = torch.cat((self.previous, ratios), 1)
        self.previous.copy_(history[:, -19:])
        low = history.unfold(1, 20, 1).mean(-1) < .8
        low &= self.age[:, None] + self.ticks >= 520
        self.age += 10
        # 记录本拍每个子步距离上次有效承重已经过去多少毫秒，不能漏掉拍中越界。
        reset = torch.where(low, -self.streak[:, None], self.ticks)
        duration = self.ticks - reset.cummax(1).values
        self.streak.copy_(duration[:, -1])
        return low.float().mean(1), duration.amax(1) >= 100


class SupportGeometry:
    """从本机碰撞网格取凸包顶点，用预测姿态估计最低点，不把它当作力传感器。"""

    def __init__(self, model, wheels, device):
        vertices = {}
        for i, body in enumerate(model.geom_bodyid):
            # mjlab 把地面挂在单独的 body 上，平面没有 mesh（dataid 为 -1）。
            if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH or not (
                    model.geom_contype[i] or model.geom_conaffinity[i]):
                continue
            mid = model.geom_dataid[i]
            start = model.mesh_vertadr[mid]
            points = model.mesh_vert[start:start + model.mesh_vertnum[mid]]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[i])
            vertices[body] = points[ConvexHull(points).vertices] @ rotation.reshape(3, 3).T + model.geom_pos[i]
        ids = wheels.tolist()
        self.bodies = ids + [i for i in vertices if i not in ids]
        size = max(map(len, vertices.values()))
        padded = [np.pad(vertices[i], ((0, size - len(vertices[i])), (0, 0)), mode='edge')
                  for i in self.bodies]
        self.points = torch.tensor(np.stack(padded), device=device, dtype=torch.float32).transpose(1, 2).contiguous()

    def measure(self, position, rotation, cfg):
        # 最低点在凸包上。按零件做批量矩阵乘，不展开整批网格副本。
        vertical = matrix_from_quat(rotation[:, self.bodies])[:, :, 2]
        offsets = torch.bmm(vertical.transpose(0, 1), self.points).amin(-1).T
        bottom = position[:, self.bodies, 2] + offsets
        wheel_error = bottom[:, :2].abs().amax(1) - cfg['wheel_tolerance_m']
        other_bottom = bottom[:, 2:].amin(1)
        other_error = cfg['nonwheel_clearance_m'] - other_bottom
        gap = torch.maximum(wheel_error, other_error).clamp_min(0.)
        return gap / (gap + cfg['soft_width_m']), other_bottom
