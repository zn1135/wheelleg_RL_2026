"""Frozen left-hip resistance measured with the gas spring removed."""
import hashlib
import json

import torch

from .gas_spring import TABLE_PATH


RESISTANCE_PATH = TABLE_PATH.with_name("left_hip_resistance.json")


def parameter_record():
    raw = RESISTANCE_PATH.read_bytes()
    return dict(profile=json.loads(raw)["profile"], sha256=hashlib.sha256(raw).hexdigest())


def interpolate(knots, values, length):
    length = length.clamp(knots[0], knots[-1]).contiguous()
    high = torch.searchsorted(knots, length).clamp(1, len(knots) - 1)
    low = high - 1
    fraction = (length - knots[low]) / (knots[high] - knots[low])
    return torch.lerp(values[low], values[high], fraction.reshape(-1, *([1] * (values.ndim - 1))))


class LeftHipResistance:
    def __init__(self, model, device, count, prefix="robot/"):
        profile = json.loads(RESISTANCE_PATH.read_text())
        tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
        self.dof_addresses = [int(model.joint(prefix + name).dofadr[0]) for name in ("lf0", "lf00")]
        self.length = tensor(profile["length_m"])
        self.magnitudes = [
            tensor([profile["directions"][direction][f"{hip}_coulomb_Nm"] for hip in ("front", "rear")]).T
            for direction in ("retract", "extend")
        ]
        self.map_length = tensor(profile["map_length_m"])
        self.torque_map = tensor(profile["h7_to_cad_torque"])
        self.viscous = tensor(profile["viscous_Nms_rad"])
        self.speed_scale = profile["velocity_smoothing_rad_s"]
        self.deadband = profile["length_rate_deadband_m_s"]
        self.extending = torch.zeros(count, dtype=torch.bool, device=device)

    def force(self, length, length_rate, cad_velocity):
        # 接近零腿长速度时保留上一方向，两髋阻力各自反向于关节速度。
        self.extending.copy_(torch.where(length_rate > self.deadband, True,
                                         torch.where(length_rate < -self.deadband, False, self.extending)))
        retract, extend = [interpolate(self.length, table, length) for table in self.magnitudes]
        amplitude = torch.where(self.extending[:, None], extend, retract)
        mapping = interpolate(self.map_length, self.torque_map, length)
        # 力矩和速度采用互为转置的变换，保证阻力在实际 CAD 髋轴上也只耗散能量。
        h7_velocity = torch.linalg.solve_ex(mapping.transpose(1, 2), cad_velocity.unsqueeze(-1)).result.squeeze(-1)
        h7_torque = -amplitude * torch.tanh(h7_velocity / self.speed_scale) - self.viscous * h7_velocity
        return (mapping @ h7_torque.unsqueeze(-1)).squeeze(-1)
