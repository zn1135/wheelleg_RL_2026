"""Intel RealSense D430 在 mjlab 中的可配置传感器与 Real-to-Sim 退化模块。

设计目标：
1. 不改动 chuanliantui.xml：相机安装位置/角度通过 D430MountCfg 参数化注入，
   以后更换支架或调整安装位时只需修改 pos_m / roll_deg / pitch_deg / yaw_deg
   （或直接加载 d430_calibrate.py extrinsics 生成的 extrinsics.json）。
2. 直接复用 mjlab 原生 RayCastSensorCfg，支持 GPU 大批量并行训练。
3. 真机与仿真共用同一套 preprocess_depth() 后处理逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

DEFAULT_PROFILE_PATH = Path(__file__).with_name("d430_profile.json")


def load_d430_profile(path: str | Path | None = None) -> dict[str, Any]:
    """读取 D430 辨识档案（内参、基线、噪声曲线、默认退化与安装预设）。"""
    profile_path = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    return json.loads(profile_path.read_text(encoding="utf-8"))


def _rpy_deg_to_rot_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float, device: str) -> torch.Tensor:
    """ZYX 欧拉角转 3x3 旋转矩阵；右手系 (+X前, +Y左, +Z上)，pitch>0 表示低头。"""
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], device=device, dtype=torch.float32)
    Ry = torch.tensor([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], device=device, dtype=torch.float32)
    Rz = torch.tensor([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
    return Rz @ Ry @ Rx


@dataclass
class D430MountCfg:
    """D430 相对机器人 base_link 的安装位姿（单位：米 / 度）。

    约定（base_link 右手系）：+X 向前，+Y 向左，+Z 向上。
    当 roll=pitch=yaw=0 时，相机光轴指向 +X（水平前视），画面右侧为 -Y，画面下方为 -Z。
    pitch_deg > 0 表示相机低头向下看（例如 30.0 表示向下俯仰 30°）。
    """

    pos_m: tuple[float, float, float] = (0.19853, 0.0, 0.0)
    roll_deg: float = 0.0
    pitch_deg: float = 10.0
    yaw_deg: float = 0.0
    # 外参随机化范围（用于训练时抗支架装配公差、震动和拆装换位；评估时设为 0）
    pos_jitter_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy_jitter_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def cad_measured(cls) -> D430MountCfg:
        """CAD 实测装车位（源自 base-camera-01.urdf）：前探 +0.199m, Z≈0.00m, 低头 10°。"""
        return cls(pos_m=(0.19853, 0.0, 0.0), roll_deg=0.0, pitch_deg=10.0, yaw_deg=0.0)

    def sample_jittered(self, rng: Any | None = None) -> D430MountCfg:
        """在当前名义外参附近按均匀分布采样一组带抖动的安装位姿。"""
        import random

        r = rng if rng is not None else random
        return D430MountCfg(
            pos_m=tuple(
                float(p + (r.uniform(-j, j) if j > 0 else 0.0))
                for p, j in zip(self.pos_m, self.pos_jitter_m)
            ),
            roll_deg=float(self.roll_deg + (r.uniform(-self.rpy_jitter_deg[0], self.rpy_jitter_deg[0]) if self.rpy_jitter_deg[0] > 0 else 0.0)),
            pitch_deg=float(self.pitch_deg + (r.uniform(-self.rpy_jitter_deg[1], self.rpy_jitter_deg[1]) if self.rpy_jitter_deg[1] > 0 else 0.0)),
            yaw_deg=float(self.yaw_deg + (r.uniform(-self.rpy_jitter_deg[2], self.rpy_jitter_deg[2]) if self.rpy_jitter_deg[2] > 0 else 0.0)),
            pos_jitter_m=self.pos_jitter_m,
            rpy_jitter_deg=self.rpy_jitter_deg,
        )

    def with_randomization(
        self,
        pos_jitter_m: tuple[float, float, float] = (0.01, 0.01, 0.01),
        rpy_jitter_deg: tuple[float, float, float] = (2.0, 3.0, 2.0),
    ) -> D430MountCfg:
        """返回开启外参随机化后的副本（默认位置 ±1 cm，姿态 roll/pitch/yaw ±2°/±3°/±2°）。"""
        return D430MountCfg(
            pos_m=self.pos_m,
            roll_deg=self.roll_deg,
            pitch_deg=self.pitch_deg,
            yaw_deg=self.yaw_deg,
            pos_jitter_m=pos_jitter_m,
            rpy_jitter_deg=rpy_jitter_deg,
        )

    @classmethod
    def front_top_recommended(cls) -> D430MountCfg:
        """首选：前装甲板正上方横梁居中略前探，低头 30°。"""
        return cls(pos_m=(0.22, 0.0, 0.13), roll_deg=0.0, pitch_deg=30.0, yaw_deg=0.0)

    @classmethod
    def front_bottom_backup(cls) -> D430MountCfg:
        """备选：前装甲板正下方两辅助小轮中间（仅云台干涉上方时使用）。"""
        return cls(pos_m=(0.24, 0.0, -0.09), roll_deg=0.0, pitch_deg=10.0, yaw_deg=0.0)

    @classmethod
    def from_profile_preset(cls, name: str = "cad_measured", path: str | Path | None = None) -> D430MountCfg:
        preset = load_d430_profile(path)["mount_presets_base_link"][name]
        return cls(
            pos_m=tuple(float(v) for v in preset["pos_m"]),
            roll_deg=float(preset["roll_deg"]),
            pitch_deg=float(preset["pitch_deg"]),
            yaw_deg=float(preset["yaw_deg"]),
        )

    @classmethod
    def from_extrinsics_json(cls, path: str | Path) -> D430MountCfg:
        """从 scripts/d430_calibrate.py extrinsics 的输出直接加载实测外参。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        pos = data["cam_in_base_pos_m"]
        rpy = data["cam_in_base_rpy_deg"]
        return cls(
            pos_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            roll_deg=float(rpy[0]),
            pitch_deg=float(rpy[1]),
            yaw_deg=float(rpy[2]),
        )


@dataclass
class D430DegradationCfg:
    """D430 Real-to-Sim 退化与预处理参数（默认读取 d430_profile.json）。"""

    z_min_m: float = 0.25
    z_max_m: float = 2.50
    left_blind_zone_fraction: float = 0.07
    noise_a: float = 0.0045
    noise_b: float = 0.0
    noise_c: float = 0.0002
    scale_jitter_range: tuple[float, float] = (0.98, 1.02)
    bias_jitter_m_range: tuple[float, float] = (-0.01, 0.01)
    random_hole_prob: float = 0.015
    edge_gradient_threshold_m: float = 0.08
    edge_hole_prob: float = 0.25
    invalid_fill_value: float = 0.0
    normalize_to_unit: bool = True

    @classmethod
    def from_profile(cls, path: str | Path | None = None) -> D430DegradationCfg:
        prof = load_d430_profile(path)
        nm = prof["noise_model_quadratic"]
        dd = prof["default_degradation"]
        return cls(
            z_min_m=float(dd["z_min_m"]),
            z_max_m=float(dd["z_max_m"]),
            left_blind_zone_fraction=float(dd["left_blind_zone_fraction"]),
            noise_a=float(nm["a"]),
            noise_b=float(nm["b"]),
            noise_c=float(nm["c"]),
            scale_jitter_range=tuple(float(v) for v in dd["scale_jitter_range"]),
            bias_jitter_m_range=tuple(float(v) for v in dd["bias_jitter_m_range"]),
            random_hole_prob=float(dd["random_hole_prob"]),
            edge_gradient_threshold_m=float(dd["edge_gradient_threshold_m"]),
            edge_hole_prob=float(dd["edge_hole_prob"]),
        )


@dataclass
class D430CameraPatternCfg:
    """可直接传给 mjlab.sensor.RayCastSensorCfg(pattern=...) 的 D430 针孔射线模式。

    内部把 D430 光学系 (+X右, +Y下, +Z前) 的射线直接变换到 base_link 坐标系，
    因此不需要在 chuanliantui.xml 中硬编码相机 site，修改 mount 即可自由换位。
    """

    width: int = 48
    height: int = 27
    hfov_deg: float = 90.35160490673464
    vfov_deg: float = 59.324931083439644
    mount: D430MountCfg = field(default_factory=D430MountCfg.cad_measured)

    @classmethod
    def from_profile(
        cls,
        *,
        width: int = 48,
        height: int = 27,
        mount: D430MountCfg | None = None,
        profile_path: str | Path | None = None,
    ) -> D430CameraPatternCfg:
        intr = load_d430_profile(profile_path)["factory_intrinsics_848x480"]
        return cls(
            width=width,
            height=height,
            hfov_deg=float(intr["hfov_deg"]),
            vfov_deg=float(intr["vfov_deg"]),
            mount=mount if mount is not None else D430MountCfg.cad_measured(),
        )

    def generate_rays(self, mj_model=None, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        del mj_model
        # 图像网格：u 向右 [-1, 1]，v 向下 [-1, 1]
        u = torch.linspace(-1.0, 1.0, self.width, device=device, dtype=torch.float32)
        v = torch.linspace(-1.0, 1.0, self.height, device=device, dtype=torch.float32)
        grid_u, grid_v = torch.meshgrid(u, v, indexing="xy")

        tan_h = math.tan(math.radians(self.hfov_deg) * 0.5)
        tan_v = math.tan(math.radians(self.vfov_deg) * 0.5)

        # 相机光学系：+Z 前, +X 右, +Y 下
        opt_x = grid_u.reshape(-1) * tan_h
        opt_y = grid_v.reshape(-1) * tan_v
        opt_z = torch.ones_like(opt_x)
        dirs_opt = torch.stack([opt_x, opt_y, opt_z], dim=1)
        dirs_opt = dirs_opt / dirs_opt.norm(dim=1, keepdim=True)

        # 光学系 -> 零姿态 base_link (+X前, +Y左, +Z上)
        R_opt_to_base0 = torch.tensor(
            [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            device=device,
            dtype=torch.float32,
        )
        R_mount = _rpy_deg_to_rot_matrix(
            self.mount.roll_deg, self.mount.pitch_deg, self.mount.yaw_deg, device=device
        )
        dirs_base = dirs_opt @ (R_mount @ R_opt_to_base0).T

        origin = torch.tensor(self.mount.pos_m, device=device, dtype=torch.float32)
        offsets = origin.unsqueeze(0).expand(dirs_base.shape[0], 3).contiguous()
        return offsets, dirs_base.contiguous()


def make_d430_raycast_sensor_cfg(
    *,
    name: str = "d430_depth",
    width: int = 48,
    height: int = 27,
    max_distance: float = 2.8,
    mount: D430MountCfg | None = None,
    profile_path: str | Path | None = None,
    body_name: str = "base_link",
    entity: str = "robot",
    include_geom_groups: tuple[int, ...] = (0,),
    debug_vis: bool = False,
):
    """构建可直接加入 SceneCfg.sensors 的 D430 RayCastSensorCfg。"""
    from mjlab.sensor import ObjRef, RayCastSensorCfg

    pattern = D430CameraPatternCfg.from_profile(
        width=width, height=height, mount=mount, profile_path=profile_path
    )
    return RayCastSensorCfg(
        name=name,
        frame=ObjRef(type="body", name=body_name, entity=entity),
        pattern=pattern,
        ray_alignment="base",
        max_distance=max_distance,
        exclude_parent_body=True,
        include_geom_groups=include_geom_groups,
        debug_vis=debug_vis,
    )


class D430DepthProcessor(nn.Module):
    """GPU 批量 D430 退化模拟 + 真机/仿真共用深度预处理。"""

    def __init__(self, height: int = 27, width: int = 48, cfg: D430DegradationCfg | None = None):
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.cfg = cfg if cfg is not None else D430DegradationCfg.from_profile()

    def preprocess_depth(self, depth_m: torch.Tensor) -> torch.Tensor:
        """真机与仿真共用后处理：左侧盲区置空 -> 量程截断 -> 可选归一化到 [0, 1]。

        输入形状: [B, H, W] 或 [B, H*W]（米，<=0 或 NaN 视为空洞）。
        """
        single = depth_m.ndim == 2 and depth_m.shape == (self.height, self.width)
        x = depth_m.unsqueeze(0) if single else depth_m
        x = x.reshape(-1, self.height, self.width)
        x = torch.nan_to_num(x, nan=0.0, posinf=self.cfg.z_max_m, neginf=0.0)

        blind_cols = int(round(self.width * self.cfg.left_blind_zone_fraction))
        valid = (x >= self.cfg.z_min_m) & (x <= self.cfg.z_max_m)
        if blind_cols > 0:
            valid = valid.clone()
            valid[:, :, :blind_cols] = False

        x = torch.clamp(x, self.cfg.z_min_m, self.cfg.z_max_m)
        if self.cfg.normalize_to_unit:
            span = max(1e-6, self.cfg.z_max_m - self.cfg.z_min_m)
            out = (x - self.cfg.z_min_m) / span
        else:
            out = x
        out = torch.where(valid, out, torch.full_like(out, self.cfg.invalid_fill_value))
        return out.squeeze(0) if single else out

    @torch.no_grad()
    def simulate_degradation(
        self,
        ideal_depth_m: torch.Tensor,
        *,
        scale: torch.Tensor | None = None,
        bias_m: torch.Tensor | None = None,
        extrinsic_shift_px: tuple[int, int] | None = None,
        max_shift_px: tuple[int, int] = (2, 2),
        apply_extrinsic_jitter: bool = False,
    ) -> torch.Tensor:
        """在理想仿真深度 [B, H, W] 或 [B, H*W] 上叠加 D430 退化再走共用后处理。

        apply_extrinsic_jitter=True 时，会对每个环境独立做像素级小幅平移
        （等效于 pitch/yaw 约 ±2°~±3° 的快速 GPU 外参抖动，4096 环境零额外射线开销）。
        """
        x = ideal_depth_m.reshape(-1, self.height, self.width).clone()
        bsz = x.shape[0]
        device, dtype = x.device, x.dtype

        if apply_extrinsic_jitter:
            max_dy, max_dx = int(max_shift_px[0]), int(max_shift_px[1])
            if extrinsic_shift_px is not None:
                dy_vals = torch.full((bsz,), int(extrinsic_shift_px[0]), device=device, dtype=torch.long)
                dx_vals = torch.full((bsz,), int(extrinsic_shift_px[1]), device=device, dtype=torch.long)
            else:
                dy_vals = torch.randint(-max_dy, max_dy + 1, (bsz,), device=device) if max_dy > 0 else torch.zeros(bsz, dtype=torch.long, device=device)
                dx_vals = torch.randint(-max_dx, max_dx + 1, (bsz,), device=device) if max_dx > 0 else torch.zeros(bsz, dtype=torch.long, device=device)
            ys = torch.arange(self.height, device=device).view(1, self.height, 1) - dy_vals.view(bsz, 1, 1)
            xs = torch.arange(self.width, device=device).view(1, 1, self.width) - dx_vals.view(bsz, 1, 1)
            ys = ys.clamp(0, self.height - 1).expand(bsz, self.height, self.width)
            xs = xs.clamp(0, self.width - 1).expand(bsz, self.height, self.width)
            b_idx = torch.arange(bsz, device=device).view(bsz, 1, 1).expand(bsz, self.height, self.width)
            x = x[b_idx, ys, xs]

        if scale is None:
            lo, hi = self.cfg.scale_jitter_range
            scale = torch.empty((bsz, 1, 1), device=device, dtype=dtype).uniform_(lo, hi)
        if bias_m is None:
            lo, hi = self.cfg.bias_jitter_m_range
            bias_m = torch.empty((bsz, 1, 1), device=device, dtype=dtype).uniform_(lo, hi)

        valid_in = torch.isfinite(x) & (x >= self.cfg.z_min_m) & (x <= self.cfg.z_max_m)
        x = torch.where(valid_in, x, torch.zeros_like(x))

        # 1. 比例漂移 + 零偏 + 二次距离噪声 sigma_z(Z) = a*Z^2 + b*Z + c
        sigma = (self.cfg.noise_a * (x * x) + self.cfg.noise_b * x + self.cfg.noise_c).clamp_min(0.0)
        x = scale * x + bias_m + torch.randn_like(x) * sigma

        # 2. 边缘梯度空洞
        if self.cfg.edge_hole_prob > 0.0:
            gx = torch.zeros_like(x)
            gy = torch.zeros_like(x)
            gx[:, :, 1:] = (x[:, :, 1:] - x[:, :, :-1]).abs()
            gy[:, 1:, :] = (x[:, 1:, :] - x[:, :-1, :]).abs()
            is_edge = (gx > self.cfg.edge_gradient_threshold_m) | (gy > self.cfg.edge_gradient_threshold_m)
            drop_edge = is_edge & (torch.rand_like(x) < self.cfg.edge_hole_prob)
            valid_in = valid_in & (~drop_edge)

        # 3. 随机空洞
        if self.cfg.random_hole_prob > 0.0:
            valid_in = valid_in & (torch.rand_like(x) >= self.cfg.random_hole_prob)

        x = torch.where(valid_in, x, torch.zeros_like(x))
        return self.preprocess_depth(x)


@dataclass
class D430SensorCfg:
    """挂入任务配置（如 cfg.step.d430）的一体化 D430 参数。"""

    enabled: bool = True
    name: str = "d430_depth"
    width: int = 48
    height: int = 27
    max_distance: float = 2.8
    mount: D430MountCfg = field(default_factory=D430MountCfg.cad_measured)
    profile_path: str | None = None
    frame_hold_steps_range: tuple[int, int] = (2, 3)
    delay_steps_range: tuple[int, int] = (2, 5)
    apply_extrinsic_jitter: bool = True
    extrinsic_shift_px: tuple[int, int] = (2, 2)
    include_geom_groups: tuple[int, ...] = (0,)
    debug_vis: bool = False


class D430AsyncBuffer:
    """模拟 D430 的 30 Hz 异步出帧保持 + 每环境独立传输延迟队列。"""

    def __init__(
        self,
        num_envs: int,
        height: int,
        width: int,
        *,
        device: str | torch.device = "cuda:0",
        hold_steps_range: tuple[int, int] = (2, 3),
        delay_steps_range: tuple[int, int] = (2, 5),
        randomized: bool = True,
    ):
        self.num_envs = int(num_envs)
        self.height = int(height)
        self.width = int(width)
        self.device = torch.device(device)
        self.hold_range = (max(1, int(hold_steps_range[0])), max(1, int(hold_steps_range[1])))
        self.delay_range = (max(0, int(delay_steps_range[0])), max(0, int(delay_steps_range[1])))
        self.randomized = bool(randomized)
        self.buf_len = self.delay_range[1] + 1

        self.ring = torch.zeros((self.num_envs, self.buf_len, self.height, self.width), device=self.device)
        self.last_sampled = torch.zeros((self.num_envs, self.height, self.width), device=self.device)
        self.head = 0
        self.ticks_until_refresh = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._env_idx = torch.arange(self.num_envs, device=self.device)
        self.reset(self._env_idx)

    def _sample_hold(self, count: int) -> torch.Tensor:
        lo, hi = self.hold_range
        if not self.randomized or lo == hi:
            return torch.full((count,), round(0.5 * (lo + hi)), dtype=torch.long, device=self.device)
        return torch.randint(lo, hi + 1, (count,), dtype=torch.long, device=self.device)

    def _sample_delay(self, count: int) -> torch.Tensor:
        lo, hi = self.delay_range
        if not self.randomized or lo == hi:
            return torch.full((count,), round(0.5 * (lo + hi)), dtype=torch.long, device=self.device)
        return torch.randint(lo, hi + 1, (count,), dtype=torch.long, device=self.device)

    def reset(self, env_ids: torch.Tensor, initial_frame: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        self.delay_steps[env_ids] = self._sample_delay(len(env_ids))
        self.ticks_until_refresh[env_ids] = self._sample_hold(len(env_ids))
        if initial_frame is None:
            self.last_sampled[env_ids] = 0.0
            self.ring[env_ids] = 0.0
        else:
            f = initial_frame.reshape(len(env_ids), self.height, self.width)
            self.last_sampled[env_ids] = f
            self.ring[env_ids] = f.unsqueeze(1).expand(-1, self.buf_len, -1, -1)

    def step(self, new_frame: torch.Tensor) -> torch.Tensor:
        frame = new_frame.reshape(self.num_envs, self.height, self.width)
        refresh = self.ticks_until_refresh <= 0
        if refresh.any():
            r_ids = refresh.nonzero().flatten()
            self.last_sampled[r_ids] = frame[r_ids]
            self.ticks_until_refresh[r_ids] = self._sample_hold(len(r_ids))
        self.ticks_until_refresh -= 1
        self.head = (self.head + 1) % self.buf_len
        self.ring[:, self.head] = self.last_sampled
        read_idx = (self.head - self.delay_steps) % self.buf_len
        return self.ring[self._env_idx, read_idx]
