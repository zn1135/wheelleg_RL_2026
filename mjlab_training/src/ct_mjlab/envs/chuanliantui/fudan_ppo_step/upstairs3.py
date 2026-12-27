"""复旦「上台阶3」的双向金字塔楼梯和距离课程。沿用老车实体控制与历史。"""
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.utils.lab_api.math import quat_apply_yaw
from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg, TerrainGeometry, TerrainOutput
from mjlab.utils.spec_config import GeomCfg

from ..fudan_ppo_walk.fudan_ppo_walk import FudanEnv, make_env_cfg, reset_pose
from .config import TASK, SINGLE50_RECIPES, UPSTAIRS3_STOP50
from .terrain import PlatformCfg
from .env import randomize_step


@dataclass(kw_only=True)
class StairsCfg(SubTerrainCfg):
    heights: tuple
    up: bool
    tread: float
    count: int

    def function(self, difficulty, spec, rng):
        rise = self.heights[round(difficulty * (len(self.heights) - 1))]
        half = self.size[0] / 2
        body = spec.body('terrain')
        geoms = []

        def box(x, y, a, b, top):
            bottom = -1.
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, group=0,
                size=(a, b, (top-bottom)/2), pos=(x+half, y+half, (top+bottom)/2))
            geoms.append(TerrainGeometry(geom=geom))

        # 从中心向外走，凹形场地为上楼，凸形场地为下楼。
        sign = -1 if self.up else 1
        for i in range(self.count):
            r = half - i*self.tread
            w = self.tread/2
            for side in (-1, 1):
                box(side*(r-w), 0., w, r, sign*i*rise)
                box(0., side*(r-w), r-self.tread, w, sign*i*rise)
        center = half - self.count*self.tread
        z = sign*self.count*rise
        box(0., 0., center, center, z)
        return TerrainOutput(origin=np.array((half, half, z)), geometries=geoms)


def reset_stairs(env, env_ids):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    terrain = env.scene.terrain
    ids = terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
    origin = terrain.terrain_origins[ids]
    # 仅出生位置加偏移，升级距离仍从地形中心量起。
    terrain.env_origins[env_ids, :2] = origin[:, :2] + torch.empty_like(origin[:, :2]).uniform_(-1., 1.)
    reset_pose(env, env_ids)
    terrain.env_origins[env_ids] = origin


def stairs_physics(*, play, disturbances, task_cfg):
    cfg = make_env_cfg(play=play, disturbances=disturbances, task_cfg=task_cfg)
    step = task_cfg.step
    cfg.sim.nconmax, cfg.sim.njmax = 64, 256
    terrain = cfg.scene.terrain
    terrain.terrain_type = 'generator'
    terrain.max_init_terrain_level = step.start_level
    terrain.materials, terrain.textures = (), ()
    terrain.geoms = (GeomCfg(geom_names_expr=('.*',), friction=(1., .005, .0001)),)
    if step.version in SINGLE50_RECIPES:
        # 保留 make_env_cfg 的正向中心复位，所有环境共用一个台阶。
        tiles = {'up': PlatformCfg(mode='up', heights=step.heights, width=step.width, depth=step.depth,
                    approach_distance=(0.,step.approach_distance,0.), proportion=1.)}
    else:
        tiles = {str(j): StairsCfg(heights=step.heights, up=j < step.columns//2,
            tread=step.tread, count=step.count, proportion=1./step.columns) for j in range(step.columns)}
        cfg.events['reset_pose'] = EventTermCfg(func=reset_stairs, mode='reset')
    terrain.terrain_generator = TerrainGeneratorCfg(curriculum=True, border_width=step.border_width,
        size=step.patch_size, num_rows=len(step.heights), num_cols=step.columns, color_scheme='none',
        sub_terrains=tiles)
    cfg._step_randomized = not play
    cfg.events['fudan_randomization'] = EventTermCfg(func=randomize_step, mode='startup')
    cfg.scene.sensors = ()
    if step.version == UPSTAIRS3_STOP50:
        from mjlab.sensor import ContactMatch, ContactSensorCfg
        cfg.scene.sensors = (ContactSensorCfg(name='step_wheels',
            primary=ContactMatch(mode='body', pattern='^(lfwheel|rfwheel)$', entity='robot'),
            secondary=ContactMatch(mode='body', pattern='terrain'),
            fields=('found','force','normal','pos','tangent'), reduce='maxforce', num_slots=4, global_frame=True),)
    return cfg


class UpstairsEnv(FudanEnv):
    task_name = TASK
    physics_cfg_factory = staticmethod(stairs_physics)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.terrain = self.env.scene.terrain
        step = self.cfg.step
        if hasattr(step, 'up_forward_speed'):
            self.command_sampling.update(version=step.version, up_forward_speed=list(step.up_forward_speed),
                up_yaw_rate=step.up_yaw_rate, height_range=self.cfg.commands.height_range)
        if step.version == UPSTAIRS3_STOP50:
            self.landing_ticks = torch.zeros_like(self.episode_steps)
            self.crossed = torch.zeros_like(self.episode_steps, dtype=torch.bool)
            self.command_sampling.update(stop_after_support_s=step.landing_s,
                                         landing_clearance_m=step.landing_clearance_m)
        if step.version in SINGLE50_RECIPES:
            self.edge_x = self.terrain.env_origins[:, 0] + step.approach_distance
        else:
            axis = torch.arange(80, device=self.device)
            edge = torch.minimum(axis, 79-axis)
            steps = (torch.minimum(edge[:, None], edge[None, :]) // round(step.tread/.1)).clamp(max=step.count)
            signs = torch.where(torch.arange(step.columns, device=self.device) < step.columns//2, -1., 1.)
            rises = self.position.new_tensor(step.heights)
            tiles = rises[:, None, None, None] * signs[None, :, None, None] * steps
            self.grid = tiles.permute(0, 2, 1, 3).reshape(len(rises)*80, step.columns*80)
            self.corner = self.terrain.terrain_origins[0, 0, :2] - 4.
        xy = torch.cartesian_prod(torch.arange(-5, 6, device=self.device), torch.arange(-3, 4, device=self.device))
        self.scan_points = torch.nn.functional.pad(xy.float()*.1, (0,1)).repeat(self.num_envs,1)
        self._update_state()

    def _set_origins(self, ids):
        t = self.terrain
        t.env_origins[ids] = t.terrain_origins[t.terrain_levels[ids], t.terrain_types[ids]]

    def resample(self, ids):
        if hasattr(self, 'crossed'):
            ids = ids[~self.crossed[ids]]
        super().resample(ids)
        step = self.cfg.step
        if hasattr(step, 'up_forward_speed') and len(ids):
            # 复用原均匀随机数，下楼组和高度指令保持原采样。
            up = ids if step.version in SINGLE50_RECIPES else ids[self.terrain.terrain_types[ids] < step.columns//2]
            lo, hi = step.up_forward_speed
            fraction = (self.commands[up, 0] / self.speed_limit + 1.) * .5
            self.commands[up, 0] = lo + fraction*(hi-lo)
            self.commands[up, 1] = step.up_yaw_rate

    def reset_idx(self, ids):
        # 续训首拍 total_steps 已恢复，但新物理回合还没有行驶距离。
        finished = ids[self.episode_steps[ids] > 0]
        if self.cfg.step.curriculum and len(finished):
            distance = (self.position[finished, :2]-self.terrain.env_origins[finished, :2]).norm(dim=1)
            up = distance > self.cfg.step.patch_size[0]/2
            threshold = self.cfg.rewards.scales['tracking_lin_vel'] * .4
            down = ~up & (self.sums[finished, 0] / self.cfg.env.episode_length_s < threshold)
            self.terrain.update_env_origins(finished, up, down)
        if hasattr(self, 'crossed'):
            self.crossed[ids] = False
            self.landing_ticks[ids] = 0
        super().reset_idx(ids)

    def _update_state(self, ids=None):
        super()._update_state(ids)
        if not hasattr(self, 'terrain'):
            return
        if self.env.sim.wp_data.overflow.numpy().any():
            raise RuntimeError('Upstairs3 GPU capacity exceeded')
        # 复旦 _get_heights：机身朝向下 11×7 点，每点取当前格和正向两邻格的最低值。
        quat = self.robot.data.root_link_quat_w.repeat_interleave(77, dim=0)
        xy = quat_apply_yaw(quat, self.scan_points).view(self.num_envs, 77, 3)[:, :, :2]
        if self.cfg.step.version in SINGLE50_RECIPES:
            # 平行于 y 轴的唯一台阶，原三点取低与直接按 x 查高等价。
            above = self.position[:, None, 0]+xy[:, :, 0] >= self.edge_x[:, None]
            self.terrain_samples = above.float() * self.cfg.step.heights[0]
        else:
            x, y = ((self.position[:, None, :2]+xy-self.corner)/.1).floor().long().unbind(-1)
            nx, ny = self.grid.shape
            outside = (x < 0) | (y < 0) | (x >= nx-1) | (y >= ny-1)
            x, y = x.clamp(0, nx-2), y.clamp(0, ny-2)
            floor = torch.minimum(self.grid[x, y], torch.minimum(self.grid[x+1, y], self.grid[x, y+1]))
            self.terrain_samples = floor.masked_fill(outside, 0.)
        self.height = self.position[:, 2] - self.terrain_samples.mean(-1)

    def _landing_ready(self):
        cfg = self.cfg.step
        wheels = self.env.scene['step_wheels'].data
        shape = (self.num_envs, 2, 4)
        loaded = ((wheels.found.reshape(shape) > 0)
                  & (wheels.force.norm(dim=-1).reshape(shape) > cfg.contact_threshold_N)
                  & (wheels.normal[..., 2].reshape(shape).abs() > .7)
                  & ((wheels.pos[..., 2].reshape(shape) - cfg.heights[0]).abs() <= .015))
        x = self.env.sim.data.xpos[:, self.wheel_ids, 0]
        return (x.amin(1) > self.edge_x + cfg.landing_clearance_m) & loaded.any(-1).all(-1)

    def _advance_stop(self, ready):
        self.landing_ticks = torch.where(ready, self.landing_ticks + 1, 0)
        self.crossed |= self.landing_ticks >= round(self.cfg.step.landing_s / self.dt)
        self.commands[:, 0].masked_fill_(self.crossed, 0.)

    def reward(self):
        # 本拍按已送达指令评分，再切换下一拍的观测和历史，零速保持到复位。
        result = super().reward()
        if hasattr(self, 'crossed'):
            self._advance_stop(self._landing_ready())
        return result

    def observations(self):
        obs, critic = super().observations()
        norm = self.cfg.normalization
        critic[:, 46:123] = ((self.position[:, 2, None]-self.terrain_samples-norm.height_center)
                             .clamp(-1., 1.)*norm.height_scale)
        return obs, critic
