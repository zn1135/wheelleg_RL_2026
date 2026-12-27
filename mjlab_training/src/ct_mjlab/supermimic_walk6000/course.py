"""老车实测动力学上的多地形场地。策略只能看到原有 25 维观测。"""
import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg, TerrainGeometry, TerrainOutput
from mjlab.utils.spec_config import GeomCfg

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv, reset_pose
from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.playback.plant import verified_assets, verify_plant
from .env_adapter import Adapter
from .direct_can import DirectAction, TIMING, TAU, NOISE
from .support import ground_failure, TILT_COS, MIN_HEIGHT

# 每条路线在独立的物理世界内重复使用。统一向 +x 行驶，平地保留原无限平面。
TRACKS = ('flat', 'drop15', 'drop24', 'drop32', 'drop40', 'ramp10', 'ramp19',
          'stairs25', 'stairs40', 'bumps25', 'bumps40', 'bumps55', 'rough', 'bumps55_short', 'stairs40_bevel')
LANES = (0., 5., 10., 15., 20., 25., 30., -5., -10., -15., -20., -25., -30., 35., -35.)
APPROACH = 2.6
DROPS = (.15, .24, .32, .40)
WIDTH = 4.


def segments(track):
    """每段为表面起终点 x、起终高度。碰撞体和高度测量共享同一份定义。"""
    x = APPROACH
    if 1 <= track <= 4:
        z = DROPS[track - 1]
        yield -8., x, z, z
    elif track in (5, 6):
        z = 1.5 * math.tan(math.radians(10 if track == 5 else 19))
        yield x, x + 1.5, 0., z
        yield x + 1.5, x + 2.5, z, z
        yield x + 2.5, x + 4., z, 0.
    elif track in (7, 8, 14):
        rise = .025 if track == 7 else .04
        for i in range(1, 16):
            z = min(i, 16-i) * rise
            length = .72 if i == 8 else .24
            if track == 14:
                # 另设 8 cm 倒角对照，水平踏面仍逐级升高 4 cm。保留第 8 号直角台阶。
                yield x, x+.08, min(i-1,17-i)*rise, z
                yield x+.08, x+length, z, z
            else:
                yield x, x + length, z, z
            x += length
    elif track in (9, 10, 11, 13):
        z = .055 if track == 13 else (.025, .04, .055)[track-9]
        edge = .095 if track in (9,10,13) else .20
        for _ in range(4):
            yield x, x+edge, 0., z
            yield x+edge, x+edge+.06, z, z
            yield x+edge+.06, x+2*edge+.06, z, 0.
            x += 1.05
    elif track == 12:
        # 左右共用的非周期起伏，保留不同方向的折角。
        profile = (0, 20, 11, 31, 36, 14, 25, 7, 19, 43, 21, 11, 32, 18, 39, 9, 22, 0)
        for a, b in zip(profile, profile[1:]):
            yield x, x+.21, a/1000., b/1000.
            x += .21


@dataclass(kw_only=True)
class CourseGeometry(SubTerrainCfg):
    def function(self, difficulty, spec, rng):
        body = spec.body('terrain')
        floor = body.add_geom(name='terrain', type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0., 0., .1),
                              pos=(40., 40., 0.), group=0, friction=(1., .005, .0001))
        geoms = [TerrainGeometry(geom=floor)]
        for track, lane in enumerate(LANES):
            for j, (a, b, lo, hi) in enumerate(segments(track)):
                angle = math.atan2(hi-lo, b-a)
                # 斜面顶边与相邻面相接，底面埋入地下，不给机器人施加附加力。
                depth = .5 * (max(lo, hi) + .02) if lo == hi else .022
                pos = (40.+(a+b)*.5 + depth*math.sin(angle), 40.+lane, (lo+hi)*.5-depth*math.cos(angle))
                geom = body.add_geom(name=f'{TRACKS[track]}_{j}', type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(math.hypot(hi-lo, b-a)*.5, WIDTH*.5, depth), pos=pos,
                    quat=(math.cos(angle/2), 0., -math.sin(angle/2), 0.), group=0, friction=(1., .005, .0001))
                geoms.append(TerrainGeometry(geom=geom))
        return TerrainOutput(origin=np.array([40., 40., 0.]), geometries=geoms)


def height_table():
    axis = np.arange(-12000, 24001, dtype=np.float64) * .001
    z = np.zeros((len(TRACKS), len(axis)), np.float32)
    for i in range(len(TRACKS)):
        for a, b, lo, hi in segments(i):
            loc = (axis >= round(a, 5)) & (axis < round(b, 5))
            z[i, loc] = lo + (axis[loc]-a)/(b-a) * (hi-lo)
    return z


def reset_tracks(env, env_ids):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env.scene.terrain.env_origins[env_ids] = env.cfg._course_origins[env_ids]
    reset_pose(env, env_ids)


class CourseEnv(Adapter):
    def __init__(self, track, seed=71, *, training=False, plane=False, direct=False):
        self.track = track.long()
        self.plane = plane
        self.training_course = training
        self.assets = verified_assets('supermimic_walk6000')
        self.direct = direct
        if direct:
            self.assets['direct_can'] = TIMING
        self.profile = torch.as_tensor(height_table(), device=track.device)
        self.air_ticks = torch.zeros_like(track)
        self.allow_air = track != 0
        self.ready = False
        super().__init__(None, len(track), seed, str(track.device), 'clean', low_cmd=True,
                         evaluation_plant=self.assets['physical_plant'] | self.assets.get('direct_can',{}))
        self.enable_support(True)
        self.installed = verify_plant(self, self.assets)
        self.load = torch.ones_like(self.height)
        if direct and training:
            # 先读回名义物理，再仅在训练时按回合刷新时间常数。每个初始回合也需覆盖。
            self.action.cfg.hip_torque_tau_ms = TAU
            self.cfg.normalization.noise_scales = NOISE.copy()
            self.installed.update(tau_range_ms=TAU, noise_scales=NOISE, feedback_draws=36857)
            self.action.disturbances.draw()
            self.reset_rows(torch.ones_like(track,dtype=torch.bool))
        self.max_episode_length = 3600
        self.ready = True

    def physics_cfg_factory(self, **kwargs):
        if self.training_course:
            kwargs['task_cfg'].env.reset_velocity_range = [-.12, .12]
        cfg = super().physics_cfg_factory(**kwargs)
        if self.direct:
            cfg.actions['pd'].class_type = DirectAction
        if self.plane:
            if self.track.any():
                raise ValueError('Plane replay requires flat tracks')
            return cfg
        terrain = cfg.scene.terrain
        terrain.terrain_type = 'generator'
        terrain.materials, terrain.textures = (), ()
        terrain.geoms = (GeomCfg(geom_names_expr=('.*',), friction=(1., .005, .0001)),)
        terrain.terrain_generator = TerrainGeneratorCfg(seed=71, curriculum=True,
            size=(80., 80.), num_rows=1, num_cols=1, color_scheme='none',
            sub_terrains={'course': CourseGeometry()})
        y = self.profile.new_tensor(LANES)[self.track]
        cfg._course_origins = torch.stack((torch.zeros_like(y), y, self.profile[self.track, 12000]), 1)
        cfg.events['reset_pose'] = EventTermCfg(func=reset_tracks, mode='reset')
        return cfg

    def ground_at(self, x):
        ix = (x * 1000.).round().long().add(12000).clamp(0, self.profile.shape[1]-1)
        return self.profile[self.track.view(-1, *([1]*(x.ndim-1))), ix]

    def _update_state(self, ids=None):
        super()._update_state(ids)
        if not self.plane:
            # 高台边缘用轮轴所在处的地形高度，不能把落差算成腿长或从机身高度扣掉两次。
            wheel_x = self.env.sim.data.xpos[:, self.wheel_ids, 0]
            height = self.position[:, 2] - self.ground_at(wheel_x).mean(1)
            if ids is None:
                self.height = height
            else:
                self.height[ids] = height[ids]

    def measurement(self):
        pos = self.env.sim.data.xpos[:, self.wheel_ids]
        gap = pos[:, :, 2] - .06 - self.ground_at(pos[:, :, 0])
        return gap

    def reward(self):
        # 监督回报由实际轨迹与可微预测共用的目标函数计算。
        if self.ready:
            force = self.env.scene['wheel_contact'].data.force_history
            ratios = -force[..., 2].sum(1).flip(1) / self.weight[:, None]
            self.load = ratios.mean(1)
            contact = self.env.scene['undesired_contact'].data.force_history
            self.grounded = ground_failure(contact, self.weight, self.base_index)
            _, sustained = self.support.update(ratios)
            self.air_ticks = torch.where(self.load < .1, self.air_ticks + 1, 0)
            # 只在跳跃窗口和地形路线上区分正常腾空。碰地、翻倒始终当拍失败。
            self.unloaded = (sustained & ~self.allow_air) | (self.air_ticks > 75)
            self.failed = self.grounded | self.unloaded | (self.height < MIN_HEIGHT) | (-self.gravity[:, 2] < TILT_COS)
        return self.height.new_zeros(self.num_envs), {}

    def reset_idx(self, ids):
        super().reset_idx(ids)
        self.air_ticks[ids] = 0

    def reset_rows(self, done):
        ids = done.nonzero().flatten()
        if len(ids):
            self.reset_idx(ids)
            obs, _ = self.observations()
            self.obs[ids] = obs[ids]
            self.history[ids] = obs[ids].repeat(1, 5)
            self._history_needs_fill[ids] = False
            self.frames = self.history
            self.load[ids] = 1.
            self.action_history[ids] = 0.

    def set_command(self, cmd):
        update_evaluation_commands(self, cmd, self.obs)

    def transition(self, action, flight):
        self.allow_air = ((self.track != 0) & (self.position[:,0] > APPROACH-.4)
                          & (self.position[:,0] < 7.3)) | flight
        if self.direct and self.training_course:
            self.action.disturbances.draw()
        self.obs, _, _, done, extras, self.frames = FudanEnv.step(self, action, auto_reset=False, resample=False)
        if not torch.equal(action, self.action.raw_action):
            raise RuntimeError('Motor request differs from recorded action')
        return done | self.failed
