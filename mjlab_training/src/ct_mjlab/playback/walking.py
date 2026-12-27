"""One flat-ground GPU rollout shared by the viewer and motion recorder."""
from importlib import import_module
import math
from types import SimpleNamespace

import torch

from ct_mjlab.envs import WHEELLEG_TASKS, task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import wheel_physics
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import DEMO_SEGMENTS, configure_height_range
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import timing_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import configure_checkpoint_response, response_record
from ct_mjlab.fudan_ppo_walk.contract import CONTRACT, RESET_CONTRACT, RESET_V2_CONTRACT, make_network
from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from .plant import OLD, verified_assets, verify_plant
from .flat import save_initial, velocity_ramp, ramp_command

WALK = 'fudan_ppo_walk'
STAGE2 = 'supermimic_walk6000'
WALKS = (WALK, *WHEELLEG_TASKS, STAGE2)


def check_checkpoint(task, saved):
    if task in WHEELLEG_TASKS:
        runner = import_module('ct_mjlab.envs.2027_wheelleg.runner')
        if (saved.get('task') != task or saved.get('contract') != runner.CONTRACTS[task]
                or saved.get('robot') != runner.robot_record(task)):
            raise ValueError('Playback checkpoint does not match the 2027 robot or assembly')
    elif task == STAGE2:
        if not str(saved.get('contract', '')).startswith('walk6000-supermimic-'):
            raise ValueError('Expected a SuperMimic Walk6000 actor')
        return
    elif saved.get('task', WALK) != WALK or saved.get('contract') != CONTRACT:
        raise ValueError('Walk checkpoint task mismatch')
    if saved.get('reset_contract') not in (RESET_CONTRACT, RESET_V2_CONTRACT):
        raise ValueError('Incompatible Walk reset/history version')


def fixed_config(cfg, saved, assets, *, direct_can=False):
    timing = saved['control_timing']
    if timing['policy_dt'] != .01 or timing['physics_dt'] not in (.001, .002):
        raise ValueError('Unsupported physics or policy period')
    cfg.sim.dt = timing['physics_dt']
    cfg.reset_contract = saved['reset_contract']
    cfg.control = SimpleNamespace(**saved['control'])
    if timing_record(cfg) != saved['control_timing']:
        raise ValueError('Inconsistent checkpoint decimation')
    if assets['robot'] == OLD:
        from ct_mjlab.envs.chuanliantui.direct_can import TIMING, checkpoint_uses_direct
        if checkpoint_uses_direct(saved) or direct_can:
            if (timing['physics_dt'],timing['pd_dt'],timing['policy_dt']) != (.001,.005,.01):
                raise ValueError('Incompatible direct CAN clock')
            assets['direct_can'] = TIMING
        cfg.evaluation_plant = assets['physical_plant'] | assets.get('direct_can', {})
        configure_checkpoint_response(cfg, saved)
        if (cfg.sim.dt != .001 or cfg.sim.wheel_model != wheel_physics.FITTED_G1_SYMMETRIC
                or response_record(cfg) != saved['wheel_response']):
            raise ValueError('Identified playback requires the fitted G1 wheel model')
    else:
        # 2027 两种组合使用自己的轮轴、气弹簧和左髋阻力模型。
        if saved['physical_wheel_model']['model_sha256'] != assets['mjcf_sha256']:
            raise ValueError('Wrong wheel assembly')
        for key in ('delay_ms_range', 'sensor_delay_ms_range'):
            lo, hi = saved['training_randomization']['domain'][key]
            setattr(cfg.domain_rand, key, [(lo + hi) * .5] * 2)
    cfg.env.reset_velocity_range = [0., 0.]
    cfg.normalization.noise_scales = [0.] * 25


def flat_cases(heights, speed, yaw, demo_segments=DEMO_SEGMENTS):
    """Fixed commands only. No mixed seeds or legacy full-height cases."""
    rows = []
    def add(name, parts):
        segments = []
        start = 0.
        for duration, vx, wz, h in parts:
            segments.append(dict(start=round(start, 6), duration=duration, command=[vx, wz, h]))
            start += duration
        rows.append(dict(id=name, category=name.split('_')[0] if not name.startswith('stop_')
                         else '_'.join(name.split('_')[:2]), duration=round(start, 6), segments=segments))

    # 同一段切换时间表供实况与采集调用，速度不越过这台车的指令范围。
    add('demo', [(count * .01, max(-speed, min(speed, vx)), max(-yaw, min(yaw, wz)), heights[0])
                 for count, vx, wz in demo_segments])
    for h in heights:
        add(f'zero_{h:g}', [(7., 0., 0., h)])
        for sign, name in ((1, 'forward'), (-1, 'backward')):
            for v in sorted({min(.25, speed), min(2., speed), speed}):
                add(f'{name}_{v:g}_{h:g}', [(7., sign*v, 0., h)])
            add(f'spin_{sign}_{h:g}', [(7., 0., sign*yaw, h)])
            for angle in (-min(1., yaw), min(1., yaw)):
                add(f'turn_{sign}_{angle:g}_{h:g}', [(7., sign*min(1., speed), angle, h)])
            add(f'stop_{name}_{h:g}', [(7., sign*min(1., speed), 0., h), (8., 0., 0., h)])
    for v in (0., min(1., speed)):
        add(f'height_{v:g}', [(7., v, 0., h) for h in (heights[0], heights[-1], heights[1], heights[0])])
    return rows


class Walk:
    save_initial = save_initial

    def __init__(self, task, path, saved, device, *, direct_can=False):
        check_checkpoint(task, saved)
        self.task = task
        self.device = device
        self.assets = verified_assets(task)
        self.cfg = self.ppo = None
        sampling = {}
        self.course = False
        if task == STAGE2:
            from ct_mjlab.supermimic_walk6000.env_adapter import walk_config
            from ct_mjlab.supermimic_walk6000.stage2 import evaluation_actor
            from ct_mjlab.supermimic_walk6000 import terrain_policy
            self.course = saved['contract'] in (terrain_policy.CONTRACT, terrain_policy.PARKING_CONTRACT, terrain_policy.DIRECT_CONTRACT)
            if self.course:
                self.policy = terrain_policy.load_policy(path, device)
                # 匹配录制早于环境创建。使用 load_policy 已核对过的完整资产和直连时序。
                self.assets = saved['assets']
                self.low_cmd = True
            else:
                self.policy = evaluation_actor(path, device)
                self.low_cmd = bool(saved['args'].get('clean_low_cmd'))
            self.cfg = walk_config(None, low_cmd=self.low_cmd)
        else:
            cfg, self.ppo = task_registry.get_cfgs(task, play=True)
            fixed_config(cfg, saved, self.assets, direct_can=direct_can)
            if task == WALK:
                sampling = saved.get('command_sampling', {})
                if sampling.get('version') == 'fudan-short-stop-v1':
                    cfg.commands.yaw_range = list(sampling['yaw_range'])
                configure_height_range(cfg, sampling.get('height_range'))
                if sampling.get('parking_heights') and not sampling.get('height_range'):
                    heights = list(sampling['parking_heights'])
                    lo, hi = cfg.commands.height_range
                    cfg.commands.height_range = [min(lo, min(heights)), max(hi, max(heights))]
                    cfg.commands.parking_heights = heights
            self.cfg = cfg
            self.policy = make_network(self.ppo).to(device).eval()
            self.policy.load_state_dict(saved['model_state_dict'], strict=True)
        self.speed = self.cfg.commands.velocity_max
        self.vx_accel_limit = sampling.get('vx_accel_limit')
        if self.vx_accel_limit is not None and not 0. < self.vx_accel_limit < math.inf:
            raise ValueError('Invalid Walk command acceleration in checkpoint')
        yaw_cap = 3. if sampling.get('version') == 'fudan-short-stop-v1' else 2.
        self.yaw = min(yaw_cap, max(abs(x) for x in self.cfg.commands.yaw_range))
        self.heights = list(self.cfg.commands.parking_heights)
        if self.course:
            self.speed, self.yaw, self.heights = 3., 12., [.26, .30, .35]
        self.policy.requires_grad_(False)
        self.cases = flat_cases(self.heights, self.speed, self.yaw, sampling.get('demo_segments', DEMO_SEGMENTS))
        if self.course:
            if self.policy.direct:
                # 与连续演示的第一次急停共用进场指令，停车后留五秒观察回滑。
                self.cases.append(dict(id='brake', category='brake', duration=10.4, segments=[
                    dict(start=t, duration=duration, command=[v, 0., self.heights[0]])
                    for t, duration, v in ((0., 1.6, 0.), (1.6, 3.8, 2.5), (5.4, 5., 0.))]))
            # 0.56 m 是一拍的跳跃请求。起跳和落地由同一策略完成。
            for name, speed in (('double_jump', 0.), ('running_jump', 1.8)):
                times = (0., .70, 2.25, 2.26, 5.75, 5.76, 11., 16.)
                segments = [dict(start=t, duration=round(end-t, 2),
                    command=[speed if .7 <= t < 11. else 0., 0.,
                             .56 if t in (2.25, 5.75) else .26 if t >= 11. else .30 if speed else .28])
                    for t, end in zip(times, times[1:])]
                self.cases.append(dict(id=name, category='jump', duration=times[-1], segments=segments))
        if task == WALK:
            # 新旧模型都能单独复测 1.1 秒松键，不改变各自的默认演示和稳态矩阵。
            self.cases.append(dict(id='short_stop', category='short_stop', duration=5., segments=[
                dict(start=t, duration=duration, command=[v, 0., self.heights[0]])
                for t, duration, v in ((0., 1.6, 0.), (1.6, 1.1, self.speed), (2.7, 2.3, 0.))]))
            if self.vx_accel_limit is not None:
                for case in self.cases:
                    case['vx_accel_limit'] = self.vx_accel_limit

    def open(self, cases, seed):
        if self.course:
            from ct_mjlab.supermimic_walk6000.course import CourseEnv
            env = CourseEnv(torch.zeros(len(cases), dtype=torch.long, device=self.device), seed,
                            plane=True, direct=self.policy.direct)
            self.assets = env.assets
            self.cfg = env.cfg
        elif self.task == STAGE2:
            from ct_mjlab.supermimic_walk6000.env_adapter import Adapter
            env = Adapter(None, len(cases), seed, self.device, 'clean', self.low_cmd,
                          evaluation_plant=self.assets['physical_plant'])
            self.cfg = env.cfg
            if getattr(self.policy, 'bounded', False):
                env.enable_support(getattr(self.policy, 'control', None) is not None)
        else:
            env, _ = task_registry.make_env(self.task, env_cfg=self.cfg, train_cfg=self.ppo,
                                            play=True, num_envs=len(cases), seed=seed, device=self.device)
        self.env = env
        self.physics = env.env
        # 每个 GPU 世界相互独立。批量和单车都从原点开始，避免坐标舍入影响第一步。
        self.physics.scene.env_origins.zero_()
        self.dt = env.dt
        env.max_episode_length = max(env.max_episode_length, int(86400 / env.dt))
        self.substeps = env.action.substep_rows
        self.reset(cases)
        self.actual = verify_plant(env, self.assets)
        self.actual.update(wheel=env.wheel_physics_profile, observation_noise=False, randomized=False)
        if self.vx_accel_limit is not None:
            self.actual['vx_accel_limit'] = self.vx_accel_limit

    def reset(self, cases):
        env = self.env
        if self.course:
            self.policy.reset()
        control = getattr(self.policy, 'control', None)
        if control is not None:
            control.reset()
        env.reset_idx(torch.arange(env.num_envs, device=env.device))
        zeros = torch.zeros(env.num_envs, 6, device=env.device)
        self.obs, _, _, done, _, _ = env.step(zeros, auto_reset=False, resample=False)
        if done.any():
            raise RuntimeError('Initial zero-action warm-up caused termination')
        initial = [c['segments'][0]['command'] for c in cases]
        if self.vx_accel_limit is not None:
            # 复位只初始化历史，首次推理前的 command 才消耗第一个加速步。
            if hasattr(env, 'target_vx'):
                raise ValueError('Playback must not apply both environment and viewer ramps')
            self.ramp = velocity_ramp(self.vx_accel_limit, self.dt, len(cases))
            initial = [[0., yaw, h] for _, yaw, h in initial]
        self.command(initial)
        env.history.copy_(self.obs.repeat(1, 5))

    def command(self, targets):
        if self.vx_accel_limit is not None:
            self.requested = torch.as_tensor(targets, dtype=torch.float32)
            targets = ramp_command(self.ramp, self.requested)
        update_evaluation_commands(self.env, targets, self.obs)
        self.delivered = self.obs[:, 6:9] / self.obs.new_tensor(self.cfg.normalization.command)

    def advance(self):
        env = self.env
        if self.course:
            # 新版输出单位仍为原车 PD 的目标量，不能套用旧版 ±3 截断。
            action = self.policy.act(self.obs, env.history)
            done = env.transition(action, self.policy.flight)
            self.obs = env.obs
            return done
        if self.task == STAGE2:
            action = self.policy.act(self.obs, env.history)
        else:
            action, _ = self.policy.act_inference(self.obs, env.history)
        self.obs, _, _, done, _, _ = env.step(action, auto_reset=False, resample=False)
        return done
