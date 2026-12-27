"""Frozen obstacle courses. The policy switches and completion events belong to each task."""
import json

import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_jump import config as jump
from ct_mjlab.envs.chuanliantui.fudan_ppo_step import config as step
from ct_mjlab.envs.chuanliantui.fudan_ppo_up import config as up
from ct_mjlab.envs.chuanliantui.fudan_ppo_down import config as down
from ct_mjlab.fudan_ppo_walk.contract import CONTRACT, RESET_CONTRACT, make_network
from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from . import flat
from .plant import verified_assets, verify_plant, sha
from .walking import fixed_config, Walk, WALK


def course(name, duration, command, **kwargs):
    return dict(id=name, duration=duration, segments=[dict(start=0., duration=duration, command=command)], **kwargs)


class Course:
    record = flat.record_episode
    save_initial = flat.save_initial

    def __init__(self, task, args, saved, *, direct_can=False):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import JumpRunner
        if (saved['contract'] != (JumpRunner.contract if task == jump.TASK else CONTRACT)
                or saved['reset_contract'] != RESET_CONTRACT):
            raise ValueError('Wrong obstacle policy or history format')
        self.task, self.device = task, args.device
        self.assets = verified_assets(task)
        self.exported = args.checkpoint.suffix == '.onnx'
        name = task.removeprefix('fudan_ppo_')
        self.recipe = saved.get('recipe') or saved.get('jump_recipe') or saved['training_recipe'][name]['version']
        if task == step.TASK:
            upstairs = self.recipe in step.UPSTAIRS3_RECIPES
            # 与台阶固定评测一致，楼梯训练策略也在单级平台核验。
            cfg = step.FudanStepCfg(step.SYSID_FIXED if upstairs else self.recipe)
            cfg.step.curriculum = False
            cfg.step.patch_size = (26., 26.)
            cfg.step.gyro_perturbation = None
            cfg.rewards.scales['reference_motion'] = 0.
            if upstairs:
                cfg.step.heights = (0., *step.FudanStepCfg(self.recipe).step.heights, .20)
                cfg.step.side_obstacle_level = len(cfg.step.heights)
            vx = 1.5 if upstairs or self.recipe in step.SYSID_RECIPES else 2.
            if self.recipe in step.SINGLE50_RECIPES:
                cfg.step.heights = (0., .05)
                cfg.step.side_obstacle_level = len(cfg.step.heights)
                vx = 1.1
            self.cases = [course(f'platform_{h*100:g}cm', 9., [vx, 0., .33 if upstairs else .35],
                                 obstacle_m=h, friction=.8, switch='stop_after_crossing', measurement_s=cfg.step.parking_s)
                          for h in sorted(set(cfg.step.heights)-{0.}, key=lambda h: (h != .20, h))]
            if self.recipe in step.SINGLE50_RECIPES:
                self.cases.extend(course(f'platform_5cm_{speed:g}mps', 9., [speed,0.,.33],
                    obstacle_m=.05, friction=.8, switch='stop_after_crossing', measurement_s=cfg.step.parking_s)
                    for speed in (1.,1.2))
            if upstairs:
                self.cases.append(course('platform_21cm_drive', 9., [vx, 0., .33],
                    obstacle_m=.21, friction=.8, switch='drive_through', measurement_s=1.))
        elif task == up.TASK:
            cfg = up.FudanUpCfg()
            if self.recipe != up.RECIPE or not 0 <= saved['k_ff'] <= 1:
                raise ValueError('Expected a matching Up recipe and recorded feedforward gain')
            self.gain = saved['k_ff']
            cfg.up.approach_distance_m = (1.7, 1.7)
            cfg.up.spawn_y_m = (0., 0.)
            cfg.up.spawn_yaw_deg = cfg.up.turn_fraction = cfg.up.low_speed_fraction = 0.
            cfg.up.runup_speed_m_s = (1., 1.)
            self.cases = [course('up_3step', 9., [1., 0., .33], geometry=cfg.up.levels()[-1],
                                 switch='up_handoff', k_ff=self.gain, measurement_s=cfg.up.handoff_s)]
            cfg.up.fixed_fractions = (0., 0., 0., 0., 1.)
        elif task == down.TASK:
            cfg = down.FudanDownCfg(recipe=self.recipe)
            self.cases = [course('down_center', cfg.env.episode_length_s, [1., 0., .33],
                                 geometry=cfg.down.levels()[-1], switch='down_handoff', measurement_s=cfg.down.handoff_s)]
        else:
            if not args.walk_checkpoint:
                raise ValueError('Jump needs --walk-checkpoint for the approach and landing')
            companion = torch.load(args.walk_checkpoint, map_location='cpu', weights_only=False)
            if (companion.get('partial_update') or companion.get('interrupted') or not companion.get('iterations')
                    or json.dumps(companion['control'], sort_keys=True) != json.dumps(saved['control'], sort_keys=True)
                    or companion['control_timing'] != saved['control_timing']
                    or companion['reset_contract'] != saved['reset_contract']):
                raise ValueError('Jump and companion Walk control, timing or history differ')
            self.walk = Walk(WALK, args.walk_checkpoint, companion, args.device).policy
            self.assets.update(walk_sha256=sha(args.walk_checkpoint), walk_iteration=companion['iterations'])
            if self.recipe not in (*jump.LANDING_RECIPES, jump.RECIPE) or saved['command_scale'] != [3., .25, 5.]:
                raise ValueError('Unsupported Jump recipe or command scale')
            self.landing = self.recipe in jump.LANDING_RECIPES
            self.buffer = 8 if self.recipe == jump.REAL_HANDOFF_RECIPE else None
            cfg = jump.jump_config(play=True, real_handoff=self.buffer is not None)
            self.cases = [course(f'bar_{h*100:g}cm', 6., [2., 0., .26], bar_m=h,
                                 landing_handoff=self.landing, buffer_ticks=self.buffer,
                                 trigger_m=jump.TRIGGER, switch='walk_jump_walk') for h in jump.HEIGHTS]
        fixed_config(cfg, saved, self.assets, direct_can=direct_can)
        self.cfg = cfg
        if self.exported:
            from .exports import ExportActor
            self.policy = ExportActor(args.checkpoint)
        else:
            self.policy = make_network().to(self.device).eval().requires_grad_(False)
            self.policy.load_state_dict(saved['model_state_dict'], strict=True)

    def open(self, cases, seed):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_step.env import StepEnv
        from ct_mjlab.envs.chuanliantui.fudan_ppo_up.env import UpEnv
        from ct_mjlab.envs.chuanliantui.fudan_ppo_down.env import DownEnv
        from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
        if len(cases) != 1:
            raise ValueError('Use one world per obstacle scene')
        case, = cases
        if self.task == step.TASK and case['switch'] == 'drive_through':
            # 单级训练权重也可在最高档验收，原训练高度和停车工况保持不变。
            self.cfg.step.heights = (0., case['obstacle_m'])
            self.cfg.step.side_obstacle_level = len(self.cfg.step.heights)
            if 'platform_depth_m' in case:
                self.cfg.step.depth = case['platform_depth_m']
                self.cfg.step.up_forward_limit_m = self.cfg.step.approach_distance[1] + self.cfg.step.depth
        cls = {step.TASK: StepEnv, up.TASK: UpEnv, down.TASK: DownEnv, jump.TASK: JumpEnv}[self.task]
        extra = dict(bar_height=case['bar_m']) if self.task == jump.TASK else {}
        self.env = env = cls(1, seed, self.device, False, cfg=self.cfg, **extra)
        self.physics, self.dt = env.env, env.dt
        if self.task == step.TASK:
            env.terrain.terrain_types.fill_(1)
            env.terrain.terrain_levels.fill_(self.cfg.step.heights.index(case['obstacle_m']))
            env.env._step_fixed_yaw = env.commands.new_zeros(1)
            env.fixed_commands = env.commands.new_tensor([case['segments'][0]['command']])
            self.physics.sim.model.geom_friction[:, :, 0] = case['friction']
            self.physics._fudan_parameters['friction'].fill_(case['friction'])
        elif self.task == up.TASK:
            env.k_ff = self.gain
        elif self.task == down.TASK:
            env.terrain.terrain_types.fill_(1)
            env.terrain.terrain_levels.fill_(len(self.cfg.down.levels())-1)
        self.reset(cases)
        self.actual = verify_plant(env, self.assets)
        self.actual.update(recipe=self.recipe,
                           policy_backend='onnxruntime_cpu' if self.exported else 'torch_cuda',
                           randomized=False, observation_noise=False, wheel=env.wheel_physics_profile)

    def reset(self, cases):
        env = self.env
        self.tick = 0
        self.drive_ticks = (round(cases[0]['measurement_s']/self.dt)
                            if self.task == step.TASK and cases[0]['switch'] == 'drive_through' else 0)
        self.cross_tick = None
        env.reset_idx(torch.arange(1, device=env.device))
        if self.task == jump.TASK:
            from scripts.agent.fudan_ppo_jump.handoff import LandingHandoff
            self.started = torch.full((1,), -1, device=env.device)
            self.handoff = LandingHandoff(self.started, self.buffer) if self.landing else None
        env.commands.copy_(env.commands.new_tensor(flat.targets(cases, 0, self.dt)))
        self.obs, _ = env.observations()
        update_evaluation_commands(env, env.commands, self.obs)
        env.history.copy_(self.obs.repeat(1, 5))
        env._history_needs_fill.zero_()

    def command(self, targets):
        # 上下台和过台停车由各自环境根据真实过沿事件切换，不能每拍重新写成接近速度。
        if self.task == jump.TASK:
            update_evaluation_commands(self.env, targets, self.obs)
        self.delivered = self.obs[:, 6:9] / self.obs.new_tensor(self.cfg.normalization.command)

    def advance(self):
        env = self.env
        requested = env.commands.clone()
        action, _ = self.policy.act_inference(self.obs, env.history)
        if self.task == jump.TASK:
            from scripts.agent.fudan_ppo_jump.evaluate import bar_distance
            d = bar_distance(env)
            self.started[(self.started < 0) & (d > 0) & (d < jump.TRIGGER)] = self.tick
            active = self.handoff.active(self.tick) if self.handoff else (
                (self.started >= 0) & (self.tick - self.started < jump.JUMP_TICKS))
            frame, history = self.obs.clone(), env.history.clone()
            frame[:, 6] *= 2/3
            history[:, 6::25] *= 2/3
            walk_action, _ = self.walk.act_inference(frame, history)
            action = torch.where(active[:, None], action, walk_action)
            env.substeps.clear()
        # 直行工况保留固定前进指令，跳过 StepEnv 越沿后的自动停车。
        self.obs, _, _, done, info, _ = env.step(action, auto_reset=False,
            resample=self.task != jump.TASK and not self.drive_ticks)
        if self.task == jump.TASK:
            if len(env.substeps) != 10:
                raise RuntimeError('Jump needs 10 physical samples per policy tick')
            samples = torch.stack(env.substeps)
            if self.handoff:
                self.handoff.observe(self.tick, samples, active)
            self.events = dict(mode=active, distance=d, trace=samples.transpose(0, 1))
        else:
            self.events = {key:value for key,value in info.items() if key not in ('terms','time_outs')
                           and isinstance(value, torch.Tensor) and value.ndim == 1}
            self.events['fallen'] = env.fail_ticks > env.cfg.env.fail_ticks
            self.events['requested'] = requested
            if self.task == down.TASK:
                env.observe_reflex(self.obs, env.history)
                self.events.update(prelip_base_hit=env.prelip_base_hit, base_hit=env.base_hit,
                                   past_lip=env.past_lip)
            if self.task == step.TASK:
                self.events['crossed'] = env.crossed
                if self.drive_ticks:
                    self.events['on_top'] = (env.landing_ticks > 0) & env.normal_support
                    if self.cross_tick is None and bool(env.crossed[0]):
                        self.cross_tick = self.tick
                    if self.cross_tick is not None and self.tick - self.cross_tick >= self.drive_ticks:
                        done = torch.ones_like(done)
        self.tick += 1
        return done


def score(directory, protocol):
    from scripts.agent.motion.acceptance import envelope
    task = protocol['task']
    case, trace, row = flat.episode(directory, protocol)
    reasons = row['failure_reasons']
    dt = protocol['policy_dt']
    n = len(trace['time'])
    command = case['segments'][0]['command']
    if not np.allclose(trace['commands'][0], command, atol=1e-6, rtol=0):
        reasons.append('wrong_start_command')
    row['complete'] = bool(n == round(case['duration']/dt) or trace['done'][-1])
    if task == jump.TASK:
        from scripts.agent.fudan_ppo_jump.scoring import score as jump_score
        if not flat.command_check(case, trace, dt) or trace['done'].any():
            reasons.append('jump_terminated_or_command_missing')
        native = jump_score(trace['trace'].reshape(n*10, 23), trace['mode'], trace['distance'],
                            case['bar_m'], landing_handoff=case['landing_handoff'], buffer_ticks=case['buffer_ticks'])
        if not native['passed']:
            reasons.append(native['reason'])
        elif not native['post_landing_motion']['passed']:
            reasons.append('post_landing_motion')
        row['jump'] = native
    else:
        key = task.removeprefix('fudan_ppo_')
        if trace['fallen'].any():
            reasons.append('fallen')
        if not trace['terrain_valid'].all():
            reasons.append('terrain_invalid')
        through = task == step.TASK and case['switch'] == 'drive_through'
        if through:
            # 首次双轮越沿并承重后才开始观察，不能用撞沿前的运动补齐窗口。
            crossed = np.flatnonzero(trace['crossed'])
            row['crossed'] = bool(len(crossed))
            count = round(case['measurement_s']/dt)
            finished = bool(len(crossed) and n == crossed[0]+1+count and trace['done'][-1])
            if finished and not trace['on_top'][-1]:
                reasons.append('wheel_support')
        else:
            finished = bool(trace['done'][-1] and trace[key+'_success'][-1])
        if not finished:
            if task == step.TASK and not trace['crossed'][-1]:
                reasons.append('not_on_platform')
            elif through:
                reasons.append('incomplete')
            else:
                reasons.append('missing_'+key+'_success')
        for event in ('step_failure','up_failure','up_lane_exit','up_field_exit','up_top_exit',
                      'down_bottom_out','down_lane_exit','down_field_exit','down_approach_stall',
                      'base_hit','prelip_base_hit'):
            if event in trace and trace[event].any():
                reasons.append(event)
        if not np.allclose(trace['commands'][:, :2], trace['requested'][:, :2], atol=1e-6, rtol=0):
            reasons.append('command_not_delivered')
        if task == step.TASK:
            expected = np.broadcast_to(command, (n, 3)).copy()
            if not through:
                expected[1:][trace['crossed'][:-1], :2] = 0.
            if not np.allclose(trace['commands'], expected, atol=1e-6, rtol=0):
                reasons.append('command_not_delivered' if through else 'wrong_crossing_switch')
        else:
            expected = trace['requested']
        # 没到台面时没有停车窗口，不能拿接近段的速度评分停车。
        if finished:
            count = round(case['measurement_s']/dt)
            phase = flat.movement(trace, np.arange(n) >= n-count, complete=n >= count,
                                  parking=task == step.TASK and not through, target=expected)
            row['motion_phases'] = [dict(window=[(n-count)*dt,n*dt], **phase)]
            if not phase['passed']:
                reasons.append('cruise' if through else ('parking' if task == step.TASK else 'handoff_motion'))
    if not row['complete']:
        reasons.append('incomplete')
    row['passed'] = not reasons
    return envelope(task, directory, [row], {case['id']}, True, rise=dict(status='not_applicable'))
