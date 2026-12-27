"""Manager-based SuperMimic walking, BC and SMP ground recovery."""
from dataclasses import asdict

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from ct_mjlab import bc, wheel_angles, reference_contract
from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui import multimode_observations
from ct_mjlab.fudan_ppo_walk.measurement import gpu_row
from ct_mjlab.smp import ppo as smp
from . import flat
from .plant import install_mechanics, verify_mechanics, sha


def substep(env):
    if hasattr(env, '_window_trace'):
        row = gpu_row(env)
        row[:, 3] = env.scene['robot'].data.root_com_lin_vel_b[:, 0]
        env._window_trace.append(row)
    return env.sim.data.qpos[:, 0]*0.


def bc_config(cfg, saved):
    contract = saved['dataset']['observation_contract']
    if contract in wheel_angles.PROFILES:
        multimode_observations.configure_wheel_angle_observations(
            cfg, handover_reset=contract == wheel_angles.HANDOVER_OBSERVATION_CONTRACT)
    elif saved['format'] == reference_contract.FORMAT:
        multimode_observations.configure_reference_observations(cfg)
    elif saved['format'] == bc.WHEEL_FORMAT:
        multimode_observations.configure_wheel_odometry(cfg)
    elif saved['format'] != bc.FORMAT:
        raise ValueError('Unsupported BC observations')
    cfg.commands['standup'] = smp.SmpCommandCfg()
    cfg.events['reset_pose'] = EventTermCfg(func=smp.reset_pose, mode='reset')
    cfg.terminations['inverted'] = TerminationTermCfg(func=smp.inverted)
    cfg.rewards = {}


def sm_cases(cfg):
    from scripts.agent.supermimic.assess_chuanliantui_supermimic import START, STOP, HEIGHT, SETTLE
    cases = []
    for name, vx, yaw in [('forward', .5, 0.), ('backward', -.5, 0.), ('turn', 0., .5), ('zero', 0., 0.)]:
        accel = .5
        ramp = max(abs(vx)/accel, abs(yaw)/cfg.yaw_acceleration)
        windows = ([('cruise', START+ramp+SETTLE, STOP, vx, yaw),
                    ('parking', STOP+ramp+SETTLE, 20., 0., 0.)] if vx or yaw else
                   [('parking', START, 20., 0., 0.)])
        cases.append(dict(id=name, duration=20., acceleration=accel, windows=windows,
            segments=[dict(start=0., duration=START, command=[0., 0., HEIGHT]),
                      dict(start=START, duration=STOP-START, command=[vx, yaw, HEIGHT]),
                      dict(start=STOP, duration=20.-STOP, command=[0., 0., HEIGHT])]))
    return cases


class Independent:
    record = flat.record_episode

    def __init__(self, task, args, saved):
        from .plant import verified_assets
        self.task, self.path, self.device = task, args.checkpoint, args.device
        self.assets = verified_assets(task)
        self.walking = task == 'supermimic'
        self.cfg, self.agent = task_registry.get_cfgs('supermimic' if self.walking else 'smp', play=True)
        cfg = self.cfg
        cfg.auto_reset, cfg.curriculum = False, {}
        if self.walking:
            if saved['config']['task'] != 'chuanliantui_walk' or saved['config']['mode'] != 'train':
                raise ValueError('Expected a trained SuperMimic walking actor')
            cfg.metrics['window_trace'] = MetricsTermCfg(func=substep, per_substep=True, reduce='last')
            self.cases = sm_cases(cfg.commands['standup'])
        else:
            self.cases = [dict(id='ground', duration=20., measurement_s=5.,
                segments=[dict(start=0., duration=20., command=[0., 0., .33648])])]
            if task == 'bc':
                self.actor, checked = bc.load_actor(self.path, self.device)
                self.actor.requires_grad_(False)
                bc_config(cfg, checked)
            else:
                prior = args.smp_prior or self.path.with_name('smp_prior.pt')
                if not prior.is_file():
                    raise FileNotFoundError('Specify the trained matching SMP prior with --smp-prior')
                digest = sha(prior)
                if saved['infos']['smp']['prior_sha256'] != digest:
                    raise ValueError('SMP prior does not match the selected policy')
                self.assets.update(prior_sha256=digest)
                smp.configure_smp(cfg, self.agent, prior, play=True,
                    policy_contract=smp.policy_observation_contract(self.path),
                    reward_weight=smp.checkpoint_smp_weight(self.path),
                    bc_finetune=smp.checkpoint_bc_finetune(self.path))
        install_mechanics(cfg, self.assets['physical_plant'])

    def open(self, cases, seed):
        self.seed = self.cfg.seed = seed
        self.cfg.scene.num_envs = len(cases)
        configure_torch_backends(allow_tf32=not self.walking)
        self.env = self.physics = env = ManagerBasedRlEnv(self.cfg, device=self.device)
        self.dt = env.step_dt
        self.state = env.command_manager.get_term('standup')
        if self.walking:
            from ct_mjlab.supermimic.learner import Learner
            learner = Learner(self.device)
            learner.load(self.path, self.state, inference=True)
            self.actor = learner.actor.eval().requires_grad_(False)
            self.state.speed_curriculum_frozen = True
            env._window_trace = []
        elif self.task == 'smp':
            runner = smp.SmpOnPolicyRunner(RslRlVecEnvWrapper(env, clip_actions=self.agent.clip_actions),
                                           asdict(self.agent), device=self.device)
            runner.load(str(self.path), load_cfg={'actor':True}, strict=True, map_location=self.device)
            self.policy = runner.get_inference_policy(device=self.device)
        self.reset(cases)
        self.actual = verify_mechanics(env, self.assets)
        act = env.action_manager.get_term('pd')
        if act.cfg.randomize_delays or act.cfg.motor_randomization:
            raise ValueError('Unexpected motor randomization in fixed playback')
        self.actual.update(control_timing=dict(physics_dt=env.physics_dt, pd_dt=act.cfg.pd_decimation*env.physics_dt,
                           policy_dt=env.step_dt), randomized=False, observation_noise=False,
                           wheel_action_delay_ms=int(act.wheel_action_delay_steps[0])*env.physics_dt*1000,
                           ground_start_hold_s=act.cfg.ground_start_hold_s)

    def reset(self, cases):
        self.case = cases[0]
        self.obs, _ = self.env.reset(seed=self.seed)
        if bool(self.state.ground_start[0]) == self.walking:
            raise ValueError('Unexpected start pose')
        if self.walking:
            self.command(flat.targets(cases, 0, self.dt))
            self.env.observation_manager.reset()
            self.obs = self.env.observation_manager.compute(update_history=True)

    def save_initial(self, directory):
        env = self.env
        pd = env.action_manager.get_term('pd')
        fields = dict(qpos=env.sim.data.qpos, qvel=env.sim.data.qvel, command=self.state.command,
                      nominal=pd.nominal_positions, kp=pd.kp_scale, kd=pd.kd_scale,
                      strength=pd.motor_strength, delay=pd.wheel_action_delay_steps,
                      obs=self.obs['history' if self.walking else 'actor'])
        for name in ('body_mass','body_inertia','body_ipos','geom_friction','dof_frictionloss'):
            fields[name] = getattr(env.sim.model, name)
        np.savez_compressed(directory/'initial.npz', **{k:v.cpu().numpy() for k,v in fields.items()})

    def command(self, targets):
        state = self.state
        if self.walking:
            vx, yaw, height = targets[0]
            state.tracking_episode.fill_(True)
            state.zero_hold.zero_()
            state.tracking_velocity.fill_(vx)
            state.tracking_yaw_rate.fill_(yaw)
            state.tracking_interval_steps.fill_(1000000)
            state.tracking_acceleration.fill_(self.case['acceleration'])
            state.episode_height.fill_(height)
            state._apply_height(None)
        self.delivered = state.command[:, :3].clone()

    def advance(self):
        env = self.env
        if self.walking:
            from ct_mjlab.supermimic.networks import act
            action = act(self.actor, self.obs['history'])
            env._window_trace.clear()
        elif self.task == 'bc':
            action = self.actor.mlp(self.obs['actor'])
        else:
            action = self.policy(self.obs)
        if not torch.isfinite(action).all():
            raise FloatingPointError('Non-finite inference action')
        self.obs, _, fail, timeout, _ = env.step(action)
        self.events = dict(failure=fail, timeout=timeout)
        if self.walking:
            if len(env._window_trace) != round(self.dt/env.physics_dt):
                raise RuntimeError('Incomplete SuperMimic physical substeps')
            self.events['physical'] = torch.stack(env._window_trace, dim=1)
        else:
            g = env.scene['robot'].data.projected_gravity_b
            self.events.update(height=self.state.height_above_ground, target_height=self.state.command[:, 2],
                tilt=torch.maximum(torch.atan2(-g[:, 1], -g[:, 2]).abs(), torch.asin(g[:, 0].clamp(-1., 1.)).abs()),
                base=env.scene['base_contact'].data.force.norm(dim=-1).amax(-1),
                wheels=env.scene['wheel_contact'].data.force_history.norm(dim=-1).amax(-1))
        return fail | timeout


def score(directory, protocol):
    from scripts.agent.motion.acceptance import envelope
    from scripts.agent.motion.assess import phase_verdict
    from ct_mjlab.scripts.eval import HEIGHT_TOLERANCE_M, TILT_LIMIT_RAD, STABLE_DURATION_S
    case, trace, row = flat.episode(directory, protocol)
    task = protocol['task']
    dt, t = protocol['policy_dt'], trace['time']
    complete = len(t) == round(case['duration']/dt) and not trace['failure'].any()
    reasons = row['failure_reasons']
    row.update(complete=bool(complete), motion_phases=[])
    if not complete:
        reasons.append('early_termination')
    cmd = trace['commands']
    rise = dict(status='not_measured')
    if task == 'supermimic':
        decimation = round(dt/protocol['physics_dt'])
        if trace['physical'].shape != (len(t), decimation, 18):
            raise ValueError('Incomplete 500 Hz motion trace')
        samples = trace['physical'].reshape(-1, 18)
        times = (np.arange(len(samples))+1)*protocol['physics_dt']
        applied = np.repeat(cmd, decimation, axis=0)
        height = case['segments'][0]['command'][2]
        for name, start, end, vx, yaw in case['windows']:
            chosen = (times > start+1e-9) & (times <= end+1e-9)
            phase = phase_verdict(vx=samples[:, 3], yaw=samples[:, 11],
                horizontal_speed=np.linalg.norm(samples[:, 6:8], axis=-1), pitch_deg=samples[:, 13],
                vx_target=vx, yaw_target=yaw, selected=chosen, valid=np.ones_like(chosen),
                complete=complete and np.allclose(applied[chosen, 2], height, atol=1e-6, rtol=0),
                parking=name=='parking', command_vx=applied[:, 0], command_yaw=applied[:, 1])
            row['motion_phases'].append(dict(name=name, window=[start,end], **phase))
            if not phase['passed']:
                reasons.append(name)
        tail = samples[times > case['duration']-1.+1e-9]
        weight = protocol['actual']['mass_kg']*9.81
        support = tail[:, 14:16]
        row['final_balanced'] = bool(complete and len(tail) == round(1/protocol['physics_dt'])
            and (support >= max(.1*weight, 5.)).all() and (support.sum(-1) >= .8*weight).all()
            and (support.sum(-1) <= 1.2*weight).all() and (tail[:, 16] <= 1.).all()
            and (abs(tail[:, 12:14]) <= 35.).all() and (np.linalg.norm(tail[:, 9:11], axis=-1) <= .5).all())
        if not row['final_balanced']:
            reasons.append('final_wheel_balance')
        coverage = {case['id'], 'parking'}
    else:
        # 起立保持 0.5 秒和末 5 秒零速站稳分别计分。
        ok = ((abs(trace['height']-trace['target_height']) <= HEIGHT_TOLERANCE_M) &
              (trace['tilt'] <= TILT_LIMIT_RAD) & (trace['base'] <= 1.) & (trace['wheels'] > 5.).all(-1))
        count = round(STABLE_DURATION_S/dt)
        holds = np.flatnonzero(np.convolve(ok.astype(int), np.ones(count, int), mode='full') == count)
        rise = dict(status='separate', recovered=bool(len(holds)),
                    first_recovered_s=float(t[holds[0]]) if len(holds) else None)
        chosen = t > case['duration']-case['measurement_s']+1e-9
        target = np.asarray(case['segments'][0]['command'])
        phase = flat.movement(trace, chosen, complete=complete, parking=True, target=target)
        row['motion_phases'].append(dict(name='parking', **phase))
        if not phase['passed'] or not ok[chosen].all():
            reasons.append('parking')
        if not np.allclose(cmd[chosen, 2], target[2], rtol=0., atol=1e-5):
            reasons.append('height_command_not_delivered')
        coverage = {'parking'}
    row['passed'] = not reasons
    return envelope(task, directory, [row], coverage, True, rise=rise)
