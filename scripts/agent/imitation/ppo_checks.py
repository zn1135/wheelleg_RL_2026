"""imitation / ppo checks. Run with python -m scripts.agent imitation <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def check_ppo400_import():
    """Check the imported trained PPO through real train/play/check dispatch; never learns."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    import ct_mjlab
    from ct_mjlab.envs import task_registry
    from ct_mjlab.scripts import train, play, check
    from ct_mjlab.smp.ppo import SmpOnPolicyRunner
    from scripts.agent.imitation.check_ppo_finetune_resume import equal

    ROOT = Path(__file__).resolve().parents[3]


    def run(args):
        torch.set_num_threads(1)
        args.output.mkdir(parents=True, exist_ok=False)
        assert Path(ct_mjlab.__file__).resolve().is_relative_to(ROOT)
        assert task_registry.names() == ('smp', 'supermimic')
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        assert saved['bc_finetune']['completed_iterations'] == 400
        assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == '3d41097c93b5c22f26fefc17f03c330f54f236ebd2bc76537dcc0768e1f8307a'
        assert hashlib.sha256(args.prior.read_bytes()).hexdigest() == '1bff6d8bd8f9200090fd14b1883cbcb3b3c5fab809c020e0f80dcabb6b90eda4'
        reached = []
        original = task_registry.make_alg_runner

        def make_runner(*pos, **kwargs):
            kwargs['log_dir'] = args.output/'train-dispatch'
            return original(*pos, **kwargs)

        def before_sampling(runner, **kwargs):
            assert kwargs['num_learning_iterations'] == 1
            assert runner.alg.completed_iterations == 400
            assert runner.alg.optimizer.state
            assert runner.env.unwrapped.common_step_counter == saved['infos']['env_state']['common_step_counter']
            # 训练入口必须完整续载，而非只读出actor。
            restored = runner.alg.save()
            for key in ('actor_state_dict', 'critic_state_dict', 'optimizer_state_dict', 'bc_finetune'):
                equal(restored[key], saved[key])
            reached.append(True)

        base = dict(task='smp', seed=42, num_envs=2, device='cuda:0', smp_prior=args.prior)
        with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No training allowed')):
            with patch.object(task_registry, 'make_alg_runner', side_effect=make_runner), \
                    patch.object(SmpOnPolicyRunner, 'learn', before_sampling):
                train.train(SimpleNamespace(**base, iterations=1, run_name='import-check', resume=args.checkpoint,
                    stand_curriculum_stage=None, bc_init=None, ppo_init=None, smp_weight=None,
                    bc_finetune=False, phase_mix=False, wheel_std=None))
            assert reached == [True]
            check.check(SimpleNamespace(**{**base, 'num_envs': 20}, checkpoint=args.checkpoint, steps=32))

            class Viewer:
                def __init__(self, env, policy): self.env, self.policy = env, policy
                def run(self):
                    with torch.inference_mode():
                        obs = self.env.get_observations()
                        for _ in range(4):
                            obs, reward, _, _ = self.env.step(self.policy(obs))
                            assert obs['actor'].shape == (2, 39)
                            assert obs['critic'].shape == (2, 82)
                            assert torch.isfinite(reward).all()

            with patch('mjlab.viewer.ViserPlayViewer', Viewer):
                play.play(SimpleNamespace(**base, checkpoint=args.checkpoint, viewer='viser',
                    viser_port=None, knockdown_every=None))
        result = dict(passed=True, optimizer_updates=0, loaded_module=str(Path(ct_mjlab.__file__).resolve()),
            task_registry=list(task_registry.names()), real_train_full_resume=True,
            nonempty_adam_and_actor_critic_reference_exact=True, resumed_iterations=400,
            learn_intercepted_before_sampling=True, finite_envs=20, finite_steps=32,
            real_play_steps=4, viewer_boundary_mocked=True,
            scope='Real destination workspace imports, model/prior hashes, trained resume, finite physics and play policy. '
                  'No learning; graphical viewer and full behavior assessed separately.')
        (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))

    p = argparse.ArgumentParser(description=check_ppo400_import.__doc__)
    for name in ('checkpoint', 'prior', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    run(p.parse_args())


def check_ppo_bc_finetune():
    """Finite PPO refinement checks and original40 sampled replay; optimizer steps forbidden."""
    import argparse, copy, hashlib, json
    from dataclasses import asdict
    from unittest.mock import patch

    import numpy as np
    import torch
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.utils.os import dump_yaml

    from ct_mjlab.bc import load_actor
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui import multimode_observations
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML
    from ct_mjlab.smp.features import MotionStateReader
    from ct_mjlab.smp.finetune import ACTION_STD, PROFILE, RECIPE, RECIPE_V2, ProtectedPPO, parking_scores
    from ct_mjlab.smp.ppo import configure_smp, checkpoint_bc_finetune, policy_observation_contract
    from ct_mjlab.wheel_angles import HANDOVER_OBSERVATION_CONTRACT
    from scripts.agent.imitation.screen_frozen_bc_conditions import support


    from scripts.agent.shared.files import sha256 as digest


    def check(args):
        torch.set_num_threads(1)
        args.output.mkdir(parents=True, exist_ok=False)
        recipe = RECIPE_V2 if args.variant == 'v2' else RECIPE
        immutable = {str(p): digest(p) for p in (args.checkpoint, args.prior, MODEL_XML)}
        old, old_train = task_registry.get_cfgs('smp')
        configure_smp(old, old_train, args.prior, policy_contract=HANDOVER_OBSERVATION_CONTRACT)
        old_snapshot = copy.deepcopy((asdict(old), asdict(old_train)))
        cfg, train = task_registry.get_cfgs('smp')
        configure_smp(cfg, train, args.prior, policy_contract=HANDOVER_OBSERVATION_CONTRACT, bc_finetune=args.variant)
        assert (asdict(old), asdict(old_train)) == old_snapshot
        assert cfg.events['reset_pose'].func == old.events['reset_pose'].func
        assert cfg.actions['pd'].ground_start_hold_s == .2 and cfg.sim.mujoco.timestep == .002 and cfg.decimation == 5
        assert cfg.actions['pd'].randomize_delays and cfg.actions['pd'].action_delay_choices_s == (.002, .004)
        assert set(cfg.events) == {'reset_pose', 'reset_observations'}
        assert not cfg.actions['pd'].motor_randomization
        assert cfg.actions['pd'].spring_force_bias_range == cfg.actions['pd'].nominal_leg_offset_range == (0., 0.)
        for group in cfg.observations.values():
            obs_cfg = group.terms['proprioception'].params['cfg']
            assert not obs_cfg.noise and not obs_cfg.delay and obs_cfg.wheel_angle_handover_reset
        assert 'zero_command_hold' not in cfg.rewards
        assert sum(cfg.rewards[n].weight for n in ('zero_command_brake', 'zero_command_position')) == 3.
        for name in old.rewards:
            if name != 'zero_command_hold':
                assert asdict(cfg.rewards[name]) == asdict(old.rewards[name])
        speed = torch.tensor([0., .01, .05, .5], requires_grad=True)
        brake, position = parking_scores(speed, torch.full((4,), 1.37),
                                        velocity_scale=recipe.get('braking_velocity_scale', .05))
        assert (brake[:-1] > brake[1:]).all() and (position > 0).all()
        brake.sum().backward()
        assert (speed.grad[1:] < 0).all()
        cfg.seed = train.seed = 42
        cfg.auto_reset = False
        cfg.metrics['finetune_support'] = MetricsTermCfg(func=support, per_substep=True, reduce='last')
        dump_yaml(args.output/'env.yaml', asdict(cfg)); dump_yaml(args.output/'agent.yaml', asdict(train))
        env, _ = task_registry.make_env('smp', env_cfg=cfg, train_cfg=train, num_envs=40)
        try:
            raw = env.unwrapped
            runner, _ = task_registry.make_alg_runner(env, 'smp', train_cfg=train)
            assert isinstance(runner.alg, ProtectedPPO)
            runner.initialize_from_bc(args.checkpoint)
            alg = runner.alg
            actor, _ = load_actor(args.checkpoint, raw.device)
            initial = copy.deepcopy(alg.save())
            # 收集真实24步，但拦截所有Adam写入；只检查梯度和分支逻辑。
            def rollout():
                with torch.inference_mode():
                    raw.reset(seed=42)
                    obs = env.get_observations()
                    torch.testing.assert_close(alg.actor(obs), actor(obs), atol=0, rtol=0)
                    for tick in range(24):
                        obs, reward, done, extras = env.step(alg.act(obs))
                        alg.process_env_step(obs, reward, done, extras)
                        if tick < 20:
                            assert not raw.action_manager.get_term('pd').torques.any()
                    alg.compute_returns(obs)
                return obs
            captures = []
            def capture_grad():
                ap = list(alg.actor.mlp.parameters()); cp = list(alg.critic.parameters())
                for p in ap+cp:
                    assert p.grad is None or torch.isfinite(p.grad).all()
                captures.append(dict(actor=any(p.grad is not None and p.grad.count_nonzero() for p in ap),
                                     critic=any(p.grad is not None and p.grad.count_nonzero() for p in cp)))
            rollout()
            with patch.object(alg.optimizer, 'step', side_effect=capture_grad):
                warmup = alg.update()
            assert len(captures) == 20 and all(not x['actor'] and x['critic'] for x in captures)
            assert alg.completed_iterations == 1 and alg.actor_updates == 0
            alg.completed_iterations = 20  # 仅进入预热后的代码分支，不执行前20轮训练。
            rollout(); captures.clear()
            with patch.object(alg.optimizer, 'step', side_effect=capture_grad):
                actor_branch = alg.update()
            assert any(x['actor'] for x in captures) and all(x['critic'] for x in captures)
            assert not alg.optimizer.state
            for name in ('actor_state_dict', 'critic_state_dict'):
                for key, value in initial[name].items():
                    torch.testing.assert_close(alg.save()[name][key], value, atol=0, rtol=0)
            # 固定BC参考对偏离动作产生拉回梯度；不修改生产模型权重。
            inputs = torch.randn(64, 39, device=raw.device)
            mean = (alg.reference(inputs).detach()+.01).requires_grad_()
            scale = torch.tensor(recipe.get('bc_action_scale', ACTION_STD), device=raw.device)
            loss = .5*((mean-alg.reference(inputs))/scale).square().mean()
            loss.backward(); assert (mean.grad > 0).all()
            alg.load(initial)
            path = args.output/'untrained-finetune.pt'; runner.save(str(path))
            assert checkpoint_bc_finetune(path) and policy_observation_contract(path) == HANDOVER_OBSERVATION_CONTRACT
            # 恢复到新的runner，避免同一对象自载掩盖缺失字段。
            resumed, _ = task_registry.make_alg_runner(env, 'smp', train_cfg=train)
            resumed.load(str(path))
            for key, value in initial['bc_finetune']['reference_state_dict'].items():
                torch.testing.assert_close(resumed.alg.reference.state_dict()[key], value, atol=0, rtol=0)
            assert resumed.alg.completed_iterations == 0 and not resumed.alg.optimizer.state
            bad = torch.load(path, map_location='cpu', weights_only=False)
            bad['bc_finetune']['recipe'] = {**recipe, 'critic_warmup_iterations': 0}
            rejected = args.output/'rejected.pt'; torch.save(bad, rejected)
            try:
                resumed.load(str(rejected))
            except ValueError:
                pass
            else:
                raise AssertionError('Changed refinement recipe was accepted')
            # 原40组：直接使用真实PPO高斯采样接口，完整20秒，不加载巨大的BC配对数据。
            cached = torch.load(args.source/'nominal_mean/initial-state.pt', map_location=raw.device, weights_only=False)
            with torch.inference_mode(), patch.object(alg.optimizer, 'step', side_effect=AssertionError('No learning')):
                raw.reset(seed=42); action = raw.action_manager.get_term('pd')
                q = cached['qpos'].clone(); q[:, :2] = raw.scene.env_origins[:, :2]
                raw.sim.data.qpos.copy_(q); raw.sim.data.qvel.copy_(cached['qvel']); raw.sim.forward(); action.reset()
                action.action_delay_steps.copy_(cached['leg_delay']); action.wheel_action_delay_steps.copy_(cached['wheel_delay'])
                cmd = raw.command_manager.get_term('standup'); cmd.ground_start[:] = True; cmd.compute(dt=0.)
                multimode_observations.reset_observations(raw, torch.arange(40, device=raw.device))
                obs = raw.observation_manager.compute(update_history=True)
                body = raw.scene['robot'].indexing.body_ids
                raw._fast_weight = torch.full((40,), float(raw.sim.get_default_field('body_mass')[body].sum())*9.81, device=raw.device)
                raw._fast_probe = dict(live=torch.ones(40, dtype=torch.bool, device=raw.device),
                    hold=torch.zeros(40, dtype=torch.long, device=raw.device), strict_run=torch.zeros(40, dtype=torch.long, device=raw.device),
                    strict_ever=torch.zeros(40, dtype=torch.bool, device=raw.device))
                torch.manual_seed(20261026)
                reader = MotionStateReader(raw)
                buffers = {k: [] for k in ('qpos', 'qvel', 'motor_dq', 'features', 'action', 'mean', 'alive', 'rewards')}
                for tick in range(2000):
                    live = raw._fast_probe['live'].clone()
                    output = alg.actor(obs, stochastic_output=True)
                    mean = alg.actor.output_distribution_params[0].clone()
                    torch.testing.assert_close(alg.actor.output_std[0], torch.tensor(ACTION_STD, device=raw.device), atol=0, rtol=0)
                    obs, reward, done, _ = env.step(output)
                    values = raw.reward_manager._step_reward*raw.step_dt
                    torch.testing.assert_close(values.sum(-1), reward, atol=2e-6, rtol=2e-5)
                    state = reader.read()
                    data = dict(qpos=raw.sim.data.qpos, qvel=raw.sim.data.qvel, motor_dq=state['motor_dq'],
                        features=reader.features(), action=output, mean=mean, alive=live, rewards=values)
                    for key, value in data.items(): buffers[key].append(value.cpu().numpy().copy())
                    if tick < 20: assert not action.torques.any()
                    raw._fast_probe['live'] &= ~done.bool()
                    if done.any():
                        raw.reset(env_ids=done.nonzero().flatten())
                        action.action_delay_steps.copy_(cached['leg_delay']); action.wheel_action_delay_steps.copy_(cached['wheel_delay'])
                        obs = raw.observation_manager.compute(update_history=False)
                d = {k: np.asarray(v) for k, v in buffers.items()}; rows = []
                for i in range(40):
                    n = int(d['alive'][:, i].sum()); late = slice(1500, n)
                    rms = float(np.sqrt(np.square(d['motor_dq'][late, i][:, [0, 1, 3, 4]]).mean())) if n > 1500 else None
                    speed_mean = float(np.linalg.norm(d['features'][late, i, 4:6], axis=-1).mean()) if n > 1500 else None
                    drift = float(np.linalg.norm(d['qpos'][late, i, :2]-d['qpos'][1500, i, :2], axis=-1).max()) if n > 1500 else None
                    yaw = float(np.abs(d['features'][late, i, 9]).mean()) if n > 1500 else None
                    balance = bool(n == 2000 and raw._fast_probe['hold'][i] >= 500)
                    strict = bool(raw._fast_probe['strict_ever'][i])
                    rows.append(dict(env=i, strict_rise=strict, end_balance=balance, observed_s=n*.01,
                        leg_rms=rms, speed=speed_mean, drift=drift, yaw=yaw,
                        qualified=bool(strict and balance and rms is not None and rms <= .02
                                       and speed_mean <= .01 and drift <= .02 and yaw <= .02)))
            np.savez(args.output/'trace.npz', **d, initial_qpos=q.cpu().numpy(), initial_qvel=cached['qvel'].cpu().numpy(),
                     reward_names=np.asarray(raw.reward_manager.active_terms))
            for name in ('actor_state_dict', 'critic_state_dict'):
                for key, value in initial[name].items():
                    torch.testing.assert_close(alg.save()[name][key], value, atol=0, rtol=0)
            for p, sha in immutable.items(): assert digest(p) == sha
            result = dict(passed=True, optimizer_updates=0, recipe=recipe,
                strict_rise=sum(x['strict_rise'] for x in rows), end_balance=sum(x['end_balance'] for x in rows),
                qualified=sum(x['qualified'] for x in rows), smooth=sum(x['leg_rms'] is not None and x['leg_rms'] <= .02 for x in rows),
                mean_leg_rms=float(np.mean([x['leg_rms'] for x in rows if x['leg_rms'] is not None])),
                mean_speed=float(np.mean([x['speed'] for x in rows if x['speed'] is not None])),
                rows=rows, leg_std=.001, wheel_std=.005, seconds=20, num_envs=40,
                trace_sha256=digest(args.output/'trace.npz'), immutable_sha256=immutable,
                checks=dict(legacy_cfg_unchanged=True, actor_frozen_during_warmup=True,
                    actor_grad_after_warmup=True, reference_restoring_gradient=True,
                    new_runner_checkpoint_roundtrip=True, changed_recipe_rejected=True,
                    actual_action_std_fixed=True, zero_torque_first_20_steps=True,
                    reward_sum_once_dt=True, no_optimizer_writes=True),
                warmup_branch=warmup, actor_branch=actor_branch,
                scope='Finite40-env sampler/reward/gradient checks and original40 nominal20s replay; all optimizer steps intercepted, no trained PPO or parking improvement claim.')
            (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))
        finally:
            env.close()

    p = argparse.ArgumentParser(description=check_ppo_bc_finetune.__doc__)
    for name in ('source', 'checkpoint', 'prior', 'output'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--variant', choices=('v1', 'v2'), default='v1')
    check(p.parse_args())


def check_ppo_exploration():
    """Check wheel-only variance changes and saved recipe compatibility, no updates."""
    import copy
    from unittest.mock import patch

    import torch
    from ct_mjlab.envs import task_registry
    from ct_mjlab.smp.ppo import configure_smp, policy_observation_contract
    from ct_mjlab.smp.finetune import ACTION_STD, RECIPE_ISAAC_V2, checked_recipe
    from scripts.agent.imitation.check_ppo_finetune_resume import equal


    def run(args):
        torch.set_num_threads(1)
        args.output.mkdir(parents=True, exist_ok=False)
        cfg, train = task_registry.get_cfgs('smp')
        cfg.seed = train.seed = 42
        configure_smp(cfg, train, args.prior, policy_contract=policy_observation_contract(args.checkpoint),
                      bc_finetune='isaac-standup-v2')
        env, _ = task_registry.make_env('smp', env_cfg=cfg, train_cfg=train, num_envs=20)
        try:
            runner, _ = task_registry.make_alg_runner(env, 'smp', train_cfg=train)
            runner.load(str(args.checkpoint))
            original = copy.deepcopy(runner.alg.save())
            with torch.inference_mode():
                obs = env.get_observations()
                mean = runner.alg.actor(obs).clone()
            paths = []
            with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No updates')):
                for wheel in (.01, .02, .05):
                    runner.alg.set_wheel_std(wheel)
                    state = runner.alg.save()
                    assert state['bc_finetune']['recipe']['action_std'] == [.001, .001, wheel, .001, .001, wheel]
                    for key in ('critic_state_dict', 'optimizer_state_dict'):
                        equal(original[key], state[key])
                    for key in original['actor_state_dict']:
                        if key != 'distribution.std_param':
                            equal(original['actor_state_dict'][key], state['actor_state_dict'][key])
                    for key in original['bc_finetune']:
                        if key != 'recipe':
                            equal(original['bc_finetune'][key], state['bc_finetune'][key])
                    with torch.inference_mode():
                        torch.testing.assert_close(mean, runner.alg.actor(obs), atol=0, rtol=0)
                    path = args.output/f'untrained-wheel-{wheel}.pt'
                    runner.save(str(path)); paths.append(path)
                resumed, _ = task_registry.make_alg_runner(env, 'smp', train_cfg=train)
                resumed.load(str(paths[-1])); equal(runner.alg.save(), resumed.alg.save())
                assert resumed.alg.recipe['wheel_exploration_std'] == .05
                resumed.load(str(args.checkpoint)); equal(original, resumed.alg.save())
                assert 'wheel_exploration_std' not in resumed.alg.recipe
                bad = {**RECIPE_ISAAC_V2, 'wheel_exploration_std': .2,
                       'action_std': [.001, .001, .2, .001, .001, .2]}
                try:
                    checked_recipe(bad, RECIPE_ISAAC_V2)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Unsupported wheel variance accepted')
            assert tuple(RECIPE_ISAAC_V2['action_std']) == ACTION_STD
            result = dict(passed=True, optimizer_updates=0, num_envs=20,
                mean_network_critic_adam_reference_and_counts_unchanged=True,
                fixed_wheel_std_checked=[.01, .02, .05], leg_std=.001,
                checkpoint_roundtrip=True, old_checkpoint_restores_original_recipe=True,
                unsupported_recipe_rejected=True,
                checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                scope='Variance-only mutation and checkpoint roundtrip; no policy learning, no physics acceptance.')
            (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps(result, indent=2))
        finally:
            env.close()

    p = argparse.ArgumentParser(description=check_ppo_exploration.__doc__)
    for name in ('checkpoint', 'prior', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    run(p.parse_args())


def check_ppo_phase_mixing():
    """Check real staggered starts, motor gating and checkpoint state without updates."""
    import copy
    from unittest.mock import patch

    import torch
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui.runner import DirectMotorOnPolicyRunner
    from ct_mjlab.smp.ppo import configure_smp, checkpoint_bc_finetune, policy_observation_contract
    from scripts.agent.imitation.check_ppo_finetune_resume import equal


    def run(args):
        torch.set_num_threads(1)
        args.output.mkdir(parents=True, exist_ok=False)
        cfg, train = task_registry.get_cfgs('smp')
        cfg.seed = train.seed = 42
        configure_smp(cfg, train, args.prior, policy_contract=policy_observation_contract(args.checkpoint),
                      bc_finetune=checkpoint_bc_finetune(args.checkpoint))
        env, _ = task_registry.make_env('smp', env_cfg=cfg, train_cfg=train, num_envs=20)
        try:
            raw = env.unwrapped
            runner, _ = task_registry.make_alg_runner(env, 'smp', train_cfg=train)
            runner.load(str(args.checkpoint))
            before = copy.deepcopy(runner.alg.save())
            counter = raw.common_step_counter
            assert not hasattr(runner, 'phase_mixing')
            runner.enable_phase_mixing()
            dispatched = []

            def before_training(owner, num_learning_iterations, init_at_random_ep_len=False):
                assert owner is runner and num_learning_iterations == 1 and not init_at_random_ep_len
                assert owner._phase_mixing_ready
                assert raw.common_step_counter == counter
                assert raw.episode_length_buf.min() == 0 and raw.episode_length_buf.max() == 1900
                dispatched.append(True)

            with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No training')), \
                    patch.object(DirectMotorOnPolicyRunner, 'learn', before_training):
                runner.learn(1)
                runner.learn(1)  # 同一个活环境不能重复预运行。
            assert len(dispatched) == 2
            stats = runner.phase_mixing
            assert stats['prelude_runs'] == 1 and stats['prelude_control_steps_total'] == 2000
            assert stats['last_prelude']['phase_counts'] == [1, 1, 8, 10]
            assert stats['last_prelude']['target_age_steps'] == stats['last_prelude']['actual_age_steps']
            assert stats['last_prelude']['physical_failures'] == 0
            torch.testing.assert_close(raw._smp_reward.history.count,
                                       raw.episode_length_buf.clamp(max=10), atol=0, rtol=0)
            assert torch.equal(raw.command_manager.get_term('standup').policy_active,
                               raw.episode_length_buf >= 20)
            equal(before, runner.alg.save())
            torch.save(dict(qpos=raw.sim.data.qpos.cpu().clone(), qvel=raw.sim.data.qvel.cpu().clone(),
                age=raw.episode_length_buf.cpu().clone(),
                observations={k: v.cpu().clone() for k, v in env.get_observations().items()}), args.output/'phase-state.pt')
            runner.current_learning_iteration = runner.alg.completed_iterations-1
            runner.save(str(args.output/'untrained-phase.pt'))
            with torch.inference_mode(), patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No training')):
                obs = env.get_observations()
                for _ in range(24):
                    ages = raw.episode_length_buf.clone()
                    obs, _, _, _ = env.step(runner.alg.actor(obs, stochastic_output=True))
                    assert not raw.action_manager.get_term('pd').torques[ages < 20].any()
                    assert torch.isfinite(obs['actor']).all() and torch.isfinite(obs['critic']).all()
            equal(before, runner.alg.save())
            resumed, _ = task_registry.make_alg_runner(env, 'smp', train_cfg=train)
            resumed.load(str(args.output/'untrained-phase.pt'))
            equal(before, resumed.alg.save())
            assert resumed.phase_mixing == stats and not resumed._phase_mixing_ready
            resumed.load(str(args.checkpoint))
            assert not hasattr(resumed, 'phase_mixing')
            report = dict(passed=True, optimizer_updates=0, num_envs=20,
                true_physics_prelude_steps=2000, mixed_batch_steps=24,
                actor_critic_adam_reference_and_counters_unchanged=True,
                ground_hold_each_reset_checked=True, initial_reset_distribution_unchanged=True,
                sampling=stats, real_learn_dispatch_before_training=True,
                checkpoint_roundtrip=True, old_checkpoint_clears_sampler=True,
                checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                scope='Real20env staggered physics and mixed24-step batch, no parameter updates; not trained policy acceptance.')
            (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report, indent=2))
        finally:
            env.close()

    parser = argparse.ArgumentParser(description=check_ppo_phase_mixing.__doc__)
    for name in ('checkpoint', 'prior', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())
