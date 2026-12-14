"""imitation / smp checks. Run with python -m scripts.agent imitation <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def assess_ppo_smp_comparison():
    """Audit matched initial states and both explicitly budgeted PPO runs; no training."""
    import argparse,hashlib,json
    from types import SimpleNamespace
    import torch
    from scripts.agent.imitation.assess_smp_ppo import assess


    def check(args):
        root=args.run;initial=[];states=[];runs={}
        for group,weight in (('taskonly',0.),('smp',1.)):
            directory=root/group;run=json.loads((directory/'run.json').read_text())
            assert run['completed'] and run['authorized_iterations']==300 and run['num_envs']==2048 and run['seed']==42
            assert run['policy_steps']==7200 and run['checkpoint_iteration_index']==299
            path=Path(run['run_dir'])/'model_299.pt'
            assess(SimpleNamespace(checkpoint=path,prior=args.prior,expected_iterations=300,output=directory/'budget-check.json'))
            saved=torch.load(path,map_location='cpu',weights_only=False)
            assert saved['infos']['smp']['weight']==weight
            first=torch.load(directory/'initial.pt',map_location='cpu',weights_only=False)
            assert not first['optimizer_state_dict']['state'] and first['infos']['env_state']['common_step_counter']==0
            assert saved['infos']['bc_init']==first['infos']['bc_init']
            assert any(not torch.equal(v,saved['actor_state_dict'][k]) for k,v in first['actor_state_dict'].items())
            initial.append(first);states.append(torch.load(directory/'initial-state.pt',map_location='cpu',weights_only=False))
            runs[group]=dict(checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                smp_weight=weight,ppo_iterations=300,optimizer_steps=6000,actor_changed=True)
        def equal(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:equal(a[k],b[k])
            elif isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,atol=0,rtol=0)
            else:assert a==b
        for key in ('actor_state_dict','critic_state_dict','optimizer_state_dict'):equal(initial[0][key],initial[1][key])
        equal(states[0],states[1]);equal(initial[0]['infos']['bc_init'],initial[1]['infos']['bc_init'])
        report=dict(passed=True,total_authorized_iterations=600,actual_iterations_per_group=300,
            actual_optimizer_steps_per_group=6000,actual2048_initial_actor_critic_optimizer_physics_observations_delays_rng_identical=True,
            only_reward_contribution_differs=True,groups=runs,
            scope='One matched seed pair; budget, initialization and logs audited, not statistical superiority or behavior acceptance')
        (root/'training-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

    p=argparse.ArgumentParser(description=assess_ppo_smp_comparison.__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--prior',type=Path,required=True)
    check(p.parse_args())


def assess_smp_prior():
    """Assess a saved SMP prior and its training log; never updates model parameters."""

    import numpy as np
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from ct_mjlab.smp.dataset import MotionDataset
    from ct_mjlab.smp.features import WINDOW
    from ct_mjlab.smp.prior import MotionPrior, load_prior


    def assess(args):
        prior,saved = load_prior(args.checkpoint,args.device)
        prior.freeze()
        data = MotionDataset(args.dataset)
        if saved['dataset']['fingerprint'] != data.fingerprint:
            raise ValueError('Checkpoint dataset or split disagrees with evaluation inputs')
        iteration = saved['iteration']
        if args.expected_updates and iteration != args.expected_updates:
            raise ValueError('Checkpoint iteration differs from authorized first-run budget')
        assert all(torch.isfinite(value).all() for value in prior.state_dict().values())
        assert (prior.feature_std >= .2).all() and int(prior.ema_step) == iteration
        optimizer_steps = sorted({int(state['step']) for state in saved['optimizer_state_dict']['state'].values()})
        assert optimizer_steps == [iteration], optimizer_steps
        events = EventAccumulator(str(args.checkpoint.parent),size_guidance={'scalars':0}).Reload()
        train = events.Scalars('SMP/train_l1')
        steps = [event.step for event in train]
        assert steps == list(range(1,iteration+1)), 'Training logs are incomplete or exceed first-run budget'
        values = np.asarray([event.value for event in train])
        assert np.isfinite(values).all()

        training_args = json.loads((args.checkpoint.parent/'arguments.json').read_text())
        torch.manual_seed(training_args['seed'])
        initial = MotionPrior(prior.config).to(args.device).freeze()
        initial.feature_mean.copy_(prior.feature_mean)
        initial.feature_std.copy_(prior.feature_std)
        generator = torch.Generator().manual_seed(917)
        windows,labels = [],[]
        for name,starts in data._class_starts['validation'].items():
            chosen = starts[torch.randint(len(starts),(64,),generator=generator)]
            windows.append(data._frames['validation'][chosen[:,None]+torch.arange(WINDOW)])
            labels.extend([name]*64)
        windows = torch.cat(windows).to(args.device)
        noise = torch.randn(len(windows),300,generator=generator).to(args.device)
        timestep = torch.arange(len(windows),device=args.device)%50
        score_noise = torch.randn(3,len(windows),300,generator=generator).to(args.device)
        with torch.no_grad():
            normalized = prior.normalize(windows).flatten(1)
            noised = prior.add_noise(normalized,noise,timestep)
            before = (initial.denoiser(noised,timestep)-noise).abs().mean(-1)
            after = (prior.denoiser(noised,timestep)-noise).abs().mean(-1)
            ema = (prior.ema_denoiser(noised,timestep)-noise).abs().mean(-1)
            errors = prior.score_errors(windows,noise=score_noise)
            scores = prior.score(windows,noise=score_noise)
        assert all(torch.isfinite(value).all() for value in (before,after,ema,errors,scores))
        classes = {}
        for name in sorted(set(labels)):
            mask = torch.tensor([label == name for label in labels],device=args.device)
            classes[name] = dict(windows=int(mask.sum()),initial_l1=float(before[mask].mean()),
                trained_l1=float(after[mask].mean()),ema_l1=float(ema[mask].mean()),
                sds_error=float(errors[mask].mean()))
        return dict(passed=True,iteration=iteration,optimizer_steps=optimizer_steps,training_events=len(train),
            checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            dataset_fingerprint=data.fingerprint,classes=classes,
            train_first100=float(values[:100].mean()),train_last100=float(values[-100:].mean()),
            validation_initial_l1=float(before.mean()),validation_trained_l1=float(after.mean()),
            validation_ema_l1=float(ema.mean()),validation_improved=bool(after.mean()<before.mean()),
            validation_logged=[dict(step=e.step,value=e.value) for e in events.Scalars('SMP/validation_l1')],
            error_normalizer_count=int(prior.error_normalizer.count),assessment_optimizer_steps=0,
            scope='First-run budget/log/checkpoint and bounded heldout denoising checks; no PPO or behavior acceptance')


    def main():
        parser = argparse.ArgumentParser(description=assess_smp_prior.__doc__)
        parser.add_argument('--checkpoint',type=Path,required=True)
        parser.add_argument('--dataset',type=Path,action='append',required=True)
        parser.add_argument('--expected-updates',type=int)
        parser.add_argument('--device',default='cuda:0')
        parser.add_argument('--output',type=Path,required=True)
        args = parser.parse_args()
        torch.set_num_threads(1)
        report = dict(passed=False,assessment_optimizer_steps=0)
        try:
            report = assess(args)
        except Exception as exc:
            report['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(report,indent=2))

    main()


def check_ppo_smp_ablation():
    """Matched initialization and actual zero-SMP reward checks; never optimize."""
    import argparse,copy,json
    from dataclasses import asdict
    from unittest.mock import patch
    import torch
    from ct_mjlab.envs import task_registry
    from ct_mjlab.smp.ppo import configure_smp,checkpoint_smp_weight
    from ct_mjlab.wheel_angles import HANDOVER_OBSERVATION_CONTRACT


    @torch.inference_mode()
    def check(args):
        torch.set_num_threads(1);args.output.mkdir(parents=True,exist_ok=False);initial=[];rows=[]
        for weight in (0.,1.):
            cfg,train=task_registry.get_cfgs('smp');cfg.seed=train.seed=42
            configure_smp(cfg,train,args.prior,policy_contract=HANDOVER_OBSERVATION_CONTRACT,reward_weight=weight)
            if weight==0.:
                baseline=copy.deepcopy(asdict(cfg));agent=copy.deepcopy(asdict(train))
            else:
                target=asdict(cfg);baseline['rewards']['smp_motion']['params'].pop('reward_scale')
                # 默认地形工厂每次创建新lambda对象，比较其代码／闭包而非内存地址。
                left=baseline['scene']['terrain']['spec_fn'];right=target['scene']['terrain']['spec_fn']
                assert left.__code__==right.__code__ and left.__defaults__==right.__defaults__
                assert left.__closure__==right.__closure__==None
                baseline['scene']['terrain']['spec_fn']=right
                assert baseline==target
                other=asdict(train);agent['experiment_name']=other['experiment_name'];assert agent==other
            env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=20,device='cuda:0')
            try:
                runner,_=task_registry.make_alg_runner(env,'smp',train_cfg=train,device='cuda:0')
                runner.initialize_from_bc(args.bc);raw=env.unwrapped;obs=env.get_observations()
                state=dict(qpos=raw.sim.data.qpos.clone().cpu(),qvel=raw.sim.data.qvel.clone().cpu(),
                    actor={k:v.cpu().clone() for k,v in runner.alg._raw_actor.state_dict().items()},
                    critic={k:v.cpu().clone() for k,v in runner.alg._raw_critic.state_dict().items()},
                    observations={k:v.cpu().clone() for k,v in obs.items()},
                    leg_delay=raw.action_manager.get_term('pd').action_delay_steps.cpu().clone(),
                    wheel_delay=raw.action_manager.get_term('pd').wheel_action_delay_steps.cpu().clone(),
                    rng=torch.get_rng_state().clone(),cuda_rng=torch.cuda.get_rng_state().cpu().clone())
                initial.append(state)
                path=args.output/f'initial-{int(weight)}.pt';runner.save(str(path));assert checkpoint_smp_weight(path)==weight
                runner.load(str(path));raw_score=[]
                names=raw.reward_manager.active_terms;index=names.index('smp_motion')
                with patch.object(runner.alg.optimizer,'step',side_effect=AssertionError('Training forbidden')):
                    for _ in range(24):
                        obs,reward,done,extras=env.step(runner.alg.act(obs));runner.alg.process_env_step(obs,reward,done,extras)
                        values=raw.reward_manager._step_reward*raw.step_dt
                        torch.testing.assert_close(values.sum(-1),reward,atol=2e-6,rtol=2e-5)
                        torch.testing.assert_close(values[:,index],raw._smp_reward.last_reward*raw.step_dt*weight,atol=1e-7,rtol=1e-6)
                        if weight==0.:assert not values[:,index].any()
                        raw_score.append(float(raw._smp_reward.last_reward.mean()))
                    runner.alg.compute_returns(obs)
                assert not runner.alg.optimizer.state
                saved=torch.load(path,map_location='cpu',weights_only=False)
                saved['infos']['smp']['weight']=1.-weight;bad=args.output/f'mismatch-{int(weight)}.pt';torch.save(saved,bad)
                try:runner.load(str(bad))
                except ValueError:pass
                else:raise AssertionError('Cross-reward checkpoint accepted')
                rows.append(dict(weight=weight,mean_raw_smp_score=sum(raw_score)/len(raw_score),optimizer_updates=0))
            finally:env.close()
        def equal(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:equal(a[k],b[k])
            else:torch.testing.assert_close(a,b,atol=0,rtol=0)
        equal(initial[0],initial[1]);torch.save(initial[0],args.output/'matched-initial-state.pt')
        report=dict(passed=True,optimizer_updates=0,num_envs=20,rollout_steps_each=24,
            identical_actor_critic_initial_physical_state_observations_delays_and_rng=True,
            configs_only_differ_in_smp_reward_and_log_directory=True,actual_zero_smp_contribution=True,
            state_refresh_and_prior_scoring_kept_in_both=True,cross_reward_resume_rejected=True,rows=rows)
        (args.output/'check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

    p=argparse.ArgumentParser(description=check_ppo_smp_ablation.__doc__)
    for name in ('bc','prior','output'):p.add_argument('--'+name,type=Path,required=True)
    check(p.parse_args())


def check_smp_ppo():
    """Finite SMP/PPO integration and score probes; never learn/update/optimizer.step."""
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np
    import torch

    from ct_mjlab.envs import task_registry
    from ct_mjlab.smp.dataset import MotionDataset
    from ct_mjlab.smp.features import motion_features
    from ct_mjlab.smp.ppo import configure_smp, SmpOnPolicyRunner

    ROOT = Path(__file__).resolve().parents[3]


    def score_probes(term, manifests):
        dataset = MotionDataset(manifests)
        prior = term.prior
        generator = torch.Generator().manual_seed(823)
        windows = dataset.sample('validation', 384, generator).to(prior.feature_mean.device)
        noise = torch.randn(3, len(windows), 300, generator=generator).to(windows.device)
        bad_gravity = windows.clone()
        bad_gravity[:, :, 1:4] *= -1  # 保留其余字段，仅探测倒置重力方向。
        bad_speed = windows.clone()
        bad_speed[:, :, 4:10] = 8.
        bad_speed[:, :, 18:24] = 100.
        shuffled = windows[:, torch.randperm(10, generator=generator)]
        with torch.no_grad():
            errors = {name: prior.score_errors(value, noise=noise) for name, value in (
                ('demonstration', windows), ('inverted_gravity_probe', bad_gravity),
                ('extreme_velocity_probe', bad_speed), ('shuffled_time_probe', shuffled))}
            # 固定示范尺度仅供配对比较，不写入在线策略误差统计。
            scale = errors['demonstration'].mean(0).clamp_min(1e-4)
            scores = {name: torch.exp(-6*(value/scale).mean(-1)) for name, value in errors.items()}
        result = {name: dict(error_mean=float(value.mean()), reward_mean=float(scores[name].mean()))
                  for name, value in errors.items()}
        result['paired_lower_score_fraction'] = {
            name: float((score < scores['demonstration']).float().mean())
            for name, score in scores.items() if name != 'demonstration'}
        result['scope'] = 'synthetic perturbations of heldout windows; not physical bad-motion acceptance'
        return result


    def render_initial(raw, output):
        import mujoco
        from PIL import Image, ImageDraw
        model = raw.sim.mj_model
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=240, width=320)
        canvas = Image.new('RGB', (5*320, 4*240), 'white')
        try:
            for index in range(20):
                data.qpos[:] = raw.sim.data.qpos[index].cpu().numpy()
                data.qvel[:] = raw.sim.data.qvel[index].cpu().numpy()
                mujoco.mj_forward(model, data)
                camera = mujoco.MjvCamera()
                camera.lookat[:] = data.body('robot/base_link').xpos
                camera.distance, camera.azimuth, camera.elevation = 1.2, 120., -20.
                renderer.update_scene(data, camera=camera)
                tile = Image.fromarray(renderer.render())
                ImageDraw.Draw(tile).text((8, 8), f'Env {index+1} / t=0', fill='white')
                canvas.paste(tile, ((index % 5)*320, (index//5)*240))
            canvas.save(output)
        finally:
            renderer.close()


    @torch.inference_mode()
    def run(args):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        env_cfg, train_cfg = task_registry.get_cfgs('smp')
        original, _ = task_registry.get_cfgs('smp')
        env_cfg.seed = train_cfg.seed = 42
        configure_smp(env_cfg, train_cfg, args.prior)
        assert 'smp_motion' not in original.rewards
        assert original.actions['pd'].ground_start_hold_s == .2
        env, _ = task_registry.make_env('smp', env_cfg=env_cfg, train_cfg=train_cfg,
                                        num_envs=20, device=args.device)
        raw, report = env.unwrapped, {}
        try:
            term = raw._smp_reward
            root = raw.scene['robot'].data
            initial_qpos, initial_qvel = raw.sim.data.qpos.clone(), raw.sim.data.qvel.clone()
            assert torch.equal(initial_qvel, torch.zeros_like(initial_qvel))
            torch.testing.assert_close(root.root_link_quat_w,
                root.root_link_quat_w.new_tensor([1., 0., 0., 0.]).expand(20, -1))
            torch.testing.assert_close(root.root_link_pos_w[:, 2]-raw.scene.env_origins[:, 2],
                                      torch.full((20,), .25, device=args.device))
            assert raw.command_manager.get_term('standup').ground_start.all()
            assert (raw.command_manager.get_term('standup').command[:, :2] == 0).all()
            command = raw.command_manager.get_term('standup')
            action = raw.action_manager.get_term('pd')
            assert action.cfg.ground_start_hold_s == .2 and action._ground_hold().all()
            assert not command.policy_active.any() and not command.extra_flags()[:, 1].any()
            # 不推进物理：检查0.20秒边界前后，观测标志与实际电机门控一致。
            action.process_actions(torch.zeros(20, 6, device=args.device))
            action.apply_actions()
            assert not action.torques.any()
            for age in (19, 20):
                raw.episode_length_buf.fill_(age)
                assert bool(command.policy_active.all()) == (age == 20)
                assert bool(action._ground_hold().all()) == (age == 19)
                action.apply_actions()
                assert bool((action.torques.abs().amax(-1) > 1e-3).all()) == (age == 20)
            raw.episode_length_buf.zero_()
            report['startup_control'] = dict(ground_start_hold_s=.2,
                inactive_in_all_initial_observations=True, first_requested_torques_zero=True,
                boundary_019s_inactive_020s_active=True,
                non_smp_ground_start_hold_s=original.actions['pd'].ground_start_hold_s)
            # 覆盖1.5秒之后、站稳后、反复重采样；不需要启动长训练验证命令分支。
            ages = raw.episode_length_buf.clone()
            stable = command.stable_time.clone()
            recovered = command.recovered.clone()
            for age, stood in ((151, False), (501, True), (1501, False)):
                raw.episode_length_buf.fill_(age)
                command.stable_time.fill_(.6 if stood else 0.)
                command.recovered.fill_(stood)
                command._resample_command(torch.arange(20, device=args.device))
                command._update_command(torch.arange(20, device=args.device))
                assert (command.command[:, :2] == 0).all()
                assert command.zero_hold.all() and command.standing.all() and not command.heading.any()
            raw.episode_length_buf.copy_(ages)
            command.stable_time.copy_(stable)
            command.recovered.copy_(recovered)
            report['initial'] = dict(root_height_m=.25, quaternion_wxyz=[1, 0, 0, 0],
                all_initial_velocities_zero=True, same_negative_branch_as_teacher=True,
                sampled_distinct_poses=len(torch.unique(initial_qpos, dim=0)),
                qpos=initial_qpos.cpu().tolist())
            if args.render_initial:
                render_initial(raw, args.output.with_name('initial-20.png'))
            runner, _ = task_registry.make_alg_runner(env, 'smp', train_cfg=train_cfg,
                                                      device=args.device)
            assert isinstance(runner, SmpOnPolicyRunner)
            before = {key: value.detach().clone() for key, value in term.prior.denoiser.state_dict().items()}
            obs = env.get_observations()
            smp_values, task_values = [], []
            # 走真实PPO采样和returns路径，但禁止优化器更新。
            with patch.object(runner.alg.optimizer, 'step', side_effect=AssertionError('Training forbidden')):
                with torch.inference_mode():
                    for tick in range(train_cfg.num_steps_per_env):
                        actions = runner.alg.act(obs)
                        obs, rewards, dones, extras = env.step(actions)
                        runner.alg.process_env_step(obs, rewards, dones, extras)
                        assert obs['actor'].shape == (20, 39) and obs['critic'].shape == (20, 82)
                        assert torch.isfinite(rewards).all()
                        assert all(torch.isfinite(obs[name]).all() for name in ('actor', 'critic'))
                        if tick < 9:
                            assert not term.last_valid.any()
                        else:
                            assert term.last_valid.all()
                        smp_values.append(float(term.last_reward.mean()*raw.step_dt))
                        task_values.append(float((rewards-term.last_reward*raw.step_dt).mean()))
                    runner.alg.compute_returns(obs)
            assert not runner.alg.optimizer.state
            assert int(term.prior.error_normalizer.count) == 0
            assert int(term.prior.error_normalizer.pending_count) == 0
            torch.testing.assert_close(term.prior.error_normalizer.mean_abs, torch.ones(3, device=args.device))
            assert not any(param.requires_grad or param.grad is not None for param in term.prior.parameters())
            for key, value in term.prior.denoiser.state_dict().items():
                torch.testing.assert_close(value, before[key], atol=0, rtol=0)
            # 真实在线读取与离线公共函数完全同源。
            torch.testing.assert_close(term.history.frames[:, -1],
                                      motion_features(**term.reader.read()), atol=0, rtol=0)
            saved_frames = term.history.frames[[1, 3]].clone()
            saved_count = term.history.count[[1, 3]].clone()
            raw.reset(env_ids=torch.tensor([0, 2], device=args.device))
            assert not command.policy_active[[0, 2]].any() and action._ground_hold()[[0, 2]].all()
            assert not term.history.count[[0, 2]].any()
            torch.testing.assert_close(term.history.frames[[1, 3]], saved_frames, atol=0, rtol=0)
            torch.testing.assert_close(term.history.count[[1, 3]], saved_count, atol=0, rtol=0)
            with torch.inference_mode():
                for _ in range(10):
                    env.step(torch.zeros(20, 6, device=args.device))
            assert term.last_valid.all()
            # 强制倒置其中一个世界，确认终止后只清空它的历史。
            inverted_root = raw.scene['robot'].data.default_root_state[[0]].clone()
            inverted_root[:, :3] = raw.scene.env_origins[[0]]
            inverted_root[:, 2] += .6
            inverted_root[:, 3:7] = inverted_root.new_tensor([0., 1., 0., 0.])
            raw.scene['robot'].write_root_state_to_sim(inverted_root,
                                                      env_ids=torch.tensor([0], device=args.device))
            raw.sim.forward()
            with torch.inference_mode():
                _, _, dones, _ = env.step(torch.zeros(20, 6, device=args.device))
            assert dones[0] and not term.history.count[0] and term.history.count[1] == 10
            with tempfile.TemporaryDirectory() as directory:
                from dataclasses import asdict
                from mjlab.utils.os import dump_yaml
                dump_yaml(Path(directory)/'env.yaml', asdict(env_cfg))
                dump_yaml(Path(directory)/'agent.yaml', asdict(train_cfg))
                path = str(Path(directory)/'untrained_roundtrip.pt')
                runner.save(path)
                normalizer = {key: value.clone() for key, value in term.prior.error_normalizer.state_dict().items()}
                rng = term.generator.get_state().clone()
                term.prior.error_normalizer.mean_abs.fill_(123.)
                term.generator.manual_seed(1)
                runner.load(path)
                for key, value in normalizer.items():
                    torch.testing.assert_close(term.prior.error_normalizer.state_dict()[key], value, atol=0, rtol=0)
                assert torch.equal(term.generator.get_state(), rng)
                saved = torch.load(path, map_location='cpu', weights_only=False)
                saved['infos']['smp_normalizer']['mean_abs'].fill_(2.)
                invalid = Path(directory)/'adaptive_scale.pt'
                torch.save(saved, invalid)
                try:
                    runner.load(str(invalid))
                except ValueError:
                    pass
                else:
                    raise AssertionError('Adaptive error statistics accepted by fixed-unit profile')
                from ct_mjlab.smp.ppo import ADAPTIVE_STAND_PROFILE
                saved['infos']['experiment_profile_contract'] = ADAPTIVE_STAND_PROFILE
                saved['infos']['smp_normalizer']['mean_abs'].fill_(1.)
                torch.save(saved, invalid)
                try:
                    runner.load(str(invalid))
                except ValueError:
                    pass
                else:
                    raise AssertionError('Old adaptive profile accepted for fixed-unit resume')
                term.contract['ground_start_hold_s'] = 0.
                try:
                    runner.load(path)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Mismatched startup hold accepted')
                term.contract['ground_start_hold_s'] = .2
                term.contract['prior_sha256'] = 'wrong'
                try:
                    runner.load(path)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Mismatched prior accepted')
                term.contract['prior_sha256'] = term.digest
                from ct_mjlab.scripts.eval import evaluate_seed
                result, rows, _ = evaluate_seed(SimpleNamespace(
                    num_envs=2, start_mode='force', smp_prior=args.prior, device=args.device,
                    checkpoint=Path(path), capture=False, steps=4, knockdown_at=None,
                    knockdown_speed=(18., 28.)), 42)
                assert len(rows) == 2 and result['extras']['ground_start_envs'] == 2
            # 初始随机策略在真实训练随机化下采样2秒，只测奖励明细，不保存新策略。
            obs, _ = raw.reset(seed=42)
            contributions, episode_ages = [], []
            names = raw.reward_manager.active_terms
            smp_index = names.index('smp_motion')
            with patch.object(runner.alg.optimizer, 'step', side_effect=AssertionError('Training forbidden')):
                for _ in range(200):
                    age = (raw.episode_length_buf.clone()+1)*raw.step_dt
                    obs, rewards, _, _ = env.step(runner.alg.act(obs))
                    values = raw.reward_manager._step_reward*raw.step_dt
                    torch.testing.assert_close(values.sum(-1), rewards, atol=2e-6, rtol=2e-5)
                    contributions.append(values.cpu().numpy().copy())
                    episode_ages.append(age.cpu().numpy().copy())
            values, ages = np.asarray(contributions), np.asarray(episode_ages)
            smp = values[:, :, smp_index]
            task = np.delete(values, smp_index, axis=-1)
            positive, penalty = task.clip(min=0).sum(-1), -task.clip(max=0).sum(-1)
            shares = {}
            for name, mask in (('startup_hold', ages <= .200001), ('rise', ages > .200001)):
                s, p, n = smp[mask], positive[mask], penalty[mask]
                shares[name] = dict(environment_steps=int(mask.sum()),
                    smp_share_of_positive=float(s.sum()/(s.sum()+p.sum())),
                    smp_share_of_absolute=float(s.sum()/(s.sum()+p.sum()+n.sum())),
                    mean_step_smp=float(s.mean()), mean_step_task_net=float((p-n).mean()),
                    contributions={key: float(values[:, :, i][mask].sum()) for i, key in enumerate(names)})
            np.savez_compressed(args.output.with_name('initial-policy-rewards.npz'),
                                contributions=values, episode_age_s=ages)
            report['initial_random_policy_reward_shares'] = shares
            assert not runner.alg.optimizer.state and int(term.prior.error_normalizer.count) == 0
            assert not term.prior.error_normalizer.pending_count and not term.prior.error_normalizer.pending_sum.any()
            for key, value in term.prior.denoiser.state_dict().items():
                torch.testing.assert_close(value, before[key], atol=0, rtol=0)
            if args.dataset:
                report['score_probes'] = score_probes(term, args.dataset)
            report.update(passed=True, num_envs=20, physics_dt=raw.physics_dt, policy_dt=raw.step_dt,
                observation_shapes={'actor': [20, 39], 'critic': [20, 82]}, actions=6,
                ppo_sample_steps=24, optimizer_updates=0, prior_frozen=True,
                normalizer_count_after_rollout=0, fixed_unit_scale=True,
                adaptive_checkpoint_statistics_rejected=True, partial_reset_and_warmup=True,
                old_adaptive_profile_rejected=True, initial_policy_diagnostic_seconds=2.,
                inverted_autoreset=True, checkpoint_normalizer_rng_roundtrip=True,
                eval_entry_finite_steps=4, configuration_yaml_serialization=True,
                mismatched_prior_rejected=True, task_configuration_unchanged_without_opt_in=True,
                mismatched_startup_hold_rejected=True,
                commands_zero_before_and_after_standing_and_resampling=True,
                mean_scaled_smp_reward=float(np.mean(smp_values)), mean_task_reward=float(np.mean(task_values)),
                prior_sha256=term.digest,
                sources={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in [Path(__file__), ROOT/'mjlab_training/src/ct_mjlab/smp/ppo.py',
                             ROOT/'mjlab_training/src/ct_mjlab/utils/task_registry.py',
                             ROOT/'mjlab_training/src/ct_mjlab/scripts/train.py',
                             ROOT/'mjlab_training/src/ct_mjlab/scripts/check.py',
                             ROOT/'mjlab_training/src/ct_mjlab/scripts/eval.py',
                             ROOT/'mjlab_training/src/ct_mjlab/scripts/play.py']},
                scope='finite rollout/returns/serialization and synthetic score probes; no PPO training or behavior acceptance')
            args.output.write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps({key: value for key, value in report.items() if key not in ('initial', 'sources')}, indent=2))
        finally:
            env.close()

    parser = argparse.ArgumentParser(description=check_smp_ppo.__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, action='append')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--render-initial', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


def check_smp_reward_scale():
    """Measure actual reward contributions on live student-PD teacher motion; no learning."""
    from dataclasses import asdict

    import numpy as np
    import torch
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg

    from ct_mjlab.envs import task_registry
    from ct_mjlab.smp.dataset import MotionDataset
    from ct_mjlab.smp.ppo import configure_smp
    from scripts.agent.imitation.check_lqr_student_closed_loop import BridgeCfg, digest, teacher_failed
    from scripts.agent.imitation.check_smp_policy_source import balance_substep

    ROOT = Path(__file__).resolve().parents[3]


    @torch.inference_mode()
    def run(args):
        args.output.mkdir(parents=True, exist_ok=False)
        dataset = MotionDataset([args.initials])
        records = []
        for episode in dataset.episodes:
            with np.load(episode['path']) as trace:
                records.append((trace['initial_qpos'].copy(), trace['initial_qvel'].copy()))
        cfg, train = task_registry.get_cfgs('smp', play=True)
        configure_smp(cfg, train, args.prior, play=False)
        cfg.seed, cfg.auto_reset = 42, False
        cfg.actions['pd'] = BridgeCfg(**{k: v for k, v in vars(cfg.actions['pd']).items() if k != 'class_type'})
        cfg.actions['pd'].action_delay_s = None
        cfg.actions['pd'].randomize_delays = False
        cfg.actions['pd'].action_delay_choices_s = (.002, .004)
        cfg.terminations['teacher_failed'] = TerminationTermCfg(func=teacher_failed)
        cfg.metrics['source_balance'] = MetricsTermCfg(func=balance_substep, per_substep=True, reduce='last')
        pairs = [(leg, wheel) for leg in (.002, .004) for wheel in (.002, .004)]
        count = len(records)*len(pairs)
        env, _ = task_registry.make_env('smp', env_cfg=cfg, train_cfg=train,
                                       num_envs=count, device=args.device)
        try:
            raw = env.unwrapped
            raw.reset(seed=42)
            action, term = raw.action_manager.get_term('pd'), raw._smp_reward
            before = {k: v.clone() for k, v in term.prior.state_dict().items()}
            qpos = torch.tensor(np.asarray([q for pair in pairs for q, v in records]), device=args.device)
            qvel = torch.tensor(np.asarray([v for pair in pairs for q, v in records]), device=args.device)
            qpos[:, :2] = raw.scene.env_origins[:, :2]
            raw.sim.data.qpos.copy_(qpos)
            raw.sim.data.qvel.copy_(qvel)
            raw.sim.forward()
            action.action_delay_steps[:] = torch.tensor([round(a/.002) for a, b in pairs], device=args.device).repeat_interleave(len(records))
            action.wheel_action_delay_steps[:] = torch.tensor([round(b/.002) for a, b in pairs], device=args.device).repeat_interleave(len(records))
            raw._source_weight = float(raw.sim.get_default_field('body_mass')[raw.scene['robot'].indexing.body_ids].sum())*9.81
            raw._source_probe = dict(live=torch.ones(count, dtype=torch.bool, device=args.device),
                hold=torch.zeros(count, dtype=torch.long, device=args.device),
                strict_run=torch.zeros(count, dtype=torch.long, device=args.device),
                strict_ever=torch.zeros(count, dtype=torch.bool, device=args.device))
            names = raw.reward_manager.active_terms
            index = names.index('smp_motion')
            buffers = {k: [] for k in ('contributions', 'score', 'valid', 'alive', 'qpos', 'qvel', 'phase', 'features')}
            for tick in range(2000):
                live = raw._source_probe['live'].clone()
                _, rewards, done, _ = env.step(torch.zeros(count, 6, device=args.device))
                # 管理器保存的是每秒奖励率；这里乘一次dt，核对策略实际收到的奖励。
                contributions = raw.reward_manager._step_reward*raw.step_dt
                torch.testing.assert_close(contributions.sum(-1), rewards, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(contributions[:, index], term.last_reward*raw.step_dt, atol=1e-7, rtol=1e-6)
                assert torch.isfinite(contributions).all()
                values = dict(contributions=contributions, score=term.last_reward, valid=term.last_valid,
                    alive=live, qpos=raw.sim.data.qpos, qvel=raw.sim.data.qvel,
                    phase=action.teacher.controller.standup.phase, features=term.history.frames[:, -1])
                for key, value in values.items():
                    buffers[key].append(value.cpu().numpy().copy())
                raw._source_probe['live'] &= ~done.bool()
                if tick < 20:
                    assert not action.torques.any()
                if tick < 1999 and done.any():
                    raise RuntimeError('Teacher terminated before 20s; preserve failure instead of mixing reset episodes')
                if tick % 500 == 0:
                    print(f't={(tick+1)*.01:.2f}s live={int(live.sum())}/{count}', flush=True)
            arrays = {k: np.asarray(v) for k, v in buffers.items()}
            times = (np.arange(2000)+1)*.01
            smp = arrays['contributions'][:, :, index]
            task = np.delete(arrays['contributions'], index, axis=-1)
            positive = task.clip(min=0).sum(-1)
            negative = -task.clip(max=0).sum(-1)
            intervals = {}
            for name, left, right in (('startup_hold', 0., .2), ('rise', .2, 2.),
                                       ('standing', 2., 20.), ('late', 15., 20.)):
                mask = np.broadcast_to(((times > left+1e-8) & (times <= right+1e-8))[:, None], smp.shape)
                s, p, n = smp[mask], positive[mask], negative[mask]
                intervals[name] = dict(environment_steps=int(mask.sum()), mean_score=float(arrays['score'][mask].mean()),
                    smp_sum=float(s.sum()), task_positive_sum=float(p.sum()), task_penalty_abs_sum=float(n.sum()),
                    smp_share_of_positive=float(s.sum()/(s.sum()+p.sum())),
                    smp_share_of_absolute=float(s.sum()/(s.sum()+p.sum()+n.sum())),
                    mean_step_smp=float(s.mean()), mean_step_task_net=float((p-n).mean()),
                    contributions={key: float(arrays['contributions'][:, :, i][mask].sum()) for i, key in enumerate(names)})
            for key, value in before.items():
                torch.testing.assert_close(term.prior.state_dict()[key], value, atol=0, rtol=0)
            np.savez_compressed(args.output/'trace.npz', **arrays, time=times,
                                initial_qpos=qpos.cpu().numpy(), initial_qvel=qvel.cpu().numpy())
            report = dict(passed=True, optimizer_updates=0, num_envs=count, seconds=20,
                physics_dt=raw.physics_dt, action_dt=raw.step_dt, profile=term.contract,
                prior_sha256=digest(args.prior), dataset_fingerprint=dataset.fingerprint,
                reward_weights={name: raw.reward_manager.get_term_cfg(name).weight for name in names},
                intervals=intervals, prior_parameters_and_statistics_unchanged=True,
                normalizer_count=int(term.prior.error_normalizer.count),
                strict_rise=int(raw._source_probe['strict_ever'].sum()),
                final_balance=int((raw._source_probe['hold'] >= 500).sum()),
                delay_pairs_s=pairs, episode_ids=[e['episode_id'] for e in dataset.episodes],
                xml_sha256=dataset.xml_sha256, trace_sha256=digest(args.output/'trace.npz'),
                source_sha256={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__),
                    ROOT/'mjlab_training/src/ct_mjlab/smp/ppo.py', ROOT/'scripts/agent/imitation/check_lqr_student_closed_loop.py']},
                scope='Actual RewardManager sums during nominal live teacher-to-student-PD motion; no PPO training or training randomization. Positive share excludes negative penalties from denominator; signed net is reported separately.')
            (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
            from mjlab.utils.os import dump_yaml
            dump_yaml(args.output/'env.yaml', asdict(cfg))
            print(json.dumps(dict(intervals=intervals, strict_rise=report['strict_rise'], final_balance=report['final_balance']), indent=2))
        finally:
            env.close()

    parser = argparse.ArgumentParser(description=check_smp_reward_scale.__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--initials', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


def diagnose_smp_score_noise():
    """Measure score randomness on fixed late windows versus adjacent-state changes."""

    import numpy as np
    import torch
    from ct_mjlab.smp.prior import load_prior
    from mjlab.utils.torch import configure_torch_backends


    @torch.inference_mode()
    def run(args):
        torch.set_num_threads(1)
        configure_torch_backends(allow_tf32=False)
        with np.load(args.trace) as data:
            features = data['features'].copy()
        ticks = np.linspace(1510, 1990, 64).astype(int)
        envs = np.arange(64) % features.shape[1]
        windows = np.stack([features[t-9:t+1, e] for t, e in zip(ticks, envs)])
        following = np.stack([features[t-8:t+2, e] for t, e in zip(ticks, envs)])
        prior, _ = load_prior(args.prior, 'cuda:0')
        prior.freeze()
        # 与当前在线SMP完全相同的固定单位尺度。
        prior.error_normalizer.mean_abs.fill_(1.)
        x = torch.as_tensor(windows, device='cuda:0')
        y = torch.as_tensor(following, device='cuda:0')
        generator = torch.Generator(device='cuda:0').manual_seed(20261026)
        scores, differences = [], []
        for _ in range(args.draws):
            noise = torch.randn(3, len(x), 300, device='cuda:0', generator=generator)
            a = torch.exp(-6*prior.score_errors(x, noise=noise).mean(-1))
            b = torch.exp(-6*prior.score_errors(y, noise=noise).mean(-1))
            scores.append(a.cpu().numpy()); differences.append((b-a).cpu().numpy())
        scores, differences = np.asarray(scores), np.asarray(differences)
        velocity = features[ticks, envs, 4:6]; next_velocity = features[ticks+1, envs, 4:6]
        def speed_reward(v):
            error = np.square(v).sum(-1)
            return np.exp(-error/.02**2)+.2*(np.exp(-error/.2**2)-1.)
        delta = speed_reward(next_velocity)-speed_reward(velocity)
        report = dict(completed=True, optimizer_updates=0, windows=64, draws=args.draws,
            fixed_window_score_std_mean=float(scores.std(0, ddof=1).mean()),
            fixed_window_score_std_median=float(np.median(scores.std(0, ddof=1))),
            adjacent_window_common_noise_mean_abs_change=float(np.abs(differences.mean(0)).mean()),
            adjacent_velocity_reward_mean_abs_change=float(np.abs(delta).mean()),
            mean_score=float(scores.mean()),
            trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
            prior_sha256=hashlib.sha256(args.prior.read_bytes()).hexdigest(),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            scope='Reward rates before common dt; fixed windows isolate scoring randomness, common-noise adjacent windows isolate state dependence. Not policy-gradient causal attribution.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2))

    parser = argparse.ArgumentParser(description=diagnose_smp_score_noise.__doc__)
    for name in ('trace', 'prior', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--draws', type=int, default=64)
    run(parser.parse_args())


def render_ppo_smp_comparison():
    """Uncut20s four-panel teacher/BC/task-only/SMP replay from recorded physical states."""
    import argparse,json
    import imageio.v2 as imageio
    import mujoco,numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from ct_mjlab.envs import task_registry
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    def render(args):
        runs=[args.baseline,args.run/'taskonly/evaluation',args.run/'smp/evaluation']
        reports=[json.loads((p/'result.json').read_text()) for p in runs]
        for p,r in zip(runs,reports):assert digest(p/'trace.npz')==r['trace_sha256']
        manifest=json.loads(args.dataset.read_text());rows=[r['rows'][args.env] for r in reports]
        key=lambda r:(r['group_id'],r['leg_delay_s'],r['wheel_delay_s'])
        assert key(rows[0])==key(rows[1])==key(rows[2])
        teacher=next(e for e in manifest['episodes'] if key(e)==key(rows[0]))
        teacher_path=args.dataset.parent/teacher['path'];assert digest(teacher_path)==teacher['sha256']
        clips=[]
        with np.load(teacher_path) as d:clips.append((d['qpos'].copy(),d['qvel'].copy(),d['initial_qpos'].copy()))
        for p,row in zip(runs,rows):
            with np.load(p/'trace.npz') as d:
                n=int(d['alive'][:,args.env].sum())
                clips.append((d['qpos'][:n,args.env].copy(),d['qvel'][:n,args.env].copy(),d['initial_qpos'][args.env].copy()))
        for q,v,initial in clips:
            np.testing.assert_allclose(initial[2:],clips[0][2][2:],atol=1e-6)
            q[:,:2]-=initial[:2];initial[:2]=0
        args.output.mkdir(parents=True,exist_ok=False)
        cfg,train=task_registry.get_cfgs('smp',play=True)
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=1)
        renderer=None
        try:
            model=env.unwrapped.sim.mj_model;model.vis.global_.offwidth=640;model.vis.global_.offheight=360
            renderer=mujoco.Renderer(model,width=640,height=360);data=mujoco.MjData(model)
            camera=mujoco.MjvCamera();camera.azimuth=100;camera.elevation=-18;camera.distance=1.25
            option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
            font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',18)
            titles=['LQR教师→学生PD','训练前BC','仅任务奖励PPO · 300轮','PPO＋SMP · 300轮']
            movie=args.output/'comparison.mp4'
            with imageio.get_writer(movie,fps=60,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-movflags','+faststart']) as writer:
                for frame in range(1200):
                    t=frame/60;canvas=Image.new('RGB',(1280,920),'#18212b');draw=ImageDraw.Draw(canvas)
                    for i,(q,v,initial) in enumerate(clips):
                        x,y=(i%2)*640,(i//2)*460;index=max(0,round(t/.01)-1);ended=index>=len(q);index=min(index,len(q)-1)
                        data.qpos[:]=initial if frame==0 else q[index];data.qvel[:]=0 if frame==0 or ended else v[index]
                        camera.lookat[:]=[data.qpos[0],data.qpos[1],.20]
                        mujoco.mj_forward(model,data);renderer.update_scene(data,camera=camera,scene_option=option)
                        canvas.paste(Image.fromarray(renderer.render()),(x,y+100))
                        if ended:status='已终止，之后画面定格'
                        elif i==0:status='合格教师示范'
                        else:
                            row=rows[i-1];status=f'本回合 起立{int(row["strict_rise"])} 平衡{int(row["final_balance_v31"])} 停车{int(row["qualified"])}'
                        draw.text((x+10,y+7),titles[i],font=font,fill='white')
                        draw.text((x+10,y+36),f't={t:.2f}s · 位移{np.linalg.norm(data.qpos[:2]):.2f}m · case{args.env}',font=font,fill='white')
                        draw.text((x+10,y+65),status,font=font,fill='#ffaaaa' if ended else '#c7e4f3')
                    writer.append_data(np.asarray(canvas))
            reader=imageio.get_reader(movie);assert reader.count_frames()==1200
            for n in (0,600,1199):
                frame=reader.get_data(n)
                if n==600:imageio.imwrite(args.output/'poster.png',frame)
            reader.close()
            result=dict(frames=1200,fps=60,seconds=20,environment=args.env,leg_delay_s=rows[0]['leg_delay_s'],wheel_delay_s=rows[0]['wheel_delay_s'],
                video_sha256=digest(movie),teacher_sha256=teacher['sha256'],rows=rows,
                trace_sha256=[r['trace_sha256'] for r in reports],renderer_sha256=digest(__file__),
                scope='Actual saved states; fixed original case, complete20s, explicitly freezes after termination; no resimulation or cherry-picked success montage')
            (args.output/'video.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
        finally:
            if renderer is not None:renderer.close()
            env.close()

    p=argparse.ArgumentParser(description=render_ppo_smp_comparison.__doc__)
    for name in ('run','baseline','dataset','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--env',type=int,default=0);render(p.parse_args())
