"""imitation / ppo analysis. Run with python -m scripts.agent imitation <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def analyze_ppo_bc_anchor():
    """Measure trained action changes on fixed recorded BC states; no optimization."""
    import argparse, hashlib, json
    import numpy as np
    import torch
    from ct_mjlab.bc import load_actor


    from scripts.agent.shared.files import sha256 as digest


    @torch.inference_mode()
    def analyze(args):
        torch.set_num_threads(1)
        bc, _ = load_actor(args.bc, 'cpu'); policy, _ = load_actor(args.bc, 'cpu')
        state = torch.load(args.ppo, map_location='cpu', weights_only=False)
        policy.load_state_dict(state['actor_state_dict'])
        with np.load(args.trace) as d: obs = d['observation'].copy()
        sigma = state['actor_state_dict']['distribution.std_param'].numpy()
        result = {}
        for name, interval in (('rise', slice(20, 200)), ('late5s', slice(1500, 2000))):
            inputs = torch.from_numpy(obs[interval].reshape(-1, 39))
            change = policy.mlp(inputs)-bc.mlp(inputs)
            delta = change.numpy()
            result[name] = dict(action_rms_per_motor=np.sqrt(np.square(delta).mean(0)).tolist(),
                leg_target_rms_rad=float(np.sqrt(np.square(delta[:, [0, 1, 3, 4]]*.5).mean())),
                wheel_target_rms_rad_s=float(np.sqrt(np.square(delta[:, [2, 5]]*10).mean())),
                normalized_reference_loss=float(.5*np.square(delta/sigma).mean()))
        # 仅描述损失曲率；不能把损失值与原始奖励值直接比较成策略梯度因果。
        coefficients=(1./(12*sigma*sigma)).tolist()
        report = dict(completed=True, optimizer_updates=0, phases=result,
            reference_quadratic_coefficient_per_motor=coefficients, action_noise_sigma=sigma.tolist(),
            completed_iterations=state['bc_finetune']['completed_iterations'],
            bc_sha256=digest(args.bc), ppo_sha256=digest(args.ppo), trace_sha256=digest(args.trace),
            scope='Fixed BC observations, not closed-loop improvement. Reference term curvature describes strong/weak action anchoring; no per-term PPO gradient attribution.')
        args.output.write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report, indent=2))

    p = argparse.ArgumentParser(description=analyze_ppo_bc_anchor.__doc__)
    for name in ('bc', 'ppo', 'trace', 'output'): p.add_argument('--'+name, type=Path, required=True)
    analyze(p.parse_args())


def analyze_ppo_reward_regression():
    """Read saved PPO/BC trajectories and checkpoints; no simulation or optimization."""
    import argparse,hashlib,json,math
    import numpy as np
    import torch
    import torch.nn.functional as F


    from scripts.agent.shared.files import sha256 as digest


    def forward(state,observations):
        x=observations
        for i in (0,2,4,6):
            x=F.linear(x,state[f'mlp.{i}.weight'],state[f'mlp.{i}.bias'])
            if i!=6:x=F.elu(x)
        return x


    @torch.inference_mode()
    def analyze(args):
        torch.set_num_threads(1);args.output.mkdir(parents=True,exist_ok=False)
        groups={};inputs={};dt=.01
        for group,path in [('bc',args.baseline),('taskonly',args.run/'taskonly/evaluation'),('smp',args.run/'smp/evaluation')]:
            report=json.loads((path/'result.json').read_text());shares=json.loads((path/'reward-shares.json').read_text())
            assert digest(path/'trace.npz')==report['trace_sha256']
            assert digest(path/'rewards.npz')==shares['rewards_sha256']
            inputs[str(path/'trace.npz')]=report['trace_sha256'];inputs[str(path/'rewards.npz')]=shares['rewards_sha256']
            with np.load(path/'rewards.npz') as d:values=d['contributions'].astype(np.float64);names=d['names'].tolist()
            with np.load(path/'trace.npz') as d:
                alive=d['alive'];features=d['features'];observations=d['observation']
                if group=='bc':bc_obs=torch.from_numpy(observations[::10].reshape(-1,39).copy())
                assert alive.shape==(2000,40) and alive.all()
                assert not observations[:,:,:2].any()
                # 独立公式核对两个最大惩罚，避免仅凭日志标题判断含义。
                expected={'flat_orientation_y_v':-32*features[:,:,1]**2*dt,
                          'stand_still_lin_vel':-2*np.abs(features[:,:,4:6]).sum(-1)*dt}
                formula_error={}
                for key,wanted in expected.items():
                    actual=values[:,:,names.index(key)]
                    np.testing.assert_allclose(actual,wanted,atol=2e-6,rtol=2e-5)
                    formula_error[key]=float(np.max(np.abs(actual-wanted)))
                late=features[1500:]
                motion=dict(mean_abs_pitch_deg=float(np.abs(np.rad2deg(np.arcsin(late[:,:,1].clip(-1,1)))).mean()),
                    parking_gravity_gate_fraction=float((late[:,:,3]<-.9).mean()),
                    mean_speed_m_s=float(np.linalg.norm(late[:,:,4:6],axis=-1).mean()))
            segments={}
            for label,part in [('all20s',values),('rise',values[20:200]),('late5s',values[1500:])]:
                rates=part.mean((0,1))/dt;contributions=dict(zip(names,map(float,rates)))
                negative=float(-rates[rates<0].sum());smp=contributions['smp_motion']
                segments[label]=dict(weighted_reward_per_second=contributions,total=float(rates.sum()),
                    task_only=float(rates.sum()-smp),negative_total=negative,
                    pitch_fraction_of_penalties=-contributions['flat_orientation_y_v']/negative,
                    absolute_rank=sorted(contributions,key=lambda k:abs(contributions[k]),reverse=True))
            groups[group]=dict(segments=segments,late_motion=motion,formula_error=formula_error)
        for group in ('taskonly','smp'):
            directory=Path(json.loads((args.run/group/'run.json').read_text())['run_dir'])
            logs=json.loads((args.run/group/'budget-check.json').read_text())['metrics']
            groups[group]['training_episode_reward_log']={field:sorted(
                ((k.removeprefix('Episode_Reward/'),v[field]) for k,v in logs.items() if k.startswith('Episode_Reward/')),
                key=lambda pair:abs(pair[1]),reverse=True) for field in ('first20_mean','last20_mean')}
            first_path=args.run/group/'initial.pt';initial=torch.load(first_path,map_location='cpu',weights_only=False)['actor_state_dict']
            reference=forward(initial,bc_obs);std0=initial['distribution.std_param'];changes=[]
            for path in sorted(directory.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1])):
                saved=torch.load(path,map_location='cpu',weights_only=False);state=saved['actor_state_dict'];delta=forward(state,bc_obs)-reference
                std=state['distribution.std_param']
                kl=(torch.log(std/std0)+(std0**2+delta**2)/(2*std**2)-.5).sum(-1)
                changes.append(dict(iterations=saved['iter']+1,sha256=digest(path),
                    action_mean_rms_change=float(delta.square().mean().sqrt()),
                    per_motor_rms_change=delta.square().mean(0).sqrt().tolist(),std=std.tolist(),
                    mean_bc_to_checkpoint_kl=float(kl.mean())))
            groups[group]['checkpoint_action_changes_on_fixed_bc_states']=changes
        result=dict(groups=groups,inputs=inputs,script_sha256=digest(__file__),optimizer_updates=0,
            simulated_steps=0,dt=dt,parking_velocity_factor={str(v):math.exp(-(v/.005)**2) for v in (.005,.01,.02,.05)},
            first_rollout=dict(steps=24,zero_torque_steps=20,active_torque_steps=4,
                scope='Source-derived timing; gated steps still have action history/smoothness effects and enter PPO storage.'),
            scope='Saved nominal40 reward contributions, training log magnitudes, and actor drift on fixed BC states; no per-term policy gradient or causal ablation.')
        (args.output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
        for name,r in groups.items():
            late=r['segments']['late5s'];print(name,'task/s:',late['task_only'],'pitch penalty share:',late['pitch_fraction_of_penalties'])
            print('top terms:',[(k,late['weighted_reward_per_second'][k]) for k in late['absolute_rank'][:6]])
            if name!='bc':print('first update:',r['checkpoint_action_changes_on_fixed_bc_states'][0])

    p=argparse.ArgumentParser(description=analyze_ppo_reward_regression.__doc__)
    for name in ('run','baseline','output'):p.add_argument('--'+name,type=Path,required=True)
    analyze(p.parse_args())


def assess_ppo400_import():
    """Audit copied files, protected local changes, model assets and destination checks."""

    ROOT = Path(__file__).resolve().parents[3]


    from scripts.agent.shared.files import sha256 as digest


    def assess(args):
        manifest = json.loads((args.run/'manifest.json').read_text())
        assert manifest['applied'] and manifest['training_updates'] == 0
        edits = manifest.get('post_merge_edits', {})
        for row in manifest['files']:
            assert digest(ROOT/row['path']) == edits.get(row['path'], row['after_sha256']), row['path']
        for name, expected in manifest['protected_existing_changes'].items():
            assert digest(ROOT/name) == expected, name
        for row in manifest['assets']:
            assert digest(ROOT/row['path']) == row['sha256'], row['path']
        for name, expected in manifest['additional_files'].items():
            assert digest(ROOT/name) == expected, name
        for name, expected in manifest['physical_assets'].items():
            assert digest(ROOT/name) == expected, name
        entries = json.loads((args.run/'entries/result.json').read_text())
        stand = json.loads((args.run/'stand-check/result.json').read_text())
        behavior = json.loads((args.run/'assessment.json').read_text())
        assert entries['passed'] and entries['optimizer_updates'] == 0 and stand['passed'] and behavior['passed']
        actual = json.loads((args.run/'evaluation/result.json').read_text())
        rows = actual['rows']
        smooth = sum(row['full_20s'] and row['last5s_physical_leg_velocity_rms_rad_s'] <= .02 for row in rows)
        assert actual['strict_rise'] == actual['final_balance'] == smooth == 40
        video = json.loads((args.run/'video-case0/video.json').read_text())
        assert video['frames'] == 1200 and video['seconds'] == 20
        assert video['trace_sha256'][2] == actual['trace_sha256']
        assert digest(args.run/'video-case0/comparison.mp4') == video['video_sha256']
        result = dict(passed=True, optimizer_updates=0, merged_code_and_docs=len(manifest['files']),
            verified_assets=len(manifest['assets']), protected_existing_changes=len(manifest['protected_existing_changes']),
            destination_entries_passed=True, independent_stand_finite_check_passed=True,
            rise=40, final_balance=40, smooth=smooth, parking=actual['qualified'],
            xml_and_physical_assets_unchanged=True, video_frames=video['frames'],
            source_sha256=digest(Path(__file__)),
            scope='Destination file hashes, original local edits, real entry checks and cached40 complete20s replay. '
                  'No training/Git/H7 changes. Parking, movement, new poses, hardware and independent CPU deployment not passed by this import.')
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))

    p = argparse.ArgumentParser(description=assess_ppo400_import.__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    assess(p.parse_args())


def assess_ppo_bc_finetune():
    """Recompute frozen refinement replay metrics and checkpoint provenance; no simulation."""
    import argparse, hashlib, json
    import numpy as np
    import torch
    from ct_mjlab.smp.finetune import ACTION_STD, RECIPE, PROFILE, RECIPE_V2, PROFILE_V2


    from scripts.agent.shared.files import sha256 as digest


    def assess(args):
        report = json.loads((args.run/'result.json').read_text())
        recipe = RECIPE_V2 if report['recipe']['version'] == PROFILE_V2 else RECIPE
        profile = recipe['version']
        assert report['passed'] and report['optimizer_updates'] == 0 and report['recipe'] == recipe
        assert report['trace_sha256'] == digest(args.run/'trace.npz')
        for path, sha in report['immutable_sha256'].items(): assert digest(path) == sha
        cached = torch.load(args.source/'nominal_mean/initial-state.pt', map_location='cpu', weights_only=False)
        saved = torch.load(args.run/'untrained-finetune.pt', map_location='cpu', weights_only=False)
        assert saved['infos']['experiment_profile_contract'] == profile
        assert saved['infos']['bc_init']['sha256'] == digest(args.checkpoint)
        assert not saved['optimizer_state_dict']['state']
        assert saved['bc_finetune']['completed_iterations'] == 0
        assert saved['bc_finetune']['actor_updates'] == saved['bc_finetune']['critic_updates'] == 0
        assert saved['bc_finetune']['recipe'] == recipe and saved['bc_finetune']['reference_ready']
        # BC检查点键名由正式加载器统一，避免把训练优化器当作策略权重。
        from ct_mjlab.bc import load_actor
        actor, _ = load_actor(args.checkpoint, 'cpu')
        for key, value in actor.mlp.state_dict().items():
            torch.testing.assert_close(saved['actor_state_dict']['mlp.'+key], value, atol=0, rtol=0)
            torch.testing.assert_close(saved['bc_finetune']['reference_state_dict'][key], value, atol=0, rtol=0)
        torch.testing.assert_close(saved['actor_state_dict']['distribution.std_param'], torch.tensor(ACTION_STD), atol=0, rtol=0)
        with np.load(args.run/'trace.npz') as archive: d = {key: archive[key] for key in archive.files}
        np.testing.assert_array_equal(d['initial_qpos'][:, 2:], cached['qpos'].numpy()[:, 2:])
        np.testing.assert_array_equal(d['initial_qvel'], cached['qvel'].numpy())
        noise_std = (d['action']-d['mean']).std((0, 1))
        np.testing.assert_allclose(noise_std, ACTION_STD, rtol=.025, atol=1e-6)
        assert d['alive'].shape == (2000, 40) and d['alive'].all()
        for row in report['rows']:
            i = row['env']; late = slice(1500, 2000)
            leg = float(np.sqrt(np.square(d['motor_dq'][late, i][:, [0, 1, 3, 4]]).mean()))
            speed = float(np.linalg.norm(d['features'][late, i, 4:6], axis=-1).mean())
            drift = float(np.linalg.norm(d['qpos'][late, i, :2]-d['qpos'][1500, i, :2], axis=-1).max())
            assert leg == row['leg_rms'] and speed == row['speed'] and drift == row['drift']
        rewards = {name: float(d['rewards'][1500:, :, i].mean()/.01) for i, name in enumerate(d['reward_names'])}
        assert 0. < rewards['zero_command_brake'] <= 2. and rewards['zero_command_position'] > 0.
        result = dict(passed=True, optimizer_updates=0, frozen_bc_means_and_reference_identical=True,
            empty_optimizer_and_zero_training_counters=True, all40_complete20s=True,
            strict_rise=report['strict_rise'], end_balance=report['end_balance'], smooth=report['smooth'],
            parking=report['qualified'], mean_leg_rms=report['mean_leg_rms'], mean_speed=report['mean_speed'],
            measured_noise_std=noise_std.tolist(), late_reward_per_second=rewards,
            checkpoint_sha256=digest(args.run/'untrained-finetune.pt'), trace_sha256=report['trace_sha256'],
            checker_sha256=digest(__file__),
            scope='Replay metrics and saved-state checks only; contact acceptance flags reuse runtime actual-weight probe. No optimization, new generalization or parking improvement.')
        (args.run/'assessment.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))

    p = argparse.ArgumentParser(description=assess_ppo_bc_finetune.__doc__)
    for name in ('run', 'source', 'checkpoint'): p.add_argument('--'+name, type=Path, required=True)
    assess(p.parse_args())


def assess_ppo_wheel_credit():
    """Recompute frozen wheel-pulse returns and actual PPO GAE directions."""

    import numpy as np
    import torch
    import torch.nn.functional as F


    from scripts.agent.shared.files import sha256 as digest


    def describe(delta, null):
        return dict(mean=float(delta.mean()), standard_error=float(delta.std(ddof=1)/np.sqrt(len(delta))),
                    null_mean_absolute=float(np.abs(null).mean()), positive_cases=int((delta > 0).sum()))


    def assess(args):
        report = json.loads((args.run/'result.json').read_text())
        assert report['completed'] and report['optimizer_updates'] == 0
        assert max(report['initial_fork_max_difference'].values()) == 0
        for name, expected in report['hashes'].items(): assert digest(name) == expected
        with np.load(args.run/'wheel-pulse.npz') as data:
            reward = data['reward'].astype(np.float64)
            value = data['value'].astype(np.float64)
            initial = data['initial_value'].astype(np.float64)
            assert not data['done'].any()
        gamma = report['gamma']
        previous = np.concatenate((initial[None], value[:-1]))
        residual = reward+gamma*value-previous
        real = (reward*gamma**np.arange(500)[:, None]).sum(0).reshape(4, 40)
        actual_delta = real[2]-real[3]
        rows = []
        for horizon in (24, 100, 200, 500):
            for lam in (.95, .99, 1.):
                advantage = (residual[:horizon]*(gamma*lam)**np.arange(horizon)[:, None]).sum(0).reshape(4, 40)
                delta = advantage[2]-advantage[3]
                rows.append(dict(horizon_steps=horizon, gae_lambda=lam,
                    **describe(delta, advantage[0]-advantage[1]),
                    sign_agreement_with_observed5s=float((np.sign(delta)==np.sign(actual_delta)).mean())))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = dict(passed=True, optimizer_updates=0, actual5s=describe(actual_delta, real[0]-real[1]),
                      gae_comparison=rows, pulse_sha256=digest(args.run/'wheel-pulse.npz'),
                      source_sha256=digest(__file__),
                      scope='First-action finite-difference direction only, at40 cached15s states. '
                            'GAE recomputed from frozen actual rewards/values with identical initial states. '
                            'No claim that one rollout/lambda change alone solves parking.')
        # 单独改变上一拍动作输入，检查价值预测是否直接受该记忆槽影响。
        state_file = Path(report['continuation_source']).parent/'state-at15s.pt'
        source = torch.load(state_file, map_location='cpu', weights_only=False)
        checkpoint = next(Path(p) for p in report['hashes'] if p.endswith('.pt') and 'prior_' not in p)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        weights = saved['critic_state_dict']
        layer_keys = sorted([k[:-7] for k in weights if k.startswith('mlp.') and k.endswith('.weight')],
                            key=lambda k: int(k.split('.')[1]))

        def critic(inputs):
            x = inputs
            for i, key in enumerate(layer_keys):
                x = F.linear(x, weights[key+'.weight'], weights[key+'.bias'])
                if i < len(layer_keys)-1: x = F.elu(x)
            return x.squeeze(-1)

        inputs = source['observations']['critic'][:40]
        plus, minus = inputs.clone(), inputs.clone()
        plus[:, 26] += report['pulse_raw_action']; plus[:, 27] -= report['pulse_raw_action']
        minus[:, 26] -= report['pulse_raw_action']; minus[:, 27] += report['pulse_raw_action']
        with torch.inference_mode(): counterfactual = (critic(plus)-critic(minus)).numpy()
        result['previous_action_only_value_delta'] = dict(mean=float(counterfactual.mean()),
                                                         negative_cases=int((counterfactual < 0).sum()))
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))

    p = argparse.ArgumentParser(description=assess_ppo_wheel_credit.__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    assess(p.parse_args())


def diagnose_ppo_sampling():
    """Frozen-policy rollout audit: episode phases and long-return value estimates."""
    from unittest.mock import patch

    import numpy as np
    import torch
    from ct_mjlab.envs import task_registry
    from ct_mjlab.smp.ppo import configure_smp, checkpoint_bc_finetune, policy_observation_contract


    from scripts.agent.shared.files import sha256 as digest


    def run(args):
        torch.set_num_threads(1)
        args.output.mkdir(parents=True, exist_ok=False)
        cfg, train = task_registry.get_cfgs('smp')
        cfg.seed = train.seed = args.seed
        configure_smp(cfg, train, args.prior, policy_contract=policy_observation_contract(args.checkpoint),
                      bc_finetune=checkpoint_bc_finetune(args.checkpoint))
        env, _ = task_registry.make_env('smp', env_cfg=cfg, train_cfg=train, num_envs=args.num_envs)
        try:
            raw = env.unwrapped
            runner, _ = task_registry.make_alg_runner(env, 'smp', train_cfg=train)
            runner.load(str(args.checkpoint), load_cfg={'actor': True, 'critic': True})
            alg = runner.alg
            initial = {name: {k: v.clone() for k, v in model.state_dict().items()}
                       for name, model in (('actor', alg.actor), ('critic', alg.critic))}
            fields = {k: [] for k in ('age', 'reward', 'value', 'done', 'speed')}
            batches = []
            with torch.inference_mode(), patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No learning')):
                raw.reset(seed=args.seed)
                obs = env.get_observations()
                for batch in range(83):
                    ages = []
                    for tick in range(24):
                        age = raw.episode_length_buf.clone().float() * raw.step_dt
                        action = alg.act(obs)
                        value = alg.transition.values.squeeze(-1).clone()
                        obs, reward, done, extras = env.step(action)
                        alg.process_env_step(obs, reward, done, extras)
                        state = dict(age=age, reward=reward, value=value, done=done,
                                     speed=raw.scene['robot'].data.root_link_lin_vel_b[:, :2].norm(dim=-1))
                        for key, val in state.items():
                            fields[key].append(val.cpu().numpy().copy())
                        ages.append(age)
                    alg.compute_returns(obs)
                    age = torch.stack(ages)
                    advantage = alg.storage.returns-alg.storage.values
                    batches.append(dict(batch=batch, age_min=float(age.min()), age_max=float(age.max()),
                        inactive_fraction=float((age < .2).float().mean()),
                        rise_fraction=float(((age >= .2) & (age < 2)).float().mean()),
                        transition_fraction=float(((age >= 2) & (age < 10)).float().mean()),
                        balance_fraction=float((age >= 10).float().mean()),
                        advantage_mean=float(advantage.mean()), advantage_std=float(advantage.std()),
                        critic_mean=float(alg.storage.values.mean())))
                    alg.storage.clear()
                    if batch % 20 == 0:
                        print(f'batch={batch} age={batches[-1]["age_min"]:.2f}..{batches[-1]["age_max"]:.2f}s', flush=True)
                tail = alg.critic(obs).squeeze(-1).cpu().numpy().copy()
            arrays = {k: np.asarray(v) for k, v in fields.items()}
            target = np.empty_like(arrays['value'], dtype=np.float64)
            carry = tail.astype(np.float64)
            # 用冻结策略的后续真实奖励作长回报目标；末端bootstrap影响随折扣衰减。
            for tick in reversed(range(len(target))):
                carry = arrays['reward'][tick]+alg.gamma*(1-arrays['done'][tick])*carry
                target[tick] = carry
            summaries = {}
            for name, lo, hi in (('hold', 0, .2), ('rise', .2, 2), ('early_balance', 2, 5),
                                 ('braking', 5, 10), ('late', 10, 15)):
                mask = (arrays['age'] >= lo) & (arrays['age'] < hi)
                prediction = arrays['value'][mask]; actual = target[mask]
                summaries[name] = dict(samples=int(mask.sum()), critic_mean=float(prediction.mean()),
                    long_return_mean=float(actual.mean()), bias=float((prediction-actual).mean()),
                    rmse=float(np.sqrt(np.square(prediction-actual).mean())))
            for name, model in (('actor', alg.actor), ('critic', alg.critic)):
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, initial[name][key], atol=0, rtol=0)
            assert not alg.optimizer.state
            np.savez_compressed(args.output/'rollout.npz', **arrays, long_return=target, bootstrap=tail)
            report = dict(completed=True, optimizer_updates=0, num_envs=args.num_envs, seed=args.seed,
                seconds=19.92, steps=1992, gamma=alg.gamma, gae_lambda=alg.lam,
                phase_batches=batches, value_error=summaries, resets=int(arrays['done'].sum()),
                checkpoint_sha256=digest(args.checkpoint), prior_sha256=digest(args.prior),
                source_sha256=digest(__file__), rollout_sha256=digest(args.output/'rollout.npz'),
                scope='Frozen stochastic policy on training reset distribution; critic compared with observed discounted rewards and final-value bootstrap. Not behavior acceptance or causal training ablation.')
            (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(summaries, indent=2))
        finally:
            env.close()

    p = argparse.ArgumentParser(description=diagnose_ppo_sampling.__doc__)
    for name in ('checkpoint', 'prior', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--num-envs', type=int, default=256)
    p.add_argument('--seed', type=int, default=42)
    run(p.parse_args())


def diagnose_ppo_wheel_credit():
    """Frozen 60s continuation and same-state wheel pulse/critic comparison."""
    from unittest.mock import patch

    import numpy as np
    import torch

    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui import multimode_observations
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML
    from ct_mjlab.smp.features import MotionStateReader
    from ct_mjlab.smp.ppo import (configure_smp, checkpoint_bc_finetune,
                                checkpoint_smp_weight, policy_observation_contract)


    from scripts.agent.shared.files import sha256 as digest


    def batch_fields(owner, count):
        # 只复制按环境保存的张量；环境索引必须保持每个world自身的编号。
        return {name: value.clone() for name, value in vars(owner).items()
                if isinstance(value, torch.Tensor) and count in value.shape
                and name not in ('env_ids', '_env_ids')}


    def repeat_first(value, count):
        axes = [i for i, size in enumerate(value.shape) if size == count]
        assert len(axes) == 1, value.shape
        axis = axes[0]
        return value.narrow(axis, 0, count//4).repeat(
            *[4 if i == axis else 1 for i in range(value.ndim)])


    def group_difference(value):
        grouped = value.reshape(4, 40, -1)
        return float((grouped[1:]-grouped[:1]).abs().max())


    @torch.inference_mode()
    def run(args):
        from mjlab.utils.torch import configure_torch_backends
        torch.set_num_threads(1)
        args.output.mkdir(parents=True, exist_ok=False)
        frozen_paths = (args.checkpoint, args.prior, MODEL_XML, Path(__file__))
        hashes = {str(p): digest(p) for p in frozen_paths}
        cached = torch.load(args.source/'nominal_mean/initial-state.pt', map_location='cpu', weights_only=False)
        cfg, train = task_registry.get_cfgs('smp', play=True)
        configure_smp(cfg, train, args.prior, play=True,
                      policy_contract=policy_observation_contract(args.checkpoint),
                      reward_weight=checkpoint_smp_weight(args.checkpoint),
                      bc_finetune=checkpoint_bc_finetune(args.checkpoint))
        cfg.seed = train.seed = 42
        cfg.auto_reset = False
        cfg.episode_length_s = 61.  # 仅诊断延长观察；原20秒验收不变。
        cfg.actions['pd'].randomize_delays = False
        env, _ = task_registry.make_env('smp', env_cfg=cfg, train_cfg=train, num_envs=160)
        configure_torch_backends(allow_tf32=False)
        try:
            raw = env.unwrapped
            runner, _ = task_registry.make_alg_runner(env, 'smp', train_cfg=train)
            runner.load(str(args.checkpoint), load_cfg={'actor': True, 'critic': True})
            actor, critic = runner.alg._raw_actor, runner.alg.critic
            original = {name: {k: v.clone() for k, v in module.state_dict().items()}
                        for name, module in (('actor', actor), ('critic', critic))}
            raw.reset(seed=42)
            raw.scene.env_origins.zero_()
            q = cached['qpos'].to(raw.device).repeat(4, 1); q[:, :2] = 0.
            raw.sim.data.qpos.copy_(q)
            raw.sim.data.qvel.copy_(cached['qvel'].to(raw.device).repeat(4, 1))
            raw.sim.forward()
            pd = raw.action_manager.get_term('pd'); pd.reset()
            pd.action_delay_steps.copy_(cached['leg_delay'].to(raw.device).repeat(4))
            pd.wheel_action_delay_steps.copy_(cached['wheel_delay'].to(raw.device).repeat(4))
            command = raw.command_manager.get_term('standup')
            command.ground_start[:] = True; command.compute(dt=0.)
            multimode_observations.reset_observations(raw, torch.arange(160, device=raw.device))
            obs = raw.observation_manager.compute(update_history=True)
            reader = MotionStateReader(raw)
            observer = multimode_observations.get_state(raw)
            smp = raw._smp_reward
            continuation = {k: [] for k in ('qpos', 'features', 'motor_dq', 'alive')}
            live = torch.ones(160, dtype=torch.bool, device=raw.device)
            snapshot = None
            # 先完整回放，不施加扰动；所有参数冻结，Adam.step一旦被调用即失败。
            with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('Frozen diagnostic')):
                for tick in range(1 if args.restore else 6000):
                    obs, _, done, _ = env.step(actor(obs))
                    live &= ~done.bool()
                    state = reader.read()
                    for name, value in dict(qpos=raw.sim.data.qpos, features=reader.features(),
                                            motor_dq=state['motor_dq'], alive=live).items():
                        continuation[name].append(value[:40].cpu().numpy().copy())
                    if tick == 1499:
                        owners = dict(command=command, pd=pd, action_manager=raw.action_manager,
                                      observer=observer, delay=observer.delay, history=smp.history,
                                      smp=smp, isaac=raw._isaac_standup_rewards,
                                      robot_data=raw.scene['robot'].data, env=raw,
                                      termination=raw.termination_manager)
                        snapshot = {name: batch_fields(owner, 160) for name, owner in owners.items()}
                        # MuJoCo积分状态、外力、执行器输入及求解器热启动都保留。
                        snapshot['physics'] = {name: getattr(raw.sim.data, name).clone()
                            for name in ('qpos', 'qvel', 'act', 'ctrl', 'qacc_warmstart', 'qfrc_applied',
                                         'xfrc_applied', 'mocap_pos', 'mocap_quat', 'time')}
                        snapshot['contacts'] = {name: {k: v.clone() for k, v in
                            (raw.scene[name]._history_state or {}).items()}
                            for name in ('wheel_contact', 'base_contact')}
                        scalars = dict(common=raw.common_step_counter, sim=raw._sim_step_counter,
                                       pd_head=pd._history_head, sensor_head=observer.delay.head)
                        source_obs = {k: v.clone() for k, v in obs.items()}
                        torch.save(dict(state=snapshot, scalars=scalars, observations=source_obs),
                                   args.output/'state-at15s.pt')
                    if (tick+1) % 1000 == 0:
                        print(f'continuation t={(tick+1)*.01:.0f}s live={int(live[:40].sum())}/40', flush=True)
                    if done.any():
                        raise RuntimeError('Physical failure during frozen continuation; preserve log, no causal claim')

                if args.restore:
                    saved = torch.load(args.restore, map_location=raw.device, weights_only=False)
                    snapshot, scalars, source_obs = saved['state'], saved['scalars'], saved['observations']
                    owners = dict(command=command, pd=pd, action_manager=raw.action_manager,
                                  observer=observer, delay=observer.delay, history=smp.history,
                                  smp=smp, isaac=raw._isaac_standup_rewards,
                                  robot_data=raw.scene['robot'].data, env=raw,
                                  termination=raw.termination_manager)
                    with np.load(args.restore.parent/'continuation.npz') as d:
                        arrays = {k: d[k].copy() for k in d.files}
                else:
                    arrays = {k: np.asarray(v) for k, v in continuation.items()}
                    np.savez_compressed(args.output/'continuation.npz', **arrays)
                periods = {}
                for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 15), (15, 20), (20, 40), (40, 60), (55, 60)):
                    interval = slice(lo*100, hi*100)
                    f, pos = arrays['features'][interval], arrays['qpos'][interval, :, :2]
                    periods[f'{lo}-{hi}s'] = dict(mean_speed_m_s=float(np.linalg.norm(f[..., 4:6], axis=-1).mean()),
                        signed_vx_m_s=float(f[..., 4].mean()),
                        mean_xy_excursion_m=float(np.linalg.norm(pos-pos[:1], axis=-1).max(0).mean()),
                        leg_rms_rad_s=float(np.sqrt(np.square(arrays['motor_dq'][interval][..., [0, 1, 3, 4]]).mean())))

                # 将15秒时第一组40个真实状态复制到四组；另留一组零扰动量化数值分歧。
                for name, owner in owners.items():
                    for key, value in snapshot[name].items():
                        getattr(owner, key).copy_(repeat_first(value, 160))
                for name, value in snapshot['physics'].items():
                    getattr(raw.sim.data, name).copy_(repeat_first(value, 160))
                for name, fields in snapshot['contacts'].items():
                    for key, value in fields.items():
                        raw.scene[name]._history_state[key].copy_(repeat_first(value, 160))
                raw.common_step_counter = scalars['common']; raw._sim_step_counter = scalars['sim']
                pd._history_head = scalars['pd_head']; observer.delay.head = scalars['sensor_head']
                raw._isaac_standup_rewards.step = -1
                raw.sim.forward(); raw.sim.sense()
                # compute(False)默认返回旧缓存；重建后必须先使缓存失效。
                raw.observation_manager._obs_buffer = None
                obs = raw.observation_manager.compute(update_history=False)
                initial = dict(qpos=group_difference(raw.sim.data.qpos), qvel=group_difference(raw.sim.data.qvel),
                    ctrl=group_difference(raw.sim.data.ctrl), actor=group_difference(obs['actor']),
                    critic=group_difference(obs['critic']),
                    pd_fifo=float((pd._action_history[:, 40:]-pd._action_history[:, :40].repeat(1, 3, 1)).abs().max()),
                    sensor_fifo=float((observer.delay.history[:, 40:]-observer.delay.history[:, :40].repeat(1, 3, 1)).abs().max()),
                    smp_frames=group_difference(smp.history.frames),
                    source_actor=float((obs['actor'][:40]-source_obs['actor'][:40]).abs().max()),
                    source_critic=float((obs['critic'][:40]-source_obs['critic'][:40]).abs().max()))
                assert max(initial[k] for k in initial if not k.startswith('source_')) < 1e-5, initial
                base_value = critic(obs).squeeze(-1).clone()
                sigma = actor.distribution.std_param
                generator = torch.Generator(device=raw.device).manual_seed(714)
                score_errors = smp.prior.score_errors

                def common_score(windows, *, noise):
                    assert len(windows) == 160
                    return score_errors(windows, noise=noise[:, :40].repeat(1, 4, 1))

                pulse = torch.tensor([0., 0., args.pulse, -args.pulse], device=raw.device).repeat_interleave(40)
                fields = {k: [] for k in ('reward', 'value', 'vx', 'torque', 'action', 'qpos', 'done')}
                with patch.object(smp.prior, 'score_errors', side_effect=common_score):
                    for tick in range(500):
                        output = actor(obs)
                        if tick == 0:
                            output[:, 2] += pulse; output[:, 5] -= pulse
                        else:
                            noise = torch.randn(40, 6, generator=generator, device=raw.device)
                            output += noise.repeat(4, 1)*sigma
                        obs, reward, done, _ = env.step(output)
                        state = dict(reward=reward, value=critic(obs).squeeze(-1),
                                     vx=raw.scene['robot'].data.root_link_lin_vel_b[:, 0],
                                     torque=pd.torques[:, [2, 5]], action=output,
                                     qpos=raw.sim.data.qpos, done=done)
                        for name, value in state.items(): fields[name].append(value.cpu().numpy().copy())
                        if done.any(): raise RuntimeError('Fork terminated; no unrestricted return comparison')
                        if (tick+1) % 100 == 0: print(f'wheel pulse horizon={(tick+1)*.01:.0f}s', flush=True)
                fork = {k: np.asarray(v) for k, v in fields.items()}
                fork['initial_value'] = base_value.cpu().numpy()
                np.savez_compressed(args.output/'wheel-pulse.npz', **fork)
                gamma = runner.alg.gamma
                directions = {}
                for steps in (1, 20, 100, 200, 500):
                    observed = (fork['reward'][:steps]*gamma**np.arange(steps)[:, None]).sum(0).reshape(4, 40)
                    bootstrapped = observed+gamma**steps*fork['value'][steps-1].reshape(4, 40)
                    delta = observed[2]-observed[3]
                    predicted = bootstrapped[2]-bootstrapped[3]
                    null = observed[0]-observed[1]
                    directions[str(steps)] = dict(seconds=steps*.01,
                        return_mean_per_branch=observed.mean(1).tolist(),
                        plus_minus_mean=float(delta.mean()), plus_minus_standard_error=float(delta.std(ddof=1)/np.sqrt(40)),
                        null_mean=float(null.mean()), null_mean_absolute=float(np.abs(null).mean()),
                        bootstrapped_plus_minus_mean=float(predicted.mean()),
                        sign_agreement_one_step=float((np.sign(delta)==np.sign(
                            (fork['reward'][0]+gamma*fork['value'][0]).reshape(4, 40)[2]-
                            (fork['reward'][0]+gamma*fork['value'][0]).reshape(4, 40)[3])).mean()))
                for name, module in (('actor', actor), ('critic', critic)):
                    for key, value in module.state_dict().items():
                        torch.testing.assert_close(value, original[name][key], atol=0, rtol=0)
                for path, old_hash in hashes.items(): assert digest(path) == old_hash
                report = dict(completed=True, optimizer_updates=0, hashes=hashes, periods=periods,
                    continuation_source=str(args.restore.parent/'continuation.npz') if args.restore else str(args.output/'continuation.npz'),
                    restored_state_sha256=digest(args.restore) if args.restore else None,
                    initial_fork_max_difference=initial, pulse_raw_action=args.pulse,
                    pulse_wheel_velocity_target_rad_s=args.pulse*10, gamma=gamma,
                    branches=['baseline-a', 'baseline-b', 'plus', 'minus'], directions=directions,
                    null_final_qpos_max=float(np.abs(fork['qpos'][-1, :40]-fork['qpos'][-1, 40:80]).max()),
                    scope='Frozen cached40 poses; 60s horizon and zero diagnostic origins differ from20s acceptance. '
                          'Same15s physics/control/sensor/SMP state; one10ms wheel pulse, then common marginal-policy noise. '
                          'Duplicate null branch measures GPU divergence. Finite discounted returns are not infinite-horizon Q. '
                          'No learning or behavior-acceptance claim.')
                (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
                print(json.dumps(report, indent=2))
        finally:
            env.close()

    parser = argparse.ArgumentParser(description=diagnose_ppo_wheel_credit.__doc__)
    for name in ('checkpoint', 'prior', 'source', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--pulse', type=float, default=.02)
    parser.add_argument('--restore', type=Path, help='Reuse a saved15s state and its completed60s continuation')
    run(parser.parse_args())
