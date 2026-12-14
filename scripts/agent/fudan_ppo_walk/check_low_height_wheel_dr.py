"""Walk recipe isolation, actual wheel-friction and zero-update resume checks."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands, low_height_wheel_dr, parking_fix, posture_reward, roll_antishake
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    configure_dr_scale, dr_record, without_real_car_training_plant,
)
from ct_mjlab.rsl_rl.runners import fudan_on_policy_runner as runner_module
from scripts.agent.fudan_ppo_walk.check_parking_fix import SOURCE_SHA, TASK
from scripts.agent.fudan_ppo_walk.check_training_budget import same_state


def recipe():
    cfg, ppo = task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg, 1.)
    roll_antishake.configure(cfg, True)
    low_height_wheel_dr.configure(cfg, True)
    return cfg, ppo


def wheel_friction_check(env):
    sim = env.env.sim
    dofs = [sim.mj_model.joint(f'robot/{name}').dofadr[0] for name in low_height_wheel_dr.WHEEL_AXES]
    wheel = sim.model.dof_frictionloss[:, dofs]
    sampled = env.env._fudan_parameters['wheel_friction_nm']
    torch.testing.assert_close(wheel, sampled, rtol=0., atol=0.)
    lo, hi = env.cfg.domain_rand.wheel_friction_range
    assert wheel.min() >= lo and wheel.max() <= hi
    assert wheel.shape == (env.num_envs, 2)
    assert all(torch.unique(wheel[:, side]).numel() > 1 for side in (0, 1))
    assert (wheel[:, 0] != wheel[:, 1]).any()
    base = sim.mj_model.body('robot/base_link').id
    ratio = sim.model.body_mass[:, base] / sim.get_default_field('body_mass')[base]
    expected = sim.get_default_field('body_inertia')[base]*ratio[:, None]
    torch.testing.assert_close(sim.model.body_inertia[:, base], expected)
    return dict(min_nm=wheel.min(dim=0).values.tolist(), max_nm=wheel.max(dim=0).values.tolist(),
                max_lr_delta_nm=float((wheel[:, 0]-wheel[:, 1]).abs().max()),
                left_right_correlation=float(torch.corrcoef(wheel.T)[0, 1]),
                sample_preview_nm=wheel[:20].tolist(), pitch_inertia_nominal_mass_scaling=True)


def config_checks(cfg):
    baseline, _ = task_registry.get_cfgs(TASK)
    configure_dr_scale(baseline, 1.)
    roll_antishake.configure(baseline, True)
    assert cfg.rewards.scales == baseline.rewards.scales
    assert posture_reward.from_task_config(cfg) == posture_reward.from_task_config(baseline)
    before = vars(baseline.commands)
    after = vars(cfg.commands)
    assert {k for k in before if before[k] != after[k]} == {'height_range', 'parking_heights'}
    assert (after['standstill_env_ratio'], after['stop_env_ratio']) == (.1, .1)
    proof_play = without_real_car_training_plant(cfg)
    play_baseline = without_real_car_training_plant(baseline)
    assert vars(proof_play.commands) == vars(play_baseline.commands) and dr_record(proof_play) == dr_record(play_baseline)
    dry = deepcopy(cfg)
    configure_dr_scale(dry, 0.)
    configure_dr_scale(baseline, 0.)
    assert dr_record(dry) == dr_record(baseline) and vars(dry.commands) == vars(baseline.commands)
    for task in ('fudan_ppo_step', 'fudan_ppo_jump', 'fudan_ppo_down', 'fudan_ppo_up', '2027_wheelleg_walk'):
        other, _ = task_registry.get_cfgs(task)
        assert not hasattr(other, 'walk_low_height_wheel_dr')
        assert not hasattr(getattr(other, 'domain_rand', None), 'wheel_friction_range')
    try:
        parking_fix.configure(deepcopy(cfg), True)
    except ValueError:
        pass
    else:
        raise AssertionError('Parking fix must reject low-height wheel DR')
    return dict(play=True, dr0=True, other_tasks=True, mutual_exclusion=True,
                original_rewards=True, original_posture=True, parking_fractions=[.1,.1])


def probe(args, report):
    source_hash = runner_module.sha(args.checkpoint)
    if args.iteration == 4000:
        assert source_hash == SOURCE_SHA
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg, ppo = recipe()
    report['configuration'] = config_checks(cfg)
    assert saved['iterations'] == args.iteration and saved['partial_update'] is False
    assert saved['reward_names'] == list(cfg.rewards.scales)
    assert saved['dr']['walk_antishake_10hz'] == roll_antishake.record(cfg)
    if args.iteration == 5000:
        assert saved['dr'] == dr_record(cfg) and saved['resume_from']['sha256'] == SOURCE_SHA
    else:
        assert 'walk_low_height_wheel_dr' not in saved['dr']
    env, _ = task_registry.make_env(TASK,env_cfg=cfg,train_cfg=ppo,num_envs=args.num_envs,device=args.device)
    try:
        report['wheel_friction'] = wheel_friction_check(env)
        with patch.object(runner_module,'SummaryWriter'), patch.object(torch.optim.Adam,'step',
                side_effect=AssertionError('Preflight cannot update Adam')):
            runner, _ = task_registry.make_alg_runner(env,TASK,train_cfg=ppo,log_dir=args.output/'resume',
                                                       resume=args.checkpoint,device=args.device)
            restored = dict(weights=same_state(saved['model_state_dict'],runner.policy.state_dict()),
                adam_primary=same_state(saved['optimizer_state_dict'],runner.alg.optimizer.state_dict()),
                adam_encoder=same_state(saved['encoder_optimizer_state_dict'],runner.alg.extra_optimizer.state_dict()),
                cpu_rng=same_state(saved['torch_rng'],torch.get_rng_state()),
                cuda_rng=same_state(saved['cuda_rng'],torch.cuda.get_rng_state_all()))
            assert all(restored.values())
            counters = dict(iterations=runner.iteration, transitions=runner.transitions,
                            primary_updates=runner.primary_updates, encoder_updates=runner.encoder_updates)
            assert counters == {k:saved[k] for k in counters}
            assert runner.checkpoint_metadata()['dr'] == dr_record(cfg)
            assert env.command_sampling == commands.command_config(cfg)
            assert env.posture_reward_profile == saved['posture_reward']
            obs,critic,history = runner.initialize_rollout()
            assert (obs.shape[-1],critic.shape[-1],history.shape[-1]) == (25,141,125)
            peak_constraints = 0
            with torch.inference_mode():
                for _ in range(runner.num_steps_per_env):
                    action=runner.alg.act(obs,history,critic)
                    assert action.shape[-1] == 6
                    obs,critic,reward,done,info,history=env.step(action)
                    assert all(t.isfinite().all() for t in (obs,critic,reward,history))
                    assert not env.env.sim.wp_data.overflow.numpy().any()
                    peak_constraints=max(peak_constraints,int(env.env.sim.wp_data.nefc.numpy().max()))
                    runner.alg.process_env_step(reward,done,info,obs)
                runner.alg.compute_returns(torch.cat((critic,runner.policy.encode(history)),-1))
            backward = dict(primary_updates=0,encoder_updates=0)

            def inspect(optimizer,counter):
                gradients=[p.grad for g in optimizer.param_groups for p in g['params'] if p.grad is not None]
                assert gradients and all(g.isfinite().all() for g in gradients)
                backward[counter] += 1

            runner.alg.optimizer_step = inspect
            assert all(math.isfinite(x) for x in runner.alg.update())
            assert backward == dict.fromkeys(backward,20)
            assert same_state(saved['model_state_dict'],runner.policy.state_dict())
            for opt, key in ((runner.alg.optimizer,'optimizer_state_dict'),
                             (runner.alg.extra_optimizer,'encoder_optimizer_state_dict')):
                assert same_state(opt.state_dict()['state'],saved[key]['state'])
            assert counters == dict(iterations=runner.iteration, transitions=runner.transitions,
                                    primary_updates=runner.primary_updates, encoder_updates=runner.encoder_updates)
            report.update(restored=restored,counters=counters,backward=backward,checkpoint_sha256=source_hash,
                          dr=dr_record(cfg),rollout_steps=runner.num_steps_per_env,peak_constraints=peak_constraints,
                          no_overflow=True,weights_and_adam_moments_unchanged=True)
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=20)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--iteration',type=int,choices=(4000,5000),default=4000)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    report=dict(passed=False,num_envs=args.num_envs,optimizer_updates=0)
    try:
        probe(args,report)
        report['passed']=True
    except BaseException as exc:
        report['error']=repr(exc)
        raise
    finally:
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
