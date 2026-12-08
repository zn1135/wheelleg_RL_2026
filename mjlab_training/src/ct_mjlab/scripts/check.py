"""Finite physics/interface check: build the task, optionally load a checkpoint, step a few times.

This is not a behavior acceptance; it never calls learn().
"""
import json
from pathlib import Path

import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.utils.helpers import checkpoint_arg, get_args


def check_fudan(args, env, train_cfg):
    from ct_mjlab.fudan_ppo_walk.contract import make_network
    from ct_mjlab.fudan_ppo_walk.policy import load_policy
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import section_dict, timing_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record

    device = args.device
    if args.checkpoint is None:
        policy = make_network(train_cfg).to(device).eval()
    else:
        policy, saved = load_policy(args.checkpoint, device)
        if (saved.get('task') != args.task or saved.get('reset_contract') != env.reset_contract
                or saved.get('physical_wheel_model') != env.wheel_physics_profile
                or saved.get('wheel_response') != response_record(env.cfg)
                or saved.get('control') != section_dict(env.cfg.control)
                or saved.get('control_timing') != timing_record(env.cfg)):
            raise ValueError('Checkpoint differs from the default task interface; use the task-specific GPU evaluator')

    actor, critic, history = env.reset()
    with torch.inference_mode():
        for _ in range(args.steps):
            action, _ = policy.act_inference(actor, history)
            actor, critic, reward, _, _, history = env.step(action)
            if not all(torch.isfinite(x).all() for x in (actor, critic, history, reward)):
                raise RuntimeError('Non-finite Fudan observation or reward')
            if env.env.sim.wp_data.overflow.numpy().any():
                raise RuntimeError('Fudan Warp capacity overflow')
    n = env.num_envs
    shapes = {name: list(x.shape) for name, x in zip(('actor', 'critic', 'history'), (actor, critic, history))}
    expected = {'actor': [n, 25], 'critic': [n, 141], 'history': [n, 125]}
    if shapes != expected:
        raise RuntimeError(f'Observation shapes {shapes}, expected {expected}')
    print(json.dumps(dict(kind='finite physics/interface check; no training', task=args.task,
                          steps=args.steps, num_envs=n, checkpoint=str(args.checkpoint),
                          observation_shapes=shapes, action_dim=env.action.action_dim,
                          **timing_record(env.cfg)), indent=2))


def check(args):
    env_cfg, train_cfg = task_registry.get_cfgs(args.task)
    if args.smp_prior is not None:
        from ct_mjlab.smp.ppo import configure_smp, policy_observation_contract, checkpoint_smp_weight, checkpoint_bc_finetune
        configure_smp(env_cfg, train_cfg, args.smp_prior,
                      policy_contract=policy_observation_contract(args.checkpoint),
                      reward_weight=checkpoint_smp_weight(args.checkpoint),
                      bc_finetune=checkpoint_bc_finetune(args.checkpoint))
    env, _ = task_registry.make_env(
        args.task, env_cfg=env_cfg, train_cfg=train_cfg, num_envs=args.num_envs,
        seed=train_cfg.seed if args.seed is None else args.seed, device=args.device)
    try:
        if args.task in ('fudan_ppo_walk', 'fudan_ppo_step', 'fudan_ppo_jump'):
            return check_fudan(args, env, train_cfg)
        runner, _ = task_registry.make_alg_runner(env, args.task, train_cfg=train_cfg, device=args.device)
        if args.checkpoint is not None:
            runner.load(str(args.checkpoint), strict=True, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
        obs, _ = env.get_observations(), None
        n = env.num_envs
        with torch.inference_mode():
            for _ in range(args.steps):
                obs, reward, _, _ = env.step(policy(obs))
                for name in ('actor', 'critic'):
                    if not torch.isfinite(obs[name]).all():
                        raise RuntimeError(f'Non-finite {name} observation')
                if not torch.isfinite(reward).all():
                    raise RuntimeError('Non-finite reward')
        shapes = {name: list(obs[name].shape) for name in ('actor', 'critic')}
        expected = {'actor': [n, 39], 'critic': [n, 82]}
        if args.task == 'supermimic':
            expected = {'actor':[n,25], 'critic':[n,71]}
            if obs['history'].shape != (n,125) or not torch.isfinite(obs['history']).all():
                raise RuntimeError('Invalid split-policy history')
        if shapes != expected:
            raise RuntimeError(f'Observation shapes {shapes}, expected {expected}')
        print(json.dumps(dict(kind='finite physics/interface check; no training', task=args.task,
                              steps=args.steps, num_envs=n, checkpoint=str(args.checkpoint),
                              observation_shapes=shapes, action_dim=env.num_actions,
                              physics_dt_s=env.unwrapped.physics_dt,
                              policy_dt_s=env.unwrapped.step_dt), indent=2))
    finally:
        env.close()


def main():
    args = get_args(__doc__, defaults={'num_envs': 2}, extra=(
        checkpoint_arg(), (('--steps',), dict(type=int, default=32)),
        (('--smp-prior',), dict(type=Path, default=None, help='Enable finite SMP PPO checks')),
    ))
    check(args)


if __name__ == '__main__':
    main()
