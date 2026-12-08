"""Check production PPO capacity without updates and audit a completed Walk budget."""

import argparse
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale, dr_record
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha


TASK = 'fudan_ppo_walk'


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps(data), flush=True)


def capacity(args):
    args.output.mkdir(parents=True, exist_ok=False)
    cfg, ppo = task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg, args.dr_scale)
    torch.manual_seed(ppo.seed)
    torch.cuda.reset_peak_memory_stats()
    env = runner = None
    result = dict(passed=False, num_envs=args.num_envs, dr=dr_record(cfg), optimizer_updates=0)
    try:
        env, _ = task_registry.make_env(TASK, env_cfg=cfg, num_envs=args.num_envs, device='cuda:0')
        runner, _ = task_registry.make_alg_runner(env, TASK, train_cfg=ppo, log_dir=args.output/'runner')
        frozen = {key: value.clone() for key, value in runner.policy.state_dict().items()}
        backward = dict(primary_updates=0, encoder_updates=0)

        def check_gradients(optimizer, counter):
            gradients = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
            assert gradients and torch.stack([g.isfinite().all() for g in gradients]).all(), counter
            backward[counter] += 1

        constraint_peak = 0
        sim = env.env.sim
        start = time.monotonic()
        with patch('torch.optim.Adam.step', side_effect=AssertionError('Capacity must never update Adam')):
            obs, critic, history = runner.initialize_rollout()
            with torch.inference_mode():
                for _ in range(runner.num_steps_per_env):
                    action = runner.alg.act(obs, history, critic)
                    obs, critic, reward, done, info, history = env.step(action)
                    assert all(x.isfinite().all() for x in (obs, critic, reward, history))
                    assert not sim.wp_data.overflow.numpy().any(), 'Warp capacity overflow'
                    constraint_peak = max(constraint_peak, int(sim.wp_data.nefc.numpy().max()))
                    runner.alg.process_env_step(reward, done, info, obs)
                runner.alg.compute_returns(torch.cat((critic, runner.policy.encode(history)), -1))
            sample_seconds = time.monotonic() - start
            runner.alg.optimizer_step = check_gradients
            assert all(math.isfinite(x) for x in runner.alg.update())
        expected = ppo.algorithm.num_learning_epochs * ppo.algorithm.num_mini_batches
        assert all(count == expected for count in backward.values()), backward
        assert all(torch.equal(frozen[key], weight) for key, weight in runner.policy.state_dict().items())
        assert not runner.alg.optimizer.state and not runner.alg.extra_optimizer.state
        assert runner.primary_updates == runner.encoder_updates == 0
        result.update(passed=True, rollout_steps=runner.num_steps_per_env, sample_seconds=sample_seconds,
                      minibatch=args.num_envs * runner.num_steps_per_env // ppo.algorithm.num_mini_batches,
                      constraint_peak=constraint_peak, capacity_overflow=False, backward=backward,
                      weights_unchanged=True, adam_state_empty=True,
                      peak_torch_bytes=torch.cuda.max_memory_allocated(),
                      gpu_free_total_bytes=list(torch.cuda.mem_get_info()),
                      elapsed_seconds=time.monotonic() - start)
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        if runner is not None:
            runner.writer.close()
        if env is not None:
            env.close()
        write(args.output/'report.json', result)


def finite(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def same_state(a, b):
    if torch.is_tensor(a):
        return torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    return a == b


def audit(args):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg, ppo = task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg, args.dr_scale)
    report = json.loads((args.log_dir/'training_report.json').read_text())
    initial = torch.load(args.log_dir/'model_initial.pt', map_location='cpu', weights_only=False)
    final_path = args.log_dir/'model_final.pt'
    final = torch.load(final_path, map_location='cpu', weights_only=False)
    periodic = torch.load(args.log_dir/f'model_{args.iterations}.pt', map_location='cpu', weights_only=False)
    expected = dict(iterations=args.iterations, transitions=args.iterations * args.num_envs * ppo.runner.num_steps_per_env,
                    primary_updates=args.iterations * ppo.algorithm.num_learning_epochs * ppo.algorithm.num_mini_batches,
                    partial_update=False, num_envs=args.num_envs, dr_scale=args.dr_scale, dr=dr_record(cfg), resume_from=None)
    expected['encoder_updates'] = expected['primary_updates']
    for key, value in expected.items():
        assert final[key] == report[key] == value, key
    assert report['stopped_by'] == 'iteration_budget'
    assert report['target_iteration'] == report['iteration_budget'] == report['iterations_added'] == args.iterations
    assert report['checkpoint_sha256'] == sha(final_path)
    assert initial['iterations'] == initial['transitions'] == report['initial_iterations'] == 0
    assert initial['primary_updates'] == initial['encoder_updates'] == 0
    assert initial['initialization'] == final['initialization'] == f'random_from_scratch_seed_{ppo.seed}'
    keys = ('model_state_dict', 'optimizer_state_dict', 'encoder_optimizer_state_dict')
    assert all(finite(final[key]) and same_state(periodic[key], final[key]) for key in keys)
    assert not same_state(initial['model_state_dict'], final['model_state_dict'])
    for key in keys[1:]:
        counts = [int(value['step'].item()) for value in final[key]['state'].values()]
        assert counts and set(counts) == {expected['primary_updates']}, (key, counts)

    events = EventAccumulator(str(args.log_dir), size_guidance={'scalars': 0}).Reload()
    expected_steps = list(range(1, args.iterations + 1))
    tags = events.Tags()['scalars']
    assert {'Train/reward', 'Loss/value', 'Loss/policy', 'Loss/velocity_estimator'} <= set(tags)
    for tag in tags:
        points = events.Scalars(tag)
        assert [point.step for point in points] == expected_steps, tag
        assert all(math.isfinite(point.value) for point in points), tag
    rewards = events.Scalars('Train/reward')
    write(args.output, dict(passed=True, **expected, checkpoint_sha256=sha(final_path),
                            model_and_optimizer_finite=True, last_periodic_matches_final=True,
                            tensorboard_scalar_tags=len(tags), reward_first=rewards[0].value,
                            reward_last=rewards[-1].value, reward_last_100_mean=sum(p.value for p in rewards[-100:])/min(100, len(rewards))))


def resume_probe(args):
    args.output.mkdir(parents=True, exist_ok=False)
    cfg, ppo = task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg, 1.)
    with patch('torch.optim.Adam.step', side_effect=AssertionError('Resume probe must never update Adam')):
        env, _ = task_registry.make_env(TASK, env_cfg=cfg, num_envs=args.num_envs, device='cuda:0')
        runner = None
        try:
            runner, _ = task_registry.make_alg_runner(env, TASK, train_cfg=ppo, log_dir=args.output)
            saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
            assert saved['dr_scale'] < 1.
            runner.load(args.checkpoint, allow_disturbance_change=True)
            for field, value in (('model_state_dict', runner.policy.state_dict()),
                                 ('optimizer_state_dict', runner.alg.optimizer.state_dict()),
                                 ('encoder_optimizer_state_dict', runner.alg.extra_optimizer.state_dict()),
                                 ('torch_rng', torch.get_rng_state()), ('cuda_rng', torch.cuda.get_rng_state_all())):
                assert same_state(saved[field], value), field
            for field in ('transitions', 'primary_updates', 'encoder_updates'):
                assert getattr(runner, field) == saved[field], field
            assert runner.iteration == saved['iterations']
            delays = from_task_config(env.cfg)
            assert delays.action_delay_ms == (5., 15.) and delays.sensor_delay_ms == (0., 5.)
            write(args.output/'report.json', dict(passed=True, iterations=runner.iteration, optimizer_updates=0,
                                                  dr=dr_record(cfg), checkpoint_sha256=sha(args.checkpoint)))
        finally:
            if runner is not None:
                runner.writer.close()
            env.close()


def main():
    parser = argparse.ArgumentParser(__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for name in ('capacity', 'audit', 'resume-probe'):
        mode = modes.add_parser(name)
        mode.add_argument('--output', type=Path, required=True)
        mode.add_argument('--num-envs', type=int, required=True)
        if name != 'resume-probe':
            mode.add_argument('--dr-scale', type=float, default=1.)
        if name == 'audit':
            mode.add_argument('--log-dir', type=Path, required=True)
            mode.add_argument('--iterations', type=int, required=True)
        if name == 'resume-probe':
            mode.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    {'capacity': capacity, 'audit': audit, 'resume-probe': resume_probe}[args.mode](args)


if __name__ == '__main__':
    main()
