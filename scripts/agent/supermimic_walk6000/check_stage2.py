import argparse
import io
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ct_mjlab.supermimic_walk6000.stage2 import (
    Adapter, Collector, CONTRACT, DEFAULT, Stage2, StageReplay, WORLD_SHA, collector_fraction)
from ct_mjlab.supermimic_walk6000.world_model import ACTION_DELAY


def delayed_response(learner, row, actions):
    # 固定后续动作，排除 Actor 读到上一拍动作产生的旁路梯度。
    motion, history = row['motion47'], row['action_history']
    first = actions[0].detach().requires_grad_()
    response = []
    for tick in range(3):
        action = first if not tick else actions[tick].detach()
        motion = learner.world(motion, row['params'], action, history, row['age'] + tick)
        history = torch.cat((action, history[:, :12]), -1)
        speed = motion[:, [31, 36]]
        jacobian = torch.stack([torch.autograd.grad(channel.sum(), first, retain_graph=True)[0][:, [2, 5]]
                                for channel in speed.unbind(-1)])
        response.append(jacobian.abs().amax(dim=(0, 2)))
    delay = row['params'][:, ACTION_DELAY]
    onset = torch.stack(response)
    assert torch.isfinite(onset).all() and not onset[0].any()
    assert not onset[1, delay > 15].any()
    assert (onset[1, delay <= 15] > 0).all() and (onset[2, delay > 15] > 0).all()
    return dict(h2_blocked_max=float(onset[1, delay > 15].max()),
                h2_active_min=float(onset[1, delay <= 15].min()),
                h3_late_min=float(onset[2, delay > 15].min()))


def verify(learner):
    env, terms = learner.env, learner.terms
    modules = dict(learner.modules, collector=env.collector.policy)
    initial = {name: {key: value.clone() for key, value in module.state_dict().items()}
               for name, module in modules.items()}
    replay = StageReplay(env.num_envs, 64, env.device)
    errors, frames, endpoint_frames, active = [], [], [], []
    original = env.reward
    apply = env.action.apply_actions
    last_q = torch.empty_like(env.velocity)

    def capture():
        last_q.copy_(env.env.sim.data.qpos[:, terms.motor_q])
        apply()

    @torch.no_grad()
    def compare():
        truth, real = original()
        motion = env.motion()
        inputs = (motion, params, env.commands, env.action.raw_action)
        measured, _ = terms.sample_motor(motion, last_q)
        frames.append((terms.frame(*inputs, measured) - env.frame()).abs())
        endpoint_frames.append((terms.frame(*inputs) - env.frame()).abs())
        predicted, imagined, survival, counter = terms.reward(
            before, *inputs, history, velocity, parking, measured)
        endpoint_total, endpoint_terms, _, _ = terms.reward(
            before, *inputs, history, before[:, terms.motor_v], parking)
        assert torch.equal(counter, env.damping_steps) and torch.isfinite(survival).all()
        active.append((counter >= 35).sum())
        assert real.keys() == imagined.keys()
        errors.append({key: (value - imagined[key]).abs() for key, value in real.items()})
        errors[-1]['total'] = (truth - predicted).abs()
        errors[-1]['endpoint_total'] = (truth - endpoint_total).abs()
        for key in ('dof_vel', 'dof_acc', 'parking_hip_vel'):
            errors[-1]['endpoint_' + key] = (real[key] - endpoint_terms[key]).abs()
        return truth, real

    env.action.disturbances.action_steps[:11] = torch.arange(10, 21, device=env.device)
    schedule = [collector_fraction(step, 2000, .8, .3, 4096) for step in range(5000)]
    assert set(schedule[1999:]) == {1229 / 4096}
    assert schedule == sorted(schedule, reverse=True) and min(schedule) == 1229 / 4096
    fractions = []
    with patch.object(env, 'reward', compare), patch.object(env.action, 'apply_actions', capture):
        for tick in range(64):
            before, params = env.motion(), env.params()
            history, velocity, parking = env.action_history, env.velocity.clone(), env.damping_steps.clone()
            mix = 1. if tick < 48 else collector_fraction(tick - 48, 16, .8, .3, env.num_envs)
            teacher = env.collector.act(env.obs, env.frames)
            row = learner.collect(mix)
            fractions.append(int((row['action'] == teacher).all(1).sum()) / env.num_envs)
            assert fractions[-1] == mix and mix >= .3
            replay.append(row)
            assert torch.equal(env.frames[:, -25:], env.obs)
    stats = {}
    for key in errors[0]:
        error = torch.cat([sample[key] for sample in errors])
        assert torch.isfinite(error).all()
        stats[key] = dict(mae=float(error.mean()), maximum=float(error.max()))
    obs = float(torch.cat(frames).max())
    assert obs < 1e-5, torch.cat(frames).amax(0)
    endpoint_error = torch.cat(endpoint_frames).amax(0)
    assert torch.isfinite(endpoint_error).all()
    for key, values in stats.items():
        if key not in ('torques', 'total', 'endpoint_total'):
            assert values['maximum'] < 1e-5, (key, values)
    assert learner.actor.act(env.obs[:1], env.frames[:1]).shape == (1, 6)
    assert row['params'][:, ACTION_DELAY].unique().tolist() == list(range(10, 21))
    learner.world.requires_grad_(True)
    world_norm = learner.backward('world', learner.world.loss(replay.sample(8, 32)), False)
    learner.optimizers['world'].zero_grad(set_to_none=True)
    loss, states, targets, actions, motions = learner.imagine(row, 12)
    first = actions[0]
    assert not any(weight.requires_grad for module in (learner.critic, learner.world)
                   for weight in module.parameters())
    jacobian = torch.stack([torch.autograd.grad(channel.sum(), first, retain_graph=True)[0]
                            for channel in motions[0].unbind(-1)])
    assert jacobian.abs().max() == 0

    def predict(action):
        return learner.world(row['motion47'], row['params'], action, row['action_history'], row['age'])

    predict(first)
    base = predict(first)
    diff = (base - predict(first + .5)).abs().max().detach()
    assert torch.equal(base, predict(first)) and diff == 0
    onset = delayed_response(learner, row, actions)
    assert torch.isfinite(torch.stack(motions)).all()
    delayed = torch.autograd.grad(motions[3][:, [31, 36]].sum(), first, retain_graph=True)[0][:, [2, 5]]
    gradient = torch.autograd.grad(loss, first, retain_graph=True)[0]
    assert torch.isfinite(delayed).all() and (delayed.abs().sum(1) > 0).all()
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    actor_norm = learner.backward('actor', loss, False)
    assert all(weight.grad is None for module in (learner.world, learner.critic)
               for weight in module.parameters())
    critic_norm = learner.backward('critic', learner.critic_loss(states, targets), False)
    assert min(actor_norm, critic_norm, world_norm) > 0
    assert all(not optimizer.state for optimizer in learner.optimizers.values())
    for name, module in modules.items():
        assert all(torch.equal(initial[name][key], value) for key, value in module.state_dict().items())
    return dict(passed=obs < 1e-5, sampled_frame_passed=obs < 1e-5, open_loop=onset,
                min_actual_mix=min(fractions), min_mix_4096=min(schedule),
                gpu=torch.cuda.get_device_name(), contract=CONTRACT, world_sha256=WORLD_SHA,
                world_contract=learner.world.contract, num_envs=env.num_envs, horizon=12, adam_updates=0,
                unchanged=True, delay_ms=row['params'][:, ACTION_DELAY].unique().tolist(),
                max_action_jacobian=float(jacobian.abs().max()), max_output_diff=float(diff), obs_max=obs,
                motion_only_obs_max=float(endpoint_error.max()), motion_only_by_channel=endpoint_error.tolist(),
                reward_errors=stats,
                parking_active=int(torch.stack(active).sum()), actor_grad=actor_norm, critic_grad=critic_norm,
                world_grad=world_norm, first_action_grad=float(gradient.norm()),
                min_delayed_wheel_grad=float(delayed.abs().sum(1).min()), row_bytes=replay.row_bytes,
                bytes_4096={steps: replay.row_bytes * 4096 * steps for steps in (256, 512)})


def check_resume(learner, legacy, learner_path):
    try:
        learner.restore(legacy, 4)
    except ValueError as error:
        if 'Missing Adam states' not in str(error):
            raise
    else:
        raise AssertionError('Legacy checkpoint unexpectedly accepted')
    # 用独立测试数据验证非空 Adam 状态的读写，不执行优化器更新。
    fixture = learner.checkpoint(argparse.Namespace(world_updates=4), 1, 20)
    for name, optimizer in fixture['optimizers'].items():
        for index, weight in enumerate(learner.modules[name].parameters()):
            optimizer['state'][index] = dict(step=torch.tensor(float(fixture[name + '_updates'])),
                                             exp_avg=torch.full_like(weight, .125),
                                             exp_avg_sq=torch.full_like(weight, .25))
    stream = io.BytesIO()
    torch.save(fixture, stream)
    stream.seek(0)
    restored = Stage2(learner.env, learner_path)
    assert restored.restore(stream, 4) == (1, 20)
    assert torch.equal(restored.order, learner.order)
    for name, module in restored.modules.items():
        assert all(torch.equal(value, fixture[name][key]) for key, value in module.state_dict().items())
        actual = restored.optimizers[name].state_dict()
        assert actual['param_groups'] == fixture['optimizers'][name]['param_groups']
        for index, item in fixture['optimizers'][name]['state'].items():
            assert all(torch.equal(actual['state'][index][key], value) for key, value in item.items())
    return dict(legacy_rejected=True, synthetic_adam_roundtrip=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--init-world', required=True)
    parser.add_argument('--check-legacy')
    parser.add_argument('--num-envs', type=int, default=20)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.num_envs < 11:
        parser.error('Need new output and >=11 environments')
    torch.set_num_threads(1)
    torch.manual_seed(71)
    env = Adapter(Collector(DEFAULT, 'cuda:0'), args.num_envs, 71, 'cuda:0', 'full')
    try:
        learner = Stage2(env, args.init_world)
        report = verify(learner)
        if args.check_legacy:
            report['resume'] = check_resume(learner, args.check_legacy, args.init_world)
    finally:
        env.close()
    payload = json.dumps(report, indent=2, allow_nan=False)
    print(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(payload)
    assert report['passed'], 'Sampled frame exceeds 1e-5'


if __name__ == '__main__':
    main()
