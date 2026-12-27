"""低速续训前的 GPU 检查。冻结权重，在同一状态比较 24 拍动作微扰，结果不计作行为验收。"""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.supermimic_walk6000.stage2 import Adapter, Stage2
from ct_mjlab.supermimic_walk6000.support import stability_terms
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def check_restored(learner, saved):
    for name, module in learner.modules.items():
        for key, tensor in module.state_dict().items():
            assert torch.equal(tensor.cpu(), saved[name][key]), (name, key)
        prev, now = saved['optimizers'][name], learner.optimizers[name].state_dict()
        assert prev['param_groups'] == now['param_groups'] and prev['state'].keys() == now['state'].keys()
        for key, state in now['state'].items():
            for k in ('step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(state[k].cpu(), prev['state'][key][k]), (name, key, k)
    assert torch.equal(learner.order.cpu(), saved['order'])


def check_parking(cfg, device):
    # 前滑、后滑、侧滑同罚，行驶和原地转向不触发停车项。
    v = torch.tensor([[0., 0.], [.05, 0.], [.075, 0.], [-.075, 0.], [0., .075],
                      [.2, 0.], [.075, 0.], [.075, 0.]], device=device, requires_grad=True)
    command = v.new_zeros(len(v), 3)
    command[6, 0], command[7, 1] = .01, -.1
    terms = stability_terms(cfg, command, command[:, 2], v, command[:, 2], .01)
    r = terms['parking_speed']
    assert r[0] == r[6] == r[7] == 0 and r[0] > r[1] > r[2] > r[5]
    assert r[2] == r[3] == r[4]
    grad = torch.autograd.grad(r.sum(), v)[0]
    assert (grad[[0, 6, 7]] == 0).all() and ((v[1:6]*grad[1:6]).sum(1) < 0).all()
    return r.detach().tolist()


def directions(learner, start, raw, group):
    # 只求动作方向，不改变策略参数。固定其余动作，保留越过轮电机延迟的梯度。
    action = raw.detach().requires_grad_()
    history, motion = start['action_history'], start['motion47']
    seq = [motion]
    for i, a in enumerate(action):
        motion = learner.world(motion, start['params'], a, history, start['age'] + i)
        history = torch.cat((a, history[:, :12]), 1)
        seq.append(motion)
    extra = learner.terms.stability(torch.stack(seq), start['command'])
    score = extra['load_variation'][:, group == 0].sum() + extra['parking_speed'][:, group == 3].sum()
    gradient = torch.autograd.grad(score, action)[0]
    peak = gradient.abs().amax((0, 2))
    assert torch.isfinite(gradient).all() and (peak[(group == 0) | (group == 3)] > 0).all()
    assert not peak[(group == 1) | (group == 2)].any()
    return .01 * gradient / peak.clamp_min(1e-8)[None, :, None]


@torch.no_grad()
def prepare(env, actor):
    n = env.num_envs
    group = torch.arange(n, device=env.device) % 4
    command = env.commands.clone()
    command[:, 2] = command.new_tensor([.186, .22, .26, .26])[group]
    command[group == 3, :2] = 0.
    obs = update_evaluation_commands(env, command, env.obs)
    env.history.view(n, 5, 25)[:, :, 6:9] = obs[:, None, 6:9]
    live = torch.ones_like(group, dtype=torch.bool)
    history = obs.new_zeros(n, 18)
    for _ in range(300):
        u = actor.act(obs, env.history).masked_fill(~live[:, None], 0.)
        obs, _, _, done, _, _ = env.step(u, auto_reset=False, resample=False)
        history = torch.cat((u, history[:, :12]), 1)
        live &= ~done
    assert torch.equal(command, env.commands)
    ids = torch.cat([torch.where(live & (group == i))[0][:128] for i in range(4)])
    assert len(ids) == 512
    start = dict(motion47=env.motion()[ids], velocity=env.velocity[ids], frames=env.history[ids],
                 params=env.params()[ids], action_history=history[ids], age=env.episode_steps[ids, None].float(),
                 parking=obs.new_zeros(512, 1), command=command[ids])
    return ids, group[ids], start


@torch.no_grad()
def measure(env, actor, ids, start, actions=None):
    assert torch.equal(env.motion()[ids], start['motion47']) and torch.equal(env.history[ids], start['frames'])
    steps, raw, speed, forces = [start['motion47']], [], [], []
    for i in range(24):
        u = actor.act(env.history[:, -25:], env.history)
        if actions is not None:
            u[ids] = actions[i]
        _, _, _, done, extra, _ = env.step(u, auto_reset=False, resample=False)
        assert not done[ids].any() and torch.equal(env.commands[ids], start['command'])
        assert torch.equal(u[ids], env.action.raw_action[ids])
        rows = torch.stack(env.action.substep_rows)[:, ids]
        ratio = rows[:, :, 14:16].sum(-1) / rows[:, :, 17]
        endpoint = env.motion()[ids]
        ref = stability_terms(env.stability_cfg, start['command'], endpoint[:, 2],
                              endpoint[:, 23:25], ratio.mean(0) - 1., env.dt)
        for key, value in ref.items():
            assert torch.allclose(extra['terms'][key][ids], value, atol=1e-6, rtol=0.), key
        forces.append(ratio)
        raw.append(u[ids])
        speed.append(endpoint[:, 23:25].norm(dim=1))
        steps.append(endpoint)
    assert not env.env.sim.wp_data.overflow.numpy().any()
    return torch.stack(steps), torch.stack(raw), torch.stack(speed), torch.stack(forces)


def check(env, learner):
    ids, group, start = prepare(env, learner.actor)
    env.action.record_substeps = True
    restore = snapshot(env)
    counter = env.support
    old = [t.clone() for t in (counter.previous, counter.age, counter.streak)]
    actual, raw, speed, force = measure(env, learner.actor, ids, start)
    loss, _, targets, _, predicted = learner.imagine(start, 24)
    rollout = torch.stack([start['motion47'], *predicted])
    terms = learner.terms.stability(rollout, start['command'])
    norms = {}
    for key in ('load_variation', 'parking_speed'):
        grad = torch.autograd.grad(-terms[key].mean(), tuple(learner.actor.parameters()), retain_graph=True)
        norm = torch.stack([g.square().sum() for g in grad]).sum().sqrt()
        assert torch.isfinite(norm) and norm > 0
        norms[key] = float(norm)
    assert torch.isfinite(targets).all() and learner.backward('actor', loss, False) > 0
    delta = directions(learner, start, raw, group)
    restore()
    for t, value in zip((counter.previous, counter.age, counter.streak), old):
        t.copy_(value)
    _, _, shifted, changed = measure(env, learner.actor, ids, start, (raw + delta).clamp(-3., 3.))
    measured = force[:-1, -1] - 1.
    estimated = learner.terms.load_delta(rollout.detach())
    identity = learner.terms.load_delta(actual)
    report = {}
    for index, key in enumerate(('low', 'mid', 'high', 'parking')):
        mask = group == index
        report[key] = dict(n=int(mask.sum()), observed_mae=float((identity - measured)[:, mask].abs().mean()),
                           forecast_mae=float((estimated - measured)[:, mask].abs().mean()),
                           measured_outside=int((measured[:, mask].abs() > .2).any(0).sum()),
                           forecast_outside=int((estimated[:, mask].abs() > .2).any(0).sum()),
                           load_rms=float((force[:, :, mask]-1).square().mean().sqrt()),
                           adjusted_load_rms=float((changed[:, :, mask]-1).square().mean().sqrt()),
                           speed=float(speed[:, mask].mean()), adjusted_speed=float(shifted[:, mask].mean()))
    print(json.dumps(report, indent=2), flush=True)
    assert max(r['observed_mae'] for r in report.values()) < .04
    assert max(r['forecast_mae'] for r in report.values()) < .06
    assert report['low']['forecast_outside'] >= 120 and report['high']['forecast_outside'] <= 5
    assert report['low']['adjusted_load_rms'] < report['low']['load_rms']
    assert report['parking']['adjusted_speed'] < report['parking']['speed']
    return dict(groups=report, gradients=norms, max_action_perturbation=float(delta.abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error('Requires assertions and a new output path')
    torch.set_num_threads(1)
    torch.manual_seed(271)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert saved['args']['clean_low_cmd'] and saved['actor_updates'] == 2000
    env = Adapter(None, 4096, 271, 'cuda:0', 'clean', low_cmd=True)
    try:
        with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('Preflight only')):
            learner = Stage2(env, None, privileged_critic=True, grad_value_clip=.1)
            assert learner.restore(args.checkpoint, 4) == (2000, 11730944)
            check_restored(learner, saved)
            report = check(env, learner)
            check_restored(learner, saved)
            report.update(passed=True, seed=271, device=torch.cuda.get_device_name(), adam_updates=0,
                          initial_actor=2000, world=saved['world_updates'], stability=env.stability_cfg,
                          checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                          parking_rewards=check_parking(env.stability_cfg, env.device))
            with args.output.open('x') as fp:
                json.dump(report, fp, indent=2, allow_nan=False)
    finally:
        env.close()


if __name__ == '__main__':
    main()
