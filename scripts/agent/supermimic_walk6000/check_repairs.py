"""Walk6000 clean 修复的零更新检查。可另加本机冻结轨迹做接触回归。"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.supermimic.motion import physical47_from_full64, expand_motion47_to_full64
from ct_mjlab.supermimic_walk6000.stage2 import Adapter, Stage2, StageReplay
from ct_mjlab.supermimic_walk6000.support import WheelSupport, ground_failure
from ct_mjlab.supermimic_walk6000.world_model import causal_actions, limit_wheels
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def timing(env, learner):
    restore = snapshot(env)
    ids = torch.arange(env.num_envs, device=env.device)
    action = torch.full_like(env.action.raw_action, .5)
    params = env.params()
    assert env.action.hip_torque_delays_ms[0].tolist() == [7.25, 11.5, 7.25, 11.5]
    observed = []
    original = env.action.apply_actions

    def capture():
        original()
        torque = env.action._motor_response_torque.clone()
        torque[:, [2, 5]] = env.action.wheel_motor.last_shaft_torque
        observed.append(torque)

    with torch.no_grad(), patch.object(env.action, 'apply_actions', capture):
        for sign in (-1, 1):
            restore()
            env.support.reset(ids)
            env.step(action * sign, auto_reset=False, resample=False)
            env.step(action * 0., auto_reset=False, resample=False)
    a, b = torch.stack(observed).chunk(2)
    diff = (a - b).abs().median(1).values
    onset = (diff > 1e-3).long().argmax(0)
    visible = causal_actions(params, action, env.action_history)[0].ne(0.)
    # 当前动作正负切换后，实测最先出现非零力矩差的子步（从 0 计）。
    assert (diff.max(0).values > 1e-3).all() and onset.tolist() == [7, 11, 12, 7, 11, 12], diff
    assert torch.equal(visible, (onset < 10).expand_as(visible))
    restore()
    env.support.reset(ids)
    # 不能靠新模型末层全零来证明饱和等效，使用临时非零读出，不执行优化器。
    world = learner.world
    head = {f'net.{len(world.net)-1}.weight': torch.randn_like(world.net[-1].weight) * .01}
    state = env.motion()
    age = env.episode_steps[:, None].float()
    history = action.repeat(1, 3)
    with torch.no_grad():
        initial = state
        # TorchScript 首次执行旋转特征会切换内核，先同输入预热，再逐位比较。
        world.features(initial, params, action, history, age)
        results = []
        for v in (15., 15., 25.):
            state = initial
            u = action.clone()
            u[:, 2], u[:, 5] = v, -v
            h = history.clone()
            h[:, 2::6], h[:, 5::6] = v, -v
            rows = []
            for step in range(24):
                original_features = world.features(state, params, u, h, age + step)
                limited = limit_wheels(h.view(-1, 3, 6)).flatten(1)
                capped_features = world.features(state, params, limit_wheels(u), limited, age + step)
                assert torch.equal(original_features, capped_features)
                state = torch.func.functional_call(world, head, (state, params, u, h, age + step))
                h = torch.cat((u, h[:, :12]), 1)
                rows.append(state)
            results.append(torch.stack(rows))
        warm, *results = results
        assert torch.isfinite(warm).all() and all(torch.isfinite(v).all() for v in results)
        assert torch.equal(*results), (float((warm-results[0]).abs().max()),
                                       (results[0]-results[1]).abs().flatten(1).max(1).values)
        row = env.collect(u)
        assert torch.equal(row['action'], u.clamp(-3, 3)) and torch.equal(row['action'], env.obs[:, -6:])
        assert torch.equal(row['action'], env.action_history[:, :6])
        assert torch.equal(row['action'], env.frames[:, -6:])
    restore()
    env.support.reset(ids)
    return dict(first_changed_substep=onset.tolist(), reachable=visible[0].tolist(),
                first_repeat_max_delta=float((warm-results[0]).abs().max()),
                h24_equivalent_max_delta=float((results[0] - results[1]).abs().max()),
                execution_matches_history=True)


def check_load_counter(device):
    # 单步低载、间断低载、起步低载、持续低载，以及局部复位。
    guard = WheelSupport(5, device)
    x = torch.ones(5, 1000, device=device)
    x[0, :500] = 0.
    x[1, 500:] = 0.
    x[2, 520:570] = 0.
    x[2, 650:705] = 0.
    x[3, 500:] = 0.
    x[4] = .8
    hits = []
    for tick, values in enumerate(x.split(10, 1)):
        if tick == 60:
            guard.reset([3])
        hits.append(guard.update(values)[1])
    hits = torch.stack(hits)
    assert hits[:, 1].nonzero()[0].item() == 61 and not hits[:, [0, 2, 3, 4]].any()
    force = torch.zeros(5, 3, 10, 3, device=device)
    force[0, 0, 0, 0] = 1.01
    force[1, 2, 9, 2] = -21.
    force[2, 1:, 5, 2] = -11.
    force[3, 0, 0, 1] = 1.
    force[4, 1, 0, 2] = -4.
    assert ground_failure(force, force.new_full((5,), 100.), 0).tolist() == [True, True, True, False, False]
    return True


def physical(env, learner, batch):
    replay = StageReplay(env.num_envs, 256, env.device)
    env.action.record_substeps = True
    original = env.support.update
    errors, resets, samples, immediate = [], 0, 0, 0

    def compare(ratios):
        truth = torch.stack(env.action.substep_rows)
        errors.append((ratios - (truth[:, :, 14:16].sum(-1) / truth[:, :, 17]).T).abs().max())
        return original(ratios)

    with patch.object(env.support, 'update', compare):
        for tick in range(100):
            row = learner.collect(0., exploration_std=.2)
            replay.append(row)
            learner.world.observe(row, replay.train, through_terminal=True)
            if env.grounded.any():
                assert row['failure'][env.grounded].all()
                immediate += int((env.grounded & (row['age'][:, 0] < 50)).sum())
            if env.failed.any():
                ids = env.failed
                assert row['failure'][ids].all() and row['done'][ids].all()
                assert not env.support.streak[ids].any() and not env.support.previous[ids].any()
                assert not env.action_history[ids].any() and not env.episode_steps[ids].any()
                assert torch.equal(env.frames[ids], env.obs[ids].repeat(1, 5))
                assert not torch.equal(row['next_motion47'][ids], env.motion()[ids])
                resets += int(env.unloaded.sum())
            samples += int(row['done'].sum())
    peak = float(torch.stack(errors).max())
    assert peak < 1e-5 and resets > 0 and immediate > 0, (peak, resets, immediate)
    assert not env.env.sim.wp_data.overflow.numpy().any()
    rows = replay.sample(8, batch, through_terminal=True)
    expected = torch.ones_like(rows['done'])
    expected[1:] = rows['done'][:-1].cumsum(0) == 0
    assert torch.equal(rows['mask'], expected)
    assert (rows['done'] & expected).any() and (~expected).any()
    assert torch.equal(rows['next_motion47'][:-1][expected[1:]], rows['motion47'][1:][expected[1:]])
    clean = replay.sample(1, batch)
    assert not clean['done'].any()
    learner.world.requires_grad_(True)
    wg = learner.backward('world', learner.world.loss(rows), False)
    start = {key: value[0] for key, value in clean.items()}
    loss, states, targets, actions, _ = learner.imagine(start, 24)
    assert torch.stack(actions).abs().max() <= 3
    ag = learner.backward('actor', loss, False)
    cg = learner.backward('critic', learner.critic_loss(states, targets), False)
    assert min(wg, ag, cg) > 0
    return dict(substep_max_error=peak, transitions=env.num_envs * 100, batch=batch, boundaries=samples,
                unloaded_resets=resets, ground_failures_before_500ms=immediate,
                terminal_frames=int((rows['done'] & expected).sum()), masked_after_done=int((~expected).sum()),
                gradients=[wg, ag, cg])


def regression(folder, env, learner):
    report = {}
    terms = learner.terms
    for group, model in [('dense','stage2_500'), ('dense','stage2_2000'), ('low','stage2_500'),
                         ('low','stage2_1000'), ('low','stage2_2000'), ('dense','walk6000'), ('low','walk6000')]:
        with np.load(folder / group / model / 'trace.npz') as data:
            # 各完整回合的后 5 秒每 100 ms 取一帧。用旧实测奖励检验新增项是否足够。
            complete = data['complete']
            q = data['qpos'][200::10, complete]
            reward = data['trace'][200::10, complete, 2]
            loads = data['loads']
            nonwheel = data['extra'][:, :, 4:]
        hit = ((loads[:, :, 2] > 1.).any(0)
               | (nonwheel.clip(min=0).sum(-1) > .2 * loads[9::10, :, 3]).any(0))
        assert not hit.any() if model == 'walk6000' else hit.all()
        guarded = WheelSupport(len(complete), env.device)
        ratio = torch.as_tensor(loads[:1000, :, :2].sum(2) / loads[:1000, :, 3], device=env.device)
        failed = torch.stack([guarded.update(x.T)[1] for x in ratio.split(10)]).any(0)
        assert (not failed.any()) if model == 'walk6000' else failed.all()
        cuts, grads = [], []
        for block in torch.as_tensor(q.reshape(-1, 25), device=env.device).split(1024):
            motion = physical47_from_full64(torch.cat((block, block.new_zeros(len(block), 24)), 1))
            state = expand_motion47_to_full64(motion.requires_grad_())
            pos, rot, *_ = terms.fk(state[:, :25], state[:, 25:49])
            severity, _ = terms.support.measure(pos, rot, terms.support_cfg)
            penalty = severity * terms.support_cfg['loss_scale'] * terms.dt
            grad = torch.autograd.grad(penalty.sum(), motion)[0]
            assert torch.isfinite(grad).all()
            cuts.append(penalty.detach())
            grads.append(grad[:, :23].norm(dim=1))
        cut = torch.cat(cuts).cpu().numpy().reshape(reward.shape)
        gradient = torch.cat(grads)
        new = (reward + cut).mean(0)
        if model == 'walk6000':
            assert np.max(abs(cut)) == 0.
        else:
            assert (new < 0).all() and gradient.median() > 0, (group, model, new.max(), gradient.median())
        report[group + '_' + model] = dict(flagged=int(failed.sum()), grounded=int(hit.sum()), completed=len(new),
            sampled_frames=reward.size, mean_old=float(reward.mean()), mean_adjusted=float(new.mean()),
            nonnegative_adjusted=int((new >= 0).sum()), median_gradient=float(gradient.median()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--recordings', type=Path)
    parser.add_argument('--num-envs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=512)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error('Checks require assertions and a new output path')
    torch.set_num_threads(1)
    torch.manual_seed(71)
    env = Adapter(None, args.num_envs, 71, 'cuda:0', 'clean', low_cmd=True)
    try:
        with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('Zero updates only')):
            learner = Stage2(env, None, privileged_critic=True, grad_value_clip=.1)
            assert len(learner.terms.support.bodies) == 15
            assert all(env.env.sim.mj_model.body(i).name.startswith('robot/') for i in learner.terms.support.bodies)
            result = dict(device=torch.cuda.get_device_name(), contract=learner.contract,
                          world_contract=learner.world.contract, adam_updates=0,
                          load_counter=check_load_counter(env.device), timing=timing(env, learner),
                          physical=physical(env, learner, args.batch))
            if args.recordings:
                result['regression'] = regression(args.recordings, env, learner)
            assert not any(optimizer.state for optimizer in learner.optimizers.values())
            result.update(passed=True, peak_bytes=torch.cuda.max_memory_allocated())
            text = json.dumps(result, allow_nan=False, indent=2)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x') as f:
                f.write(text + '\n')
            print(text)
    finally:
        env.close()


if __name__ == '__main__':
    main()
