"""第 3500 步续训前的 GPU 验证，禁止任何优化器更新。核对回放、控制状态、外部指令和真实响应。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.supermimic_walk6000.height_start import height_from_hips
from ct_mjlab.supermimic_walk6000.stage2 import (
    Adapter, CLEAN_CONTRACT, HEIGHT_CONTRACT, Stage2, StageReplay, evaluation_actor)
from ct_mjlab.supermimic_walk6000.support import MIN_HEIGHT
from scripts.agent.supermimic_walk6000.check_stability import check_restored
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def check_replay(path, saved, device):
    env = Adapter(None, 4096, 71, device, 'clean', low_cmd=True)
    try:
        learner = Stage2(env, None, privileged_critic=True, grad_value_clip=.1, height_start=True)
        count, transitions = learner.restore(path, 4)
        assert (count, transitions) == (3500, saved['transitions'])
        assert learner.contract == HEIGHT_CONTRACT and learner.control.state is None
        assert learner.terms.soft_height == .002 and env.cfg.rewards.height_sigma == .001
        check_restored(learner, saved)
        args = argparse.Namespace(**dict(saved['args'], height_start=True))
        with tempfile.TemporaryDirectory() as tmp:
            test = Path(tmp)/'roundtrip.pt'
            torch.save(learner.checkpoint(args, count, transitions), test)
            actor = evaluation_actor(test, device)
            assert learner.restore(test, 4) == (count, transitions)
            check_restored(learner, saved)
        replay = StageReplay(env.num_envs, 32, device)
        for tick in range(32):
            obs, frames, command = (v.clone() for v in (env.obs, env.frames, env.commands))
            expected = actor.act(obs, frames)
            assert torch.equal(frames, env.frames) and torch.equal(obs, env.obs)
            row = learner.collect(0., exploration_std=0.)
            assert torch.equal(row['action'], expected) and torch.equal(row['command'], command)
            assert torch.equal(row['frames'][:, -6:], frames[:, -6:])
            assert torch.equal(row['frames'][:, -18:], obs[:, 7:])
            assert torch.equal(row['action_history'][:, :6], obs[:, -6:])
            actor.control.reset(row['done'])
            assert torch.equal(learner.control.state, actor.control.state)
            replay.append(row)
        # 模拟部分环境结束，不能污染其他并行环境。
        keep = learner.control.state.clone()
        done = torch.arange(env.num_envs, device=device) % 3 == 0
        learner.control.reset(done)
        assert not learner.control.state[done].any() and torch.equal(learner.control.state[~done], keep[~done])
        start = {key: x[0] for key, x in replay.sample(1, 512).items()}
        loss, _, targets, actions, motions = learner.imagine(start, 24)
        with torch.no_grad():
            frames = start['frames']
            first = learner.control.correct(learner.actor(frames[:, -25:], frames), start['trim'])
            assert torch.allclose(first.clamp(-3., 3.), actions[0], atol=2e-6, rtol=0.)
            # 独立调用推理接口，复算预测的所有动作，避免只对齐第一拍。
            actor.control.state = torch.cat((frames[:, 6::25], start['trim']), 1)
            max_diff = 0.
            for i in range(23):
                obs = learner.terms.frame(motions[i], start['params'], start['command'], actions[i]).clamp(-100, 100)
                frames = torch.cat((frames[:, 25:], obs), 1)
                pred = actor.act(obs, frames)
                max_diff = max(max_diff, float((pred - actions[i+1]).abs().max()))
            assert max_diff < 2e-5, max_diff
        assert torch.isfinite(targets).all() and torch.stack(actions).abs().max() <= 3
        gradient = learner.backward('actor', loss, False)
        assert 0. < gradient < float('inf')
        check_restored(learner, saved)
        return dict(num_envs=env.num_envs, actor=count, world=saved['world_updates'], transitions=transitions,
                    actor_gradient=gradient, action_max_error=max_diff, partial_reset=True,
                    weights_and_adam_equal=True, height_retention=float(torch.sigmoid(
                        torch.tensor((.186-MIN_HEIGHT)/learner.terms.soft_height, dtype=torch.float64))**24))
    finally:
        env.close()


@torch.no_grad()
def check_physics(actor, env, fixed, restore, name):
    restore()
    actor.control.reset()
    env.enable_support(True)
    cmd = fixed.clone()
    if name == 'rest_to_drive':
        cmd[:, 2] = .186
        cmd[:, 0] = 0.
        cmd[:, 1] = 0.
    obs = update_evaluation_commands(env, cmd, env.obs)
    env.history.view(env.num_envs, 5, 25)[:, :, 6:9] = obs[:, None, 6:9]
    ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    touch = ended.clone()
    last = torch.zeros_like(cmd[:, 0])
    rate = env.height_start_cfg['acceleration_m_s2']
    ramp = math.ceil(.5 / (rate * env.dt))
    rows = []
    for tick in range(400):
        if name == 'rest_to_drive' and tick == 150:
            cmd[:, 0] = torch.where(torch.arange(env.num_envs, device=env.device) % 2 == 0, .5, -.5)
            cmd[:, 1] = fixed[:, 1]
            obs = update_evaluation_commands(env, cmd, obs)
        u = actor.act(obs, env.history).masked_fill(ended[:, None], 0.)
        ref = actor.control.state[:, 4] / 2.
        assert abs(ref - last).max() <= rate * env.dt + 1.e-6
        last = ref
        if tick >= ramp + (150 if name == 'rest_to_drive' else 0):
            assert torch.allclose(cmd[:, 0], ref, atol=1.e-6, rtol=0.)
        obs, _, _, done, _, _ = env.step(u, auto_reset=False, resample=False)
        assert torch.equal(env.commands, cmd) and torch.equal(u, env.action.raw_action)
        touch |= ~ended & env.grounded
        ended |= done
        rows.append(torch.stack((env.height, height_from_hips(obs), env.gravity[:, 0].asin().rad2deg(),
                                 env.env.sim.data.qvel[:, :2].norm(dim=1)), 1))
    values = torch.stack(rows)
    assert torch.isfinite(values).all() and not env.env.sim.wp_data.overflow.numpy().any()
    errors = (values[200:, :, 0] - cmd[:, 2]).abs()
    stable = values[300:]
    low = cmd[:, 2] < .2
    report = dict(n=env.num_envs, completed=int((~ended).sum()), ground=int(touch.sum()),
                  failures=torch.where(ended)[0].tolist(), peak_pitch_deg=float(values[:, :, 2].abs().max()),
                  mean_abs_height_mm=1000.*float(errors.mean()), peak_abs_height_mm=1000.*float(errors.max()),
                  height_within_30mm=int(((errors.amax(0) <= .03) & ~ended).sum()),
                  low_request_mm=1000.*float(cmd[low, 2].mean()), low_actual_mm=1000.*float(stable[:, low, 0].mean()),
                  estimate_mae_mm=1000.*float((stable[:, :, 1]-stable[:, :, 0]).abs().mean()))
    print(name, report, flush=True)
    assert not ended.any() and not touch.any(), report
    assert report['mean_abs_height_mm'] < 10. and report['height_within_30mm'] == env.num_envs
    assert report['estimate_mae_mm'] < 5. and report['peak_pitch_deg'] < 10.
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error('Requires assertions and a new output file')
    torch.set_num_threads(1)
    torch.manual_seed(71)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert saved['contract'] == CLEAN_CONTRACT and saved['actor_updates'] == 3500 and saved['world_updates'] == 17200
    report = dict(device=torch.cuda.get_device_name(), adam_updates=0,
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('Preflight only')):
        report['replay'] = check_replay(args.checkpoint, saved, 'cuda:0')
        torch.cuda.empty_cache()
        torch.manual_seed(173)
        env = Adapter(None, 512, 173, 'cuda:0', 'clean', low_cmd=True)
        try:
            learner = Stage2(env, None, privileged_critic=True, grad_value_clip=.1, height_start=True)
            learner.actor.load_state_dict(saved['actor'])
            fixed, restore = env.commands.clone(), snapshot(env)
            for name in ('immediate', 'rest_to_drive'):
                report[name] = check_physics(learner.actor, env, fixed, restore, name)
            assert all(torch.equal(t.cpu(), saved['actor'][k]) for k,t in learner.actor.state_dict().items())
            report.update(passed=True, height_start_cfg=env.height_start_cfg)
        finally:
            env.close()
    with args.output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print('HEIGHT_START_OK', flush=True)


if __name__ == '__main__':
    main()
