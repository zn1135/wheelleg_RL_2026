"""冻结 clean 策略，在相同 GPU 物理状态下对照模型和实际动作响应。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ct_mjlab.supermimic.motion import invariant_features47
from ct_mjlab.supermimic_walk6000.stage2 import Adapter, evaluation_actor
from ct_mjlab.supermimic_walk6000.world_model import WorldModel
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def command_test(actor, env):
    # 只换命令，保留初态、动作历史和关节测量。分别测试第一帧和指令保持五帧。
    result = {}
    for name, slot in [('vx', 6), ('yaw', 7)]:
        for count in (1, 5):
            wheels = []
            for sign in (-1, 1):
                history = env.frames.clone().view(-1, 5, 25)
                history[:, -count:, 6:8] = 0.
                history[:, -count:, slot] = sign * .5 * env.cfg.normalization.command[slot - 6]
                wheels.append(actor.act(history[:, -1], history.flatten(1))[:, [2, 5]])
            result[f'{name}_{count}'] = torch.stack(wheels)
    return result


def step(env, action):
    env.obs, _, _, done, _, env.frames = env.step(action, auto_reset=False, resample=False)
    env.action_history = torch.cat((action, env.action_history[:, :12]), -1)
    return done


def signals(motion):
    features = invariant_features47(motion)
    return torch.stack((features[:, 7], motion[:, 28], motion[:, 29],
                        motion[:, 31], motion[:, 36], motion[:, 2]), -1)


def probe(env, actor, world):
    reference = []
    restore = snapshot(env)
    start = env.motion(), env.params(), env.action_history.clone(), env.episode_steps[:, None].float()
    assert (start[1][:, 65] == 10.).all() and (env.action.hip_torque_delays_ms[:, 0] < 10.).all()
    assert env.action._motor_v_adr[[0, 2, 5]].tolist() == [6, 8, 13]
    result = dict(motion=start[0], params=start[1], history=start[2], age=start[3],
                  commands=env.commands.clone(), **command_test(actor, env))
    # 两个轮轴在 XML 中反向。前进时左正右负，原地转向时两轴同号。
    directions = dict(forward=[0, 0, 1, 0, 0, -1], turn=[0, 0, -1, 0, 0, -1],
                      left=[0, 0, 1, 0, 0, 0], front_hip=[1, 0, 0, 0, 0, 0])
    variants = [('base', None), ('repeat', None)]
    for key, vector in directions.items():
        for sign in (-1, 1):
            variants.append((key + ('_plus' if sign > 0 else '_minus'),
                             env.frames.new_tensor(vector) * (.5 * sign)))
    variants.append(('wheel_cap', None))
    for label, delta in variants:
        restore()
        actual = env.motion(), env.params(), env.action_history, env.episode_steps[:, None].float()
        assert all(torch.equal(a, b) for a, b in zip(start, actual))
        predicted, params, history, age = start
        real_rows, pred_rows, done_rows, controls = [], [], [], []
        for tick in range(24):
            if label == 'base':
                reference.append(actor.act(env.obs, env.frames))
            # 只在第一拍改变动作，后续固定。另测 24 拍等效轮速限幅。
            action = reference[tick].clone()
            if delta is not None and tick == 0:
                action += delta
            if label == 'wheel_cap':
                action[:, [2, 5]] = action[:, [2, 5]].clamp(-15., 15.)
            done_rows.append(step(env, action))
            real_rows.append(signals(env.motion()))
            controls.append(env.action.wheel_motor.last_shaft_torque.clone())
            predicted = world(predicted, params, action, history, age + tick)
            pred_rows.append(signals(predicted))
            history = torch.cat((action, history[:, :12]), -1)
        result[label] = torch.stack((torch.stack(real_rows), torch.stack(pred_rows)))
        result[label + '_done'] = torch.stack(done_rows)
        result[label + '_torque'] = torch.stack(controls)
        assert not env.env.sim.wp_data.overflow.numpy().any()
    restore()
    result['actions'] = torch.stack(reference)
    assert all(torch.isfinite(v).all() for v in result.values())
    return {key: value.cpu().numpy() for key, value in result.items()}


def report(data):
    out = {}
    for key in ('vx_1', 'vx_5', 'yaw_1', 'yaw_5'):
        minus, plus = data[key]
        out[key] = dict(median_abs_raw_change=np.median(abs(plus - minus), 0).tolist(),
                        median_abs_effective_change=np.median(abs(plus.clip(-15, 15) - minus.clip(-15, 15)), 0).tolist())
    for key, channel in [('forward', 0), ('turn', 1), ('front_hip', 2), ('left', 3), ('wheel_cap', 3)]:
        a, b = ('base', 'wheel_cap') if key == 'wheel_cap' else (key + '_plus', key + '_minus')
        ok = ~np.logical_or.reduce([data[n + '_done'] for n in (a, b, 'base', 'repeat')]).any(0)
        out[key] = {}
        for h in (1, 3, 8, 12, 24):
            real, pred = (data[a] - data[b])[:, h - 1, ok, channel]
            noise = abs(data['base'][0, h - 1, ok, channel] - data['repeat'][0, h - 1, ok, channel])
            # 真实响应要高于同动作重复的数值散布。近零样本不计入方向准确率。
            eligible = abs(real) > np.maximum(1e-5, 5 * noise)
            out[key][str(h)] = dict(n=len(real), eligible=int(eligible.sum()),
                matching=int(((real * pred > 0) & eligible & (abs(pred) > 1e-5)).sum()),
                real_abs_median=float(np.median(abs(real))), predicted_abs_median=float(np.median(abs(pred))),
                repeat_abs_median=float(np.median(noise)), real_median=float(np.median(real)),
                predicted_median=float(np.median(pred)))
    return out


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(173)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert saved['args']['clean_baseline']
    low = saved['args'].get('clean_low_cmd', False)
    env = Adapter(None, 512, 173, 'cuda:0', 'clean', **({'low_cmd': True} if low else {}))
    try:
        actor = evaluation_actor(args.checkpoint, 'cuda:0')
        world = WorldModel(causal=True).to('cuda:0').eval().requires_grad_(False)
        assert world.contract == saved['world_contract'] and list(env.layout.items()) == list(saved['layout'].items())
        world.load_state_dict(saved['world'])
        result = dict(backend='mujoco_warp_gpu', updates=0, seed=173, clean_low_cmd=low,
                      signals=['vx', 'yaw', 'lf0_speed', 'lfwheel_speed', 'rfwheel_speed', 'height'],
                      checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
        for tick in (0, 300):
            if tick:
                for _ in range(tick):
                    if step(env, actor.act(env.obs, env.frames)).any():
                        raise RuntimeError('Episode terminated before the paired test')
            data = probe(env, actor, world)
            np.savez_compressed(args.output / f'tick_{tick}.npz', **data)
            result[str(tick)] = report(data)
            print(tick, result[str(tick)]['front_hip']['1'], result[str(tick)]['forward']['8'], flush=True)
        (args.output / 'response.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    finally:
        env.close()


if __name__ == '__main__':
    main()
