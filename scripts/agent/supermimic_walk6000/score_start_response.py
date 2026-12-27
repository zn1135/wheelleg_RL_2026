"""固定复位状态和后续零动作，比较各代世界模型对单拍请求的预测。全程零训练。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ct_mjlab.supermimic_walk6000 import CAUSAL_CONTRACT, LEGACY_CAUSAL_CONTRACT
from ct_mjlab.supermimic_walk6000.env_adapter import Adapter
from ct_mjlab.supermimic_walk6000.world_model import WorldModel
from scripts.agent.supermimic_walk6000.diagnose_response import signals
from scripts.agent.supermimic_walk6000.eval_world import snapshot


# (动作增量，测量通道)。左右轮正方向相反，原地转向需要同号请求。
PROBES = dict(front_hip=([1, 0, 0, 0, 0, 0], 2), left_wheel=([0, 0, 1, 0, 0, 0], 3),
              forward=([0, 0, 1, 0, 0, -1], 0), yaw=([0, 0, -1, 0, 0, -1], 1))


def requests():
    yield 'base', [0] * 6
    yield 'repeat', [0] * 6
    for name, (vector, _) in PROBES.items():
        yield name + '_plus', vector
        yield name + '_minus', [-v for v in vector]


@torch.no_grad()
def collect(path):
    torch.manual_seed(371)
    env = Adapter(None, 512, 371, 'cuda:0', 'clean', low_cmd=True)
    try:
        restore = snapshot(env)
        rows = dict(motion=env.motion(), params=env.params(), history=env.action_history.clone(),
                    age=env.episode_steps[:, None].float(), commands=env.commands.clone())
        for name, vector in requests():
            restore()
            env.enable_support()
            assert torch.equal(rows['motion'], env.motion()) and torch.equal(rows['params'], env.params())
            raw = env.obs.new_tensor(vector).expand(512, 6) * .5
            steps, ends = [], []
            for tick in range(24):
                _, _, _, done, _, _ = env.step(raw if tick == 0 else torch.zeros_like(raw),
                                               auto_reset=False, resample=False)
                steps.append(signals(env.motion()))
                ends.append(done)
            rows[name] = torch.stack(steps)
            rows[name + '_ended'] = torch.stack(ends).cumsum(0) > 0
            assert torch.isfinite(rows[name]).all() and not env.env.sim.wp_data.overflow.numpy().any()
        rows['layout'] = json.dumps(env.layout)
        np.savez_compressed(path, **{k:v.cpu().numpy() if torch.is_tensor(v) else v for k,v in rows.items()})
    finally:
        env.close()


@torch.no_grad()
def score(path, checkpoint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert saved['world_contract'] in (CAUSAL_CONTRACT, LEGACY_CAUSAL_CONTRACT)
    world = WorldModel(causal=True).to('cuda:0').eval()
    world.contract = saved['world_contract']
    world.load_state_dict(saved['world'])
    with np.load(path) as inputs:
        assert list(json.loads(str(inputs['layout'])).items()) == list(saved['layout'].items())
        rows = {k:torch.tensor(inputs[k], device='cuda:0') for k in inputs if k != 'layout'}
    predicted = {}
    for name, vector in requests():
        state, history = rows['motion'], rows['history']
        raw = state.new_tensor(vector).expand(len(state), 6) * .5
        sequence = []
        for tick in range(24):
            action = raw if tick == 0 else torch.zeros_like(raw)
            state = world(state, rows['params'], action, history, rows['age'] + tick)
            sequence.append(signals(state))
            history = torch.cat((action, history[:, :12]), -1)
        predicted[name] = torch.stack(sequence)
        assert torch.isfinite(predicted[name]).all()
    result = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  world_updates=saved['world_updates'], actor_updates=saved['actor_updates'],
                  world_contract=world.contract, initial_seed=371, learning_updates=0)
    for name, (_, channel) in PROBES.items():
        a, b = name + '_plus', name + '_minus'
        valid = ~(rows[a+'_ended'] | rows[b+'_ended'] | rows['base_ended'] | rows['repeat_ended'])
        result[name] = {}
        for tick in (1, 2, 3, 8, 12, 24):
            idx = tick - 1
            mask = valid[idx]
            real = (rows[a] - rows[b])[idx, mask, channel]
            model = (predicted[a] - predicted[b])[idx, mask, channel]
            noise = (rows['base'] - rows['repeat'])[idx, mask, channel].abs()
            eligible = real.abs() > (5 * noise).clamp_min(1.e-5)
            correct = eligible & (model.abs() > 1.e-5) & (model * real > 0)
            entry = dict(valid=len(real), eligible=int(eligible.sum()), correct=int(correct.sum()))
            if len(real):
                entry.update(physical_median=float(real.median()), predicted_median=float(model.median()),
                             repeat_abs_median=float(noise.median()), mae=float((real - model).abs().mean()))
            result[name][str(tick)] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or not __debug__:
        parser.error('Need a new output file with assertions enabled')
    torch.set_num_threads(1)
    if not args.inputs.exists():
        collect(args.inputs)
    result = score(args.inputs, args.checkpoint)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for name in PROBES:
        print(name, result[name]['1' if name == 'front_hip' else '3'])


if __name__ == '__main__':
    main()
