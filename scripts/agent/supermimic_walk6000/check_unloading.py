"""用独立初态复核起步失载筛查，仅用于诊断，不改变训练终止或验收。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ct_mjlab.supermimic_walk6000.stage2 import Adapter, Collector, evaluation_actor
from scripts.agent.supermimic_walk6000.eval_clean import initial
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def first_unloaded_ms(ratio):
    # 跳过起步 500 ms。20 ms 均值连续 100 个采样点低于体重 80% 时报警。
    means = np.lib.stride_tricks.sliding_window_view(ratio[500:1000], 20, axis=0).mean(-1, dtype=np.float64)
    low = np.lib.stride_tricks.sliding_window_view(means < .8, 100, axis=0).all(-1)
    return np.where(low.any(0), low.argmax(0) + 500 + 20 + 99, -1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', nargs='+', type=Path, required=True)
    parser.add_argument('--walk6000', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(271)
    low = torch.load(args.checkpoint[0], map_location='cpu', weights_only=True)['args'].get('clean_low_cmd', False)
    env = Adapter(None, 512, 271, 'cuda:0', 'clean', **({'low_cmd': True} if low else {}))
    try:
        assert env.dt == .01 and env.env.physics_dt == .001
        env.action.record_substeps = True
        start, restore = initial(env), snapshot(env)
        report = dict(seed=271, n=512, updates=0, low_cmd=low, backend='mujoco_warp_gpu', models={})
        arrays = {k: v.cpu().numpy() for k, v in start.items()}
        for path in [*args.checkpoint, args.walk6000]:
            if path == args.walk6000:
                policy = Collector(path, 'cuda:0')
            else:
                saved = torch.load(path, map_location='cpu', weights_only=True)
                assert saved['args']['clean_baseline'] and saved['args'].get('clean_low_cmd', False) == low
                policy = evaluation_actor(path, 'cuda:0')
            restore()
            assert all(torch.equal(v, start[k]) for k, v in initial(env).items())
            obs, frames = env.obs, env.frames
            ratios, endings = [], []
            for _ in range(100):
                obs, _, _, done, _, frames = env.step(policy.act(obs, frames), auto_reset=False, resample=False)
                samples = torch.stack(env.action.substep_rows)
                ratios.append(samples[:, :, 14:16].sum(-1) / samples[:, :, 17])
                endings.append(done)
            ratio = torch.cat(ratios).cpu().numpy()
            ended = torch.stack(endings).cpu().numpy()
            assert ratio.shape == (1000, 512) and np.isfinite(ratio).all()
            assert not env.env.sim.wp_data.overflow.numpy().any()
            assert torch.equal(env.commands, start['commands'])
            # 终止后产生的数据不能参与判定，终止所在控制步也排除。
            last = np.where(ended.any(0), ended.argmax(0) * 10, 1000)
            onset = first_unloaded_ms(ratio)
            hit = (onset > 0) & (onset <= last)
            arrays[path.stem + '_ratio'] = ratio
            arrays[path.stem + '_last'] = last
            report['models'][path.name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                flagged=int(hit.sum()), terminated=int(ended.any(0).sum()),
                latest_ms=int(onset[hit].max()) if hit.any() else None)
        np.savez_compressed(args.output / 'unloading.npz', **arrays)
        text = json.dumps(report, indent=2)
        (args.output / 'unloading.json').write_text(text + '\n')
        print(text)
    finally:
        env.close()


if __name__ == '__main__':
    main()
