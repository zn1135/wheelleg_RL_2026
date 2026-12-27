"""零更新诊断。用 Walk 训练随机化测三档静止高度和双轮承重，不替代 987 例验收。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import configure_height_range
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_fudan_plane_rewards
from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from .score_v2 import load_window


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--walk-height-range', nargs=2, type=float, metavar=('MIN', 'MAX'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    policy, saved = load_policy(args.checkpoint, 'cuda:0')
    task = 'fudan_ppo_walk'
    cfg, train = task_registry.get_cfgs(task)
    configure_fudan_plane_rewards(cfg)
    configure_height_range(cfg, args.walk_height_range)
    assert saved['reward_names'] == list(cfg.rewards.scales)
    seed = 30021
    torch.manual_seed(seed)
    env, _ = task_registry.make_env(task, env_cfg=cfg, train_cfg=train, num_envs=96, seed=seed, device='cuda:0')
    try:
        assert env.reset_contract == saved['reset_contract'] and env.dt == .01 and cfg.sim.dt == .001
        heights = np.tile(cfg.commands.parking_heights, 32)
        commands = np.zeros((len(heights), 3))
        commands[:, 2] = heights
        obs, _, _ = env.reset()
        obs = update_evaluation_commands(env, commands, obs)
        env.history.copy_(obs.repeat(1, 5))
        env.action.record_substeps = True
        rows = []
        with torch.inference_mode():
            for _ in range(700):
                actions, _ = policy.act_inference(obs, env.history)
                obs, *_ = env.step(actions, auto_reset=False, resample=False)
                rows.extend(env.action.substep_rows)
                if env.env.sim.wp_data.overflow.numpy().any():
                    raise RuntimeError('GPU contact/constraint overflow')
        data = torch.stack(rows).cpu().numpy()
        assert data.shape == (7000, 96, 18) and np.isfinite(data).all()
        np.savez_compressed(args.output/'samples.npz', commands=commands, rows=data)
        # 每行是一次物理步结束时的观测，取 [2, 7) 秒。
        groups = []
        for h in np.unique(heights):
            ids = np.flatnonzero(heights == h)
            window = data[1999:6999, ids]
            loads = [load_window(dict(wheel_support=row[:, 14:16], weight=row[:, 17]),
                                 0, len(row), 'stationary', dt=cfg.sim.dt)
                     for row in window.transpose(1, 0, 2)]
            groups.append(dict(target_m=float(h), count=len(ids),
                               median_height_m=float(np.median(window[:, :, 2].mean(0))),
                               median_wheel_fraction=float(np.median((window[:, :, 14:16].sum(-1) / window[:, :, 17]).mean(0))),
                               wheel_load_passed=sum(r['passed'] for r in loads),
                               tilt_over_60=int((np.abs(data[:, ids, 12:14]).max(axis=(0, 2)) > 60.).sum())))
        report = dict(iterations=saved['iterations'], checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                      seed=seed, window_s=[2, 7], optimizer_updates=0, groups=groups)
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report))
    finally:
        env.close()


if __name__ == '__main__':
    main()
