"""Check WALK command sampling and real checkpoint restoration on GPU without learning."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands, drop_slope, low_height_wheel_dr, parking_fix, pitch_step3
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
from ct_mjlab.rsl_rl.runners import fudan_on_policy_runner


def check_sampling(cfg):
    n = 16384
    ids = torch.arange(n, device='cuda:0')
    env = SimpleNamespace(cfg=cfg, num_envs=n, device=ids.device, speed_limit=2.5,
                          commands=torch.zeros(n, 3, device=ids.device))
    commands.initialize(env)
    commands.reset_modes(env, ids)
    FudanEnv.resample(env, ids)
    vx, yaw = env.commands[:, 0], env.commands[:, 1]
    assert vx.abs().max() <= 2.5 and yaw.abs().max() <= 10 and yaw.abs().max() > 9.9
    assert not vx[yaw.abs() > 2].any()
    if 'reversal_env_ratio' in env.command_sampling:
        reverse = env.command_mode == 3
        before = vx[reverse].clone()
        assert before.min() == -2.5 and before.max() == 2.5
        env.command_elapsed.copy_(env.stop_command_step)
        commands.update_stops(env)
        assert torch.equal(vx[reverse], -before)
    return float(vx.abs().max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1)
    task = 'fudan_ppo_walk'
    cfg, ppo = task_registry.get_cfgs(task)
    assert cfg.commands.velocity_initial == 2. and cfg.commands.velocity_max == 2.5
    assert max(drop_slope.DROP_SPEED[1], drop_slope.SLOPE_SPEED[1]) <= cfg.commands.velocity_max
    peaks = dict(default=check_sampling(cfg))
    low_height_wheel_dr.configure(cfg, True)
    parking_fix.configure(cfg, True)
    peaks['parking'] = check_sampling(cfg)
    parking_fix.configure(cfg, False)
    pitch_step3.configure(cfg, True)
    peaks['reversal'] = check_sampling(cfg)
    env, _ = task_registry.make_env(task, env_cfg=cfg, train_cfg=ppo, num_envs=20, device='cuda:0')
    try:
        with patch.object(fudan_on_policy_runner, 'SummaryWriter'), patch.object(
                torch.optim.Adam, 'step', side_effect=AssertionError('No learning')):
            runner, _ = task_registry.make_alg_runner(env, task, train_cfg=ppo, log_dir=args.output/'resume',
                                                      resume=args.checkpoint, device='cuda:0')
            source = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
            assert runner.iteration == source['iterations']
            assert env.speed_limit == min(source['speed_limit'], cfg.commands.velocity_max)
            print(json.dumps(dict(sampled_abs_max=peaks, source=source['speed_limit'],
                                  restored=env.speed_limit, optimizer_updates=0)))
    finally:
        env.close()


if __name__ == '__main__':
    main()
