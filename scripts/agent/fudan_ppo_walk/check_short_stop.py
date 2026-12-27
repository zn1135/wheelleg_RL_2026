"""Check the Walk short-stop sampler and matching trial commands without physics or learning."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json

import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    FudanWalkCfg, configure_fudan_plane_rewards)
from ct_mjlab.playback.cli import select_cases
from ct_mjlab.playback.viewer import trial_limits
from ct_mjlab.playback.walking import Walk, WALK
from .probe import check_demo_schedule, check_ramped_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--restored', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    load = lambda p: torch.load(p, map_location='cpu', weights_only=False)
    old, new = load(args.source), load(args.restored)
    torch.set_num_threads(1)
    torch.manual_seed(30021)
    cfg = FudanWalkCfg(hip_spring_dr=True)
    configure_fudan_plane_rewards(cfg)
    commands.configure_height_range(cfg, [.19,.22])
    limit = new['command_sampling'].get('vx_accel_limit')
    commands.configure_demo(cfg, short_stop=limit is not None)
    assert commands.command_config(cfg) == old['command_sampling']
    if limit is not None:
        cfg.commands.vx_accel_limit = limit
    commands.configure_demo(cfg, short_stop=True)
    assert commands.command_config(cfg) == new['command_sampling']
    assert old['reward_names'] == new['reward_names'] == list(cfg.rewards.scales)
    assert len(cfg.rewards.scales) == 16 and cfg.rewards.height_sigma == .001
    assert cfg.commands.yaw_range == [-3.,3.]
    assert old['command_sampling']['yaw_range'] == ([-3.,3.] if limit is not None else [-10.,10.])
    assert old['iterations'] == new['iterations'] and old['dr'] == new['dr']
    for key in ('control','control_timing','physical_wheel_model','wheel_response','disturbances'):
        assert old[key] == new[key], key
    n = 8192
    env = SimpleNamespace(num_envs=n, commands=torch.zeros((n,3)), cfg=cfg, speed_limit=2.5, device='cpu',dt=.01)
    commands.initialize(env)
    ids = torch.arange(n)
    commands.reset_modes(env,ids)
    FudanEnv.resample(env,ids)
    chosen = env.command_mode == commands.SHORT_STOP_MODE
    assert .22 < chosen.float().mean() < .28
    heights = env.commands[chosen,2].clone()
    assert torch.equal(heights.unique(), torch.tensor([.19,.205,.22]))
    assert (env.commands[chosen,:2] == 0).all()
    assert ((env.commands[:,2] >= .19) & (env.commands[:,2] <= .22)).all()
    assert 2.99 < env.commands[:,1].abs().max() <= 3.
    assert commands.get_vx(env,env.commands[:,1].abs() > 2.).eq(0.).all()
    # 用真实采样的起步方向和时长核对所有周期，包含 5 秒重采样点。
    for k in (159,160,259,260,269,270,279,280,499,500,659,660,779,780,1000,1500,1660,1780,1999):
        env.command_elapsed.fill_(k)
        if k % 500 == 0:
            FudanEnv.resample(env,ids)
        commands.update_stops(env)
        active = (k%500 >= 160) & (k%500 < 160+env.short_stop_ticks[chosen])
        assert torch.equal(commands.get_vx(env,chosen), env.short_stop_speed[chosen]*active)
        assert torch.equal(env.commands[chosen,2], heights)
        assert not env.commands[chosen,1].any()
    keep = env.commands[1:].clone()
    commands.reset_modes(env,ids[:1])
    FudanEnv.resample(env,ids[:1])
    assert torch.equal(keep, env.commands[1:])
    assert check_demo_schedule(env) == 2000
    old_spin = 3. if limit is not None else 1.5
    for path,saved,spin in ((args.source,old,old_spin),(args.restored,new,3.)):
        run = Walk(WALK,path,saved,'cpu')
        opt = SimpleNamespace(case='demo',speed=None,height=None)
        assert trial_limits(run,select_cases(run,opt)[0]) == (2.5,spin,.19)
        opt.case, opt.height = 'short_stop', .22
        case, = select_cases(run,opt)
        assert case.get('vx_accel_limit') == saved['command_sampling'].get('vx_accel_limit')
        assert trial_limits(run,case) == (2.5,spin,.22)
        assert [s['command'][0] for s in case['segments']] == [0.,2.5,0.]
        assert [s['start'] for s in case['segments']] == [0.,1.6,2.7]
        assert all(s['command'][2]==.22 for s in case['segments'])
    result = dict(passed=True, count=n, short_stops=int(chosen.sum()), reward_count=16,
                  physics_steps=0, optimizer_updates=0, old_spin=old_spin, new_spin=3.)
    if limit is not None:
        result['ramp'] = check_ramped_schedule(env)
    with args.output.open('x') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
