"""Bounded GPU sample-batch probe with zero optimizer updates."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import torch
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import (
    configure_demo, configure_height_range, DEMO_MODE, SHORT_STOP_MODE, update_stops, update_vx_ramp)


def check_demo_schedule(env):
    """并行核对 20 秒内每一拍的指令，包含 5 秒重采样边界和结尾停车，不推进物理。"""
    tick = torch.arange(2000, device=env.device)
    replay = SimpleNamespace(command_mode=torch.full_like(tick, DEMO_MODE),
        command_elapsed=tick, stop_command_step=torch.zeros_like(tick), cfg=env.cfg,
        command_sampling=env.command_sampling, demo_commands=env.demo_commands,
        commands=env.commands.new_zeros((len(tick),3)), device=env.device, speed_limit=env.speed_limit)
    FudanEnv.resample(replay, tick[::500])
    update_stops(replay)
    expected = torch.zeros_like(replay.commands)
    expected[:,2] = .19
    expected[160:540,0] = 2.5
    expected[720:980,1] = 3. if hasattr(env,'short_stop_speed') else 1.5
    expected[980:1300,0] = 2.5
    expected[980:1300,1] = .65
    expected[1300:1550,0] = -2.5
    assert torch.equal(expected, replay.commands)
    return len(tick)


def check_short_stop(env):
    selected = env.command_mode == SHORT_STOP_MODE
    assert selected.any() and not env.episode_steps[selected].any() and not env.command_elapsed[selected].any()
    assert not env.commands[selected,:2].any()
    speeds, ticks = env.short_stop_speed[selected], env.short_stop_ticks[selected]
    assert ((speeds.abs() >= 2.) & (speeds.abs() <= 2.5)).all()
    assert ((ticks >= 100) & (ticks <= 120)).all()
    assert (speeds == 2.5).any() and (speeds == -2.5).any()
    assert env.commands[:,1].abs().max() <= 3.
    # 穷举最短、最长和中间时长，检查 4 次起步、直接归零和跨重采样边界的停车。
    for duration, vx in ((100,2.5),(110,-2.5),(120,2.)):
        t = torch.arange(2000, device=env.device)
        cmd = env.commands.new_zeros((len(t),3))
        cmd[:,2] = .22
        replay = SimpleNamespace(command_mode=torch.full_like(t, SHORT_STOP_MODE), command_elapsed=t,
            command_sampling=env.command_sampling, commands=cmd, stop_command_step=torch.zeros_like(t),
            short_stop_ticks=torch.full_like(t,duration), short_stop_speed=cmd.new_full((len(t),),vx),
            cfg=env.cfg, speed_limit=env.speed_limit, device=env.device)
        FudanEnv.resample(replay,t[500::500])
        update_stops(replay)
        expected = torch.zeros_like(cmd)
        expected[:,2] = .22
        for start in (160,660,1160,1660):
            expected[start:start+duration,0] = vx
        assert torch.equal(expected,cmd)
    return dict(ticks_checked=6000, count=int(selected.sum()), full_speed=int((speeds.abs()==2.5).sum()),
                forward=int((speeds>0).sum()), tick_range=[int(ticks.min()),int(ticks.max())])


def check_ramped_schedule(env):
    """核对演示和急停原始目标、实际指令和四个完整周期。"""
    cfg = env.command_sampling
    replay = SimpleNamespace(command_sampling=cfg, cfg=env.cfg, dt=env.dt, device=env.device,
        speed_limit=env.speed_limit, demo_commands=env.demo_commands,
        command_mode=torch.tensor([DEMO_MODE]+[SHORT_STOP_MODE]*3, device=env.device),
        commands=env.commands.new_zeros((4,3)), target_vx=env.commands.new_zeros(4),
        vx_accel_limit=cfg['vx_accel_limit'], short_stop_speed=env.commands.new_tensor([0.,2.5,-2.5,2.]),
        short_stop_ticks=env.command_elapsed.new_tensor([0,100,110,120]),
        command_elapsed=env.command_elapsed.new_zeros(4), stop_command_step=env.command_elapsed.new_zeros(4))
    ids = torch.arange(4,device=env.device)
    FudanEnv.resample(replay,ids)
    assert not replay.target_vx.any() and not replay.commands[:,:2].any()
    targets, delivered = [], []
    for t in range(2000):
        replay.command_elapsed.fill_(t)
        if t and t%500==0:
            FudanEnv.resample(replay,ids)
        update_stops(replay)
        targets.append(replay.target_vx.clone())
        update_vx_ramp(replay)
        delivered.append(replay.commands.clone())
    target, actual = torch.stack(targets).cpu(), torch.stack(delivered).cpu()
    expected = torch.zeros_like(target)
    expected[:len(env.demo_commands),0] = env.demo_commands[:,0].cpu()
    for start in (160,660,1160,1660):
        expected[start:start+100,1] = 2.5
        expected[start:start+110,2] = -2.5
        expected[start:start+120,3] = 2.
    assert torch.equal(target,expected)
    assert actual[720:980,0,1].eq(3.).all() and not actual[:,1:,1].any()
    assert actual[:,:,2].eq(actual[0,:,2]).all()
    max_step = cfg['vx_accel_limit']*env.dt
    vx = actual[:,:,0]
    last = torch.cat((vx.new_zeros(1,4),vx[:-1]))
    delta = vx-last
    assert float(delta.abs().max()) <= max_step
    torch.testing.assert_close(delta,(target-last).clamp(-max_step,max_step),rtol=0.,atol=5e-7)
    return dict(ticks=len(actual),max_step=float(delta.abs().max()),release_vx=vx[260,1].item(),
                next_vx=vx[261,1].item(),after_630ms=vx[322,1].item())


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--num-envs',type=int,required=True)
    p.add_argument('--walk-fudan-rewards',action='store_true')
    p.add_argument('--walk-demo',action='store_true')
    p.add_argument('--walk-short-stop',action='store_true')
    p.add_argument('--walk-vx-accel-limit',type=float)
    p.add_argument('--walk-height-range',nargs=2,type=float,metavar=('MIN','MAX'))
    p.add_argument('--deadline',type=float,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();start=time.time();env=None;report=dict(passed=False,optimizer_updates=0,startup_policy_steps=0,policy_steps=0)
    try:
        if a.walk_short_stop and not a.walk_demo:
            p.error('--walk-short-stop requires --walk-demo')
        cfg=None
        if a.walk_fudan_rewards or a.walk_height_range is not None or a.walk_demo or a.walk_vx_accel_limit is not None:
            from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, configure_fudan_plane_rewards
            cfg=FudanWalkCfg(hip_spring_dr=True)
            if a.walk_vx_accel_limit is not None:
                cfg.commands.vx_accel_limit = a.walk_vx_accel_limit
            if a.walk_fudan_rewards:
                configure_fudan_plane_rewards(cfg)
            configure_height_range(cfg,a.walk_height_range)
            if a.walk_demo:
                configure_demo(cfg, short_stop=a.walk_short_stop)
            report['reward_scales']=cfg.rewards.scales
        env=FudanEnv(a.num_envs,seed=30021,cfg=cfg)
        if time.time()>=a.deadline:raise TimeoutError('Probe budget expired before startup')
        if a.walk_demo:
            from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import initialize_rollout
            initialize_rollout(env)
            demo=env.command_mode==DEMO_MODE
            assert demo.any() and not env.episode_steps[demo].any() and not env.command_elapsed[demo].any()
            assert (env.commands[demo]==env.commands.new_tensor([0.,0.,.19])).all()
            report['mode_counts']=torch.bincount(env.command_mode,minlength=5).tolist()
            report['demo_command_ticks_checked']=check_demo_schedule(env)
            if a.walk_short_stop:
                report['short_stop']=check_short_stop(env)
                if a.walk_vx_accel_limit is not None:
                    report['ramp']=check_ramped_schedule(env)
        else:
            env.reset()
        report['startup_policy_steps']=1
        if a.walk_height_range is not None:
            heights=env.commands[:,2]
            lo,hi=cfg.commands.height_range
            assert ((heights>=lo)&(heights<=hi)).all()
            parking=heights[env.command_mode!=0]
            assert torch.isin(parking,heights.new_tensor(cfg.commands.parking_heights)).all()
            report.update(sampled_height_m=[heights.min().item(),heights.max().item()],
                          sampled_parking_m=parking.unique().tolist(),command_sampling=env.command_sampling)
        for _ in range(48):
            if time.time()>=a.deadline:raise TimeoutError('Probe budget expired')
            previous = env.commands[:,0].clone()
            env.step(torch.zeros(a.num_envs,6,device=env.device));report['policy_steps']+=1
            if a.walk_vx_accel_limit is not None:
                live = env.episode_steps != 0
                assert ((env.commands[live,0]-previous[live]).abs() <= env.dt*a.walk_vx_accel_limit).all()
                assert not env.commands[~live,0].any()
        report.update(passed=True,cuda_peak_memory_bytes=torch.cuda.max_memory_allocated(),num_envs=a.num_envs,
            transitions_per_ppo_iteration=a.num_envs*48,minibatch=a.num_envs*12)
    except BaseException as exc:
        report['error']=repr(exc);raise
    finally:
        report['total_policy_steps']=report['startup_policy_steps']+report['policy_steps']
        report['physics_substeps']=env.cfg.control.decimation*report['total_policy_steps'] if env is not None else 0
        report['wall_s']=time.time()-start;a.output.write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()

if __name__=='__main__':main()
