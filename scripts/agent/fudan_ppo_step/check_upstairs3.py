"""上台阶3专用预检。检查物理、指令、课程、奖励、整轮反传，不提交优化器更新。"""
import argparse
from copy import deepcopy
import gc
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import (
    FudanStepCfg, PLANE3000, PLANE3000_SHA, TASK, UPSTAIRS3, UPSTAIRS3_STRAIGHT, UPSTAIRS3_SINGLE50, SINGLE50_RECIPES, UPSTAIRS3_STOP50, recipe_record,
)
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner, sha
from .check import source_fingerprint
from .remote_training import same_state, write


STEP500_SHA = 'dc5789a3f12039a5c7abe09b775949472744e534f35a908d8449ea7733dd2f41'


STEP700_SHA = 'a5ffbc364fa3b4598c9412dae1dc694e31f88fab606452713bcbed11f1ecb121'


STEP1400_SHA = 'cbf4894f78936d73e8f6e6d882c0c5abfa8fe69d1cc68791a19ef8a1dd62be66'


def prepare_straight(source, output, cfg):
    saved = torch.load(source, map_location='cpu', weights_only=False)
    assert saved['task'] == TASK and not saved['partial_update']
    assert saved['num_envs'] == 4096 and saved['transfer']['sha256'] == PLANE3000_SHA
    assert saved['primary_updates'] == saved['encoder_updates'] == saved['iterations']*20
    assert saved['transitions'] == saved['iterations']*4096*48
    from ct_mjlab.envs.chuanliantui.direct_can import source_config
    target = recipe_record(source_config(cfg, saved))
    single = cfg.step.version == UPSTAIRS3_SINGLE50
    stop = cfg.step.version == UPSTAIRS3_STOP50
    required_sha = STEP1400_SHA if stop else (STEP700_SHA if single else STEP500_SHA)
    if saved['training_recipe'] == target:
        assert saved['recipe_migration']['source_sha256'] == required_sha
        return source
    assert sha(source) == required_sha and saved['iterations'] == (1400 if stop else 700 if single else 500)
    expected = deepcopy(saved['training_recipe'])
    previous = UPSTAIRS3_SINGLE50 if stop else UPSTAIRS3_STRAIGHT if single else UPSTAIRS3
    assert expected == recipe_record(source_config(FudanStepCfg(previous, real_plant_training=True), saved))
    changes = {}
    if stop:
        expected['step'].update(version=UPSTAIRS3_STOP50, landing_clearance_m=.15, landing_s=.1,
                                contact_threshold_N=1.)
    elif single:
        # 单一平台不再有 10 档难度和 20 种地形，全部映射到唯一的 (0,0)。
        expected['commands'].update(velocity_initial=1.2, velocity_max=1.2, yaw_range=[0.,0.],
                                    height_range=[.33,.33], parking_heights=[.33])
        expected['step'] = target['step']
        changes.update(terrain_levels=torch.zeros_like(saved['terrain_levels']),
                       terrain_types=torch.zeros_like(saved['terrain_types']), speed_limit=1.2)
    else:
        expected['step'].update(version=UPSTAIRS3_STRAIGHT, up_forward_speed=[1.5,2.3], up_yaw_rate=0.)
    assert expected == target
    migration = dict(source=str(source), source_sha256=required_sha, before_recipe=saved['training_recipe'],
                     after_recipe=target, physical_episodes_reinitialized=True, learning_state_reset=False)
    path = output/('resume1400_stop.pt' if stop else 'resume700_single50.pt' if single else 'resume500_straight.pt')
    torch.save(dict(saved, training_recipe=target, recipe_migration=migration, **changes), path)
    restored = torch.load(path,map_location='cpu',weights_only=False)
    for key,value in changes.items():
        assert same_state(value, restored[key])
    unchanged = sorted(saved.keys()-{'training_recipe','recipe_migration'}-changes.keys())
    for key in unchanged:
        assert same_state(saved[key],restored[key]), key
    write(output/'migration.json',dict(migration,derived_sha256=sha(path),unchanged=unchanged))
    return path


def check_single50(env):
    t = env.terrain
    assert t.terrain_origins.shape == (1,1,3)
    assert not t.terrain_types.any() and not t.terrain_levels.any()
    ids = torch.arange(env.num_envs, device=env.device)
    env.reset_idx(ids)
    assert torch.allclose(env.position[:,:2],t.env_origins[:,:2])
    assert torch.allclose(env.robot.data.root_link_quat_w[:,1:], torch.zeros_like(env.position),atol=1e-6)
    # 核对真实编译几何，而非仅核对配置里的高度。
    model = env.env.sim.mj_model
    terrain = model.body('terrain').id
    raised = [g for g in range(model.ngeom) if model.geom_bodyid[g] == terrain
              and model.geom_pos[g,2]+model.geom_size[g,2] > 1e-5]
    assert len(raised) == 1
    geom = raised[0]
    center, half = model.geom_pos[geom], model.geom_size[geom]
    edge = center[0]-half[0]
    assert abs(center[2]+half[2]-.05)<1e-6 and abs(center[2]-half[2])<1e-6
    assert abs(float(t.env_origins[0,0])+1.2-edge)<1e-5
    assert abs(float(env.edge_x[0])-edge)<1e-5 and 2*half[0] >= 24.
    assert not env.terrain_samples.any()
    samples=[]
    for _ in range(128):
        env.resample(ids)
        samples.append(env.commands.clone())
    samples=torch.cat(samples)
    lo,hi=samples.amin(0),samples.amax(0)
    assert 1. <= lo[0] < 1.005 and 1.195 < hi[0] <= 1.2
    assert samples[:,1].eq(0.).all() and samples[:,2].eq(.33).all()
    assert not env.command_mode.any() and not env.cfg.step.curriculum
    return dict(single_rise_m=float(center[2]+half[2]),approach_m=float(edge-t.env_origins[0,0].item()),
                samples=len(samples),aligned_reset=True,command_min=lo.tolist(),command_max=hi.tolist())


def check_course(env):
    if env.cfg.step.version in SINGLE50_RECIPES:
        return check_single50(env)
    t = env.terrain
    assert t.terrain_origins.shape == (10, 20, 3) and t.terrain_levels.max() <= 5
    assert torch.equal(t.terrain_types, torch.arange(20, device=env.device))
    rises = t.env_origins.new_tensor([.05, .065, .085, .1, .12, .14, .155, .175, .19, .21])
    assert torch.allclose(t.terrain_origins[:, :10, 2], -4*rises[:, None])
    assert torch.allclose(t.terrain_origins[:, 10:, 2], 4*rises[:, None])
    ids = torch.arange(20, device=env.device)
    checks = {}
    if env.cfg.step.version == UPSTAIRS3_STRAIGHT:
        env.reset_idx(ids)
        orientation = env.robot.data.root_link_quat_w
        assert torch.allclose(orientation[:,1:],torch.zeros_like(orientation[:,1:]),atol=1e-6)
        assert (orientation[:,0].abs() > .99999).all()
        checks['aligned_reset'] = True
    commands = []
    for _ in range(128):
        env.resample(ids)
        commands.append(env.commands.clone())
    commands = torch.cat(commands)
    if env.cfg.step.version == UPSTAIRS3_STRAIGHT:
        up = (t.terrain_types < 10).repeat(128)
        straight = commands[up]
        assert straight[:,1].eq(0.).all() and straight[:,0].min() >= 1.5 and straight[:,0].max() <= 2.3
        assert straight[:,0].min() < 1.51 and straight[:,0].max() > 2.29
        assert straight[:,2].min() < .231 and straight[:,2].max() > .329
        checks.update(up_min=straight.amin(0).tolist(), up_max=straight.amax(0).tolist(), up_samples=len(straight))
        commands = commands[~up]
    lo, hi = commands.amin(0), commands.amax(0)
    for actual, expected in ((lo, [-2.3,-2.,.23]), (hi, [2.3,2.,.33])):
        assert torch.allclose(actual, actual.new_tensor(expected), atol=.015)
    assert not env.command_mode.any() and env.cfg.commands.resampling_steps*env.dt == 5.
    # 分别覆盖升级、降级、保持、封顶回抽和最低级保护。
    t.terrain_levels[:5] = ids.new_tensor([4,4,4,9,0])
    env._set_origins(ids)
    env.position[:5, :2] = t.env_origins[:5, :2]
    env.position[[0,3], 0] += 4.01
    env.sums[:5, 0] = 0.
    env.sums[2, 0] = 13.
    env.episode_steps[:5] = 100
    env.reset_idx(ids[:5])
    assert t.terrain_levels[:3].tolist() == [5,3,4]
    assert 0 <= t.terrain_levels[3] < 10 and t.terrain_levels[4] == 0
    return dict(command_min=lo.tolist(), command_max=hi.tolist(), heights=rises.tolist(), **checks)


def probe(cfg, n, output, deadline, resume=None):
    torch.manual_seed(1)
    env, _ = task_registry.make_env(TASK, env_cfg=cfg, num_envs=n)
    runner = None
    try:
        runner, _ = task_registry.make_alg_runner(env, TASK, log_dir=output/f'probe{n}')
        saved = torch.load(resume or PLANE3000, map_location='cpu', weights_only=False)
        if resume and n == 4096:
            runner.load(resume)
            assert same_state(saved['torch_rng'],torch.get_rng_state())
            assert same_state(saved['cuda_rng'],torch.cuda.get_rng_state_all())
            assert same_state(saved['optimizer_state_dict'],runner.alg.optimizer.state_dict())
            assert same_state(saved['encoder_optimizer_state_dict'],runner.alg.extra_optimizer.state_dict())
            assert runner.iteration == saved['iterations']
        elif resume:
            runner.policy.load_state_dict(saved['model_state_dict'],strict=True)
        else:
            transfer = runner.initialize_from_ppo(PLANE3000)
            assert transfer['source_iterations'] == 3000
        counts = runner.primary_updates, runner.encoder_updates
        assert runner.flat_teacher is None
        assert same_state(saved['model_state_dict'],runner.policy.state_dict())
        assert len(cfg.rewards.scales) == 16
        extra = (510 if resume else 200) if n == 20 else 0
        with torch.inference_mode():
            obs, critic, history = runner.initialize_rollout()
            checks = check_course(env) if n == 20 else {}
            if resume and n == 4096:
                assert same_state(saved['terrain_types'],env.terrain.terrain_types)
                assert same_state(saved['terrain_levels'],env.terrain.terrain_levels)
                checks.update(full_resume=True, iterations=runner.iteration, reset_preserved_levels=True)
            if n == 20:
                obs, critic, history = env.reset()
            single = cfg.step.version in SINGLE50_RECIPES
            stop = cfg.step.version == UPSTAIRS3_STOP50
            if stop:
                observed = torch.zeros_like(env.crossed)
                previously_stopped = env.crossed.clone()
                expected_ticks = torch.zeros_like(env.landing_ticks)
                assert not env.crossed.any() and env.dt == .01
            up = env.terrain.terrain_types < (1 if single else cfg.step.columns//2)
            if single:
                assert up.all() and env.speed_limit == 1.2 and not hasattr(cfg, 'evaluation_plant')
                assert not env.terrain.terrain_levels.any() and not env.terrain.terrain_types.any()
                checks.update(fixed_worlds=int(up.sum()),speed_limit=env.speed_limit)
            start = time.monotonic()
            for tick in range(extra+runner.num_steps_per_env):
                if time.time() > deadline:
                    raise TimeoutError('Upstairs3 precheck exceeded deadline')
                if tick < extra:
                    actions, _ = runner.policy.act_inference(obs,history)
                else:
                    actions = runner.alg.act(obs,history,critic)
                obs,critic,reward,done,info,history = env.step(actions)
                assert (obs.shape,critic.shape,history.shape) == ((n,25),(n,141),(n,125))
                assert all(torch.isfinite(x).all() for x in (obs,critic,reward,history))
                if resume:
                    assert env.commands[up,1].eq(0.).all()
                    lo,hi = cfg.step.up_forward_speed
                    if stop:
                        # 用实测的两侧接触重新计时，验证不抢跑、不漏发、不被 5 秒重采样覆盖。
                        sensor = env.env.scene['step_wheels'].data
                        support = ((sensor.found.reshape(n,2,4) > 0)
                            & (sensor.force.reshape(n,2,4,3).norm(dim=3) > 1.)
                            & (sensor.normal.reshape(n,2,4,3)[:,:,:,2].abs() > .7)
                            & ((sensor.pos.reshape(n,2,4,3)[:,:,:,2]-.05).abs() <= .015))
                        wheel = env.env.sim.data.xpos[:,env.wheel_ids,0]
                        ready = ((wheel > env.edge_x[:,None]+.15).all(1) & support.any(2).all(1))
                        expected_ticks = torch.where(ready & ~done,expected_ticks+1,0)
                        assert torch.equal(env.landing_ticks,expected_ticks)
                        assert torch.equal(env.commands[:,0]==0.,env.crossed)
                        assert ((env.commands[:,0] >= lo) & (env.commands[:,0] <= hi) | env.crossed).all()
                        assert torch.equal(env.crossed,(previously_stopped | (expected_ticks >= 10)) & ~done)
                        observed |= env.crossed
                        previously_stopped = env.crossed.clone()
                        assert torch.equal(obs,history[:,-25:])
                    else:
                        assert env.commands[up,0].min() >= lo and env.commands[up,0].max() <= hi
                    if single:
                        assert env.commands[:,2].eq(.33).all()
                        assert not env.terrain.terrain_levels.any() and not env.terrain.terrain_types.any()
                        assert ((env.terrain_samples == 0.) | (env.terrain_samples == .05)).all()
                    assert torch.allclose(obs[:,6:9], env.commands * obs.new_tensor(cfg.normalization.command))
                terms = info['terms']
                assert set(terms) == set(cfg.rewards.scales)
                if tick == 0:
                    err = (env.height-env.commands[:,2]).square()
                    good = ~done
                    assert good.any()
                    for name, target in (
                        ('base_height', 1.5*torch.exp(-1000*err)),
                        ('base_height_enhance', torch.exp(-100*err)-1),
                        ('tracking_lin_vel', 1.5*torch.exp(-4*(env.linear[:,0]-env.commands[:,0]).square())),
                        ('orientation', -10*env.gravity[:,:2].square().sum(1))):
                        assert torch.allclose(terms[name][good],target[good].clamp(-1,1)*env.dt,atol=1e-6)
                if tick >= extra:
                    runner.alg.process_env_step(reward,done,info,obs)
                if tick in (0, 9, 99, 199):
                    print(n, tick+1, time.monotonic()-start, flush=True)
            if stop and n == 20:
                assert observed.any()
                checks.update(stop_worlds=int(observed.sum()),continuous_ticks=10)
                ids = torch.arange(n,device=env.device)
                env.reset_idx(ids)
                assert not env.crossed.any() and (env.commands[:,0] >= 1.).all()
                # 第九拍失载后重新累计，检查第十拍锁存及下回合解除。
                ready = torch.ones_like(env.crossed)
                for _ in range(9):
                    env._advance_stop(ready)
                assert not env.crossed.any()
                env._advance_stop(~ready)
                for _ in range(9):
                    env._advance_stop(ready)
                assert not env.crossed.any()
                env._advance_stop(ready)
                env.resample(ids)
                assert env.crossed.all() and env.commands[:,0].eq(0.).all()
                env.reset_idx(ids[:1])
                assert not env.crossed[0] and env.crossed[1:].all() and env.commands[0,0] >= 1.
            runner.alg.compute_returns(torch.cat((critic,runner.policy.encode(history)),-1))
        calls = dict(primary_updates=0,encoder_updates=0)

        def intercept(self, optimizer, counter):
            grads = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads)
            calls[counter] += 1

        with patch.object(FudanRunner,'optimizer_step',intercept):
            assert np.isfinite(runner.alg.update()).all()
        assert calls == dict(primary_updates=20,encoder_updates=20)
        assert (runner.primary_updates,runner.encoder_updates) == counts
        assert same_state(saved['model_state_dict'],runner.policy.state_dict())
        report = dict(num_envs=n, physics_steps=(extra+runner.num_steps_per_env)*cfg.control.decimation,
                      optimizer_updates=0, backward=calls, checks=checks, passed=True,
                      device=torch.cuda.get_device_name(), free_bytes=torch.cuda.mem_get_info()[0],
                      elapsed_s=time.monotonic()-start)
        write(output/f'probe{n}.json',report)
        print(report,flush=True)
        return report
    finally:
        if runner:
            runner.writer.close()
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=int,required=True)
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--stop50-from',type=Path,help='Migrate fixed Step 1400 or resume stop training')
    start.add_argument('--single50-from',type=Path,help='Migrate straight Step 700 or resume a fixed 50 mm run')
    start.add_argument('--straight-from',type=Path,help='Migrate the verified Step 500 or resume straight upstairs')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    source = args.stop50_from or args.single50_from or args.straight_from
    if not source:
        assert sha(PLANE3000) == PLANE3000_SHA
    torch.set_num_threads(1)
    version = UPSTAIRS3_SINGLE50 if args.single50_from else (UPSTAIRS3_STRAIGHT if args.straight_from else UPSTAIRS3)
    if args.stop50_from:
        version = UPSTAIRS3_STOP50
    cfg = FudanStepCfg(version,real_plant_training=True)
    configure_dr_scale(cfg,1.)
    fingerprint = source_fingerprint()
    resume = prepare_straight(source,args.output,cfg) if source else None
    report = probe(cfg,20,args.output,args.deadline,resume)
    gc.collect()
    torch.cuda.empty_cache()
    cap = probe(cfg,4096,args.output,args.deadline,resume)
    assert fingerprint == source_fingerprint()
    report.update(kind='step_gpu_precheck',recipe=recipe_record(cfg),source_fingerprint=fingerprint,
                  initialization_sha256=PLANE3000_SHA, capacity_envs=cap['num_envs'], capacity_passed=cap['passed'])
    if resume:
        report.update(resume_sha256=sha(resume), restoration=cap['checks'])
    write(args.output/'report.json', report)


if __name__ == '__main__':
    main()
