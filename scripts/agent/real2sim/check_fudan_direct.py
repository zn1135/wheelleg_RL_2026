"""零学习检查老车五项直连输入、控制拍、延迟分布和旧时序兼容性。"""
import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.direct_can import (
    TASKS, CORE, TIMING, VERSION, NOISE, TAU, DirectFeedback, checkpoint_uses_direct, legacy)
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import SENSOR_SLOTS, from_task_config, from_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    configure_dr_scale, timing_record, section_dict, dr_record)
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import record as wheels
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import FudanStepCfg, SYSID_FULL, UPSTAIRS3_STOP50
from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT, make_network
from ct_mjlab.playback.plant import verified_assets, verify_plant
from ct_mjlab.playback.walking import fixed_config


def record(cfg):
    return dict(reset_contract=RESET_CONTRACT,control_timing=timing_record(cfg),control=section_dict(cfg.control),
                physical_wheel_model=wheels(cfg.sim.wheel_model),wheel_response=response_record(cfg),
                disturbances=from_task_config(cfg).record(),dr=dr_record(cfg))


def check_scale(task):
    for scale in (0., .5, 1.):
        cfg,_=task_registry.get_cfgs(task)
        configure_dr_scale(cfg,scale)
        d=cfg.domain_rand
        assert d.direct_can==VERSION and d.delay_ms_range==d.sensor_delay_ms_range==[5.,5.]
        assert cfg.normalization.noise_scales==[v*scale for v in NOISE]
        assert d.hip_torque_delay_ms==[[v]*2 for v in TIMING['hip_torque_delay_ms']]
        for i,center in enumerate(TIMING['hip_torque_tau_ms']):
            assert d.hip_torque_tau_ms[i]==[center+scale*(x-center) for x in TAU[i]]
        saved=record(cfg)
        assert checkpoint_uses_direct(saved) and from_record(saved['disturbances'])==from_task_config(cfg)
        original=record(legacy(cfg))
        assert not checkpoint_uses_direct(original)
        for saved_cfg,override,expected in ((saved,False,True),(original,False,False),(original,True,True)):
            active,_=task_registry.get_cfgs(task,play=True)
            assets=verified_assets(task)
            fixed_config(active,saved_cfg,assets,direct_can=override)
            assert ('direct_can' in assets)==expected
        saved['disturbances']['direct_can']='invalid'
        try:
            checkpoint_uses_direct(saved)
        except ValueError:
            pass
        else:
            raise AssertionError('Wrong timing version accepted')


def validate(task,cfg,count,steps,fixed):
    ppo=task_registry.get_cfgs(task)[1]
    if fixed:
        saved=record(cfg)
        cfg,_=task_registry.get_cfgs(task,play=True)
        assets=verified_assets(task)
        fixed_config(cfg,saved,assets)
    env,_=task_registry.make_env(task,env_cfg=cfg,train_cfg=ppo,play=fixed,num_envs=count,device='cuda:0',seed=71)
    try:
        obs,critic,history=env.reset()
        a=env.action
        state=a.disturbances
        assert isinstance(state,DirectFeedback) and a.delay_legs and a.hip_torque_response_enabled
        assert state.action_steps.eq(5).all() and a._pd_tick==0
        assert (env.env.physics_dt,a.cfg.pd_decimation,env.dt)==(.001,5,.01)
        assert obs.shape==(count,25) and critic.shape==(count,141) and history.shape==(count,125)
        assert env.cfg.normalization.command==[3. if task=='fudan_ppo_jump' else 2.,.25,5.]
        assert a._effort_limits[a._leg_action_ids].eq(40.).all() and a._effort_limits[a._wheel_action_ids].eq(3.9).all()
        torch.testing.assert_close(a.hip_torque_delays_ms,a._torques.new_tensor([1.36,1.48]*2).expand(count,-1))
        if fixed:
            installed=verify_plant(env,assets)
            assert abs(installed['mass_kg']-17.1)<1e-4 and installed['sensor_delay_ms']==TIMING['feedback_ms']
            assert not a.direct_scale and not any(env.cfg.normalization.noise_scales)
        else:
            assert a.direct_scale==1. and env.cfg.normalization.noise_scales==NOISE
            assert torch.equal(a.hip_torque_time_constants_ms[:,:2],a.hip_torque_time_constants_ms[:,2:])
            for k,(lo,hi) in enumerate(TAU):
                x=a.hip_torque_time_constants_ms[:,k]
                assert x.min()>=lo and x.max()<=hi and x.std()>0
        # 取六路执行目标。Up 保留前馈，观测仍使用策略动作。
        env.reset_idx(torch.arange(count,device=env.device))
        frames=[];delayed=[];tau=a.hip_torque_time_constants_ms.clone()
        apply=a.apply_actions;sample=state.sample
        def apply_hook():
            apply()
            delayed.append(a._control_actions.clone())
        def sample_hook(value):
            frames.append(value.clone())
            sample(value)
        request=torch.tensor([[.1,-.1,.2,.1,-.1,.2]],device=env.device).repeat(count,1)
        with patch.object(a,'apply_actions',apply_hook),patch.object(state,'sample',sample_hook):
            obs,critic,reward,_,_,history=env.step(request,auto_reset=False,resample=False)
        assert len(delayed)==len(frames)==10 and not torch.stack(delayed[:5]).any()
        executed=request+a.feedforward if hasattr(a,'feedforward') else request
        assert torch.equal(a.raw_action,request)
        assert torch.equal(torch.stack(delayed[5:]),executed.expand(5,-1,-1))
        channels=state.ages[:,[0]*6+[1,2,3,4,1,2,5,3,4,6]]
        raw=torch.stack(frames).gather(0,(9-channels).unsqueeze(0)).squeeze(0)
        assert torch.equal(raw,state.observed())
        difference=obs[:,SENSOR_SLOTS]-raw
        if hasattr(env,'_roll_antishake'):
            difference[:,0]-=env._roll_antishake.value(env.total_steps,env.dt)*env.cfg.normalization.angular_velocity
        limits=obs.new_tensor(env.cfg.normalization.noise_scales)[list(SENSOR_SLOTS)]
        assert (difference.abs()<=limits+2e-6).all(),difference.abs().max(0).values
        if not fixed:
            assert (difference[:,limits>0].abs().amax(0)>0).all()
        stored=state.actions[:,1::2].clone()
        env.reset_idx(torch.arange(0,count,2,device=env.device))
        assert not state.actions[:,::2].any() and torch.equal(state.actions[:,1::2],stored)
        assert torch.equal(tau[1::2],a.hip_torque_time_constants_ms[1::2])
        assert torch.equal(tau[::2],a.hip_torque_time_constants_ms[::2])==fixed
        obs,critic,history=env.reset()
        network=make_network().to(env.device).eval()
        counts=torch.zeros(len(CORE),device=env.device,dtype=torch.long)
        for _ in range(steps):
            u,_=network.act_inference(obs,history)
            assert u.shape==(count,6)
            obs,critic,reward,_,_,history=env.step(u)
            assert all(torch.isfinite(x).all() for x in (obs,critic,reward,history,u))
            assert torch.equal(obs,history[:,-25:])
            matched=(state.ages[:,None]==state.table[None,:,:7]).all(-1)
            assert matched.sum()==count
            counts+=matched.sum(0)
        if fixed:
            assert counts[0]==steps*count
        else:
            assert (counts>0).sum()>=8 and (counts/counts.sum()-state.table[:,7]/36857).abs().max()<.05
        assert not env.env.sim.wp_data.overflow.numpy().any()
        return dict(task=task,action_class=type(a).__name__,fixed=fixed,worlds=count,physics_steps_per_world=steps*10,
            shape=[25,125,6],critic=141,command_scale=cfg.normalization.command,
            action_delay_ms=5,latency_histogram=counts.tolist(),channels_verified=16,reset_isolation=True,
            installed=installed if fixed else None,optimizer_updates=0)
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--frequency',required=True,type=Path)
    args=p.parse_args()
    if not __debug__ or args.output.exists():
        p.error('Run with assertions and a fresh output')
    torch.set_num_threads(1)
    assert 'Blackwell' in torch.cuda.get_device_name()
    with args.frequency.open() as f:
        assert tuple(tuple(map(int,r[1:9])) for r in csv.reader(f) if r[0]=='core')==CORE
    rows=[]
    with torch.inference_mode(),patch.object(torch.optim.Adam,'step',side_effect=AssertionError('No updates')):
        for task in TASKS:
            check_scale(task)
            for fixed in (False,True):
                print('CHECK',task,'fixed',fixed,flush=True)
                cfg,_=task_registry.get_cfgs(task)
                configure_dr_scale(cfg,1.)
                rows.append(validate(task,cfg,20,200 if not fixed else 20,fixed))
                print('PASS',task,fixed,flush=True)
        for task,cfg in (('step',FudanStepCfg(SYSID_FULL,real_plant_training=True)),
                         ('step',FudanStepCfg(UPSTAIRS3_STOP50,real_plant_training=True)),
                         ('jump',jump_config(real_handoff=True,real_plant_training=True)),
                         ('jump',jump_config(short_delay=True,real_plant_training=True))):
            configure_dr_scale(cfg,1.)
            print('VARIANT',task,getattr(getattr(cfg,'step',None),'version',None),flush=True)
            rows.append(validate('fudan_ppo_'+task,cfg,20,80,False))
            print('PASS',task,rows[-1]['action_class'],flush=True)
    with args.output.open('x') as fp:
        json.dump(dict(passed=True,device=torch.cuda.get_device_name(),rows=rows),fp,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
