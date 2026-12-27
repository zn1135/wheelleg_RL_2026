"""GPU receipts for the shared old-car training plant and isolated replay modes."""
import argparse
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
import json

import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.direct_can import DirectFeedback, TIMING, VERSION
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import jump_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import load_jump_policy
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale
from scripts.agent.fudan_ppo_walk.check_hip_spring_dr import actual_spring, check_direct_gyro, check_spring_range

OLD_TASKS=('fudan_ppo_walk','fudan_ppo_step','fudan_ppo_jump')
REFERENCE_JUMP=Path('logs/mjlab/fudan_ppo_jump/20261119_preload4200_to5200_4096_01/model_final.pt')
COUNT=16
STEPS=50


def bounds(x):
    return [float(x.min()),float(x.max())]


def check_direct(env, zero):
    action=env.action
    d=env.disturbance_config
    state=action.disturbances
    assert d.direct_can==VERSION and isinstance(state,DirectFeedback)
    assert d.action_delay_ms==d.sensor_delay_ms==(5.,5.) and action.delay_legs
    assert state.action_steps.eq(5).all() and state.sensor_steps.eq(5).all()
    assert action.hip_torque_response_enabled
    for field,x in (('hip_torque_delay_ms',action.hip_torque_delays_ms),
                    ('hip_torque_tau_ms',action.hip_torque_time_constants_ms)):
        if zero or field=='hip_torque_delay_ms':
            torch.testing.assert_close(x,x.new_tensor(TIMING[field]*2).expand_as(x))
    if zero:
        assert not action.direct_scale and state.ages.eq(state.nominal).all()


def mass_receipt(env,trained,other_robot):
    sim,robot=env.env.sim,env.robot
    ids=robot.indexing.body_ids
    i=robot.body_names.index('base_link')
    base=int(ids[i])
    default=sim.get_default_field('body_mass')[ids]
    nominal=default.sum()
    actual=sim.model.body_mass[:,ids]
    actual_inertia=sim.model.body_inertia[:,base]
    default_inertia=sim.get_default_field('body_inertia')[base]
    ratio=actual[:,i]/default[i]
    torch.testing.assert_close(actual_inertia, default_inertia*ratio[:,None],rtol=3e-6,atol=1e-8)
    if trained:
        base_before_scale=env.env._fudan_parameters['base_mass']
        total_before_scale=nominal+base_before_scale-default[i]
        assert ((total_before_scale>=nominal+2.2-1e-5)&(total_before_scale<=nominal+5.2+1e-5)).all()
    else:
        total_before_scale=actual.sum(-1)
        torch.testing.assert_close(actual,default.expand_as(actual),rtol=0.,atol=1e-6)
    if not other_robot:
        assert abs(float(nominal)-13.3946)<1e-4
    return dict(nominal_total_kg=float(nominal),nominal_base_kg=float(default[i]),
                world_total_before_mass_scale_kg=bounds(total_before_scale),
                actual_world_total_mass_kg=bounds(actual.sum(-1)),actual_base_mass_kg=bounds(actual[:,i]),
                base_inertia_mass_ratio=bounds(ratio),base_inertia_per_axis_kg_m2=[bounds(a) for a in actual_inertia.T])


@torch.inference_mode()
def check(task,mode):
    other_robot=task=='2027_wheelleg_walk'
    cfg,ppo=task_registry.get_cfgs(task,play=other_robot)
    default_wheel_model=cfg.sim.wheel_model
    if other_robot:
        # The isolated 2027 profile accepts its own direct torque plant only.
        cfg.sim.wheel_model='mechanical'
    if mode=='zero':
        configure_dr_scale(cfg,0.)
    if mode=='legacy':
        # Asking for the new training plant on a legacy wheel recipe still keeps its mass and hips nominal.
        cfg=jump_config(legacy_plant=True,real_plant_training=True)
    if mode=='legacy_handoff_play':
        cfg=jump_config(play=True,real_handoff=True,legacy_plant=True,real_plant_training=True)
    play=mode in ('play','legacy_handoff_play')
    trained=mode=='train'
    env,_=task_registry.make_env(task,env_cfg=cfg,play=play,num_envs=COUNT,seed=30001,device='cuda:0')
    try:
        action,sim=env.action,env.env.sim
        mass=mass_receipt(env,trained,other_robot)
        hips=action._motor_v_adr[action._leg_action_ids]
        hip=sim.model.dof_frictionloss[:,hips]
        if trained:
            assert ((hip>=.2)&(hip<=1.8)).all()
            assert torch.linalg.matrix_rank(hip-hip.mean(0))==4
            check_direct(env,False)
        elif not other_robot:
            assert hip.eq(0.).all()
        if other_robot:
            reference=import_module('ct_mjlab.envs.2027_wheelleg.model').load_spec().compile()
            limit=float(reference.actuator('left_gas_spring_motor').ctrlrange[1])
            assert abs(mass['nominal_total_kg']-reference.body_mass.sum())<1e-5
        else:
            limit=250. if trained else 150.
        check_spring_range(env,limit)
        if mode=='zero':
            check_direct(env,True)
        if mode=='play' and not other_robot:
            assert env.disturbance_config.action_delay_ms==(5.,15.)
        if other_robot:
            assert cfg.domain_rand.added_mass_range==[-1.5,3.]
            assert cfg.domain_rand.delay_ms_range==[6.,14.] and cfg.domain_rand.sensor_delay_ms_range==[2.,2.]
            assert not hasattr(cfg.domain_rand,'scale_base_inertia_for_added_mass')
        check_direct_gyro(env)
        if trained:
            expected_symmetry={'fudan_ppo_walk':1.,'fudan_ppo_step':0.,'fudan_ppo_jump':1.}
            assert ppo.algorithm.symmetry_loss_coef==expected_symmetry[task]
        if task=='fudan_ppo_walk':
            weights=env.cfg.rewards.scales
            assert weights['action_rate']==weights['action_smooth']==(-.01 if play else -.03)
        elif task=='fudan_ppo_step':
            assert env.cfg.rewards.scales['action_rate']==env.cfg.rewards.scales['action_smooth']==-.01
        elif task=='fudan_ppo_jump':
            assert env.cfg.rewards.scales['action_rate']==-.04
        env.reset()
        generator=torch.Generator(device=env.device).manual_seed(72)
        for _ in range(STEPS):
            a=torch.rand(COUNT,6,device=env.device,generator=generator)*.2-.1
            obs,critic,reward,_,_,history=env.step(a)
            assert all(t.isfinite().all() for t in (obs,critic,reward,history,sim.data.qpos,sim.data.qvel))
            assert not sim.wp_data.overflow.numpy().any()
            bias=action._spring_force_bias
            if trained:
                assert ((bias>=90.)&(bias<=155.)).all()
                assert ((bias-action._spring_force_common_bias).abs()<=10.).all()
                assert ((bias[:,0]-bias[:,1]).abs()<=20.).all()
            else:
                assert bias.eq(0.).all()
        if trained:
            mid=actual_spring(env,-.02,0.)
            torch.testing.assert_close(mid,50.+bias,atol=2e-5,rtol=0.)
            assert actual_spring(env,-.11,-2.).eq(250.).all()
        return dict(**mass,hip_friction_nm=bounds(hip),spring_bias_n=bounds(bias),
                    maximum_spring_lr_difference_n=float((bias[:,0]-bias[:,1]).abs().max()),
                    spring_force_limit_n=limit,spring_damping_ns_m=bounds(action.spring_damping),
                    actuator_action_delay_ms=list(env.disturbance_config.action_delay_ms),
                    observation_delay_ms=(action.disturbances.ages.tolist() if env.disturbance_config.direct_can
                                          else list(env.disturbance_config.sensor_delay_ms)),
                    default_wheel_model=default_wheel_model,checked_wheel_model=env.cfg.sim.wheel_model,
                    policy_steps=STEPS,num_envs=COUNT,gyro_x_direct=True,capacity_overflows=0,optimizer_updates=0,
                    symmetry_loss_coef=ppo.algorithm.symmetry_loss_coef)
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    cases={}
    with patch('torch.optim.Adam.step',side_effect=AssertionError('GPU checks cannot update Adam')):
        for task in OLD_TASKS:
            cases[task]={}
            for mode in ('train','play','zero'):
                cases[task][mode]=check(task,mode)
                print(task,mode,'passed',flush=True)
        for mode in ('legacy','legacy_handoff_play'):
            cases['fudan_ppo_jump'][mode]=check('fudan_ppo_jump',mode)
            print('fudan_ppo_jump',mode,'passed',flush=True)
        cases['2027_wheelleg_walk']={'play':check('2027_wheelleg_walk','play')}
        print('2027_wheelleg_walk play passed',flush=True)
        old_policy,saved=load_jump_policy(REFERENCE_JUMP)
        assert saved['config'].get('symmetry_loss_coef',0.)==0.
        assert all(torch.isfinite(v).all() for v in old_policy.state_dict().values())
    result=dict(passed=True,backend='MuJoCo Warp CUDA',optimizer_updates=0,cases=cases,
                legacy_jump_checkpoint_loads=True,legacy_jump_checkpoint=str(REFERENCE_JUMP))
    (args.output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
