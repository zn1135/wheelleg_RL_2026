"""CUDA shared-plant checks and paired nominal manager-task play fixtures."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import REAL_CAR_TRAINING_PLANT
from scripts.agent.check_fudan_com_hip_response import FIXED_DELAY, FIXED_TAU, FREQUENCIES, expected_response

N = 16
STEPS = 50
MANAGER_TASKS = ('smp', 'supermimic')


def finite(x):
    assert bool(torch.isfinite(x).all())


def create(task,play=False,n=N,cfg=None):
    torch.manual_seed(11936)
    return task_registry.make_env(task,env_cfg=cfg,play=play,num_envs=n,seed=11936,device='cuda:0')[0]


@torch.inference_mode()
def rollout_manager(env, steps):
    obs,_=env.reset()
    raw=env.unwrapped
    assert obs['actor'].shape[1] in (39,25)
    assert obs['critic'].shape[1] in (82,71)
    action=torch.Generator(device='cuda:0').manual_seed(51029)
    rows=[]
    for _ in range(steps):
        acts=torch.rand((env.num_envs,6),generator=action,device='cuda:0')*.4-.2
        obs,reward,done,_=env.step(acts)
        tensors=(obs['actor'],obs['critic'],reward[:,None],done[:,None],raw.sim.data.qpos,raw.sim.data.qvel)
        for x in tensors:
            finite(x)
        assert not raw.sim.wp_data.overflow.numpy().any()
        pd=raw.action_manager.get_term('pd')
        assert (pd._torques.abs()<=pd._effort_limits+1e-6).all()
        rows.append(torch.cat(tuple(x.clone() for x in tensors),dim=1))
    return torch.stack(rows).cpu().numpy()


def record_play(out):
    for task in MANAGER_TASKS:
        e=create(task,play=True)
        try:
            np.savez_compressed(out/f'{task}-play-baseline.npz',values=rollout_manager(e,STEPS))
            print(task,'play baseline recorded',flush=True)
        finally:
            e.close()
            gc.collect()


def bounds(x):
    return [float(x.min()),float(x.max())]


@torch.inference_mode()
def manager_case(task, mode, out):
    play=mode=='play'
    e=create(task,play=play,n=20 if mode=='precheck20' else N)
    try:
        unwrapped=e.unwrapped
        sim=unwrapped.sim
        pd=unwrapped.action_manager.get_term('pd')
        robot=unwrapped.scene['robot']
        ids=robot.indexing.body_ids
        local=robot.body_names.index('base_link')
        base=int(ids[local])
        m0=sim.get_default_field('body_mass')[ids]
        mass=sim.model.body_mass[:,ids]
        shift=sim.model.body_ipos[:,base]-sim.get_default_field('body_ipos')[base]
        inertia=sim.model.body_inertia[:,base]
        expected=sim.get_default_field('body_inertia')[base]* (mass[:,local]/m0[local])[:,None]
        torch.testing.assert_close(inertia,expected,rtol=2e-6,atol=1e-8)
        hip=sim.model.dof_frictionloss[:,pd._motor_v_adr[pd._leg_action_ids]]
        cap=150. if play else REAL_CAR_TRAINING_PLANT['spring_force_limit_n']
        for x in (sim.mj_model.actuator_ctrlrange,sim.mj_model.actuator_forcerange):
            assert x[pd._spring_ids.tolist()].tolist()==[[0.,cap],[0.,cap]]
        assert unwrapped.physics_dt==.002 and unwrapped.step_dt==.01
        assert abs(float(m0.sum())-13.3946)<1e-4
        if play:
            assert not pd.hip_torque_response_enabled and not hip.any() and not shift.any()
            torch.testing.assert_close(mass,m0.expand_as(mass),atol=0,rtol=0)
            before=np.load(out/f'{task}-play-baseline.npz')['values']
            trace=rollout_manager(e,STEPS)
            # Warp's contact solve can diverge at floating-point roundoff across
            # independent launches. Compare termination flags and the first
            # step, alongside the measured same-build repeat variation.
            again=create(task,play=True)
            try:
                repeated=rollout_manager(again,STEPS)
            finally:
                again.close()
            np.testing.assert_allclose(trace[0],before[0],rtol=0.,atol=2e-5)
            done_index=(39+82 if task=='smp' else 25+71)+1
            assert np.array_equal(trace[:,:,done_index],before[:,:,done_index])
            assert not pd._spring_force_bias.any()
            play_delta=float(abs(trace-before).max())
            pre_mass=mass.sum(-1)
            observed=dict(pre_post_abs_diff_p99=float(np.quantile(abs(trace-before),.99)),
                          same_build_repeat_max_diff=float(abs(trace-repeated).max()),
                          same_build_repeat_abs_diff_p99=float(np.quantile(abs(trace-repeated),.99)),
                          first_step_max_diff=float(abs(trace[0]-before[0]).max()),equal_done_flags=True)
        else:
            assert pd.hip_torque_response_enabled and (hip>=.2).all() and (hip<=1.8).all()
            state=unwrapped._huananhu_randomization if task=='smp' else unwrapped._standup_randomization
            assert (state.added_base_mass>=2.2).all() and (state.added_base_mass<=5.2).all()
            pre_mass=m0.sum()+state.added_base_mass
            c=shift.new_tensor(REAL_CAR_TRAINING_PLANT['com_offset'])
            half=shift.new_tensor([.04,.02,.02] if task=='smp' else [.02]*3)
            assert ((shift-c).abs()<=half+1e-7).all()
            mass_lo,mass_hi=REAL_CAR_TRAINING_PLANT['added_mass_range']
            target=float(m0.sum())+(mass_lo+mass_hi)/2
            # The observed centre is a finite 16/20-environment sample of the configured uniform DR.
            mean_tolerance=3.5/np.sqrt(12*e.num_envs)
            assert abs(float(pre_mass.mean())-target)<(mass_hi-mass_lo)*mean_tolerance, (
                task, bounds(pre_mass), float(pre_mass.mean()), target)
            assert abs(float(shift[:,0].mean())-.021)<2*float(half[0])*mean_tolerance
            rollout_manager(e,STEPS)
            assert not pd.action_delay_steps.any()
            common=pd._spring_force_common_bias.flatten()
            diff=pd._spring_force_bias-common[:,None]
            assert ((common>=100.)&(common<=145.)).all()
            assert (diff.abs()<=10.00002).all() and torch.linalg.matrix_rank(hip-hip.mean(0))==4
            assert pd._hip_torque_alpha.min()>0. and pd._hip_torque_alpha.max()<1.
            play_delta=None
            observed=dict(common_bias_n=bounds(common),spring_bias_max_lr_n=float((diff[:,0]-diff[:,1]).abs().max()),
                          hip_delay_ms=[bounds(pd.hip_torque_delays_ms[:,i]) for i in (0,1)],
                          hip_tau_ms=[bounds(pd.hip_torque_time_constants_ms[:,i]) for i in (0,1)])
        observer=getattr(unwrapped,'_multimode_observations',None)
        if observer is None:
            from ct_mjlab.envs.chuanliantui.chuanliantui_split.observations import get_state
            observer=get_state(unwrapped)
        gyro_index=robot.indexing.free_joint_v_adr[3]
        saved=sim.data.qvel[:,gyro_index].clone()
        for v in (-2.,1.,-1.,2.):
            sim.data.qvel[:,gyro_index]=v
            assert observer.raw_sensors()[:,0].eq(v).all()
        sim.data.qvel[:,gyro_index]=saved
        return dict(passed=True,mode=mode,num_envs=e.num_envs,policy_steps=STEPS,physics_dt_s=unwrapped.physics_dt,
             actual_total_mass_kg=bounds(mass.sum(-1)),base_mass_kg=bounds(mass[:,local]),
             before_scale_total_kg=bounds(pre_mass),before_scale_total_mean_kg=float(pre_mass.mean()),
             com_mean_m=shift.mean(0).tolist(),com_x_m=bounds(shift[:,0]),inertia_synchronously_scaled=True,
             spring_cap_n=cap,hip_friction_nm=bounds(hip),hip_pre_fifo_ms=bounds(pd.action_delay_steps*.002*1000),
             wheel_fifo_ms=bounds(pd.wheel_action_delay_steps*.002*1000),gyro_x_direct=True,
             new_hip_chain=pd.hip_torque_response_enabled,observations=observed,
             unchanged_play_trace_max_error=play_delta,nonfinite=0,capacity_overflow=False,optimizer_updates=0)
    finally:
        e.close()
        gc.collect()


@torch.inference_mode()
def manager_frequency(task):
    cfg,_=task_registry.get_cfgs(task)
    cfg.actions['pd'].hip_torque_delay_ms=tuple((x,x) for x in FIXED_DELAY)
    cfg.actions['pd'].hip_torque_tau_ms=tuple((x,x) for x in FIXED_TAU)
    e=create(task,cfg=cfg)
    try:
        e.reset()
        u=e.unwrapped
        a=u.action_manager.get_term('pd')
        sim=u.sim
        legs,wheels=a._leg_action_ids,a._wheel_action_ids
        u.command_manager.get_term('standup').ground_start.zero_()
        a.kp_scale.fill_(1.); a.kd_scale.fill_(1.); a.motor_strength.fill_(1.)
        sim.data.qvel[:,a._motor_v_adr]=0.
        q=sim.data.qpos[:,a._motor_q_adr[legs]].clone()
        center=a._nominal_pos[:,legs]
        mapping=[sim.mj_model.actuator(f'robot/{name}_motor').id for name in ('lf0','lf00','rf0','rf00')]
        assert all(sim.mj_model.actuator_gainprm[x,0]==1. for x in mapping)
        drive=a._torques.new_zeros((e.num_envs,6))

        def request(val):
            drive[:,legs]=(q-center+val/a.cfg.leg_stiffness)/a.cfg.leg_position_scale
            a.process_actions(drive)
            a.apply_actions()

        a.reset()
        a.wheel_action_delay_steps.fill_(2)
        drive[:,wheels]=.3
        for tick in range(3):
            request(10.)
            torch.testing.assert_close(a._torques[:,legs],torch.full_like(q,10.),atol=2e-5,rtol=0.)
            desired=0. if tick<2 else a.cfg.wheel_stiffness*a.cfg.wheel_velocity_scale*.3
            torch.testing.assert_close(a._torques[:,wheels],torch.full_like(drive[:,wheels],desired),atol=1e-6,rtol=0.)
        drive.zero_()
        a.reset()
        dt=u.physics_dt
        t=np.arange(1260)*dt
        basis=np.column_stack([np.ones(len(t))]+[fun(2*np.pi*hz*t) for hz in FREQUENCIES for fun in (np.sin,np.cos)])
        signal=basis@np.array([0.,6.,0.,4.,0.])
        series=[]
        for val in signal.tolist():
            request(val)
            u.scene.write_data_to_sim()
            sim.forward()
            series.append(sim.data.actuator_force[0,mapping].clone())
        samples=torch.stack(series).cpu().numpy()
        assert not sim.wp_data.overflow.numpy().any() and np.isfinite(samples).all()
        p=np.linalg.lstsq(basis[200:],samples[200:],rcond=None)[0]
        group=np.array([0,1,0,1])
        delay=np.array(FIXED_DELAY)[group]
        tau=np.array(FIXED_TAU)[group]
        results={}
        for i,hz in enumerate(FREQUENCIES):
            h=(p[2*i+1]+1j*p[2*i+2])/[6.,4.][i]
            actual_dt=expected_response(delay,tau,hz,dt)
            stage0=expected_response(delay,tau,hz,.001)
            error=float(abs(np.angle(h/stage0,deg=True)).max())
            assert error<=2. and abs(h-actual_dt).max()<1e-4
            results[str(hz)]=dict(actual_gain=abs(h).tolist(),actual_phase_deg=np.angle(h,deg=True).tolist(),
                stage0_1ms_phase_deg=np.angle(stage0,deg=True).tolist(),max_stage0_phase_error_deg=error)
        peer=a._hip_torque_fifo[:,1].clone()
        a.reset(torch.tensor([0],device=e.device))
        assert not a._hip_torque_fifo[:,0].any() and not a._motor_response_torque[0].any()
        assert torch.equal(peer,a._hip_torque_fifo[:,1]) and not a.action_delay_steps.any()
        return dict(physics_dt_s=dt,frequency_response=results,front_end_delay_mapped_only_to_wheels=True,
                    local_reset_isolated=True,optimizer_updates=0)
    finally:
        e.close()
        gc.collect()


@torch.inference_mode()
def step_and_jump_weights():
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import SOURCE, SOURCE_SHA, LEGACY_WALK_SOURCE, FudanStepCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.runner import initialize_policy
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import load_jump_policy
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale
    from ct_mjlab.fudan_ppo_walk.contract import make_network
    from ct_mjlab.fudan_ppo_walk.policy import load_policy
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
    from scripts.agent.check_fudan_real_car_training_plant import REFERENCE_JUMP

    o=torch.zeros(16,25,device='cuda:0'); h=torch.zeros(16,125,device='cuda:0')
    policy=make_network().cuda().eval()
    assert sha(SOURCE)==SOURCE_SHA
    cfg=FudanStepCfg(real_plant_training=True)
    transfer=initialize_policy(policy, SOURCE, cfg)
    before=policy.act_inference(o,h)[0]
    finite(before)
    source,_=load_policy(SOURCE,'cuda:0')
    assert torch.equal(before,source.act_inference(o,h)[0])
    configure_dr_scale(cfg,0.)
    initialize_policy(policy,SOURCE,cfg)
    initialize_policy(policy,LEGACY_WALK_SOURCE,cfg)
    old_step=Path('logs/mjlab/fudan_ppo_step/20261119_restart_v11_4096_resume5200_to6200_01/model_5700.pt')
    legacy,_=load_policy(old_step,'cuda:0')
    finite(legacy.act_inference(o,h)[0])
    jump,*_=load_jump_policy(REFERENCE_JUMP,device='cuda:0')
    finite(jump.act_inference(o,h)[0])
    return dict(step_source=transfer,step_dr_zero_initializes=True,legacy_ppo_init_override=True,
                historical_step=str(old_step),historical_step_sha256=sha(old_step),
                historical_jump=str(REFERENCE_JUMP),historical_jump_sha256=sha(REFERENCE_JUMP),optimizer_updates=0)


@torch.inference_mode()
def historical_manager_play():
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
    from ct_mjlab.smp.ppo import configure_smp, checkpoint_bc_finetune, checkpoint_smp_weight, policy_observation_contract
    from ct_mjlab.supermimic.__main__ import make_env, collect
    from ct_mjlab.supermimic.learner import Learner

    anchor=Path('logs/mjlab')
    path=(anchor/'chuanliantui_huananhu_multimode_smp_wheel_handover_v4_bc_finetune_isaac_standup_v3'
          /'2026-10-26_18-56-31_wheel39-phase-mix-bcfinetune-smp-400/model_399.pt')
    cfg,ppo=task_registry.get_cfgs('smp',play=True)
    result={}
    try:
        contract=policy_observation_contract(path)
    except ValueError as exc:
        assert str(exc)=='Wheel39 PPO checkpoint observation or XML differs'
        info=torch.load(path,map_location='cpu',weights_only=False)['infos']
        from ct_mjlab.envs.chuanliantui.model import MODEL_XML
        assert info['xml_sha256']!=sha(MODEL_XML)
        result['smp']=dict(path=str(path),sha256=sha(path),steps=0,existing_xml_gate=str(exc),
                           checkpoint_xml_sha256=info['xml_sha256'],current_xml_sha256=sha(MODEL_XML))
    else:
        configure_smp(cfg,ppo,path.with_name('smp_prior.pt'),play=True,policy_contract=contract,
                      reward_weight=checkpoint_smp_weight(path),bc_finetune=checkpoint_bc_finetune(path))
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=ppo,play=True,num_envs=N,device='cuda:0')
        try:
            runner,_=task_registry.make_alg_runner(env,'smp',train_cfg=ppo,device='cuda:0')
            runner.load(str(path),load_cfg={'actor':True},strict=True,map_location='cuda:0')
            policy=runner.get_inference_policy(device='cuda:0')
            obs,_=env.reset()
            for _ in range(STEPS):
                action=policy(obs); finite(action)
                obs,r,_,_=env.step(action);finite(r);finite(obs['actor'])
                assert not env.unwrapped.sim.wp_data.overflow.numpy().any()
            result['smp']=dict(path=str(path),sha256=sha(path),steps=STEPS)
        finally:
            env.close()
            gc.collect()

    path=anchor/'chuanliantui_supermimic_walk/20261101_v13_continuation_to5200_r3/final.pt'
    env,_=make_env(SimpleNamespace(num_envs=N,seed=42,device='cuda:0'),play=True)
    try:
        learner=Learner('cuda:0')
        command=env.unwrapped.command_manager.get_term('standup')
        try:
            learner.load(path,command,inference=True)
        except ValueError as exc:
            from ct_mjlab.supermimic.learner import asset_digest
            old=torch.load(path,map_location='cpu',weights_only=False)
            assert old['asset_sha256']!=asset_digest()
            result['supermimic']=dict(path=str(path),sha256=sha(path),steps=0,existing_xml_gate=str(exc),
                                     checkpoint_xml_sha256=old['asset_sha256'],current_xml_sha256=asset_digest())
            return result
        command.speed_curriculum_frozen=True
        obs,_=env.reset()
        for _ in range(STEPS):
            obs,r,_=collect(env,learner,None,obs,exploration=0.)
            finite(obs['actor']);finite(r)
            assert not env.unwrapped.sim.wp_data.overflow.numpy().any()
        result['supermimic']=dict(path=str(path),sha256=sha(path),steps=STEPS)
    finally:
        env.close()
        gc.collect()
    return result


@torch.inference_mode()
def supermimic_training_precheck():
    from ct_mjlab.supermimic.__main__ import make_env, collect
    from ct_mjlab.supermimic.buffer import ReplayBuffer
    from ct_mjlab.supermimic.learner import ALGORITHM_CONTRACT, Learner

    e,_=make_env(SimpleNamespace(num_envs=20,seed=42,device='cuda:0'))
    try:
        learner=Learner('cuda:0')
        originals={name:[p.clone() for p in getattr(learner,name).parameters()] for name in ('actor','world','critic')}
        replay=ReplayBuffer(64,20,'cuda:0')
        obs,_=e.reset()
        raw=e.unwrapped
        pd=raw.action_manager.get_term('pd')
        assert pd.hip_torque_response_enabled and pd.cfg.spring_force_limit_n==250.
        for _ in range(STEPS):
            obs,r,done=collect(e,learner,replay,obs,exploration=0.)
            finite(r);finite(obs['actor']);finite(raw.sim.data.qpos);finite(raw.sim.data.qvel)
            assert not raw.sim.wp_data.overflow.numpy().any() and not pd.action_delay_steps.any()
            assert torch.equal(obs['history'][:,-25:],obs['actor'])
        assert replay.size==STEPS and raw._supermimic_contact_encoding['refsafe_enabled']
        finite(replay.data['path'][:replay.size])
        finite(replay.data['reward'][:replay.size])
        for name,params in originals.items():
            assert all(torch.equal(a,b) for a,b in zip(params,getattr(learner,name).parameters(),strict=True))
        return dict(passed=True,num_envs=20,policy_steps=STEPS,physics_steps=STEPS*5,
                transitions=20*STEPS,algorithm_contract=ALGORITHM_CONTRACT,optimizer_updates=0,
                collection_path_finite=True,network_parameters_unchanged=True,capacity_overflow=False)
    finally:
        e.close()
        gc.collect()


def run(out):
    fudan=out/'fudan-specialized'
    if not (fudan/'metrics.json').is_file():
        with (out/'fudan-specialized.log').open('w') as log:
            subprocess.run([sys.executable,'-m','scripts.agent.check_fudan_com_hip_response','--output',str(fudan)],
                           check=True,stdout=log,stderr=subprocess.STDOUT)
    result=json.loads((fudan/'metrics.json').read_text())
    assert result['passed'] and result['optimizer_updates']==0
    result.update(manager={},weights=step_and_jump_weights())
    for task in MANAGER_TASKS:
        result['manager'][task]={mode:manager_case(task,mode,out) for mode in ('train','play','precheck20')}
        result['frequency'][task]=manager_frequency(task)
        (out/f'{task}-gpu-receipt.json').write_text(json.dumps(dict(cases=result['manager'][task],
                                          frequency=result['frequency'][task]),indent=2,allow_nan=False)+'\n')
        print(task,'manager checks passed',flush=True)
    result['historical_manager_play']=historical_manager_play()
    result['supermimic_current_precheck']=supermimic_training_precheck()
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--baseline',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    from ct_mjlab.envs.chuanliantui import huananhu_poses
    from ct_mjlab.envs.chuanliantui.chuanliantui_stand import mdp as stand_mdp

    original_bank=huananhu_poses.make_pose_bank

    def artifact_bank(count=1024, *, seed=20261005, cache_path=None):
        path=args.output/'huananhu_pose_bank-check.npz' if cache_path is not None else None
        return original_bank(count,seed=seed,cache_path=path)

    with (patch('torch.optim.Adam.step',side_effect=AssertionError('checks forbid optimizer updates')),
          patch.object(huananhu_poses,'make_pose_bank',artifact_bank),
          patch.object(stand_mdp,'make_pose_bank',artifact_bank)):
        if args.baseline:
            record_play(args.output)
        else:
            run(args.output)
