"""Walk parking recipe, low-height fixture and zero-update continuation checks."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands, parking_fix, posture_reward, roll_antishake
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import (
    configure_dr_scale, dr_record, timing_record, without_real_car_training_plant,
)
from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from scripts.agent.fudan_ppo_walk.check_training_budget import same_state

TASK = 'fudan_ppo_walk'
SOURCE_SHA = '81becccf64d36ae317de064e8310c3e60608c81abf402a2735d1c992d10b9269'
HEIGHTS = (.175, .186, .30)
REWARD_CASES = (.05, .15, .30)


def recipe(enabled=True, scale=1.):
    cfg, ppo = task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg, scale)
    roll_antishake.configure(cfg, True)
    parking_fix.configure(cfg, enabled)
    return cfg, ppo


def inertia_check(env):
    sim=env.env.sim
    base=sim.mj_model.body('robot/base_link').id
    quat=np.asarray(sim.mj_model.body_iquat[base])
    axis=np.zeros(9)
    mujoco.mju_quat2Mat(axis, quat)
    y_projection=float(abs(axis.reshape(3,3)[1,1]))
    assert y_projection>.999
    mass_factor=sim.model.body_mass[:,base]/sim.get_default_field('body_mass')[base]
    reference=sim.get_default_field('body_inertia')[base]*mass_factor[:,None]
    actual=sim.model.body_inertia[:,base]
    ratio=actual/reference
    sampled=env.env._fudan_parameters['base_pitch_inertia_scale']
    torch.testing.assert_close(ratio[:,1],sampled)
    torch.testing.assert_close(ratio[:,[0,2]],torch.ones_like(ratio[:,[0,2]]))
    lo,hi=parking_fix.PITCH_INERTIA_RANGE
    assert sampled.min()>=lo and sampled.max()<=hi
    triangle=(actual.sum(dim=1)-2.*actual.max(dim=1).values).min()
    assert triangle>0.
    return dict(iyy_min=float(sampled.min()),iyy_max=float(sampled.max()),sampled=sampled.cpu().tolist(),
                principal_axis1_abs_projection_on_body_y=y_projection,principal_axis0_2_max_error=float(
                    (ratio[:,[0,2]]-1.).abs().max()),minimum_inertia_triangle_margin_kg_m2=float(triangle),
                scaled_with_mass=True)


class ParkingPhysics:
    """Begin the GPU safety probe in three explicitly solved wheel-supported poses."""

    def __init__(self, env):
        from ct_mjlab.envs.chuanliantui.chuanliantui_stand.mdp import standing_pose
        self.env=env
        self.sim=env.env.sim
        local=env.robot.data.default_root_state.clone()
        local[:, :3]=env.env.scene.env_origins
        local[:, 3:7]=local.new_tensor([1.,0.,0.,0.])
        local[:, 7:]=0.
        q=env.robot.data.default_joint_pos.clone()
        self.groups=np.array_split(np.arange(env.num_envs),len(HEIGHTS))
        env.commands.zero_()
        if hasattr(env, 'target_vx'):
            env.target_vx.zero_()
        for h,group in zip(HEIGHTS,self.groups,strict=True):
            pose=standing_pose(h)
            local[group,2]+=h+.002
            q[group]=q.new_tensor([pose['joint_positions'][name] for name in env.robot.joint_names])
            env.commands[group,2]=h
        env.robot.write_root_state_to_sim(local)
        env.robot.write_joint_state_to_sim(q,torch.zeros_like(q))
        sim=self.sim
        sim.forward()
        env.env.scene.update(dt=0.)
        env.previous_position.copy_(env.robot.data.root_link_pos_w)
        env._update_state()
        model=sim.mj_model
        knees=[model.joint(f'robot/{name}') for name in ('lf1','rf1')]
        self.knee_addr=[int(j.qposadr[0]) for j in knees]
        self.limits=np.stack([j.range for j in knees])
        self.support_geom=model.geom('terrain').id
        wheel_bodies=env.wheel_ids.cpu().numpy()
        self.wheel_geoms=np.flatnonzero(np.isin(model.geom_bodyid,wheel_bodies))
        self.knee_min=np.full(env.num_envs,np.inf)
        self.contacts=np.zeros(env.num_envs,dtype=int)
        self.abnormal_contacts=np.zeros(env.num_envs,dtype=int)
        self.abnormal_pairs=Counter()
        self.worst_abnormal_distance=0.
        self.height_min=np.full(env.num_envs,np.inf)
        self.height_max=np.full(env.num_envs,-np.inf)
        self.steps=0
        self.initial_knee=self.margin()
        self.initial_height=(local[:,2]-env.env.scene.env_origins[:,2]).cpu().numpy()

    def margin(self):
        q=self.sim.data.qpos[:,self.knee_addr].cpu().numpy()
        return np.minimum(q-self.limits[:,0],self.limits[:,1]-q).min(axis=1)

    def observe(self):
        self.steps+=1
        self.knee_min=np.minimum(self.knee_min,self.margin())
        height=(self.sim.data.qpos[:,2]-self.env.env.scene.env_origins[:,2]).cpu().numpy()
        self.height_min=np.minimum(self.height_min,height)
        self.height_max=np.maximum(self.height_max,height)
        data=self.sim.wp_data
        if data.overflow.numpy().any():
            raise RuntimeError('Parking precheck GPU contact/constraint overflow')
        n=int(data.nacon.numpy()[0])
        if not n:
            return
        pair=data.contact.geom.numpy()[:n]
        world=data.contact.worldid.numpy()[:n]
        distance=data.contact.dist.numpy()[:n]
        touching=(pair>=0).all(1)&(distance<0.)
        wheel_ground=(pair==self.support_geom).any(1)&np.isin(pair,self.wheel_geoms).any(1)
        np.add.at(self.contacts,world[touching&wheel_ground],1)
        abnormal=touching&~wheel_ground
        np.add.at(self.abnormal_contacts,world[abnormal],1)
        if abnormal.any():
            self.worst_abnormal_distance=min(self.worst_abnormal_distance,float(distance[abnormal].min()))
            model=self.sim.mj_model
            for a,b in pair[abnormal]:
                self.abnormal_pairs.update([tuple(sorted((model.body(model.geom_bodyid[a]).name,
                                                         model.body(model.geom_bodyid[b]).name)))])

    def report(self, expected_steps=2000):
        rows=[]
        for h,g in zip(HEIGHTS,self.groups,strict=True):
            rows.append(dict(command_height_m=h,worlds=len(g),
                initial_root_height_m=self.initial_height[g].tolist(),
                root_height_min_max_m=[float(self.height_min[g].min()),float(self.height_max[g].max())],
                initial_knee_margin_rad=float(self.initial_knee[g].min()),
                rollout_knee_margin_rad=float(self.knee_min[g].min()),
                detected_wheel_ground_contacts=int(self.contacts[g].sum()),
                abnormal_contact_count=int(self.abnormal_contacts[g].sum())))
        passed=(self.steps==expected_steps and self.initial_knee.min()>0. and self.knee_min.min()>=0.
                and not self.abnormal_contacts.any() and self.contacts.min()>0)
        extra = dict(inertia=inertia_check(self.env)) if getattr(self.env.cfg,'walk_parking_fix',False) else {}
        return dict(passed=bool(passed),physics_steps=self.steps,heights=rows,worst_abnormal_contact_distance_m=self.worst_abnormal_distance,
                    abnormal_pairs={' / '.join(k):v for k,v in self.abnormal_pairs.items()},
                    scope='frozen checkpoint closed loop from solved parking poses', **extra)


def config_check():
    cfg,_=task_registry.get_cfgs(TASK)
    disabled=deepcopy(cfg)
    parking_fix.configure(disabled, False)
    assert dr_record(cfg)==dr_record(disabled) and vars(cfg.commands)==vars(disabled.commands)
    assert cfg.rewards.scales==disabled.rewards.scales and list(cfg.commands.height_range)==[.22,.30]
    enabled,_=recipe()
    play=without_real_car_training_plant(enabled)
    clean_play=without_real_car_training_plant(cfg)
    assert dr_record(play)==dr_record(clean_play) and vars(play.commands)==vars(clean_play.commands)
    assert play.rewards.scales==clean_play.rewards.scales
    zero=deepcopy(enabled)
    configure_dr_scale(zero,0.)
    clean_zero,_=recipe(False,0.)
    assert dr_record(zero)==dr_record(clean_zero) and vars(zero.commands)==vars(clean_zero.commands)
    assert zero.rewards.scales==clean_zero.rewards.scales
    assert roll_antishake.record(enabled)==roll_antishake.record(recipe(False)[0])
    assert timing_record(enabled)==dict(physics_dt=.001,pd_dt=.005,policy_dt=.01)
    tasks=[]
    for name in task_registry.names():
        if name!=TASK:
            other,_=task_registry.get_cfgs(name)
            assert not getattr(other,'walk_parking_fix',False)
            tasks.append(name)
    return dict(default_off=True,play_off=True,dr_zero_off=True,other_tasks=tasks,
                antishake_preserved=True,parking_recipe=parking_fix.record(enabled))


def reward_probe(env):
    # Step outputs may have been created under inference_mode during PPO collection.
    for name in ('gravity','linear','angular','velocity','acceleration'):
        setattr(env,name,getattr(env,name).clone())
    env.commands.zero_()
    env.commands[3,0]=.4
    env.commands[4,1]=.01
    a=math.radians(2.5)
    env.gravity[:]=env.gravity.new_tensor([math.sin(a),0.,-math.cos(a)])
    env.linear.zero_()
    env.linear[:3,0]=env.linear.new_tensor(REWARD_CASES)
    env.angular.zero_()
    env.angular[:,1]=.5
    env.velocity.zero_()
    env.velocity[:,parking_fix.WHEELS]=5.
    env.acceleration.zero_()
    env.previous.zero_()
    env.action.raw_action.zero_()
    env.action.raw_action[:,parking_fix.WHEELS]=.5
    total,terms=env.reward()
    p=terms['pitch']
    torch.testing.assert_close(p[:3],p[3].expand(3)*20)
    torch.testing.assert_close(p[4],p[3])
    output=[]
    differentiable=SimpleNamespace(commands=env.commands,previous=env.previous,
        linear=env.linear.clone().requires_grad_(),angular=env.angular.clone().requires_grad_(),
        velocity=env.velocity.clone().requires_grad_())
    trial_action=env.action.raw_action.clone().requires_grad_()
    unclipped=parking_fix.rewards(differentiable,trial_action)
    quantities=(differentiable.angular,differentiable.linear,differentiable.velocity,trial_action)
    derivatives={}
    for (key,value),quantity in zip(unclipped.items(),quantities,strict=True):
        weighted=value*env.cfg.rewards.scales[key]*env.dt
        derivative,=torch.autograd.grad(weighted.sum(),quantity)
        derivatives[key]=derivative.abs().amax(dim=1)
        assert (derivatives[key][:3]>0.).all() and not derivatives[key][3:5].any()
    for i,speed in enumerate(REWARD_CASES):
        row={key:float(terms[key][i]) for key in ('pitch',*parking_fix.REWARD_SCALES)}
        for key,value in unclipped.items():
            exp=float(value[i].detach())*env.cfg.rewards.scales[key]*env.dt
            assert abs(exp)<env.dt and abs(row[key]-exp)<1e-8
            assert not terms[key][3:5].any()
        assert total[i]>0.
        output.append(dict(speed_m_s=speed,full_total=float(total[i]),**row,
                           max_abs_term_derivative={k:float(v[i]) for k,v in derivatives.items()}))
    return dict(typical_rows=output,pitch_deg=2.5,pitch_rate_rad_s=.5,wheel_speed_each_rad_s=5.,
                wheel_action_change_each=.5,nonzero_pitch_reward=float(p[3]),clip_abs=env.dt,
                no_early_clipping=True,pitch_multiplier=20,positive_total=True)


def sample_commands(env):
    n=8192
    cfg=env.cfg
    stub=SimpleNamespace(cfg=cfg,num_envs=n,device=env.device,
        commands=torch.zeros(n,3,device=env.device),speed_limit=cfg.commands.velocity_initial)
    commands.initialize(stub)
    ids=torch.arange(n,device=env.device)
    commands.reset_modes(stub,ids)
    type(env).resample(stub,ids)
    regular=stub.commands[stub.command_mode==0,2]
    assert regular.min()<.1751 and regular.max()>.2999
    counts={}
    for mode in (1,2):
        vals=stub.commands[stub.command_mode==mode,2]
        match=[int(torch.isclose(vals,vals.new_tensor(h)).sum()) for h in parking_fix.PARKING_HEIGHTS]
        assert min(match)>0 and sum(match)==len(vals) and abs(len(vals)/n-.15)<.025
        counts[str(mode)]=match
    return dict(regular_height_min_max_m=[float(regular.min()),float(regular.max())],
                parking_heights_m=list(parking_fix.PARKING_HEIGHTS),counts_standstill_1_stop_2=counts,samples=n)


def resume_probe(args, report):
    import ct_mjlab.rsl_rl.runners.fudan_on_policy_runner as runner_module
    assert sha(args.resume)==SOURCE_SHA
    source=torch.load(args.resume,map_location='cpu',weights_only=False)
    assert source['iterations']==4000 and source['reset_contract']==RESET_CONTRACT
    cfg,ppo=recipe()
    env,_=task_registry.make_env(TASK,env_cfg=cfg,train_cfg=ppo,num_envs=args.num_envs,device=args.device)
    try:
        fields=dict(iterations='iteration',transitions='transitions',
                    primary_updates='primary_updates',encoder_updates='encoder_updates')
        assert parking_fix.record(cfg) and source['dr'].get('walk_parking_fix') is None
        with patch.object(runner_module,'SummaryWriter'), patch.object(torch.optim.Adam,'step',
                side_effect=AssertionError('Preflight cannot update Adam')):
            runner,_=task_registry.make_alg_runner(env,TASK,train_cfg=ppo,log_dir=args.output/'resume',
                                                   resume=args.resume,device=args.device)
            restored={
                'weights':same_state(source['model_state_dict'],runner.policy.state_dict()),
                'adam_primary':same_state(source['optimizer_state_dict'],runner.alg.optimizer.state_dict()),
                'adam_encoder':same_state(source['encoder_optimizer_state_dict'],runner.alg.extra_optimizer.state_dict()),
                'cpu_rng':same_state(source['torch_rng'],torch.get_rng_state()),
                'cuda_rng':same_state(source['cuda_rng'],torch.cuda.get_rng_state_all()),
            }
            assert all(restored.values()) and all(getattr(runner,v)==source[k] for k,v in fields.items())
            assert runner.checkpoint_metadata()['dr']==dr_record(cfg)
            assert roll_antishake.record(cfg)==source['dr']['walk_antishake_10hz']
            assert env.command_sampling==commands.command_config(cfg) and env.command_sampling!=source['command_sampling']
            assert env.posture_reward_profile==source['posture_reward']
            assert list(cfg.rewards.scales)[-4:]==list(parking_fix.REWARD_SCALES)
            path=runner.save('zero-update-metadata.pt')
            direct=torch.load(path,map_location='cpu',weights_only=False)
            assert direct['dr']['walk_parking_fix']==parking_fix.record(cfg) and direct['dr']['walk_antishake_10hz']==roll_antishake.record(cfg)
            assert direct['reward_names']==list(cfg.rewards.scales)
            path.unlink()
            report['restored']=restored
            report['checkpoint_metadata_both_flags']=True
            peak_constraints=0
            obs,critic,history=runner.initialize_rollout()
            assert (obs.shape[-1],history.shape[-1],critic.shape[-1])==(25,125,141)
            with torch.inference_mode():
                for _ in range(runner.num_steps_per_env):
                    action=runner.alg.act(obs,history,critic)
                    assert action.shape[-1]==6
                    obs,critic,reward,done,info,history=env.step(action)
                    assert all(t.isfinite().all() for t in (obs,critic,reward,history))
                    assert not env.env.sim.wp_data.overflow.numpy().any()
                    peak_constraints=max(peak_constraints,int(env.env.sim.wp_data.nefc.numpy().max()))
                    runner.alg.process_env_step(reward,done,info,obs)
                runner.alg.compute_returns(torch.cat((critic,runner.policy.encode(history)),-1))
            counts=dict(primary_updates=0,encoder_updates=0)
            def inspect_gradients(optimizer,counter):
                gradients=[p.grad for g in optimizer.param_groups for p in g['params'] if p.grad is not None]
                assert gradients and all(g.isfinite().all() for g in gradients)
                counts[counter]+=1
            runner.alg.optimizer_step=inspect_gradients
            assert all(math.isfinite(x) for x in runner.alg.update())
            for opt,field in ((runner.alg.optimizer,'optimizer_state_dict'),
                              (runner.alg.extra_optimizer,'encoder_optimizer_state_dict')):
                assert same_state(opt.state_dict()['state'],source[field]['state'])
            assert same_state(source['model_state_dict'],runner.policy.state_dict())
            assert all(getattr(runner,v)==source[k] for k,v in fields.items())
            assert counts==dict.fromkeys(counts,20)
            report.update(counters={k:source[k] for k in fields},backward=counts,prediction_shapes=[25,125,6],
                          inertia=inertia_check(env),source_sha256=SOURCE_SHA,peak_constraints=peak_constraints,
                          no_overflow=True,weights_and_adam_moments_unchanged=True,rollout_steps=runner.num_steps_per_env)
        if not args.resume_only:
            report['reward_probe']=reward_probe(env)
            report['command_samples']=sample_commands(env)
    finally:
        env.close()


def legacy_restore(args, report):
    import ct_mjlab.rsl_rl.runners.fudan_on_policy_runner as runner_module
    cfg,ppo=task_registry.get_cfgs(TASK)
    configure_dr_scale(cfg,1.)
    source=torch.load(args.resume,map_location='cpu',weights_only=False)
    env,_=task_registry.make_env(TASK,env_cfg=cfg,train_cfg=ppo,num_envs=4,device=args.device)
    try:
        with patch.object(runner_module,'SummaryWriter'), patch.object(torch.optim.Adam,'step',
                side_effect=AssertionError('Legacy restore cannot update Adam')):
            runner,_=task_registry.make_alg_runner(env,TASK,train_cfg=ppo,log_dir=args.output/'legacy',
                                                   resume=args.resume,device=args.device)
            assert list(cfg.rewards.scales)==source['reward_names']
            assert env.command_sampling==source['command_sampling'] and cfg.commands.height_range==[.22,.30]
            assert 'walk_parking_fix' not in runner.checkpoint_metadata()['dr']
            assert 'walk_antishake_10hz' not in runner.checkpoint_metadata()['dr']
            assert same_state(source['model_state_dict'],runner.policy.state_dict())
            assert runner.iteration==source['iterations']
            report['legacy_restore_without_flags']=dict(passed=True,iteration=runner.iteration,optimizer_updates=0)
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--num-envs',type=int,default=20)
    p.add_argument('--resume-only',action='store_true')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    report=dict(passed=False,num_envs=args.num_envs,optimizer_updates=0)
    try:
        report['config']=config_check()
        resume_probe(args,report)
        if not args.resume_only:
            legacy_restore(args,report)
        report['passed']=True
    except BaseException as exc:
        report['error']=repr(exc)
        raise
    finally:
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
