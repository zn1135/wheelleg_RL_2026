"""20 环境平地 GPU 预检，实际走完整 PPO 数据流，在两个 Adam 前截住更新。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
import mujoco
import numpy as np
import torch
from scipy.optimize import brentq
from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.direct_can import NOISE, TIMING, source_config
from ct_mjlab.envs.chuanliantui.model import load_model, solve_standing_joint_positions, closed_chain_residual
from ct_mjlab.envs.chuanliantui.huananhu_poses import _front_kinematics
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import (TASK, TUCK, EXTEND, ADDITIVE_PEAK_RECIPE,
    SHORT_DELAY_ADDITIVE_PEAK_RECIPE, configure_clean_contact, jump_config, recipe_record)
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import PRELOAD_5200_SHA
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from .scoring import check_scoring
from .media import render


def leg_geometry():
    model = load_model()
    data = mujoco.MjData(model)
    bounds = model.joint('lf1').range
    result = {'front_chain_range_m': [_front_kinematics(model,data,k)[0] for k in bounds]}
    for target in (TUCK, EXTEND):
        knee = brentq(lambda k: _front_kinematics(model,data,k)[0]-target, *bounds)
        _, hip = _front_kinematics(model,data,knee)
        pose = solve_standing_joint_positions(model,front_joint_targets={'left':(hip,knee),'right':(-hip,-knee)})
        for name, value in pose.items():
            joint = model.joint(name)
            assert not joint.limited or joint.range[0] <= value <= joint.range[1]
            data.qpos[joint.qposadr[0]] = value
        mujoco.mj_forward(model,data)
        residual = closed_chain_residual(model,data)
        lengths = [np.linalg.norm((data.body(side+'wheel').xpos-data.joint(side+'0').xanchor)[[0,2]])
                   for side in ('lf','rf')]
        assert residual < 1e-6 and np.allclose(lengths,target,atol=1e-6)
        result[str(target)] = dict(left_right_m=lengths, max_loop_error_m=residual)
    return result


@torch.inference_mode()
def check_real_handoff(env):
    from .handoff import REAL_HANDOFF_MS, expected_landing_mode, summarize_switch

    ids = torch.arange(env.num_envs,device=env.device)
    env.reset_idx(ids)
    a = env.action
    legacy = a.legacy_wheel_overlay
    direct = bool(env.disturbance_config.direct_can)
    shared_hip = a.hip_torque_response_enabled
    delay = a.hip_torque_delays_ms if shared_hip else a.hip_delay
    tau = a.hip_torque_time_constants_ms if shared_hip else a.hip_tau
    profile = dict(action_ms=a.disturbances.action_steps.tolist(), sensor_ms=a.disturbances.sensor_steps.tolist(),
                   hip_delay_ms=delay.tolist(), hip_tau_ms=tau.tolist(), shared_hip_response=shared_hip)
    if legacy:
        assert set(profile['action_ms']) == {0,5}
        profile.update(wheel_armature_scale=env.wheel_armature_scale.tolist(),wheel_noload_rad_s=a.wheel_noload.tolist())
        assert a.wheel_noload.min()>=62 and a.wheel_noload.max()<=70
        assert env.wheel_armature_scale.min()>=.55*.95 and env.wheel_armature_scale.max()<=1.15*1.05
        torch.testing.assert_close(env.env.sim.model.dof_armature[:,env.wheel_dofs],
                                   env.nominal_wheel_armature*env.wheel_armature_scale)
    else:
        low, high = env.disturbance_config.action_delay_ms
        assert min(profile['action_ms']) >= low and max(profile['action_ms']) <= high
        assert set(profile['action_ms'])=={5} if direct else len(set(profile['action_ms']))>1
        assert a.wheel_motor.rolloff is not None and a.wheel_motor.interpolate_delay
    if direct:
        assert a.delay_legs and set(profile['sensor_ms'])=={5}
        profile['feedback_ms'] = a.disturbances.ages.tolist()
    else:
        assert min(profile['sensor_ms']) >= 0 and max(profile['sensor_ms']) <= 5 and len(set(profile['sensor_ms'])) > 1
    if shared_hip:
        assert not a.hip_delay.any() and not a.hip_tau.any()
        for values, bounds in ((delay,a.cfg.hip_torque_delay_ms),(tau,a.cfg.hip_torque_tau_ms)):
            for group, (lo,hi) in enumerate(bounds):
                part = values[:,a._hip_response_groups==group]
                assert part.min()>=lo and part.max()<=hi
                assert part.unique().numel()>1 if lo!=hi else part.eq(lo).all()
    else:
        for values in (delay,tau):
            assert values.min()>=4 and values.max()<=12 and values.unique().numel()>1
    assert env.cfg.normalization.noise_scales == (NOISE if direct else
        [.035]*3+[.015]*3+[0.]*3+[.008]*4+[.04]*4+[.03]*2+[0.]*6)

    counts = torch.zeros(4,device=env.device,dtype=torch.long)
    for _ in range(256):
        env.resample(ids)
        bucket,commands = env.command_bucket,env.commands
        counts += torch.bincount(bucket,minlength=4)
        assert (commands[bucket==0]==commands.new_tensor([0.,0.,.22])).all()
        assert (commands[bucket==1,:2].abs()<=.35).all()
        assert (commands[bucket==2,0].abs()<=2.1).all()
        assert ((commands[bucket==3,0]>=2.1)&(commands[bucket==3,0]<=3.)).all()
        assert ((commands[:,2]>=.22)&(commands[:,2]<=.30)).all()
    shares = counts/counts.sum()
    assert (shares-shares.new_tensor(env.cfg.commands.handoff_buckets)).abs().max()<.025

    # Use the real PD/actuator path without integrating the artificial torque fixture.
    env.reset_idx(ids)
    if not shared_hip:
        a.hip_delay[:] = a.hip_delay.new_tensor([0,4,8,12])
        a.hip_tau[:] = a.hip_tau.new_tensor([0.,4.,8.,12.])
        a.hip_alpha.copy_(-torch.expm1(-1./a.hip_tau))
    if legacy:
        a.wheel_noload.fill_(66.)
    legs,wheels = a._leg_action_ids,a._wheel_action_ids
    speed = a._torques.new_tensor([60.,66.,70.,-66.])
    env.env.sim.data.qvel[:4,env.wheel_dofs[0]] = speed
    env.env.sim.data.qvel[:4,env.wheel_dofs[1]] = speed
    expected = np.zeros(4)
    delays = delay[0].cpu().numpy()
    whole = np.floor(delays)
    fraction = delays-whole
    alphas = -np.expm1(-1./np.maximum(tau[0].cpu().numpy(),1e-9))
    max_error = 0.
    for step in range(26):
        a._pd_tick = 1  # Hold the fixture's already-clipped PD output.
        a._torques[:,legs] = 20.
        a._torques[:,wheels] = a._torques.new_tensor([3.9,-3.9])
        a.apply_actions()
        commanded = 20.*((1-fraction)*(step>=whole)+fraction*(step>=whole+1))
        expected += alphas*(commanded-expected)
        max_error = max(max_error,float(abs(a.applied_hip[0].cpu().numpy()-expected).max()))
    assert max_error<1e-5
    requested = a._torques.new_tensor([3.9,-3.9]).expand(4,2)
    if legacy:
        factor = ((1.-speed.abs()/66.)/.15).clamp(0.,1.)[:,None]
        actual_wheel = a._motor_response_torque[:4,wheels]
    else:
        knee, no_load = a.wheel_motor.rolloff
        factor = ((no_load-speed.abs())/(no_load-knee)).clamp(0.,1.)[:,None]
        actual_wheel = a.wheel_motor.last_shaft_torque[:4]
    expected_wheel = requested*torch.where(requested*speed[:,None]>0,factor,1.)
    torch.testing.assert_close(actual_wheel,expected_wheel)
    fifo = a._hip_torque_fifo if shared_hip else a.hip_fifo
    other_fifo = fifo[:,1].clone()
    other_hip = a.applied_hip[1].clone()
    env.reset_idx(ids[:1])
    assert not fifo[:,0].any() and not a.applied_hip[0].any()
    assert not a.disturbances.actions[:,0].any()
    assert torch.equal(fifo[:,1],other_fifo) and torch.equal(a.applied_hip[1],other_hip)

    env.reset_idx(ids)
    action_steps = [5,5] if direct else [0,5] if legacy else [10,15] if shared_hip else [5,10]
    a.disturbances.action_steps[:2] = a.hip_delay.new_tensor(action_steps)
    if not direct:
        a.disturbances.sensor_steps[:6] = torch.arange(6,device=env.device)
    for step in range(6):
        a.disturbances.sample(env.history.new_full((env.num_envs,16),float(step)))
    if direct:
        ages = a.disturbances.ages[:,[0]*6+[1,2,3,4,1,2,5,3,4,6]]
        torch.testing.assert_close(a.disturbances.observed(),(5-ages).float())
    else:
        torch.testing.assert_close(a.disturbances.observed()[:6,0],
                                   torch.arange(5,-1,-1,device=env.device,dtype=env.history.dtype))
    a._pd_tick = 0
    a.process_actions(torch.ones_like(a.raw_action))
    adopted = a.nominal_positions[:2,legs]
    for step in range(action_steps[-1] + 1):
        a.apply_actions()
        for i, delay in enumerate(action_steps):
            now = (shared_hip and not direct) or step>=delay
            torch.testing.assert_close(a.adopted_hip_target[i],adopted[i]+(.5 if now else 0.))

    landing = env.landing
    landing.buffer.fill_(36)
    length = a._torques.new_full((len(ids),2),.18)
    length[:3,0] = length.new_tensor([.12,.14,.16])
    env.angular[:,1] = 5.
    contact = torch.zeros_like(env.last_contact)
    for step in range(13):
        landing.body_this_step.fill_(5.)
        terms,_,_ = landing.rewards(contact,torch.zeros_like(env.height),length,env.wheel_bottom())
        expected = length.new_tensor([1.,.5,0.]) if step<12 else length.new_zeros(3)
        torch.testing.assert_close(terms['landing_min_leg'][:3],expected,atol=1e-6,rtol=0)
        assert bool((terms['landing_pitch_rate']==(1. if step<12 else 0.)).all())
    env.reset_idx(ids)
    # Exercise the same wheel-contact timing and 500 ms readback used by evaluate/accept.
    trace = np.zeros((800,23))
    trace[:10,8:10] = trace[50:,8:10] = 1.
    trace[10:50,19] = .3
    measurements = np.tile([.19,.1,.4,.2],(80,1))
    switches = {}
    for ms in REAL_HANDOFF_MS:
        mode,contact = expected_landing_mode(trace,1,ms//10)
        outcome = summarize_switch(measurements,mode,contact)
        assert outcome == dict(switch_policy_tick=6+ms//10,since_contact_tick_ms=ms,
            min_leg_m=.19,abs_pitch_rad=.1,abs_gyro_y_rad_s=.4,
            post_500ms_abs_pitch_rad=.1,post_500ms_abs_roll_rad=.2)
        switches[str(ms)] = outcome
    return dict(profile, command_samples=counts.tolist(), command_proportions=shares.tolist(),
                hip_fifo_filter_error_Nm=max_error, local_reset_clears_buffers=True, tested_pd_adoption_ms=[0,0] if shared_hip else action_steps,
                sensor_fifo_0_through_5ms=True,
                wheel_torque_fixture_Nm=expected_wheel.tolist(), braking_unscaled=True,
                early_penalty_ticks_including_body_contact=12, early_penalty_13th_tick_zero=True,
                noise_scales=env.cfg.normalization.noise_scales,handoff_timing_fixture=switches)


@torch.inference_mode()
def frozen_dynamics(handover,output):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
    from .audit_jetson_jump10 import col,nearest,save_json
    from .evaluate import policies
    from .replay_jetson_jump10_gpu import CHECKPOINT, WHEEL_FORWARD_SIGN, frozen_artifacts, load_cases

    hashes = frozen_artifacts()
    selected = ('02','04','06','08')
    all_cases,trials,_ = load_cases(handover)
    initial = {c['trial']:c for c in all_cases if c['arm']=='reference'}
    profiles = [('nominal',0,1.,None),('50pct',6,.7,66.),('75pct',9,.7,66.),('100pct',12,.7,66.)]
    cases = [(trial,*profile) for trial in selected for profile in profiles]
    n = len(cases)
    walk,jump,_ = policies(CHECKPOINT,'cuda:0')
    env = JumpEnv(n,823,'cuda:0',False,cfg=jump_config(real_handoff=True, legacy_plant=True),record_flat=True)
    try:
        def tensor(values):
            return torch.as_tensor(values,device=env.device,dtype=torch.float32)
        ids = torch.arange(n,device=env.device)
        env.reset_idx(ids)
        a = env.action
        sim = env.env.sim
        assert sim.data.qpos.is_cuda and str(sim.wp_data.qpos.device).startswith('cuda')
        q0 = np.stack([initial[trial]['q'] for trial,*_ in cases])
        v0 = np.stack([initial[trial]['v'] for trial,*_ in cases])
        sim.data.qpos[:] = tensor(q0)
        sim.data.qvel[:] = tensor(v0)
        scales = tensor([scale for _,_,_,scale,_ in cases])
        env.set_wheel_armature(scales[:,None].expand(-1,2))
        a.hip_delay[:] = tensor([d for _,_,d,_,_ in cases]).long()[:,None]
        a.hip_tau[:] = a.hip_delay
        a.hip_alpha.copy_(-torch.expm1(-1./a.hip_tau))
        a.wheel_noload[:] = tensor([w if w is not None else np.inf for _,_,_,_,w in cases])[:,None]
        a.disturbances.sensor_steps.fill_(3)
        sim.forward()
        env.env.scene.update(dt=.001)
        a.last_sample_q.copy_(sim.data.qpos[:,a._motor_q_adr])
        a.sample_velocity.copy_(sim.data.qvel[:,a._motor_v_adr])
        a.disturbances.sensors[:] = a.sensor_frame()
        env.previous_position.copy_(env.robot.data.root_link_pos_w)
        env._update_state()
        obs_log = {key:col(trials[key][0],'obs_',range(25)) for key in selected}
        obs = tensor(np.stack([obs_log[trial][trials[trial][3]] for trial,*_ in cases]))
        history = tensor(np.stack([col(trials[trial][0],'history_',range(125))[trials[trial][3]]
                                   for trial,*_ in cases]))
        env.history.copy_(history)
        env._history_needs_fill.zero_()
        a._raw_actions.copy_(obs[:,19:25])
        env.previous[:,:,0] = obs[:,19:25]
        switch = np.array([initial[trial]['target_tick'] for trial,*_ in cases])
        logged_first_action = np.stack([col(trials[trial][0],'action_',range(6))[trials[trial][3]]
                                        for trial,*_ in cases])
        input_record,actions,states,contacts,failed = [],[],[],[],[]
        for tick in range(int(switch.max())+51):
            log_i = [nearest(trials[trial][0]['rel_s'],tick*.01) for trial,*_ in cases]
            logged = np.stack([obs_log[trial][i] for i,(trial,*_) in zip(log_i,cases)])
            vx_scale = [3. if trials[trial][0]['model'][i]==5200 else 2.
                        for i,(trial,*_) in zip(log_i,cases)]
            command = tensor(logged[:,6:9]/np.column_stack((vx_scale,np.full(n,.25),np.full(n,5.))))
            walk_on = torch.as_tensor(tick>=switch,device=env.device)
            env.commands.copy_(command)
            env.commands[:,2] = torch.where(walk_on,command[:,2],.22)
            obs[:,6:9] = env.commands*tensor([3.,.25,5.])
            history[:,-19:-16] = obs[:,6:9]
            walk_obs,walk_history = obs.clone(),history.reshape(n,5,25).clone()
            walk_obs[:,6] *= 2/3
            walk_history[:,:,6] *= 2/3
            ja,_ = jump.act_inference(obs,history)
            wa,_ = walk.act_inference(walk_obs,walk_history.flatten(1))
            action = torch.where(walk_on[:,None],wa,ja)
            if tick==0:
                torch.testing.assert_close(action,tensor(logged_first_action),rtol=0.,atol=1e-4)
            input_record.append(obs.cpu().numpy().copy())
            actions.append(action.cpu().numpy())
            states.append(env.handoff_state().cpu().numpy())
            env.substeps.clear()
            obs,_,_,done,_,_ = env.step(action,auto_reset=False,resample=False)
            # Use the same deployment-frame gravity offset in every comparison branch.
            gx,gz = obs[:,3].clone(),obs[:,5].clone()
            s,c = np.sin(np.deg2rad(-2)),np.cos(np.deg2rad(-2))
            obs[:,3],obs[:,5] = c*gx+s*gz,c*gz-s*gx
            history = torch.cat((history[:,25:],obs),dim=1)
            assert len(env.substeps)==10 and not sim.wp_data.overflow.numpy().any()
            assert sim.data.qpos.isfinite().all() and sim.data.qvel.isfinite().all()
            contacts.append(torch.stack(env.substeps).cpu().numpy())
            failed.append(done.cpu().numpy())
        actions = np.asarray(actions)
        inputs = np.asarray(input_record)
        states = np.asarray(states)
        contacts = np.asarray(contacts)
        failed = np.asarray(failed)
        rows = []
        for j,(trial,profile,d,scale,noload) in enumerate(cases):
            ni = [nearest(trials[trial][0]['rel_s'],tick*.01) for tick in range(6)]
            error = inputs[:6,j]-obs_log[trial][ni]
            wheel_goal = np.clip(actions[2:4,j][:,[2,5]]*10,-150.,150.)*WHEEL_FORWARD_SIGN
            real_wheel = np.clip(col(trials[trial][0],'action_',range(6))[ni[2:4]][:,[2,5]]*10,-150.,150.)*WHEEL_FORWARD_SIGN
            post = states[switch[j]+1:switch[j]+51,j]
            post_contact = contacts[switch[j]:switch[j]+50,:,j]
            nonwheel_ms = int((post_contact[...,10]>.1).sum())
            pitch_deg = float(np.rad2deg(abs(post[:,1]).max()))
            roll_deg = float(np.rad2deg(abs(post[:,3]).max()))
            fell = bool(failed[:switch[j]+50,j].any())
            rows.append(dict(trial=trial,profile=profile,delay_ms=d,tau_ms=d,wheel_armature_scale=scale,
                wheel_noload_rad_s=noload, gyro_y_rmse_rad_s=float(np.sqrt(np.mean((error[:,1]/.25)**2))),
                hip_speed_rmse_rad_s=np.sqrt(np.mean((error[:,[13,14,16,17]]/.05)**2,axis=0)).tolist(),
                wheel_goal_at_20_30ms_forward_rad_s=wheel_goal.tolist(),real_wheel_goal_forward_rad_s=real_wheel.tolist(),
                switch_ms=int(switch[j]*10),switch_state=states[switch[j],j].tolist(),
                abs_pitch_peak_deg_500ms=pitch_deg,abs_roll_peak_deg_500ms=roll_deg,
                nonwheel_contact_ms_500ms=nonwheel_ms, fell_before_500ms=fell,
                stable_500ms=bool(not fell and pitch_deg<10 and roll_deg<10 and nonwheel_ms==0)))
        output.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(output/'traces.npz',obs=inputs,actions=actions,states=states,
                            contacts=contacts,failed=failed,initial_q=q0,initial_v=v0)
        save_json(output/'summary.json',dict(backend='mujoco_warp_gpu',worlds=n,optimizer_updates=0,
            weights=hashes, sensor_age_ms=3,policy_to_pd_delay_ms=0,observation_noise_enabled=False,
            measurement='First six 100 Hz actor inputs (0–50 ms). 08 stability: <10 degrees pitch and roll, no nonwheel contact or done.',
            fixed_recorded_handoff=True,results=rows))
    finally:
        env.close()


def clean_contact_fixture(env):
    from unittest.mock import patch
    cfg = env.clean_contact
    force = torch.zeros_like(env.clean_contact_hits, dtype=env.height.dtype)
    force[0,0] = .11
    force[3,:3] = 2.
    env.clean_contact_hits[1,1] = True
    supported = torch.zeros_like(env.last_contact)
    supported[2] = True
    raw = {name: torch.ones_like(env.height) for name in ('encourage_jump', 'leg_tuck', 'takeoff_extend', 'flight')}
    raw['encourage_jump'][1] = -.25
    height = env.env.scene.env_origins[:,2] + .02
    with patch.object(env, 'mesh_bottom', return_value=height):
        env.apply_clean_contact(raw, force, supported)
    torch.testing.assert_close(raw['collision'][:4], force.new_tensor([1,1,0,2], dtype=torch.long))
    torch.testing.assert_close(raw['nonwheel_clearance'][:5], force.new_tensor([.25,.25,.25,.25,0.]))
    for name in ('encourage_jump', 'leg_tuck', 'takeoff_extend', 'flight'):
        missed = -.25 if name == 'encourage_jump' else 0.
        torch.testing.assert_close(raw[name][:5], force.new_tensor([0.,missed,1.,0.,1.]))
    assert not env.clean_contact_hits.any()
    return dict(force_threshold_n=cfg['force_threshold_n'], clearance_target_m=cfg['clearance_m'],
                collision_for_one_body=float(env.cfg.rewards.scales['collision'] * env.dt),
                collision_cap=float(cfg['max_penalized_bodies'] * env.cfg.rewards.scales['collision'] * env.dt),
                checks=['transient_contact', 'bounded_body_count', 'reward_gate', 'supported_clearance', 'free_flight'])


def check_short_delay(env):
    action = env.action
    delays = action.hip_torque_delays_ms
    assert action.hip_torque_response_enabled and delays.is_cuda and delays.shape == (20,4)
    assert str(env.env.sim.wp_data.qpos.device) == str(delays.device)
    assert action._hip_response_groups.tolist() == [0,1,0,1]
    torch.testing.assert_close(action._hip_torque_ticks + action._hip_torque_fraction, delays)
    assert action._effort_limits[action._leg_action_ids].eq(40.).all()
    assert action._effort_limits[action._wheel_action_ids].eq(3.9).all()
    result = dict(motor_order=['LF','LB','RF','RB'], hip_torque_delays_ms=delays.tolist())
    for group, name, lo, hi in ((0,'front',3.,9.5),(1,'rear',7.,14.)):
        samples = delays[:,action._hip_response_groups==group]
        if action.cfg.disturbances.direct_can:
            assert action.delay_legs and samples.eq(TIMING['hip_torque_delay_ms'][group]).all()
        else:
            assert ((samples >= lo) & (samples <= hi)).all()
        result[name] = dict(min_ms=samples.min().item(), max_ms=samples.max().item(),
                            worlds_below_old_min=int((samples < lo+2.).any(1).sum()))
    assert result['front']['worlds_below_old_min'] or result['rear']['worlds_below_old_min']
    return result


def run(output, video, landing=False, resume=None, stop_sink=False, preload=False, peak=False, peak_additive=False,
        sensor_dr=False, real_handoff=False, dr_scale=1., clean_contact=False, short_delay=False):
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale
    if short_delay and (sensor_dr or real_handoff or clean_contact):
        raise ValueError('Short-delay precheck changes only the additive-peak hip delay bounds')
    if real_handoff and (resume is None or sha(resume)!=PRELOAD_5200_SHA):
        raise ValueError('Real-handoff migration precheck expects the frozen preload 5200 checkpoint')
    output.mkdir(parents=True, exist_ok=False)
    geometry = leg_geometry()
    negative = check_scoring()
    torch.manual_seed(1)
    peak_additive = peak_additive or short_delay
    preload = preload or peak or peak_additive or sensor_dr or real_handoff
    landing = landing or stop_sink or preload
    cfg = jump_config(landing=landing,stop_sink=stop_sink,preload=preload,peak=peak,peak_additive=peak_additive,
                      sensor_dr=sensor_dr,real_handoff=real_handoff,real_plant_training=True,short_delay=short_delay)
    configure_dr_scale(cfg,dr_scale)
    configure_clean_contact(cfg,clean_contact)
    peak = peak or peak_additive
    recipe = recipe_record(cfg)
    env, _ = task_registry.make_env(TASK,num_envs=20,env_cfg=cfg)
    try:
        clean_proof = clean_contact_fixture(env) if env.clean_contact is not None else None
        with TemporaryDirectory() as tmp:
            runner, _ = task_registry.make_alg_runner(env,TASK,log_dir=Path(tmp),resume=resume)
            from scripts.agent.fudan_ppo_step.remote_training import same_state
            runner.save('before.pt')
            before = torch.load(Path(tmp)/'before.pt',map_location='cpu',weights_only=False)
            inherited = ('model_state_dict','optimizer_state_dict','encoder_optimizer_state_dict',
                         'torch_rng','cuda_rng','iterations','transitions','primary_updates','encoder_updates')
            if resume:
                source = torch.load(resume,map_location='cpu',weights_only=False)
                assert all(same_state(before[k],source[k]) for k in inherited)
            if short_delay:
                assert recipe['version'] == SHORT_DELAY_ADDITIVE_PEAK_RECIPE and before['jump_config'] == recipe
                # 保存刚恢复的状态，避免预检本身推进的物理时钟及随机数混入接口样本。
                copyfile(Path(tmp)/'before.pt',output/'interface-test.pt')
                if resume:
                    original = source['jump_config']
                    assert original['version'] == source['jump_recipe'] == ADDITIVE_PEAK_RECIPE
                    expected = recipe_record(source_config(cfg, source))
                    if 'direct_can' in original['domain_rand']:
                        assert expected == dict(original,version=SHORT_DELAY_ADDITIVE_PEAK_RECIPE)
                    else:
                        assert original['domain_rand']['hip_torque_delay_ms'] == [[5.,9.5],[9.,14.]]
                        assert expected == dict(original,version=SHORT_DELAY_ADDITIVE_PEAK_RECIPE,
                            domain_rand=dict(original['domain_rand'],hip_torque_delay_ms=[[3.,9.5],[7.,14.]]))
                    assert before['policy_steps'] == source['policy_steps']
                    copyfile(Path(tmp)/'restore_report.json',output/'restore_report.json')
                    migration = json.loads((output/'restore_report.json').read_text())['jump_recipe_migration']
                    assert migration['short_delay_from_additive_peak']
            if real_handoff:
                assert source['jump_config']==recipe_record(jump_config(preload=True, legacy_plant=True))
                assert before['speed_limit']==3. and runner.alg.learning_rate==source['optimizer_state_dict']['param_groups'][0]['lr']
                copyfile(Path(tmp)/'restore_report.json',output/'restore_report.json')
            initial = {k:v.clone() for k,v in runner.policy.state_dict().items()}
            ids = torch.arange(20,device=env.device)
            env.reset_idx(ids)
            initial_bottom = env.wheel_bottom()
            assert (initial_bottom.min(1).values-.002).abs().max() < 2e-5
            observed_contact = torch.zeros_like(env.last_contact)
            flight_samples = 0
            peak_samples = 0
            active_landing = {name:0 for name in cfg.rewards.scales if name.startswith('landing_')}
            early_counts = {name:0 for name in ('landing_min_leg','landing_pitch_rate','air_wheel_excess')}
            early_ranges = {name:[0.,0.] for name in early_counts}
            def check_step(done, terms):
                if short_delay:
                    sim = env.env.sim
                    assert not sim.wp_data.overflow.numpy().any()
                    assert all(torch.isfinite(t).all() for t in (sim.data.qpos,sim.data.qvel,sim.data.ctrl,
                        sim.data.actuator_force,obs,critic,history,actions,*terms.values()))
                if not real_handoff:
                    return
                sim = env.env.sim
                assert not sim.wp_data.overflow.numpy().any()
                assert sim.data.qpos.isfinite().all() and sim.data.qvel.isfinite().all()
                torch.testing.assert_close(sim.data.actuator_force[~done][:,env.landing.leg_motor_ids],
                                           env.action.applied_hip[~done],atol=1e-4,rtol=0.)
                state = env.handoff_state()
                early = (env.landing.buffer>=24) & (env.landing.buffer<=35)
                raw = (((.16-state[:,0]).clamp_min(0.)/.04).clamp_max(1.),
                       (state[:,2].abs()/2.5).square().clamp_max(1.))
                for name,value in zip(('landing_min_leg','landing_pitch_rate'),raw):
                    expected = value*early*(-1.5*env.dt)
                    torch.testing.assert_close(terms[name][~done],expected[~done],atol=1e-7,rtol=1e-6)
                for name in early_counts:
                    value = terms[name]
                    assert value.isfinite().all() and value.max()<=0. and value.min()>=-.015001
                    early_counts[name] += int((value<0.).sum())
                    early_ranges[name][0] = min(early_ranges[name][0],value.min().item())
            with torch.inference_mode():
                obs, critic, history = runner.initialize_rollout()
                if short_delay:
                    delay_proof = check_short_delay(env)
                frames = [env.env.sim.data.qpos.cpu().numpy().copy()]
                for i in range(48):
                    actions = runner.alg.act(obs, history, critic)
                    if peak:
                        previous_peak = env.peak_clearance.clone()
                    obs, critic, rewards, done, info, history = env.step(actions)
                    assert (obs.shape,critic.shape,history.shape,actions.shape)==((20,25),(20,141),(20,125),(20,6))
                    assert all(t.isfinite().all() for t in (obs,critic,history,rewards,actions))
                    terms = info['terms']
                    check_step(done,terms)
                    assert set(terms) == set(env.cfg.rewards.scales)
                    assert all(t.abs().max() <= (.180001 if clean_proof and name == 'collision' else .025001)
                               for name,t in terms.items())
                    assert torch.allclose(rewards,torch.stack(list(terms.values())).sum(0))
                    observed_contact |= env.ground_contacts()[0]
                    flight_samples += int((terms['flight']>0).sum())
                    if peak:
                        score = terms['wheel_peak_gain']
                        positive = (score > 0) & ~done
                        expected = (env.peak_clearance.square() - previous_peak.square()).clamp_min(0.)
                        assert (score >= 0).all()
                        assert (env.in_jump[positive] & (env.landing.buffer[positive] == 0)).all()
                        assert torch.allclose(score[positive],
                            (expected[positive]*cfg.rewards.scales['wheel_peak_gain']).clamp_max(2.5)*env.dt)
                        peak_samples += int(positive.sum())
                    runner.alg.process_env_step(rewards,done,info,obs)
                    if (i+1)%4==0:
                        frames.append(env.env.sim.data.qpos.cpu().numpy().copy())
                runner.alg.compute_returns(torch.cat((critic,runner.policy.encode(history)),-1))
                if landing:
                    for i in range(152):
                        actions,_ = runner.policy.act_inference(obs,history)
                        obs, critic, reward, done, info, history = env.step(actions)
                        assert torch.isfinite(reward).all()
                        check_step(done,info['terms'])
                        for name in active_landing:
                            active_landing[name] += int(info['terms'][name].ne(0).sum())
                        if (i+1)%4==0:
                            frames.append(env.env.sim.data.qpos.cpu().numpy().copy())
                    assert active_landing['landing_reach'] and active_landing['landing_upright']
                    assert active_landing['landing_compression'] and active_landing['landing_support']
                    if preload:
                        for name in ('landing_motor_target','landing_drive','landing_first_drive','landing_early_length'):
                            assert active_landing[name],name
                    if stop_sink or preload:
                        assert active_landing['landing_clearance'] and active_landing['landing_sink']
                        assert active_landing['landing_support_loss']
            assert observed_contact.all() and flight_samples > 0
            if peak:
                assert peak_samples > 0 and env.highest_landed_peak.item() > 0.
            attempts = {}
            def probe(optimizer, counter):
                grads = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
                assert grads and all(g.isfinite().all() for g in grads)
                attempts[counter] = attempts.get(counter,0)+1
            runner.alg.optimizer_step = probe
            losses = runner.alg.update()
            assert np.isfinite(losses).all() and attempts == dict(primary_updates=20,encoder_updates=20)
            assert all(torch.equal(initial[k],v) for k,v in runner.policy.state_dict().items())
            if real_handoff or short_delay or (clean_proof and resume):
                # Adaptive KL scheduling runs even with Adam.step blocked by the probe.
                groups = before['optimizer_state_dict']['param_groups']
                for group,saved_group in zip(runner.alg.optimizer.param_groups,groups,strict=True):
                    group['lr'] = saved_group['lr']
                runner.alg.learning_rate = groups[0]['lr']

            probe_path = runner.save('after-probe.pt' if short_delay else 'interface-test.pt')
            saved = torch.load(probe_path,map_location='cpu',weights_only=False)
            assert saved['task']==TASK and saved['jump_recipe']==recipe['version']
            from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import load_jump_policy
            loaded, _ = load_jump_policy(probe_path,device=env.device)
            assert all(torch.equal(v,initial[k]) for k,v in loaded.state_dict().items())
            for key in ('optimizer_state_dict','encoder_optimizer_state_dict'):
                assert same_state(saved[key]['state'],before[key]['state'])
                if real_handoff:
                    assert same_state(saved[key],source[key])
            assert saved['primary_updates']==before['primary_updates']
            assert saved['encoder_updates']==before['encoder_updates']
            if short_delay:
                # 预检后再次核对完整优化器参数组及四个学习计数，不只比较网络权重。
                counters = ('iterations','transitions','primary_updates','encoder_updates')
                assert all(same_state(saved[k],before[k]) for k in (*counters,'model_state_dict',
                           'optimizer_state_dict','encoder_optimizer_state_dict'))
                assert saved['policy_steps'] == before['policy_steps'] + 201
                test, reloaded = load_jump_policy(output/'interface-test.pt',device='cpu')
                assert same_state(reloaded,before) and same_state(test.state_dict(),before['model_state_dict'])
                if resume:
                    legacy, original_saved = load_jump_policy(resume,device='cpu')
                    assert same_state(original_saved,source) and same_state(legacy.state_dict(),test.state_dict())
            runner.writer.close()
            if video:
                render(env.env.sim.mj_model,frames,output/'precheck-20.mp4',grid=True)
            proof = dict(task=TASK, recipe=recipe['version'], passed=True, backend='mujoco_warp_gpu', worlds=20,
                config=recipe, rollout_steps=48, physics_steps=2010 if landing else 490,
                checkpoint_reload_verified=True,
                landing_term_samples=active_landing, resume_sha256=sha(resume) if resume else None, optimizer_updates=0, backward_batches=attempts,
                initial_min_wheel_clearance_m=initial_bottom.min(1).values.tolist(),
                airborne_reward_samples=flight_samples, geometry=geometry, negative_examples=negative,
                video='precheck-20.mp4' if video else None)
            if clean_proof:
                proof.update(clean_contact=clean_proof, restored_learning_state_fields=list(inherited) if resume else [])
            if short_delay:
                proof.update(short_delay=delay_proof,finite_states=True,capacity_overflows=0,
                    interface_checkpoint='interface-test.pt',interface_sha256=sha(output/'interface-test.pt'),
                    optimizer_states_unchanged=True,learning_counters={k:saved[k] for k in counters},
                    policy_steps_before=before['policy_steps'],policy_steps_after=saved['policy_steps'],
                    interface_roundtrip_verified=True,legacy_v6_reload_verified=bool(resume),
                    restored_learning_state_fields=[*inherited,'policy_steps'] if resume else [])
                if resume:
                    proof.update(jump_recipe_migration=migration,
                        config_diff=['version','domain_rand.hip_torque_delay_ms'])
            if peak:
                proof.update(peak_reward_samples=peak_samples, highest_landed_peak_m=env.highest_landed_peak.item())
            if sensor_dr:
                assert env.disturbance_config.sensor_delay is True
                assert list(env.disturbance_config.sensor_delay_ms) == [5.0, 5.0]
                assert env.disturbance_config.action_delay is True
                steps = env.action.disturbances.ages.cpu().tolist()
                assert all(len(r)==7 and min(r)>=0 and max(r)<=5 for r in steps)
                assert len(set(map(tuple,steps)))>=2
                assert cfg.domain_rand.kp_range == [0.85, 1.15]
                assert cfg.domain_rand.kd_range == [0.85, 1.15]
                assert cfg.domain_rand.motor_strength_range == [0.85, 1.15]
                assert cfg.normalization.noise_scales == [x*dr_scale for x in NOISE]
                proof.update(sensor_delay_steps=steps, disturbances=env.disturbance_config.record())
            if real_handoff:
                assert all(early_counts.values()),early_counts
                proof.update(real_handoff=check_real_handoff(env),live_reward_samples=early_counts,
                    live_reward_ranges=early_ranges, finite_states=True, capacity_overflows=0,
                    restored_learning_state_fields=list(inherited),restored_learning_rate=runner.alg.learning_rate,
                    restored_checkpoint_lr=source['optimizer_state_dict']['param_groups'][0]['lr'],
                    restored_high_speed_limit_m_s=before['speed_limit'], legacy_preload_identity_verified=True)
            if video and (real_handoff or short_delay):
                import imageio.v2 as imageio
                with imageio.get_reader(output/'precheck-20.mp4') as reader:
                    decoded = sum(1 for _ in reader)
                assert decoded==len(frames)
                proof['decoded_video_frames'] = decoded
            (output/'precheck.json').write_text(json.dumps(proof,indent=2)+'\n')
            print(json.dumps(proof))
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--video',action='store_true')
    parser.add_argument('--dr-scale',type=float,default=1.)
    parser.add_argument('--jump-landing',action='store_true')
    parser.add_argument('--jump-preload',action='store_true')
    parser.add_argument('--jump-peak',action='store_true')
    parser.add_argument('--jump-peak-additive',action='store_true')
    parser.add_argument('--jump-peak-additive-short-delay',action='store_true')
    parser.add_argument('--jump-sensor-dr',action='store_true')
    parser.add_argument('--jump-stop-sink',action='store_true')
    parser.add_argument('--jump-real-handoff',action='store_true')
    parser.add_argument('--jump-clean-contact',action='store_true')
    parser.add_argument('--frozen-handover',type=Path,help='Run the 16-world frozen plant comparison instead of PPO precheck')
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    if args.frozen_handover:
        frozen_dynamics(args.frozen_handover,args.output)
    else:
        run(args.output,args.video,args.jump_landing,args.resume,args.jump_stop_sink,args.jump_preload,
            args.jump_peak,args.jump_peak_additive,args.jump_sensor_dr,args.jump_real_handoff,args.dr_scale,
            args.jump_clean_contact,short_delay=args.jump_peak_additive_short_delay)
