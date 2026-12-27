"""Frozen SYSID Step cohorts. MuJoCo Warp only, physical failures remain in the denominator."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import itertools
import json
from pathlib import Path
import time
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from ct_mjlab.envs.chuanliantui.direct_can import TIMING, checkpoint_uses_direct, configure, legacy, source_config
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import (
    FudanStepCfg, SYSID_EXPLORE, SYSID_FIXED, TASK, WALK4400, WALK4400_SHA, recipe_record,
    PLANE3000, PLANE3000_SHA, UPSTAIRS3, UPSTAIRS3_RECIPES,
)
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.env import StepEnv
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.runner import validate_source
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import PhysicalAction
from ct_mjlab.fudan_ppo_walk.contract import MOTORS
from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from scripts.agent.motion.assess import phase_verdict
from .check import contact_friction, source_fingerprint
from .check_sysid import weights_sha
from .evaluate import longest, score

SEED = 440015
UPSTAIRS_SUITES = ('upstairs3', 'upstairs3-fast', 'upstairs3-front', 'upstairs3-slow', 'upstairs3-single50')
FRICTION = (.4,.8,.95)
ANGLES = (0.,-10.,10.,-20.,20.)
FROZEN_PLANT = Path('artifacts/fudan_ppo_walk/20261208-sysid-antishake10hz-resume3000-to4000-01/acceptance-antishake-4000/protocol.json')


def write(path, data):
    with path.open('x') as out:
        json.dump(data,out,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.item())
        out.write('\n')


def design(suite):
    cases = []

    def add(group, vx, yaw=0., height=.35, mu=.8, angle=0., wait=0, obstacle=0.):
        cases.append(dict(id=f'{group}_{len(cases):03}',group=group,mode='up' if obstacle else 'flat',
            height=obstacle,speed=vx,yaw=yaw,command_height=height,friction=mu,angle_deg=angle,wait=wait,reverse=False))

    if suite == 'upstairs3-single50':
        for vx,mu in itertools.product((1.,1.1,1.2),FRICTION):
            add('ladder',vx,height=.33,mu=mu,obstacle=.05)
    elif suite == 'upstairs3-slow':
        for vx,z,mu in itertools.product((.8,1.,1.2,1.4,1.5),(.23,.28,.33),FRICTION):
            add('ladder',vx,height=z,mu=mu,obstacle=.05)
    elif suite == 'upstairs3-front':
        # 正对单级平台，覆盖直行组的整个速度和高度范围。
        for h,vx,z,mu in itertools.product((.05,.10,.20),(1.5,1.7,1.9,2.1,2.3),(.23,.28,.33),FRICTION):
            add('core' if h==.20 else 'ladder',vx,height=z,mu=mu,obstacle=h)
    elif suite in UPSTAIRS_SUITES:
        vx = 2.3 if suite == 'upstairs3-fast' else 1.5
        # 同一台老车，按训练高度上限测试十档正向单级和 200 mm 多角度。
        for height,mu in itertools.product(FudanStepCfg(UPSTAIRS3).step.heights, FRICTION):
            add('ladder',vx,height=.33,mu=mu,obstacle=height)
        for mu,angle in itertools.product(FRICTION,ANGLES):
            add('core',vx,height=.33,mu=mu,angle=angle,obstacle=.2)
    elif suite=='ladder':
        for height,mu in itertools.product(FudanStepCfg(SYSID_EXPLORE).step.heights[1:],FRICTION):
            add('ladder',1.5,mu=mu,obstacle=height)
    elif suite=='probe':
        for mu,angle in itertools.product(FRICTION,ANGLES):
            add('core',1.5,mu=mu,angle=angle,obstacle=.2)
        for v in (1.3,1.7):
            add('boundary',v,obstacle=.2)
        add('wait',1.5,wait=150,obstacle=.2)
        for height in (.26,.35):
            add('hold',0.,height=height)
            add('spin',0.,.5,height)
            add('turn',1.5,.3,height)
            add('restart',1.5,height=height)
    elif suite=='dr':
        for rep,mu,angle in itertools.product(range(10),FRICTION,ANGLES):
            add('dr',1.5,mu=mu,angle=angle,wait=150 if rep%2 else 0,obstacle=.2)
    else:
        for mu,angle in itertools.product(FRICTION,ANGLES):
            add('core',1.5,mu=mu,angle=angle,obstacle=.2)
        for mu,angle in itertools.product(FRICTION,ANGLES if suite=='full' else (0.,)):
            add('wait',1.5,mu=mu,angle=angle,wait=150,obstacle=.2)
        if suite=='full':
            for v,mu,angle in itertools.product((1.3,1.7),FRICTION,ANGLES):
                add('boundary',v,mu=mu,angle=angle,obstacle=.2)
        for h in (.26,.35):
            for w in (-1.,-.5,.5,1.):
                add('spin',0.,w,h)
            for w in (-.6,-.3,.3,.6):
                add('turn',1.5,w,h)
            add('straight',1.5,height=h)
            add('hold',0.,height=h)
            for mu in FRICTION:
                add('restart',1.5,height=h,mu=mu)
    return cases


class TrialEnv(StepEnv):
    def _update_state(self, ids=None):
        super()._update_state(ids)
        if hasattr(self,'field_slope'):
            # 只把支撑面高度换算到沿口等高线，实际坡度、重力、接触与 Actor 输入保持。
            self.raw_support_height = self.support_height
            edge = self.env.scene.env_origins[:,0]+1.2
            offset = self.env.sim.data.xpos[:,self.wheel_ids,0]-edge[:,None]
            self.support_height = self.raw_support_height-offset*self.field_slope

    def _progress(self):
        outside = super()._progress()
        # 7 秒连续转向需要开阔平地。仅平地扩大到 26 m 宽，仍保留真实越界终止。
        flat = self.modes==0
        rel = self.position[:,:2]-self.env.scene.env_origins[:,:2]
        self.flat_boundary = flat & ((rel[:,1].abs()>12.) | (rel[:,0]<-4.) | (rel[:,0]>18.))
        return outside


@contextmanager
def identified_springs(active):
    """Independent replay with Walk's refit180 springs, in addition to the training spring law."""
    if not active:
        yield None
        return
    plant = json.loads(FROZEN_PLANT.read_text())['physical_plant']
    apply = PhysicalAction.apply_actions

    def refit(action):
        apply(action)
        sim = action._env.sim
        if not hasattr(action,'_refit'):
            action._refit = [sim.data.qpos.new_tensor(plant[key]) for key in (
                'spring_reference_force_n','spring_stiffness_n_m','spring_damping_ns_m')]
        f,k,c = action._refit
        compression = (.010-sim.data.qpos[:,action._spring_q_adr]).clamp_min(0.)
        force = f+k*(compression-plant['spring_reference_compression_m'])-c*sim.data.qvel[:,action._spring_v_adr]
        sim.data.ctrl[:,action._spring_ids] = force.clamp(0.,plant['spring_force_limit_n'])

    with patch.object(PhysicalAction,'apply_actions',refit):
        yield plant


def policy_inputs(paths, *, upstairs3=False):
    policies = []
    source,digest = (PLANE3000,PLANE3000_SHA) if upstairs3 else (WALK4400,WALK4400_SHA)
    assert sha(source)==digest
    base = torch.load(source,map_location='cpu',weights_only=False)
    for path in paths:
        net,saved = load_policy(path,'cuda:0')
        if upstairs3 and sha(path) != PLANE3000_SHA:
            assert saved['training_recipe']['step']['version'] in UPSTAIRS3_RECIPES
            assert saved['transfer']['sha256'] == PLANE3000_SHA
        validate_source(saved,source_config(FudanStepCfg(SYSID_FIXED),saved))
        for key in ('control','control_timing','physical_wheel_model','wheel_response','reset_contract','contract'):
            assert saved[key]==base[key],key
        assert not saved['partial_update'] and all(t.isfinite().all() for t in net.state_dict().values())
        policies.append((net.eval().requires_grad_(False),dict(
            path=str(path),sha256=sha(path),weights_sha256=weights_sha(net.state_dict()),
            direct_can=checkpoint_uses_direct(saved),
            iteration=saved['iterations'],std=net.std.tolist(),recipe=saved.get('training_recipe',{}).get('step',{}).get('version'))))
    return policies


def startup(env, rows, plant):
    sim, act = env.env.sim, env.action
    device = env.device
    def field(key):
        return torch.tensor([r[key] for r in rows],device=device)
    env.terrain.terrain_types[:] = field('height').gt(0).long()
    env.terrain.terrain_levels[:] = torch.tensor([env.cfg.step.heights.index(r['height']) for r in rows],device=device)
    env.terrain.terrain_origins[:,0,1] += 11.
    env.env._step_fixed_yaw = torch.deg2rad(field('angle_deg'))
    env.fixed_commands = torch.tensor([[0. if c['wait'] else c['speed'],c['yaw'],c['command_height']] for c in rows],device=device)
    mu = field('friction')
    sim.model.geom_friction[:,:,0] = mu[:,None]
    env.env._fudan_parameters['friction'].copy_(mu)
    if plant:
        sim.model.dof_frictionloss[:,act._motor_v_adr[act._leg_action_ids]] = mu.new_tensor(plant['hip_friction_nm'])
    # 在第一步 GPU 积分之前绑定初态，另存热步后微小的浮点差异。
    env.reset_idx(torch.arange(env.num_envs,device=device))
    initial = dict(qpos=sim.data.qpos.clone(),qvel=sim.data.qvel.clone(),command=env.commands.clone())
    obs,_,_,done,_,_ = env.step(torch.zeros_like(act.raw_action))
    assert not done.any()
    assert torch.equal(obs.repeat(1,5),env.history)
    assert act.hip_torque_response_enabled and act.cfg.spring_force_limit_n==250.
    base = act._base_id
    total = sim.model.body_mass[:,env.robot.indexing.body_ids].sum(-1)
    com = sim.model.body_ipos[:,base]-sim.get_default_field('body_ipos')[base]
    wheel = sim.model.dof_frictionloss[:,act._motor_v_adr[act._wheel_action_ids]]
    if not env.randomized:
        assert (total-17.10).abs().max()<1e-4 and (com-com.new_tensor([.021,0.,0.])).abs().max()<1e-6
        assert (wheel-.10129098634).abs().max()<1e-6
        if act.cfg.disturbances.direct_can:
            assert act.disturbances.action_steps.eq(5).all() and not act.direct_scale
            assert act.disturbances.ages.eq(act.disturbances.ages.new_tensor(TIMING['feedback_ms'])).all()
        else:
            assert (act.disturbances.action_steps==15).all() and (act.disturbances.sensor_steps==3).all()
    else:
        assert wheel.min()>=.08 and wheel.max()<=.25 and (wheel[:,0]!=wheel[:,1]).any()
    assert not hasattr(env,'_roll_antishake')
    fixture = dict(**initial,warm_qpos=sim.data.qpos,warm_qvel=sim.data.qvel,warm_obs=obs,warm_history=env.history,origin=env.env.scene.env_origins,
        mass=sim.model.body_mass,com=com,inertia=sim.model.body_inertia,friction=mu,frictionloss=sim.model.dof_frictionloss,
        restitution=env.env._fudan_parameters['restitution'],kp=act.kp_scale,kd=act.kd_scale,strength=act.motor_strength,
        nominal=act.nominal_positions,spring_bias=act._spring_force_bias,hip_delay=act.hip_torque_delays_ms,
        hip_tau=act.hip_torque_time_constants_ms,action_delay=act.disturbances.action_steps,
        sensor_delay=(act.disturbances.ages if act.cfg.disturbances.direct_can else act.disturbances.sensor_steps),
        weight=total*9.81)
    return obs,{k:v.cpu().numpy().copy() for k,v in fixture.items()}


def instrument(env, detailed):
    # 按 1 ms 直接记录轮载、非轮接触和力矩。物理积分仍由原 GPU 环境执行。
    sim, act = env.env.sim, env.action
    motor = [sim.mj_model.actuator('robot/'+x+'_motor').id for x in MOTORS]
    rows = []
    update = env.contacts.update

    def capture():
        result = update()
        wheel = env.env.scene['step_wheels'].data
        vertical = -wheel.force.reshape(env.num_envs,2,4,3)[...,2].sum(-1)
        items = [vertical,env.contacts.supported.float(),env.contacts.side_contact[:,None].float()]
        if detailed:
            items.extend([sim.data.qpos[:],sim.data.qvel[:],sim.data.xpos[:,env.wheel_ids].flatten(1),
                          act.torques,sim.data.ctrl[:,motor],sim.data.ctrl[:,act._spring_ids],
                          wheel.force.reshape(env.num_envs,2,4,3).norm(dim=-1).amax(-1)])
        rows.append(torch.cat(items,dim=1))
        return result

    env.contacts.record_substeps = True
    env.contacts.update = capture
    return rows


def run(env, policies, cases, ticks, detailed, deadline, obs, *, record_poses=False):
    batch = len(cases)
    n, device = env.num_envs, env.device
    rows = cases*len(policies)
    sim = env.env.sim
    restart = torch.tensor([c['group']=='restart' for c in rows],device=device)
    stair = env.modes==1
    target = torch.tensor([[c['speed'],c['yaw'],c['command_height']] for c in rows],device=device)
    wait = torch.tensor([c['wait'] for c in rows],device=device)
    rearm = torch.zeros(n,device=device,dtype=torch.long)
    settled = torch.zeros_like(rearm)
    alive = torch.ones(n,device=device,dtype=torch.bool)
    substeps = instrument(env,detailed)
    trace, hits = {}, set()
    max_contact_error = 0.
    with torch.inference_mode():
        for t in range(ticks):
            if time.time()>=deadline:
                raise TimeoutError('SYSID GPU evaluation deadline')
            cmd = target.clone()
            cmd[(t<wait)|(stair & env.crossed)|(~stair & (t>=700) & ~restart),:2] = 0.
            cmd[restart & (t>=250) & ((rearm==0)|(t>=rearm+300)),:2] = 0.
            obs = update_evaluation_commands(env,cmd,obs)
            assert torch.equal(obs,env.history[:,-25:])
            actions = torch.cat([net.act_inference(o,h)[0] for (net,_),o,h in
                zip(policies,obs.split(batch),env.history.split(batch),strict=True)])
            actions[~alive] = 0.
            substeps.clear()
            obs,_,reward,done,info,_ = env.step(actions,auto_reset=False,resample=False)
            assert len(substeps)==10
            if len(hits)<n or t%100==0:
                sampled = contact_friction(env,include_range=True)
                max_contact_error = max(max_contact_error,sampled['max_error'])
                hits.update(sampled['contact_worlds'])
            # 成功只记事件。固定窗口一直观测到终点，不能在第一次停稳后提前截断。
            fall = env.fail_ticks>env.cfg.env.fail_ticks
            failed = info['step_failure'] | fall | env.flat_boundary | (done & ~env.success & ~info["time_outs"])
            velocity = env.robot.data.root_link_lin_vel_w
            if 250<=t<550:
                stable = (velocity[:,:2].norm(dim=-1)<=.05)&env.normal_support&~env.contacts.step_contact
                settled = torch.where(stable,settled+1,0)
                rearm = torch.where((settled>=20)&(rearm==0)&restart&alive,t+1,rearm)
            wheels = sim.data.xpos[:,env.wheel_ids]
            dx = quat_apply_inverse(env.robot.data.root_link_quat_w,wheels[:,0]-wheels[:,1])[:,0].abs()
            sub = torch.stack(substeps,1)
            data = dict(valid=alive,command=cmd,position=env.position,wheel_pos=wheels,linear_world=velocity,
                linear_body=env.linear,angular_body=env.angular,gravity=env.gravity,force=torch.stack(env.contacts.step_forces,1),
                support=env.contacts.supported,normal_support=env.normal_support,support_height=env.support_height,
                speed_peak=env.contacts.step_speed_peak,terrain_valid=info['terrain_valid'],crossed=env.crossed,
                failed=failed,fall=fall,wheel_dx=dx,load=sub[:,:,:2],wheel_loaded=sub[:,:,2:4].bool(),
                side=sub[:,:,4].bool(),rearm=rearm)
            if record_poses:
                data['qpos'] = sim.data.qpos
            if detailed:
                data.update(action=actions,milliseconds=sub[:,:,5:],contact_position=torch.stack(env.contacts.step_positions,1),
                    reward=reward,reward_terms=torch.stack([info['terms'][k] for k in env.cfg.rewards.scales],1))
            if hasattr(env,'raw_support_height'):
                data['unadjusted_height'] = env.raw_support_height
            for key,value in data.items():
                if key not in trace:
                    trace[key] = torch.empty((ticks,*value.shape),dtype=value.dtype,device=device)
                trace[key][t].copy_(value)
            alive &= ~failed
            if not alive.any():
                break
            # 隔离失效世界的复位和随机数，后续拍一律无效。
            dead = (~alive).nonzero().flatten()
            if len(dead):
                with torch.random.fork_rng(devices=[0]):
                    env.reset_idx(dead)
    return {k:v[:t+1].cpu().numpy() for k,v in trace.items()},dict(
        physics_steps=(t+1)*10,contact_friction_error=max_contact_error,worlds_with_contacts=len(hits),
        contact_peak=int(env.contacts.global_contact_peak),constraint_peak=int(env.contacts.constraint_peak),
        capacity_overflow=bool(env.contacts.capacity_overflow.any()))


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def alignment(t, mask):
    # 零速满 75 拍才记入，车体前向投影消除斜向接近本身造成的左右差。
    zeros = (np.abs(t['command'][:,:2])<1e-6).all(-1) & mask & t['valid']
    run = np.arange(1,len(zeros)+1)
    run -= np.maximum.accumulate(np.where(zeros,0,run))
    dx = t['wheel_dx'][run>=75]
    return dict(n=len(dx),mean_cm=float(dx.mean()*100) if len(dx) else None,
                within_5cm=float((dx<=.05).mean()) if len(dx) else None)


def assess(case, t, ticks):
    n = int(t['valid'].sum())
    assert n and t['valid'][:n].all() and not t['valid'][n:].any()
    g = t['gravity']
    roll = np.degrees(np.arctan2(-g[:,1],-g[:,2]))
    pitch = np.degrees(np.arcsin(g[:,0].clip(-1,1)))
    v = t['linear_body'][:,0]
    yaw = t['angular_body'][:,2]
    speed = np.linalg.norm(t['linear_world'][:,:2],axis=1)
    terminal = bool(t['failed'][:n].any())
    complete = n==ticks and not terminal
    row = dict(**case,complete=complete,seconds=n*.01,terminal=terminal,fall=bool(t['fall'][:n].any()),
               max_roll=float(np.abs(roll[:n]).max()),max_pitch=float(np.abs(pitch[:n]).max()),
               nonwheel_peak_n=t['force'][:n].max((0,1)).tolist())
    reasons = []
    if not t['terrain_valid'][:n].all():
        reasons.append('ray')
    if row['fall']:
        reasons.append('fall')
    if terminal and not reasons:
        reasons.append('boundary_contact_or_overspeed')
    if not complete:
        reasons.append('early_end')
    if case['mode']=='up':
        edge = t['origin'][0]+1.2
        dist = t['wheel_pos'][:,:,0]-edge
        near = first(dist[:n].max(1)>=-.065)
        upto = near if near is not None else n
        drive = (np.arange(n)>=case['wait']) & (np.arange(n)<upto)
        run = longest((v[:n]>=case['speed']-.1)&drive)
        crossed = first(t['crossed'][:n])
        target = (np.abs(t['support_height'][:n]-case['height'])<.01) & t['support'][:n] & (dist[:n]>.06)
        row.update(crossed=crossed is not None,cross_time=None if crossed is None else (crossed+1)*.01,
            peak_approach_vx=float(v[:n][drive].max()) if drive.any() else None,
            pre_edge_vx=float(v[upto-10:upto].mean()) if near is not None and upto>=case['wait']+10 else None,
            sustained_target_s=run*.01,at_speed=run>=10 and near is not None,
            one_on_top=bool(target.any()),both_on_top=bool(target.all(1).any()),
            wheel_max_m=t['wheel_pos'][:n,:,2].max(0).tolist(),max_edge_progress_m=float(dist[:n].min(1).max()),
            pre=alignment(t,~t['crossed']),top=alignment(t,t['crossed']))
        # 与旧统一入口的“首次达成 2 s”并列，主结果按预先声明的末 2 s 复算。
        official = score(case,t,duration=ticks*.01,max_approach_speed=3.,allow_temporary_support=True,landing_clearance_m=.15)
        row['first_2s'] = official['passed']
        row['longest_stable_s'] = official.get('stable_stop_s',0.)
        row['max_approach_speed'] = official.get('max_approach_speed')
        if crossed is None:
            reasons.append('no_cross')
        if row['max_approach_speed'] is None or row['max_approach_speed']>3.:
            reasons.append('no_approach_or_overspeed')
        if complete and crossed is not None:
            window = slice(-200,None)
            if not (np.abs(t['command'][window,:2])<1e-6).all():
                reasons.append('short_stop')
            if (t['force'][window]>1.).any():
                reasons.append('touch')
            if not (t['normal_support'][window].all() and target[window].all() and (dist[window]>.15).all()):
                reasons.append('support')
            tail_pitch = float(np.abs(pitch[window]).max())
            tail_roll = float(np.abs(roll[window]).max())
            if max(tail_pitch,tail_roll)>5.:
                reasons.append('attitude')
            if np.abs(yaw[window]).mean()>.1:
                reasons.append('yaw')
            peak = float(t['speed_peak'][window].max())
            row.update(peak=peak,policy_peak=float(speed[window].max()),tail_pitch=tail_pitch,tail_roll=tail_roll,
                unloaded_ms=(~t['wheel_loaded'][window]).sum((0,1)).tolist(),
                side_ms=int(t['side'][window].sum()),peak_nonwheel_tail_n=float(t['force'][window].max()))
            if peak>.05:
                reasons.append('speed')
        row['research'] = not reasons
        row['practical'] = not reasons or (reasons==['speed'] and row['peak']<=.12)
        row['passed'] = row['research'] and row['at_speed']
        row['practical_at_speed'] = row['practical'] and row['at_speed']
        if not row['at_speed']:
            reasons.append('approach_slow')
    elif case['group']=='restart':
        idx = int(t['rearm'][n-1])
        row['rearmed'] = idx!=0
        if not idx:
            reasons.append('stop_timeout')
        else:
            row['brake_s'] = (idx-250)*.01
            test = v[idx:min(n,idx+300)]
            peak = longest(test>=1.4)
            row.update(sustained_s=.01*peak,second_vx=float(test[-100:].mean()) if len(test) else None)
            if len(test)<300 or peak<10:
                reasons.append('restart_slow')
        row['passed'] = not reasons
    else:
        phase = phase_verdict(vx=v,yaw=yaw,horizontal_speed=speed,pitch_deg=pitch,
            vx_target=case['speed'],yaw_target=case['yaw'],selected=(np.arange(len(v))>=200)&(np.arange(len(v))<700),
            valid=t['valid'],complete=n>=700 and not t['failed'][:700].any(),parking=case['group']=='hold',
            command_vx=t['command'][:,0],command_yaw=t['command'][:,1])
        row.update(**phase['metrics'],tracking=phase['passed'],side_flip=row['max_roll']>=60.,
            mean_yaw=float(yaw[200:min(n,700)].mean()) if n>200 else None)
        reasons.extend(phase['failed_checks'])
        if row['side_flip']:
            reasons.append('side_flip')
        row['passed'] = not reasons
    row['reasons'] = reasons
    return row


def aggregate(rows):
    counts = ('complete','crossed','at_speed','both_on_top','one_on_top','first_2s','research','practical',
              'practical_at_speed','fall','terminal','side_flip','tracking','rearmed','passed')
    return dict(n=len(rows),**{key:sum(bool(r.get(key)) for r in rows) for key in counts},
                failures=dict(Counter(reason for r in rows for reason in r['reasons'])))


def collect(args):
    cases = design(args.suite)
    if args.field:
        cases = [c for c in cases if c['mode']=='up']
    ticks = 2000 if args.suite in ('full','dr',*UPSTAIRS_SUITES) else 900
    detailed = args.suite=='probe'
    paths = args.checkpoint
    if args.suite=='dr' and len(paths)!=1:
        raise ValueError('Run each DR model independently at the same seed and batch size')
    policies = policy_inputs(paths, upstairs3=args.suite in UPSTAIRS_SUITES)
    rows = cases*len(paths)
    cfg = FudanStepCfg(SYSID_EXPLORE if args.suite=='ladder' else SYSID_FIXED)
    # 老存档组按原时序复查。对照中包含直连策略时，各模型共用同一套直连物理。
    direct = any(meta['direct_can'] for _,meta in policies)
    if not direct:
        cfg = legacy(cfg)
    if args.suite in UPSTAIRS_SUITES:
        cfg.step.heights = (0., *FudanStepCfg(UPSTAIRS3).step.heights, .20)
        cfg.step.side_obstacle_level = len(cfg.step.heights)
        cfg.rewards.scales['reference_motion'] = 0.  # 冻结推理不计算旧训练参考动作。
    cfg.step.curriculum = False
    cfg.step.patch_size = (26.,26.)
    cfg.step.gyro_perturbation = None
    if args.suite=='dr':
        # 全幅使用 Walk 4400 的系统辨识、零位、增益、质量、观测噪声和独立轮端随机化。
        full = torch.load(WALK4400,map_location='cpu',weights_only=False)['dr']
        vars(cfg.domain_rand).update(full['domain_rand'])
        cfg.normalization.noise_scales = full['noise_scales']
        cfg.domain_rand.ground_friction_range = [.4,.95]
        if direct:
            configure(cfg)
    torch.manual_seed(SEED)
    args.output.mkdir(parents=True,exist_ok=False)
    if args.field:
        from .arena_sysid import Field
        field = Field(args.field)
        cfg.step.patch_size = (64.,64.)
        cfg.step.contact_capacity, cfg.step.constraint_capacity = 128,512
        with field.patch():
            env = TrialEnv(len(rows),cfg=cfg,seed=SEED,randomized=False)
        env.field_slope = field.slope
    else:
        env = TrialEnv(len(rows),cfg=cfg,seed=SEED,randomized=args.suite=='dr')
    try:
        if args.field:
            write(args.output/'field.json',field.verify(env))
        protocol = dict(suite=args.suite,engine='mjlab',backend='mujoco_warp_gpu',task=TASK,
            device=torch.cuda.get_device_name(),optimizer_updates=0,seed=SEED,dt=.01,duration_s=ticks*.01,
            recipe=recipe_record(env.cfg),source_fingerprint=source_fingerprint(),cohort=cases,
            policies=[details for _,details in policies],identified_springs=args.refit,field=args.field,
            windows=dict(step='last 2 s of fixed horizon, 1 ms horizontal peak; first stable 2 s separately',
                approach='>= target - 0.1 m/s for 0.1 s before first wheel reaches -65 mm',
                turn='2-7 s, vx/yaw MAE <= 0.1, pitch <= 5 degrees, no early end or flip',
                restart='2.5 s drive, within 3 s first 0.20 s stable then 3 s drive, >=1.4 m/s for 0.10 s'))
        write(args.output/'protocol.json',protocol)
        with identified_springs(args.refit) as plant:
            obs,fixture = startup(env,rows,plant)
            if plant:
                write(args.output/'plant.json',plant)
            record_poses = args.suite in UPSTAIRS_SUITES
            if detailed or record_poses:
                sim = env.env.sim
                mujoco.mj_saveModel(sim.mj_model,str(args.output/'model.mjb'))
            if detailed:
                write(args.output/'detail.json',dict(nq=sim.mj_model.nq,nv=sim.mj_model.nv,
                    order=['qpos','qvel','wheel_xyz_2x3','requested_torque_6','actual_ctrl_6','spring_2','wheel_peak_2'],
                    effort_limits=env.action._effort_limits.tolist(),motors=MOTORS,reward_names=list(env.cfg.rewards.scales)))
            trace,stats = run(env,policies,cases,ticks,detailed,args.deadline,obs,record_poses=record_poses)
        assert stats['worlds_with_contacts']==len(rows) and not stats['capacity_overflow']
    finally:
        env.close()
    write(args.output/'execution.json',stats)
    hashes = []
    for j,(net,meta) in enumerate(policies):
        assert weights_sha(net.state_dict())==meta['weights_sha256'] and sha(meta['path'])==meta['sha256']
        dest = args.output/f"p{j:02d}-{meta['iteration']}"
        (dest/'traces').mkdir(parents=True)
        sub = slice(j*len(cases),(j+1)*len(cases))
        fields = {k:v[sub] for k,v in fixture.items()}
        np.savez_compressed(dest/'initial.npz',**fields)
        digest = hashlib.sha256(json.dumps(cases,sort_keys=True).encode())
        for k,v in sorted(fields.items()):
            if k.startswith('warm_'):
                continue
            digest.update(k.encode())
            digest.update(v.tobytes())
        hashes.append(digest.hexdigest())
        assert hashes[0]==hashes[-1], 'Unpaired initial states'
        records,trace_hashes = [],{}
        for k,c in enumerate(cases):
            idx = j*len(cases)+k
            data = {name:v[:,idx] for name,v in trace.items()}
            data.update(origin=fixture['origin'][idx],weight=fixture['weight'][idx],initial=fixture['qpos'][idx])
            path = dest/'traces'/(c['id']+'.npz')
            np.savez_compressed(path,**data)
            trace_hashes[c['id']] = sha(path)
            records.append(assess(c,data,ticks))
        step = dict(protocol,checkpoint_sha256=meta['sha256'],cohort_sha256=hashes[-1],trace_sha256=trace_hashes,
                    samples=[c for c in cases if c['mode']=='up'],**stats)
        write(dest/'step-protocol.json',step)
        groups = {name:aggregate([r for r in records if r['group']==name]) for name in sorted({r['group'] for r in records})}
        write(dest/'metrics.json',dict(policy=meta,groups=groups,rows=records,cohort_sha256=hashes[-1]))
        print(json.dumps(dict(iteration=meta['iteration'],passed={k:g['passed'] for k,g in groups.items()},
            up=groups.get('core',groups.get('dr',groups.get('ladder'))))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,nargs='+',required=True)
    p.add_argument('--suite',choices=('screen','ladder','full','dr','probe',*UPSTAIRS_SUITES),required=True)
    p.add_argument('--refit',action='store_true')
    p.add_argument('--field',choices=('red','blue'))
    p.add_argument('--deadline',type=float,required=True)
    args = p.parse_args()
    if args.refit and args.suite=='dr':
        p.error('Identified spring replay and training-domain randomization are separate cohorts')
    if args.field and args.suite not in ('probe','full'):
        p.error('Use probe or full for the 200 mm field corridor')
    torch.set_num_threads(1)
    with patch('torch.optim.Adam.step',side_effect=AssertionError('Evaluation cannot learn')):
        collect(args)


if __name__=='__main__':
    main()
