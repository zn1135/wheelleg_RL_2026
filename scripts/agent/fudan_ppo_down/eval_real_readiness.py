"""Frozen Down/Walk operator commands, disturbances and measured arena replay."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from itertools import product
from pathlib import Path
from unittest.mock import patch

from . import eval_handoff_to_walk as base
from .measure_arena_lip_drop import CACHE
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env import JumpEnv
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import MOTORS, LEGS
import mujoco
import numpy as np
import torch

RUN = Path('logs/mjlab/fudan_ppo_down/20261214-213222_center_opening_v6_1000_l40')
NEW = Path('logs/mjlab/fudan_ppo_walk/20261210_walk_lowh_wheeldr_resume4000_to5000_01')
FILES = {
    600: (RUN/'model_600.pt', '45c04ccf48d31fea5bb964c30bf95c2d5eaf9c844a084da0cd0f788f4a870c33'),
    1000: (RUN/'model_1000.pt', '88f39e05e168118dd517df0ad88d1eff0d1fce41b76e14ceb287e2a020144a9a'),
    3000: (Path(base.WALK), base.WALK_SHA),
    4400: (NEW/'model_4400.pt', 'b4bbcc90b528184ee46870bd677c97a676f8039b3322ffe8f5aab391e34746b3'),
    5000: (NEW/'model_final.pt', '4edfd901779fb9d82c6f358221c4765ff4570ef80f2ed39f0fd05ffb6ca340ca')}
OUT = Path('artifacts/fudan_ppo_down/20261215-v6-real-readiness-01')
LIMIT = 1.4775390905777979
EDGE = 4.022484375


def design(stage, chosen, candidate=None):
    rows = []
    def add(group, down, walk, mode, case, mu=.8, yaw=0, delay=15, noise=False, sign=0, y=0.):
        _, spawn, speed, height = case
        rows.append(dict(group=group, down=down, walk=walk, mode=mode, spawn=spawn, speed=speed,
                         height=height, mu=mu, yaw=yaw, delay=delay, noise=noise, sign=sign, y=y))
    if stage in ('zero_base','curb','stage1'):
        speeds = (.9,1.2,1.5) if stage=='stage1' else (.9,1.1,1.3) if stage=='curb' else (1.2,1.5,1.8)
        heights = (.30,.35) if stage=='stage1' else (.33,.35)
        for level, spawn, speed, height in product((1,2,3), (1,2), speeds, heights):
            angles = (0,-10,10) if level == 3 else (0,)
            friction = (.8,.5,1.1) if level == 3 else (.8,)
            for yaw,mu in product(angles,friction):
                add('zero_base', candidate, 4400, 'A', (level,spawn,speed,height), mu, yaw)
                rows[-1]['level'] = level
        if stage=='curb':
            for spawn,height in product((1,2),(.33,.35)):
                add('extrapolation',candidate,4400,'A',(3,spawn,1.5,height))
                rows[-1]['level']=3
    elif stage == 'screen':
        for group,cases in [('fixed',base.FIXED), ('core',base.CORE)]:
            for case in cases:
                add(group,candidate,4400,'A',case)
    elif stage == 'nominal':
        for down, walk, mode in product((candidate,) if candidate else (600,1000), (3000,4400,5000), 'AB'):
            for group, cases in [('fixed',base.FIXED), ('core',base.CORE)]:
                for case in cases:
                    add(group,down,walk,mode,case)
    elif stage in ('stress','dr'):
        for down, spawn, speed, height in product((candidate,) if candidate else (600,1000), (1,2), (1.2,1.5,1.8), (.30,.35)):
            case = (3,spawn,speed,height)
            if stage == 'dr':
                for _ in range(3):
                    add('dr',down,chosen,'A',case,noise=True)
            else:
                for mu in (.5,.8,1.1):
                    add('friction',down,chosen,'A',case,mu=mu)
                for yaw in (0,10,-10,15,-15):
                    add('yaw',down,chosen,'A',case,yaw=yaw)
                for delay in (10,15,20):
                    add('noise_delay',down,chosen,'A',case,delay=delay,noise=True)
    else:
        for sign, y, yaw, speed, height in product((1,-1), (0.,-.5,.5), (0,-10,10), (1.2,1.5,1.8), (.30,.35)):
            add('arena',chosen[0],chosen[1],'A',(3,1 if sign==1 else 2,speed,height),yaw=yaw,sign=sign,y=y)
    return rows


def wheel_stats(data):
    # force is vertical load per wheel. Gap is geometric wheel bottom above the final surface.
    force, gap, found = data.transpose(2,0,1)
    low = force <= 1.
    air = (found == 0) & (gap > .0001)
    def longest(mask):
        ends = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
        return int((ends[1::2]-ends[::2]).max(initial=0))
    return dict(force_quantiles_N=np.quantile(force,[0,.01,.05,.5,.95,1],axis=0).T.tolist(),
                low_ms=low.sum(0).tolist(), longest_low_ms=[longest(x) for x in low.T],
                light_contact_ms=(low & (found>0)).sum(0).tolist(), separated_ms=air.sum(0).tolist(),
                both_air_ms=int(air.all(1).sum()), longest_air_ms=[longest(x) for x in air.T],
                uncertain_ms=(low & (found==0) & ~air).sum(0).tolist(),
                peak_gap_mm=(1000*gap.max(0)).tolist())


def score(row, trace, load, *, allow_approach_contact=False):
    switch = row['switch']
    failures = []
    contact_flags = ('post_switch_nonwheel',) if allow_approach_contact else ('base_hit','leg_hit')
    for flag in (*contact_flags,'fall','lane_exit','field_exit','invalid','slope_contact','over_length'):
        if row[flag]:
            failures.append(flag)
    if not switch:
        failures.append('first_edge' if not row['first'] else 'second_edge' if not row['second'] else
                        'floor' if not row['landed'] else 'window')
    else:
        cruise = row['mode']=='B'
        end = switch + (350 if cruise else 250)
        complete = len(trace)==end and not row['terminal']
        sample = trace[switch:end]
        row['complete'] = complete
        if not complete:
            failures.append('early_end')
        if len(sample):
            row['attitude_deg'] = float(np.abs(sample[:,1:3]).max())
            if row['attitude_deg'] > 5:
                failures.append('attitude')
        if cruise and len(sample)>=150:
            row['mae'] = float(np.abs(sample[50:150,0]-.45).mean())
            row['yaw_mae'] = float(np.abs(sample[50:150,4]).mean())
            if row['mae'] > .10:
                failures.append('cruise')
            if row['yaw_mae'] > .10:
                failures.append('yaw_rate')
        if complete:
            row['peak'] = float(sample[-100:,3].max())
            if row['peak'] > .05:
                failures.append('parking')
            row['load'] = wheel_stats(load)
            if row['load']['both_air_ms']:
                failures.append('both_air')
    row['reasons'] = failures
    row['passed'] = not failures
    # Preserve the older continuous-wheel-load indicator as an extra diagnostic.
    row['research_pass'] = row['passed']
    row['practical_pass'] = row['passed'] or (failures == ['parking'] and row['peak'] <= .12)
    row['strict'] = row['passed'] and not any(row['load']['low_ms'])


def aggregate(rows):
    keys = ('first','second','prelip_base_hit','clean_full','clean_pass','base_hit','leg_hit','bottom','fall','landed','switch','complete','passed','research_pass','practical_pass','strict')
    return dict(n=len(rows), **{key:sum(bool(row.get(key)) for row in rows) for key in keys},
                failures=dict(Counter(f for row in rows for f in row['reasons'])))


def prepare(env, rows, arena):
    sim = env.env.sim
    n = len(rows)
    def tensor(key):
        return torch.tensor([r[key] for r in rows],device=env.device)
    if 'geom_friction' not in sim.expanded_fields:
        sim.expand_model_fields(('geom_friction',))
    mu = tensor('mu')
    sim.model.geom_friction[...,0] = mu[:,None]
    assert torch.allclose(sim.model.geom_friction[...,0],mu[:,None].expand_as(sim.model.geom_friction[...,0]))
    env.env.cfg.auto_reset = False
    if 'level' in rows[0]:
        env.terrain.terrain_levels.copy_(tensor('level'))
    else:
        env.terrain.terrain_levels.fill_(3)
    env.terrain.terrain_types.copy_(tensor('spawn'))
    env.randomized = bool(tensor('noise').any())
    env.noise_mask = tensor('noise')
    ids = torch.arange(n,device=env.device)
    env.reset_idx(ids)
    yaw = tensor('yaw').float().deg2rad()/2
    q = sim.data.qpos
    if arena:
        arena.place(env,rows)
    q[:,3] = yaw.cos()
    q[:,6] = yaw.sin()
    sim.forward()
    env.env.scene.update(dt=0.)
    sim.sense()
    env._update_state()
    env.previous_position.copy_(env.position)
    fifo = env.action.disturbances
    fifo.sensors[:] = env.action.sensor_frame()
    fifo.action_steps.copy_(tensor('delay'))
    assert (fifo.sensor_steps==2).all()
    if rows[0]['group']=='fixed':
        env.commands.copy_(env.commands[:20].repeat(n//20,1))
    return mu


class ArenaDownEnv(base.DownEnv):
    """场地回放只用轮下射线判缺测，保留扫描缺测诊断。"""

    def _update_state(self, ids=None):
        super()._update_state(ids)
        if not hasattr(self, 'contacts'):
            return
        missing = (self.env.scene['down_support'].data.distances < 0).any(-1)
        if ids is None:
            self.ray_failed.copy_(missing)
        else:
            self.ray_failed[ids] = missing[ids]


def approach_metrics(row, samples, start_height):
    # 从出生开始包含 10 ms 热步及 500 ms 站稳期；同时单列发车后的表现。
    limit = (row['stop']+1)*10
    x, z, left, right, contact = samples[:limit].T
    reached = np.flatnonzero(x >= -.18)
    end = int(reached[0]) if reached.size else len(x)
    touch = np.flatnonzero(contact)
    row.update(approach_ms=end, approach_reached=bool(reached.size),
               lip_contact_ms=int(touch[0])+1 if touch.size else None,
               window_ms=end+1 if reached.size else None)
    for prefix, start in (('approach',0), ('moving',510)):
        h = np.r_[start_height if not start else z[start-1], z[start:end]]
        missing = (left[start:end]==0) | (right[start:end]==0)
        both = (left[start:end]==0) & (right[start:end]==0)
        row[prefix+'_height_pp_mm'] = float(np.ptp(h)*1000)
        row[prefix+'_air_ms'] = int(missing.sum())
        row[prefix+'_both_ms'] = int(both.sum())
        row[prefix+'_both_events'] = int((both & ~np.r_[False,both][:-1]).sum())
        stable = bool(reached.size and end>start and not both.any())
        row[prefix+'_stable'] = stable
        for key in ('first','second','landed','pass'):
            row[prefix+'_'+key] = stable and row['zero_'+key]
    row['uninterrupted_pass'] = row['approach_pass'] and not row['approach_air_ms']


def stage1_shape(row, approach, pose, recovered_tick, floor_tick):
    horizon = (row['stop']+1)*10
    x, z, left, right, _ = approach[:horizon].T
    q = pose[:horizon]
    movement_ms = min(510,len(z)-1)
    approach_end = min((row['lip_contact_ms'] or row['position_window_ms'] or horizon)-1,len(z)-1)
    if approach_end >= movement_ms:
        h = z[movement_ms:approach_end+1]
        wheels = q[movement_ms:approach_end+1,15]
        row.update(s1_approach_height_pp_mm=float(np.ptp(h)*1000.),
                   s1_approach_body_lift_mm=float((h.max()-h[0])*1000.),
                   s1_approach_dual_wheel_lift_mm=float((wheels.max()-wheels[0])*1000.),
                   s1_approach_dual_unload_ms=int(((left[movement_ms:approach_end+1]==0)&
                                                   (right[movement_ms:approach_end+1]==0)).sum()))
    drop = np.flatnonzero(x>0.)
    row.update(s1_fall_roll_deg=None,s1_fall_pitch_deg=None,s1_recovery_s=None,
               s1_final_support_to_balance_s=None,s1_wheel_stagger_ms=None)
    if drop.size:
        # Tick/time conversion matches the initial 10 ms zero-action step.
        finish = min((recovered_tick+1)*10,horizon) if recovered_tick else horizon
        seg = q[int(drop[0]):finish,11:13]
        if len(seg):
            row['s1_fall_roll_deg'],row['s1_fall_pitch_deg']=np.abs(seg).max(0).tolist()
    if row['second'] and recovered_tick:
        row['s1_recovery_s']=max(0,recovered_tick-row['second'])*.01
    if floor_tick and recovered_tick:
        row['s1_final_support_to_balance_s']=max(0,recovered_tick-floor_tick)*.01
    crosses=[np.flatnonzero(q[:,i]>.015) for i in (13,14)]
    if all(a.size for a in crosses):
        row['s1_wheel_stagger_ms']=abs(int(crosses[0][0])-int(crosses[1][0]))


@torch.inference_mode()
def run(stage, rows, models, contract, arena=None, recipe=base.V6_RECIPE):
    stage1_test = stage == 'stage1'
    curb_test = stage in ('curb','stage1')
    if curb_test:
        stage = 'zero_base'
    torch.manual_seed(1)
    dr = stage=='dr'
    audit = stage=='ray_audit'
    cfg = base.FudanDownCfg(real_plant_training=dr, recipe=recipe)
    cfg.env.episode_length_s = 12.
    cfg.down.approach_speed_min_m_s = .35
    cfg.down.approach_height_range_m = (.24,.35)
    if stage != 'zero_base':
        cfg.down.stall_timeout_s = 0.
    cfg.commands.velocity_initial = cfg.commands.velocity_max = 1.3
    delay = max(r['delay'] for r in rows)
    disturbance = replace(base.from_task_config(cfg),action_delay_ms=(delay,delay),sensor_delay_ms=(2.,2.))
    n = len(rows)
    if arena:
        arena.configure(cfg)
    environment = ArenaDownEnv if arena and not audit else base.DownEnv
    env = environment(num_envs=n,cfg=cfg,randomized=dr,device='cuda:0',reset_contract=contract,disturbances=disturbance)
    try:
        sim = env.env.sim
        mu = prepare(env,rows,arena)
        probe = base.LandingProbe(env,rows)
        active = probe.active
        ids = probe.index
        fifo = env.action.disturbances
        indices = {i:ids[torch.tensor([i in (r['down'],r['walk']) for r in rows],device=env.device)] for i in models}
        speed,height = env.commands.new_tensor([(r['speed'],r['height']) for r in rows]).T
        recovery_tick = torch.zeros_like(ids)
        floor_tick = torch.zeros_like(ids)
        final_supported = torch.zeros_like(active)
        post_switch_nonwheel = torch.zeros_like(active)
        ramp = active.new_tensor([r['mode']=='B' for r in rows])
        switch,stop,first,second,best = (torch.zeros_like(ids) for _ in range(5))
        flags = {k:torch.zeros_like(active) for k in ('base_hit','leg_hit','bottom','fall','lane_exit','field_exit','invalid','slope_contact','terminal','prelip_contact','approach_stall')}
        if stage == 'zero_base':
            if curb_test:
                extra = speed.new_empty((11510,n,16 if stage1_test else 11))
                hip_v = torch.as_tensor(env.action._motor_v_adr,device=env.device)[list(LEGS)]
                hip_q = torch.as_tensor(env.action._motor_q_adr,device=env.device)[list(LEGS)]
            tolerance = .010 if curb_test else .005
            birth_z = sim.data.qpos[:,2].cpu().numpy().copy()
            approach_samples = speed.new_empty((11510,n,5))
            inner = probe.origin[:,0] - cfg.down.profile['lip_thickness_m']
            deck = env.terrain.env_origins[:,2]
        first_reflex = torch.zeros_like(ids)
        reflex_count = torch.zeros_like(ids)
        first_base_ms = torch.zeros_like(ids)
        full_peak = torch.zeros_like(speed)
        pre_peak = torch.zeros_like(speed)
        scan_missing = torch.zeros_like(ids)
        scan_ticks = torch.zeros_like(ids)
        peak_force = env.position.new_zeros((n,2))
        max_x = speed.new_full((n,),-10.)
        start_v = torch.zeros_like(speed)
        switch_x = torch.zeros_like(speed)
        wheel_mesh = [JumpEnv._collision_mesh(env,k) for k in ('lfwheel','rfwheel')]
        load = speed.new_zeros((n,1000,2,3))
        trace,frames = [],[]
        missing=[]
        step = env.contacts.update
        scale = env.commands.new_tensor(cfg.normalization.command)
        mu_error = 0.
        tick = -1
        sub = 0
        def capture():
            nonlocal sub
            force = probe.update(step)
            contact = env.contacts
            if stage == 'zero_base':
                wheels = probe.wheels.data
                # 只认载荷 >1 N 且接触位置落在凸坎侧面或顶面的轮地接触。
                lip = ((wheels.found>0) & (wheels.force.norm(dim=-1)>1.)
                       & (wheels.pos[...,0]>=inner[:,None]-tolerance)
                       & (wheels.pos[...,0]<=probe.origin[:,0,None]+tolerance)
                       & (wheels.pos[...,2]>deck[:,None]+.001)).any(-1)
                front = env.wheel_section()[0].amax(-1)
                if curb_test:
                    wx,_ = env.wheel_section()
                    wheel_world = sim.data.xpos[:,env.wheel_ids]
                    data = (env.window_open(wx)[:,None], sim.data.qpos[:,:1],
                            sim.data.qvel[:,hip_v],sim.data.qpos[:,hip_q],
                            (wheel_world-sim.data.xanchor[:,env.hip_ids]).norm(dim=-1).mean(1,keepdim=True)*1000)
                    if stage1_test:
                        w,a,b,c = sim.data.qpos[:,3:7].unbind(1)
                        roll = torch.atan2(2*(w*a+b*c),1.-2*(a*a+b*b)).rad2deg()
                        pitch = (2*(w*b-c*a)).clamp(-1.,1.).asin().rad2deg()
                        data += (roll[:,None],pitch[:,None],wx,wheel_world[:,:,2].amin(1,keepdim=True))
                    extra[(tick+1)*10+sub] = torch.cat(data,1)
                approach_samples[(tick+1)*10+sub] = torch.stack(
                    (front,sim.data.qpos[:,2],*contact.supported.unbind(1),lip),1)
            new_base = active & (full_peak <= 1.) & (contact.base_step_peak > 1.)
            first_base_ms.masked_fill_(new_base, tick*10+sub+1)
            full_peak.copy_(torch.where(active,torch.maximum(full_peak,contact.base_step_peak),full_peak))
            pre_peak.copy_(torch.where(active & ~env.past_lip,
                                        torch.maximum(pre_peak,contact.base_step_peak),pre_peak))
            flags['prelip_contact'] |= active & ~contact.entered_drop & (force>1.)
            flags['base_hit'] |= active & contact.entered_drop & (contact.streak[:,0]>0.)
            flags['leg_hit'] |= active & contact.entered_drop & (contact.streak[:,1]>0.)
            if arena:
                if sub==0:
                    arena.floor_step = torch.ones_like(active)
                flags['slope_contact'] |= active & arena.slope_hit(sim)
            if record:
                wheels = probe.wheels.data
                fz = wheels.force[...,2].abs().reshape(n,2,4).sum(-1)
                found = (wheels.found.reshape(n,2,4)>0).any(-1)
                gap = torch.stack([JumpEnv.mesh_bottom(env,m) for m in wheel_mesh],-1)
                if arena:
                    gap -= arena.floor_height(sim.data.xpos[:,env.wheel_ids,1])
                load[ids,slot+sub] = torch.where(collect[:,None,None],torch.stack((fz,gap,found),-1),load[ids,slot+sub])
            sub += 1
            return force

        def friction():
            nonlocal mu_error
            count = int(probe.count.max())
            geom = probe.geom[:count].long()
            world = probe.world[:count].long()
            valid = ((geom>=0).all(-1) & (probe.geom_body[geom]==probe.terrain_body).any(-1)
                     & probe.wheel_body[geom].any(-1) & active[world])
            if valid.any():
                w = world[valid]
                mu_error = max(mu_error,float((probe.friction[:count,:2][valid]-mu[w,None]).abs().max()))
                probe.mu_counts.add_(torch.bincount(w,minlength=n))

        def forbid_reset(*args,**kwargs):
            raise RuntimeError('Unexpected reset')

        record = False
        with patch.object(env.contacts,'update',capture), patch.object(env,'reset_idx',forbid_reset):
            if stage == 'zero_base':
                env.commands[:,:2] = 0.
                env.commands[:,2] = height
            obs,_,_,done,_,history=env.step(env.position.new_zeros((n,6)),auto_reset=False)
            assert not done.any()
            env.commands[:,:2]=0.
            env.commands[:,2]=height
            for tick in range(1150):
                if (arena or stage=='zero_base') and not audit and tick%2==0:
                    frames.append(sim.data.qpos.cpu().numpy().copy())
                walk = active & (switch>0)
                elapsed = tick-switch
                length = torch.where(ramp,350,250)
                slot = ((elapsed-length+100)*10).clamp(0,990)
                collect = walk & (elapsed>=length-100)
                record = bool(collect.any())
                sub = 0
                if tick==50:
                    env.commands[:,0]=speed
                    obs[:,6:9]=env.commands*scale
                    if stage == 'zero_base':
                        history[:,-19:-16] = obs[:,6:9]
                if walk.any():
                    a = (elapsed/50.).clamp(0.,1.)
                    target = start_v+(.45-start_v)*a
                    env.commands[walk,0]=torch.where(ramp & (elapsed<150),target,0.)[walk]
                    env.commands[walk,2]=(height-(height-.30).clamp_min(0)*a.square()*(3.-2.*a))[walk]
                    obs[walk,6:9]=env.commands[walk]*scale
                    history[walk,-19:-16]=obs[walk,6:9]
                env.observe_reflex(obs,history,enabled=active & ~walk)
                actions=obs.new_zeros((n,6))
                for key,model in models.items():
                    batch=indices[key]
                    if key>1000:
                        batch=batch[walk[batch]]
                    if len(batch):
                        actions[batch]=model.act_inference(obs[batch],history[batch])[0]
                prior=history[:,25:].clone()
                probe.floor_ticks.zero_()
                if stage1_test:
                    prior_velocity = env.robot.data.root_link_lin_vel_w.clone()
                obs,_,_,done,info,history=env.step(actions.masked_fill(~active[:,None],0.),auto_reset=False)
                assert sub==10 and torch.equal(history[:,:100],prior)
                if env.reflex is not None:
                    fired = active & info['down_reflex_fired']
                    first_reflex.masked_fill_(fired & (first_reflex==0), (tick+1)*10)
                    reflex_count += fired.long()
                if recipe in (base.V9_RECIPE, base.V10_RECIPE, base.V11_RECIPE, base.V12_RECIPE):
                    hit = active & (full_peak > 1.)
                    assert torch.equal(hit, active & info['down_base_hit'])
                    assert not (hit & (~done | info['time_outs'] | info['down_success'])).any()
                if tick%20==0:
                    friction()
                wx,wy=env.wheel_section()
                offset = (wx - probe.wheel_edge(wy)).amax(-1) if stage1_test else wx.amax(-1)-probe.depth[:,0]
                max_x=torch.where(active,torch.maximum(max_x,offset),max_x)
                first=torch.where(active & (first==0) & (wx>.015).all(-1),tick+1,first)
                second=torch.where(active & (second==0) & (wx>probe.wheel_edge(wy)+.015).all(-1),tick+1,second)
                if arena:
                    arrived = active & info['down_on_final_floor'] & (probe.first_on_floor_tick==0)
                    probe.first_on_floor_tick[arrived] = (tick+1)*10
                if stage1_test:
                    supported = active & info['down_on_final_floor']
                    final_supported |= supported
                    floor_tick.masked_fill_(supported & (floor_tick==0),tick+1)
                    vel = env.robot.data.root_link_lin_vel_w
                    acceleration = ((vel[:,:2] - prior_velocity[:,:2]) / env.dt).norm(dim=-1)
                    balanced = active & info['down_on_final_floor']
                    for allowed in env.handoff_conditions(vel,acceleration,cfg.down).values():
                        balanced &= allowed
                    recovery_tick.masked_fill_(balanced & (recovery_tick==0),tick+1)
                    post_switch_nonwheel |= walk & env.contacts.step_contact
                success=info['down_success']
                done=done & ~success
                gate=active & ~walk & success & (tick<800)
                illegal = ~info['down_on_final_floor'] | (second==0)
                if not env.stage1:
                    illegal |= info['down_bottom_out']
                assert not (gate & illegal).any()
                best=torch.where(active & ~walk,torch.maximum(best,info['down_handoff_ticks']),best)
                switch[gate]=tick+1
                start_v[gate]=env.robot.data.root_link_lin_vel_w[gate,0]
                switch_x[gate]=wx.amax(-1)[gate]-probe.depth[gate,0]
                flags['approach_stall'] |= active & info['down_approach_stall']
                flags['bottom'] |= active & info['down_bottom_out']
                flags['fall'] |= active & (env.gravity[:,2]>cfg.env.terminal_gravity_z)
                if arena:
                    missing_count = (env.env.scene['down_scan'].data.distances < 0).sum(-1)
                    scan_missing += active * missing_count
                    scan_ticks += active & (missing_count > 0)
                if audit and (active & ~info['terrain_valid']).any():
                    for sensor_name in ('down_scan','down_support'):
                        sensor=env.env.scene[sensor_name]
                        bad=(sensor.data.distances<0) & active[:,None]
                        for i,j in bad.nonzero().tolist():
                            pos=sensor._cached_world_origins[i,j].cpu().numpy()
                            x=rows[i]['sign']*(pos[0]-float(arena.center_x[i])+EDGE)
                            y=rows[i]['sign']*(pos[1]-float(arena.center_y[i]))
                            z=arena.cast(float(x),float(y))
                            missing.append(dict(index=i,tick=tick+1,sensor=sensor_name,ray=j,
                                                x=float(x),y=float(y),cache_z=z if z<3 else None))
                flags['invalid'] |= active & ~info['terrain_valid']
                flags['lane_exit'] |= active & info['down_lane_exit']
                flags['field_exit'] |= active & info['down_field_exit']
                flags['terminal'] |= active & done
                peak_force=torch.where(active[:,None],env.contacts.peak,peak_force)
                pitch=env.gravity[:,0].clamp(-1.,1.).asin().rad2deg()
                roll=torch.atan2(-env.gravity[:,1],-env.gravity[:,2]).rad2deg()
                trace.append(torch.stack((env.linear[:,0],roll,pitch,env.contacts.step_speed_peak,env.angular[:,2],
                                          wx.amax(-1)-probe.depth[:,0],walk,obs[:,6]/scale[0],env.position[:,1],env.position[:,2]),-1))
                ended=active & (done | ((switch==0)&(tick>=799)) | (walk & (elapsed+1>=length)))
                stop[ended]=tick+1
                active &= ~ended
                if audit and tick==349:
                    return dict(misses=missing,diagnostic_ticks=350)
                if not active.any():
                    break
        assert not active.any() and (probe.mu_counts>0).all() and mu_error<1e-6
        assert not env.contacts.capacity_overflow.any()
        traces=torch.stack(trace).cpu().numpy()
        assert np.isfinite(traces).all()
        loads=load.cpu().numpy()
        if stage == 'zero_base':
            if curb_test:
                extra = extra[:(tick+2)*10].cpu().numpy()
                assert np.isfinite(extra).all()
            approach_samples = approach_samples[:(tick+2)*10].cpu().numpy()
            assert np.isfinite(approach_samples).all()
        for i,row in enumerate(rows):
            row.update({k:bool(v[i]) for k,v in flags.items()})
            row.update(prelip_base_hit=bool(pre_peak[i]>1.),prelip_base_peak_N=float(pre_peak[i]),
                       scan_missed_rays=int(scan_missing[i]),scan_missed_ticks=int(scan_ticks[i]))
            row.update(index=i, first=int(first[i]),second=int(second[i]),switch=int(switch[i]),stop=int(stop[i]),
                       best_ticks=int(best[i]),landed=bool(probe.first_on_floor_tick[i]) and not row['bottom'],
                       max_x=float(max_x[i]),over_length=bool(max_x[i]>LIMIT),switch_speed=float(start_v[i]),
                       switch_x=float(switch_x[i]),mu_samples=int(probe.mu_counts[i]),peak_base_leg_N=peak_force[i].tolist())
            row['first_bottom_parts']=[name.split('/')[-1] for name,f in zip(probe.names,probe.first_contact[i,1].tolist()) if f>1.]
            sample=traces[:row['stop'],i]
            row['peak_roll_pitch']=np.abs(sample[:,1:3]).max(0).tolist()
            row['final_x']=float(sample[-1,5])
            if stage1_test:
                row['landed'] = bool(final_supported[i])
                row['recovered'] = bool(recovery_tick[i])
                row['post_switch_nonwheel'] = bool(post_switch_nonwheel[i])
            score(row,sample,loads[i],allow_approach_contact=stage1_test)
            row['clean_full'] = row['landed'] and not row['prelip_base_hit']
            row['clean_pass'] = row['passed'] and not row['prelip_base_hit']
            if stage == 'zero_base':
                clean = bool(full_peak[i] <= 1.)
                row.update(base_peak_N=float(full_peak[i]), first_base_ms=int(first_base_ms[i]), zero_base=clean,
                           zero_first=clean and bool(row['first']), zero_second=clean and bool(row['second']),
                           zero_landed=clean and row['landed'], zero_pass=clean and row['passed'])
                approach_metrics(row, approach_samples[:,i], birth_z[i])
                if curb_test:
                    row['reflex_ms'] = int(first_reflex[i]) or None
                    row['reflex_count'] = int(reflex_count[i])
                    # A separate 1 ms label for physical retraction, with no controller dependency.
                    touch = row['lip_contact_ms']
                    horizon = (row['stop']+1)*10
                    row['shorten100_mm'] = (float(extra[touch-1,i,10]-extra[touch:touch+100,i,10].min())
                                            if touch and touch+100<=horizon else None)
                    row['position_window_ms'] = row['window_ms']
                    opened = np.flatnonzero(extra[:(row['stop']+1)*10,i,0])
                    row['window_ms'] = int(opened[0])+1 if opened.size else None
                if stage1_test:
                    strict_clean = clean and not row['bottom']
                    for field in ('first','second','landed','pass'):
                        row['zero_'+field] &= strict_clean
                    row['zero_recovered'] = strict_clean and row['recovered']
                    row['zero_switch'] = strict_clean and bool(row['switch'])
                    stage1_shape(row,approach_samples[:,i],extra[:,i],int(recovery_tick[i]),int(floor_tick[i]))
                if not clean:
                    row['zero_failure'] = 'base_over_1N'
                    if recipe in (base.V9_RECIPE, base.V10_RECIPE, base.V11_RECIPE, base.V12_RECIPE):
                        assert row['stop'] == (row['first_base_ms']+9)//10 and not row['passed']
                        row['reasons'].append('base_over_1N')
            row['recipe'] = recipe
            if dr:
                data=env.env._fudan_parameters
                hip=[sim.mj_model.joint('robot/'+MOTORS[k]).dofadr[0] for k in LEGS]
                row['dr']=dict(mass=float(data['base_mass'][i]),com=data['com'][i].tolist(),
                               hip_friction=sim.model.dof_frictionloss[i,hip].tolist(),
                               spring_bias=env.action._spring_force_bias[i].tolist())
        save=dict(trace=traces, load=loads)
        if stage == 'zero_base':
            if curb_test:
                save['curb'] = extra
            save.update(approach=approach_samples, birth_z=birth_z)
        if (arena or stage=='zero_base') and not audit:
            save['poses']=np.asarray(frames)
            mujoco.mj_saveModel(sim.mj_model,str(OUT/(stage+'.mjb')),None)
        if audit:
            return dict(misses=missing,diagnostic_ticks=tick+1)
        np.savez_compressed(OUT/(stage+'.npz'),**save)
        return dict(rows=rows,summary=aggregate(rows),solver_mu_max_error=mu_error,overflow=False,
                    contact_peak=int(env.contacts.global_contact_peak),constraint_peak=int(env.contacts.constraint_peak))
    finally:
        env.close()


class Arena:
    """Recompile the two central collision corridors, in two outbound-facing tile frames."""
    def __init__(self):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_down.terrain import DownSectionCfg
        self.section = DownSectionCfg
        self.original = DownSectionCfg.function
        self.model = m = mujoco.MjModel.from_binary_path(str(CACHE))
        self.data = data = mujoco.MjData(m)
        mujoco.mj_forward(m,data)
        rot = data.geom_xmat.reshape(-1,3,3)
        center = data.geom_xpos + np.einsum('nij,nj->ni',rot,m.geom_aabb[:,:3])
        half = np.einsum('nij,nj->ni',abs(rot),m.geom_aabb[:,3:])
        surfaces = (m.geom_group==3) & (m.geom_contype+m.geom_conaffinity>0)
        m.geom_rgba[:,3]=surfaces
        self.surfaces = {}
        self.details = dict(cache_sha256=base.sha(CACHE),corridors={})
        for sign in (1,-1):
            use = (abs(center-[sign*4.9,0,.3]) <= half+[3.1,2.,.55]).all(-1)
            gids = np.flatnonzero(use & surfaces)
            assert np.all(m.body_weldid[m.geom_bodyid[gids]]==0)
            self.surfaces[sign]=gids
            self.details['corridors'][sign]=dict(geoms=len(gids),ids=gids.tolist())
        self.grid = np.linspace(-1.55,1.55,621)
        self.floor = np.array([[self.cast(sign*5.5,sign*y) for y in self.grid] for sign in (1,-1)])

    def cast(self,x,y):
        return 3.-mujoco.mj_ray(self.model,self.data,np.array([x,y,3.]),np.array([0.,0.,-1.]),
                               np.array([0,0,0,1,0,0],np.uint8),True,-1,None)

    def configure(self,cfg):
        cfg.down.patch_size = (24.,12.)
        cfg.down.edge_x = 12.
        cfg.down.contact_capacity = 128
        cfg.down.constraint_capacity = 512

    def patch(self):
        def generate(section,difficulty,spec,rng):
            from mjlab.terrains.terrain_generator import TerrainGeometry,TerrainOutput
            if section.mode=='flat' or round(difficulty*3)!=3:
                return self.original(section,difficulty,spec,rng)
            sign = 1 if section.mode=='before' else -1
            body=spec.body('terrain')
            geoms=[]
            for gid in self.surfaces[sign]:
                m=self.model
                name=f'field_{sign}_{gid}'
                pos=self.data.geom_xpos[gid]*[sign,sign,1]+[12.-EDGE,6.,0.]
                rot=np.diag([sign,sign,1]) @ self.data.geom_xmat[gid].reshape(3,3)
                quat=np.empty(4)
                mujoco.mju_mat2Quat(quat,rot.ravel())
                kind=mujoco.mjtGeom(int(m.geom_type[gid]))
                if kind==mujoco.mjtGeom.mjGEOM_BOX:
                    shape=dict(size=m.geom_size[gid].copy())
                else:
                    assert kind==mujoco.mjtGeom.mjGEOM_MESH
                    mid=m.geom_dataid[gid]
                    start=m.mesh_vertadr[mid]
                    verts=m.mesh_vert[start:start+m.mesh_vertnum[mid]]
                    spec.add_mesh(name=name,uservert=verts.copy().flatten())
                    shape=dict(meshname=name)
                geom=body.add_geom(name=name,type=kind,group=0,pos=pos,quat=quat,
                                   friction=(.8,.005,.0001),**shape)
                geoms.append(TerrainGeometry(geom=geom,color=(.35,.45,.56,1.)))
            return TerrainOutput(origin=np.array([12.-1.652484375,6.,.299]),geometries=geoms)
        return patch.object(self.section,'function',generate)

    def floor_height(self,y):
        idx=((y-self.center_y[:,None]+1.55)*200).round().long().clamp(0,620)
        return self.floors[self.side[:,None],idx]

    def place(self,env,rows):
        self.env=env
        sim=env.env.sim
        env.edge_from_spawn.fill_(1.652484375)
        self.center_y=env.terrain.env_origins[:,1].clone()
        self.center_x=env.terrain.env_origins[:,0]+env.edge_from_spawn
        self.floors=env.position.new_tensor(self.floor)
        self.side=env.modes-1
        q=sim.data.qpos
        q[:,1]+=q.new_tensor([r['sign']*r['y'] for r in rows])
        deck=[self.cast(r['sign']*2.37,r['y']) for r in rows]
        q[:,2]=env.action.reset_root_height+q.new_tensor(deck)+.005
        # Validate compiled collision geometry against independent source-cache rays.
        m=sim.mj_model
        data=mujoco.MjData(m)
        mujoco.mj_kinematics(m,data)
        errors=[]
        for sign in (1,-1):
            i=next(j for j,r in enumerate(rows) if r['sign']==sign)
            for x,y in product((2.37,3.95,4.1,4.6,4.80,4.85,5.25,6.25,6.48),(-.8,-.5,0,.5,.8)):
                pos=np.array([float(self.center_x[i])+x-EDGE,float(self.center_y[i])+sign*y,3.])
                depth=mujoco.mj_ray(m,data,pos,np.array([0.,0.,-1.]),np.array([1,0,0,0,0,0],np.uint8),True,-1,None)
                errors.append(abs(3.-depth-self.cast(sign*x,y)))
        self.details.update(checked_rays=len(errors),max_error_m=max(errors))
        assert max(errors)<.002,sorted(errors)[-8:]
        def zone(x,y):
            local=self.floor_height(y+self.center_y[:,None])
            return ((y.abs()<=1.501).all(-1) & (x>env.second_edge_x(y)+.015).all(-1)
                    & ((env.support_height-local).abs()<=.005).all(-1) & ~env.ray_failed)
        env.final_floor_zone=zone
        self.wheels=env.env.scene['step_wheels']
        self.sensors=[self.wheels,env.env.scene['step_base'],env.env.scene['step_legs']]

    def slope_hit(self,sim):
        hit=torch.zeros_like(self.center_x,dtype=torch.bool)
        for sensor in self.sensors:
            d=sensor.data
            forward=d.pos[...,0]-self.center_x[:,None]
            local_z=d.pos[...,2]-self.floor_height(d.pos[...,1])
            loaded=(d.found>0) & (d.force.norm(dim=-1)>1.)
            hit |= (loaded & (forward>.8+LIMIT-.005) & ((local_z>.002) | (d.normal[...,0].abs()>.1))).any(-1)
            if sensor is self.wheels:
                floor=loaded & (local_z.abs()<=.015) & (d.normal[...,2].abs()>.7)
                self.floor_step &= floor.reshape(len(hit),2,4).any(-1).all(-1)
                self.env.contacts.floor_step.copy_(self.floor_step)
        return hit


def render_arena(rows):
    import imageio_ffmpeg
    import subprocess
    import re
    from PIL import Image,ImageDraw,ImageFont

    model=mujoco.MjModel.from_binary_path(str(OUT/'arena.mjb'))
    data=mujoco.MjData(model)
    # Use height bands to distinguish the lip, apron and outer floor in the replay.
    model.light_diffuse[:] *= .40
    model.light_specular[:] *= .15
    model.vis.headlight.diffuse[:] = .42
    mujoco.mj_forward(model,data)
    for gid in range(model.ngeom):
        if model.geom(gid).name.startswith('field_'):
            z=data.geom_xpos[gid,2]
            color=(.18,.25,.33) if z<.07 else (.18,.49,.42) if z<.24 else (.40,.54,.66)
            if z>.31:
                color=(.85,.46,.17)
            model.geom_rgba[gid,:3]=color
    width,height=960,540
    model.vis.global_.offwidth=width
    model.vis.global_.offheight=height
    camera=mujoco.MjvCamera()
    camera.type=mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth,camera.elevation,camera.distance=108.,-19.,3.15
    font=ImageFont.load_default(size=20)
    records=[]
    best=max(rows,key=lambda r:(r['strict'],r['passed'],r['complete'] if r['switch'] else False,
                                 r['landed'],r['best_ticks'],r['second']>0,r['first']>0))
    opposite=[r for r in rows if r['sign']!=best['sign']]
    second=max(opposite,key=lambda r:(r['passed'],r['switch']>0,r['landed'],r['best_ticks'],r['stop']))
    failures=[r for r in rows if not r['passed'] and r not in (best,second)]
    chosen=[best,second]
    if failures:
        chosen.append(max(failures,key=lambda r:(r['fall'],r['base_hit'],r['second']>0,abs(r['yaw']))))
    if rows[0].get('recipe') in (base.V7_RECIPE,base.V8_RECIPE,base.V9_RECIPE,base.V10_RECIPE,base.V11_RECIPE,base.V12_RECIPE,base.V13_S1_RECIPE,base.RECIPE):
        chosen=[max((r for r in rows if r['yaw']==angle),
                    key=lambda r:(r['passed'],r.get('practical_pass',False),bool(r['switch']),
                                  r['landed'],r['best_ticks'],r['stop']))
                for angle in (0,-10,10)]
    with np.load(OUT/'arena.npz') as raw:
        poses=raw['poses']
    with mujoco.Renderer(model,width=width,height=height,max_geom=5000) as renderer:
        for row in chosen:
            idx=row['index']
            path=OUT/f'arena_{idx:03}.mp4'
            writer=imageio_ffmpeg.write_frames(str(path),(width,height),fps=50,codec='libx264',macro_block_size=2)
            writer.send(None)
            count=(row['stop']+1)//2
            try:
                for k,qpos in enumerate(poses[:count,idx]):
                    data.qpos[:]=qpos
                    mujoco.mj_forward(model,data)
                    camera.lookat[:]=(qpos[0]+.35,qpos[1],.25)
                    renderer.update_scene(data,camera=camera)
                    frame=Image.fromarray(renderer.render())
                    pen=ImageDraw.Draw(frame)
                    mode='WALK / STOP' if row['switch'] and k*2>=row['switch'] else 'DOWN'
                    pen.rectangle((10,10,650,85),fill=(20,25,35))
                    pen.text((22,20),f'{mode}  |  {k/50:.2f} s  |  RMUC 2027  |  {row["sign"]:+d}X   Y={row["y"]:+.1f} m',font=font)
                    pen.text((22,50),f'{row.get("recipe","v6")[-2:]} {row["down"]}  |  {row["speed"]:.1f} m/s  |  {row["height"]:.2f} m  |  yaw {row["yaw"]:+d} deg',font=font)
                    if k>=count-25:
                        pen.rectangle((10,490,940,532),fill=(20,25,35))
                        outcome = ' / '.join(row['reasons']) or 'GPU stop criteria met'
                        if row.get('recipe') == base.V8_RECIPE:
                            if row['research_pass']:
                                outcome = '0.05 + 0.12 PASS'
                            elif row['practical_pass']:
                                outcome = '0.12 PASS / 0.05 FAIL'
                            outcome += f"  |  pre-lip {row['prelip_base_peak_N']:.0f} N"
                        pen.text((22,498),outcome,font=font)
                    writer.send(np.asarray(frame))
            finally:
                writer.close()
            decoded=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','info','-xerror','-i',str(path),
                                    '-f','null','-'],capture_output=True,text=True,check=True)
            assert '50 fps' in decoded.stderr and int(re.findall(r'frame=\s*(\d+)',decoded.stderr)[-1])==count
            records.append(dict(case=idx,path=path.name,frames=count,fps=50,sha256=base.sha(path)))
    return records


REASONS = dict(base_hit='沿后机身触地',leg_hit='沿后腿杆触地',fall='跌倒',lane_exit='出通道',
               field_exit='出场',invalid='射线缺测',slope_contact='碰上坡',over_length='超过外侧长度',
               first_edge='未过第一沿',second_edge='未过第二沿',floor='未干净着地',window='交接不足50拍',
               early_end='提前结束',attitude='姿态超限',cruise='巡航速度超差',yaw_rate='偏航超差',
               parking='末秒峰速超限',both_air='双轮同时离地')


def report():
    import csv
    runs={s:json.loads((OUT/f'{s}.json').read_text()) for s in ('nominal','stress','dr','arena')}
    videos=json.loads((OUT/'videos.json').read_text())
    all_rows=[]
    for stage,data in runs.items():
        for r in data['rows']:
            r['id']=f'{stage}-{r["index"]:03}'
            r['reason_cn']='、'.join(REASONS[k] for k in r['reasons'])
            all_rows.append(r)
    fields=['id','down','walk','mode','group','speed','height','spawn','yaw','sign','y','mu','delay','noise',
            'first','second','base_hit','leg_hit','bottom','fall','prelip_contact','first_bottom_parts',
            'best_ticks','switch','switch_speed','switch_x','complete','mae','yaw_mae','peak','attitude_deg','peak_base_leg_N',
            'final_x','max_x','over_length','slope_contact','passed','strict','reason_cn',
            'low_ms','longest_low_ms','light_contact_ms','separated_ms','both_air_ms','uncertain_ms']
    with (OUT/'cases.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for r in all_rows:
            writer.writerow({**r,**r.get('load',{})})
    tables={}
    def group_by(cases,keys):
        groups={}
        for r in cases:
            key=tuple(r[k] for k in keys)
            groups.setdefault(key,[]).append(r)
        return groups

    def matrix(name,cases,keys,labels):
        lines=['| '+' | '.join(labels)+' | 例数 | 第一沿 | 第二沿 | 机身砸底 | 腿杆砸底 | 跌倒 | 切换 | 通过 | 全程末秒承重通过 |',
               '|'+'---|'*(len(keys)+9)]
        tables[name]=[]
        for values,batch in group_by(cases,keys).items():
            counts=aggregate(batch)
            tables[name].append({**dict(zip(keys,values)),**counts})
            line=[*map(str,values),str(len(batch))]
            for field in ('first','second','base_hit','leg_hit','fall','switch','passed','strict'):
                line.append(f'{counts[field]} ({counts[field]/len(batch):.1%})')
            lines.append('| '+' | '.join(line)+' |')
        return lines

    nominal=runs['nominal']['rows']
    stress=runs['stress']['rows']+runs['dr']['rows']
    arena=runs['arena']['rows']
    info=runs['arena']['arena']
    lines=['# v6 真机首测前 GPU 压力验收','',
           '**红灯，暂缓带保护绳首测。** 训练幅度噪声与延迟组合的停车结果详见下表。没有证据支持可放行的速度、机高或偏角组合。','',
           '[逐例工况与失败原因](cases.csv) · [全部指标、逐例轮载与指纹](readiness_report.json)','',
           '## 口径','',
           '本机 MuJoCo Warp GPU、确定性策略、零更新，真实在线切换，无自动复位。1000 轮文件和 final 的 SHA-256 分别为 `'+FILES[1000][1]+'` 和 `1e5182ecf74a93c5911242b0997049c5ad0ef43526c60f504c31072d4b44a40e`，两者模型张量逐值一致。Walk 4400、5000 使用交付文档对应的 PyTorch 权重。[交付说明](../../../docs/model-deliveries/20261211-model4400-5000-walk-lowh-wheeldr.md)','',
           '沿用 v6 交接判据，热身 0.5 s，Down 最长 8 s。达到 50 个合格拍后继承 5 帧历史和延迟队列，高机高在 0.5 s 内平滑回到 0.30 m。A 立即停 2.5 s。B 从交接时世界 X 实速线性升降 0.5 s 到 0.45 m/s，巡航 1 s、停车 2 s。','',
           '通过要求无沿后非轮砸底、无跌倒、无越界、无射线缺测、完成 Walk，切后横滚和俯仰峰值均 ≤5°，末秒逐毫秒水平峰速 ≤0.05 m/s，两轮无同时确认离地，最远轮心相对中心线第二沿 ≤1.477539 m。B 另要求恒速段前向速度和偏航平均绝对误差各 ≤0.10。末列再要求末秒每毫秒双轮垂直载荷均 >1 N。沿前触碰单列。机身与腿杆同拍触地可重叠。跌倒沿用环境重力方向阈值，砸底等硬终止后不继续推断翻车。','',
           '## 名义矩阵','',
           '固定 12 和核心 8 逐批次独立计入各自分母。相同指令使用独立 GPU 世界，判定前的数值分歧可能改变交接数，Walk 对比仅在切换后有意义。','']
    lines+=matrix('nominal',nominal,['down','walk','mode','group'],['Down','Walk','方式','矩阵'])
    lines+=['','## 末秒轮载','',
            '每个样本保留末秒 1000 个物理步的左右轮竖向力、碰撞网格最低点间隙和接触标志。低载时长为左右轮分别累计，不能读作双轮同时腾空。接触存在且载荷 ≤1 N 记轻载，接触消失且网格间隙 >0.1 mm 记几何离地，其余零载记未决。','',
            '| 名义 Walk | 完整停车例 | 力值 P1 / 中位 / P95 N | ≤1 N 轮·ms | 轻载接触 | 几何离地 | 未决 | 双轮同时离地 ms |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    wheel={}
    with np.load(OUT/'nominal.npz') as raw:
        for walk in (3000,4400,5000):
            cases=[r for r in nominal if r['walk']==walk and r.get('complete')]
            data=raw['load'][[r['index'] for r in cases]]
            force=data[...,0]
            low=data[force<=1]
            values=np.quantile(force,[.01,.5,.95])
            def total(field):
                return sum(sum(r['load'][field]) for r in cases)
            wheel[walk]=dict(force_percentiles_N=values.tolist(),low_samples=len(low),
                             low_gap_mm=[float(low[:,1].min()*1000),float(low[:,1].max()*1000)] if len(low) else None)
            lines.append(f'| {walk} | {len(cases)} | {values[0]:.2f} / {values[1]:.2f} / {values[2]:.2f} | '
                         f'{len(low)} | {total("light_contact_ms")} | {total("separated_ms")} | '
                         f'{total("uncertain_ms")} | {sum(r["load"]["both_air_ms"] for r in cases)} |')
    lines+=['','## 四类压力测试','',
            '按名义立即停车通过数选择 Walk 4400，两款 Down 均测。每项覆盖两出生点 × 1.2/1.5/1.8 m/s × 0.30/0.35 m。单因素矩阵使用默认 0.8 摩擦、15/2 ms 延迟、0° 航向。延迟组叠加训练同幅观测噪声。DR 组每个工况 3 个世界，开启真实车训练物理随机化与噪声，固定摩擦 0.8。仓库髋部随机量为关节干摩擦，另含髋力矩响应延迟。未采集真机传感器波形，未做所有因素全组合。','']
    lines+=matrix('pressure',stress,['down','group'],['Down','压力项'])
    for group,key,label in [('friction','mu','摩擦'),('yaw','yaw','初始偏航 °'),('noise_delay','delay','动作延迟 ms')]:
        lines+=['']+matrix(group,[r for r in stress if r['group']==group],['down',key],['Down',label])
    lines+=['','## RMUC 2027 中央开口','',
            f'采用 Down 1000 + Walk 4400 立即停车。读取原场地缓存，提取 ±X 两侧中央走廊相交的静态碰撞网格和盒体，分别为 {len(info["corridors"]["1"]["ids"])} 和 {len(info["corridors"]["-1"]["ids"])} 个。负向路线旋转 180° 统一到出场方向。对照缓存独立检查 {info["checked_rays"]} 条地形射线，最大高度差 {1000*info["max_error_m"]:.4f} mm。场地按轮下当地地面标高修正交接高度，保留实际横坡、收口和后续上坡。坡面接触按接触位置、法向和力联合判断。','']
    lines+=matrix('arena',arena,['sign','y'],['X 方向','世界 Y m'])
    lines+=['']+matrix('arena_yaw',arena,['yaw'],['偏角 °'])
    lines+=['',f'对面上坡接触 {sum(r["slope_contact"] for r in arena)} 例，超出长度 {sum(r["over_length"] for r in arena)} 例。','']
    for v in videos:
        case=arena[v['case']]
        lines.append(f'- [{case["id"]}，{v["frames"]} 帧]({v["path"]})，{case["reason_cn"] or "达到 GPU 运动门槛"}。')
    lines+=['','视频按真实计分过程的位姿每隔 20 ms 渲染，50 fps，FFmpeg 已全帧解码。只在实际切换后出现 WALK 字幕。','',
            '## 放行与复核','',
            '本轮覆盖范围内全部暂缓首测。优先固定相同初态，按动作延迟分别对照开关观测噪声，检查停车真速度、轮速反馈和轮载，修复后先复核 72 例。对两处扫沿再按首碰部件和位置调整净空，保留原通过工况。','',
            '各阶段 npz 的 trace 按策略拍、样本、通道排列，通道为机体系前向速度、横滚、俯仰、水平峰速、偏航角速度、最远轮相对第二沿位置、Walk 状态、下一观测指令、世界 Y、根高度。仅取每例 stop 拍以内。load 仅完整停车样本有效，依次为竖向力、几何间隙、接触标志。','']
    extra = json.loads((OUT/'ray_audit.json').read_text())
    misses=extra['misses']
    lines+=['## 失分复核','',
            f'场地原始 {len(arena)} 例中 {sum(r["invalid"] for r in arena)} 例有射线缺测，全部保留为失败。','',
            f'另行复跑前 {extra["diagnostic_ticks"]} 拍，记录 {len(misses)} 条缺测射线。以同一位置反查原缓存，仍缺失 {sum(x["cache_z"] is None for x in misses)} 条。补测只用于定位，原判分保持。[射线位置核查](ray_audit.json)','']
    results=dict(stages=runs,tables=tables,videos=videos,wheel=wheel,decision='RED',optimizer_updates=0,
                 ray_audit=extra,
                 traces={stage:base.sha(OUT/(stage+'.npz')) for stage in runs})
    (OUT/'readiness_report.json').write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False))
    (OUT/'RESULTS.md').write_text('\n'.join(lines))


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('nominal','stress','dr','arena','render','report','ray_audit','screen','zero_base','curb','stage1'))
    parser.add_argument('--walk',type=int,default=5000)
    parser.add_argument('--down',type=int,default=1000)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.output:
        OUT=args.output
        OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    stage=args.stage
    if stage=='report':
        report()
        return
    if stage=='render':
        records=render_arena(json.loads((OUT/'arena.json').read_text())['rows'])
        base.write_json(OUT/'videos.json',records)
        return
    candidate=None
    recipe=base.V6_RECIPE
    if args.checkpoint:
        if not args.output:
            parser.error('--checkpoint requires a new --output')
        metadata=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        candidate=metadata['iterations']
        recipe=metadata['training_recipe']['down']['version']
        assert metadata['task']=='fudan_ppo_down' and recipe in (base.V6_RECIPE,base.V7_RECIPE,base.V8_RECIPE,base.V9_RECIPE,base.V10_RECIPE,base.V11_RECIPE,base.V12_RECIPE,base.V13_S1_RECIPE,base.RECIPE)
        assert not metadata['partial_update'] and 0<candidate<=1000
        FILES[candidate]=(args.checkpoint,base.sha(args.checkpoint))
    if stage in ('screen','zero_base','curb','stage1') and not candidate:
        parser.error('screen and zero_base require --checkpoint')
    rows=design(stage,(candidate or args.down,args.walk) if stage in ('arena','ray_audit') else args.walk,candidate)
    models,audits={},{}
    contract=None
    for key in sorted({row[k] for row in rows for k in ('down','walk')}):
        model,saved,audit=base.frozen(*FILES[key],'cuda:0')
        if contract is None:
            contract=saved['reset_contract']
        assert saved['reset_contract']==contract
        if key==1000 and not candidate:
            final=RUN/'model_final.pt'
            assert base.sha(final)=='1e5182ecf74a93c5911242b0997049c5ad0ef43526c60f504c31072d4b44a40e'
            state=torch.load(final,map_location='cpu',weights_only=False)['model_state_dict']
            assert all(torch.equal(v.cpu(),state[k]) for k,v in model.state_dict().items())
        models[key],audits[key]=model,audit
    if stage in ('arena','ray_audit'):
        arena=Arena()
        with arena.patch():
            result=run(stage,rows,models,contract,arena,recipe)
        result['arena']=arena.details
    else:
        result=run(stage,rows,models,contract,recipe=recipe)
    for key,audit in audits.items():
        audit.update(weights_sha256_after=base.weight_sha(models[key]),checkpoint_sha256_after=base.sha(FILES[key][0]))
        assert audit['weights_sha256_before']==audit['weights_sha256_after']
        assert audit['checkpoint_sha256_before']==audit['checkpoint_sha256_after']
    result.update(checkpoints=audits,updates=0,stage=stage)
    base.write_json(OUT/(stage+'.json'),result)
    print(result.get('summary',stage))


if __name__=='__main__':
    main()
