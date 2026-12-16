"""Same-state Step → Walk 4400 replay on the archived SYSID cohorts, no optimizer calls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import FudanStepCfg, SYSID_FIXED, WALK4400, WALK4400_SHA, recipe_record
from ct_mjlab.fudan_ppo_walk.contract import MOTORS
from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from .check import contact_friction, source_fingerprint
from .check_sysid import weights_sha
from .evaluate_sysid import TrialEnv, SEED, identified_springs, policy_inputs, startup, write, longest

REFERENCE = Path('artifacts/fudan_ppo_step/20261216-sysid4400-1p5-1027/final2400')
STEP2400 = Path('logs/mjlab/fudan_ppo_step/20261216-123905_sysid4400_1p5_v16_1000_l40/model_2400.pt')
STEP_SHA = '4a139881a477b9450fdedcf969268957fe4492411c8a5f935b38fa81b801b027'
GATE = 30
OBSERVE = 250
RAMP = 50
TABLE = dict(nominal='full',extra='full',dr='dr',refit='refit',red='red',blue='blue',quick='dr')


def archived(suite):
    folder = REFERENCE/TABLE[suite]/'p00-2400'
    proto = json.loads((folder/'step-protocol.json').read_text())
    assert proto['seed']==SEED and proto['checkpoint_sha256']==STEP_SHA and not proto['optimizer_updates']
    cases = proto['cohort']
    if suite=='extra':
        chosen = [i for i,c in enumerate(cases) if c['group'] in ('boundary','wait')]
    elif suite=='dr':
        chosen = list(range(150))
    elif suite=='quick':
        # 30 个预先固定的随机化样本、两组等待条件，各含 3 摩擦 × 5 个角度。
        chosen = list(range(30))
    else:
        chosen = [i for i,c in enumerate(cases) if c['group']=='core']
    assert len(chosen)=={'extra':45,'dr':150,'quick':30}.get(suite,15)
    return folder,cases,chosen,proto


def build(suite, factor):
    folder,cases,chosen,proto = archived(suite)
    cfg = FudanStepCfg(SYSID_FIXED)
    cfg.step.curriculum = False
    cfg.step.patch_size = (26.,26.)
    cfg.step.gyro_perturbation = None
    dr = suite in ('dr','quick')
    if dr:
        # 恢复 2400 验收时实际使用的全部范围，包括原观测噪声与增益。
        vars(cfg.domain_rand).update(proto['recipe']['domain_rand'])
        cfg.normalization.noise_scales = list(proto['recipe']['normalization']['noise_scales'])
        narrow = FudanStepCfg(SYSID_FIXED)
        if factor=='noise':
            cfg.normalization.noise_scales = narrow.normalization.noise_scales
        if factor=='offset':
            cfg.domain_rand.nominal_offset_range = narrow.domain_rand.nominal_offset_range
        if factor=='gains':
            for k in ('kp_range','kd_range','motor_strength_range'):
                setattr(cfg.domain_rand,k,getattr(narrow.domain_rand,k))
    field = None
    torch.manual_seed(SEED)
    if suite in ('red','blue'):
        from .arena_sysid import Field
        field = Field(suite)
        cfg.step.patch_size = (64.,64.)
        cfg.step.contact_capacity,cfg.step.constraint_capacity = 128,512
        with field.patch():
            env = TrialEnv(len(cases),cfg=cfg,seed=SEED,randomized=False)
        env.field_slope = field.slope
    else:
        env = TrialEnv(len(cases),cfg=cfg,seed=SEED,randomized=dr)
    return env,field


def audit_initial(fixture, folder, cases, factor):
    h = hashlib.sha256(json.dumps(cases,sort_keys=True).encode())
    with np.load(folder/'initial.npz') as ref:
        assert set(fixture)==set(ref.files)
        diff = {k:float(np.max(np.abs(ref[k]-v))) for k,v in fixture.items()}
        for k,v in sorted(fixture.items()):
            if k.startswith('warm_'):
                continue
            h.update(k.encode())
            h.update(v.tobytes())
        expected = {'none':set(),'offset':{'qpos','nominal'},'gains':{'kp','kd','strength'},'noise':set()}[factor]
        assert not {k for k,v in diff.items() if v and not k.startswith('warm_')}-expected,diff
        if factor=='offset':
            center = fixture['nominal'][0]*0.
            center[[0,1,3,4]] = FudanStepCfg(SYSID_FIXED).control.nominal_leg_positions
            np.testing.assert_allclose(fixture['nominal']-center,.1*(ref['nominal']-center),atol=3.e-7)
        if factor=='gains':
            for key in expected:
                np.testing.assert_allclose(fixture[key]-1.,.1*(ref[key]-1.),atol=3.e-7)
    return h.hexdigest(),diff


class ContactProbe:
    def __init__(self, env, detail):
        self.env = env
        self.raw = env.contacts.update
        self.detail = detail
        self.wheels = env.env.scene['step_wheels']
        self.sim = env.env.sim
        self.motor = [self.sim.mj_model.actuator('robot/'+k+'_motor').id for k in MOTORS]
        self.rows = []
        self.clean = []
        env.contacts.update = self.update
        env.contacts.record_substeps = True

    def update(self):
        value = self.raw()
        e = self.env
        c = e.contacts
        w = self.wheels.data
        origin = e.env.scene.env_origins
        pos = self.sim.data.xpos[:,e.wheel_ids]
        dx = pos[...,0]-origin[:,0,None]-1.2
        normal = w.normal[...,2].abs()>.7
        force = w.force.norm(dim=-1)
        z = w.pos[...,2]-getattr(e,'field_slope',0.)*(w.pos[...,0]-origin[:,0,None]-1.2)
        top = ((w.found>0) & normal & (force>1.) & ((z-.20).abs()<=.015)).reshape(e.num_envs,2,4).any(-1)
        inside = (pos[...,1]-origin[:,1,None]).abs()<.534
        dual = (top & (dx>=.15) & inside).all(-1) & ~c.side_contact & ~c.step_contact
        self.clean.append(dual)
        wheel_force = force.reshape(e.num_envs,2,4).amax(-1)
        load = -w.force[...,2].reshape(e.num_envs,2,4).sum(-1)
        fields = [load, wheel_force, c.supported.float(), c.side_contact[:,None].float()]
        if self.detail:
            a = e.action
            fields.extend((self.sim.data.qpos[:],self.sim.data.qvel[:],pos.flatten(1),a.torques,
                           self.sim.data.ctrl[:,self.motor],self.sim.data.ctrl[:,a._spring_ids],wheel_force))
        self.rows.append(torch.cat(fields,1))
        return value


def snapshot_queues(env):
    a = env.action
    return [t.clone() for t in (a.disturbances.sensors,a.disturbances.actions,a._hip_torque_fifo,
        a.wheel_motor.history,a._motor_response_torque,a.raw_action,env.env.sim.data.qpos[:],env.env.sim.data.qvel[:])]


@torch.inference_mode()
def segment(env, obs, cases, chosen, step, walk, deadline, detail=False, short=False):
    device = env.device
    n = env.num_envs
    probe = ContactProbe(env,detail)
    selected = torch.tensor(chosen,device=device)
    zeros = torch.zeros(n,dtype=torch.long,device=device)
    active = zeros.bool()
    active[selected] = True
    gate = zeros.clone()
    switch = zeros.clone()
    checked = zeros.bool()
    target = torch.tensor([[c['speed'],c['yaw'],c['command_height']] for c in cases],device=device)
    wait = torch.tensor([c['wait'] for c in cases],device=device)
    limit = 600 if short else 2000
    history_checks = 0
    records = {}
    friction_error = 0.
    contact_worlds = set()
    # 对有效世界不复位，终止世界的隔离不得消耗有效轨迹后续的噪声随机数。
    for t in range(limit+OBSERVE):
        if time.time()>deadline:
            raise TimeoutError('GPU handoff deadline exceeded')
        walking = active & (switch>0)
        first = walking & (switch==t)
        cmd = target.clone()
        cmd[(t<wait) | walking | ~active,:2] = 0.
        progress = ((t-switch).float()/RAMP).clamp(0.,1.)
        cmd[walking,2] = (.35-.05*progress.square()*(3.-2.*progress))[walking]
        switching = bool(first.any())
        if switching:
            queues = snapshot_queues(env)
            prev = env.history[first].clone()
            frame = obs[first].clone()
        obs = update_evaluation_commands(env,cmd,obs)
        assert torch.equal(obs,env.history[:,-25:])
        action = step.act_inference(obs,env.history)[0]
        if walking.any():
            action[walking] = walk.act_inference(obs[walking],env.history[walking])[0]
        if switching:
            assert torch.equal(prev[:,:100],env.history[first,:100])
            assert torch.equal(frame[:,:6],obs[first,:6]) and torch.equal(frame[:,9:],obs[first,9:])
            assert torch.equal(action[first],walk.act_inference(obs[first],env.history[first])[0]) or torch.allclose(
                action[first],walk.act_inference(obs[first],env.history[first])[0],atol=2.e-5,rtol=1.e-5)
            assert all(torch.equal(x,y) for x,y in zip(queues,snapshot_queues(env),strict=True))
            old = env.history[first,25:].clone()
        probe.clean.clear()
        probe.rows.clear()
        action[~active] = 0.
        obs,_,_,done,info,_ = env.step(action,auto_reset=False,resample=False)
        if switching:
            assert torch.equal(env.history[first,:100],old)
            checked |= first
            history_checks += int(first.sum())
        assert len(probe.clean)==10 and not env.contacts.capacity_overflow.any()
        if t<20 or t%100==0:
            got = contact_friction(env,include_range=True)
            contact_worlds.update(got['contact_worlds'])
            friction_error = max(friction_error,got['max_error'])
        wheels = env.env.sim.data.xpos[:,env.wheel_ids]
        dx = quat_apply_inverse(env.robot.data.root_link_quat_w,wheels[:,0]-wheels[:,1])[:,0].abs()
        usable = torch.stack(probe.clean,1)
        clean = usable.all(1) & ((env.support_height-.20).abs()<=.01).all(1) & info['terrain_valid']
        fall = env.fail_ticks>env.cfg.env.fail_ticks
        failed = (info['step_failure']|fall|(done & ~env.success & ~info['time_outs'])) & active
        gate = torch.where(active & ~walking & clean & ~failed,gate+1,0)
        ready = (gate>=GATE) & (t+1<=limit)
        switch = torch.where(ready,t+1,switch)
        sub = torch.stack(probe.rows,1)
        data = dict(valid=active,command=cmd,position=env.position,wheel_pos=wheels,
            linear_world=env.robot.data.root_link_lin_vel_w,linear_body=env.linear,angular_body=env.angular,
            gravity=env.gravity,force=torch.stack(env.contacts.step_forces,1),support=env.contacts.supported,
            support_height=env.support_height,normal_support=env.normal_support,speed_peak=env.contacts.step_speed_peak,
            terrain_valid=info['terrain_valid'],crossed=env.crossed,failed=failed,fall=fall,wheel_dx=dx,
            load=sub[:,:,:2],wheel_peak=sub[:,:,2:4],wheel_loaded=sub[:,:,4:6].bool(),side=sub[:,:,6].bool(),
            walk=walking,gate=gate,gate_ms=usable,clean=clean,checked=checked)
        if detail:
            data.update(action=action,milliseconds=sub[:,:,7:],contact_position=torch.stack(env.contacts.step_positions,1))
        for key,value in data.items():
            if key not in records:
                records[key] = torch.empty((limit+OBSERVE,len(chosen),*value.shape[1:]),dtype=value.dtype,device=device)
            records[key][t].copy_(value[selected])
        finished = (switch>0) & (t+1>=switch+OBSERVE)
        active &= ~(failed | finished | ((switch==0)&(t+1>=limit)))
        if not active.any():
            break
        # 完成后只在必要时重置无效世界，避免它们在别的轨迹采集期间跌落。
        dead = (~active & (done | (t%25==0))).nonzero().flatten()
        if len(dead):
            with torch.random.fork_rng(devices=[0]):
                env.reset_idx(dead)
    assert (checked[selected]==(switch[selected]>0)).all()
    assert set(chosen)<=contact_worlds
    return ({k:v[:t+1].cpu().numpy() for k,v in records.items()},
        dict(physics_steps=10*(t+1),handoffs_verified=history_checks,friction_error=friction_error,
             peak_constraints=int(env.contacts.constraint_peak),peak_contacts=int(env.contacts.global_contact_peak),
             capacity_overflow=bool(env.contacts.capacity_overflow.any()),optimizer_updates=0))


def summarize(sample, trace):
    n = int(trace['valid'].sum())
    assert n and trace['valid'][:n].all() and not trace['valid'][n:].any()
    t = {k:v[:n] for k,v in trace.items() if k not in ('weight','origin','initial')}
    assert all(np.isfinite(x).all() for x in t.values())
    w = t['wheel_pos']-trace['origin']
    x = w[...,0]-1.2
    switch = int(np.flatnonzero(t['walk'])[0]) if t['walk'].any() else None
    end = switch if switch is not None else n
    counts = np.arange(n)+1
    streak = counts-np.maximum.accumulate(np.where(t['clean'],0,counts))
    assert (t['clean']<=t['gate_ms'].all(1)).all()
    if switch is not None:
        assert (t['walk'][switch:]).all() and t['checked'][switch]
        assert (streak[:switch]>=GATE).nonzero()[0][0]==switch-1
        assert t['gate_ms'][switch-GATE:switch].all()
        assert not (t['force'][switch-GATE:switch]>1.).any()
        assert (x[switch-GATE:switch]>=.15-1e-5).all()
        assert (t['command'][switch:,:2]==0).all()
        a = np.clip(np.arange(n-switch)/RAMP,0.,1.)
        np.testing.assert_allclose(t['command'][switch:,2],.35-.05*a*a*(3.-2.*a),atol=1.e-6)
    assert (t['command'][:min(end,sample['wait']),:2]==0.).all()
    if end>sample['wait']:
        np.testing.assert_allclose(t['command'][sample['wait']:end,0],sample['speed'],atol=1.e-6)
    near = np.flatnonzero(x.max(1)>=-.065)
    at = int(near[0]) if len(near) else None
    velocity = t['linear_body'][:,0]
    before = np.arange(n)<(at if at is not None else n)
    approach = float(velocity[at-10:at].mean()) if at is not None and at>=sample['wait']+10 else None
    attained = longest(before & (np.arange(n)>=sample['wait']) & (velocity>=sample['speed']-.1))>=10 and at is not None
    g = t['gravity']
    pitch = np.abs(np.rad2deg(np.arcsin(g[:,0].clip(-1,1))))
    roll = np.abs(np.rad2deg(np.arctan2(-g[:,1],-g[:,2])))
    crossed = bool(t['crossed'][:end].any())
    falling = bool(t['fall'].any())
    failures = []
    if not t['terrain_valid'].all():
        failures.append('ray')
    if falling:
        failures.append('fall')
    if t['failed'].any() and not failures:
        if (x[-1].max()>-.05 and np.abs(w[-1,:,1]).max()>.534):
            failures.append('lane')
        elif x[-1].max()>1.84:
            failures.append('far')
        elif t['speed_peak'].max()>3.:
            failures.append('overspeed')
        else:
            failures.append('boundary')
    walking = n-end
    complete = walking==OBSERVE and not t['failed'].any()
    angle = float(max(pitch[end:].max(),roll[end:].max())) if walking else None
    peak = float(t['speed_peak'][-100:].max()) if complete else None
    post_contact = float(t['force'][end:].max()) if walking else None
    if not walking:
        failures.append('short_gate' if crossed else 'no_cross')
    else:
        if not complete:
            failures.append('early_end')
        if angle>5.:
            failures.append('tilt')
        if post_contact>1.:
            failures.append('body_or_leg')
        if complete and not t['clean'][-100:].all():
            failures.append('support')
        if complete and peak>.12:
            failures.append('speed')
    valid_speed = bool(approach is not None and abs(approach-sample['speed'])<=.10)
    practical = not failures
    success = practical and peak<=.05
    aligned = np.arange(n)>=end+74
    passed = (x>=.15).all(1) & (np.abs(w[...,1])<.534).all(1)
    dual = (passed & ((np.abs(t['support_height']-.2)<.01)&t['support']).all(1))
    def force_stats(mask):
        return t['force'][mask].max((0,1)).tolist() if mask.any() else None
    hit = np.flatnonzero((t['force']>1.).any((1,2))|t['side'].any(1))
    post_peak_load = t['load'][end:].max((0,1)).tolist() if walking else None
    return dict(**sample,crossed=crossed,attained=attained,near_speed=approach,in_band=valid_speed,
        gate_max=int(t['gate'].max()),dual_ticks=longest(dual[:end]),switch=switch,switched=bool(walking),
        verified=bool(t['checked'].any()),complete=complete,terminal=bool(t['failed'].any()),fall=falling,
        duration_s=n*.01,walk_ticks=walking,practical=practical,research=success,reasons=failures,
        practical_in_band=practical and valid_speed,peak=peak,angle=angle,post_contact=post_contact,
        roll_max=float(roll.max()),pitch_max=float(pitch.max()),post_peak_load=post_peak_load,
        first_impact_s=float(hit[0]+1)*.01 if hit.size else None,
        approach_force_n=force_stats((x.max(1)<-.065)&before),
        edge_force_n=force_stats(~before & (np.arange(n)<end)),
        wheel_peak_n=t['wheel_peak'][:end].max((0,1)).tolist(),wheel_load_peak_n=t['load'][:end].max((0,1)).tolist(),
        nonwheel_peak_n=t['force'][:end].max((0,1)).tolist(),nonwheel_ms=(t['force'][:end]>1.).sum((0,1)).tolist(),
        before_walk_vx=float(velocity[end-1]) if walking else None,gate_angle=float(max(roll[end-1],pitch[end-1])) if walking else None,
        pre_dx_cm=float(t['wheel_dx'][74:sample['wait']].mean()*100) if sample['wait']>74 and end>=sample['wait'] else None,
        top_dx_cm=float(t['wheel_dx'][aligned].mean()*100) if aligned.any() else None,
        x_min_at_switch=float(x[end-1].min()) if walking else None,
        tail_support_ms=int(t['gate_ms'][-100:].sum()) if complete else None,
        peak_delta_velocity=float(t['speed_peak'][end:end+20].max()) if walking else None)


def aggregate(rows):
    return dict(n=len(rows),**{k:sum(bool(x[k]) for x in rows) for k in
        ('attained','in_band','crossed','switched','verified','complete','practical','research','practical_in_band','terminal','fall')},
        failures=dict(Counter(r for x in rows for r in x['reasons'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=TABLE,required=True)
    parser.add_argument('--factor',choices=('none','offset','gains','noise'),default='none')
    parser.add_argument('--checkpoint',type=Path,default=STEP2400)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--detail',action='store_true')
    parser.add_argument('--deadline',type=float,required=True)
    a = parser.parse_args()
    if a.factor!='none' and a.suite!='dr':
        parser.error('Only the original full DR set supports ablation')
    assert sha(STEP2400)==STEP_SHA and sha(WALK4400)==WALK4400_SHA
    torch.set_num_threads(1)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'traces').mkdir()
    folder,cases,chosen,original = archived(a.suite)
    with patch('torch.optim.Adam.step',side_effect=AssertionError('Handoff is inference only')):
        (step,meta),(walk,ref) = policy_inputs([a.checkpoint,Path(WALK4400)])
        env,field = build(a.suite,a.factor)
        try:
            if field:
                measured = field.verify(env)
                write(a.output/'field.json',measured)
                # 射线坐标元组经 JSON 归档后是列表，两边以相同序列化形式逐项核对。
                assert json.loads((a.output/'field.json').read_text())==json.loads((folder.parent/'field.json').read_text())
            with identified_springs(original['identified_springs']) as plant:
                if plant:
                    write(a.output/'plant.json',plant)
                obs,fixture = startup(env,cases,plant)
                np.savez_compressed(a.output/'initial.npz',**fixture)
                cohort,diff = audit_initial(fixture,folder,cases,a.factor)
                if a.factor in ('none','noise'):
                    assert cohort==original['cohort_sha256']
                write(a.output/'protocol.json',dict(suite=a.suite,factor=a.factor,task='fudan_ppo_step',
                    backend='mujoco_warp_gpu',device=torch.cuda.get_device_name(),optimizer_updates=0,
                    recipe=recipe_record(env.cfg),nominal_reference=STEP_SHA,step=meta,walk=ref,
                    step_clock_ms=10,pd_clock_ms=5,physics_ms=1,gate_ticks=GATE,walk_ticks=OBSERVE,
                    ramp_ticks=RAMP,seed=SEED,initial_diff=diff,cohort=cohort,reference=original['cohort_sha256'],
                    samples=[cases[k] for k in chosen],source_sha256=source_fingerprint()))
                if a.detail:
                    m = env.env.sim.mj_model
                    mujoco.mj_saveModel(m,str(a.output/'model.mjb'))
                    write(a.output/'detail.json',dict(nq=m.nq,nv=m.nv,effort_limits=env.action._effort_limits.tolist(),
                        motors=MOTORS,order=['qpos','qvel','wheel_xyz_2x3','requested_torque_6','actual_ctrl_6','spring_2','wheel_peak_2']))
                trace,run = segment(env,obs,cases,chosen,step,walk,a.deadline,a.detail,a.suite=='quick')
        finally:
            env.close()
        for network,record in ((step,meta),(walk,ref)):
            assert weights_sha(network.state_dict())==record['weights_sha256'] and sha(record['path'])==record['sha256']
    write(a.output/'execution.json',run)
    rows,hashes = [],{}
    prior = {r['id']:r for r in json.loads((folder/'metrics.json').read_text())['rows']}
    for i,idx in enumerate(chosen):
        case = cases[idx]
        data = {k:v[:,i] for k,v in trace.items()}
        data.update(origin=fixture['origin'][idx],weight=fixture['weight'][idx],initial=fixture['qpos'][idx])
        row = summarize(case,data)
        row['previously_crossed'] = prior[case['id']]['crossed']
        rows.append(row)
        path = a.output/'traces'/(case['id']+'.npz')
        # 不保留首个终止以后的无效帧。
        limit = int(data['valid'].sum())
        np.savez_compressed(path,**{k:v[:limit] if k in trace else v for k,v in data.items()})
        hashes[case['id']] = sha(path)
    stats = aggregate(rows)
    assert stats['verified']==stats['switched']==run['handoffs_verified']
    result = dict(policy=meta,walk=ref,stats=stats,rows=rows,trace_sha256=hashes,optimizer_updates=0,
        previous_success=aggregate([r for r in rows if r['previously_crossed']]),
        previous_failure=aggregate([r for r in rows if not r['previously_crossed']]))
    write(a.output/'metrics.json',result)
    print(json.dumps(stats))


if __name__=='__main__':
    main()
