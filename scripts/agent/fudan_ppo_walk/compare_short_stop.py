"""Paired GPU diagnostic for the short-stop Walk recipe. No policy or optimizer updates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ct_mjlab.playback import flat
from ct_mjlab.playback.plant import sha
from ct_mjlab.playback.walking import Walk, WALK
from ct_mjlab.validation import require_gpu
from scripts.agent.motion.acceptance import canonical_sample
from scripts.agent.motion.assess import phase_verdict


def scenarios(other_holds=False):
    cases = []
    durations = [i for i in range(100,121) if (i % 5 != 0) == other_holds]
    for h in (.19, .205, .22):
        for sign in (1, -1):
            for ticks in durations:
                stop = (160+ticks)/100
                cases.append(dict(id=f'brake_{sign}_{h:g}_{ticks}', category='brake', duration=5., segments=[
                    dict(start=0., duration=1.6, command=[0.,0.,h]),
                    dict(start=1.6, duration=ticks/100, command=[sign*2.5,0.,h]),
                    dict(start=stop, duration=round(5.-stop,2), command=[0.,0.,h])]))
            if other_holds:
                continue
            cases.append(dict(id=f'spin_{sign}_{h:g}', category='spin', duration=7.,
                              segments=[dict(start=0., duration=7., command=[0.,sign*3.,h])]))
        if other_holds:
            continue
        for v in (2.,2.5):
            cases.append(dict(id=f'forward_{v:g}_{h:g}', category='forward', duration=7.,
                              segments=[dict(start=0., duration=7., command=[v,0.,h])]))
    return cases


def summarize(path, case):
    with np.load(path,allow_pickle=False) as z:
        tr = dict(z)
    if (not flat.command_check(case, tr, .01) or not all(np.isfinite(x).all() for x in tr.values())
            or not np.array_equal(tr['time'],np.arange(round(case['duration']*1000)+1)*.001)):
        raise ValueError(f'Incomplete command or sensor record: {path}')
    row = dict(id=case['id'],category=case['category'],height=case['segments'][0]['command'][2],
               terminated=bool(tr['terminated'].any()),sha256=sha(path))
    if 'vx_accel_limit' in case:
        vx_cmd = tr['commands'][:,0].astype(float)
        row.update(vx_accel_limit=case['vx_accel_limit'],
                   max_command_accel_m_s2=float(abs(np.diff(vx_cmd,prepend=0.)).max()/.01))
    if case['category'] != 'brake':
        score = canonical_sample(dict(id=case['id'],case=case),tr)
        phase = score['motion_phases'][0]
        return dict(row,passed=score['passed'],command=case['segments'][0]['command'],
                    failure_reasons=score['failure_reasons'], **phase['metrics'])
    start = int(round(case['segments'][-1]['start']*1000))
    if 'vx_accel_limit' in case:
        release = start//10
        row.update(before_command_vx=float(vx_cmd[release-1]), release_command_vx=float(vx_cmd[release]))
    after = slice(start,start+1500)
    last = (tr['time'] >= 4.) & (tr['time'] < 5.)
    vx, yaw = tr['linear_body'][:,0], tr['angular_body'][:,2]
    horizontal = np.linalg.norm(tr['linear_world'][:,:2],axis=1)
    pitch = tr['roll_pitch_deg'][:,1]
    force = tr['base_contact'][after]
    target = case['segments'][1]['command'][0]
    parking = phase_verdict(vx=vx,yaw=yaw,horizontal_speed=horizontal,pitch_deg=pitch,
        vx_target=0.,yaw_target=0.,selected=last,valid=np.ones_like(last),complete=not row['terminated'],parking=True)
    # 先检查松键前是否真的在高速行驶，避免把不肯加速当成会刹车。
    return dict(row,command=target,drive_s=case['segments'][1]['duration'],before_vx=float(vx[start]),
        peak_pitch_deg=float(abs(pitch[after]).max()),min_height_m=float(tr['position'][after,2].min()),
        contact_peak_N=float(force.max()),contact_20ms_N=float(np.convolve(force,np.ones(20)/20,'valid').max()),
        reverse_peak=float(max(0.,(-np.sign(target)*vx[start:-1]).max())),
        displacement_m=float(np.linalg.norm(tr['position'][-1,:2]-tr['position'][start,:2])),
        parking=parking['passed'],final_peak_m_s=parking['metrics']['horizontal_peak'])


class Paired:
    def __init__(self, policies):
        self.policies = policies

    def act_inference(self, obs, history):
        n = len(self.policies)
        actions = [p.act_inference(x,h)[0] for p,x,h in zip(
            self.policies, obs.chunk(n), history.chunk(n), strict=True)]
        return torch.cat(actions), None


def align_warmup(run, count, width):
    """Copy only the dynamic warm-up state. Verify physical parameters separately."""
    env, sim = run.env, run.physics.sim
    pd, data = env.action, sim.data
    def repeated(x, axis=0):
        if x.shape[axis] != count * width:
            raise ValueError('Wrong warm-up batch dimension')
        return torch.cat([x.narrow(axis, 0, width).clone()]*count, dim=axis)
    positions = repeated(data.qpos)
    velocities = repeated(data.qvel)
    drift = dict(qpos=float((data.qpos-positions).abs().max()), qvel=float((data.qvel-velocities).abs().max()))
    if drift['qpos'] > 1e-4 or drift['qvel'] > .01:
        raise ValueError(f'Unexpected reset mismatch: {drift}')
    state = [data.qacc,data.qacc_warmstart,data.ctrl,run.obs,env.history,env.previous,
             env.previous_vel,env.previous_position,pd.last_sample_q,pd.sample_velocity,
             pd._motor_response_torque,pd._torques,pd.wheel_motor.state]
    queues = [pd._hip_torque_fifo,pd.wheel_motor.history,pd.disturbances.sensors,
              pd.disturbances.actions,pd._action_history]
    snapshot = [(x,repeated(x)) for x in state] + [(x,repeated(x,1)) for x in queues]
    data.qpos.copy_(positions)
    data.qvel.copy_(velocities)
    sim.forward()
    run.physics.scene.update(dt=0.)
    sim.sense()
    for target, source in snapshot:
        target.copy_(source)
    return drift


@torch.inference_mode()
def compare(args):
    meta = require_gpu(args.device)
    torch.set_num_threads(1)
    cases = scenarios(args.other_holds)
    models, runs, batch = [], [], []
    shared = None
    for path in args.checkpoints:
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('partial_update') or saved['iterations'] <= 0:
            raise ValueError('Only complete training checkpoints are eligible')
        fields = {k:saved[k] for k in ('control','control_timing','physical_wheel_model','wheel_response',
                                        'disturbances','reset_contract','dr','reward_names','posture_reward','height_reward')}
        if shared is not None and shared != fields:
            raise ValueError('Control, disturbances, history or reward mismatch')
        shared = fields
        run = Walk(WALK,path,saved,args.device)
        if run.heights != [.19,.205,.22] or run.speed != 2.5:
            raise ValueError('Expected the low-height 2.5 m/s Walk configuration')
        if any(m['iteration']==saved['iterations'] for m in models):
            raise ValueError('Duplicate iteration')
        models.append(dict(iteration=saved['iterations'],sha256=sha(path),checkpoint=str(path),
                           training_vx_accel_limit=run.vx_accel_limit))
        runs.append(run)
    if len(runs)<2:
        raise ValueError('Supply the reference and at least one candidate')
    # 最后一份候选的限幅同时作用于所有权重，避免把缓刹本身的收益算作续训收益。
    limit = runs[-1].vx_accel_limit
    if any(r.vx_accel_limit not in (None, limit) for r in runs):
        raise ValueError('Conflicting command ramps. Supply the matching ramped candidate last.')
    if limit is not None:
        for case in cases:
            case['vx_accel_limit'] = limit
    for m in models:
        batch.extend(dict(c,id=f"{m['iteration']}_{c['id']}") for c in cases)
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    run = runs[0]
    run.vx_accel_limit = limit
    run.policy = Paired([r.policy for r in runs])
    try:
        run.open(batch, args.seed)
        if run.physics.physics_dt != .001 or run.dt != .01:
            raise ValueError('Comparison requires 1 ms physics and 10 ms actions')
        if run.actual.get('vx_accel_limit') != limit:
            raise ValueError('Playback did not apply the shared command ramp')
        drift = align_warmup(run, len(runs), len(cases))
        protocol = dict(**meta, models=models,cases=cases,seed=args.seed,assets=run.assets,actual=run.actual,
                        max_diff_before_warmup_alignment=drift,
                        scope='paired fixed-plant diagnostic', optimizer_updates=0,
                        brake_observation_s=1.5,parking_window_s=[4.,5.],sources={p.name:sha(p) for p in
                        map(Path,(__file__,flat.__file__))})
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        flat.record(run,batch,out,flat.scripted_steps(run,batch))
    finally:
        if hasattr(run,'physics'):
            run.physics.close()
    with np.load(out/'initial.npz',allow_pickle=False) as states:
        for k in states.files:
            a = states[k]
            if len(batch) not in a.shape:
                continue
            groups = np.split(a,len(runs),axis=a.shape.index(len(batch)))
            if any(not np.array_equal(groups[0],other) for other in groups[1:]):
                raise ValueError(f'Non-identical starting conditions: {k}')
    rows = {}
    for m in models:
        i = m['iteration']
        values = [summarize(out/'traces'/f"{i}_{c['id']}.npz",c) for c in cases]
        rows[i] = values
        brake = [v for v in values if v['category']=='brake']
        print(i,'touch >1N',sum(v['contact_peak_N']>1 for v in brake),'of',len(brake),
              'steady passes',sum(v.get('passed',False) for v in values),'of',len(values)-len(brake))
    (out/'metrics.json').write_text(json.dumps(dict(rows=rows,initial_sha256=sha(out/'initial.npz'),
        matched_reset=True,optimizer_updates=0),allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=50001)
    p.add_argument('--other-holds',action='store_true',help='Check the other 16 release times in the 1.00 to 1.20 s interval')
    compare(p.parse_args())
