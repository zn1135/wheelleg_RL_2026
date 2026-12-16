"""Recalculate all Step → Walk cases from frozen GPU telemetry and bind the matched 16 turns."""
import argparse
from collections import Counter
from pathlib import Path
import json
import hashlib
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import TASK, WALK4400_SHA
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from scripts.agent.motion.acceptance import envelope
from scripts.agent.motion.assess import metrics_verdict
from .eval_handoff import (archived, audit_initial, build, GATE, OBSERVE, RAMP,
                           summarize, write, policy_inputs, weights_sha, startup, aggregate)
from .evaluate_sysid import assess, run

SUITES = ('nominal','extra','refit','dr','red','blue')
PROTOCOL = 'sysid-step-to-walk4400-30x10ms-v1'


def read(path):
    return json.loads(path.read_text())


def turns(args):
    """Only Step turns, matching pre-warmup fixtures. No Walk restart/parking evaluation."""
    dest = args.output
    dest.mkdir(exist_ok=False,parents=True)
    (dest/'traces').mkdir()
    (step,meta), = policy_inputs([args.checkpoint])
    folder,cases,_,old = archived('nominal')
    ids = [i for i,c in enumerate(cases) if c['group'] in ('spin','turn')]
    assert len(ids)==16
    env,_ = build('nominal','none')
    try:
        obs,fields = startup(env,cases,None)
        cohort,diff = audit_initial(fields,folder,cases,'none')
        assert cohort==old['cohort_sha256']
        np.savez_compressed(dest/'initial.npz',**fields)
        write(dest/'protocol.json',dict(backend='mujoco_warp_gpu',optimizer_updates=0,cohort=cohort,
            initial_diff=diff,step=meta,cases=[cases[i] for i in ids],response_s=2.,end_s=7.))
        # 同一批宽和同一初态。非转向槽只承载零动作，不作额外筛查。
        class OnlyTurns:
            def act_inference(self, obs, history):
                y = torch.zeros_like(env.action.raw_action)
                y[ids] = step.act_inference(obs[ids],history[ids])[0]
                return y,None
        data,stats = run(env,[(OnlyTurns(),None)],cases,700,False,args.deadline,obs)
        assert not stats['capacity_overflow']
        assert sha(args.checkpoint)==meta['sha256'] and weights_sha(step.state_dict())==meta['weights_sha256']
    finally:
        env.close()
    write(dest/'execution.json',stats)
    rows,checks = [],{}
    for i in ids:
        case = cases[i]
        trace = {k:v[:,i] for k,v in data.items()}
        trace.update(origin=fields['origin'][i],weight=fields['weight'][i],initial=fields['qpos'][i])
        row = assess(case,trace,700)
        out = dest/'traces'/(case['id']+'.npz')
        np.savez_compressed(out,**trace)
        checks[case['id']] = sha(out)
        rows.append(row)
    write(dest/'metrics.json',dict(policy=meta,rows=rows,trace_sha256=checks,stats=aggregate_turns(rows)))
    if all((dest.parent/suite/'metrics.json').exists() for suite in SUITES):
        assert all(read(dest.parent/suite/'protocol.json')['step']['sha256']==meta['sha256'] for suite in SUITES)
        write(dest.parent/'handoff-manifest.json',dict(protocol=PROTOCOL,checkpoint=meta['path'],
                                                      checkpoint_sha256=meta['sha256']))


def aggregate_turns(rows):
    return dict(n=len(rows),passed=sum(r['passed'] for r in rows),fall=sum(r['fall'] for r in rows),
        terminal=sum(r['terminal'] for r in rows),side_flip=sum(r['side_flip'] for r in rows),
        failures=dict(Counter(x for r in rows for x in r['reasons'])))


def checked_trace(folder,name,checks):
    path = folder/'traces'/(name+'.npz')
    assert sha(path)==checks[name]
    with np.load(path,allow_pickle=False) as arrays:
        return dict(arrays)


def verify_initial(folder,source,cases,cohort):
    with np.load(folder/'initial.npz',allow_pickle=False) as saved:
        actual,diff = audit_initial(dict(saved),source,cases,'none')
    assert actual==cohort
    return diff


def verify_case(case, trace):
    assert trace['valid'].all()
    n = len(trace['valid'])
    assert 0<n<=2000+OBSERVE
    assert trace['force'].shape==(n,10,2) and trace['gate_ms'].shape==(n,10)
    assert trace['command'].shape==(n,3)
    row = summarize(case,trace)
    start = row['switch']
    if start is not None:
        assert start<=2000 and n<=start+OBSERVE
        assert np.all(trace['clean'][start-GATE:start])
        assert np.all(trace['normal_support'][start-GATE:start])
        assert row['verified']
    elif not row['terminal']:
        assert n==2000
    if row['complete']:
        v = trace['linear_body'][-100:,0]
        w = trace['angular_body'][-100:,2]
        row['tail_vx_mae'] = float(abs(v).mean())
        row['tail_yaw_mae'] = float(abs(w).mean())
        row['shared_motion'] = metrics_verdict(vx_mae=row['tail_vx_mae'],yaw_mae=row['tail_yaw_mae'],
            horizontal_peak=row['peak'],pitch_peak=row['angle'],complete=True,parking=True)['passed']
    else:
        row['shared_motion'] = False
    return row


def assess_handoff(directory):
    folder = Path(directory)
    manifest = read(folder/'handoff-manifest.json')
    assert manifest['protocol']==PROTOCOL
    ckpt = manifest['checkpoint_sha256']
    assert sha(manifest['checkpoint'])==ckpt
    rows,summary,trace_inputs = [],{},{}
    for suite in SUITES:
        source,cases,chosen,arch = archived(suite)
        root = folder/suite
        p = read(root/'protocol.json')
        runinfo = read(root/'execution.json')
        assert p['suite']==suite and p['factor']=='none' and p['backend']=='mujoco_warp_gpu'
        assert p['optimizer_updates']==runinfo['optimizer_updates']==0 and not runinfo['capacity_overflow']
        assert p['walk']['sha256']==WALK4400_SHA and p['step']['sha256']==ckpt
        assert (p['gate_ticks'],p['walk_ticks'],p['ramp_ticks'])==(GATE,OBSERVE,RAMP)
        assert p['samples']==[cases[i] for i in chosen] and p['cohort']==arch['cohort_sha256']
        trace_inputs[suite] = p['cohort']
        verify_initial(root,source,cases,p['cohort'])
        if suite in ('red','blue'):
            assert read(root/'field.json')==read(source.parent/'field.json')
        if suite in ('refit','red','blue'):
            assert read(root/'plant.json')==read(source.parent/'plant.json')
        table = read(root/'metrics.json')
        assert len(table['rows'])==len(chosen)
        for i,saved in zip(chosen,table['rows'],strict=True):
            case = cases[i]
            t = checked_trace(root,case['id'],table['trace_sha256'])
            r = verify_case(case,t)
            assert all(r[k]==saved[k] for k in saved if k!='previously_crossed')
            group = suite
            if suite=='extra':
                group = 'wait' if case['wait'] else 'speed_'+str(case['speed'])
            r.update(sample_id=suite+'_'+case['id'],suite=group,passed=r['research'] and r['shared_motion'],
                trajectory_sha256=table['trace_sha256'][case['id']],previously_crossed=saved['previously_crossed'])
            rows.append(r)
        assert runinfo['handoffs_verified']==sum(r['switched'] for r in table['rows'])
    for key in ('nominal','wait','speed_1.3','speed_1.7','refit','dr','red','blue'):
        group = [r for r in rows if r['suite']==key]
        assert len(group)==(150 if key=='dr' else 15)
        summary[key] = aggregate(group)
    root = folder/'turns'
    t = read(root/'protocol.json')
    assert t['backend']=='mujoco_warp_gpu' and t['step']['sha256']==ckpt and not t['optimizer_updates']
    source,cases,_,arch = archived('nominal')
    assert t['cohort']==arch['cohort_sha256'] and t['cases']==[c for c in cases if c['group'] in ('spin','turn')]
    verify_initial(root,source,cases,t['cohort'])
    data = read(root/'metrics.json')
    turn_rows = []
    for c in t['cases']:
        trace = checked_trace(root,c['id'],data['trace_sha256'])
        r = assess(c,trace,700)
        r.update(suite='turns',sample_id='turns_'+c['id'],trajectory_sha256=data['trace_sha256'][c['id']])
        turn_rows.append(r)
    assert len(turn_rows)==16
    summary['turns'] = aggregate_turns(turn_rows)
    rows.extend(turn_rows)
    report = envelope(TASK,folder,rows,{'step_up','parking','turn','forward','handoff'},True,
        details=dict(protocol=PROTOCOL,checkpoint_sha256=ckpt,walk_sha256=WALK4400_SHA,groups=summary,
            per_case='research plus common motion for the handoff; see practical and research separately',
            scope='Step climbs only. Walk parks. Backward driving, low flat restart and get-up are not requested.'))
    # 上台协议将倒车明确列为不适用，保留其余缺测判据。
    report['missing_capabilities'] = [k for k in report['missing_capabilities'] if k!='backward']
    report['not_applicable'] = ['backward','flat_restart','stand_up']
    report['technical_thresholds_met'] = all(r['passed'] for r in rows)
    report['cohort_sha256'] = hashlib.sha256(json.dumps([PROTOCOL,trace_inputs],sort_keys=True).encode()).hexdigest()
    report['evaluator_sources'][str(Path(__file__).resolve())] = sha(__file__)
    report['evaluator_sources']['eval_handoff.py'] = sha(Path(__file__).with_name('eval_handoff.py'))
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with patch('torch.optim.Adam.step',side_effect=AssertionError('No learning in validation')):
        turns(args)
