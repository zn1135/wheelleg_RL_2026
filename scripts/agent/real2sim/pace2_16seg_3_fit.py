"""Two-seed bounded, fit-only GPU identification and armature sensitivity profiling."""

import argparse
import copy
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from scripts.agent.real2sim.pace2_16seg_2_baseline import baselines, replay, save, setup, strictly_valid
from scripts.agent.real2sim.pace2_16seg_common import AXES, OUT, load_json, segments, sha, write_json


SEEDS=(20261206,20261207)
SEARCH_SECONDS=17.
A_NAMES=(*(f'friction_{a}' for a in AXES),'damping_front','damping_rear','extra_pure_delay_ms')
A_LO=np.array([.1]*4+[0.,0.,-2.]); A_HI=np.array([3.5]*4+[2.,2.,5.])
A_START=np.array([1.2,1.2,1.4,1.2,.12,.12,0.])


def short(log):
    stop=int(np.searchsorted(log['t'],SEARCH_SECONDS))
    return {k:(v[:stop] if isinstance(v,np.ndarray) and len(v.shape) and len(v)==len(log['t']) else v) for k,v in log.items()}


def candidate_a(x,base,name):
    return dict(base,name=name,friction=x[:4].tolist(),damping=np.tile(x[4:6],2).tolist(),
                delay_ms=np.maximum(0.,np.asarray(base['delay_ms'])+x[6]).tolist())


def candidate_b(x,base,active,name):
    result=copy.deepcopy(base);result['name']=name
    spring=result['spring'];spring['bias']=x[:2].tolist()
    spring['damping']=(np.asarray(spring['damping'])*x[2:4]).tolist()
    for i,v in zip(active,x[4:]):
        result['armature'][i]=float(v)
    return result


def objective(log,trace,diag):
    t=log['t']; lo=(t>=5)&(t<25); axis=log['axis_id']
    delta=np.degrees(trace['q']-log['q_model']); rms=lambda a:float(np.sqrt(np.mean(np.square(a))))
    if not all(np.isfinite(trace[k]).all() for k in ('q','request','applied','length')):
        return 1e7
    req=rms(trace['request']-log['request_model']); fb=rms(trace['applied']-log['feedback_model'])
    length=rms(trace['length']-log['length_m'])*1000
    if log['group'].endswith('_high'):
        # The high chirp constrains dead-zone motion and drift, never a ratio to a near-zero amplitude.
        extra_pp=max(0.,float(np.degrees(np.ptp(trace['q'][lo,axis]))-np.degrees(np.ptp(log['q_model'][lo,axis]))))
        val=.60*rms(delta[lo,axis])+ .30*rms(delta)+.50*extra_pp+.08*length+.12*(req+fb)
    else:
        val=.75*rms(delta[lo,axis])+.40*rms(delta)+.08*length+.12*(req+fb)
    if not strictly_valid(diag):
        val+=100.+10.*max(0.,diag['closure_mm']-.01)+ .01*sum(diag[k] for k in ('guard_ticks','knee_limit_ticks','saturation_ticks'))
    return val


def rank_batch(model,logs,configs):
    results,ticks=replay(model,logs,configs)
    values=np.array([np.mean([objective(log,*results[i*len(logs)+j]) for j,log in enumerate(logs)]) for i in range(len(configs))])
    return values,ticks,results


def proposals(seeds,lo,hi,mid,best=None):
    proposed=[]
    for i,seed in enumerate(seeds):
        if best is None:
            raw=qmc.LatinHypercube(len(lo),seed=seed).random(7)
            proposed.append(np.vstack((mid,lo+(hi-lo)*raw)))
        else:
            rng=np.random.default_rng(seed+100)
            val=best[i]
            rows=np.clip(val+rng.normal(0.,.12,(7,len(lo)))*(hi-lo),lo,hi)
            proposed.append(np.vstack((val,rows)))
    return proposed


def search(model,logs,names,lo,hi,mid,build):
    best=None; receipts=[];ticks=0
    for generation in range(2):
        candidates=proposals(SEEDS,lo,hi,mid,best)
        configs=[build(i,x,f'{names}_seed{seed}_g{generation}_{j}') for i,seed in enumerate(SEEDS) for j,x in enumerate(candidates[i])]
        scores,steps,_=rank_batch(model,logs,configs);ticks+=steps
        matrix=scores.reshape(len(SEEDS),-1)
        best=[x[np.argmin(matrix[i])] for i,x in enumerate(candidates)]
        receipts.extend(dict(generation=generation,seed=seed,vectors=candidates[i].tolist(),loss=matrix[i].tolist(),
                             winner=best[i].tolist()) for i,seed in enumerate(SEEDS))
        print(names,generation,matrix.min(axis=1).tolist(),flush=True)
    return best,receipts,ticks


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,default=OUT)
    out=parser.parse_args().output
    stage2=load_json(out/'stage2_baseline.json');assert stage2['passed']
    stage1=load_json(out/'stage1_snr_delay.json')
    full=segments(out,split='fit')
    assert len(full)==8 and all(s['group'].startswith('fit_') for s in full)
    model=setup(out,full); truncated=[short(s) for s in full]
    base=baselines(model,stage1,include_open=False)[2]
    a,search_a,ticks=search(model,truncated,'A',A_LO,A_HI,A_START,lambda _,x,name:candidate_a(x,base,name))
    a_cfg=[candidate_a(x,base,f'A_seed{seed}') for x,seed in zip(a,SEEDS)]
    active=[i for i,a in enumerate(AXES) if sum(r['status']=='IDENTIFIABLE_MOTION' and r['driven']
                                              for r in stage1['motion'][f'fit_high_{a}'])>=2]
    b_names=['spring_bias_left_N','spring_bias_right_N','spring_C_scale_left','spring_C_scale_right',*(f'armature_{AXES[i]}' for i in active)]
    low=np.array([-80.,-80.,.20,.20]+[.005]*len(active));high=np.array([80.,80.,2.,2.]+[.09]*len(active))
    middle=np.array([0.,0.,1.,1.]+[.03159]*len(active))
    b,search_b,steps=search(model,truncated,'B',low,high,middle,lambda i,x,name:candidate_b(x,a_cfg[i],active,name));ticks+=steps
    b_cfg=[candidate_b(x,a_cfg[i],active,f'B_seed{seed}') for i,(x,seed) in enumerate(zip(b,SEEDS))]
    finalists=a_cfg+b_cfg
    val,steps,profiles=rank_batch(model,full,finalists);ticks+=steps
    final_a=copy.deepcopy(a_cfg[int(np.argmin(val[:2]))]);final_a['name']='A_frozen'
    final_b=copy.deepcopy(b_cfg[int(np.argmin(val[2:]))]);final_b['name']='B_frozen'
    # Record the full fit finalists once, with no held-out arrays opened by this stage.
    scored=save(out,'fit-traces',full,finalists,profiles,stage1)
    controls=[copy.deepcopy(final_b)]
    for j in range(4):
        for sign in (-1,1):
            p=copy.deepcopy(final_b); p['name']=f'{AXES[j]}_armature_{sign:+d}'
            p['armature'][j]=max(.001,p['armature'][j]+sign*.020)
            controls.append(p)
    _,steps,sensitivity=rank_batch(model,full,controls);ticks+=steps
    sens=[]
    for j,axis in enumerate(AXES):
        for group in ('fit_low','fit_high'):
            i=next(i for i,s in enumerate(full) if s['axis_id']==j and s['group']==group)
            log=full[i];t=log['t'];m=(t>=5)&(t<25);q=sensitivity[i][0]['q'][m,j]
            diffs=[]
            for k in (1+2*j,2+2*j):
                trial=sensitivity[k*len(full)+i][0]['q'][m,j]
                diffs.append(dict(test_armature=controls[k]['armature'][j],delta_rmse_deg=float(np.degrees(np.sqrt(np.mean((q-trial)**2))))))
            sens.append(dict(axis=axis,group=group,base_armature=final_b['armature'][j],
                             measured_sweep_pp_deg=float(np.degrees(np.ptp(log['q_model'][m,j]))),
                             simulation_baseline_error_deg=float(np.degrees(np.sqrt(np.mean((q-log['q_model'][m,j])**2)))),changes=diffs))
    valid=all(strictly_valid(row) for row in scored if row['config'] in (
              a_cfg[int(np.argmin(val[:2]))]['name'],b_cfg[int(np.argmin(val[2:]))]['name']))
    path=out/'stage3_fit_candidates.json'
    write_json(path,dict(passed=valid,backend='MuJoCo Warp CUDA',only_groups=['fit_low','fit_high'],seed=list(SEEDS),
               search_duration_s=SEARCH_SECONDS,full_fit_used_to_choose_seed=True,physics_world_steps=ticks,
               sources={group:sha(out/'handoff/paired'/group/'paired-inputs.npz') for group in ('fit_low','fit_high')},
               stage1_fit_delay_used=True,stage2_audit_sha256=sha(out/'stage2_baseline.json'),
               parameter_names_A=A_NAMES,parameter_names_B=b_names,armature_allowed_axes=[AXES[i] for i in active],
               A_search=search_a,B_search=search_b,A_vectors_by_seed=[x.tolist() for x in a],B_vectors_by_seed=[x.tolist() for x in b],
               finalists=finalists,full_fit_loss=val.tolist(),full_fit_scores=scored,frozen=[final_a,final_b],
               armature_sensitivity=sens,policy_training_updates=0))
    print('Frozen receipt SHA-256',sha(path),flush=True)
    assert valid


if __name__=='__main__':
    main()
