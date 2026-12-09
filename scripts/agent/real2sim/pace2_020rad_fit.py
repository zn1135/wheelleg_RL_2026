"""Fit-only multi-start GPU identification and conditional inertia profiles."""
import argparse
import copy
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from scripts.agent.real2sim import pace2_16seg_2_baseline as gpu
from scripts.agent.real2sim.pace2_020rad import OUT, load, sha, load_json, write_json
from scripts.agent.real2sim.pace2_16seg_common import AXES

SEEDS=(20261206,20261207,20261208)
GRID=(.005,.0125,.02,.03159,.045,.065,.08,.10)
NAMES={'C1':('J_front','J_rear','D_front','D_rear',*(f'F_{a}' for a in AXES)),
       'C2':(*(f'J_{a}' for a in AXES),*(f'D_{a}' for a in AXES),*(f'F_{a}' for a in AXES),
             'spring_bias_L','spring_bias_R','spring_C_factor_L','spring_C_factor_R')}
LIMITS={
    'C1':([.005]*2+[0.]*2+[0.]*4,[.10]*2+[5.]*2+[3.5]*4),
    'C2':([.005]*4+[0.]*4+[0.]*4+[-70.]*2+[.25]*2,[.10]*4+[5.]*4+[3.5]*4+[70.]*2+[2.]*2),
}


def build(kind,z,base,name):
    lo,hi=np.asarray(LIMITS[kind]); x=lo+(hi-lo)*z
    c=copy.deepcopy(base); c['name']=name
    if kind=='C1':
        c.update(armature=np.tile(x[:2],2).tolist(),damping=np.tile(x[2:4],2).tolist(),friction=x[4:8].tolist())
    else:
        c.update(armature=x[:4].tolist(),damping=x[4:8].tolist(),friction=x[8:12].tolist())
        c['spring']['bias']=x[12:14].tolist()
        c['spring']['damping']=(np.asarray(base['spring']['damping'])*x[14:16]).tolist()
    return c


def initial(kind,c1=None):
    if kind=='C1': y=np.array([.03159]*2+[.3]*2+[1.3,1.3,1.25,1.10])
    else: y=np.r_[c1['armature'],c1['damping'],c1['friction'],0.,0.,1.,1.]
    lo,hi=np.asarray(LIMITS[kind])
    return (y-lo)/(hi-lo)


def windows(logs):
    shots=[]
    for log in logs:
        starts=(6.,14.,20.) if log['group']=='fit_high' else (0.,8.,17.)
        for start in starts:
            k=int(np.searchsorted(log['t'],start))
            span=slice(k,k+1751)
            shot={name:(v[span] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(log['t']) else v)
                  for name,v in log.items()}
            shot['name']=f"{log['name']}@{start:g}"
            shots.append(shot)
    return shots


def residual(s,t,discard=.15):
    mask=np.flatnonzero(s['t']>=s['t'][0]+discard)[::25]
    axis=s['axis_id']
    q=np.degrees(t['q'][mask]-s['q_model'][mask])
    weights=np.full(4,.34);weights[axis]=1.
    if s['group']=='fit_high': weights*=1.2
    request=(t['request'][mask]-s['request_model'][mask])*.24
    feedback=(t['applied'][mask]-s['feedback_model'][mask])*.24
    length=(t['length'][mask]-s['length_m'][mask])*1000*.16
    return np.r_[(q*weights).ravel(),request.ravel(),feedback.ravel(),length.ravel()]/np.sqrt(len(mask))


def objective_batch(model,logs,configs,substeps=False):
    values=[]; ls=[]; results=[]; ticks=0
    max_configs=max(1,540//len(logs))
    for k in range(0,len(configs),max_configs):
        subset=configs[k:k+max_configs]
        part,steps=gpu.replay(model,logs,subset,substep_checks=substeps)
        ticks+=steps
        for i,c in enumerate(subset):
            rows=part[i*len(logs):(i+1)*len(logs)]
            errs=np.concatenate([residual(s,t) for s,(t,d) in zip(logs,rows)])/np.sqrt(len(logs))
            errs=np.nan_to_num(errs,nan=100.,posinf=100.,neginf=-100.)
            fail=sum(not gpu.strictly_valid(d) for _,d in rows)
            values.append(errs);ls.append(float(np.dot(errs,errs)+100*fail))
        results.extend(part)
    return np.array(ls),values,results,ticks


def search(kind,model,shots,base,starts):
    traces=[]
    best=[z.copy() for z in starts];ticks=0
    for epoch in range(3):
        all_z=[]; differences=[]
        length=len(best[0])
        for x in best:
            sign=np.where(x>.90,-1.,1.)
            dx=sign*(.045 if epoch==0 else .025)
            samples=np.vstack((x,x+np.diag(dx))).clip(0.,1.)
            differences.append(np.diag(samples[1:]-x).copy())
            all_z.extend(samples)
        configs=[build(kind,z,base,f'{kind}_probe{i}') for i,z in enumerate(all_z)]
        loss,r,_,n=objective_batch(model,shots,configs);ticks+=n
        trial_z=[]
        for i,x in enumerate(best):
            s=i*(length+1); start=r[s]
            J=((np.array(r[s+1:s+length+1])-start)/differences[i][:,None]).T
            # Bounded local model with trust region and damping to reduce correlated steps.
            rad=.22 if epoch==0 else .13
            damping=.13*np.median(np.linalg.norm(J,axis=0))
            step=lsq_linear(np.vstack((J,np.eye(length)*max(damping,1e-4))),np.r_[-start,np.zeros(length)],
                           bounds=(np.maximum(-x,-rad)-1e-10,np.minimum(1.-x,rad)+1e-10)).x
            trial_z.extend((x,(x+.5*step).clip(0.,1.),(x+step).clip(0.,1.)))
        cand=[build(kind,z,base,f'{kind}_candidate{i}') for i,z in enumerate(trial_z)]
        scores,_,_,n=objective_batch(model,shots,cand);ticks+=n
        for i in range(len(best)):
            j=i*3+int(np.argmin(scores[i*3:i*3+3]));best[i]=trial_z[j]
            traces.append(dict(seed=SEEDS[i],iteration=epoch,initial_loss=float(loss[i*(length+1)]),
                               tried=scores[i*3:i*3+3].tolist(),best=float(scores[j]),normalized=best[i].tolist()))
        print(kind,'iteration',epoch,[r['best'] for r in traces[-3:]],flush=True)
    return [build(kind,z,base,f'{kind}_seed{seed}') for z,seed in zip(best,SEEDS)],traces,ticks


def profile(model,logs,frozen,stage1):
    hi=[s for s in logs if s['group']=='fit_high']
    configs=[]; descriptors=[]
    for c in frozen:
        blocks=((0,2),(1,3)) if c['name']=='C1' else ((0,),(1,),(2,),(3,))
        for block in blocks:
            for j in sorted(set(GRID+(c['armature'][block[0]],))):
                row=copy.deepcopy(c)
                row['name']=f"scan_{len(configs):02d}"
                for axis in block: row['armature'][axis]=j
                configs.append(row);descriptors.append((c['name'],block,j))
    costs,_,values,ticks=objective_batch(model,hi,configs)
    profiles=[]
    for i,(name,axes,J) in enumerate(descriptors):
        scores=[]
        for axis in axes:
            s=hi[axis]; trace,d=values[i*4+axis]
            score=gpu.score(s,trace,d,stage1['motion'][s['name']],configs[i])
            scores.append(dict(axis=AXES[axis],angle_rmse_deg=score['sweep_rmse_axis_deg'],bands=score['bands']))
        profiles.append(dict(candidate=name,axes=[AXES[a] for a in axes],armature=J,conditional_loss=float(costs[i]),scores=scores))
    return profiles,ticks


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,default=OUT);out=p.parse_args().output
    stage1=load_json(out/'stage1_snr_delay.json');assert stage1['usable_bands']['fit_high']==12
    stage2=load_json(out/'stage2_baseline.json');assert stage2['passed']
    logs=load(out,split='fit'); assert len(logs)==8 and not any(s['old'] for s in logs)
    model=gpu.setup(out,logs)
    shots=windows(logs); model_shots=gpu.setup(out,shots)
    base=stage2['configs'][2]
    rng=[np.random.default_rng(seed) for seed in SEEDS]
    start=[(initial('C1')+r.normal(0,.06,8)).clip(.01,.99) for r in rng]
    c1,h1,ticks=search('C1',model_shots,shots,base,start)
    start=[(initial('C2',c)+r.normal(0,.04,16)).clip(.01,.99) for r,c in zip(rng,c1)]
    c2,h2,n=search('C2',model_shots,shots,base,start);ticks+=n
    finalists=c1+c2
    scores,_,values,n=objective_batch(model,logs,finalists,substeps=True);ticks+=n
    i=int(np.argmin(scores[:3]));j=3+int(np.argmin(scores[3:]))
    frozen=[dict(finalists[i],name='C1'),dict(finalists[j],name='C2')]
    fit_metrics=gpu.save(out,'fit_finalists',logs,finalists,values,stage1)
    assert all(gpu.strictly_valid(r) for r in fit_metrics if r['config'] in (finalists[i]['name'],finalists[j]['name']))
    path=out/'stage3_fit_candidates.json'
    receipt=dict(passed=True,seeds=SEEDS,parameters=NAMES,bounds=LIMITS,search_history=h1+h2,
                 fit_window_lengths_s=3.5,fit_keys=[s['name'] for s in logs],
                 fit_inputs={g:sha(out/'handoff/paired'/g/'paired-inputs.npz') for g in ('fit_low','fit_high')},
                 finalist_fit_loss=scores.tolist(),finalists=finalists,frozen=frozen,fit_metrics=fit_metrics,
                 fit_high_link_fixed=True,fit_selection='bounded finite difference Gauss-Newton on recorded-start fit windows; select by all 30s fit runs only',
                 gpu_world_steps=ticks,policy_training_updates=0)
    write_json(out/'frozen_parameters.json',dict(parameters=frozen,restricted_to_fit=True))
    profiles,n=profile(model,logs,frozen,stage1); ticks+=n
    receipt.update(inertia_profiles=profiles,inertia_profile_scope='one group or axis changed, nuisance parameters fixed; not a statistical confidence interval',
                   gpu_world_steps=ticks,frozen_sha256=sha(out/'frozen_parameters.json'))
    write_json(path,receipt)
    print('Final fit-only scores',scores.tolist(),flush=True)


if __name__=='__main__':
    main()
