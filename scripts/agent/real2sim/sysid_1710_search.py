"""Unseen-log guarded Stage 1 and Stage 2 searches for the 17.10 kg plant."""
import json
import math
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import qmc
import torch

from scripts.agent.real2sim import validate_three_real_logs_closed_loop as ref
from scripts.agent.real2sim.sysid_1710_actuator import OUT, IN, FIT, HOLD, load, h1, validate_drive
from scripts.agent.real2sim.sysid_1710_replay import DEFAULT, BASELINE, DRIVE_ONLY, IdentReplay, centered_inertia

COM=('com_x','com_y','com_z','Ixx','Iyy')
IMU=('imu_pitch','imu_roll')
BOUNDS=dict(com_x=(-.05,.06),com_y=(-.025,.025),com_z=(-.08,.08),Ixx=(.6,1.8),Iyy=(.6,1.8),
            imu_pitch=(-3.,3.),imu_roll=(-3.,3.))
METRICS=('hip_deg','roll_pitch_deg','leg_mm','wheel_speed_rad_s','hip_torque_nm')
SEEDS=(2710,8623)
BATCH=24
LOGS=tuple(FIT)
HUGE=1000000.


def rms(x):
    x=[i for i in x if i is not None]
    return float(np.sqrt(np.mean(np.square(x)))) if x else None


def gain_pair(t,torque,gyro,hz):
    return [h1(t,torque[:,j]+torque[:,j+2],gyro,hz) for j in (0,1)]


class Data:
    def __init__(self,split):
        self.split=split
        self.rows={}
        whitelist=FIT if split=='fit' else HOLD
        guard=OUT/'frozen-final.json'
        assert split=='fit' or guard.is_file(),'HOLDOUT locked until the final combined plant is frozen'
        for log in whitelist:
            d,ww=load(log,split)
            windows=list(ww.values())
            real=[ref.real_samples(d,w) for w in windows]
            self.rows[log]=(d,windows,real)
        self.drive=ref.read(OUT/'actuator-fit-frozen.json')['front_rear_params_ms']
        self.policies={}
        self.proof_log=[]
        self.start_params=None
        self.holdout_predictions={}

    def evaluate(self,candidates,logs,retain=False):
        assert set(logs)<=set(self.rows)
        if self.split=='holdout':
            assert [c['name'] for c in candidates]==['mass1710_refit180_full','drive_only','S1-A','S1-B','S2-contact']
        out={c['name']:{} for c in candidates}
        for log in logs:
            if log not in self.policies:
                pol,meta=ref.load_policy(ref.weight(ref.SOURCE_POLICY[log]),'cuda:0')
                self.policies[log]=(pol.requires_grad_(False),meta)
            pol,meta=self.policies[log]
            d,windows,real=self.rows[log]
            hz=10.5 if log=='log3' else 9.3
            env=IdentReplay(d,windows,candidates,pol,meta['control'],log!='log3',self.drive)
            if self.start_params is None:
                self.start_params=(env.model.body_inertia[env.base]*1.400365976445488,env.model.body_iquat[env.base].copy())
            result,status,proof=env.simulation(receipt=retain)
            self.proof_log.append(dict(log=log,windows=[w['id'] for w in windows],candidates=len(candidates),proof=proof))
            if retain:
                kept={}
            for i,model in enumerate(candidates):
                per={}
                tarmac=[]
                for j,(w,r) in enumerate(zip(windows,real,strict=True)):
                    if status[i,j]:
                        per[w['id']]=dict(failed_warp=int(status[i,j]))
                        continue
                    y=result[:len(r['gyro']),i,j]
                    assert np.isfinite(y).all()
                    e=ref.errors(r,y)
                    tarmac.append(e)
                    t=r['time_us']
                    m=ref.spectrum(y[:,14]); rr=ref.spectrum(r['gyro'][:,0])
                    pair=gain_pair(t,y[:,19:23],y[:,14],hz)
                    actual=gain_pair(t,r['hip_applied'],r['gyro'][:,0],hz)
                    per[w['id']]=dict(**ref.pool(e),simulation_gyro=m,measured_gyro=rr,gyro_transfer_hz=hz,
                       simulated_gain=pair,measured_gain=actual,fall=ref.falls(y))
                    if retain:
                        kept[model['name'],w['id']]=(y[:,14].copy(),r['gyro'][:,0].copy(),t.copy())
                pooled=ref.pool({k:np.concatenate([x[k] for x in tarmac],axis=0)
                                  for k in tarmac[0]}) if len(tarmac)==len(windows) else None
                out[model['name']][log]=dict(pooled=pooled,windows=per,
                    falls=sum(w.get('fall',0) for w in per.values()),gpu_bad_worlds=int((status[i]!=0).sum()))
            if retain:
                self.holdout_predictions[log]=kept
            del env
        return out

    def batch(self,candidates,logs,inputs,objective):
        valid=[];rank=[]
        for entry in candidates:
            try:
                centered_inertia(entry['physical'],*self.start_params)
            except ValueError:
                rank.append(dict(**entry,loss=HUGE,status='invalid inertia',scores=None))
            else:
                valid.append(entry)
        for j in range(0,len(valid),BATCH):
            batch=valid[j:j+BATCH]
            data=self.evaluate(batch,logs)
            for row in batch:
                metrics=data[row['name']]
                loss=objective(metrics,inputs)
                rank.append(dict(**row,loss=float(loss),scores=metrics,status='scored' if loss<HUGE else 'invalid GPU path'))
            print(self.split,logs,'batch',j,'count',len(batch),'current loss',round(min(x['loss'] for x in rank),4),flush=True)
        return rank


def regular(metrics,base):
    if any(r['pooled'] is None for r in metrics.values()):
        return HUGE
    ratios=[rms(x['pooled'][m])/max(rms(base[log]['pooled'][m]),1e-7)
            for log,x in metrics.items() for m in METRICS]
    return np.mean(ratios)+sum(r['falls'] for r in metrics.values())*.25


def spectral(metrics,base):
    r=regular(metrics,base)
    if r>=HUGE:
        return HUGE
    fit=[metrics['log2']['windows'][k] for k in ('height_early','height_main')]
    def power(x):
        a=x['simulation_gyro']['power_8_13']; b=x['measured_gyro']['power_8_13']
        return abs(math.log10(max(a,1e-12)/max(b,1e-12)))
    def gain(x):
        e=[]
        for a,b in zip(x['simulated_gain'],x['measured_gain'],strict=True):
            e.append(abs(math.log10(max(a['gain'],1e-6)/max(b['gain'],1e-6)))+
                     .5*max(0.,.7-a['coherence']))
        return np.mean(e)
    return .50*r+.35*np.mean([power(x)/5. for x in fit])+.15*np.mean([gain(x) for x in fit])


def vector(bounds,point,keys,default=DEFAULT):
    p=dict(default)
    for k,n in zip(keys,point,strict=True):
        lo,hi=bounds[k]
        p[k]=float(lo+(hi-lo)*n)
    return p


def unit(bounds,physical,keys):
    return np.array([(physical[k]-bounds[k][0])/(bounds[k][1]-bounds[k][0]) for k in keys])


def entry(name,p):
    return dict(name=name,physical=p,drive=True)


def top(rows):
    value=min(rows,key=lambda r:r['loss'])
    assert value['loss']<HUGE
    return value


def converge(e,base):
    runs={(variant,seed):[] for variant in ('S1-A','S1-B') for seed in SEEDS}
    coords={'S1-A':COM,'S1-B':COM+IMU}
    generators={k:np.random.default_rng(k[1]) for k in runs}
    for generation,width in enumerate((None,.22,.10,.044)):
        batch=[];keys_by_id={}
        for (variant,seed),trials in runs.items():
            keys=coords[variant]
            if generation==0:
                points=qmc.LatinHypercube(len(keys),seed=seed).random(16)
                points[0]=unit(BOUNDS,DEFAULT,keys)
            else:
                axis=unit(BOUNDS,top(trials)['physical'],keys)
                draw=generators[variant,seed].normal(size=(10,len(axis)))
                points=np.clip(axis+width*draw,0.,1.)
            for j,p in enumerate(points):
                name=f'{variant}-{seed}-{generation}-{j}'
                batch.append(entry(name,vector(BOUNDS,p,keys)))
                keys_by_id[name]=(variant,seed)
        result=e.batch(batch,LOGS,base,regular)
        for row in result:
            runs[keys_by_id[row['name']]].append(row)
        out={f'{variant}-{seed}':top(rows) for (variant,seed),rows in runs.items()}
        ref.write_json(OUT/'stage1-fit-progress.json',dict(generation=generation,winners=out))
    winners={variant:min((top(runs[variant,seed]) for seed in SEEDS),key=lambda x:x['loss'])
             for variant in coords}
    ranked={f'{variant}-{seed}':rows for (variant,seed),rows in runs.items()}
    return winners,ranked


def confounding(rows,winner,ev,base):
    scored=[r for r in rows if r['loss']<HUGE]
    scored.sort(key=lambda r:r['loss'])
    nearby=[r for r in scored if r['loss']<=winner['loss']+.05]
    sub=np.array([[r['physical']['com_x'],r['physical']['imu_pitch']] for r in nearby])
    corr=float(np.corrcoef(sub.T)[0,1]) if len(sub)>=3 and (sub.std(axis=0)>0).all() else None
    center=winner['physical']
    lo_x,hi_x=BOUNDS['com_x'];lo_p,hi_p=BOUNDS['imu_pitch']
    xs=np.unique(np.clip(center['com_x']+np.array([-.012,0.,.012]),lo_x,hi_x))
    ps=np.unique(np.clip(center['imu_pitch']+np.array([-.8,0.,.8]),lo_p,hi_p))
    candidates=[entry(f'profile-{i}-{j}',center|dict(com_x=float(x),imu_pitch=float(p)))
                for i,x in enumerate(xs) for j,p in enumerate(ps)]
    diagnostic=ev.batch(candidates,LOGS,base,regular)
    return dict(near_best_threshold_absolute_loss=.05,near_best_candidate_count=len(nearby),
                near_best_com_x_imu_pitch_pearson=corr,
                fixed_parameter_profile=[dict(com_x=r['physical']['com_x'],imu_pitch=r['physical']['imu_pitch'],
                                              fit_loss=r['loss']) for r in diagnostic],
                interpretation='search-sample correlation, not confidence interval; profile never changes winner')


def contact(e,base,starting):
    bounds={'k':(math.log(1500.),math.log(30000.)), 'b':(math.log(10.),math.log(400.)), 'Ixx':(.4,1.5)}
    keys=tuple(bounds)
    rng=np.random.default_rng(42110)
    trials=[]
    for gen in range(3):
        coords={}
        if gen==0:
            # Log-uniform independent contact sweep; add deterministic endpoints.
            u=qmc.LatinHypercube(3,seed=42110).random(24)
            endpoints=np.array([[a,b,c] for a in (0.,1.) for b in (0.,1.) for c in (0.,1.)])
            u=np.concatenate((u,endpoints))
        else:
            best=top(trials)['physical']
            lat=unit(bounds,dict(k=math.log(best['k']),b=math.log(best['b']),Ixx=best['Ixx']),keys)
            u=np.clip(lat+(0.18 if gen==1 else .065)*rng.normal(size=(16,len(lat))),0.,1.)
        for i,vec in enumerate(u):
            x=vector(bounds,vec,keys,starting)
            x.update(k=math.exp(x['k']),b=math.exp(x['b']))
            row=entry(f'S2-{gen}-{i}',x)
            coords[row['name']]=row
        trials.extend(e.batch(list(coords.values()),('log2',),base,spectral))
        ref.write_json(OUT/'stage2-fit-progress.json',dict(generation=gen,winner=top(trials)))
    return top(trials),trials


def commit_frozen(ev,base):
    winners,trials=converge(ev,base)
    s1={'candidates':[BASELINE,DRIVE_ONLY]+[entry(k,v['physical']) for k,v in winners.items()],
        'cross_seed_best':{k:top(v) for k,v in trials.items()},'fit_winners':winners}
    s1['com_x_imu_pitch_profile']=confounding([row for key,arr in trials.items() if key.startswith('S1-B') for row in arr],
                                             winners['S1-B'],ev,base)
    s1['fit_ranked_candidates']=trials
    best=min(winners,key=lambda k:winners[k]['loss'])
    s1['S2_parent_selected_by_fit_only']=best
    ref.write_json(OUT/'stage1-fit-frozen.json',s1)
    best2,trials2=contact(ev,base,winners[best]['physical'])
    frozen=dict(candidates=s1['candidates']+[entry('S2-contact',best2['physical'])],
        stage2_best_fit=best2,stage2_scans=trials2,S2_parent=best,
        fit_only=FIT,holdout=HOLD,
        pure_delay_and_time_constant_ms=ev.drive,policy_training_updates=0)
    ref.write_json(OUT/'frozen-final.json',frozen)
    return frozen


def main():
    torch.set_num_threads(1)
    assert OUT.is_dir() and not (OUT/'frozen-final.json').exists()
    state=ref.snapshot()
    assert state['branch']=='26_wheelleg'
    ref.write_json(OUT/'workspace-before.json',state)
    ref.write_json(OUT/'split-matrix.json',dict(fit=FIT,holdout=HOLD,
                     boundary_rule='short FIT clips hold their last command during padded simulator suffix only',
                     input_digest={k:ref.digest(IN/k) for k in ('stage0_windows.json','log1-normalized.npz','log2-normalized.npz','log3-normalized.npz')}))
    with patch('torch.optim.Adam.step',side_effect=AssertionError('No training update in system identification')) as guard:
        ev=Data('fit')
        base=ev.evaluate([BASELINE,DRIVE_ONLY],LOGS,retain=True)[BASELINE['name']]
        ref.write_json(OUT/'fit-baseline.json',base)
        frozen=commit_frozen(ev,base)
        ref.write_json(OUT/'fit-physics-receipts.json',ev.proof_log)
        assert guard.call_count==0
    print('FIT FROZEN. No HOLDOUT trajectory has been evaluated.',flush=True)


if __name__=='__main__':
    main()
