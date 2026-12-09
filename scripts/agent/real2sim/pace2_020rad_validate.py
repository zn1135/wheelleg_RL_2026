"""Frozen transfer validation on two reverse sweeps and both old dead-zone groups."""
import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.agent.real2sim import pace2_16seg_2_baseline as gpu
from scripts.agent.real2sim.pace2_020rad import OUT, load, load_json, motion, sha, write_json
from scripts.agent.real2sim.pace2_16seg_common import AXES

BASE=('nominal_0ms','refit180_0ms','refit180_link')
CONFIGS=(*BASE,'C1','C2')
FIELDS=('angle_rmse_deg','drift_error_deg','length_rmse_mm','request_rmse_nm','feedback_rmse_nm')


def matrix(logs, rows):
    by={(r['name'],r['config']):r for r in rows}
    summary={}
    differences=[]
    for group in dict.fromkeys(('old_'+s['group'] if s['old'] else s['group']) for s in logs):
        keys=[s['name'] for s in logs if ('old_'+s['group'] if s['old'] else s['group'])==group]
        group_summary={}
        for c in CONFIGS:
            cases=[by[s,c] for s in keys]
            bands=[b for r in cases for b in r['bands']]
            group_summary[c]=dict(axes_rmse_deg=float(np.mean([r['angle_rmse_deg'][AXES.index(r['axis'])] for r in cases])),
                 angle_4axes_deg=float(np.mean([r['angle_rmse_deg'] for r in cases])),
                 drift_deg=float(np.mean([r['drift_error_deg'] for r in cases])),
                 length_mm=float(np.mean([r['length_rmse_mm'] for r in cases])),
                 request_nm=float(np.mean([r['request_rmse_nm'] for r in cases])),
                 feedback_nm=float(np.mean([r['feedback_rmse_nm'] for r in cases])),
                 scored=sum(b['gain'] is not None for b in bands),total=len(bands),
                 gain_pass=sum(b['gain'] is not None and .8<=b['gain']<=1.2 for b in bands),
                 phase_pass=sum(b['phase_deg'] is not None and abs(b['phase_deg'])<=10. for b in bands),
                 both_pass=sum(b['passed'] is True for b in bands),max_closure_mm=max(r['closure_mm'] for r in cases),
                 integrity=all(map(gpu.strictly_valid,cases)))
        summary[group]=group_summary
        for s in keys:
            for candidate in ('C1','C2'):
                for ref in (BASE+('C1',) if candidate=='C2' else BASE):
                    a,b=by[s,ref],by[s,candidate]
                    differences.append(dict(trial=s,reference=ref,candidate=candidate,
                        deltas={k:(np.asarray(b[k])-a[k]).tolist() for k in FIELDS},
                        sweep_excursion_pp_delta_deg=b['simulated_angle_pp_deg']-a['simulated_angle_pp_deg'],
                        band_changes=[dict(reference=i,candidate=j) for i,j in zip(a['bands'],b['bands'])]))
    return summary,differences


def plot_validation(out,logs,by,group):
    fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True,layout='constrained')
    for s,panel in zip([s for s in logs if s['group']==group and not s['old']],axes):
        axis=s['axis_id']; t=s['t']; center=s['q_model'][0,axis]
        panel[0].plot(t,np.degrees(s['q_model'][:,axis]-center),c='black',lw=1.3,label='measured')
        panel[1].plot(t,s['feedback_model'][:,axis],c='black',lw=1.3,label='measured')
        for c in CONFIGS:
            folder='baselines' if c in BASE else 'validation'
            with np.load(out/folder/f"{c}__{s['name']}.npz") as raw:
                panel[0].plot(t,np.degrees(raw['q'][:,axis]-center),lw=.78,label=c)
                panel[1].plot(t,raw['applied'][:,axis],lw=.78,label=c)
        panel[0].set_ylabel(f'{AXES[axis]} angle (deg)');panel[1].set_ylabel('Torque (N m)')
        for a in panel:
            a.axvspan(5,25,alpha=.10);a.grid(alpha=.23)
    axes[0,0].legend(fontsize=7,ncols=2)
    for a in axes[-1]: a.set_xlabel('H7 elapsed (s)')
    fig.savefig(out/f'{group}_time.png',dpi=150);plt.close(fig)
    if group=='validation_high':
        fig,axes=plt.subplots(4,2,figsize=(10,9),layout='constrained')
        for i,axis in enumerate(AXES):
            for c in CONFIGS:
                bands=by[f'{group}_{axis}',c]['bands'];f=[np.mean(b['freq_hz']) for b in bands]
                axes[i,0].plot(f,[b['gain'] for b in bands],'o-',label=c)
                axes[i,1].plot(f,[b['phase_deg'] for b in bands],'o-',label=c)
            axes[i,0].axhspan(.8,1.2,alpha=.12);axes[i,1].axhspan(-10,10,alpha=.12)
            axes[i,0].set_ylabel(f'{axis} amplitude ratio');axes[i,1].set_ylabel(f'{axis} phase (deg)')
            for a in axes[i]: a.grid(alpha=.25)
        axes[0,0].legend(fontsize=7,ncols=2)
        for a in axes[-1]: a.set_xlabel('Band center (Hz)')
        fig.savefig(out/'validation_high_response.png',dpi=155);plt.close(fig)


def complex_error(row):
    bands=[b for score in row['scores'] for b in score['bands'] if b['gain'] is not None]
    return float(np.mean([abs(b['gain']*np.exp(1j*np.deg2rad(b['phase_deg']))-1.)**2 for b in bands]))


def plot_profiles(out,fit):
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    profiles=fit['inertia_profiles']
    keys=list(dict.fromkeys((r['candidate'],tuple(r['axes'])) for r in profiles))
    for ax,(name,group) in zip(axes.flat,keys):
        rows=[r for r in profiles if r['candidate']==name and tuple(r['axes'])==group]
        J=[r['armature'] for r in rows]
        for values,color,label in (([complex_error(r) for r in rows],'#135c76','band amplitude + phase'),
                                   ([r['conditional_loss'] for r in rows],'#b96f43','time-domain objective')):
            y=np.array(values)
            ax.plot(J,y/max(y.min(),1e-12),'o-',c=color,label=label)
        ax.axvline(.03159,ls='--',c='#616161',label='XML nominal')
        ax.set(title=f'{name} {"/".join(group)}',xlabel='Armature (kg m²)',ylabel='Relative loss (min = 1)')
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.savefig(out/'armature_profiles.png',dpi=155);plt.close(fig)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,default=OUT);out=p.parse_args().output
    receipt=out/'frozen_parameters.json'
    fingerprint=sha(receipt); fit=load_json(out/'stage3_fit_candidates.json')
    assert fit['passed'] and fit['frozen_sha256']==fingerprint
    frozen=load_json(receipt)['parameters']
    stage1=load_json(out/'stage1_snr_delay.json');stage2=load_json(out/'stage2_baseline.json')
    logs=load(out,'validation');old=load(out,old=True)
    model=gpu.setup(out,logs+old)
    new_values,ticks=gpu.replay(model,logs,frozen,substep_checks=True)
    rows=gpu.save(out,'validation',logs,frozen,new_values,stage1)
    rows.extend(x for x in stage2['cases'] if x['name'].startswith('validation_'))
    configs=stage2['configs']+frozen
    old_values,steps=gpu.replay(model,old,configs,substep_checks=True);ticks+=steps
    old_gate={'motion':{s['name']:motion(s) for s in old}}
    rows.extend(gpu.save(out,'old_high_validation',old,configs,old_values,old_gate))
    summary,diff=matrix(logs+old,rows)
    assert sha(receipt)==fingerprint
    paired={'fit_updates_after_freeze':0,'frozen_sha256':fingerprint,'cases':rows,'summary':summary,'all_deltas':diff,
            'gpu_world_steps':ticks,'policy_training_updates':0,
            'passed_integrity':all(gpu.strictly_valid(r) for r in rows),'motion_frequency_denominator_per_reverse':12}
    write_json(out/'stage4_validation.json',paired)
    by={(r['name'],r['config']):r for r in rows}
    for group in ('validation_low','validation_high'): plot_validation(out,logs,by,group)
    plot_profiles(out,fit)
    # Isolate the gravity component of fixture motion, never feed these results back to the fit.
    hold=[copy.copy(s) for s in logs if s['group']=='validation_high']
    for s in hold: s['gravity']=np.broadcast_to(s['gravity'][0],s['gravity'].shape).copy()
    fixed,n=gpu.replay(model,hold,frozen)
    diagnostics=[]
    for i,c in enumerate(frozen):
        for j,s in enumerate(hold):
            trace,d=fixed[i*len(hold)+j]
            score=gpu.score(s,trace,d,stage1['motion'][s['name']],c)
            ax=s['axis_id']
            diagnostics.append(dict(trial=s['name'],candidate=c['name'],
                recorded_gravity_rmse_deg=by[s['name'],c['name']]['angle_rmse_deg'][ax],
                gravity_held_at_start_rmse_deg=score['angle_rmse_deg'][ax]))
    assert sha(receipt)==fingerprint
    write_json(out/'gravity_sensitivity.json',dict(scope='Only gravity direction changed; base translational/angular inertia not modeled',
        rows=diagnostics,gpu_world_steps=n,policy_training_updates=0))
    print(summary,flush=True)
    assert paired['passed_integrity']


if __name__=='__main__':
    main()
