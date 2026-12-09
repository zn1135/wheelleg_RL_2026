"""Frozen reverse-sweep validation, per-axis deltas and reproducible figures."""

import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.agent.real2sim.pace2_16seg_1_snr_and_delay import harmonic, window
from scripts.agent.real2sim.pace2_16seg_2_baseline import replay, save, setup, strictly_valid
from scripts.agent.real2sim.pace2_16seg_common import AXES, OUT, chirp, load_json, segments, sha, write_json


BASE = ('nominal_0ms','refit180_0ms','refit180_stage1delay')
FROZEN = ('A_frozen','B_frozen')
COLORS = dict(zip((*BASE,*FROZEN),('#697689','#bd8259','#ae5b90','#167c92','#07483e')))
METRICS = ('angle_rmse_deg','drift_error_deg','length_rmse_mm','request_rmse_nm','feedback_rmse_nm')


def dictionary(rows):
    return {(r['name'],r['config']):r for r in rows}


def differences(logs,rows):
    by=dictionary(rows);result=[]
    for log in logs:
        n=log['name']
        for frozen in FROZEN:
            for reference in BASE:
                r,c=by[n,reference],by[n,frozen]; values={}
                for key in METRICS:
                    delta=np.array(c[key])-np.array(r[key])
                    names=('left','right') if len(delta)==2 else AXES
                    values[key]={axis:dict(reference=float(a),candidate=float(b),delta=float(d),
                        verdict='improved' if d< -1e-6 else 'regressed' if d>1e-6 else 'equal')
                        for axis,a,b,d in zip(names,r[key],c[key],delta)}
                bands=[]
                for rb,cb in zip(r['bands'],c['bands']):
                    bands.append(dict(freq_hz=cb['freq_hz'],status=cb['status'],before=rb,after=cb))
                result.append(dict(trial=n,reference=reference,candidate=frozen,metrics=values,bands=bands))
    return result


def aggregate(logs,rows):
    by=dictionary(rows);output={}
    for group in ('validation_low','validation_high'):
        names=[s['name'] for s in logs if s['group']==group]
        output[group]={}
        for config in (*BASE,*FROZEN):
            group_rows=[by[n,config] for n in names]
            bins=[b for row in group_rows for b in row['bands']]
            output[group][config]=dict(
                active_angle_rmse_deg=float(np.mean([r['angle_rmse_deg'][AXES.index(r['axis'])] for r in group_rows])),
                angle_all_axes_rmse_mean_deg=float(np.mean([r['angle_rmse_deg'] for r in group_rows])),
                drift_all_axes_abs_mean_deg=float(np.mean([r['drift_error_deg'] for r in group_rows])),
                length_rmse_mean_mm=float(np.mean([r['length_rmse_mm'] for r in group_rows])),
                request_mean_rmse_nm=float(np.mean([r['request_rmse_nm'] for r in group_rows])),
                feedback_mean_rmse_nm=float(np.mean([r['feedback_rmse_nm'] for r in group_rows])),
                bins_passed=sum(b['passed'] is True for b in bins),
                bins_scored=sum(b['passed'] is not None for b in bins),
                gain_passed=sum(b['gain'] is not None and .8<=b['gain']<=1.2 for b in bins),
                phase_passed=sum(b['phase_deg'] is not None and abs(b['phase_deg'])<=10. for b in bins),
                closure_max_mm=max(r['closure_mm'] for r in group_rows))
    return output


def plots(out,logs,rows,fit,stage1):
    low=[s for s in logs if s['group']=='validation_low']
    by=dictionary(rows)
    fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True,layout='constrained')
    for log,panel in zip(low,axes):
        axis=log['axis_id'];t=log['t'];center=log['q_model'][0,axis]
        panel[0].plot(t,np.degrees(log['q_model'][:,axis]-center),color='black',lw=1.1,label='measured')
        panel[1].plot(t,log['feedback_model'][:,axis],color='black',lw=1.1,label='measured feedback')
        for name in (*BASE,*FROZEN):
            with np.load(out/'validation-traces'/f"{name}__{log['name']}.npz") as diag:
                panel[0].plot(t,np.degrees(diag['q'][:,axis]-center),color=COLORS[name],lw=.8,label=name)
                panel[1].plot(t,diag['applied'][:,axis],color=COLORS[name],lw=.8,label=name)
        panel[0].set_ylabel(f'{AXES[axis]} angle (deg)');panel[1].set_ylabel('Shaft torque (N m)')
        for ax in panel:
            ax.axvspan(5.,25.,color='#cbd4e1',alpha=.16,zorder=-2);ax.grid(alpha=.2)
    axes[0,0].legend(ncols=2,fontsize=7);axes[0,1].legend(ncols=2,fontsize=7)
    axes[-1,0].set_xlabel('H7 elapsed (s)');axes[-1,1].set_xlabel('H7 elapsed (s)')
    fig.savefig(out/'validation_low_time.png',dpi=165);plt.close(fig)

    fit_rows=dictionary(fit['full_fit_scores'])
    best_indices=[int(np.argmin(fit['full_fit_loss'][:2])),2+int(np.argmin(fit['full_fit_loss'][2:]))]
    bnames=[fit['finalists'][i]['name'] for i in best_indices]
    old=dictionary(load_json(out/'stage2_baseline.json')['cases'])
    fig,panels=plt.subplots(1,2,figsize=(12,4.3),layout='constrained',sharey=True)
    for group,ax in zip(('fit_high','validation_high'),panels):
        names=[f'{group}_{axis}' for axis in AXES]
        use={**old,**fit_rows,**by}; keys=list(FROZEN if group.startswith('validation') else bnames)
        x=np.arange(4); w=.18
        ax.bar(x-.27,[old[n,'nominal_0ms']['measured_angle_pp_deg'] for n in names],w,color='#161c20',label='measured')
        for offset,key,label in ((-.09,'refit180_stage1delay','refit180 + chain'),(.09,keys[0],'A'),(.27,keys[1],'B')):
            ax.bar(x+offset,[use[n,key]['simulated_angle_pp_deg'] for n in names],w,label=label)
        ax.set_xticks(x,AXES);ax.set_yscale('log');ax.set_title(group);ax.grid(axis='y',alpha=.28)
        ax.set_ylabel('Sweep excursion, peak-to-peak (deg)');ax.legend(fontsize=7)
    fig.savefig(out/'high_deadzone_excursions.png',dpi=165);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    for axis,ax in zip(AXES,axes.flat):
        for row in stage1['active_trace_delay']:
            if row['axis']!=axis:
                continue
            h=np.array(row['h_real'])+1j*np.array(row['h_imag'])
            ax.scatter(row['frequency_hz'],np.angle(h,deg=True),s=11,alpha=.6,label=row['group'])
        f=np.linspace(.1,5.,350);w=2*np.pi*f
        for scope,col in (('all','#202124'),('fit_only','#167c92')):
            c=stage1['delay_by_scope'][scope][axis]
            h=np.exp(-1j*w*c['pure_delay_ms']/1000)/(1+1j*w*c['first_order_ms']/1000)
            ax.plot(f,np.angle(h,deg=True),color=col,lw=1.2,label=scope)
        ax.set(title=axis,xlabel='Frequency (Hz)',ylabel='Feedback phase (degrees)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=6,ncols=2)
    fig.savefig(out/'request_feedback_phase.png',dpi=165);plt.close(fig)


def amplitude_probe(out,configs):
    """Post-freeze amplitude screen, fit-only states; never used for candidate selection."""
    logs=[s for s in segments(out,'fit') if s['group']=='fit_high']
    cases=[]
    for amp in (.06,.08,.10,.12):
        for log in logs:
            trial=copy.copy(log)
            trial['name']=f"{log['name']}_amp{amp:.2f}"
            trial['target_model']=log['q_model'][:1]*0.+log['center_firmware']*log['model_sign']
            j=log['axis_id'];trial['target_model'][:,j]+=(log['target_model'][:,j]-trial['target_model'][:,j])*(amp/.06)
            trial['amplitude_rad']=amp
            cases.append(trial)
    model=setup(out,cases)
    result,ticks=replay(model,cases,configs)
    rows=[]
    for i,config in enumerate(configs):
        for j,trial in enumerate(cases):
            trace,guard=result[i*len(cases)+j]
            harmonics=[];ax=trial['axis_id'];t=trial['t']
            for lo,hi in ((1.5,2.5),(2.5,3.5),(3.5,5.)):
                mask,ph,e=window(trial,lo,hi)
                h=harmonic(t[mask],ph[mask],e[mask],trace['q'][mask,ax])[0]
                harmonics.append(float(np.degrees(2*abs(h))))
            peak=float(abs(trace['request']).max())
            rows.append(dict(name=trial['name'],config=config['name'],axis=AXES[ax],amplitude_rad=trial['amplitude_rad'],
                             peak_request_nm=peak,fundamental_pp_deg=harmonics,
                             gate=bool(strictly_valid(guard) and peak<=20. and guard['knee_margin_deg']>=5.
                                       and min(harmonics)>=.30),**guard))
    return rows,ticks


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,default=OUT)
    a=parser.parse_args();out=a.output
    stage1=load_json(out/'stage1_snr_delay.json');stage2=load_json(out/'stage2_baseline.json')
    fit_path=out/'stage3_fit_candidates.json'; fit_digest=sha(fit_path);fit=load_json(fit_path)
    assert fit['passed'] and fit['only_groups']==['fit_low','fit_high']
    assert sha(out/'stage2_baseline.json')==fit['stage2_audit_sha256']
    frozen=fit['frozen'];assert [c['name'] for c in frozen]==list(FROZEN)
    logs=segments(out,'validation');assert len(logs)==8
    model=setup(out,logs)
    configs=[c for c in stage2['configs'] if c['name'] in BASE]+frozen
    results,ticks=replay(model,logs,configs,substep_checks=True)
    rows=save(out,'validation-traces',logs,configs,results,stage1)
    diffs=differences(logs,rows);summary=aggregate(logs,rows)
    passed=all(strictly_valid(r) for r in rows)
    plots(out,logs,rows,fit,stage1)
    probe,screen_ticks=amplitude_probe(out,frozen)
    write_json(out/'high_amplitude_probe.json',dict(scope='Prospective fixed-base GPU screen only; cannot certify minimum safe hardware amplitude',
               criterion='Both frozen models: all 3 bands above .30 deg pp, no guard/closure failures, peak request at most 20 Nm and knee margin at least 5 deg',
               physics_world_steps=screen_ticks,rows=probe))
    assert sha(fit_path)==fit_digest
    write_json(out/'stage4_validation.json',dict(passed_integrity=passed,passed_band_limits={n:all(
               b['passed'] for row in rows if row['config']==n for b in row['bands'] if b['passed'] is not None)
               for n in FROZEN},config_frozen_sha256=fit_digest,validation_cases=8,fit_updates=0,
               physics_world_steps=ticks,guard_closure_sample_dt_s=.0002,policy_training_updates=0,
               aggregate=summary,cases=rows,all_improvements_and_regressions=diffs))
    print(summary,flush=True)
    assert passed


if __name__=='__main__':
    main()
