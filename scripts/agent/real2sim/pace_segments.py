"""real2sim / pace segments. Run with python -m scripts.agent real2sim <action>."""
import argparse
from pathlib import Path


def pace2_16seg_3_fit():
    """Two-seed bounded, fit-only GPU identification and armature sensitivity profiling."""

    import copy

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
        parser=argparse.ArgumentParser(pace2_16seg_3_fit.__doc__);parser.add_argument('--output',type=Path,default=OUT)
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

    main()


def pace2_16seg_4_validate():
    """Frozen reverse-sweep validation, per-axis deltas and reproducible figures."""

    import copy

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
        parser=argparse.ArgumentParser(pace2_16seg_4_validate.__doc__);parser.add_argument('--output',type=Path,default=OUT)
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

    main()
