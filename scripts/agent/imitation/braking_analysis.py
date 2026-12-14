"""imitation / braking analysis. Run with python -m scripts.agent imitation <action>."""
from pathlib import Path


def assess_aligned_bc_braking():
    """Recompute shared-reference braking evidence and accept only real train-pose labels."""
    import argparse,json
    import numpy as np
    import torch
    from ct_mjlab.bc import (load_actor,ORDER,ActionDataset,PRESERVE_SAMPLING,
                            ALIGNED_LABEL_REFERENCE,check_handover_wheel_pairs,check_aligned_position_pairs)
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest
    from scripts.agent.imitation.prepare_bc_wheel_dataset import audit_sources


    @torch.inference_mode()
    def assess(args):
        torch.set_num_threads(1)
        from mjlab.utils.torch import configure_torch_backends
        configure_torch_backends()
        actor,saved=load_actor(args.checkpoint,'cuda:0');plan=json.loads((args.run/'plan.json').read_text())
        before={k:v.clone() for k,v in actor.state_dict().items()}
        train=set(saved['dataset']['group_split']['train']);heldout=set(saved['dataset']['group_split']['validation'])
        assert len(train)==39 and len(heldout)==10 and not train&heldout
        for path,sha in plan['immutable_sha256'].items():assert digest(path)==sha,path
        results={};prefix={};probes={};summaries={};cases={};max_model_error=0.;max_angle_error=0.
        for branch in ('student','teacher'):
            directory=args.run/branch;r=json.loads((directory/'result.json').read_text());results[branch]=r
            assert r['completed'] and r['optimizer_updates']==0 and r['heldout_used'] is False and r['models_unchanged']
            assert r['checkpoint_sha256']==digest(args.checkpoint) and r['trace_sha256']==digest(directory/'trace.npz')
            assert r['label_reference']==ALIGNED_LABEL_REFERENCE and r['duration_s']==30. and r['takeover_s']==10.
            assert {x['group_id'] for x in r['rows']}==train and r['num_envs']==156
            audit_sources(directory,r)
            with np.load(directory/'trace.npz') as archive:d={k:archive[k] for k in archive.files}
            assert not d['actuator_torque'][:20].any()
            assert not d['observation'][:,:,:3].any()
            np.testing.assert_allclose(d['observation'][1:,:,22:28][d['alive'][1:]],
                np.clip(d['applied_action'][:-1,:,ORDER],-100,100)[d['alive'][1:]],atol=2e-6,rtol=2e-6)
            angle=check_handover_wheel_pairs(d,d['source_q'],d['observation'],d['alive'])
            max_angle_error=max(max_angle_error,float(abs(angle.clip(-100,100)[d['alive']]-d['observation'][...,14:16][d['alive']]).max()))
            check_aligned_position_pairs(d,d['alive'])
            for tick in np.linspace(0,len(d['time'])-1,16).round().astype(int):
                actual=actor.mlp(torch.from_numpy(d['observation'][tick].copy()).cuda()).cpu().numpy()
                np.testing.assert_allclose(actual,d['student_action'][tick],atol=2e-6,rtol=2e-6)
                max_model_error=max(max_model_error,float(abs(actual-d['student_action'][tick]).max()))
            if branch=='student':
                assert r['correction_schema']=='ct_bc_diagnostic_queries_v1' and not d['teacher_selected'].any() and not d['label_valid'].any()
                np.testing.assert_array_equal(d['applied_action'],d['student_action'])
                prefix={k:d[k][:1000].copy() for k in ('qpos','qvel','observation','student_action')}
                initial={k:d[k].copy() for k in ('initial_qpos','initial_qvel')}
            else:
                assert r['teacher_queries_only'] is False and r['correction_schema']=='ct_bc_corrections_v1'
                assert not d['teacher_selected'][:1000].any()
                np.testing.assert_array_equal(d['applied_action'],np.where(d['teacher_selected'][...,None],d['label'],d['student_action']))
                for key,value in initial.items():np.testing.assert_array_equal(value,d[key])
                differences={k:float(abs(value-d[k][:1000]).max()) for k,value in prefix.items()}
                allowed=np.asarray([x['qualified'] for x in r['rows']])[None,:]
                assert not (d['label_valid']&~allowed).any() and not d['label_valid'][:1000].any()
                assert d['teacher_selected'][d['label_valid']].all()
                np.testing.assert_array_equal(d['label'][d['label_valid']],d['applied_action'][d['label_valid']])
                assert not d['teacher_fault'][d['label_valid']].any()
            pre_root=np.concatenate((d['initial_qpos'][None],d['qpos'][:-1]))
            pre_velocity=np.concatenate((d['initial_qvel'][None,:,:3],d['qvel'][:-1,:,:3]))
            pre_features=np.concatenate((np.zeros_like(d['features'][:1]),d['features'][:-1]))
            rows=[];metrics=[];reference_rows=[]
            for row in r['rows']:
                i=row['env'];valid=d['alive'][:,i];late=(d['time']>25.)&valid
                f=d['features'][:,i];q=d['qpos'][:,i]
                values=dict(speed=float(np.linalg.norm(f[late,4:6],axis=-1).mean()) if late.any() else None,
                    drift=float(np.linalg.norm(q[late,:2]-q[late,:2][0],axis=-1).max()) if late.any() else None,
                    leg_rms=float(np.sqrt(np.square(d['motor_dq'][late,i][:,[0,1,3,4]]).mean())) if late.any() else None,
                    yaw=float(abs(f[late,9]).mean()) if late.any() else None)
                for key,value in values.items():
                    if valid.all():assert abs(value-row['quality'][key])<1e-10
                passed=bool(valid.all() and row['quality']['strict_rise'] and row['quality']['final_balance'] and row['quality']['finite'] and
                    not row['quality']['body_contact'] and row['quality']['height']<=.03 and row['quality']['tilt']<=np.deg2rad(25) and
                    all(values[k] is not None and values[k]<=limit for k,limit in (('speed',.01),('drift',.02),('leg_rms',.02),('yaw',.02))))
                if branch=='teacher':assert passed==row['qualified']
                rows.append(dict(env=i,group_id=row['group_id'],qualified=passed,**values))
                if late.any():metrics.append(values)
                # 清零时刻相同不代表三种位移数值相同；均由动作前真实状态独立计算。
                latch=d['wheel_angle_handover_latched'][:,i]
                event=np.flatnonzero(latch & ~np.concatenate(([False],latch[:-1])) & valid)
                if len(event):
                    t=event[0];quat=pre_root[t,i,3:7];w,x,y,z=quat
                    heading=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                    root_travel=((pre_root[:,i,:2]-pre_root[t,i,:2])*np.array([np.cos(heading),np.sin(heading)])).sum(-1)
                    wheel_travel=.03*(angle[:,i,0]-angle[:,i,1]);position=d['lqr_position_error_used'][:,i]
                    for seconds in (10.,20.,29.99):
                        k=round(seconds/.01)
                        w,x,y,z=pre_root[k,i,3:7]
                        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                        if valid[k]:reference_rows.append(dict(env=i,time_s=seconds,wheel_travel_m=float(wheel_travel[k]),
                            actual_forward_travel_m=float(root_travel[k]),lqr_position_m=float(position[k]),
                            lqr_minus_wheel_m=float(position[k]-wheel_travel[k]),
                            lqr_velocity_m_s=float(d['teacher_x'][k,i,1]),actual_velocity_b_m_s=float(pre_features[k,i,4]),
                            actual_velocity_heading_m_s=float(pre_velocity[k,i,0]*np.cos(yaw)+pre_velocity[k,i,1]*np.sin(yaw))))
            summaries[branch]=dict(num_envs=156,full_30s=sum(x['quality']['full'] for x in r['rows']),
                strict_rise=sum(x['quality']['strict_rise'] for x in r['rows']),final_balance=sum(x['quality']['final_balance'] for x in r['rows']),
                qualified=sum(x['qualified'] for x in rows),qualified_pose_groups=len({x['group_id'] for x in rows if x['qualified']}),
                valid_correction_frames=int(d['label_valid'].sum()),
                late5s={k:dict(mean=float(np.mean([x[k] for x in metrics])),min=min(x[k] for x in metrics),max=max(x[k] for x in metrics)) for k in ('speed','drift','leg_rms','yaw')},
                metrics_scope='Available last5s frames; only complete qualified episodes may enter training.')
            cases[branch]=rows
            (directory/'reference-comparison.json').write_text(json.dumps(reference_rows,indent=2)+'\n')
            with np.load(directory/'probes.npz') as p:probes[branch]={k:p[k] for k in p.files}
            assert digest(directory/'probes.npz')==r['probes_sha256'] and r['max_cloned_teacher_vs_live_action_difference']<=2e-6
            del d
        feedback=[];baseline=[];p=probes['student']
        for time in results['student']['anchor_times_s']:
            tick=round(time/.01);valid=p[f'{tick}.valid']
            entry=dict(time_s=time,valid_anchors=int(valid.sum()))
            for owner in ('teacher','student'):
                torque=p[f'{tick}.base.{owner}.torque'][valid]
                entry[owner+'_wheel_forward_request_mean_nm']=float(((torque[:,2]-torque[:,5])*.5).mean())
            baseline.append(entry)
        for variable in results['student']['perturbations']:
            name=variable['variable'];amplitude=variable['amplitude'];derivatives={owner:[] for owner in ('teacher','student')}
            for time in results['student']['anchor_times_s']:
                tick=round(time/.01);valid=p[f'{tick}.valid']
                for owner in derivatives:
                    plus=p[f'{tick}.{name}.1.{owner}.torque'];minus=p[f'{tick}.{name}.-1.{owner}.torque']
                    values=((plus-minus)/(2*amplitude))[valid]
                    derivatives[owner].append((values[:,2]-values[:,5])*.5)
            derivatives={k:np.concatenate(v) for k,v in derivatives.items()};a=derivatives['teacher'];b=derivatives['student'];active=abs(a)>1e-4
            feedback.append(dict(variable=name,amplitude=amplitude,anchors=len(a),
                teacher_derivative_median=float(np.median(a)),student_derivative_median=float(np.median(b)),
                sign_agreement=float((a[active]*b[active]>0).mean()) if active.any() else None,
                signed_gain_ratio_median=float(np.median(b[active]/a[active])) if active.any() else None,
                scope='Encoder-angle and LQR-integral interventions deliberately hold other history fixed; they are different variables, not a physical trajectory equivalence.'))
        # 只把通过全轨迹筛选的实际教师段交给既有正式加载器；旁路查询禁止进入训练。
        dataset_check=None
        if summaries['teacher']['valid_correction_frames']:
            current=ActionDataset([args.dataset],args.previous_corrections,action_sampling=PRESERVE_SAMPLING,require_reference=True)
            assert current.description['fingerprint']==saved['dataset']['fingerprint']
            data=ActionDataset([args.dataset],[*args.previous_corrections,args.run/'teacher'],action_sampling=PRESERVE_SAMPLING,require_reference=True)
            for old,new in zip(current.frames['validation'],data.frames['validation']):torch.testing.assert_close(old,new,atol=0,rtol=0)
            for old,new in zip(current.sample('validation',2048,torch.Generator().manual_seed(714)),
                    data.sample('validation',2048,torch.Generator().manual_seed(714))):torch.testing.assert_close(old,new,atol=0,rtol=0)
            dataset_check=dict(passed=True,dataset=data.description,optimizer_updates=0,
                previous_dataset_matches_checkpoint=True,validation_tensors_and_seed714_sample_unchanged=True,
                previous_corrections=[str(p) for p in args.previous_corrections])
        for key,value in before.items():torch.testing.assert_close(value,actor.state_dict()[key],atol=0,rtol=0)
        result=dict(artifact_checks_passed=True,optimizer_updates=0,smp_updates=0,ppo_updates=0,train_groups=39,heldout_groups_untouched=10,
            checkpoint_sha256=digest(args.checkpoint),checkpoint_total_updates=saved['total_actor_updates'],
            summary=summaries,cases=cases,feedback=feedback,baseline_requests_on_student_states=baseline,
            identical_initial_states=True,prefix_max_differences=differences,prefix_bitwise_equal=all(x==0 for x in differences.values()),
            max_actual_actor_action_difference=max_model_error,max_wheel_angle_error_rad=max_angle_error,
            cloned_teacher_vs_live_checked=True,shared_reference_recurrence_checked=True,models_and_immutable_inputs_unchanged=True,
            corrected_dataset=dataset_check,assessor_sha256=digest(__file__),
            scope='Nominal train-only39x4 x30s. Local nominal requests and actual closed loops are distinct. No optimizer, physical perturbation,10ms stress,heldout expansion,CPU/H7 or generalization claim.')
        (args.run/'assessment.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('corrected_dataset','cases')},indent=2))

    p=argparse.ArgumentParser(description=assess_aligned_bc_braking.__doc__)
    for name in ('run','checkpoint','dataset'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--previous-corrections',type=Path,action='append',default=[])
    assess(p.parse_args())


def assess_bc_braking_takeover():
    """Audit live braking branches, 500Hz PD/force/FIFO and hidden-reference wheel requests."""
    import argparse,json
    import numpy as np
    import torch
    from ct_mjlab.bc import load_actor,ORDER
    from ct_mjlab.teacher.mechanics import H7_WHEEL_LIMIT
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest
    from scripts.agent.imitation.check_bc_braking_takeover import MODES,WHEEL_FIELDS


    @torch.inference_mode()
    def assess(args):
        r=json.loads((args.run/'result.json').read_text());plan=json.loads((args.run/'plan.json').read_text())
        assert r['completed'] and r['diagnostic_only'] and r['optimizer_updates']==0 and not r['training_labels_exported'] and not r['heldout_used']
        assert r['trace_sha256']==digest(args.run/'trace.npz') and r['wheel_trace_sha256']==digest(args.run/'wheel-500hz.npz')
        assert r['switch_sha256']==digest(args.run/'switch.npz') and r['checkpoint_sha256']==digest(args.checkpoint)
        for name,h in r['source_sha256'].items():assert digest(args.run/'snapshot'/name)==h
        from mjlab.utils.torch import configure_torch_backends
        configure_torch_backends()
        actor,saved=load_actor(args.checkpoint,'cuda:0');n=r['base_cases'];entry=round(r['takeover_s']/.01)
        train={e['group_id'] for e in saved['dataset']['splits']['train']}
        validation={e['group_id'] for e in saved['dataset']['splits']['validation']}
        assert set(plan['group_ids'])==train and not train&validation
        assert all(row['group_id'] in train for row in r['rows']) and len(validation)==10
        with np.load(args.run/'trace.npz') as archive:d={k:archive[k] for k in archive.files}
        with np.load(args.run/'wheel-500hz.npz') as archive:w={k:archive[k] for k in archive.files}
        with np.load(args.run/'switch.npz') as archive:s={k:archive[k] for k in archive.files}
        for key in ('initial_qpos','initial_qvel'):
            for mode in range(1,len(MODES)):np.testing.assert_array_equal(d[key][:n],d[key][mode*n:(mode+1)*n])
        prefix={}
        for key in ('qpos','qvel','observation','student_action'):
            f=d[key][:entry].reshape(entry,len(MODES),n,-1)
            prefix[key]=float(np.max(np.abs(f[:,1:]-f[:,:1])))
        switch_difference={key:float(np.max(np.abs(value.reshape(len(MODES),n,-1)[1:]-value.reshape(len(MODES),n,-1)[:1])))
            for key,value in s.items() if key in ('qpos','qvel','observation')}
        assert not d['teacher_selected'][:entry].any() and not d['teacher_selected'][:,:n].any()
        np.testing.assert_array_equal(d['applied_action'],np.where(d['teacher_selected'][:,:,None],d['teacher_action'],d['student_action']))
        np.testing.assert_allclose(d['observation'][1:,:,22:28],np.clip(d['applied_action'][:-1,:,ORDER],-100,100),atol=2e-6,rtol=2e-6)
        np.testing.assert_allclose(d['observation_time'],d['time']-.01,atol=1e-8,rtol=0)
        np.testing.assert_array_equal(d['observation_time'],d['action_time'])
        assert not d['observation'][:,:,:3].any() and not d['actual_torque'][:20].any()
        actor_differences=[]
        for tick in np.linspace(0,len(d['time'])-1,16).round().astype(int):
            p=actor.mlp(torch.from_numpy(d['observation'][tick].copy()).cuda()).cpu().numpy()
            np.testing.assert_allclose(p,d['student_action'][tick],atol=2e-6,rtol=2e-6)
            actor_differences.append(float(np.abs(p-d['student_action'][tick]).max()))
        assert list(w['field_names'])==list(WHEEL_FIELDS)
        values=w['values'];steps=np.arange(len(values))[:,None]
        delay=np.array([round(row['wheel_delay_s']/.002) for row in r['rows']])[None,:]
        generated=(steps-delay)//5
        target=d['applied_action'][np.maximum(generated,0),np.arange(len(r['rows']))[None,:]][:,:,[2,5]]*10
        target[generated<0]=0.;target=np.clip(target,-150,150)
        target_error=float(np.abs(target-values[:,:,1]).max());assert target_error<2e-5
        nominal=np.clip(float(w['nominal_stiffness'])*(target-values[:,:,0])-float(w['nominal_damping'])*values[:,:,0],-3.9,3.9)
        nominal[:100]=0.
        pd_error=float(np.abs(nominal-values[:,:,2]).max());assert pd_error<2e-6
        params=w['response_parameters'];fraction=np.clip(1.-np.maximum(np.sign(nominal)*values[:,:,0],0.)/params[:,1],0.,1.)
        force=nominal*np.power(fraction,params[:,2])*params[:,0]
        force_error=float(np.abs(force-values[:,:,3]).max());assert force_error<2e-5
        assert not values[:100,:,2:4].any()
        np.testing.assert_array_equal(values[4::5,:,3],d['actual_torque'][:,:,[2,5]])
        summaries={};late=d['time']>25.;post=d['time']>10.
        for mode in MODES:
            rows=[row for row in r['rows'] if row['mode']==mode]
            for row in rows:
                i=row['env'];f=d['features'][:,i];q=d['qpos'][:,i]
                metrics=dict(last5s_leg_velocity_rms_rad_s=float(np.sqrt(np.square(d['motor_dq'][late,i][:,[0,1,3,4]]).mean())),
                    last5s_mean_speed_m_s=float(np.linalg.norm(f[late,4:6],axis=-1).mean()),
                    last5s_mean_abs_yaw_rate_rad_s=float(np.abs(f[late,9]).mean()),
                    last5s_xy_excursion_m=float(np.linalg.norm(q[late,:2]-q[late,:2][0],axis=-1).max()))
                for key,x in metrics.items():assert abs(x-row[key])<1e-10
                assert row['qualified']==all(row['checks'].values())
                if row['entry_hold_substeps']:
                    assert row['entry_hold_substeps']==s['balance_hold'][i]>=500
                    assert row['old_teacher_phase']==s['teacher_phase'][i]
                    assert d['teacher_phase'][entry,i]==3
                    if mode=='relock':assert d['entry_reference_after'][i,0]==0.
                    else:np.testing.assert_array_equal(d['entry_reference_before'][i],d['entry_reference_after'][i])
                if row['qualified']:
                    assert (d['balance_hold'][-1,i]>=500 and not d['done'][:,i].any() and
                        metrics['last5s_mean_speed_m_s']<=.01 and metrics['last5s_mean_abs_yaw_rate_rad_s']<=.02 and
                        metrics['last5s_leg_velocity_rms_rad_s']<=.02 and metrics['last5s_xy_excursion_m']<=.02)
            summary=dict(r['summary'][mode])
            summary['late5s']={key:dict(min=min(row[key] for row in rows),median=float(np.median([row[key] for row in rows])),max=max(row[key] for row in rows)) for key in metrics}
            ids=np.array([row['env'] for row in rows]);offset=MODES.index(mode)*n
            full=np.array([row['checks']['full_30s'] for row in rows])
            mask=late[:,None]&d['alive'][:,ids]&full[None,:]&(d['teacher_phase'][:,ids]==3)&~d['teacher_air'][:,ids]
            if mask.any():
                pre=np.concatenate((np.zeros_like(d['features'][:1,ids]),d['features'][:-1,ids]))
                summary['teacher_speed_estimate_minus_actual_mean_m_s']=float((d['teacher_x'][:,ids,1]-pre[:,:,4])[mask].mean())
                summary['teacher_position_integral_mean_m']=float(d['teacher_x'][:,ids,0][mask].mean())
            summaries[mode]=summary
        # 同一个学生实测状态上，仅去掉位置/朝向误差项；不恢复物理或改估计器历史。
        cols=d['wheel_contributions'][:,:n];unsaturated=d['wheel_unsaturated'][:,:n]
        convert=lambda u:np.clip(np.clip(u,-H7_WHEEL_LIMIT,H7_WHEEL_LIMIT)*np.array([1.,-1.],dtype=np.float32),-3.9,3.9)
        valid=(d['teacher_phase'][:,:n]==3)&~d['teacher_air'][:,:n]&d['alive'][:,:n]
        original=convert(unsaturated);alt=convert(unsaturated-cols[:,:,:,0]-cols[:,:,:,2])
        np.testing.assert_allclose(original[valid],d['teacher_requested'][:,:n][:,:,[2,5]][valid],atol=2e-6,rtol=2e-6)
        at=valid[entry];delta=alt[entry]-original[entry]
        hidden=dict(same_state_frames_at_switch=int(at.sum()),
            position_integral_at_switch_range_m=[float(d['teacher_x'][entry,:n,0][at].min()),float(d['teacher_x'][entry,:n,0][at].max())],
            position_only_unsaturated_wheel_change_mean_nm=np.abs(cols[entry,:n,:,0][at]).mean(0).tolist(),
            yaw_only_unsaturated_wheel_change_mean_nm=np.abs(cols[entry,:n,:,2][at]).mean(0).tolist(),
            relocked_wheel_request_change_mean_abs_nm=np.abs(delta[at]).mean(0).tolist(),
            relocked_pd_velocity_target_change_mean_abs_rad_s=(np.abs(delta[at])/float(w['nominal_stiffness'])).mean(0).tolist(),
            exact_same_measurement_counterfactual=True,
            scope='Analytic wheel LQR contribution intervention before motor response, with identical measured state/filter history; not proof that a39D zero-speed controller cannot exist.')
        baseline_mask=late[:,None]&valid
        query=dict(valid_late_frames=int(baseline_mask.sum()),
            teacher_vs_student_wheel_target_mean_abs_rad_s=(np.abs(d['teacher_action'][:,:n][:,:,[2,5]]-d['student_action'][:,:n][:,:,[2,5]])[baseline_mask]*10).mean(0).tolist(),
            teacher_keep_reference_nominal_wheel_request_mean_nm=d['teacher_requested'][:,:n][:,:,[2,5]][baseline_mask].mean(0).tolist(),
            teacher_relocked_same_state_nominal_wheel_request_mean_nm=alt[baseline_mask].mean(0).tolist(),
            student_nominal_wheel_request_mean_nm=d['student_requested'][:,:n][:,:,[2,5]][baseline_mask].mean(0).tolist())
        transient={}
        for mode_index,mode in enumerate(MODES):
            select=(w['time']>10.)&(w['time']<=10.5);a=values[select,mode_index*n:(mode_index+1)*n]
            transient[mode]=dict(first_half_second_actual_wheel_power_mean_w=float((a[:,:,3]*a[:,:,0]).sum(-1).mean()),
                first_half_second_actual_wheel_torque_mean_nm=a[:,:,3].mean((0,1)).tolist(),
                note='Mechanical wheel power uses actual torque and pre-step speed; actual stopping judged by full supported trajectories.')
        result=dict(artifact_checks_passed=True,optimizer_updates=0,diagnostic_only=True,training_labels_exported=False,
            training_groups=len(train),heldout_groups_untouched=len(validation),summary=summaries,
            identical_initial_states=True,prefix_max_differences=prefix,switch_max_differences=switch_difference,
            prefix_bitwise_equal=all(x==0 for x in prefix.values()),numeric_snapshot_restoration=False,
            max_actor_action_difference=max(actor_differences),max_fifo_target_difference_rad_s=target_error,
            max_nominal_pd_difference_nm=pd_error,max_actual_motor_force_difference_nm=force_error,
            wheel_physics_steps=len(values),hidden_reference=hidden,student_state_queries=query,first_half_second=transient,
            checkpoint_sha256=r['checkpoint_sha256'],trace_sha256=r['trace_sha256'],wheel_trace_sha256=r['wheel_trace_sha256'],
            assessor_sha256=digest(__file__))
        (args.run/'assessment.json').write_text(json.dumps(result,indent=2)+'\n')
        np.savez_compressed(args.run/'same-state-counterfactual.npz',teacher_keep_request=original,teacher_relocked_request=alt,valid=valid,time=d['time'])
        print(json.dumps(result,indent=2))

    p=argparse.ArgumentParser(description=assess_bc_braking_takeover.__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);assess(p.parse_args())


def assess_bc_local_feedback():
    """Replay saved local feedback probes from frozen controller histories; no physics."""
    import argparse,copy,json,math
    from types import SimpleNamespace
    import numpy as np
    import torch
    from ct_mjlab.bc import load_actor,ORDER
    from ct_mjlab.teacher.controller import LqrVmcController
    from ct_mjlab.envs import task_registry
    from scripts.agent.imitation.check_bc_local_feedback import pd_request,teacher_target
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    @torch.inference_mode()
    def assess(args):
        torch.set_num_threads(1)
        from mjlab.utils.torch import configure_torch_backends
        configure_torch_backends()
        report=json.loads((args.run/'check.json').read_text())
        assert report['completed'] and report['optimizer_updates']==0 and report['models_unchanged']
        assert report['probes_sha256']==digest(args.run/'probes.npz')
        models={}
        for name,path in (('stable_legacy39',args.stable),('wheel39_5000',args.first),('wheel39_10000',args.latest)):
            assert report['checkpoint_sha256'][name]==digest(path)
            models[name]=load_actor(path,'cuda:0')[0]
        cfg,_=task_registry.get_cfgs('smp',play=True)
        errors=[];velocity_errors=[];gravity_errors=[]
        with np.load(args.run/'probes.npz') as probes:
            for index,tick in enumerate((2500,5000,7500)):
                with np.load(args.run/f'controller-{tick}.npz') as saved:
                    controller=LqrVmcController(40,'cuda:0',velocity_integral=True,dt=.01)
                    for name in saved.files:
                        if name.startswith('input.') or name in ('observation','physical_q','physical_dq','valid','nominal_positions','reference_positions'):continue
                        target=controller;parts=name.split('.')
                        for part in parts[:-1]:target=getattr(target,part)
                        current=getattr(target,parts[-1]);value=saved[name]
                        if isinstance(current,torch.Tensor):current.copy_(torch.from_numpy(value.copy()).to('cuda:0'))
                        else:setattr(target,parts[-1],value.item())
                    inputs={name[6:]:torch.from_numpy(saved[name].copy()).cuda() for name in saved.files if name.startswith('input.')}
                    obs=torch.from_numpy(saved['observation'].copy()).cuda()
                    q=torch.from_numpy(saved['physical_q'].copy()).cuda();dq=torch.from_numpy(saved['physical_dq'].copy()).cuda()
                    action=SimpleNamespace(cfg=cfg.actions['pd'],_leg_action_ids=torch.tensor([0,1,3,4],device='cuda'),
                        _wheel_action_ids=torch.tensor([2,5],device='cuda'),raw_action=torch.zeros(40,6,device='cuda'),
                        _effort_limits=torch.tensor([40.,40.,3.9,40.,40.,3.9],device='cuda'),
                        nominal_positions=torch.from_numpy(saved['nominal_positions'].copy()).cuda(),
                        reference_positions=torch.from_numpy(saved['reference_positions'].copy()).cuda(),
                        teacher=SimpleNamespace(order=ORDER,sign=torch.tensor([1.,1.,-1.,-1.,1.,-1.],device='cuda'),
                            limits=torch.tensor([40.,40.,3.9,40.,40.,3.9],device='cuda')))
                np.testing.assert_array_equal(probes[f'{index}.observation'],obs.cpu().numpy())
                velocity_errors.append(float(abs(obs[:,16:22]-dq[:,ORDER]*.1).max()))
                g=torch.stack((inputs['pitch'].sin(),-inputs['roll'].sin()*inputs['pitch'].cos(),
                    -inputs['roll'].cos()*inputs['pitch'].cos()),-1)
                gravity_errors.append(float(abs(obs[:,7:10]-g).max()))
                for variable,amplitudes in (('pitch_rad',[math.radians(x) for x in (.25,.5,1.)]),('wheel_forward_rad_s',[.1,.25,.5])):
                    for amplitude in amplitudes:
                        for sign in (-1,1):
                            measurement={k:v.clone() for k,v in inputs.items()};altered=obs.clone();physical_dq=dq.clone()
                            delta=sign*amplitude
                            if variable=='pitch_rad':
                                measurement['pitch']+=delta;measurement['upright']=measurement['roll'].cos()*measurement['pitch'].cos()
                                angle=torch.asin(obs[:,7].clamp(-1,1))+delta;roll=torch.atan2(-obs[:,8],-obs[:,9])
                                altered[:,7]=angle.sin();altered[:,8]=-roll.sin()*angle.cos();altered[:,9]=-roll.cos()*angle.cos()
                            else:
                                measurement['wheel_speed']+=delta;physical_dq[:,2]+=delta;physical_dq[:,5]-=delta
                                altered[:,20]+=delta*.1;altered[:,21]-=delta*.1
                            target,_=teacher_target(action,copy.deepcopy(controller),measurement,q,physical_dq)
                            targets={'teacher':target}
                            for name,actor in models.items():
                                current=altered.clone()
                                if name=='stable_legacy39':current[:,14:16]=0.
                                targets[name]=actor.mlp(current)
                            key=f'{index}.{variable}:{amplitude}:{sign}'
                            for name,target in targets.items():
                                actual=pd_request(action,target,q,physical_dq).cpu().numpy()
                                expected=probes[f'{key}.{name}.torque']
                                np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=2e-6)
                                np.testing.assert_allclose(target.cpu().numpy(),probes[f'{key}.{name}.target'],atol=2e-6,rtol=2e-6)
                                errors.append(float(np.max(abs(actual-expected))))
        assert max(velocity_errors)<=2e-6 and max(gravity_errors)<=2e-6
        result=dict(passed=True,optimizer_updates=0,branches_recomputed=len(errors),max_nominal_torque_difference_nm=max(errors),
            max_actor_velocity_vs_physical_input_difference=max(velocity_errors),
            max_actor_gravity_vs_teacher_orientation_difference=max(gravity_errors),
            source_probe_sha256=report['probes_sha256'],assessor_sha256=digest(Path(__file__)),
            scope='Frozen teacher histories and all plus/minus targets/nominal motor requests replayed on original GPU precision; no statement about perturbed physical trajectories or unique cause')
        args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

    p=argparse.ArgumentParser(description=assess_bc_local_feedback.__doc__)
    for name in ('run','stable','first','latest','output'):p.add_argument('--'+name,type=Path,required=True)
    assess(p.parse_args())


def assess_bc_parking():
    """Assess exact-switch parking branches, teacher validity and training coverage; zero updates."""
    import argparse,json
    import numpy as np
    from ct_mjlab.smp.dataset import MotionDataset
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest

    MODES=('student-restored','warm','relock','balance')


    def coverage(f):
        leg=np.sqrt(np.square(f[:,[18,19,21,22]]).mean(-1))
        stable=(abs(f[:,0]-.33648)<=.03)&(f[:,3]<-.97)&(leg<=.05)
        moving=np.linalg.norm(f[:,4:6],axis=-1)>.3;turning=abs(f[:,9])>.3
        return dict(frames=len(f),stable=int(stable.sum()),stable_moving=int((stable&moving).sum()),
            stable_moving_turning=int((stable&moving&turning).sum()))


    def assess(args):
        out=args.run;reports={m:json.loads((out/m/'result.json').read_text()) for m in MODES}
        traces={m:np.load(out/m/'trace.npz') for m in MODES};b=traces['student-restored']
        try:
            signature=np.load(out/'student-paired/switch-check.npz');results={}
            for mode,r in reports.items():
                assert r['completed'] and r['optimizer_updates']==0 and r['diagnostic_only'] and not r['heldout_labels_for_training']
                assert digest(out/mode/'trace.npz')==r['trace_sha256']
                assert r['switch_state_sha256']==reports['student-restored']['switch_state_sha256']
                assert r['checkpoint_sha256']==reports['student-restored']['checkpoint_sha256']
                d=traces[mode]
                with np.load(out/mode/'switch-check.npz') as check:
                    for key in signature.files:np.testing.assert_array_equal(check[key],signature[key])
                np.testing.assert_array_equal(d['observation'][1000],b['observation'][1000])
                np.testing.assert_allclose(d['student_action'][1000],b['student_action'][1000],atol=2e-6,rtol=2e-6)
                rows=r['rows'];valid_before=signature['teacher_phase']==3
                result={k:r[k] for k in ('num_envs','full_30s','final_balance','parking','smooth_parking')}
                # 趴地不动也可能满足运动学阈值；停车结论必须同时保持双轮平衡。
                result['kinematic_stop']=r.get('kinematic_stop',result['parking'])
                result['parking']=sum(row['parking'] and row['final_balance'] for row in rows)
                result['original_teacher_done_count']=int(valid_before.sum())
                result['parking_original_teacher_done']=sum(row['parking'] and row['final_balance'] for row,v in zip(rows,valid_before) if v)
                result['parking_original_teacher_not_done']=sum(row['parking'] and row['final_balance'] for row,v in zip(rows,valid_before) if not v)
                for key in ('last5s_mean_speed_m_s','last5s_mean_abs_yaw_rate_rad_s','last5s_leg_velocity_rms_rad_s','last5s_xy_excursion_m'):
                    values=[row[key] for row in rows if row[key] is not None]
                    result[key]=dict(min=min(values),median=float(np.median(values)),max=max(values)) if values else None
                result['teacher_phase_at_first_control_after_switch']={str(int(k)):int(v) for k,v in zip(*np.unique(d['teacher_phase'][1000],return_counts=True))}
                supported=np.asarray([row['final_balance'] for row in rows])
                late=(d['time'][1:]>25)[:,None]&d['alive'][1:]&supported[None]&(d['teacher_phase'][1:]==3)
                if late.any():
                    measured=d['features'][:-1,:,4][late];estimated=d['teacher_x'][1:,:,1][late]
                    result['late_pre_step_forward_velocity']=dict(measured_mean_m_s=float(measured.mean()),
                        teacher_estimate_mean_m_s=float(estimated.mean()),mean_abs_difference_m_s=float(abs(measured-estimated).mean()))
                results[mode]=result
            np.testing.assert_allclose(traces['warm']['teacher_action'][1000],b['teacher_action'][1000],atol=2e-6,rtol=2e-6)
            original_done=signature['teacher_phase']==3
            hidden=dict(identical_actor39_at_switch=True,
                changed_only_pos_yaw_references=True,
                wheel_target_difference_rad_s=(abs(traces['relock']['teacher_action'][1000,original_done][:,[2,5]]-
                    traces['warm']['teacher_action'][1000,original_done][:,[2,5]]).mean(0)*10).tolist(),
                scope='Controlled hidden-reference intervention, not proof that a39D zero-speed policy cannot exist.')
            valid=(b['time']>25)[:,None]&(b['teacher_phase']==3)&b['alive']
            query=dict(valid_late_frames=int(valid.sum()),
                wheel_target_difference_rad_s=(abs((b['teacher_action']-b['student_action'])[:,:,[2,5]][valid]).mean(0)*10).tolist(),
                teacher_requested_wheel_torque_nm=b['teacher_requested'][:,:,[2,5]][valid].mean(0).tolist(),
                student_requested_wheel_torque_nm=b['student_requested'][:,:,[2,5]][valid].mean(0).tolist(),
                teacher_position_error_mean=float((b['teacher_target_state'][:,:,0]-b['teacher_x'][:,:,0])[valid].mean()),
                teacher_speed_error_mean=float((b['teacher_target_state'][:,:,1]-b['teacher_x'][:,:,1])[valid].mean()),
                nominal_teacher_wheel_request_power_w=float((b['teacher_requested'][1:][:,:,[2,5]]*b['motor_dq'][:-1][:,:,[2,5]]).sum(-1)[valid[1:]].mean()),
                note='Nominal same-state requests before motor-response gain; torque sign alone does not prove braking. Actual takeover outcomes are reported separately.')
            dataset=MotionDataset([args.dataset]);features=[]
            for e in dataset.splits['train']:
                with np.load(e['path']) as d:features.append(d['features'].copy())
            cov=dict(definition='Height .33648+/- .03m, gravity_b.z<-.97, RMS leg velocity<=.05rad/s; moving>.3m/s, turning>.3rad/s',
                base_training=coverage(np.concatenate(features)))
            with np.load(args.corrections/'trace.npz') as d:cov['old_valid_corrections']=coverage(d['features'][d['label_valid']&d['alive']])
            cov['current_heldout_late5s_diagnostic_only']=coverage(b['features'][b['time']>25].reshape(-1,30))
            (out/'coverage.json').write_text(json.dumps(cov,indent=2)+'\n')
            numerical=json.loads((out/'restore-check.json').read_text())
            result=dict(artifact_checks_passed=True,optimizer_updates=0,identical_switch_physics_observation_fifo=True,
                strict_numeric_restore_passed=numerical['passed'],strict_numeric_restore_differences=numerical['differences'],
                restore_only_control_parking=results['student-restored']['parking'],
                independent_branch_switch_s=10.,common_prefix='Use canonical student-paired0..10s; other branch0..10s was discarded warmup before exact restore.',
                results=results,hidden_reference=hidden,student_state_teacher_queries=query,coverage=cov,
                source_sha256=digest(__file__),diagnostic_only=True,training_labels_exported=False)
            (out/'assessment.json').write_text(json.dumps(result,indent=2)+'\n')
            plot(out,traces)
            print(json.dumps(result,indent=2))
        finally:
            for d in traces.values():d.close()


    def plot(out,traces):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
        font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
        fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
        names={'student-restored':'恢复后学生继续控制','warm':'原历史教师接管','relock':'教师重新锁定停车参考','balance':'教师进入平衡并锁定参考'}
        b=np.load(out/'student-paired/trace.npz');env=0
        for mode,d in traces.items():
            f=d['features'][:,env].copy();alive=d['alive'][:,env].copy()
            f[:1000]=b['features'][:1000,env];alive[:1000]=b['alive'][:1000,env]
            speed=np.linalg.norm(f[:,4:6],axis=-1);yaw=f[:,9]
            speed[~alive]=np.nan;yaw[~alive]=np.nan
            axes[0].plot(d['time'],speed,label=names[mode]);axes[1].plot(d['time'],yaw,label=names[mode])
        axes[0].set_ylabel('水平速度 m/s',fontproperties=font);axes[1].set_ylabel('偏航角速度 rad/s',fontproperties=font)
        axes[1].set_xlabel('时间 s',fontproperties=font)
        for ax in axes:
            ax.axvline(10,color='black',linestyle='--',label='10秒接管');ax.axhline(0,color='gray',linewidth=.7);ax.grid(alpha=.2)
            ax.legend(prop=font,fontsize=8)
        fig.tight_layout();fig.savefig(out/'parking-traces.png',dpi=160);plt.close(fig);b.close()

    p=argparse.ArgumentParser(description=assess_bc_parking.__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--corrections',type=Path,required=True)
    assess(p.parse_args())


def check_bc_braking():
    """Audit qualified braking labels, measured stage entry and immutable heldout data."""
    import argparse,json
    import mujoco
    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,ORDER
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML,ACTUATED_JOINTS
    from ct_mjlab.smp.features import inverse_rotate
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    def check(args):
        torch.set_num_threads(1)
        base=ActionDataset([args.dataset],args.corrections)
        mixed=ActionDataset([args.dataset],[*args.corrections,args.run])
        report=json.loads((args.run/'result.json').read_text());plan=json.loads((args.run/'plan.json').read_text())
        assert report['completed'] and report['optimizer_updates']==0 and not report['heldout_used']
        assert report['checkpoint_sha256']==plan['checkpoint_sha256']==digest(args.checkpoint)
        assert report['xml_sha256']==plan['xml_sha256']==digest(MODEL_XML)
        assert report['trace_sha256']==digest(args.run/'trace.npz')
        assert report['dataset_fingerprint']==base.description['fingerprint']
        for name,sha in report['source_sha256'].items():
            assert digest(args.run/'snapshot'/name)==sha
        train={e['group_id'] for e in base.motion.splits['train']}
        validation={e['group_id'] for e in base.motion.splits['validation']}
        assert set(plan['group_ids'])==train and not train&validation
        assert all(r['group_id'] in train for r in report['rows'])
        for x,y in zip(base.frames['validation'],mixed.frames['validation']):torch.testing.assert_close(x,y,atol=0,rtol=0)
        model=mujoco.MjModel.from_xml_path(str(MODEL_XML))
        qa=[model.joint(n).qposadr[0] for n in ACTUATED_JOINTS]
        va=[model.joint(n).dofadr[0] for n in ACTUATED_JOINTS]
        with np.load(args.run/'trace.npz') as archive:
            d={k:archive[k] for k in archive.files}
            o=d['observation'];applied=d['applied_action'];valid=d['label_valid'];label=d['label']
            selected=d['teacher_selected'];time=d['time'];entry=round(report['takeover_s']/.01)
            assert not valid[:entry].any() and not selected[:entry].any()
            accepted=np.array([r['qualified'] for r in report['rows']])
            assert not valid[:,~accepted].any()
            np.testing.assert_array_equal(valid,d['label_eligible'] & d['alive'] & accepted[None,:])
            assert np.all(d['teacher_phase'][valid]==3) and not d['teacher_fault'][valid].any()
            np.testing.assert_array_equal(applied[selected],label[selected])
            np.testing.assert_array_equal(applied[~selected],d['action'][~selected])
            np.testing.assert_allclose(o[1:,:,22:28],np.clip(applied[:-1,:,ORDER],-100,100),atol=2e-6,rtol=2e-6)
            assert not o[0,:,22:28].any()
            np.testing.assert_allclose(d['observation_time'],time-.01,atol=1e-8,rtol=0)
            np.testing.assert_array_equal(d['observation_time'],d['action_time'])
            preq=np.concatenate((d['initial_qpos'][None],d['qpos'][:-1]));prev=np.concatenate((d['initial_qvel'][None],d['qvel'][:-1]))
            np.testing.assert_allclose(d['source_q'],preq[:,:,qa],atol=2e-6,rtol=2e-6)
            np.testing.assert_allclose(d['source_dq'],prev[:,:,va],atol=2e-6,rtol=2e-6)
            position=(d['source_q']-d['nominal_motor_positions'])[:,:,ORDER];position[:,:,4:]=0.
            np.testing.assert_allclose(o[:,:,10:16],np.clip(position,-100,100),atol=2e-6,rtol=2e-6)
            np.testing.assert_allclose(o[:,:,16:22],np.clip(d['source_dq'][:,:,ORDER],-200,200)*.1,atol=2e-6,rtol=2e-6)
            g=torch.zeros(*preq.shape[:2],3);g[:,:,2]=-1
            gravity=inverse_rotate(torch.from_numpy(preq[:,:,3:7].copy()),g).numpy()
            np.testing.assert_allclose(o[:,:,7:10],gravity,atol=2e-6,rtol=2e-6)
            np.testing.assert_allclose(o[:,:,4:7],np.clip(prev[:,:,3:6],-100,100)*.5,atol=2e-6,rtol=2e-6)
            assert np.isfinite(o[valid]).all() and np.isfinite(label[valid]).all()
            np.testing.assert_allclose(d['teacher_command'],np.broadcast_to([0.,0.,.30],d['teacher_command'].shape),atol=2e-8,rtol=0)
            assert not d['actual_torque'][:20].any()
            target=d['nominal_motor_positions'][[0,1,3,4]]+.5*label[valid][:,[0,1,3,4]]
            assert np.all(np.abs(target-d['reference_motor_positions'][[0,1,3,4]])<=3.14)
            assert np.all(np.abs(label[valid][:,[2,5]])<=15.)
            late=time>report['duration_s']-5.;post=time>report['takeover_s']
            for row in report['rows']:
                i=row['env'];entered=bool(selected[entry,i])
                assert row['checks']['entered_on_support']==entered
                if entered:
                    assert row['entry_hold_substeps']==d['balance_hold'][entry-1,i]>=500
                    assert row['old_teacher_phase']==d['teacher_phase'][entry-1,i]
                    assert d['teacher_phase'][entry,i]==3
                f=d['features'][:,i];q=d['qpos'][:,i]
                rms=float(np.sqrt(np.square(d['motor_dq'][late,i][:,[0,1,3,4]]).mean()))
                speed=float(np.linalg.norm(f[late,4:6],axis=-1).mean());yaw=float(np.abs(f[late,9]).mean())
                drift=float(np.linalg.norm(q[late,:2]-q[late,:2][0],axis=-1).max())
                for k,v in [('last5s_leg_velocity_rms_rad_s',rms),('last5s_mean_speed_m_s',speed),
                            ('last5s_mean_abs_yaw_rate_rad_s',yaw),('last5s_xy_excursion_m',drift)]:
                    assert abs(v-row[k])<1e-10
                if row['qualified']:
                    assert row['checks'] and all(row['checks'].values())
                    assert rms<=.02 and speed<=.01 and yaw<=.02 and drift<=.02
                    assert d['balance_hold'][-1,i]>=500 and not d['done'][:,i].any()
                    assert valid[:,i].sum()==post.sum()
            # 用动作生成前的实际状态统计新增覆盖，不能拿停车后的状态冒充制动输入。
            f=d['features'][:-1];mask=valid[1:]
            smooth=np.sqrt(np.square(f[:,:,[18,19,21,22]]).mean(-1))<=.05
            stable=(np.abs(f[:,:,0]-.33648)<=.03)&(f[:,:,3]<-.97)&smooth
            moving=np.linalg.norm(f[:,:,4:6],axis=-1)>.3;turning=np.abs(f[:,:,9])>.3
            coverage=dict(valid_teacher_frames=int(valid.sum()),stable_frames=int((mask&stable).sum()),
                moving_frames=int((mask&moving).sum()),turning_frames=int((mask&turning).sum()),
                moving_turning_frames=int((mask&moving&turning).sum()),
                stable_moving_frames=int((mask&stable&moving).sum()),
                stable_moving_turning_frames=int((mask&stable&moving&turning).sum()))
        added=len(mixed.frames['train'][0])-len(base.frames['train'][0])
        assert added==report['valid_correction_frames']==coverage['valid_teacher_frames']>0
        result=dict(passed=True,optimizer_updates=0,qualified_episodes=int(accepted.sum()),candidates=len(accepted),
            accepted_pose_groups=len({r['group_id'] for r in report['rows'] if r['qualified']}),
            added_training_frames=added,coverage=coverage,heldout_frames_unchanged=True,pre_step_pairs_checked=True,
            prefix_and_rejected_labels_excluded=True,stage_entry_on_measured_support=True,actual_teacher_actions_match_labels=True,
            source_snapshots_verified=True,checkpoint_sha256=report['checkpoint_sha256'],trace_sha256=report['trace_sha256'],
            augmented_fingerprint=mixed.description['fingerprint'],checker_sha256=digest(__file__),
            scope='Data integrity, fixed quality gates and loader compatibility; no new policy training or independent student acceptance.')
        args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

    p=argparse.ArgumentParser(description=check_bc_braking.__doc__);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--corrections',type=Path,action='append',default=[]);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);check(p.parse_args())


def check_bc_parking_restore():
    """Restore canonical10s state into a fresh env; unchanged student must reproduce next5 ticks."""
    import argparse,json
    import numpy as np
    import torch
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg
    from ct_mjlab.bc import load_actor
    from ct_mjlab.envs import task_registry
    from ct_mjlab.smp.ppo import SmpCommandCfg,reset_pose,inverted
    from scripts.agent.imitation.check_bc_parking import ParkingCfg,restore_switch
    from scripts.agent.imitation.check_smp_policy_source import balance_substep
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    @torch.inference_mode()
    def check(args):
        frozen=torch.load(args.run/'student-paired/switch-state.pt',map_location='cpu',weights_only=True)
        actor,_=load_actor(args.checkpoint,'cuda:0');count=len(frozen['episode'])
        cfg,train=task_registry.get_cfgs('smp',play=True);cfg.seed=42;cfg.auto_reset=False;cfg.episode_length_s=31.
        cfg.commands['standup']=SmpCommandCfg();cfg.events['reset_pose']=EventTermCfg(func=reset_pose,mode='reset')
        cfg.terminations['inverted']=TerminationTermCfg(func=inverted);cfg.rewards={}
        cfg.metrics['source_balance']=MetricsTermCfg(func=balance_substep,per_substep=True,reduce='last')
        cfg.actions['pd']=ParkingCfg(**{k:v for k,v in vars(cfg.actions['pd']).items() if k!='class_type'},parking_mode='student')
        cfg.actions['pd'].action_delay_s=None;cfg.actions['pd'].randomize_delays=False;cfg.actions['pd'].action_delay_choices_s=(.002,.004)
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=count,device='cuda:0')
        try:
            raw=env.unwrapped;raw.reset(seed=42)
            raw._source_weight=float(raw.sim.get_default_field('body_mass')[raw.scene['robot'].indexing.body_ids].sum())*9.81
            raw._source_probe=dict(live=torch.ones(count,dtype=torch.bool,device=raw.device),hold=torch.zeros(count,dtype=torch.long,device=raw.device),
                strict_run=torch.zeros(count,dtype=torch.long,device=raw.device),strict_ever=torch.zeros(count,dtype=torch.bool,device=raw.device))
            obs,_,_,_=env.step(torch.zeros(count,6,device=raw.device))
            action=raw.action_manager.get_term('pd');restore_switch(raw,action,obs,frozen)
            qpos=[];qvel=[];actions=[];observations=[]
            for _ in range(5):
                observations.append(obs['actor'].cpu().numpy().copy());output=actor.mlp(obs['actor']);actions.append(output.cpu().numpy().copy())
                obs,_,_,_=env.step(output);qpos.append(raw.sim.data.qpos.clone().cpu().numpy());qvel.append(raw.sim.data.qvel.clone().cpu().numpy())
            with np.load(args.run/'student-paired/trace.npz') as source:
                differences={k:float(abs(np.asarray(value)-source[k][1000:1005]).max()) for k,value in
                    (('qpos',qpos),('qvel',qvel),('student_action',actions),('observation',observations))}
            passed=(differences['qpos']<=1e-5 and differences['qvel']<=1e-3 and differences['student_action']<=1e-3 and differences['observation']<=1e-3)
            result=dict(passed=passed,optimizer_updates=0,frames_replayed=5,num_envs=count,differences=differences,
                snapshot_sha256=digest(args.run/'student-paired/switch-state.pt'),source_sha256=digest(__file__),
                scope='Same frozen10s physics/control/teacher/sensor/RNG state and unchanged student action, fresh env; finite5-tick replay check.')
            (args.run/'restore-check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
            assert passed,'Canonical restore does not reproduce student continuation within declared tolerances'
        finally:env.close()

    p=argparse.ArgumentParser(description=check_bc_parking_restore.__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);check(p.parse_args())


def diagnose_aligned_bc_braking():
    """Train-only live student/teacher braking probes and actual takeover; no optimizer."""
    import argparse,copy,json,math,shutil
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import torch
    from ct_mjlab.bc import load_actor,ALIGNED_LABEL_REFERENCE
    from ct_mjlab.wheel_angles import HANDOVER_OBSERVATION_CONTRACT
    from ct_mjlab.envs.chuanliantui import multimode_observations as observations
    from ct_mjlab.envs.chuanliantui.huananhu_action import HuananhuPdAction
    from ct_mjlab.teacher.standup import DONE
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest,ROOT
    from scripts.agent.imitation.check_bc_local_feedback import frozen_state,pd_request,read_inputs,teacher_target
    from scripts.agent.imitation import collect_reference_bc as collection

    ANCHORS=(8.,9.99,15.,20.,25.)
    PERTURBATIONS=(('pitch_rad',math.radians(.5)),('wheel_forward_rad_s',.25),
                   ('wheel_encoder_shift_m',.01),('lqr_position_integral_shift_m',.01))


    @torch.inference_mode()
    def run(args):
        torch.set_num_threads(1)
        actor,saved=load_actor(args.checkpoint,'cuda:0')
        assert saved['dataset']['observation_contract']==HANDOVER_OBSERVATION_CONTRACT
        assert saved['dataset']['label_reference']==ALIGNED_LABEL_REFERENCE
        immutable={str(p):digest(p) for p in (args.checkpoint,args.dataset,args.pose_dataset,
            ROOT/'resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml')}
        before={k:v.clone() for k,v in actor.state_dict().items()}
        probes={};extras=[];branch_errors=[]
        class ProbedAction(collection.AlignedAction):
            def process_actions(self,actions):
                tick=getattr(self,'diagnostic_tick',0);self.diagnostic_tick=tick+1
                sample=tick in {round(t/.01) for t in ANCHORS}
                baseline=None
                if sample:
                    history=copy.deepcopy(self.teacher.controller)
                    obs=observations.get_state(self._env).actor().clone()
                    q=self._env.sim.data.qpos[:,self._motor_q_adr].clone()
                    dq=self._env.sim.data.qvel[:,self._motor_v_adr].clone()
                    inputs={k:v.clone() for k,v in read_inputs(self).items()}
                    inputs['position_reference']=observations.get_state(self._env).wheel_angle_handover_latched.clone()
                    valid=(self._env._source_probe['live']&(self._env._source_probe['hold']>=500)&
                           (history.standup.phase==DONE)&~history.air.flight&self.balance_synchronized)
                    assert valid.any()
                    predicted=actor.mlp(obs)
                    torch.testing.assert_close(predicted,actions,atol=2e-6,rtol=2e-6)
                    baseline,desired=teacher_target(self,copy.deepcopy(history),inputs,q,dq)
                    entry=dict(valid=valid.cpu().numpy(),observation=obs.cpu().numpy(),
                        physical_q=q.cpu().numpy(),physical_dq=dq.cpu().numpy(),
                        **{'base.teacher.target':baseline.cpu().numpy(),
                           'base.teacher.torque':pd_request(self,baseline,q,dq).cpu().numpy(),
                           'base.student.target':actions.cpu().numpy(),
                           'base.student.torque':pd_request(self,actions,q,dq).cpu().numpy()})
                    for variable,amplitude in PERTURBATIONS:
                        for sign in (-1,1):
                            delta=sign*amplitude;altered=obs.clone();physical_dq=dq.clone();physical_q=q.clone()
                            measurement={k:v.clone() for k,v in inputs.items()};controller=copy.deepcopy(history)
                            if variable=='pitch_rad':
                                measurement['pitch']+=delta
                                measurement['upright']=measurement['roll'].cos()*measurement['pitch'].cos()
                                angle=torch.asin(obs[:,7].clamp(-1,1))+delta;roll=torch.atan2(-obs[:,8],-obs[:,9])
                                altered[:,7]=angle.sin();altered[:,8]=-roll.sin()*angle.cos();altered[:,9]=-roll.cos()*angle.cos()
                            elif variable=='wheel_forward_rad_s':
                                measurement['wheel_speed']+=delta
                                physical_dq[:,2]+=delta;physical_dq[:,5]-=delta
                                altered[:,20]+=delta*.1;altered[:,21]-=delta*.1
                            elif variable=='wheel_encoder_shift_m':
                                # 只改编码器位置；LQR速度融合与位置积分历史保持原样。
                                physical_q[:,2]+=delta/.06;physical_q[:,5]-=delta/.06
                                altered[:,14]+=delta/.06;altered[:,15]-=delta/.06
                            else:
                                # 这是内部参考反事实，不伪装成同一个物理传感器扰动。
                                controller.pos+=delta
                            target,_=teacher_target(self,controller,measurement,physical_q,physical_dq)
                            for name,value in (('teacher',target),('student',actor.mlp(altered))):
                                prefix=f'{variable}.{sign}.{name}'
                                entry[prefix+'.target']=value.cpu().numpy()
                                entry[prefix+'.torque']=pd_request(self,value,physical_q,physical_dq).cpu().numpy()
                    np.savez_compressed(args.output/f'controller-{tick}.npz',**frozen_state(history),
                        **{'input.'+k:v.cpu().numpy() for k,v in inputs.items()})
                super().process_actions(actions)
                if baseline is not None:
                    torch.testing.assert_close(baseline[valid],self.label[valid],atol=2e-6,rtol=2e-6)
                    torch.testing.assert_close(desired[valid],self.teacher.torques[valid],atol=2e-6,rtol=2e-6)
                    branch_errors.append(float(abs(baseline[valid]-self.label[valid]).max()))
                    probes[tick]=entry
                if args.branch=='student':
                    # 教师只旁路观察；所有真实动作仍来自冻结学生，禁止导出查询标签训练。
                    self.selected.zero_();self.label_eligible.zero_()
                    HuananhuPdAction.process_actions(self,actions)
                c=self.teacher.controller
                extras.append(dict(teacher_x=c.x.cpu().numpy().copy(),teacher_air=c.air.flight.cpu().numpy().copy(),
                    teacher_yaw_target=c.yaw_target.cpu().numpy().copy(),
                    teacher_wheel_contributions=c.contributions[:,:2].cpu().numpy().copy(),
                    teacher_requested=self.teacher.torques.cpu().numpy().copy(),
                    student_requested=pd_request(self,actions,self._source_q,self._source_dq).cpu().numpy().copy()))
        call=SimpleNamespace(base=args.dataset,pose_dataset=args.pose_dataset,mode='takeover',checkpoint=args.checkpoint,
            wheel_angle_slots=True,wheel_angle_handover_reset=True,legacy_zero_wheel=False,
            takeover_s=10.,duration_s=30.,output=args.output,device='cuda:0',fill_missing_groups=None,all_delay_pairs=False)
        with patch.object(collection,'AlignedAction',ProbedAction):collection.collect(call)
        path=args.output/'trace.npz'
        with np.load(path) as d:arrays={k:d[k] for k in d.files}
        arrays.update({k:np.asarray([x[k] for x in extras]) for k in extras[0]})
        np.savez_compressed(path,**arrays)
        archive={f'{tick}.{key}':value for tick,entry in probes.items() for key,value in entry.items()}
        np.savez_compressed(args.output/'probes.npz',**archive)
        result_path=args.output/'result.json';r=json.loads(result_path.read_text())
        assert r['base_motion_fingerprint']==saved['dataset']['motion_fingerprint']
        train=set(saved['dataset']['group_split']['train']);heldout=set(saved['dataset']['group_split']['validation'])
        assert {x['group_id'] for x in r['rows']}==train and len(train)==39 and len(heldout)==10 and not train&heldout
        for row in r['rows']:
            if args.branch=='student':
                row['rejection_reasons']=[x for x in row['rejection_reasons'] if x not in ('teacher_fault','no_supported_takeover')]
                row['qualified']=not row['rejection_reasons']
        if args.branch=='student':
            assert not arrays['teacher_selected'].any() and not arrays['label_valid'].any()
            np.testing.assert_array_equal(arrays['applied_action'],arrays['student_action'])
            r.update(correction_schema='ct_bc_diagnostic_queries_v1',teacher_queries_only=True,independent_student_control=True,
                valid_correction_frames=0,qualified=sum(x['qualified'] for x in r['rows']))
        else:
            np.testing.assert_array_equal(arrays['applied_action'],np.where(arrays['teacher_selected'][...,None],arrays['label'],arrays['student_action']))
        for key,value in before.items():torch.testing.assert_close(value,actor.state_dict()[key],atol=0,rtol=0)
        for name,sha in immutable.items():assert digest(name)==sha
        sources={}
        for source in (Path(__file__),ROOT/'scripts/agent/imitation/check_bc_local_feedback.py'):
            name=str(source.relative_to(ROOT));target=args.output/'snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target);sources[name]=digest(source)
        r['source_sha256'].update(sources)
        r.update(branch=args.branch,trace_sha256=digest(path),probes_sha256=digest(args.output/'probes.npz'),
            anchor_times_s=list(ANCHORS),perturbations=[dict(variable=k,amplitude=v) for k,v in PERTURBATIONS],
            max_cloned_teacher_vs_live_action_difference=max(branch_errors),models_unchanged=True,
            checkpoint_total_actor_updates=saved['total_actor_updates'],immutable_sha256=immutable,
            pose_dataset_sha256=digest(args.pose_dataset),optimizer_updates=0,
            diagnostic_query_labels_exported_for_training=False,
            scope='Train39 poses x4 delays; physical dynamics unchanged. Student branch never applies teacher. Teacher branch actually takes over at10s without resetting shared position. Local probes are nominal requests, not delayed physical perturbations.')
        result_path.write_text(json.dumps(r,indent=2)+'\n')
        print(json.dumps({k:r[k] for k in ('branch','num_envs','qualified','valid_correction_frames','max_cloned_teacher_vs_live_action_difference')},indent=2),flush=True)

    p=argparse.ArgumentParser(description=diagnose_aligned_bc_braking.__doc__)
    for name in ('dataset','pose-dataset','checkpoint','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--branch',choices=('student','teacher'),required=True);run(p.parse_args())


def render_aligned_bc_braking():
    """Render actual 30s independent-student/teacher-takeover cases and source plots."""
    import argparse,json
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from ct_mjlab.envs import task_registry
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    def render(args):
        a=json.loads((args.run/'assessment.json').read_text());assert a['artifact_checks_passed']
        reports={b:json.loads((args.run/b/'result.json').read_text()) for b in ('student','teacher')}
        selected=[]
        qualified=next((r['env'] for r in a['cases']['teacher'] if r['qualified'] and not a['cases']['student'][r['env']]['qualified']),None)
        if qualified is None:qualified=next((r['env'] for r in a['cases']['teacher'] if r['qualified']),None)
        failed=next((r['env'] for r in a['cases']['teacher'] if not r['qualified']),None)
        if qualified is not None:selected.append(('qualified-teacher',qualified))
        if failed is not None:selected.append(('rejected-teacher',failed))
        data={}
        for branch,r in reports.items():
            assert digest(args.run/branch/'trace.npz')==r['trace_sha256']
            with np.load(args.run/branch/'trace.npz') as d:
                data[branch]={k:d[k][:,[case for _,case in selected]].copy() for k in ('qpos','qvel','features','alive','teacher_x','teacher_requested','student_requested','source_dq','actuator_torque','observation')}
                data[branch]['initial_qpos']=d['initial_qpos'][[case for _,case in selected]].copy()
                data[branch]['time']=d['time'].copy()
                data[branch]['wheel_angle_handover_latched']=d['wheel_angle_handover_latched'][:,[case for _,case in selected]].copy()
        args.output.mkdir(parents=True,exist_ok=False)
        cfg,training=task_registry.get_cfgs('smp',play=True)
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=training,num_envs=1);renderer=None;movies=[]
        try:
            model=env.unwrapped.sim.mj_model;model.vis.global_.offwidth=640;model.vis.global_.offheight=360
            renderer=mujoco.Renderer(model,width=640,height=360);physical=mujoco.MjData(model)
            camera=mujoco.MjvCamera();camera.azimuth=100;camera.elevation=-18;camera.distance=1.25
            option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
            font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',17)
            for j,(kind,case) in enumerate(selected):
                path=args.output/f'{kind}-case{case}.mp4'
                for branch in data:
                    initial=data[branch]['initial_qpos'][j]
                    data[branch]['qpos'][:,j,:2]-=initial[:2];initial[:2]=0.
                with imageio.get_writer(path,fps=60,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-movflags','+faststart']) as writer:
                    for frame in range(1800):
                        t=frame/60;k=min(2999,max(0,round(t/.01)-1));canvas=Image.new('RGB',(1280,490),'#18212b');draw=ImageDraw.Draw(canvas)
                        for panel,branch in enumerate(('student','teacher')):
                            d=data[branch];r=reports[branch]['rows'][case];verdict=a['cases'][branch][case]
                            length=int(d['alive'][:,j].sum());at=min(k,max(length-1,0))
                            physical.qpos[:]=d['initial_qpos'][j] if frame==0 else d['qpos'][at,j]
                            physical.qvel[:]=0 if frame==0 or k>=length else d['qvel'][at,j]
                            camera.lookat[:]=[physical.qpos[0],physical.qpos[1],.20]
                            mujoco.mj_forward(model,physical);renderer.update_scene(physical,camera=camera,scene_option=option)
                            x=panel*640;canvas.paste(Image.fromarray(renderer.render()),(x,130))
                            title='学生独立运行30秒' if branch=='student' else '学生10秒→LQR实际接管'
                            owner='学生控制' if branch=='student' or t<10. else '教师控制（共享位置参考不重锁）'
                            draw.text((x+10,5),title+' | 未新增训练',font=font,fill='white')
                            draw.text((x+10,31),f'{owner} | t={t:.2f}s | 腿/轮 {r["leg_delay_s"]*1000:.0f}/{r["wheel_delay_s"]*1000:.0f}ms',font=font,fill='white')
                            draw.text((x+10,57),f'机体前向速度 {d["features"][at,j,4]:+.4f}m/s | 总位移 {np.linalg.norm(physical.qpos[:2]):.2f}m',font=font,fill='white')
                            drift=np.linalg.norm(d['qpos'][at,j,:2]-d['qpos'][2499,j,:2])*100 if at>=2499 else 0.
                            text=('全回合停车合格' if verdict['qualified'] else '全回合停车未过')+f' | 25秒后位移 {drift:.2f}cm'
                            if k>=length:text='已终止后定格 | '+text
                            draw.text((x+10,83),text,font=font,fill='white' if verdict['qualified'] else '#ffbbbb')
                            draw.text((x+10,107),'同初态；展示各分支真实完整轨迹',font=font,fill='white')
                        writer.append_data(np.asarray(canvas))
                        if frame%600==0:print(f'{kind} frame={frame}/1800',flush=True)
                with imageio.get_reader(path) as reader:
                    assert reader.count_frames()==1800
                    for frame in (60,600,1200,1799):imageio.imwrite(args.output/f'{kind}-case{case}-{frame:04d}.png',reader.get_data(frame))
                movies.append(dict(path=path.name,kind=kind,case=case,frames=1800,fps=60,sha256=digest(path),
                    student_qualified=a['cases']['student'][case]['qualified'],teacher_qualified=a['cases']['teacher'][case]['qualified']))
                # 同一已记录学生轨迹上的参考及教师请求；不把旁路请求当实际执行力矩。
                d=data['student'];time=d['time'];live=d['alive'][:,j]
                fig,axes=plt.subplots(4,1,figsize=(10,11),sharex=True)
                for branch,color in (('student','tab:blue'),('teacher','tab:orange')):
                    b=data[branch];mask=b['alive'][:,j]
                    axes[0].plot(time[mask],b['features'][mask,j,4],label=branch,color=color)
                    axes[3].plot(time[mask],np.linalg.norm(b['qpos'][mask,j,:2],axis=-1),label=branch,color=color)
                axes[0].axhline(.01,color='grey',ls=':');axes[0].axhline(-.01,color='grey',ls=':')
                axes[0].set_ylabel('Body forward speed (m/s)')
                axes[1].plot(time[live],.03*(d['observation'][live,j,14]-d['observation'][live,j,15]),label='signed wheel travel, R=0.06m')
                axes[1].plot(time[live],d['teacher_x'][live,j,0],label='LQR velocity-error integral')
                axes[1].set_ylabel('Position / integral (m)')
                for owner,color in (('student','tab:blue'),('teacher','tab:orange')):
                    values=d[owner+'_requested'][live,j]
                    axes[2].plot(time[live],(values[:,2]-values[:,5])*.5,label=owner+' nominal request',color=color)
                axes[2].set_ylabel('Forward wheel request (Nm)')
                axes[3].set_ylabel('Root XY displacement (m)');axes[3].set_xlabel('Time (s)')
                for ax in axes:ax.axvline(10,color='black',ls='--',alpha=.6);ax.grid(alpha=.25);ax.legend()
                fig.suptitle(f'Case {case}: actual closed loops; teacher requests in panel3 are queries on student states')
                fig.tight_layout();fig.savefig(args.output/f'{kind}-case{case}-signals.png',dpi=150);plt.close(fig)
            (args.output/'videos.json').write_text(json.dumps(dict(movies=movies,optimizer_updates=0,
                checkpoint_sha256=a['checkpoint_sha256'],renderer_sha256=digest(__file__),
                selection='First qualified teacher with unqualified student if present, otherwise first qualified teacher; also first rejected teacher.',
                prefix='Own actual trajectories; no state restoration or prefix splicing. Prefix equality is separately measured in assessment.'),indent=2)+'\n')
        finally:
            if renderer is not None:renderer.close()
            env.close()

    p=argparse.ArgumentParser(description=render_aligned_bc_braking.__doc__)
    for name in ('run','output'):p.add_argument('--'+name,type=Path,required=True)
    render(p.parse_args())


def render_bc_braking():
    """Render full accepted/rejected braking traces without re-integrating physics."""
    import argparse,json
    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    def render(args):
        r=json.loads((args.run/'result.json').read_text())
        assert digest(args.run/'trace.npz')==r['trace_sha256'] and digest(MODEL_XML)==r['xml_sha256']
        good=next(row for row in r['rows'] if row['qualified'])
        bad=next((row for row in r['rows'] if not row['qualified'] and row['group_id']==good['group_id']),None)
        if bad is None:bad=next((row for row in r['rows'] if not row['qualified']),None)
        rows=[good]+([] if bad is None else [bad]);ids=[row['env'] for row in rows]
        with np.load(args.run/'trace.npz') as d:
            q=d['qpos'][:,ids].copy();v=d['qvel'][:,ids].copy();f=d['features'][:,ids].copy()
            initial=d['initial_qpos'][ids].copy();phase=d['teacher_phase'][:,ids].copy()
        q[:,:,:2]-=initial[None,:,:2];initial[:,:2]=0.
        cfg,train=task_registry.get_cfgs('smp',play=True)
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=1)
        renderer=None
        try:
            model=env.unwrapped.sim.mj_model;model.vis.global_.offwidth=640;model.vis.global_.offheight=360
            renderer=mujoco.Renderer(model,width=640,height=360);data=mujoco.MjData(model)
            camera=mujoco.MjvCamera();camera.azimuth=100;camera.elevation=-18;camera.distance=1.25
            option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
            font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',18)
            movie=args.run/'braking-accepted-rejected.mp4';frames=round(r['duration_s']*60)
            with imageio.get_writer(movie,fps=60,codec='libx264',quality=8,macro_block_size=1,
                                   ffmpeg_params=['-movflags','+faststart']) as writer:
                for frame in range(frames):
                    t=frame/60;tick=min(len(q)-1,max(0,round(t/.01)-1))
                    canvas=Image.new('RGB',(640*len(rows),480),'#18212b');draw=ImageDraw.Draw(canvas)
                    for panel,row in enumerate(rows):
                        data.qpos[:]=initial[panel] if frame==0 else q[tick,panel]
                        data.qvel[:]=0 if frame==0 else v[tick,panel]
                        camera.lookat[:]=[data.qpos[0],data.qpos[1],.2]
                        mujoco.mj_forward(model,data);renderer.update_scene(data,camera=camera,scene_option=option)
                        x=640*panel;canvas.paste(Image.fromarray(renderer.render()),(x,120))
                        title='接收：平衡、平滑、停车均合格' if row['qualified'] else '拒收：'+','.join(row['rejection_reasons'])
                        draw.text((x+10,6),title,font=font,fill='white' if row['qualified'] else '#ffaaaa')
                        owner='冻结学生控制' if t<r['takeover_s'] else '同步阶段后LQR制动'
                        draw.text((x+10,33),f'{owner} | t={t:.2f}s | 延迟{row["leg_delay_s"]*1000:.0f}/{row["wheel_delay_s"]*1000:.0f}ms',font=font,fill='white')
                        draw.text((x+10,60),f'v={np.linalg.norm(f[tick,panel,4:6]):.3f}m/s | yaw={f[tick,panel,9]:.3f}rad/s',font=font,fill='white')
                        # 以末5秒段首为参考展示厘米漂移，不能用跟随镜头掩盖移动。
                        drift=np.linalg.norm(q[tick,panel,:2]-q[2499,panel,:2])*100 if t>=25 else 0.
                        draw.text((x+10,87),f'总位移{np.linalg.norm(data.qpos[:2]):.2f}m | 末段位移{drift:.2f}cm | 阶段{phase[tick,panel]}',font=font,fill='white')
                    writer.append_data(np.asarray(canvas))
                    if frame%600==0:print(f'render {frame}/{frames}',flush=True)
            with imageio.get_reader(movie) as reader:
                assert reader.count_frames()==frames
                for index in (0,600,900,1500,frames-1):reader.get_data(index)
                imageio.imwrite(args.run/'braking-27s.png',reader.get_data(1620))
            result=dict(video=movie.name,sha256=digest(movie),fps=60,frames=frames,duration_s=r['duration_s'],
                rows=rows,trace_sha256=r['trace_sha256'],checkpoint_sha256=r['checkpoint_sha256'],renderer_sha256=digest(__file__),
                selection='First qualified env, then first rejected of the same pose if present; otherwise first rejected.',
                scope='Actual full traces at1x speed; only translate world XY for display, no snapshot restore or simulated continuation.')
            (args.run/'videos.json').write_text(json.dumps(result,indent=2)+'\n')
        finally:
            if renderer is not None:renderer.close()
            env.close()

    p=argparse.ArgumentParser(description=render_bc_braking.__doc__);p.add_argument('--run',type=Path,required=True);render(p.parse_args())


def render_bc_braking_takeover():
    """Render actual full student/teacher histories; never splice or restore prefixes."""
    import argparse,json
    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest
    from scripts.agent.imitation.check_bc_braking_takeover import MODES

    NAMES=('学生独立运行','LQR保留旧停车参考','LQR重锁停车参考')


    def render(args):
        r=json.loads((args.run/'result.json').read_text());assessment=json.loads((args.run/'assessment.json').read_text())
        assert digest(args.run/'trace.npz')==r['trace_sha256'] and digest(MODEL_XML)==r['xml_sha256']
        assert assessment['artifact_checks_passed']
        rows=[x for x in r['rows'] if x['mode']=='relock'];selected=[]
        for qualified in (True,False):
            row=next((x for x in rows if x['qualified']==qualified),None)
            if row is not None:selected.append(row['case'])
        n=r['base_cases'];ids=[case+m*n for case in selected for m in range(len(MODES))]
        with np.load(args.run/'trace.npz') as d:
            q=d['qpos'][:,ids].copy();v=d['qvel'][:,ids].copy();f=d['features'][:,ids].copy()
            initial=d['initial_qpos'][ids].copy();alive=d['alive'][:,ids].copy()
        q[:,:,:2]-=initial[None,:,:2];initial[:,:2]=0.
        cfg,train=task_registry.get_cfgs('smp',play=True)
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=1);renderer=None;movies=[]
        try:
            model=env.unwrapped.sim.mj_model;model.vis.global_.offwidth=640;model.vis.global_.offheight=360
            renderer=mujoco.Renderer(model,width=640,height=360);data=mujoco.MjData(model)
            camera=mujoco.MjvCamera();camera.azimuth=100;camera.elevation=-18;camera.distance=1.25
            option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
            font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',17)
            for item,case in enumerate(selected):
                movie=args.run/f'takeover-case{case}.mp4';frame_count=round(r['duration_s']*60)
                with imageio.get_writer(movie,fps=60,codec='libx264',quality=8,macro_block_size=1,
                    ffmpeg_params=['-movflags','+faststart']) as writer:
                    for frame in range(frame_count):
                        t=frame/60;tick=min(len(q)-1,max(0,round(t/.01)-1));canvas=Image.new('RGB',(1920,500),'#18212b');draw=ImageDraw.Draw(canvas)
                        for panel,mode in enumerate(MODES):
                            j=item*len(MODES)+panel;row=r['rows'][case+panel*n]
                            length=int(alive[:,j].sum());at=min(tick,max(length-1,0))
                            data.qpos[:]=initial[j] if frame==0 else q[at,j];data.qvel[:]=0 if frame==0 else v[at,j]
                            camera.lookat[:]=[data.qpos[0],data.qpos[1],.2]
                            mujoco.mj_forward(model,data);renderer.update_scene(data,camera=camera,scene_option=option)
                            x=640*panel;canvas.paste(Image.fromarray(renderer.render()),(x,140))
                            draw.text((x+10,6),NAMES[panel],font=font,fill='white')
                            owner='学生控制（各自实际轨迹）' if t<10 or panel==0 else '教师接管'
                            draw.text((x+10,32),f'{owner} | t={t:.2f}s | 延迟{row["leg_delay_s"]*1000:.0f}/{row["wheel_delay_s"]*1000:.0f}ms',font=font,fill='white')
                            draw.text((x+10,58),f'前向速度{f[at,j,4]:+.3f}m/s | yaw={f[at,j,9]:+.3f}rad/s',font=font,fill='white')
                            drift=np.linalg.norm(q[at,j,:2]-q[2499,j,:2])*100 if t>=25 else 0.
                            draw.text((x+10,84),f'总位移{np.linalg.norm(data.qpos[:2]):.2f}m | 末段位移{drift:.2f}cm',font=font,fill='white')
                            label='本回合停车合格' if row['qualified'] else '本回合停车未过'
                            if tick>=length:label='已终止后定格'
                            draw.text((x+10,110),label+' | 非同状态精确分叉',font=font,fill='white' if row['qualified'] else '#ffbbbb')
                        writer.append_data(np.asarray(canvas))
                        if frame%600==0:print(f'case={case} render={frame}/{frame_count}',flush=True)
                with imageio.get_reader(movie) as reader:
                    assert reader.count_frames()==frame_count==1800
                    for at in (0,600,900,1620,1799):assert reader.get_data(at).shape==(500,1920,3)
                    imageio.imwrite(args.run/f'takeover-case{case}-27s.png',reader.get_data(1620))
                movies.append(dict(case=case,path=movie.name,sha256=digest(movie),frames=frame_count,fps=60,
                    relock_qualified=r['rows'][case+2*n]['qualified'],source_envs=[case+m*n for m in range(len(MODES))]))
            (args.run/'videos.json').write_text(json.dumps(dict(movies=movies,trace_sha256=r['trace_sha256'],checkpoint_sha256=r['checkpoint_sha256'],
                renderer_sha256=digest(__file__),selection='First qualified relock case and first rejected relock case, each with same pose/delay template in the other modes.',
                prefix='Each panel shows its own actual0..30s; no common-prefix splice. Initial states match, prefix trajectories differ numerically.',
                display='Signed body forward velocity; negative means backward. Camera follows actual body; only world XY translation for display.'),indent=2)+'\n')
        finally:
            if renderer is not None:renderer.close()
            env.close()

    p=argparse.ArgumentParser(description=render_bc_braking_takeover.__doc__);p.add_argument('--run',type=Path,required=True);render(p.parse_args())


def render_bc_parking():
    """Render the common student prefix and four real parking continuations at60fps."""
    import argparse,json
    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from ct_mjlab.envs import task_registry
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest

    MODES=('student-restored','warm','relock','balance')
    NAMES=('恢复后学生继续控制','原教师历史接管','重新锁定停车参考','进入平衡并锁定参考')


    def render(args):
        out=args.run;reports={m:json.loads((out/m/'result.json').read_text()) for m in MODES}
        traces={m:np.load(out/m/'trace.npz') for m in MODES}
        for m in MODES:assert digest(out/m/'trace.npz')==reports[m]['trace_sha256']
        with np.load(out/'student-paired/switch-check.npz') as d:invalid=np.flatnonzero(d['teacher_phase']!=3)
        selected=[0]+([int(invalid[0])] if len(invalid) and invalid[0]!=0 else [])
        cfg,train=task_registry.get_cfgs('smp',play=True);env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=1)
        renderer=None;movies=[]
        try:
            model=env.unwrapped.sim.mj_model;model.vis.global_.offwidth=640;model.vis.global_.offheight=360
            renderer=mujoco.Renderer(model,width=640,height=360);data=mujoco.MjData(model);camera=mujoco.MjvCamera()
            camera.azimuth=100;camera.elevation=-18;camera.distance=1.25
            option=mujoco.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
            font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',18)
            b=np.load(out/'student-paired/trace.npz')
            for index in selected:
                frames=[]
                for mode,d in traces.items():
                    row=reports[mode]['rows'][index];length=round(row['observed_s']/.01)
                    q=d['qpos'][:length,index].copy();v=d['qvel'][:length,index].copy();f=d['features'][:length,index].copy()
                    phase=d['teacher_phase'][:length,index].copy()
                    q[:1000]=b['qpos'][:1000,index];v[:1000]=b['qvel'][:1000,index]
                    f[:1000]=b['features'][:1000,index];phase[:1000]=b['teacher_phase'][:1000,index]
                    initial=b['initial_qpos'][index].copy();q[:,:2]-=initial[:2];initial[:2]=0
                    frames.append((q,v,f,phase,initial))
                movie=out/f'parking-restored-env{index}.mp4'
                with imageio.get_writer(movie,fps=60,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-movflags','+faststart']) as writer:
                    for frame in range(1800):
                        t=frame/60;canvas=Image.new('RGB',(1280,920),'#18212b');draw=ImageDraw.Draw(canvas)
                        for panel,(q,v,f,phase,initial) in enumerate(frames):
                            tick=max(0,round(t/.01)-1);ended=tick>=len(q);tick=min(tick,len(q)-1)
                            data.qpos[:]=initial if frame==0 else q[tick];data.qvel[:]=0 if frame==0 or ended else v[tick]
                            camera.lookat[:]=[data.qpos[0],data.qpos[1],.2]
                            mujoco.mj_forward(model,data);renderer.update_scene(data,camera=camera,scene_option=option)
                            x=640*(panel%2);y=460*(panel//2);canvas.paste(Image.fromarray(renderer.render()),(x,y+100))
                            draw.text((x+12,y+8),NAMES[panel],font=font,fill='white')
                            speed=np.linalg.norm(f[tick,4:6]);yaw=f[tick,9]
                            draw.text((x+12,y+37),f't={t:.2f}s | v={speed:.3f}m/s | yaw={yaw:.3f}rad/s',font=font,fill='white')
                            state='共用学生前10秒' if t<10 else ('学生控制' if panel==0 else '教师接管')
                            if panel and t>=10 and phase[tick]==4:state='教师阶段失败'
                            if ended:state='已终止后定格'
                            draw.text((x+12,y+66),f'{state} | 位移 {np.linalg.norm(data.qpos[:2]):.2f}m',font=font,fill='#ffcccc' if state=='教师阶段失败' else 'white')
                        writer.append_data(np.asarray(canvas))
                with imageio.get_reader(movie) as reader:
                    count=reader.count_frames();assert count==1800
                    reader.get_data(0);imageio.imwrite(out/f'parking-restored-env{index}-15s.png',reader.get_data(900));reader.get_data(1799)
                movies.append(dict(env=index,sha256=digest(movie),path=movie.name,frames=1800,fps=60,
                    original_teacher_phase_at_switch=int(b['teacher_phase'][999,index])))
            (out/'videos.json').write_text(json.dumps(dict(renderer_sha256=digest(__file__),
                trace_sha256={m:r['trace_sha256'] for m,r in reports.items()},checkpoint_sha256=reports['student-restored']['checkpoint_sha256'],
                selection='Fixed env0 and first original-teacher-non-DONE case; not selected by outcomes',
                layout=list(NAMES),common_prefix='Canonical student0..10s, then each actual restored-state continuation; discarded warmup never shown',
                camera='Follows actual body at1.25m; displacement and measured velocity/yaw displayed',movies=movies),indent=2)+'\n');b.close()
        finally:
            for d in traces.values():d.close()
            if renderer is not None:renderer.close()
            env.close()

    p=argparse.ArgumentParser(description=render_bc_parking.__doc__);p.add_argument('--run',type=Path,required=True);render(p.parse_args())
