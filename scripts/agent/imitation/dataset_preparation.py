"""imitation / dataset preparation. Run with python -m scripts.agent imitation <action>."""
from pathlib import Path


def prepare_bc_preservation():
    """Generate train-only successful-actor rise and local-feedback retention pairs."""
    import argparse,copy,json,math,shutil
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,load_actor
    from ct_mjlab.bc_preservation import migrate_wheel_actor,SCHEMA
    from ct_mjlab.wheel_angles import HANDOVER_OBSERVATION_CONTRACT
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest
    from scripts.agent.imitation import eval_bc


    @torch.inference_mode()
    def prepare(args):
        torch.set_num_threads(1)
        data=ActionDataset([args.dataset],require_reference=True)
        actor,saved=load_actor(args.checkpoint,'cuda:0')
        actor=migrate_wheel_actor(actor,saved,data.description)
        before={k:v.clone() for k,v in actor.state_dict().items()}
        args.output.mkdir(parents=True,exist_ok=False)
        runtime=copy.deepcopy(saved);runtime['dataset']=data.description
        call=SimpleNamespace(dataset=args.dataset,corrections=[],checkpoint=args.checkpoint,pose_dataset=args.pose_dataset,
            device='cuda:0',split='train',collect_corrections=False,full_precision=False,output=args.output/'rise-rollout')
        rise_run=getattr(args,'rise_run',None) or args.output/'rise-rollout'
        if getattr(args,'rise_run',None) is None:
            with patch.object(eval_bc,'load_actor',return_value=(actor,runtime)):eval_bc.run(call)
        report_path=rise_run/'result.json';report=json.loads(report_path.read_text())
        assert report['checkpoint_sha256']==digest(args.checkpoint) and report['split']=='train'
        assert report['base_motion_fingerprint']==data.motion.fingerprint and report['trace_sha256']==digest(rise_run/'trace.npz')
        if getattr(args,'rise_run',None) is None:
            report.update(diagnostic_only=True,original_training_dataset_fingerprint=saved['dataset']['fingerprint'],
                actor_transform='Legacy39 first-layer columns14,15 zero; all other weights retained',
                dataset_fingerprint_scope='Runtime train pose/observation manifest only')
            report_path.write_text(json.dumps(report,indent=2)+'\n')
        train=set(data.description['group_split']['train']);heldout=set(data.description['group_split']['validation'])
        assert {r['group_id'] for r in report['rows']}==train and not train&heldout
        from mjlab.utils.torch import configure_torch_backends
        configure_torch_backends()
        with np.load(rise_run/'trace.npz') as d:
            success=np.array([r['strict_rise'] and r['final_balance_v31'] and r['full_20s'] for r in report['rows']])
            before_handover=(~d['wheel_angle_handover_latched'] if data.description['observation_contract']==HANDOVER_OBSERVATION_CONTRACT
                else ((d['time']-.01)<2.)[:,None])
            valid=d['alive']&success[None,:]&before_handover
            rise_observation=d['observation'][valid].copy();rise_target=d['action'][valid].copy()
            group=np.asarray([r['group_id'] for r in report['rows']]);rise_group=np.broadcast_to(group,valid.shape)[valid].copy()
            assert not d['actuator_torque'][:20].any()
            live_differences=[]
            for tick in range(200):
                actual=actor.mlp(torch.from_numpy(d['observation'][tick].copy()).cuda()).cpu().numpy()
                np.testing.assert_allclose(actual,d['action'][tick],atol=2e-6,rtol=2e-6)
                live_differences.append(float(abs(actual-d['action'][tick]).max()))
        # 真实控制按完整环境批次复算；训练保留目标另外统一为IEEE FP32。
        configure_torch_backends(allow_tf32=False)
        plus=[];minus=[];groups=[];feedback_sources=[]
        for episode in data.motion.splits['train']:
            assert episode['group_id'] in train
            with np.load(episode['path']) as d:
                obs=d['observation'][[500,750,1000,1250,1500,1750]].copy()
            for variable in ('pitch','wheel_speed'):
                a=obs.copy();b=obs.copy()
                if variable=='pitch':
                    roll=np.arctan2(-obs[:,8],-obs[:,9]);pitch=np.arcsin(obs[:,7].clip(-1,1))
                    for value,sign in ((a,1),(b,-1)):
                        angle=pitch+sign*math.radians(.5)
                        value[:,7]=np.sin(angle);value[:,8]=-np.sin(roll)*np.cos(angle);value[:,9]=-np.cos(roll)*np.cos(angle)
                else:
                    a[:,20]+=.025;a[:,21]-=.025;b[:,20]-=.025;b[:,21]+=.025
                plus.append(a);minus.append(b);groups.extend([episode['group_id']]*len(obs))
            feedback_sources.append(dict(episode_id=episode['episode_id'],sha256=episode['sha256'],group_id=episode['group_id']))
        feedback_plus=np.concatenate(plus);feedback_minus=np.concatenate(minus)
        def predict(obs):
            return torch.cat([actor.mlp(chunk.cuda()).cpu() for chunk in torch.from_numpy(obs).split(4096)])
        rise_actual_action=rise_target
        rise_target=predict(rise_observation).numpy()
        canonical_difference=float(abs(rise_target-rise_actual_action).max())
        delta=predict(feedback_plus)-predict(feedback_minus)
        rise_scale=torch.from_numpy(rise_target).std(0,correction=0).clamp_min(.1)
        feedback_scale=delta.square().mean(0).sqrt().clamp_min(.01)
        pairs=args.output/'pairs.npz'
        np.savez_compressed(pairs,rise_observation=rise_observation,rise_target=rise_target,rise_actual_action=rise_actual_action,rise_group=rise_group,
            feedback_plus=feedback_plus,feedback_minus=feedback_minus,feedback_target_delta=delta.numpy(),
            feedback_group=np.asarray(groups),rise_scale=rise_scale.numpy(),feedback_scale=feedback_scale.numpy())
        root=Path(__file__).resolve().parents[3];sources={}
        for file in list((root/'mjlab_training/src/ct_mjlab').rglob('*.py'))+[
            Path(__file__),root/'scripts/agent/imitation/eval_bc.py',root/'scripts/agent/imitation/check_lqr_student_closed_loop.py',
            root/'scripts/agent/imitation/check_smp_policy_source.py',root/'scripts/agent/imitation/collect_lqr_student.py']:
            name=file.relative_to(root);target=args.output/'snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(file,target);sources[str(name)]=digest(file)
        manifest=dict(schema=SCHEMA,path='pairs.npz',sha256=digest(pairs),optimizer_updates=0,
            checkpoint_sha256=digest(args.checkpoint),initial_actor_updates=saved['total_actor_updates'],
            base_motion_fingerprint=data.motion.fingerprint,observation_contract=data.description['observation_contract'],
            xml_sha256=data.motion.xml_sha256,group_split=data.description['group_split'],
            rise_frames=len(rise_target),rise_successful_episodes=int(success.sum()),rise_pose_groups=len(set(rise_group)),
            feedback_pairs=len(delta),feedback_pose_groups=len(set(groups)),heldout_used=False,
            rise_source_trace_sha256=report['trace_sha256'],rise_source_report_sha256=digest(report_path),
            rise_source_run=str(rise_run),canonical_precision='ieee_fp32',
            max_actual_full_batch_action_difference=max(live_differences),
            max_canonical_fp32_vs_executed_tf32_difference=canonical_difference,
            feedback_sources=feedback_sources,source_sha256=sources,
            constraints=dict(rise='frozen stable actor IEEE FP32 outputs on actual successful rollout states before2s; executed actions stored separately',
                feedback='old actor plus-minus response only; pitch +/-0.5deg, wheel forward +/-0.25rad/s; absolute parking action free'),
            scope='Training poses only. Feedback pairs are synthetic input constraints, not physical perturbation demonstrations or SMP positives.')
        if data.description['observation_contract']==HANDOVER_OBSERVATION_CONTRACT:
            manifest['label_reference']=data.description['label_reference']
            manifest['constraints']['rise']='frozen actor outputs before shared recovery handover only; do not retain old post-rise drift actions'
        (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        for k,v in before.items():torch.testing.assert_close(v,actor.state_dict()[k],atol=0,rtol=0)
        print(json.dumps({k:v for k,v in manifest.items() if k not in ('source_sha256','feedback_sources','group_split')},indent=2))

    p=argparse.ArgumentParser(description=prepare_bc_preservation.__doc__)
    for name in ('dataset','pose-dataset','checkpoint','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--rise-run',type=Path,help='Reuse a verified completed train-only rollout; never reuses heldout states')
    prepare(p.parse_args())


def prepare_reference_bc():
    """Audit recollected shared-reference pairs and assemble all original BC source classes."""
    import argparse
    import hashlib
    import json
    import os

    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,BRAKING_SAMPLING,check_reference_pairs,load_actor,expand_actor,ORDER
    from scripts.agent.imitation.prepare_bc_wheel_dataset import audit_sources


    from scripts.agent.shared.files import sha256 as digest


    def read(path):return json.loads(Path(path).read_text())


    def write(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')


    def continuity(data):
        alive=data['alive'];mask=alive[1:]&alive[:-1]
        np.testing.assert_array_equal(data['reference_state'][1:,...,0][mask],data['reference_state'][:-1,...,5][mask])
        check_reference_pairs(data,data['observation'],alive)
        assert not data['actuator_torque'][:20].any()
        np.testing.assert_allclose(data['observation_time'],data['action_time'],atol=1e-8,rtol=0)
        np.testing.assert_allclose(data['observation_time'],data['time']-.01,atol=1e-8,rtol=0)
        np.testing.assert_allclose(data['source_q'][1:][mask],data['motor_q'][:-1][mask],atol=2e-6,rtol=2e-6)
        np.testing.assert_allclose(data['observation'][1:,...,22:28][mask],
            data['applied_action'][:-1,...,ORDER][mask].clip(-100,100),atol=2e-6,rtol=2e-6)


    @torch.inference_mode()
    def prepare(args):
        torch.set_num_threads(1)
        assert len(args.corrections)==len(args.models)==3
        original=ActionDataset([args.original]);split={s:sorted({e['group_id'] for e in original.motion.splits[s]}) for s in ('train','validation')}
        args.output.mkdir(parents=True,exist_ok=False)
        episodes=[];audits=[];manifest=None
        for source in args.teacher:
            m=read(source);assert m['group_split']==split
            audits.append(dict(source=str(source),**audit_sources(source.parent,m)))
            manifest=m if manifest is None else manifest
            for row in m['episodes']:
                with np.load(source.parent/row['path']) as d:continuity(d)
                target=args.output/'paired'/'accepted'/Path(row['path']).name;target.parent.mkdir(parents=True,exist_ok=True)
                os.link(source.parent/row['path'],target)
                episodes.append(dict(row,path='accepted/'+target.name))
        write(args.output/'paired/dataset.json',dict(manifest,episodes=episodes,assembly_sources=audits))
        base=ActionDataset([args.output/'paired/dataset.json'],require_reference=True)
        assert all({e['group_id'] for e in base.motion.splits[s]}==set(split[s]) for s in split)
        corrections=[];counts=[]
        for source,model,total_updates in zip(args.corrections,args.models,(5000,10000,15000),strict=True):
            report=read(source/'result.json');evidence=audit_sources(source,report)
            assert report['completed'] and report['optimizer_updates']==0 and not report['heldout_used']
            assert report['source_base_motion_fingerprint']==original.motion.fingerprint
            assert report['trace_sha256']==digest(source/'trace.npz')
            assert len(report['rows'])==156 and {r['group_id'] for r in report['rows']}==set(split['train'])
            actor,saved=load_actor(model,'cuda:0')
            assert saved.get('total_actor_updates',saved['iteration'])==total_updates
            assert digest(model)==report['checkpoint_sha256']
            for s in split:assert {e['group_id'] for e in saved['dataset']['splits'][s]}==set(split[s])
            from mjlab.utils.torch import configure_torch_backends
            configure_torch_backends()
            with np.load(source/'trace.npz') as d:
                continuity(d);valid=d['label_valid']&d['alive']
                assert valid.sum()==report['valid_correction_frames'] and not (valid&d['target_clipped']).any()
                np.testing.assert_array_equal(d['applied_action'],np.where(d['teacher_selected'][...,None],d['label'],d['student_action']))
                for tick in np.linspace(0,len(d['time'])-1,16).round().astype(int):
                    predicted=actor.mlp(torch.from_numpy(d['observation'][tick,:,:39].copy()).cuda()).cpu().numpy()
                    np.testing.assert_allclose(predicted,d['student_action'][tick],atol=2e-6,rtol=2e-6)
                if report['teacher_queries_only']:
                    assert not d['teacher_selected'].any()
                else:
                    qualified=np.array([r['qualified'] for r in report['rows']])
                    assert not valid[:1000].any() and not valid[:,~qualified].any()
                    assert d['teacher_selected'][valid].all() and not d['teacher_fault'][valid].any()
                    assert (d['reference_events'][1000,qualified]&2).all()
                counts.append(dict(source=str(source),candidates=len(report['rows']),qualified=report['qualified'],
                    valid_frames=int(valid.sum()),teacher_queries_only=report['teacher_queries_only'],audit=evidence))
            target=args.output/source.name;target.mkdir()
            os.link(source/'trace.npz',target/'trace.npz')
            write(target/'result.json',dict(report,base_motion_fingerprint=base.motion.fingerprint,
                checked_assembly=dict(original_report_sha256=digest(source/'result.json'),assembler_sha256=digest(__file__))))
            corrections.append(target)
        mixed=ActionDataset([args.output/'paired/dataset.json'],corrections,action_sampling=BRAKING_SAMPLING,require_reference=True)
        old,saved=load_actor(args.init,'cuda:0');expanded=expand_actor(old,41,'cuda:0')
        inputs,_=mixed.sample('validation',2048,torch.Generator().manual_seed(714));inputs=inputs.cuda()
        expected=old.mlp(inputs[:,:39].contiguous());actual=expanded.mlp(inputs)
        torch.testing.assert_close(expected,actual,atol=2e-5,rtol=2e-5)
        changed=inputs.clone();changed[:,39:]=torch.linspace(-100,100,len(changed),device='cuda')[:,None]
        torch.testing.assert_close(actual,expanded.mlp(changed),atol=0,rtol=0)
        for name,value in old.state_dict().items():
            new=expanded.state_dict()[name]
            if new.shape!=value.shape:
                torch.testing.assert_close(new[:,:39],value,atol=0,rtol=0);assert not new[:,39:].any()
            else:torch.testing.assert_close(new,value,atol=0,rtol=0)
        result=dict(passed=True,optimizer_updates=0,dataset=mixed.description,correction_sources=counts,
            original_group_split=split,base_episodes=len(episodes),all_original_pose_groups_preserved=True,
            old_learned_parameters_preserved=True,new_input_weights_zero=True,
            max_initialization_action_difference=float((expected-actual).abs().max()),
            checkpoint_sha256=digest(args.init),assembler_sha256=digest(__file__),
            scope='Recollected sources, aligned pre-step reference recurrence, actual/query ownership, no training or heldout correction labels')
        write(args.output/'check.json',result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('dataset','original_group_split')},indent=2))

    p=argparse.ArgumentParser(description=prepare_reference_bc.__doc__);p.add_argument('--original',type=Path,required=True)
    p.add_argument('--teacher',type=Path,action='append',required=True);p.add_argument('--corrections',type=Path,action='append',required=True)
    p.add_argument('--models',type=Path,action='append',required=True);p.add_argument('--init',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);prepare(p.parse_args())


def prepare_wheel_angle_bc():
    """Audit fresh wheel-angle actor39 teacher pairs and assemble fixed pose splits."""
    import argparse,json,os
    from types import SimpleNamespace
    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,LEGACY_SAMPLING,ALIGNED_LABEL_REFERENCE,build_actor,check_handover_wheel_pairs
    from ct_mjlab.scripts.train_bc import train
    from ct_mjlab import wheel_angles
    from scripts.agent.imitation.prepare_bc_wheel_dataset import audit_sources,digest,read,write


    def prepare(args):
        torch.set_num_threads(1)
        original=ActionDataset([args.original])
        expected={s:{e['group_id'] for e in original.motion.splits[s]} for s in ('train','validation')}
        poses={}
        for e in original.motion.episodes:
            with np.load(e['path']) as d:poses[e['group_id']]=(d['initial_qpos'].copy(),d['initial_qvel'].copy())
        args.output.mkdir(parents=True,exist_ok=False)
        episodes=[];audits=[];manifest=None
        for source in args.dataset:
            m=read(source);profile=wheel_angles.PROFILES[m['observation_contract']]
            assert m['wheel_angles']==profile['wheel_angles'] and m['action_pair_schema']==profile['pair_schema']
            if manifest is not None:assert m['observation_contract']==manifest['observation_contract']
            assert read(source.parent/'report.json')['complete']
            evidence=audit_sources(source.parent,m);audits.append(dict(source=str(source),**evidence))
            assert all(set(m['group_split'][s])==expected[s] for s in expected)
            manifest=m if manifest is None else manifest
            for row in m['episodes']:
                path=source.parent/row['path'];assert digest(path)==row['sha256']
                with np.load(path) as d:
                    assert d['alive'].all() and not d['done'][:-1].any() and len(d['time'])==2000
                    assert d['teacher_selected'].all() and not d['fault'].any() and not d['target_clipped'].any()
                    assert not d['actuator_torque'][:20].any() and d['observation'].shape==(2000,39)
                    assert not any(key.startswith('reference_') for key in d.files)
                    np.testing.assert_array_equal(d['action'],d['label'])
                    np.testing.assert_array_equal(d['action'],d['applied_action'])
                    np.testing.assert_allclose(d['initial_qpos'][2:],poses[row['group_id']][0][2:],atol=0,rtol=0)
                    np.testing.assert_array_equal(d['initial_qvel'],poses[row['group_id']][1])
                    angles=(check_handover_wheel_pairs(d,d['source_motor_q'],d['observation']).clip(-100,100)
                        if m['observation_contract']==wheel_angles.HANDOVER_OBSERVATION_CONTRACT else
                        (d['source_motor_q'][:,[2,5]]-d['source_motor_q'][0,[2,5]]).clip(-100,100))
                    np.testing.assert_allclose(d['observation'][:,14:16],angles,atol=2e-6,rtol=2e-6)
                target=args.output/'paired'/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
                os.link(path,target);episodes.append(row)
        assert len({e['episode_id'] for e in episodes})==len(episodes)
        combined=args.output/'paired/dataset.json'
        write(combined,dict(manifest,episodes=episodes,assembly_sources=audits))
        data=ActionDataset([combined],require_reference=True)
        actual={s:{e['group_id'] for e in data.motion.splits[s]} for s in expected}
        assert all(actual[s]<=expected[s] and actual[s] for s in expected)
        # 共享参考重采保留原始分组；不把未通过停车筛选的示范补入训练集。
        if manifest['label_reference']!=ALIGNED_LABEL_REFERENCE:assert actual['train']==expected['train']
        # 同为39维的旧接口也必须被拒绝，检查应在创建优化器／输出目录之前结束。
        try:
            train(SimpleNamespace(iterations=1,batch_size=2,save_every=1,seed=42,device='cpu',
                dataset=[combined],corrections=[],action_sampling=LEGACY_SAMPLING,init=args.old_checkpoint,
                expand_observations=False,output=args.output/'forbidden-old-init',lr=.001))
        except ValueError as error:
            assert 'observation contracts differ' in str(error);rejection=str(error)
        else:raise AssertionError('Old39 initialization must not silently enter new wheel-angle39 training')
        assert not (args.output/'forbidden-old-init').exists()
        actor=build_actor(observation_dim=39);before={k:v.clone() for k,v in actor.state_dict().items()}
        obs,target=data.sample('train',32,torch.Generator().manual_seed(42))
        loss=(actor.mlp(obs)-target).square().mean();loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())
        for name,value in actor.state_dict().items():torch.testing.assert_close(value,before[name],atol=0,rtol=0)
        result=dict(passed=True,optimizer_updates=0,observation_contract=manifest['observation_contract'],
            dataset=data.description,teacher_episodes=len(episodes),all_original_training_pose_groups_preserved=actual['train']==expected['train'],
            qualified_pose_group_counts={s:len(v) for s,v in actual.items()},
            missing_qualified_training_groups=sorted(expected['train']-actual['train']),
            missing_qualified_validation_groups=sorted(expected['validation']-actual['validation']),
            evaluation_pose_manifest=str(args.original),evaluation_pose_manifest_sha256=digest(args.original),
            same_dimension_old39_initialization_rejected=True,old_initialization_error=rejection,
            original_pose_group_counts={s:len(v) for s,v in expected.items()},
            actor_dim=39,critic_dim=82,finite_loss_and_gradients=True,parameters_unchanged=True,
            actual_teacher_labels_only=True,startup_actual_force_zero=True,no_LQR_observation_sidecar_fields=True,
            source_audits=audits,checker_sha256=digest(__file__),
            scope='Fresh teacher pairing, wheel-angle fields, fixed split, source integrity and zero-update training precheck; no behavior claim')
        write(args.output/'check.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='dataset'},indent=2))

    p=argparse.ArgumentParser(description=prepare_wheel_angle_bc.__doc__);p.add_argument('--dataset',type=Path,action='append',required=True)
    p.add_argument('--original',type=Path,required=True);p.add_argument('--old-checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);prepare(p.parse_args())


def prepare_wheel_angle_bc_recovery():
    """Keep full parking-qualified recoveries and separately screened early rise labels."""
    import argparse,json,os
    import numpy as np
    from scripts.agent.imitation.prepare_bc_wheel_dataset import audit_sources,digest,write


    def prepare(args):
        report=json.loads((args.source/'result.json').read_text())
        assert report['teacher_queries_only'] is False and not report['heldout_used']
        assert report['trace_sha256']==digest(args.source/'trace.npz')
        audit_sources(args.source,report)
        assert report.get('wheel_angles') and .2<=report['takeover_s']<2.
        with np.load(args.source/'trace.npz') as archive:arrays={k:archive[k] for k in archive.files}
        time=arrays['time'];rise_time=(time>report['takeover_s'])&(time<=2.)
        last=int(np.flatnonzero(time<=2.)[-1]);rise=[]
        for row in report['rows']:
            i=row['env'];q=row['quality']
            # 起立段需在2秒已进入平衡且连续轮支撑0.5秒，随后完整保持双轮平衡。
            good=bool(q['full'] and q['strict_rise'] and q['final_balance'] and q['finite'] and
                not q['body_contact'] and q['height']<=.03 and q['tilt']<=np.deg2rad(25) and
                arrays['teacher_phase'][last,i]==3 and arrays['balance_hold'][last,i]>=250 and
                not arrays['teacher_fault'][rise_time,i].any() and not arrays['target_clipped'][rise_time,i].any())
            row['rise_qualified']=good;rise.append(good)
        qualified=np.array([r['qualified'] for r in report['rows']])
        allowed=qualified[None,:]|((time<=2.)[:,None]&np.array(rise)[None,:])
        valid=(arrays['alive']&arrays['label_eligible']&arrays['teacher_selected']&allowed&
            (time>report['takeover_s'])[:,None])
        assert valid.sum()>arrays['label_valid'].sum()
        assert np.all(valid[arrays['label_valid']])
        original_labels_sha=digest(args.source/'trace.npz')
        arrays['label_valid']=valid
        args.output.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(args.output/'trace.npz',**arrays)
        for path in (args.source/'snapshot').rglob('*'):
            if path.is_file():
                target=args.output/'snapshot'/path.relative_to(args.source/'snapshot')
                target.parent.mkdir(parents=True,exist_ok=True);os.link(path,target)
        for name in ('plan.json','env.yaml'):os.link(args.source/name,args.output/name)
        report.update(label_scope='qualified_full_recoveries_plus_rise_only_v1',
            valid_correction_frames=int(valid.sum()),trace_sha256=digest(args.output/'trace.npz'),
            rise_qualified=sum(rise),
            derived_from=dict(source=str(args.source),trace_sha256=original_labels_sha,
                result_sha256=digest(args.source/'result.json'),exporter_sha256=digest(Path(__file__))),
            rise_only_rule='2s balance stage and 0.5s continuous wheel support; full episode, strict rise, final balance, contact/height/tilt, and no early teacher fault or target clipping; only actions before 2s',
            note='Parking qualification and every state/action remain unchanged. Only label_valid adds screened early rise labels; no heldout or SMP positive trajectories imported')
        write(args.output/'result.json',report)
        print(json.dumps(dict(qualified_parking=report['qualified'],qualified_rise=report['rise_qualified'],
            valid_correction_frames=report['valid_correction_frames'],optimizer_updates=0),indent=2))

    p=argparse.ArgumentParser(description=prepare_wheel_angle_bc_recovery.__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    prepare(p.parse_args())
