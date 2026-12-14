"""supermimic / v13 diagnostics. Run with python -m scripts.agent supermimic <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def analyze_v13_history_data():
    """Read-only audit of original V13 delay coverage and recorded history alignment."""
    import numpy as np
    import torch

    ROOT=Path(__file__).resolve().parents[3]
    RUN=ROOT/'logs/mjlab/chuanliantui_supermimic_walk/20261101_v13_continuation_to5200_r3'


    from scripts.agent.shared.files import sha256 as sha


    def corr(x,y):
        x=np.asarray(x,dtype=np.float64).reshape(-1);y=np.asarray(y,dtype=np.float64).reshape(-1)
        return float(np.corrcoef(x,y)[0,1])


    def main():
        p=argparse.ArgumentParser(description=analyze_v13_history_data.__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
        args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
        initial_path=RUN/'initial_physics.pt';initial=torch.load(initial_path,map_location='cpu',weights_only=False)
        cp=torch.load(RUN/'final.pt',map_location='cpu',weights_only=False,mmap=True)
        assert cp['optimizer_update_counts']['actor']==5200
        assert initial['policy_dt_s']==.01 and initial['physics_dt_s']==.002
        delays=initial['parameters'][:,24:26]
        assert torch.equal(delays[:,0],delays[:,1])
        coverage={}
        for name,ids in [('train',initial['train_env_ids']),('validation',initial['validation_env_ids'])]:
            lag=delays[ids,1];v,c=torch.unique(lag,return_counts=True)
            coverage[name]=dict(environments=len(ids),lag_substep_counts={str(int(a)):int(b) for a,b in zip(v,c)},
                zero_delay_ids=ids[lag==0].tolist(),zero_delay_fraction=float((lag==0).double().mean()),
                mean_previous_action_fraction_of_5_substeps=float((lag/5).double().mean()))
        sources=json.loads((RUN/'source_sha256.json').read_text())
        for name in ['supermimic/buffer.py','supermimic/__main__.py','supermimic/learner.py','envs/chuanliantui/chuanliantui_stand_v2/action.py']:
            assert sha(RUN/'snapshot/ct_mjlab'/name)==sources[name]
        recorded=[];hashes={str(initial_path):sha(initial_path)}
        for n,directory in [(4200,ROOT/'artifacts/supermimic/supermimic-v13-r3-a4200-seed43-20261101'),
                            (5200,ROOT/'artifacts/supermimic/supermimic-v13-r3-a5200-seed43-20261101')]:
            s=json.loads((directory/'summary.json').read_text());path=directory/'trajectory.npz';assert sha(path)==s['trajectory_sha256']
            with np.load(path) as z:
                v=z['values'];layout=s['layout'];a=v[::5,:,slice(*layout['raw_action'])][:100];valid=(v[::5,:,layout['valid'][0]]>.5)[:100]
            mask=valid[1:]&valid[:-1]
            recorded.append(dict(policy=f'A{n}',scope='Frozen seed43 evaluation first1s; not original exploration training samples',
                action_previous_correlation={side:corr(a[1:,:,i][mask],a[:-1,:,i][mask]) for side,i in [('left',2),('right',5)]},
                eligible_pairs=int(mask.sum())))
            hashes[str(path)]=s['trajectory_sha256']
        alignment=[]
        for label,directory in [('A2200',ROOT/'artifacts/supermimic/supermimic-v13-a2200-prediction-20261101-r1/current-recording'),('A3200',ROOT/'artifacts/supermimic/supermimic-v13-world-response-repair-20261101-r1/anchor-seed41')]:
            meta=json.loads((directory/'record.json').read_text());path=directory/'transitions.pt';assert sha(path)==meta['transitions_sha256']
            r=torch.load(path,map_location='cpu',weights_only=False,mmap=True);d=r['data'];live=r['live_before']
            m1=live[1:]&live[:-1]&~d['done'][:-1]
            m2=live[2:]&live[1:-1]&live[:-2]&~d['done'][1:-1]&~d['done'][:-2]
            error1=(d['previous'][1:]-d['action'][:-1])[m1].abs();error2=(d['previous_previous'][2:]-d['action'][:-2])[m2].abs()
            assert error1.max()==0 and error2.max()==0
            m=live.numpy();a=d['action'].numpy();pr=d['previous'].numpy()
            alignment.append(dict(policy=label,seed=meta['seed'],transitions=meta['transitions'],
                prior_action_label_max_abs=float(error1.max()),prior2_action_label_max_abs=float(error2.max()),
                action_previous_correlation={side:corr(a[:,:,i][m],pr[:,:,i][m]) for side,i in [('left',2),('right',5)]},
                scope='Frozen diagnostic recordings, zero exploration; history alignment only, not original V13 minibatch reconstruction'))
            hashes[str(path)]=meta['transitions_sha256']
        cfg=cp['config'];train_count=coverage['train']['environments']
        configuration=dict(buffer_steps=cfg['buffer_steps'],policy_dt_s=.01,per_environment_retention_s=cfg['buffer_steps']*.01,
            train_transition_capacity=cfg['buffer_steps']*train_count,world_window=cfg['window'],actor_horizon=cfg['horizon'],
            checkpoint_contains_replay_buffer=any('buffer' in key or 'replay' in key for key in cp),
            collection_exploration_std=.2,exploration_scope='Source collect default .2*randn_like(action), called without override by train',
            sampling='Uniform environment then uniform valid start range; no delay-stratified sampling; windows masked after first done',
            loss='Mean normalized squared error across 46 coordinates and five substeps; no paired-action or history-invariance term')
        result=dict(delay_coverage=coverage,original_configuration=configuration,evaluation_correlations=recorded,
            recorded_history_alignment=alignment,input_sha256=hashes,source_manifest_sha256=sha(RUN/'source_sha256.json'),
            scope='Original training initial-physics metadata and source, plus separately labeled frozen evaluation/diagnostic samples; no historical training replay available.',
            optimizer_updates=0,simulator_steps=0)
        (args.output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(json.dumps(result,ensure_ascii=False))

    main()


def audit_supermimic_stability_controls():
    """Read-only comparison of state clamps, action bounds and learning-rate schedules."""
    import ast
    import math
    import numpy as np
    import torch
    from ct_mjlab.envs.chuanliantui.model import load_model

    ROOT=Path(__file__).resolve().parents[3]


    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


    def main():
        parser=argparse.ArgumentParser(description=audit_supermimic_stability_controls.__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
        args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
        ref=Path('/home/zn/文档/supermimic_wheelbipe');reference_sources={str(p):sha(p) for p in [ref/'supermimic_wheelbipe'/n for n in ('train.py','mdp.py','constants.py','env.py')]}
        reference_checkpoint=torch.load(ref/'logs/wb_final/pi.pt',map_location='cpu',weights_only=False,mmap=True)
        ref_args=reference_checkpoint['args'];ref_args=vars(ref_args) if hasattr(ref_args,'__dict__') else ref_args
        reference_decay=ref_args['lr_decay_iters'];base_lr=ref_args['lr']
        schedule={str(i):dict(factor=.03+.97*.5*(1+math.cos(math.pi*min(i,reference_decay)/reference_decay)),
            lr=base_lr*(.03+.97*.5*(1+math.cos(math.pi*min(i,reference_decay)/reference_decay)))) for i in (0,5200,8000,24000,120000)}
        paths=[('SM615',ROOT/'artifacts/supermimic/supermimic-v13-baseline615-current13-seed43-20261031'),('A2200',ROOT/'artifacts/supermimic/supermimic-v13-r2-a2200-seed43-20261101')]
        paths += [(f'A{n}',ROOT/f'artifacts/supermimic/supermimic-v13-r3-a{n}-seed43-20261101') for n in (3200,4200)]
        paths.append(('A5200',ROOT/'artifacts/supermimic/supermimic-v13-r3-a5200-seed43-20261101'))
        actions=[];hashes={}
        for label,directory in paths:
            s=json.loads((directory/'summary.json').read_text());p=directory/'trajectory.npz'
            assert sha(p)==s['trajectory_sha256'];hashes[str(p)]=s['trajectory_sha256']
            with np.load(p) as z:
                # One recorded action per policy tick; first-episode mask excludes all resets.
                values=z['values'][::5];layout=s['layout'];valid=values[:,:,layout['valid'][0]]>.5
                a=values[:,:,slice(*layout['raw_action'])][valid]
            row=dict(model=label,valid_policy_environment_pairs=len(a),scope='First episodes only; A5200 stops at1.09s, others30s. Not equal-duration trend statistics.',groups={})
            for name,ids in [('legs',[0,1,3,4]),('wheels',[2,5])]:
                x=abs(a[:,ids]);row['groups'][name]=dict(component_samples=x.size,above3=int((x>3).sum()),fraction_above3=float((x>3).mean()),max_abs=float(x.max()),p95_abs=float(np.quantile(x,.95)))
            actions.append(row)
        run=ROOT/'logs/mjlab/chuanliantui_supermimic_walk/20261101_v13_continuation_to5200_r3';rates=[]
        for n,name in [(2200,'initial.pt'),(3200,'actor_003200.pt'),(4200,'actor_004200.pt'),(5200,'final.pt')]:
            s=torch.load(run/name,map_location='cpu',weights_only=False,mmap=True)
            rates.append(dict(actor_updates=n,collection_iteration=s['iteration'],optimizer_lrs={key:s['opt_'+key]['param_groups'][0]['lr'] for key in ('world','actor','encoder','critic')}))
        prediction_path=ROOT/'artifacts/supermimic/supermimic-v13-continuation-20261101-r3/prediction/predictions.pt'
        pred=torch.load(prediction_path,map_location='cpu',weights_only=False,mmap=True)
        model=load_model();joint_indices=[i for i in range(1,model.njnt) if model.jnt_limited[i] and model.jnt_qposadr[i] not in (9,14)]
        limits=[dict(name=model.joint(i).name,qpos_index=int(model.jnt_qposadr[i]),low=float(model.jnt_range[i,0]),high=float(model.jnt_range[i,1])) for i in joint_indices]
        sealed_path=ROOT/'artifacts/supermimic/supermimic-v13-a2200-prediction-20261101-r1/historical/predictions.pt'
        sealed=torch.load(sealed_path,map_location='cpu',weights_only=False,mmap=True)
        truth_bounds=[]
        for index,window in enumerate(sealed['windows']):
            for entry in limits:
                x=window['truth']['path'][...,entry['qpos_index']]
                over=torch.maximum((entry['low']-x).clamp_min(0),(x-entry['high']).clamp_min(0))
                if (over>0).any():truth_bounds.append(dict(dataset=f'historical_{index}',joint=entry['name'],outside=int((over>0).sum()),max_excess=float(over.max()),unit='rad' if model.jnt_type[joint_indices[limits.index(entry)]]==3 else 'm'))
        clamps=[]
        for item in pred['predictions']:
            path=item['path'];assert torch.isfinite(path).all()
            z=path[...,2];v=path[...,25:28];w=path[...,28:31]
            body_bad=(z<.02)|(z>2)|(v.abs()>20).any(-1)|(w.abs()>40).any(-1)
            joint_counts={entry['name']:int(((path[...,entry['qpos_index']]<entry['low'])|(path[...,entry['qpos_index']]>entry['high'])).sum()) for entry in limits}
            joint_excess={entry['name']:float(torch.maximum((entry['low']-path[...,entry['qpos_index']]).clamp_min(0),(path[...,entry['qpos_index']]-entry['high']).clamp_min(0)).max()) for entry in limits}
            clamps.append(dict(model=item['model'],dataset=item['dataset'],mode=item['mode'],states=z.numel(),
                root_height_min=float(z.min()),root_height_max=float(z.max()),linear_component_abs_max=float(v.abs().max()),angular_component_abs_max=float(w.abs().max()),
                reference_body_bound_violations=int(body_bad.sum()),current_XML_joint_bound_violations=joint_counts,current_XML_joint_max_excess=joint_excess))
        current_sources={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'mjlab_training/src/ct_mjlab/supermimic'/n for n in ('motion.py','motion_adapter.py','learner.py','__main__.py','networks.py')]}
        report=dict(action_statistics=actions,checkpoint_learning_rates=rates,reference_schedule=schedule,
            reference_export_iteration=reference_checkpoint['iteration'],reference_export_args={k:ref_args[k] for k in ('lr','lr_decay_iters','horizon','wm_window','buffer_steps')},
            reference_schedule_count='Reference outer iteration, not V13 actual actor optimizer count; formula values are illustrations, not matched training progress.',
            frozen_prediction_clamp_audit=clamps,current_XML_limits=limits,recorded_truth_limit_excess=truth_bounds,
            clamp_scope='Reference broad height/linear/angular bounds audited; joint-position bounds use current XML, not reference USD. Joint-speed limits require robot-specific definition, not blindly copied.',
            source_sha256=current_sources,reference_source_sha256=reference_sources,trajectory_sha256=hashes,
            prediction_sha256=sha(prediction_path),sealed_truth_sha256=sha(sealed_path),reference_export_sha256=sha(ref/'logs/wb_final/pi.pt'),
            optimizer_updates=0,simulator_steps=0,production_code_changes=False,
            scope='Source/config/old frozen trajectories audit. Current endpoint model is untrained; no new performance claim or clipping intervention run.')
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(actions=actions,rates=rates,schedule=schedule,body_clamp_violations=sum(r['reference_body_bound_violations'] for r in clamps),joint_violations=[(r['model'],r['dataset'],{k:v for k,v in r['current_XML_joint_bound_violations'].items() if v}) for r in clamps]),ensure_ascii=False))

    main()


def audit_v13_action_failure_timing():
    """Read frozen 96-case trajectories: action exceedances and failure timing; no inference."""
    import csv
    import numpy as np

    ROOT=Path(__file__).resolve().parents[3]
    SOURCES=[('SM615','supermimic/supermimic-v13-baseline615-current13-seed43-20261031'),
        ('A170','supermimic/supermimic-v13-midpoint-seed43-20261031'),
        ('A368','supermimic/supermimic-v13-final-seed43-20261031'),
        ('A700','supermimic/supermimic-v13-continuation-a700-seed43-20261101-r1'),
        *[(f'A{n}',f'supermimic/supermimic-v13-r2-a{n}-seed43-20261101') for n in (1200,1700)],
        ('A2200','supermimic/supermimic-v13-r2-a2200-seed43-20261101'),
        *[(f'A{n}',f'supermimic/supermimic-v13-r3-a{n}-seed43-20261101') for n in (3200,4200)],
        ('A5200','supermimic/supermimic-v13-r3-a5200-seed43-20261101')]
    GROUPS={'legs':[0,1,3,4],'wheels':[2,5],'left_wheel':[2],'right_wheel':[5]}


    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


    def stats(x):
        x=np.abs(x).reshape(-1)
        if not len(x):return None
        return dict(samples=int(x.size),count_above3=int((x>3).sum()),percent_above3=float((x>3).mean()*100),
            max_abs=float(x.max()),p95_abs=float(np.quantile(x,.95)),p99_abs=float(np.quantile(x,.99)),
            percent_above={str(b):float((x>b).mean()*100) for b in (2,3,4,6,10)})


    def first_time(mask,times,consecutive=1):
        hits=np.flatnonzero(np.convolve(mask.astype(int),np.ones(consecutive,dtype=int),'valid')==consecutive)
        return float(times[hits[0]]) if len(hits) else None


    def extent(values):
        x=[v for v in values if v is not None]
        return dict(count=len(x),min=min(x) if x else None,median=float(np.median(x)) if x else None,max=max(x) if x else None)


    def main():
        p=argparse.ArgumentParser(description=audit_v13_action_failure_timing.__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
        args.output.mkdir(parents=True,exist_ok=False)
        inputs=[]
        for label,d in SOURCES:
            directory=ROOT/'artifacts'/d;s=json.loads((directory/'summary.json').read_text())
            assert s['seed']==43 and s['num_envs']==96 and s['policy_dt_s']==.01
            inputs.append((label,directory,s))
        # Use the earliest first-episode end across every model, not survivors only.
        common=min(row['episode_end_s'] for _,_,s in inputs for row in s['summary']['per_environment'])
        output=[];csv_rows=[]
        for label,directory,s in inputs:
            path=directory/'trajectory.npz';digest=sha(path);assert digest==s['trajectory_sha256']
            rows=sorted(s['summary']['per_environment'],key=lambda r:r['env'])
            assert [r['env'] for r in rows]==list(range(96))
            with np.load(path) as z:
                values=z['values'];stride=round(s['policy_dt_s']/s['physics_dt_s'])
                # Recorder stores the same latched raw action after each physical substep.
                actions=values[:,:,slice(*s['layout']['raw_action'])]
                assert len(actions)%stride==0
                assert np.array_equal(actions.reshape(-1,stride,96,6),np.broadcast_to(actions[::stride,None],actions.reshape(-1,stride,96,6).shape))
                a=actions[::stride].copy();valid=values[::stride,:,s['layout']['valid'][0]]>.5
                t=np.arange(len(a))*s['policy_dt_s']
                if 'policy_time_s' in z:np.testing.assert_allclose(t,z['policy_time_s'],atol=1e-10,rtol=0)
                ends=np.array([r['episode_end_s'] for r in rows]);expected=t[:,None]<ends[None,:]-1e-8
                assert np.array_equal(valid,expected) and np.isfinite(a[valid]).all()
            del actions,values
            common_mask=valid & (t[:,None]<common-1e-8)
            assert common_mask.sum()==round(common/.01)*96
            per_env=[]
            for env,r in enumerate(rows):
                failed=r['episode_end_reason']=='failure';end=r['episode_end_s']
                item=dict(env=env,case=r['case'],failed=failed,end_s=end,termination_terms=r.get('termination_terms'),groups={})
                for name,ids in GROUPS.items():
                    x=a[:,env][:,ids];above=(np.abs(x)>3).any(-1)&valid[:,env]
                    first=first_time(above,t);persistent=first_time(above,t,10)
                    windows={str(w):stats(x[valid[:,env]&(t>=end-w-1e-8)&(t<end-1e-8)]) for w in (.1,.5,1.)} if failed else None
                    item['groups'][name]=dict(first_above3_s=first,first_100ms_above3_start_s=persistent,
                        lead_to_failure_s=end-first if failed and first is not None else None,
                        failure_windows=windows)
                    csv_rows.append(dict(model=label,env=env,group=name,failed=failed,end_s=end,
                        first_above3_s=first,first_100ms_above3_start_s=persistent,
                        lead_to_failure_s=end-first if failed and first is not None else None,
                        last_100ms_percent=windows['0.1']['percent_above3'] if windows else None,
                        last_500ms_percent=windows['0.5']['percent_above3'] if windows else None))
                per_env.append(item)
            groups={}
            for name,ids in GROUPS.items():
                failed=[r for r in per_env if r['failed']]
                groups[name]=dict(full_first_episode=stats(a[valid][:,ids]),common_window=stats(a[common_mask][:,ids]),
                    first_above3_s=extent([r['groups'][name]['first_above3_s'] for r in per_env]),
                    first_100ms_above3_start_s=extent([r['groups'][name]['first_100ms_above3_start_s'] for r in per_env]),
                    failures_without_exceedance=sum(r['groups'][name]['first_above3_s'] is None for r in failed),
                    lead_to_failure_s=extent([r['groups'][name]['lead_to_failure_s'] for r in failed]))
            record=dict(model=label,trajectory=str(path),sha256=digest,summary_sha256=sha(directory/'summary.json'),
                failed=sum(r['failed'] for r in per_env),survived=s['summary']['survived'],balanced=s['summary']['final_balanced'],
                failure_time_s=extent([r['end_s'] for r in per_env if r['failed']]),groups=groups,per_environment=per_env)
            output.append(record)
            print(json.dumps({k:record[k] for k in ('model','failed','failure_time_s','groups')},ensure_ascii=False),flush=True)
        report=dict(common_window_s=[0,common],threshold=3.,sampling='one raw action per 10ms policy tick; strict abs(a)>3; first episode only',
            denominator='action components: four legs or two wheels; not percent of failed episodes',
            timing='action issued at tick start, failure detected at tick end; physical actuator delay is not removed',
            interpretation='Temporal association only. No action-clipping intervention; does not establish causality or an optimal limit.',
            models=output,optimizer_updates=0,simulator_steps=0,script_sha256=sha(Path(__file__)))
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        with (args.output/'per-environment.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
        lines=['# V13动作超限与失败时刻（只读原轨迹）','',f'统一窗口：0～{common:.2f}s；每10ms取一次原始动作。比例分母为动作分量采样数，超限为绝对值严格大于3。完整窗口仅取首回合，失败后复位数据排除。','',
            '|模型|轮超限%（完整）|腿超限%（完整）|轮超限%（统一窗口）|轮幅度最大值|失败例数|失败时间s|',
            '|---|---:|---:|---:|---:|---:|---|']
        for r in output:
            g=r['groups'];w=g['wheels'];f=r['failure_time_s'];ft='未失败（30s）' if not f['count'] else f"{f['min']:.2f}～{f['max']:.2f}"
            lines.append(f"|{r['model']}|{w['full_first_episode']['percent_above3']:.4f}|{g['legs']['full_first_episode']['percent_above3']:.4f}|{w['common_window']['percent_above3']:.4f}|{w['full_first_episode']['max_abs']:.4f}|{r['failed']}/96|{ft}|")
        lines+=['','完整窗口长短不同，不可直接据此判定训练趋势；统一窗口用于排除时长差异。',
            '每模型左右轮分开统计、100ms连续超限、首次超限到失败间隔及失败前100/500/1000ms明细见report.json和per-environment.csv。',
            '原生终止failure与最终双轮平衡不合格是不同事件；表中的失败指前者。所有模型仅seed43名义工况。',
            '未做限幅干预、训练或新仿真，不能由相关性选定最优范围；±3仍为待验证候选。']
        (args.output/'README.md').write_text('\n'.join(lines)+'\n')

    main()


def check_v13_r3_postprocess():
    """Finite CPU checks for r3 postprocessing guards and preserved failure pixels."""
    import copy
    import importlib.util

    import numpy as np

    ROOT = Path(__file__).resolve().parents[3]
    ART = ROOT/'artifacts/supermimic/supermimic-v13-continuation-20261101-r3'

    parser = argparse.ArgumentParser(description=check_v13_r3_postprocess.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    target = ART/'postprocess.py'
    assert target.is_file(), 'The required postprocess.py has not been implemented'
    spec = importlib.util.spec_from_file_location('r3_postprocess', target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    counts = dict(world=21056, encoder=5200, actor=5200, critic=5200)
    added = dict(world=12000, encoder=3000, actor=3000, critic=3000)
    result = dict(final_optimizer_counts=counts, additional_optimizer_counts=added,
        stop_reason='actor_update_limit', target_reached_exactly=True,
        termination_mode='actor_update_count_only', budget_kind='actual_actor_updates')
    audit = dict(all_checks_passed=True, checks=dict(completion_verified=True,
        final_summary=dict(actual_optimizer_counts=counts), additional_optimizer_updates=added))
    module.validate_training_evidence(result, audit, dict(returncode=0))
    rejected = []
    for field, value in [('actor', 5196), ('world', 21052)]:
        bad = copy.deepcopy(result)
        bad['final_optimizer_counts'][field] = value
        try:
            module.validate_training_evidence(bad, audit, dict(returncode=0))
        except AssertionError:
            rejected.append(field)
    assert rejected == ['actor', 'world'], 'Partial training must not be reported as completed'
    video = dict(decoded_frames=750, decoded_fps=25., decoded_duration_s=30.,
        first_episode_only=True, physics_steps_executed=0, policy_calls=0,
        parameter_updates=0, input_sha256=dict(checkpoint='a'*64))
    module.validate_video_record(video, 'a'*64)
    for field, value in [('physics_steps_executed', 1), ('decoded_frames', 749)]:
        bad = copy.deepcopy(video)
        bad[field] = value
        try:
            module.validate_video_record(bad, 'a'*64)
        except AssertionError:
            rejected.append(field)
    try:
        module.validate_video_record(video, 'b'*64)
    except AssertionError:
        rejected.append('wrong_checkpoint')
    assert len(rejected) == 5
    # The source failure bar and every original pixel must survive the label operation.
    source = np.full((80,128,3), 41, dtype=np.uint8)
    source[:20] = (107,37,37)
    labeled = module.label_frame(source, 'V13 actual actor=3200')
    assert labeled.shape == (112,128,3)
    assert np.array_equal(labeled[32:], source)
    report = dict(all_checks_passed=True, rejected_invalid_evidence=rejected,
        original_failure_pixels_preserved=True, model_forwards=0,
        physics_steps=0, optimizer_updates=0,
        scope='Synthetic CPU evidence/label checks; does not measure policy behavior or render physics')
    with args.output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(report, ensure_ascii=False))


def report_v13_collapse():
    """Reproduce early-collapse timeline and same-history crossover statistics."""
    import numpy as np
    import torch

    ROOT=Path(__file__).resolve().parents[3]


    from scripts.agent.shared.files import sha256 as sha


    def stats(x):
        x=np.asarray(x,dtype=np.float64)
        return dict(mean=float(x.mean()),mae=float(abs(x).mean()),min=float(x.min()),max=float(x.max()))


    def load(directory):
        s=json.loads((directory/'summary.json').read_text())
        assert sha(directory/'trajectory.npz')==s['trajectory_sha256']
        with np.load(directory/'trajectory.npz') as z:
            # Only the original first 1.09 seconds are compared; never reset tails.
            t=z['time_s'];m=t<=1.09+1e-9
            values=z['values'][m].copy();t=t[m]
            fixed={k:z[k].copy() for k in z.files if k.startswith('fixed_')}
            weight=z['weight_N'].copy()
        return dict(summary=s,values=values,t=t,fixed=fixed,weight=weight,directory=str(directory))


    def series(record,key):
        return record['values'][:,:,slice(*record['summary']['layout'][key])]


    def timeline(record):
        times=record['t']; height=series(record,'height')[:,:,0]
        rows=[]
        for tm in (.002,.1,.2,.4,.6,.7,.8,1.,1.09):
            i=int(np.argmin(abs(times-tm)))
            row=dict(time_s=float(times[i]))
            for name in ('height','roll_pitch','swing','leg_length','raw_action','leg_target','support','base_contact','encoder_velocity','true_velocity_before','down_ticks'):
                v=series(record,name)[i]
                row[name]=dict(mean=v.mean(0).tolist(),min=v.min(0).tolist(),max=v.max(0).tolist())
            rows.append(row)
        events={}
        force=series(record,'support');weight=record['weight']
        loaded=(force>=np.maximum(.1*weight,5)[None,:,None]).all(-1)&(force.sum(-1)>=.8*weight[None,:])
        masks=dict(height_below_026=height<.26,height_below_022=height<.22,height_below_018=height<=.18,
            both_wheels_under_5N=(force<5).all(-1),base_contact_over_10N=series(record,'base_contact')[:,:,0]>10,
            roll_over_10deg=abs(series(record,'roll_pitch')[:,:,0])>10,
            pitch_over_10deg=abs(series(record,'roll_pitch')[:,:,1])>10)
        for name,m in masks.items():
            m=m&(times[:,None]>=.2)
            first=[float(times[np.flatnonzero(m[:,e])[0]]) if m[:,e].any() else None for e in range(96)]
            found=[v for v in first if v is not None]
            events[name]=dict(count=len(found),earliest=min(found) if found else None,latest=max(found) if found else None,per_environment=first)
        final=times>=1.-1e-9
        conditions=dict(underloaded=~loaded,low_height=height<=.18,base_contact=series(record,'base_contact')[:,:,0]>10,
            excessive_tilt=series(record,'tilt')[:,:,0]>40)
        return dict(samples=rows,events=events,armed_interval_conditions={name:dict(any_env_count=int(m[final].any(0).sum()),all_env_count=int(m[final].all(0).sum())) for name,m in conditions.items()},
            estimator_error=stats(series(record,'encoder_velocity')-series(record,'true_velocity_before')))


    def main():
        p=argparse.ArgumentParser(description=report_v13_collapse.__doc__);p.add_argument('--diagnosis',type=Path,required=True);args=p.parse_args()
        out=args.diagnosis/'analysis';out.mkdir(exist_ok=False)
        original={n:load(directory) for n,directory in [
            (4200,ROOT/'artifacts/supermimic/supermimic-v13-r3-a4200-seed43-20261101'),
            (5200,ROOT/'artifacts/supermimic/supermimic-v13-r3-a5200-seed43-20261101')]}
        assert all(np.array_equal(v,original[5200]['fixed'][k]) for k,v in original[4200]['fixed'].items())
        diagnostic=json.loads((args.diagnosis/'result.json').read_text())
        comparisons={};cross={}
        for run in diagnostic['runs']:
            directory=Path(run['output']);replay=load(directory);label=run['label']
            assert all(np.array_equal(v,original[4200]['fixed'][k]) for k,v in replay['fixed'].items())
            if label in ('controller4200-encoder4200','controller5200-encoder5200'):
                n=4200 if '4200' in label else 5200
                comparisons[label]={key:float(np.max(abs(series(replay,key)-series(original[n],key)))) for key in ('raw_action','roll_pitch','height','encoder_velocity')}
            assert sha(directory/'crossover.pt')==run['crossover_sha256']
            c=torch.load(directory/'crossover.pt',map_location='cpu',weights_only=False)
            a=c['actions'].numpy();h=c['history'].numpy();e=c['encoder_velocity'].numpy()
            # Capture is before physics at t=0, .01...; only common pre-failure rows.
            end=min(100,len(h));a=a[:end];e=e[:end]
            cross[label]=dict(first_history_sha256=hashlib.sha256(h[0].tobytes()).hexdigest(),
                first_actions_mean=a[0].mean(0).tolist(),first_encoder_mean=e[0].mean(0).tolist(),
                controller_effect_old_encoder=stats(a[:, :,2]-a[:,:,0]),
                encoder_effect_old_controller=stats(a[:,:,3]-a[:,:,0]),
                controller_effect_new_encoder=stats(a[:,:,1]-a[:,:,3]),
                encoder_effect_new_controller=stats(a[:,:,1]-a[:,:,2]),
                action_order=c['action_order'])
        assert len({v['first_history_sha256'] for v in cross.values()})==1
        report=dict(original_initial_arrays_equal=True,diagnostic_initial_arrays_equal_original=True,
            first_observation_history_identical_all_runs=True,baseline_reproduction_max_abs=comparisons,
            original={str(k):timeline(v) for k,v in original.items()},crossover=diagnostic,
            same_history_action_comparisons=cross,script_sha256=sha(Path(__file__)),
            scope='Read-only saved trajectories plus frozen 2s crossover. Descriptive thresholds identify events; they do not change environment termination.')
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(4,1,figsize=(10,10),sharex=True)
        for n,r in original.items():
            t=r['t'];axes[0].plot(t,series(r,'height')[:,:,0].mean(1),label=f'A{n}')
            axes[1].plot(t,series(r,'roll_pitch')[:,:,1].mean(1),label=f'A{n} pitch')
            axes[1].plot(t,series(r,'roll_pitch')[:,:,0].mean(1),ls='--',label=f'A{n} roll')
            axes[2].plot(t,series(r,'leg_target').mean(1)[:,0],label=f'A{n} left lf0')
            axes[2].plot(t,series(r,'leg_target').mean(1)[:,2],ls='--',label=f'A{n} right rf0')
            axes[3].plot(t,series(r,'encoder_velocity')[:,:,0].mean(1),label=f'A{n} estimated vx')
            axes[3].plot(t,series(r,'true_velocity_before')[:,:,0].mean(1),ls='--',label=f'A{n} true vx')
        axes[0].axhline(.18,color='red',ls=':');labels=['Root height (m)','Body angles (deg)','Leg target (rad)','COM vx (m/s)']
        for ax,label in zip(axes,labels):ax.set_ylabel(label);ax.grid(alpha=.3);ax.legend(fontsize=8)
        axes[-1].set_xlabel('Time (s)');fig.suptitle('A4200 vs A5200: mean of all 96 first episodes');fig.tight_layout();fig.savefig(out/'timeline.png',dpi=160);plt.close(fig)
        print(json.dumps(dict(output=str(out),baseline_reproduction=comparisons,runs=diagnostic['runs']),ensure_ascii=False))

    main()
