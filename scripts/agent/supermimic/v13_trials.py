"""supermimic / v13 trials. Run with python -m scripts.agent supermimic <action>."""
import argparse
import json
from pathlib import Path


def audit_v13_v5_trial():
    """Audit the bounded SM615-to-V13-v5 trial without optimizer updates."""
    import hashlib
    from types import SimpleNamespace

    import torch
    from ct_mjlab.supermimic.learner import Learner,ALGORITHM_CONTRACT
    from ct_mjlab.envs.chuanliantui.chuanliantui_split.env_cfg import command_cfg


    from scripts.agent.shared.files import sha256 as sha


    def equal(a,b):
        if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b


    def main():
        p=argparse.ArgumentParser(description=audit_v13_v5_trial.__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
        if args.output.exists():raise FileExistsError(args.output)
        torch.set_num_threads(2)
        states={n:torch.load(args.run/f'{n}.pt',map_location='cpu',weights_only=False) for n in ('initial','prewarm','postwarm','final')}
        initial,prewarm,postwarm,final=[states[n] for n in ('initial','prewarm','postwarm','final')]
        config=final['config'];assert config['actor_updates']==300 and config['policy_warmup_updates']==4000
        expected={'initial':(0,0),'prewarm':(4000,0),'postwarm':(4004,1),'final':(5200,300)}
        for name,s in states.items():
            assert s['algorithm_contract']==ALGORITHM_CONTRACT
            w,a=expected[name];counts=Learner._saved_optimizer_counts(s)
            assert counts==s['optimizer_update_counts']==dict(world=w,encoder=a,actor=a,critic=a)
            assert s['world_updates']==w
            for net in ('actor','world','critic'):
                assert all(torch.isfinite(v).all() for v in s[net].values())
        parent=Path(initial['initialization']['parent_checkpoint'])
        assert sha(parent)==initial['initialization']['parent_sha256']
        teacher=torch.load(parent,map_location='cpu',weights_only=False)
        assert equal(initial['actor'],teacher['actor']) and equal(prewarm['actor'],initial['actor'])
        assert equal(prewarm['critic'],initial['critic'])
        assert not equal(prewarm['world'],initial['world']) and not equal(final['actor'],initial['actor'])
        assert initial['world']['net.0.weight'].shape[1]==129
        assert initial['world']['net.6.weight'].shape[0]==46
        restored_curriculum={}
        command=SimpleNamespace(cfg=command_cfg('walk'),load_checkpoint_state=lambda state:restored_curriculum.update(state))
        learner=Learner('cpu',actor_lr=3e-5);learner.load(args.run/'final.pt',command,expected_config=config)
        assert learner.actor.supermimic_action_clip==3.
        for name in ('actor','world','critic','opt_actor','opt_encoder','opt_world','opt_critic'):
            assert equal(getattr(learner,name).state_dict(),final[name])
        assert equal(restored_curriculum,final['curriculum'])
        assert torch.equal(torch.get_rng_state(),final['torch_rng'])
        cuda_rng_checked=torch.cuda.is_available()
        if cuda_rng_checked:
            assert equal(torch.cuda.get_rng_state_all(),final['cuda_rng'])
        manifest=json.loads((args.run/'source_sha256.json').read_text())
        root=Path(__file__).resolve().parents[3]
        for name,digest in manifest.items():
            assert sha(args.run/'snapshot/ct_mjlab'/name)==digest
            assert sha(root/'mjlab_training/src/ct_mjlab'/name)==digest
        metrics=[json.loads(line) for line in (args.run/'metrics.jsonl').read_text().splitlines()]
        assert max(r['actor_updates'] for r in metrics)==300
        assert all(r['actor_updates']<=300 for r in metrics)
        assert metrics[-1]['actor_updates']==300 and metrics[-1]['elapsed_s']<=config['seconds']+30
        report=dict(passed=True,counts=final['optimizer_update_counts'],transitions=final['transitions'],
            elapsed_learning_s=metrics[-1]['elapsed_s'],initial_actor_exact_SM615=True,
            warmup_actor_encoder_critic_unchanged=True,world_warmup_actual_updates=4000,
            network_optimizer_restore_equal=True,curriculum_restore_equal=True,cpu_rng_restore_equal=True,
            cuda_rng_restore_checked=cuda_rng_checked,action_clip=3.,source_files_unchanged=len(manifest),
            checkpoints={n:dict(sha256=sha(args.run/f'{n}.pt'),counts=s['optimizer_update_counts']) for n,s in states.items()},
            parent_sha256=sha(parent),scope='Training/count/restore audit only; behavior requires separate evaluation')
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))

    main()


def check_v13_v5_direct_response():
    """Native body-velocity and finite-difference checks of the direct response loss; zero updates."""
    from unittest.mock import patch

    import mujoco
    import numpy as np
    import torch
    from torch.func import functional_call

    from ct_mjlab.envs.chuanliantui.model import load_model
    from ct_mjlab.supermimic.motion import WorldModel,physical47_from_full64,delta46
    from ct_mjlab.supermimic.networks import normalize_contact_inputs,RunningNorm
    from ct_mjlab.supermimic.state import NOISE
    from scripts.agent.supermimic.repair_v13_v5_response import prediction,link_vx,dataset
    from scripts.agent.supermimic.diagnose_v13_v5_response import sha
    from scripts.agent.supermimic.check_v13_world_repair import digest_state


    def main():
        p=argparse.ArgumentParser(description=check_v13_v5_direct_response.__doc__)
        for n in ('checkpoint','recording','output'):p.add_argument('--'+n,type=Path,required=True)
        args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
        parent_sha=sha(args.checkpoint)
        parent=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        recording=torch.load(args.recording,map_location='cpu',weights_only=False)
        assert recording['checkpoint_hashes']['final']==parent_sha
        world=WorldModel().double();world.load_state_dict(parent['world']);before=digest_state(world.state_dict())
        model=load_model();data=mujoco.MjData(model);jac=np.zeros((3,model.nv));native_max=roundtrip_max=public_max=0.;native_count=0
        for s in recording['samples']:
            state=s['state'].double();parameters=s['parameters'].double()
            for key in ('2_-0.10','2_+0.10','5_-0.10','5_+0.10'):
                path=s['paths'][key].double();endpoint=path[:,-1]
                derived=world.adapter.reward_features(path)[:,0].detach().numpy()
                for env in range(len(endpoint)):
                    data.qpos[:]=endpoint[env,:25].numpy();data.qvel[:]=endpoint[env,25:49].numpy()
                    mujoco.mj_normalizeQuat(model,data.qpos);mujoco.mj_forward(model,data)
                    mujoco.mj_jacBody(model,data,jac,None,1)
                    measured=(data.xmat[1].reshape(3,3).T@(jac@data.qvel))[0]
                    native_max=max(native_max,abs(float(measured)-derived[env]));native_count+=1
                increment=delta46(physical47_from_full64(state[:,:64]),physical47_from_full64(endpoint))
                with torch.no_grad():
                    reconstructed=link_vx(world,state,increment)[:,0]
                    roundtrip_max=max(roundtrip_max,float((reconstructed-torch.from_numpy(derived)).abs().max()))
                    a=s['actions'][key].double();delta=prediction(world,state,parameters,a)
                    direct=link_vx(world,state,delta)[:,0]
                    stepped=world.step(state,parameters,a,s['context'][:,:3].double(),s['context'].double(),s['previous'].double(),s['previous_previous'].double(),state[:,NOISE],return_path=True)
                    public=world.adapter.reward_features(stepped[-1])[:,0]
                    public_max=max(public_max,float((direct-public).abs().max()))
        assert native_max<2e-6 and roundtrip_max<2e-6 and public_max<1e-10
        _,pairs,_=dataset(recording,'cpu')
        ix=torch.linspace(0,len(pairs[0])-1,32).long()
        s,parameters,plus,minus,_,width,target,reliable=[x[ix].double() if x.dtype!=torch.bool else x[ix] for x in pairs]
        scale=pairs[6][pairs[7]].double().square().mean().sqrt().clamp_min(1e-4)
        xplus=normalize_contact_inputs(world.inputs(s,parameters,plus),world.in_norm,47)
        xminus=normalize_contact_inputs(world.inputs(s,parameters,minus),world.in_norm,47)
        named=dict(world.net.named_parameters())
        def loss(overrides=None):
            tensors=named if overrides is None else dict(named,**overrides)
            dp=functional_call(world.net,tensors,(xplus,))*world.delta_norm.std()+world.delta_norm.mean
            dm=functional_call(world.net,tensors,(xminus,))*world.delta_norm.std()+world.delta_norm.mean
            effect=(link_vx(world,s,dp)-link_vx(world,s,dm))/width
            return (((effect-target)/scale).square()*reliable).sum()/reliable.sum()
        initial=loss();names=('0.weight','6.weight')
        grads=torch.autograd.grad(initial,[named[n] for n in names]);checks=[]
        for name,g in zip(names,grads):
            assert torch.isfinite(g).all() and g.abs().max()>0
            for index in g.abs().flatten().topk(3).indices.tolist():
                eps=1e-5
                positive=named[name].detach().clone();negative=positive.clone()
                positive.view(-1)[index]+=eps;negative.view(-1)[index]-=eps
                with torch.no_grad():fd=(loss({name:positive})-loss({name:negative}))/(2*eps)
                exact=g.flatten()[index]
                error=float((fd-exact).abs());relative=error/max(float(exact.abs()),1e-8)
                assert error<=1e-6+1e-3*float(exact.abs())
                checks.append(dict(parameter=name,index=index,autograd=float(exact),finite_difference=float(fd),absolute_error=error,relative_error=relative))
        assert before==digest_state(world.state_dict()) and sha(args.checkpoint)==parent_sha
        report=dict(passed=True,native_body=model.body(1).name,native_endpoint_checks=native_count,
            native_LINK_vx_max_error_m_s=native_max,true_endpoint_roundtrip_max_error_m_s=roundtrip_max,
            direct_vs_public_step_max_error_m_s=public_max,gradient_checks=checks,precision='float64 for finite differences',
            optimizer_updates=0,model_unchanged=True,checkpoint_sha256=parent_sha,recording_sha256=sha(args.recording),script_sha256=sha(Path(__file__)),
            scope='Formula/native kinematics/derivative checks only; does not establish training improvement or control recovery')
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))

    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Zero updates only')),patch.object(RunningNorm,'update',side_effect=AssertionError('Frozen normalization')):
        main()


def report_v13_v5_training_conditions():
    """Read-only delay/randomization coverage and complete-window prediction audit."""
    from unittest.mock import patch
    import torch
    from ct_mjlab.supermimic.learner import Learner
    from ct_mjlab.supermimic.networks import RunningNorm
    from scripts.agent.supermimic.diagnose_v13_v5_response import sha


    def bounds(x):return [float(x.min()),float(x.max())]


    @torch.no_grad()
    def main():
        p=argparse.ArgumentParser(description=report_v13_v5_training_conditions.__doc__)
        for k in ('delay','training','checkpoint','candidate','output'):p.add_argument('--'+k,type=Path,required=True)
        args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
        parent=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        candidate=torch.load(args.candidate,map_location='cpu',weights_only=False)
        assert candidate['parent_sha256']==sha(args.checkpoint)
        reports={};scales=[]
        for mode,directory in [('delay_only',args.delay),('training',args.training)]:
            report=json.loads((directory/'report.json').read_text())
            assert report['recording_sha256']==sha(directory/'recording.pt')
            assert report['checkpoint_sha256']==sha(args.checkpoint) and report['candidate_sha256']==sha(args.candidate)
            assert report['optimizer_updates']==report['normalization_updates']==0 and report['actor_frozen'] and report['worlds_frozen']
            data=torch.load(directory/'recording.pt',map_location='cpu',weights_only=False);params=data['initial']['parameters']
            assert torch.equal(params[:,24],params[:,25])
            unique,counts=params[:,25].unique(return_counts=True)
            coverage=dict(num_envs=len(params),action_delay_ms_counts={str(int(x)*2):int(n) for x,n in zip(unique,counts)},
                sensor_delay_ms=bounds(params[:,26:30]*2),motor_strength=bounds(params[:,18:24]),
                nominal_pose_spread_per_action=(params[:,:6].max(0).values-params[:,:6].min(0).values).tolist(),
                total_mass_kg=bounds(params[:,30:50].sum(-1)),wheel_friction=bounds(params[:,[53,56]]),
                solref_first_component_counts={str(float(v)):int(n) for v,n in zip(*params[:,67].unique(return_counts=True))},
                motor_randomization=data['initial']['action_randomization'],observation_settings=data['initial']['observations'])
            strict=[];push_positions=0;eligible_positions=0
            for s in data['samples']:
                if s['anchor_windows'] is None:continue
                w=s['anchor_windows'];mask=w['mask'].bool()
                push_positions+=int(((w['parameters'][...,69:75].abs().amax(-1)>0)&mask).sum());eligible_positions+=int(mask.sum())
            coverage.update(stored_valid_positions_with_active_wrench=push_positions,stored_valid_positions=eligible_positions)
            for label,weights in [('parent',parent['world']),('candidate',candidate['world'])]:
                learner=Learner('cpu');learner.world.load_state_dict(weights);learner.world.requires_grad_(False)
                scales.append(learner.world.delta_norm.std().clone())
                for length in (1,8,24):
                    total=0.;positions=windows=0
                    for s in data['samples']:
                        if s['anchor_windows'] is None:continue
                        original=s['anchor_windows'];complete=original['mask'][:,:length].bool().all(1)
                        if not complete.any():continue
                        w={k:v[complete,:length] for k,v in original.items()}
                        loss,m=learner.world_loss(w);n=m['valid_world_positions']
                        assert n==len(w['state'])*length
                        total+=float(loss)*n;positions+=n;windows+=len(w['state'])
                    strict.append(dict(model=label,horizon_ms=length*10,complete_windows=windows,valid_positions=positions,
                        normalized_mse=total/positions if positions else None))
            assert all(torch.equal(scales[0],x) for x in scales)
            # The two models must be compared on identical eligible cases and complete windows.
            for ms in (10,80,240):
                x,y=[next(r for r in strict if r['model']==label and r['horizon_ms']==ms) for label in ('parent','candidate')]
                assert x['complete_windows']==y['complete_windows'] and x['valid_positions']==y['valid_positions']
            for delay in range(0,11,2):
                x,y=[next(r for r in report['rows'] if r['model']==label and r['delay_ms']==delay) for label in ('parent','candidate')]
                assert all(x[k]==y[k] for k in ('possible_cases','valid_cases','eligible','true_near_zero'))
            reports[mode]=dict(source=report,coverage=coverage,complete_window_horizons=strict)
        result=dict(reports=reports,optimizer_updates=0,normalization_updates=0,parent_sha256=sha(args.checkpoint),candidate_sha256=sha(args.candidate),
            nominal_acceptance_does_not_imply_training_acceptance=True,script_sha256=sha(Path(__file__)))
        (args.output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        lines=['# V13 v5：非零延迟与训练随机化检查','',
            '**不能直接按原训练配方续训。** 候选保留名义工况通过记录，但此次训练工况未通过。全部网络、优化器和归一化冻结；没有训练。','',
            '|工况|原模型240ms误差|候选240ms误差|共同完整窗口数|','|---|---:|---:|---:|']
        for name,r in reports.items():
            v=[next(x for x in r['complete_window_horizons'] if x['model']==m and x['horizon_ms']==240) for m in ('parent','candidate')]
            lines.append(f"|{name}|{v[0]['normalized_mse']:.6f}|{v[1]['normalized_mse']:.6f}|{v[0]['complete_windows']}|")
        lines+=['','每行使用同一轨迹、同一有效mask、同一父模型46维归一化尺度；上表只用完整窗口，失败后复位数据排除。',
            '', '|仅增加延迟|方向正确/可判定|反向|预测过弱|真实近零但候选预测非零|','|---|---:|---:|---:|---:|']
        for r in reports['delay_only']['source']['rows']:
            if r['model']=='candidate':lines.append(f"|{r['delay_ms']}ms|{r['correct']}/{r['eligible']}|{r['opposite']}|{r['weak']}|{r['spurious_nonzero']}/{r['true_near_zero']}|")
        for name,r in reports.items():
            s=r['source'];c=r['coverage']
            lines+=['',f"## {name}覆盖",'',f"seed{s['seed']}，初始{s['initial_envs']}例，20.01秒内原回合失败{s['failed_first_episodes']}例。各采样时刻有效例数："+str([(x['time_s'],x['live']) for x in s['samples']]),
                f"动作延迟分布(ms:环境数)：{c['action_delay_ms_counts']}；腿轮同延迟。传感延迟范围{c['sensor_delay_ms']}ms，强度倍率{c['motor_strength']}，总质量{c['total_mass_kg']}kg，轮摩擦{c['wheel_friction']}。",
                f"封存有效回放位置{c['stored_valid_positions']}个，其中外力非零{c['stored_valid_positions_with_active_wrench']}个（回放窗可重叠，不代表独立推力次数）。"]
        lines+=['','随机化使用真实make_env(play=False)配方，包含原质量/COM/惯量/摩擦/材料、PD/标称偏置、观测噪声/延迟及外力调度，接触材料保持训练中每4环境1个名义值的混合。仅延迟工况使用名义物理，0/2/4/6/8/10ms每组24例。',
            '0～4ms响应方向改善；6/8ms仍有反向；10ms当前命令通常尚未进入这10ms真实执行窗口，但候选仍常预测有影响。真实近零响应单列，不从诊断中隐藏。绝对噪声门槛1e-5m/s，并要求真实效应大于5倍恢复/重跑误差；少量不可判定样本和±3边界样本排除但计数保留。',
            '本次真实控制始终为相同原A300策略，模型候选不参与实际动作计算；随机工况的失败不能归因于候选改变了控制。预测比较是在相同原始失败前片段上完成，不是用幸存者填补完整行为指标。',
            '下一步优先在真实延迟/随机化分布校准预测响应，冻结策略并同时保住名义、延迟和随机工况误差后，再考虑控制更新。不能仅因本次相关性就确定唯一根因，也不自动恢复用户已删除的历史输入。',
            '首轮延迟检查r1因包装器返回整型done而中止，未产生诊断数据；修正脚本中的布尔处理后r2完成，旧目录/日志保留。生产算法、物理、XML/H7未修改，未提交推送。']
        (args.output/'README.md').write_text('\n'.join(lines)+'\n')
        print(json.dumps(dict(complete_window_horizons={k:v['complete_window_horizons'] for k,v in reports.items()},coverage={k:v['coverage'] for k,v in reports.items()}),ensure_ascii=False))

    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('No fitting')),patch.object(RunningNorm,'update',side_effect=AssertionError('Frozen normalization')):
        main()


def report_v13_v5_trial():
    """Summarize initial/final 96-case measurements without survivor-only averages."""
    import numpy as np


    def measurement(directory):
        s=json.loads((directory/'summary.json').read_text());rows=s['summary']['per_environment']
        assert s['seed']==43 and s['num_envs']==96 and s['seconds']==30
        cases={}
        for case in sorted({r['case'] for r in rows}):
            group=[r for r in rows if r['case']==case];phases={}
            for phase in ('cruise','parking'):
                entries=[r['phases'].get(phase) for r in group]
                if not all(x and x['complete'] for x in entries):
                    phases[phase]=None;continue
                phases[phase]=dict(vx_mean=float(np.mean([x['reference_vx_m_s']+x['vx_error_m_s']['mean'] for x in entries])),
                    vx_mae=float(np.mean([x['vx_error_m_s']['mae'] for x in entries])),
                    horizontal_speed_mean=float(np.mean([x['horizontal_speed_m_s']['mean'] for x in entries])),
                    horizontal_speed_peak=max(x['horizontal_speed_m_s']['max_abs'] for x in entries),
                    height_mean=s['height_m']+float(np.mean([x['height_error_m']['mean'] for x in entries])))
            cases[case]=dict(request_speed=group[0]['speed_m_s'],num_envs=len(group),
                cruise_defined=any('cruise' in r['phases'] for r in group),**phases)
        with np.load(directory/'trajectory.npz') as z:
            trace=z['values'];v=trace[::5];layout=s['layout'];valid=v[:,:,layout['valid'][0]]>.5
            a=v[:,:,slice(*layout['raw_action'])][valid]
            saturated={name:float((np.abs(a[:,ids])>=3-1e-6).mean()*100) for name,ids in [('legs',[0,1,3,4]),('wheels',[2,5])]}
            max_abs=float(np.abs(a).max());assert max_abs<=3+1e-6
            support=trace[-500:,:,slice(*layout['support'])].sum(-1)/z['weight_N'][None,:]
            support_stats=dict(min=float(support.min()),max=float(support.max()),mean=float(support.mean()),
                below_0p8_percent=float((support<.8).mean()*100),above_1p2_percent=float((support>1.2).mean()*100))
        failures=[r['episode_end_s'] for r in rows if r['episode_end_reason']=='failure']
        return dict(survived=s['summary']['survived'],balanced=s['summary']['final_balanced'],numerical_failures=s['summary']['numerical_failures'],
            failure_range_s=[min(failures),max(failures)] if failures else None,cases=cases,action_at_bound_percent=saturated,
            max_abs_action=max_abs,checkpoint_sha256=s['checkpoint_sha256'],trajectory_sha256=s['trajectory_sha256'],
            final1s_total_support_ratio=support_stats,
            balance_failed_conditions={k:sum(not r['final1s_balance_conditions'][k] for r in rows) for k in rows[0]['final1s_balance_conditions']},
            surviving_ids=[r['env'] for r in rows if r['survived']],balanced_ids=[r['env'] for r in rows if r['final_balanced']])


    def main():
        p=argparse.ArgumentParser(description=report_v13_v5_trial.__doc__);p.add_argument('--experiment',type=Path,required=True);args=p.parse_args();d=args.experiment
        initial=measurement(d/'initial-eval');final=measurement(d/'final-eval')
        audit=json.loads((d/'training-audit.json').read_text())
        report=dict(initial=initial,final=final,training=audit,
            lost_survival_ids=sorted(set(initial['surviving_ids'])-set(final['surviving_ids'])),
            lost_balance_ids=sorted(set(initial['balanced_ids'])-set(final['balanced_ids'])),
            scope='Fixed seed43 nominal 96-case 30s evaluation; no multi-seed or hardware validation')
        (d/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        lines=['# V13 v5：SM615初始化后300次策略更新','',
            f"实际更新：{audit['counts']}；学习耗时{audit['elapsed_learning_s']/60:.2f}分钟；真实转移{audit['transitions']}。世界模型4000次预热另计，actor从0到300。",'',
            '|模型|存活|双轮平衡|轮/腿动作达到±3边界比例|','|---|---:|---:|---|']
        for name,r in [('初始SM615＋限幅',initial),('训练300次',final)]:
            lines.append(f"|{name}|{r['survived']}/96|{r['balanced']}/96|{r['action_at_bound_percent']['wheels']:.3f}% / {r['action_at_bound_percent']['legs']:.3f}%|")
        lines+=['','|模型/条件|请求速度|巡航实际速度|停车均速|停车峰速|停车高度|','|---|---:|---:|---:|---:|---:|']
        for name,r in [('初始',initial),('300次',final)]:
            for case,c in r['cases'].items():
                cruise,park=c['cruise'],c['parking']
                val=lambda obj,key:'N/A' if obj is None else f"{obj[key]:.4f}"
                cruise_text=val(cruise,'vx_mean') if c['cruise_defined'] else '—'
                lines.append(f"|{name}/{case}|{c['request_speed']}|{cruise_text}|{val(park,'horizontal_speed_mean')}|{val(park,'horizontal_speed_peak')}|{val(park,'height_mean')}|")
        lines+=['',f"原初始成功样本丢失：存活{len(report['lost_survival_ids'])}，双轮平衡{len(report['lost_balance_ids'])}。",
            f"最终末1秒平衡条件失败例数：{final['balance_failed_conditions']}。总轮承重/体重范围{final['final1s_total_support_ratio']['min']:.3f}～{final['final1s_total_support_ratio']['max']:.3f}，均值{final['final1s_total_support_ratio']['mean']:.3f}；是否满足连续区间按正式逐例条件判断，不能用平均承重代替。",
            '速度单位m/s，高度m，目标高度0.26m。—表示该条件未设置巡航；N/A表示该条件存在未完成原测量窗口的样本，没有使用幸存者均值。',
            '当前配方与历史V13同时存在世界模型结构、输入坐标、夹紧和初始化差异，不能把效果归因于动作±3单项。在线世界损失随数据和归一化变化，不作为固定轨迹预测进步证据。',
            '仅固定seed43名义工况，未验证多种子或真机；H7未改。全部历史产物保留，未提交或推送。',
            '[训练命令及TensorBoard](RUNNING.md) · [恢复与计数审计](training-audit.json) · [逐例评估](final-eval/summary.json)']
        (d/'README.md').write_text('\n'.join(lines)+'\n');print(json.dumps(report,ensure_ascii=False))

    main()
