"""imitation / bc checks. Run with python -m scripts.agent imitation <action>."""
from pathlib import Path


def assess_bc():
    """Audit the authorized BC budget and heldout prediction errors; never update."""
    import argparse,hashlib,json
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ct_mjlab.bc import ActionDataset,load_actor,LEGACY_SAMPLING


    @torch.inference_mode()
    def main():
     p=argparse.ArgumentParser(description=assess_bc.__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--corrections',type=Path,action='append',default=[]);p.add_argument('--expected-updates',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
     torch.set_num_threads(1);actor,saved=load_actor(a.checkpoint)
     data=ActionDataset([a.dataset],a.corrections,action_sampling=saved['dataset'].get('action_sampling',LEGACY_SAMPLING))
     assert saved['iteration']==a.expected_updates and saved['dataset']['fingerprint']==data.description['fingerprint']
     if saved.get('initialization'):
      assert saved['total_actor_updates']==saved['initialization']['updates']+a.expected_updates
     steps=sorted({int(v['step']) for v in saved['optimizer_state_dict']['state'].values()});assert steps==[a.expected_updates]
     events=EventAccumulator(str(a.checkpoint.parent),size_guidance={'scalars':0}).Reload()
     assert [v.step for v in events.Scalars('BC/train_mse_scaled')]==list(range(1,a.expected_updates+1))
     assert all(torch.isfinite(v).all() for v in actor.state_dict().values())
     obs,target=data.sample('validation',2048,torch.Generator().manual_seed(714));err=actor.mlp(obs)-target
     assert torch.isfinite(err).all()
     result=dict(passed=True,optimizer_updates_during_assessment=0,authorized_updates=a.expected_updates,
      total_actor_updates=saved.get('total_actor_updates',saved['iteration']),initialization=saved.get('initialization'),
      optimizer_steps=steps,training_events=a.expected_updates,dataset_fingerprint=data.description['fingerprint'],
      validation_scaled_mse=float((err/saved['target_scale'].cpu()).square().mean()),
      validation_action_mae=err.abs().mean(0).tolist(),validation_action_rmse=err.square().mean(0).sqrt().tolist(),
      action_std=actor.distribution.std_param.tolist(),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
      scope='Saved budget, network values and heldout paired prediction; independent closed loop assessed separately.')
     a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

    main()


def assess_fast_bc_screen():
    """Check cached poses, frozen actions and motion statistics of the fast screen."""
    import argparse,json
    import numpy as np
    import torch
    from mjlab.utils.torch import configure_torch_backends
    from ct_mjlab.bc import load_actor
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    @torch.inference_mode()
    def assess(args):
        torch.set_num_threads(1);configure_torch_backends();actor,_=load_actor(args.checkpoint,'cuda:0')
        cached=torch.load(args.source/'nominal_mean/initial-state.pt',map_location='cpu',weights_only=False)
        groups={}
        for run in args.run:
            summary=json.loads((run/'comparison.json').read_text())
            assert summary['completed'] and summary['optimizer_updates']==0 and digest(args.checkpoint)==summary['checkpoint_sha256']
            assert summary['cached_initial_sha256']==digest(args.source/'nominal_mean/initial-state.pt')
            for name in summary['groups']:
                p=run/name;r=json.loads((p/'result.json').read_text());assert r['actor_unchanged'] and r['optimizer_updates']==0
                assert digest(p/'trace.npz')==r['trace_sha256']
                with np.load(p/'trace.npz') as archive:d={k:archive[k] for k in archive.files}
                indices=[row['original_env'] for row in r['rows']]
                np.testing.assert_array_equal(d['initial_qpos'][:,2:],cached['qpos'].numpy()[indices,2:])
                np.testing.assert_array_equal(d['initial_qvel'],cached['qvel'].numpy()[indices])
                np.testing.assert_array_equal(d['action'],d['mean']+d['noise'])
                for tick in np.linspace(0,len(d['time'])-1,8).round().astype(int):
                    mean=actor.mlp(torch.from_numpy(d['observation'][tick].copy()).cuda()).cpu().numpy()
                    np.testing.assert_allclose(mean,d['mean'][tick],atol=2e-6,rtol=2e-6)
                noise_std=d['noise'].std((0,1));target=np.array([r['leg_std'],r['leg_std'],r['wheel_std'],r['leg_std'],r['leg_std'],r['wheel_std']])
                np.testing.assert_allclose(noise_std,target,atol=1e-6,rtol=.04)
                for row in r['rows']:
                    i=row['env'];n=int(d['alive'][:,i].sum());late=d['time'][:n]>max(2.,r['seconds']-1 if r['seconds']<20 else 15.)
                    if late.any():
                        leg=float(np.sqrt(np.square(d['motor_dq'][:n,i][:,[0,1,3,4]][late]).mean()))
                        speed=float(np.linalg.norm(d['features'][:n,i,4:6][late],axis=-1).mean())
                        assert abs(leg-row['leg_rms'])<1e-10 and abs(speed-row['speed'])<1e-10
                groups[name]=dict(strict_rise=r['strict_rise'],end_balance=r['end_balance'],qualified=r['qualified'],
                    mean_leg_rms=r['mean_leg_rms'],max_leg_rms=max(x['leg_rms'] for x in r['rows'] if x['leg_rms'] is not None),
                    mean_speed=r['mean_speed'],seconds=r['seconds'],num_envs=r['num_envs'],measured_action_noise_std=noise_std.tolist(),
                    all_full_duration=bool(d['alive'].all()),leg_rms_within_002=sum(x['leg_rms'] is not None and x['leg_rms']<=.02 for x in r['rows']))
        result=dict(artifact_and_metric_checks_passed=True,optimizer_updates=0,groups=groups,
            checker_sha256=digest(__file__),checkpoint_sha256=digest(args.checkpoint),
            scope='Short screens are not20s acceptance; contact pass flags reused from actual-weight runtime probe. No retraining or reward attribution.')
        args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

    p=argparse.ArgumentParser(description=assess_fast_bc_screen.__doc__)
    p.add_argument('--run',type=Path,action='append',required=True)
    for n in ('source','checkpoint','output'):p.add_argument('--'+n,type=Path,required=True)
    assess(p.parse_args())


def assess_frozen_bc_randomization():
    """Independently recompute frozen-BC action/noise and motion evidence; no learning."""
    import argparse,json,statistics
    import numpy as np
    import torch
    from ct_mjlab.bc import load_actor
    from mjlab.utils.torch import configure_torch_backends
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    @torch.inference_mode()
    def assess(args):
        torch.set_num_threads(1);configure_torch_backends()
        comparison=json.loads((args.run/'comparison.json').read_text())
        assert comparison['completed'] and comparison['optimizer_updates']==0 and digest(args.checkpoint)==comparison['checkpoint_sha256']
        actor,_=load_actor(args.checkpoint,'cuda:0');std=actor.state_dict()['distribution.std_param'].cpu().numpy()
        summaries={};initials={};noise=[]
        for name,declared in comparison['groups'].items():
            directory=args.run/name;r=json.loads((directory/'result.json').read_text())
            assert r['optimizer_updates']==0 and r['actor_unchanged'] and r['independent_student_control'] and not r['teacher_queries_only']
            assert r['checkpoint_sha256']==comparison['checkpoint_sha256']
            assert digest(directory/'trace.npz')==r['trace_sha256']==declared['trace_sha256']
            assert digest(directory/'probe.npz')==r['probe_sha256']==declared['probe_sha256']
            initials[name]=torch.load(directory/'initial-state.pt',map_location='cpu',weights_only=False)
            with np.load(directory/'trace.npz') as d,np.load(directory/'probe.npz') as p:
                np.testing.assert_array_equal(d['action'],p['action_mean']+p['action_noise'])
                np.testing.assert_array_equal(d['initial_qpos'],initials[name]['qpos'].numpy())
                assert not d['actuator_torque'][:20].any() and len(r['rows'])==40
                for tick in np.linspace(0,len(d['time'])-1,16).round().astype(int):
                    wanted=actor.mlp(torch.from_numpy(d['observation'][tick].copy()).cuda()).cpu().numpy()
                    np.testing.assert_allclose(wanted,p['action_mean'][tick],atol=2e-6,rtol=2e-6)
                actual_std=p['action_noise'].std((0,1))
                if r['action_sampling']:
                    np.testing.assert_allclose(actual_std,std,atol=.001,rtol=0);noise.append(p['action_noise'].copy())
                else:assert not p['action_noise'].any()
                timing=[];sample_time=d['time'];support_hold=p['balance']
                for row in r['rows']:
                    i=row['env'];n=int(d['alive'][:,i].sum());late=d['time'][:n]>15.
                    assert row['strict_rise']==bool(p['strict'][:n,i].any())
                    assert row['final_balance_v31']==bool(n==2000 and p['balance'][n-1,i]>=500)
                    if late.any():
                        metrics={'last5s_leg_velocity_rms_rad_s':float(np.sqrt(np.square(d['motor_dq'][:n,i][:,[0,1,3,4]][late]).mean())),
                            'last5s_mean_speed_m_s':float(np.linalg.norm(d['features'][:n,i,4:6][late],axis=-1).mean()),
                            'last5s_xy_excursion_m':float(np.linalg.norm(d['qpos'][:n,i,:2][late]-d['qpos'][:n,i,:2][late][0],axis=-1).max())}
                        for k,v in metrics.items():assert abs(v-row[k])<1e-10,(name,i,k)
                    bad=0;first=None
                    for tick in range(n):
                        bad=bad+1 if sample_time[tick]>=2. and support_hold[tick,i]<5 else 0
                        if bad>=10:
                            first=float(sample_time[tick-9]);break
                    timing.append(dict(env=i,first_strict_support_s=row['first_strict_support_s'],
                        first_sustained_support_violation_after2s_s=first,
                        terminated_before20s_s=n*.01 if n<2000 else None))
                def metric(k):
                    v=[row[k] for row in r['rows'] if row[k] is not None]
                    return dict(mean=statistics.mean(v) if v else None,count=len(v))
                periods={}
                for label,mask in [('before_push_2to4s',(d['time']>2.)&(d['time']<=4.)),('late5s',d['time']>15.)]:
                    valid=d['alive'][mask];f=d['features'][mask][valid];q=d['motor_dq'][mask][valid]
                    reward=p['reward'][mask][valid];names=p['reward_names'].tolist()
                    periods[label]=dict(valid_steps=len(f),mean_speed_m_s=float(np.linalg.norm(f[:,4:6],axis=-1).mean()),
                        leg_velocity_rms_rad_s=float(np.sqrt(np.square(q[:,[0,1,3,4]]).mean())),
                        smp_score=float(reward[:,names.index('smp_motion')].mean()/.01),
                        anchor_error_mean_m=float(p['anchor_error'][mask][valid].mean()),
                        anchor_valid_fraction=float(p['anchor_valid'][mask][valid].mean()))
                summaries[name]=dict(strict_rise=r['strict_rise'],final_balance=r['final_balance'],qualified=r['qualified'],
                    full20=sum(row['full_20s'] for row in r['rows']),action_noise_std=actual_std.tolist(),periods=periods,
                    **{k:metric(k) for k in ('last5s_mean_speed_m_s','last5s_leg_velocity_rms_rad_s','late5s_mean_tilt_deg')},
                    first_strict_support_count=sum(row['first_strict_support_s'] is not None for row in r['rows']),
                    timing=timing,
                    sustained_balance_loss_after_strict_count=sum(row['first_sustained_balance_loss_after_strict_s'] is not None for row in r['rows']))
        def equal(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:equal(a[k],b[k])
            else:torch.testing.assert_close(a,b,atol=0,rtol=0)
        equal(initials['nominal_mean'],initials['nominal_sample']);equal(initials['random_mean'],initials['random_sample'])
        for value in initials.values():
            equal(value['qpos'],initials['nominal_mean']['qpos']);equal(value['qvel'],initials['nominal_mean']['qvel'])
        n=min(len(x) for x in noise);np.testing.assert_array_equal(noise[0][:n],noise[1][:n])
        result=dict(artifact_and_metric_checks_passed=True,optimizer_updates=0,behavior_acceptance_passed=False,
            frozen_checkpoint_sha256=comparison['checkpoint_sha256'],checker_sha256=digest(__file__),groups=summaries,
            scope='Single fixed40 cohort/seed. Initial matching and independent noise/action/motion checks; continuous physical contact flags reused from runtime probe, not recomputed from contact forces.')
        (args.run/'assessment.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

    p=argparse.ArgumentParser(description=assess_frozen_bc_randomization.__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    assess(p.parse_args())


def assess_preserved_bc_feedback():
    """Measure retained local feedback on untouched heldout standing anchors."""
    import argparse,json,math
    from types import SimpleNamespace
    import numpy as np
    import torch
    from ct_mjlab.bc import load_actor
    from ct_mjlab.envs import task_registry
    from scripts.agent.imitation.check_bc_local_feedback import pd_request
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    @torch.inference_mode()
    def assess(args):
        torch.set_num_threads(1)
        actor,saved=load_actor(args.checkpoint,'cuda:0');reference,original=load_actor(args.reference,'cuda:0')
        assert saved['initialization']['sha256']==digest(args.reference) and saved['preservation']['heldout_used'] is False
        before={k:v.clone() for k,v in actor.state_dict().items()}
        cfg,_=task_registry.get_cfgs('smp',play=True)
        source=json.loads((args.anchors/'check.json').read_text());assert source['probes_sha256']==digest(args.anchors/'probes.npz')
        from mjlab.utils.torch import configure_torch_backends
        summaries={}
        for precision in ('ieee_fp32','tf32_runtime'):
            configure_torch_backends(allow_tf32=precision=='tf32_runtime')
            rows=[]
            for variable,amplitudes in (('pitch_rad',[math.radians(x) for x in (.25,.5,1.)]),('wheel_forward_rad_s',[.1,.25,.5])):
                for amplitude in amplitudes:
                    derivatives={name:[] for name in ('stable','preserved')}
                    for tick in (2500,5000,7500):
                        with np.load(args.anchors/f'controller-{tick}.npz') as d:
                            obs=torch.from_numpy(d['observation'].copy()).cuda();q=torch.from_numpy(d['physical_q'].copy()).cuda()
                            dq=torch.from_numpy(d['physical_dq'].copy()).cuda();valid=d['valid'].copy()
                            action=SimpleNamespace(cfg=cfg.actions['pd'],_leg_action_ids=torch.tensor([0,1,3,4],device='cuda'),
                                _wheel_action_ids=torch.tensor([2,5],device='cuda'),_effort_limits=torch.tensor([40.,40.,3.9,40.,40.,3.9],device='cuda'),
                                nominal_positions=torch.from_numpy(d['nominal_positions'].copy()).cuda(),
                                reference_positions=torch.from_numpy(d['reference_positions'].copy()).cuda())
                        responses={name:[] for name in derivatives}
                        for sign in (-1,1):
                            x=obs.clone();velocity=dq.clone();delta=sign*amplitude
                            if variable=='pitch_rad':
                                pitch=x[:,7].asin()+delta;roll=torch.atan2(-x[:,8],-x[:,9])
                                x[:,7]=pitch.sin();x[:,8]=-roll.sin()*pitch.cos();x[:,9]=-roll.cos()*pitch.cos()
                            else:
                                x[:,20]+=delta*.1;x[:,21]-=delta*.1;velocity[:,2]+=delta;velocity[:,5]-=delta
                            legacy=x.clone();legacy[:,14:16]=0.
                            for name,target in (('stable',reference.mlp(legacy)),('preserved',actor.mlp(x))):
                                responses[name].append(pd_request(action,target,q,velocity).cpu().numpy())
                        for name in derivatives:derivatives[name].append(((responses[name][1]-responses[name][0])/(2*amplitude))[valid])
                    derivatives={k:np.concatenate(v) for k,v in derivatives.items()}
                    wheel={k:(v[:,2]-v[:,5])*.5 for k,v in derivatives.items()}
                    cosine=(derivatives['stable']*derivatives['preserved']).sum(-1)/(
                        np.linalg.norm(derivatives['stable'],axis=-1)*np.linalg.norm(derivatives['preserved'],axis=-1)).clip(1e-9)
                    rows.append(dict(variable=variable,amplitude=amplitude,anchors=len(cosine),
                        stable_wheel_derivative_median=float(np.median(wheel['stable'])),
                        preserved_wheel_derivative_median=float(np.median(wheel['preserved'])),
                        wheel_gain_ratio_median=float(np.median(wheel['preserved']/wheel['stable'])),
                        wheel_direction_agreement=float((wheel['stable']*wheel['preserved']>0).mean()),
                        six_motor_direction_cosine_median=float(np.median(cosine))))
            summaries[precision]=rows
        for name,value in before.items():torch.testing.assert_close(value,actor.state_dict()[name],atol=0,rtol=0)
        result=dict(completed=True,optimizer_updates=0,checkpoint_sha256=digest(args.checkpoint),reference_sha256=digest(args.reference),
            source_anchor_sha256=source['probes_sha256'],heldout_anchors_used_for_training=False,precision_comparison=summaries,
            checker_sha256=digest(Path(__file__)),scope='120 untouched heldout teacher states, fixed-history nominal requests only; does not replace independent physical40 acceptance.')
        args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

    p=argparse.ArgumentParser(description=assess_preserved_bc_feedback.__doc__)
    for name in ('checkpoint','reference','anchors','output'):p.add_argument('--'+name,type=Path,required=True)
    assess(p.parse_args())


def check_bc():
    """Check BC timing, grouped split, network parity and gradients without updates."""
    import argparse
    import hashlib
    import json

    import torch
    from ct_mjlab.bc import ActionDataset, build_actor

    parser=argparse.ArgumentParser(description=check_bc.__doc__)
    parser.add_argument('--dataset',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--corrections',type=Path,action='append',default=[])
    args=parser.parse_args();torch.set_num_threads(1)
    dataset=ActionDataset(args.dataset,args.corrections)
    actor=build_actor(observation_dim=dataset.observation_dim)
    obs,target=dataset.sample('train',256,torch.Generator().manual_seed(71))
    # 与实际PPO的MLP配置核对，不仅核对一个相似网络的张量形状。
    from ct_mjlab.envs import task_registry
    cfg,train=task_registry.get_cfgs('smp',play=True)
    assert tuple(train.actor.hidden_dims)==(256,128,64) and train.actor.activation=='elu'
    assert not train.actor.obs_normalization and not cfg.actions['pd'].motor_randomization
    state={k:v.clone() for k,v in actor.state_dict().items()}
    loss=(actor.mlp(obs)-target).square().mean();loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in actor.mlp.parameters())
    for k,v in actor.state_dict().items():torch.testing.assert_close(v,state[k],atol=0,rtol=0)
    groups={s:{e['group_id'] for e in episodes} for s,episodes in dataset.motion.splits.items()}
    assert not groups['train']&groups['validation']
    report=dict(passed=True,optimizer_updates=0,all_pair_timestamps_and_previous_actions_checked=True,
        pre_step_sensors_recomputed=True,group_disjoint=True,finite_loss=float(loss.detach()),
        dataset=dataset.description,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='dataset'},indent=2))


def check_frozen_bc_randomization():
    """Four matched40 frozen-BC replays; training conditions and action sampling toggled separately."""
    import argparse,copy,gc,json,time
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import torch
    from scripts.agent.imitation import eval_bc
    from ct_mjlab.bc import load_actor
    from ct_mjlab.smp.ppo import configure_smp
    from ct_mjlab.wheel_angles import HANDOVER_OBSERVATION_CONTRACT
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    GROUPS=(('nominal_mean',False,False),('nominal_sample',False,True),
            ('random_mean',True,False),('random_sample',True,True))


    @torch.inference_mode()
    def run(args):
        torch.set_num_threads(1);args.output.mkdir(parents=True,exist_ok=False)
        actor,saved=load_actor(args.checkpoint,args.device);actor.requires_grad_(False)
        weights={k:v.clone() for k,v in actor.state_dict().items()}
        std=weights['distribution.std_param'];torch.testing.assert_close(std,torch.full_like(std,.05),atol=0,rtol=0)
        get_cfgs=eval_bc.task_registry.get_cfgs;make_env=eval_bc.task_registry.make_env
        dataset_class=eval_bc.ActionDataset;cache={};initials={};reports={}
        def dataset(*pos,**kw):
            key=repr((pos,kw))
            if key not in cache:cache[key]=dataset_class(*pos,**kw)
            return cache[key]
        for name,randomized,sampled in GROUPS:
            print('Starting',name,flush=True);directory=args.output/name;holder={};means=[];noises=[];rewards=[];states=[]
            generator=torch.Generator(device=args.device).manual_seed(20261026)
            class FrozenActor:
                def state_dict(self):return actor.state_dict()
                def mlp(self,obs):
                    if not means:holder['initial_observation']=obs.cpu().clone()
                    mean=actor.mlp(obs)
                    noise=torch.randn(mean.shape,device=mean.device,generator=generator)*std if sampled else torch.zeros_like(mean)
                    means.append(mean.cpu().numpy().copy());noises.append(noise.cpu().numpy().copy())
                    return mean+noise
            def configs(task,*,play=False):
                cfg,train=get_cfgs(task,play=not randomized)
                holder['task_rewards']=copy.deepcopy(cfg.rewards)
                return cfg,train
            def environment(*pos,**kw):
                cfg=kw['env_cfg'];cfg.rewards=holder['task_rewards']
                configure_smp(cfg,kw['train_cfg'],args.prior,play=not randomized,policy_contract=HANDOVER_OBSERVATION_CONTRACT)
                env,result=make_env(*pos,**kw);raw=env.unwrapped;holder['raw']=raw
                names=raw.reward_manager.active_terms;holder['names']=names;step=env.step
                def measured(actions):
                    action=raw.action_manager.get_term('pd')
                    if not states:
                        initial=dict(qpos=raw.sim.data.qpos.cpu().clone(),qvel=raw.sim.data.qvel.cpu().clone(),
                            observation=holder['initial_observation'],rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(),kp=action.kp_scale.cpu().clone(),kd=action.kd_scale.cpu().clone(),
                            strength=action.motor_strength.cpu().clone(),nominal=action._nominal_pos.cpu().clone(),
                            spring_damping=action.spring_damping.cpu().clone(),spring_bias=action._spring_force_bias.cpu().clone(),
                            leg_delay=action.action_delay_steps.cpu().clone(),wheel_delay=action.wheel_action_delay_steps.cpu().clone())
                        domain=getattr(raw,'_huananhu_randomization',None)
                        if domain is not None:
                            initial.update(mass_scales=domain.mass_scales.cpu().clone(),com_offset=domain.com_offset.cpu().clone(),
                                materials={k:v.cpu().clone() for k,v in domain.materials.items()})
                        initials[name]=initial;torch.save(initial,directory/'initial-state.pt')
                    result=step(actions)
                    values=raw.reward_manager._step_reward*raw.step_dt
                    torch.testing.assert_close(values.sum(-1),result[1],atol=2e-6,rtol=2e-5)
                    rewards.append(values.cpu().numpy().copy())
                    command=raw.command_manager.get_term('standup');probe=raw._source_probe
                    states.append(dict(strict=probe['strict_ever'].cpu().numpy().copy(),
                        balance=probe['hold'].cpu().numpy().copy(),anchor_valid=command.zero_hold_anchor_valid.cpu().numpy().copy(),
                        anchor_error=(raw.scene['robot'].data.root_link_pos_w[:,:2]-command.zero_hold_anchor_xy).norm(dim=-1).cpu().numpy().copy(),
                        recover=command.recover.cpu().numpy().copy(),stable_time=command.stable_time.cpu().numpy().copy()))
                    return result
                env.step=measured
                return env,result
            case=SimpleNamespace(dataset=args.dataset,corrections=args.corrections,pose_dataset=args.pose_dataset,
                checkpoint=args.checkpoint,device=args.device,output=directory,split='validation',
                collect_corrections=False,full_precision=False)
            started=time.strftime('%Y-%m-%dT%H:%M:%S%z')
            with patch.object(eval_bc,'load_actor',return_value=(FrozenActor(),saved)), \
                    patch.object(eval_bc,'ActionDataset',side_effect=dataset), \
                    patch.object(eval_bc.task_registry,'get_cfgs',side_effect=configs), \
                    patch.object(eval_bc.task_registry,'make_env',side_effect=environment), \
                    patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Training forbidden')):
                eval_bc.run(case)
            for k,v in actor.state_dict().items():torch.testing.assert_close(v,weights[k],atol=0,rtol=0)
            report=json.loads((directory/'result.json').read_text())
            with np.load(directory/'trace.npz') as d:
                for tick in np.linspace(0,len(means)-1,16).round().astype(int):
                    expected=actor.mlp(torch.from_numpy(d['observation'][tick].copy()).to(args.device)).cpu().numpy()
                    np.testing.assert_allclose(expected,means[tick],atol=2e-6,rtol=2e-6)
                np.testing.assert_array_equal(d['action'],np.asarray(means)+np.asarray(noises))
                if not sampled:assert not np.asarray(noises).any()
                for row in report['rows']:
                    i=row['env'];n=int(d['alive'][:,i].sum());first=None;lost=None;run_bad=0
                    for tick,state in enumerate(states[:n]):
                        if first is None and state['strict'][i]:first=(tick+1)*.01
                        if first is not None:
                            run_bad=run_bad+1 if state['balance'][i]==0 else 0
                            if run_bad>=10 and lost is None:lost=(tick-8)*.01
                    tilt=np.maximum(np.abs(np.arcsin(d['features'][:n,i,1].clip(-1,1))),
                        np.abs(np.arctan2(-d['features'][:n,i,2],-d['features'][:n,i,3])))
                    row.update(first_strict_support_s=first,first_sustained_balance_loss_after_strict_s=lost,
                        late5s_mean_tilt_deg=float(np.rad2deg(tilt[1500:]).mean()) if n>1500 else None)
            np.savez_compressed(directory/'probe.npz',action_mean=np.asarray(means),action_noise=np.asarray(noises),
                reward=np.asarray(rewards),reward_names=np.asarray(holder['names']),**{k:np.asarray([s[k] for s in states]) for k in states[0]})
            report.update(randomized=randomized,action_sampling=sampled,action_std=std.cpu().tolist(),
                action_noise_seed=20261026,actor_unchanged=True,optimizer_updates=0,started_at=started,
                ended_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),probe_sha256=digest(directory/'probe.npz'),
                overrides='Original40 poses, four balanced2/4ms delay pairs, auto_reset=False; all other play/train config retained',
                scope='Frozen original BC; Gaussian samples use independent RNG with the same distribution as PPO, not a bitwise training rollout replay')
            (directory/'result.json').write_text(json.dumps(report,indent=2)+'\n');reports[name]=report
            print('Finished',name,{k:report[k] for k in ('strict_rise','final_balance','qualified')},flush=True)
            holder.clear();gc.collect();torch.cuda.empty_cache()
        def equal(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:equal(a[k],b[k])
            else:torch.testing.assert_close(a,b,atol=0,rtol=0)
        equal(initials['nominal_mean'],initials['nominal_sample']);equal(initials['random_mean'],initials['random_sample'])
        for name in initials:
            equal(initials['nominal_mean']['qpos'],initials[name]['qpos']);equal(initials['nominal_mean']['qvel'],initials[name]['qvel'])
        with np.load(args.output/'nominal_sample/probe.npz') as a,np.load(args.output/'random_sample/probe.npz') as b:
            n=min(len(a['action_noise']),len(b['action_noise']));np.testing.assert_array_equal(a['action_noise'][:n],b['action_noise'][:n])
        summary=dict(completed=True,optimizer_updates=0,checkpoint_sha256=digest(args.checkpoint),prior_sha256=digest(args.prior),
            source_sha256=digest(__file__),matched_initial_qpos_qvel=True,paired_initial_parameters_observations_rng=True,
            independent_identical_sampling_noise=True,groups={name:{k:r[k] for k in ('strict_rise','final_balance','qualified','randomized','action_sampling','trace_sha256','probe_sha256')} for name,r in reports.items()},
            scope='One matched seed/cohort; randomization is a bundle of current training physics, sensor errors and pushes, not attribution to an individual parameter.')
        (args.output/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

    p=argparse.ArgumentParser(description=check_frozen_bc_randomization.__doc__)
    for name in ('dataset','pose-dataset','checkpoint','prior','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--corrections',type=Path,action='append',default=[]);p.add_argument('--device',default='cuda:0')
    run(p.parse_args())
