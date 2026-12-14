"""imitation / wheel inputs. Run with python -m scripts.agent imitation <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def check_wheel39_ppo():
    """Real wheel39 SMP/PPO initialization, sampling and checkpoint checks; no updates."""
    import argparse,copy,json,shutil
    from dataclasses import asdict
    from unittest.mock import patch
    import torch
    from ct_mjlab.bc import load_actor
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui import multimode_observations as observations
    from ct_mjlab.envs.chuanliantui.model import ACTUATED_JOINTS
    from ct_mjlab.smp.ppo import (configure_smp,policy_observation_contract,observation_contract,
        OBSERVATION_CONTRACT,PROFILE,WHEEL_PROFILE)
    from ct_mjlab.wheel_angles import HANDOVER_OBSERVATION_CONTRACT,HANDOVER_WHEEL_ANGLES
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest,ROOT


    def rejected(call):
        try:call()
        except ValueError as error:return str(error)
        raise AssertionError('Incompatible same-dimension interface was accepted')


    @torch.inference_mode()
    def check(args):
        torch.set_num_threads(1)
        args.output.mkdir(parents=True,exist_ok=False)
        cfg,train=task_registry.get_cfgs('smp');cfg.seed=train.seed=42
        old,old_train=task_registry.get_cfgs('smp');configure_smp(old,old_train,args.prior)
        contract=policy_observation_contract(args.checkpoint,bc=True)
        assert contract==HANDOVER_OBSERVATION_CONTRACT
        configure_smp(cfg,train,args.prior,policy_contract=contract)
        assert observation_contract(old)==OBSERVATION_CONTRACT and observation_contract(cfg)==contract
        assert asdict(cfg.actions['pd'])==asdict(old.actions['pd']) and cfg.decimation==old.decimation
        assert cfg.sim.mujoco.timestep==old.sim.mujoco.timestep==.002
        assert {k:asdict(v) for k,v in cfg.rewards.items()}=={k:asdict(v) for k,v in old.rewards.items()}
        assert cfg.events['reset_pose'].func is old.events['reset_pose'].func
        assert cfg.actions['pd'].action_delay_choices_s==(.002,.004)
        immutable={str(p):digest(p) for p in (args.checkpoint,args.prior,
            ROOT/'resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml')}
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=20,device='cuda:0')
        try:
            raw=env.unwrapped;runner,_=task_registry.make_alg_runner(env,'smp',train_cfg=train,device='cuda:0')
            motor_ids=torch.tensor([raw.sim.mj_model.actuator('robot/'+name+'_motor').id
                for name in ACTUATED_JOINTS],device=raw.device)
            critic={k:v.clone() for k,v in runner.alg._raw_critic.state_dict().items()}
            runner.initialize_from_bc(args.checkpoint)
            actor,saved=load_actor(args.checkpoint,'cuda:0');obs=env.get_observations()
            torch.testing.assert_close(actor(obs),runner.alg._raw_actor(obs),atol=0,rtol=0)
            for key,value in actor.state_dict().items():torch.testing.assert_close(runner.alg._raw_actor.state_dict()[key],value,atol=0,rtol=0)
            for key,value in critic.items():torch.testing.assert_close(runner.alg._raw_critic.state_dict()[key],value,atol=0,rtol=0)
            assert not runner.alg.optimizer.state and not hasattr(raw.action_manager.get_term('pd'),'teacher')
            assert not hasattr(raw,'_bc_reference_observer')
            path=args.output/'untrained-interface.pt';runner.save(str(path))
            source=torch.load(path,map_location='cpu',weights_only=False)
            assert source['infos']['observation_contract']==contract and source['infos']['experiment_profile_contract']==WHEEL_PROFILE
            assert source['infos']['wheel_angles']==HANDOVER_WHEEL_ANGLES
            assert policy_observation_contract(path)==contract
            errors={};bad=args.output/'rejected.pt'
            for name,change in (
                ('legacy_profile',lambda x:x['infos'].update(observation_contract=OBSERVATION_CONTRACT,experiment_profile_contract=PROFILE)),
                ('wrong_wheel_origin',lambda x:x['infos']['wheel_angles'].update(origin='episode_reset')),
                ('wrong_xml',lambda x:x['infos'].update(xml_sha256='different')),
                ('wrong_prior',lambda x:x['infos']['smp'].update(prior_sha256='different')),
                ('adaptive_scale',lambda x:x['infos']['smp_normalizer']['mean_abs'].fill_(2.))):
                corrupt=copy.deepcopy(source);change(corrupt);torch.save(corrupt,bad)
                errors[name]=rejected(lambda:runner.load(str(bad)))
            errors['old_bc']=rejected(lambda:runner.initialize_from_bc(args.legacy))
            from ct_mjlab.scripts.export import load_actor as export_actor
            errors['legacy_export']=rejected(lambda:export_actor(path))
            # 合成相位与轮角变化，只检查清零算术；不把它当实际起立成功。
            state=observations.get_state(raw);command=state.command
            ids=torch.arange(20,device=raw.device);chosen=ids[::2];other=ids[1::2]
            command.recovered.zero_();state.wheel_angle_handover_latched.zero_()
            q=raw.sim.data.qpos.clone();vel=raw.sim.data.qvel.clone();action=state.action
            raw.sim.data.qpos[:,state._motor_q_adr[4:6]]+=torch.tensor([1.,-2.],device=raw.device)
            raw.sim.forward();state.sample_substep();history=state.delay.history.clone()
            fifo=action._action_history.clone();command.recovered[chosen]=True
            critic_obs=state.critic()
            assert not critic_obs[chosen,14:16].any() and state.wheel_angle_handover_latched[chosen].all()
            assert not state.delay.history[:,chosen,10:12].any()
            torch.testing.assert_close(state.delay.history[:,other],history[:,other],atol=0,rtol=0)
            keep=torch.ones(18,dtype=torch.bool,device=raw.device);keep[10:12]=False
            torch.testing.assert_close(state.delay.history[:,:,keep],history[:,:,keep],atol=0,rtol=0)
            torch.testing.assert_close(action._action_history,fifo,atol=0,rtol=0)
            locked=state.wheel_angle_origin.clone();state.actor();state.critic();state.sample_substep()
            torch.testing.assert_close(state.wheel_angle_origin,locked,atol=0,rtol=0)
            raw.sim.data.qpos.copy_(q);raw.sim.data.qvel.copy_(vel);raw.sim.forward()
            raw.reset(seed=43);assert not state.wheel_angle_handover_latched.any()
            torch.testing.assert_close(state.wheel_angle_origin,state.wheel_angles(),atol=0,rtol=0)
            assert not state.critic()[:,14:16].any()
            obs=env.get_observations();prior=raw._smp_reward
            frozen={k:v.clone() for k,v in prior.prior.state_dict().items()}
            with patch.object(runner.alg.optimizer,'step',side_effect=AssertionError('Training forbidden')):
                for tick in range(24):
                    obs,rewards,dones,extras=env.step(runner.alg.act(obs))
                    runner.alg.process_env_step(obs,rewards,dones,extras)
                    assert obs['actor'].shape==(20,39) and obs['critic'].shape==(20,82)
                    assert torch.isfinite(rewards).all() and all(torch.isfinite(v).all() for v in obs.values())
                    torch.testing.assert_close((raw.reward_manager._step_reward*raw.step_dt).sum(-1),rewards,atol=2e-6,rtol=2e-5)
                    if tick<20:assert not raw.sim.data.actuator_force[:,motor_ids].any()
                runner.alg.compute_returns(obs)
            before_origin=state.wheel_angle_origin[1:].clone();before_latch=state.wheel_angle_handover_latched[1:].clone()
            history=state.delay.history[:,1:].clone();motion=prior.history.frames[1:].clone();counts=prior.history.count[1:].clone()
            raw.reset(env_ids=ids[:1])
            assert not state.wheel_angle_handover_latched[0]
            torch.testing.assert_close(state.wheel_angle_origin[1:],before_origin,atol=0,rtol=0)
            torch.testing.assert_close(state.wheel_angle_handover_latched[1:],before_latch,atol=0,rtol=0)
            torch.testing.assert_close(state.delay.history[:,1:],history,atol=0,rtol=0)
            torch.testing.assert_close(prior.history.frames[1:],motion,atol=0,rtol=0)
            torch.testing.assert_close(prior.history.count[1:],counts,atol=0,rtol=0)
            for key,value in frozen.items():torch.testing.assert_close(prior.prior.state_dict()[key],value,atol=0,rtol=0)
            # 恢复策略／评分RNG，环境新回合参考由reset生成，不能套用旧物理回合原点。
            raw.reset(seed=44);origin=state.wheel_angle_origin.clone()
            runner.load(str(path));assert runner.bc_init['sha256']==digest(args.checkpoint)
            assert torch.equal(prior.generator.get_state().cpu(),source['infos']['smp_generator'].cpu())
            torch.testing.assert_close(state.wheel_angle_origin,origin,atol=0,rtol=0)
            for key,value in critic.items():torch.testing.assert_close(runner.alg._raw_critic.state_dict()[key],value,atol=0,rtol=0)
            assert not runner.alg.optimizer.state and runner.current_learning_iteration==0
            obs=env.get_observations();torch.testing.assert_close(actor(obs),runner.alg._raw_actor(obs),atol=0,rtol=0)
            for name,sha in immutable.items():assert digest(name)==sha
            result=dict(passed=True,optimizer_updates=0,num_envs=20,rollout_steps=24,returns_computed=True,
                observation_contract=contract,ppo_profile=WHEEL_PROFILE,actor_dim=39,critic_dim=82,actions=6,
                bc_total_updates=saved['total_actor_updates'],actor_weights_and_outputs_identical=True,critic_unchanged=True,
                ppo_optimizer_empty=True,standard_deviation=.05,ground_hold_actual_zero=True,
                initial_reset_and_first_recovery_reference=True,only_wheel_position_history_cleared=True,
                no_repeated_reanchor=True,partial_reset_no_cross_env_history_leak=True,
                actor_critic_optimizer_and_smp_rng_roundtrip=True,physical_episode_reference_not_restored_from_checkpoint=True,
                reward_weights_physics_and_control_unchanged=True,all_reward_contributions_sum_once_dt=True,prior_and_immutable_inputs_unchanged=True,
                rejects=errors,bc_init=runner.bc_init,checkpoint_sha256=digest(path),immutable_sha256=immutable,
                scope='Real20-env randomized finite sampling/returns plus explicit phase arithmetic; no optimization, parking improvement or deployment claim.')
            (args.output/'check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
        finally:env.close()

    p=argparse.ArgumentParser(description=check_wheel39_ppo.__doc__)
    for name in ('checkpoint','legacy','prior','output'):p.add_argument('--'+name,type=Path,required=True)
    check(p.parse_args())


def check_wheel39_ppo_entries():
    """Exercise actual wheel39 PPO entry dispatch; intercept learn before any rollout/update."""
    import argparse,json
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    from ct_mjlab.envs import task_registry
    from ct_mjlab.smp.ppo import SmpOnPolicyRunner,WHEEL_PROFILE
    from ct_mjlab.smp.finetune import PROFILE as FINETUNE_PROFILE, PROFILE_V2, PROFILE_ISAAC, PROFILE_ISAAC_V2, PROFILE_ISAAC_V3
    from ct_mjlab.wheel_angles import HANDOVER_OBSERVATION_CONTRACT


    def check(args):
        torch.set_num_threads(1);args.output.mkdir(parents=True,exist_ok=False)
        from ct_mjlab.scripts import train,play,check as finite
        from ct_mjlab.scripts.eval import evaluate_seed
        profile=(PROFILE_V2 if args.bc_finetune=='v2' else FINETUNE_PROFILE) if getattr(args,'bc_finetune',False) else WHEEL_PROFILE
        if args.bc_finetune == 'isaac-standup': profile = PROFILE_ISAAC
        if args.bc_finetune == 'isaac-standup-v2': profile = PROFILE_ISAAC_V2
        if args.bc_finetune == 'isaac-standup-v3': profile = PROFILE_ISAAC_V3
        original=task_registry.make_alg_runner;calls=[]
        def make_runner(*pos,**kw):
            if kw.get('log_dir')=='default':kw['log_dir']=args.output/('dispatch-'+('resume' if kw.get('resume') else 'bc'))
            runner,cfg=original(*pos,**kw)
            assert runner.observation_contract==HANDOVER_OBSERVATION_CONTRACT
            assert runner.experiment_profile==profile and not runner.alg.optimizer.state
            runner._entry_expected_steps=(torch.load(kw['resume'],map_location='cpu',weights_only=False)
                ['infos']['env_state']['common_step_counter'] if kw.get('resume') else 0)
            calls.append(runner)
            return runner,cfg
        class BeforeLearn(Exception):pass
        def no_learn(runner,**kw):
            assert kw['num_learning_iterations']==1 and runner.bc_init
            assert runner.env.unwrapped.common_step_counter==runner._entry_expected_steps and not runner.alg.optimizer.state
            raise BeforeLearn()
        base=dict(task='smp',seed=42,num_envs=2,device='cuda:0',smp_prior=args.prior,
                  bc_finetune=getattr(args,'bc_finetune',False))
        # 真实创建、初始化／恢复并写参数；learn入口即停止，不允许调用优化器。
        with patch.object(task_registry,'make_alg_runner',side_effect=make_runner), \
                patch.object(SmpOnPolicyRunner,'learn',no_learn), \
                patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Training forbidden')):
            for bc,resume in ((args.bc,None),(None,args.checkpoint)):
                ppo_init = args.ppo_init if resume is None else None
                try:train.train(SimpleNamespace(**base,bc_init=None if ppo_init else bc,ppo_init=ppo_init,
                                               resume=resume,iterations=1,run_name='interface-check'))
                except BeforeLearn:pass
                else:raise AssertionError('train dispatch did not reach intercepted learn')
            finite.check(SimpleNamespace(**base,checkpoint=args.checkpoint,steps=4))
            class Viewer:
                def __init__(self,env,policy):self.env,self.policy=env,policy
                def run(self):
                    with torch.inference_mode():
                        obs=self.env.get_observations()
                        for _ in range(4):
                            obs,reward,_,_=self.env.step(self.policy(obs))
                            assert obs['actor'].shape==(2,39) and torch.isfinite(reward).all()
            with patch('mjlab.viewer.ViserPlayViewer',Viewer):
                play.play(SimpleNamespace(**base,checkpoint=args.checkpoint,viewer='viser',viser_port=None,knockdown_every=None))
            result,rows,_=evaluate_seed(SimpleNamespace(num_envs=2,start_mode='force',smp_prior=args.prior,
                device='cuda:0',checkpoint=args.checkpoint,capture=False,steps=4,knockdown_at=None,knockdown_speed=(18.,28.)),42)
            assert len(rows)==2 and result['extras']['ground_start_envs']==2
        report=dict(passed=True,optimizer_updates=0,ppo_profile=profile,observation_contract=HANDOVER_OBSERVATION_CONTRACT,
            real_train_bc_initialization_and_resume_dispatch=not bool(args.ppo_init),
            real_train_ppo_transfer_and_resume_dispatch=bool(args.ppo_init),learn_intercepted_before_sampling=True,
            check_entry_steps=4,play_entry_steps=4,eval_entry_steps=4,num_envs=2,
            viewer_boundary_mocked=True,visual_viewer_not_tested=True,default_logs_not_created=True)
        (args.output/'check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

    p=argparse.ArgumentParser(description=check_wheel39_ppo_entries.__doc__)
    for name in ('bc','checkpoint','prior','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--bc-finetune',nargs='?',const='v1',default=False,choices=('v1','v2','isaac-standup','isaac-standup-v2','isaac-standup-v3'))
    p.add_argument('--ppo-init',type=Path)
    check(p.parse_args())


def check_wheel_angle_bc_baseline():
    """Zero-update control: preserve stable legacy39 control while ignoring wheel slots."""
    import argparse,copy,json,shutil
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,load_actor
    from ct_mjlab.wheel_angles import WHEEL_ANGLES
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest
    from scripts.agent.imitation import eval_bc
    from scripts.agent.imitation import assess_bc_closed_loop


    @torch.inference_mode()
    def check(args):
        torch.set_num_threads(1)
        actor,saved=load_actor(args.checkpoint,args.device)
        old,_=load_actor(args.checkpoint,args.device)
        assert saved['format']=='ct_bc_actor39_pd6_v1' and actor.mlp[0].in_features==39
        before={k:v.clone() for k,v in actor.state_dict().items()}
        # 旧模型这两列的训练输入恒为零；将对应列置零，保持其余37通道的原函数。
        actor.mlp[0].weight[:,14:16]=0.
        data=ActionDataset([args.dataset],require_reference=True)
        assert data.description['wheel_angles']==WHEEL_ANGLES
        obs,_=data.sample('validation',2048,torch.Generator().manual_seed(714));obs=obs.to(args.device)
        legacy=obs.clone();legacy[:,14:16]=0.
        error=float((actor.mlp(obs)-old.mlp(legacy)).abs().max())
        torch.testing.assert_close(actor.mlp(obs),old.mlp(legacy),atol=2e-6,rtol=2e-6)
        changed=obs.clone();changed[:,14]=torch.linspace(-100,100,len(obs),device=args.device);changed[:,15]=-changed[:,14]
        torch.testing.assert_close(actor.mlp(obs),actor.mlp(changed),atol=0,rtol=0)
        args.output.mkdir(parents=True,exist_ok=False)
        runtime=copy.deepcopy(saved);runtime['dataset']=data.description
        protocol=dict(diagnostic_only=True,optimizer_updates=0,checkpoint_written=False,
            original_checkpoint_sha256=digest(args.checkpoint),
            original_training_fingerprint=saved['dataset']['fingerprint'],
            runtime_dataset_fingerprint=data.description['fingerprint'],
            transform='In-memory first-layer columns14,15 set to zero; every other parameter unchanged',
            max_offline_action_difference=error,arbitrary_wheel_angles_have_no_action_effect=True)
        (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        call=SimpleNamespace(dataset=args.dataset,corrections=[],checkpoint=args.checkpoint,pose_dataset=args.pose_dataset,
            device=args.device,split='validation',collect_corrections=False,full_precision=False,output=args.output/'evaluation')
        with patch.object(eval_bc,'load_actor',return_value=(actor,runtime)):eval_bc.run(call)
        result_path=args.output/'evaluation/result.json';report=json.loads(result_path.read_text())
        report.update(diagnostic_only=True,actor_transform=protocol['transform'],
            original_training_dataset_fingerprint=saved['dataset']['fingerprint'],
            dataset_fingerprint_scope='Runtime observation/pose manifest only; historical training data not replaced')
        result_path.write_text(json.dumps(report,indent=2)+'\n')
        comparison=SimpleNamespace(run=args.output/'evaluation',previous=args.previous,checkpoint=args.checkpoint,
            dataset=args.dataset,expected_updates=saved['total_actor_updates'],output=args.output/'comparison.json')
        with patch.object(assess_bc_closed_loop,'load_actor',return_value=(actor,runtime)):assess_bc_closed_loop.assess(comparison)
        with np.load(args.output/'evaluation/trace.npz') as d:
            differences=[]
            for tick in np.linspace(0,len(d['time'])-1,16).round().astype(int):
                current=torch.from_numpy(d['observation'][tick].copy()).to(args.device)
                previous=current.clone();previous[:,14:16]=0.
                torch.testing.assert_close(actor.mlp(current),old.mlp(previous),atol=2e-6,rtol=2e-6)
                differences.append(float((actor.mlp(current)-old.mlp(previous)).abs().max()))
            angles=d['observation'][...,14:16][d['alive']]
        for name,value in before.items():
            actual=actor.state_dict()[name]
            if name=='mlp.0.weight':
                keep=value.clone();keep[:,14:16]=0.;torch.testing.assert_close(actual,keep,atol=0,rtol=0)
            else:torch.testing.assert_close(actual,value,atol=0,rtol=0)
            torch.testing.assert_close(old.state_dict()[name],value,atol=0,rtol=0)
        assert digest(args.checkpoint)==protocol['original_checkpoint_sha256']
        root=Path(__file__).resolve().parents[3]
        sources={}
        files=list((root/'mjlab_training/src/ct_mjlab').rglob('*.py'))+[Path(__file__),root/'scripts/agent/imitation/eval_bc.py',root/'scripts/agent/imitation/assess_bc_closed_loop.py']
        for file in files:
            name=file.relative_to(root);destination=args.output/'snapshot'/name
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,destination);sources[str(name)]=digest(file)
        result=dict(completed=True,optimizer_updates=0,protocol=protocol,
            original_nonwheel_parameters_preserved=True,new_checkpoint_written=False,
            max_live_action_difference_from_legacy_zero_slot_actor=max(differences),
            wheel_angles_range_rad=[angles.min(0).tolist(),angles.max(0).tolist()],
            strict_rise=report['strict_rise'],final_balance=report['final_balance'],qualified=report['qualified'],
            num_envs=report['num_envs'],source_sha256=sources,
            interpretation='Only checks new observation plumbing with stable control retained; does not test learning wheel-angle dependence')
        (args.output/'check.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))

    p=argparse.ArgumentParser(description=check_wheel_angle_bc_baseline.__doc__)
    for name in ('dataset','pose-dataset','checkpoint','previous','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');check(p.parse_args())


def check_wheel_angle_bc_corrections():
    """Audit actual teacher recovery labels for wheel-angle BC; performs no update."""
    import argparse,json
    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,load_actor,ORDER
    from scripts.agent.imitation.prepare_bc_wheel_dataset import audit_sources,digest,write


    @torch.inference_mode()
    def check(args):
        torch.set_num_threads(1)
        base=ActionDataset([args.dataset],require_reference=True)
        actor,saved=load_actor(args.checkpoint,'cuda:0')
        assert saved['dataset']['fingerprint']==base.description['fingerprint']
        from mjlab.utils.torch import configure_torch_backends
        configure_torch_backends()
        before={k:v.clone() for k,v in actor.state_dict().items()}
        groups=set(base.description['group_split']['train'])
        sources=[]
        for directory in args.corrections:
            report=json.loads((directory/'result.json').read_text())
            evidence=audit_sources(directory,report)
            assert report['completed'] and report['optimizer_updates']==0
            assert report['teacher_queries_only'] is False and not report['heldout_used']
            assert {r['group_id'] for r in report['rows']}==groups and len(report['rows'])==156
            assert report['base_motion_fingerprint']==base.motion.fingerprint
            assert report['checkpoint_sha256']==digest(args.checkpoint)
            assert report['trace_sha256']==digest(directory/'trace.npz')
            qualified=np.array([r['qualified'] for r in report['rows']])
            with np.load(directory/'trace.npz') as d:
                valid=d['label_valid']&d['alive']
                assert valid.sum()==report['valid_correction_frames']>0
                post=d['time']>report['takeover_s']
                allowed=np.broadcast_to(qualified,valid.shape)
                if report.get('label_scope')=='qualified_full_recoveries_plus_rise_only_v1':
                    rise=np.array([r['rise_qualified'] for r in report['rows']])
                    allowed=allowed|((d['time']<=2.)[:,None]&rise[None,:])
                assert not valid[~post].any() and not (valid&~allowed).any()
                assert d['teacher_selected'][post][d['alive'][post]].all() and not d['teacher_selected'][~post].any()
                assert d['teacher_selected'][valid].all() and not d['target_clipped'][valid].any()
                assert not d['teacher_fault'][valid].any() and not (d['teacher_phase'][valid]==4).any()
                assert d['alive'][:,qualified].all() and not d['done'][:-1,qualified].any()
                assert not d['actuator_torque'][:20].any()
                np.testing.assert_array_equal(d['applied_action'],np.where(d['teacher_selected'][...,None],d['label'],d['student_action']))
                np.testing.assert_array_equal(d['applied_action'][valid],d['label'][valid])
                np.testing.assert_allclose(d['observation_time'],d['action_time'],atol=1e-8,rtol=0)
                continuous=d['alive'][1:]&d['alive'][:-1]
                np.testing.assert_allclose(d['source_q'][1:][continuous],d['motor_q'][:-1][continuous],atol=2e-6,rtol=2e-6)
                np.testing.assert_allclose(d['observation'][1:,...,22:28][continuous],
                    d['applied_action'][:-1,...,ORDER][continuous].clip(-100,100),atol=2e-6,rtol=2e-6)
                expected=(d['source_q'][...,[2,5]]-d['source_q'][0][...,[2,5]]).clip(-100,100)
                np.testing.assert_allclose(d['observation'][...,14:16][valid],expected[valid],atol=2e-6,rtol=2e-6)
                action_difference=[]
                for tick in np.linspace(0,len(d['time'])-1,16).round().astype(int):
                    predicted=actor.mlp(torch.from_numpy(d['observation'][tick].copy()).cuda()).cpu().numpy()
                    np.testing.assert_allclose(predicted,d['student_action'][tick],atol=2e-6,rtol=2e-6)
                    action_difference.append(float(np.max(abs(predicted-d['student_action'][tick]))))
                first=int(np.flatnonzero(post)[0])
                error=(d['student_action'][first,qualified]-d['label'][first,qualified])
                sources.append(dict(path=str(directory),qualified=int(qualified.sum()),candidate_count=len(qualified),
                    qualified_groups=len({r['group_id'] for r in report['rows'] if r['qualified']}),
                    valid_frames=int(valid.sum()),rise_frames=int(valid[d['time']<=2.].sum()),
                    rise_only_candidates=sum(r.get('rise_qualified',False) and not r['qualified'] for r in report['rows']),
                    intervention_action_rmse=np.sqrt(np.square(error).mean(0)).tolist(),
                    max_recomputed_student_action_difference=max(action_difference),
                    trace_sha256=report['trace_sha256'],source_audit=evidence))
        mixed=ActionDataset([args.dataset],args.corrections,require_reference=True)
        for original,augmented in zip(base.frames['validation'],mixed.frames['validation']):
            torch.testing.assert_close(original,augmented,atol=0,rtol=0)
        for original,augmented in zip(base.sample('validation',2048,torch.Generator().manual_seed(714)),
                mixed.sample('validation',2048,torch.Generator().manual_seed(714))):
            torch.testing.assert_close(original,augmented,atol=0,rtol=0)
        assert mixed.motion.fingerprint==base.motion.fingerprint
        for name,value in before.items():torch.testing.assert_close(value,actor.state_dict()[name],atol=0,rtol=0)
        result=dict(passed=True,optimizer_updates=0,sources=sources,dataset=mixed.description,
            checkpoint_sha256=digest(args.checkpoint),heldout_tensors_and_fixed_sample_unchanged=True,
            training_pose_groups_only=True,actual_teacher_labels_only=True,zero_startup_force=True,
            added_training_frames=len(mixed.frames['train'][0])-len(base.frames['train'][0]),
            checker_sha256=digest(Path(__file__)),
            scope='Screened real teacher interventions after frozen student prefixes, aligned wheel-angle/previous-action inputs and exclusion of heldout poses; no policy or SMP training')
        write(args.output,result)
        print(json.dumps({k:v for k,v in result.items() if k!='dataset'},indent=2))

    p=argparse.ArgumentParser(description=check_wheel_angle_bc_corrections.__doc__)
    for name in ('dataset','checkpoint','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--corrections',type=Path,action='append',required=True);check(p.parse_args())


def check_wheel_angle_handover():
    """Check first-rise wheel-angle clearing, history isolation and legacy compatibility; no learning."""
    import argparse,hashlib,json
    from dataclasses import replace
    import torch
    from mjlab.managers.event_manager import EventTermCfg
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui import multimode_observations as observations
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML
    from ct_mjlab.smp.ppo import SmpCommandCfg,reset_pose
    from ct_mjlab import wheel_angles


    @torch.inference_mode()
    def check(args):
        cfg,train=task_registry.get_cfgs('smp',play=True)
        assert not cfg.observations['actor'].terms['proprioception'].params['cfg'].wheel_angle_handover_reset
        cfg.auto_reset=False;cfg.rewards={};cfg.terminations={}
        cfg.commands['standup']=SmpCommandCfg();cfg.events['reset_pose']=EventTermCfg(func=reset_pose,mode='reset')
        observations.configure_wheel_angle_observations(cfg,handover_reset=True)
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=20,device=args.device)
        try:
            raw=env.unwrapped;raw.reset(seed=42);state=observations.get_state(raw);command=state.command
            command.ground_start[:]=True;command.recovered[:]=False
            ids=torch.arange(20,device=raw.device);chosen=ids[::2];other=ids[1::2]
            adr=state._motor_q_adr[4:6];origin=state.wheel_angle_origin.clone()
            increment=torch.tensor([2.,-3.],device=raw.device)
            raw.sim.data.qpos[:,adr]=origin+increment;raw.sim.forward();state.sample_substep()
            before_actor=state.actor();before_critic=state.critic()
            torch.testing.assert_close(before_actor[:,14:16],increment.expand(20,2),atol=2e-6,rtol=2e-6)
            q=raw.sim.data.qpos.clone();v=raw.sim.data.qvel.clone();fifo=state.action._action_history.clone()
            history=state.delay.history.clone();command.recovered[chosen]=True
            actor=state.actor();critic=state.critic()
            assert actor.shape==(20,39) and critic.shape==(20,82)
            assert not actor[chosen,14:16].any() and not critic[chosen,14:16].any()
            assert not state.delay.history[:,chosen,10:12].any()
            for after,before in ((actor,before_actor),(critic,before_critic)):
                keep=torch.ones(after.shape[-1],dtype=torch.bool,device=raw.device);keep[14:16]=False
                # 恢复信号本身会改模式标志；这里只比较轮角变更之外的传感器和动作字段。
                torch.testing.assert_close(after[:,:28][:,keep[:28]],before[:,:28][:,keep[:28]],atol=0,rtol=0)
            torch.testing.assert_close(state.delay.history[:,other],history[:,other],atol=0,rtol=0)
            keep=torch.ones(18,dtype=torch.bool,device=raw.device);keep[10:12]=False
            torch.testing.assert_close(state.delay.history[:,:,keep],history[:,:,keep],atol=0,rtol=0)
            for now,old in ((raw.sim.data.qpos,q),(raw.sim.data.qvel,v),(state.action._action_history,fifo)):
                torch.testing.assert_close(now.clone(),old,atol=0,rtol=0)
            # 清零后继续累计；恢复信号反复变化或速度命令改变都不能再次锁定。
            locked=state.wheel_angle_origin.clone();raw.sim.data.qpos[:,adr]+=increment
            command.recovered[:]=False;state.sample_substep();command.recovered[chosen]=True
            command._command[:,0]=.3;state.sample_substep()
            torch.testing.assert_close(state.actor()[chosen,14:16],increment.expand(len(chosen),2),atol=2e-6,rtol=2e-6)
            torch.testing.assert_close(state.wheel_angle_origin,locked,atol=0,rtol=0)
            # 让critic先读取也只能锁一次；延迟历史只清两轮位置。
            command.recovered[other]=True;state.cfg=replace(state.cfg,noise=True,delay=True)
            state.delay.lags[:,2]=2;state.noise[:]=0.;state.noise[:,10:12]=.01
            critic=state.critic();assert not critic[other,14:16].any()
            torch.testing.assert_close(state.actor()[other,14:16],torch.full((len(other),2),.01,device=raw.device),atol=0,rtol=0)
            stable_origin=state.wheel_angle_origin.clone();stable_history=state.delay.history.clone()
            state.actor();state.critic();state.actor()
            torch.testing.assert_close(state.wheel_angle_origin,stable_origin,atol=0,rtol=0)
            torch.testing.assert_close(state.delay.history,stable_history,atol=0,rtol=0)
            state.cfg=replace(state.cfg,noise=False,delay=False);state.delay.lags[:]=0
            keep_origin=state.wheel_angle_origin[1:].clone();keep_history=state.delay.history[:,1:].clone()
            command.recovered[0]=False;observations.reset_observations(raw,ids[:1],cfg=state.cfg)
            assert not state.wheel_angle_handover_latched[0] and not state.actor()[0,14:16].any()
            torch.testing.assert_close(state.wheel_angle_origin[1:],keep_origin,atol=0,rtol=0)
            torch.testing.assert_close(state.delay.history[:,1:],keep_history,atol=0,rtol=0)
            # 旧v1明确不启用清零，恢复信号不会改变原点。
            state.cfg=replace(state.cfg,wheel_angle_handover_reset=False)
            command.recovered[:]=True;old_origin=state.wheel_angle_origin.clone()
            state.actor();state.sample_substep();state.critic()
            torch.testing.assert_close(state.wheel_angle_origin,old_origin,atol=0,rtol=0)
            state.cfg=replace(state.cfg,wheel_angle_handover_reset=True)
            raw.reset(seed=43);assert not state.wheel_angle_handover_latched.any()
            obs=raw.observation_manager.compute(update_history=True)
            for tick in range(50):
                obs,_,_,_=env.step(torch.zeros(20,6,device=raw.device))
                assert all(torch.isfinite(value).all() for value in obs.values())
                if tick<20:assert not state.action.torques.any()
            result=dict(passed=True,optimizer_updates=0,num_envs=20,finite_physics_s=.5,
                observation_contract=wheel_angles.HANDOVER_OBSERVATION_CONTRACT,actor_dim=39,critic_dim=82,
                phase_signal_in_arithmetic_checks='explicitly driven recovered flags; actual teacher transition checked separately',
                first_recovery_zero=True,continues_accumulating=True,no_repeated_reanchor=True,
                actor_or_critic_first_consistent=True,only_wheel_position_history_cleared=True,
                delay_noise_and_partial_reset_checked=True,physics_and_action_fifo_unchanged_at_reanchor=True,
                legacy_v1_recovery_does_not_reanchor=True,default_ppo_flag_false=True,
                xml_sha256=hashlib.sha256(MODEL_XML.read_bytes()).hexdigest(),
                scope='Observation arithmetic and finite simulation only; no policy training or parking success claim')
            args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
        finally:env.close()

    p=argparse.ArgumentParser(description=check_wheel_angle_handover.__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');check(p.parse_args())


def check_wheel_angle_handover_data():
    """Audit actual first-recovery wheel clearing in fresh teacher records; no training."""
    import argparse,hashlib,json
    import numpy as np
    from ct_mjlab.bc import (ActionDataset,check_handover_wheel_pairs,load_actor,check_aligned_position_pairs,
                            ALIGNED_LABEL_REFERENCE,LABEL_REFERENCE,check_label_reference)
    from ct_mjlab import wheel_angles
    from scripts.agent.imitation.prepare_bc_wheel_dataset import audit_sources


    from scripts.agent.shared.files import sha256 as digest


    def check(args):
        m=json.loads(args.dataset.read_text());report=json.loads((args.dataset.parent/'report.json').read_text())
        assert report['complete'] and report['optimizer_updates']==0
        assert m['observation_contract']==wheel_angles.HANDOVER_OBSERVATION_CONTRACT
        source=audit_sources(args.dataset.parent,m);rows=[];difference=0.
        aligned=m['label_reference']==ALIGNED_LABEL_REFERENCE
        for row in m['episodes']+report['rejected_episodes']:
            path=args.dataset.parent/row['path'];assert digest(path)==row['sha256']
            with np.load(path) as d:
                valid=d['alive'];angles=check_handover_wheel_pairs(d,d['source_motor_q'],d['observation'],valid)
                if aligned:check_aligned_position_pairs(d,valid)
                np.testing.assert_array_equal(d['action'],d['label'])
                np.testing.assert_array_equal(d['action'],d['applied_action'])
                assert not d['actuator_torque'][:20].any()
                np.testing.assert_array_equal(d['observation_time'],d['action_time'])
                difference=max(difference,float(np.max(np.abs(angles.clip(-100,100)[valid]-d['observation'][valid,14:16]))))
                latched=d['wheel_angle_handover_latched']
                events=np.flatnonzero(latched & ~np.concatenate(([False],latched[:-1])) & valid)
                assert len(events)<=1
                done=np.flatnonzero((d['phase']==3)&valid)
                if len(events):
                    index=events[0];assert not d['observation'][index,14:16].any()
                    assert np.max(np.abs(angles[index:][valid[index:]]))>0
                    # 人为破坏参考必须被拒绝，避免只信文件里的观测。
                    values={k:d[k].copy() for k in ('wheel_angle_origin','wheel_angle_handover_latched','wheel_angle_recovered')}
                    values['wheel_angle_origin'][index:,0]+=.1
                    try:check_handover_wheel_pairs(values,d['source_motor_q'],d['observation'],valid)
                    except AssertionError:pass
                    else:raise AssertionError('Corrupt wheel reference was accepted')
                rows.append(dict(env=row['env'],qualified=row['qualified'],reanchor_count=len(events),
                    reanchor_time_s=float(d['observation_time'][events[0]]) if len(events) else None,
                    teacher_done_time_s=float(d['action_time'][done[0]]) if len(done) else None))
                if aligned:
                    lqr_events=np.flatnonzero(d['lqr_position_reference_event'] & valid)
                    np.testing.assert_array_equal(events,lqr_events)
                    rows[-1]['lqr_position_reset_time_s']=float(d['action_time'][lqr_events[0]]) if len(lqr_events) else None
                    rows[-1]['wheel_lqr_reset_difference_s']=(float(d['action_time'][lqr_events[0]]-
                        d['observation_time'][events[0]]) if len(events) else None)
        data=ActionDataset([args.dataset],require_reference=True)
        actor,saved=load_actor(args.old_checkpoint)
        assert saved['dataset']['observation_contract']==wheel_angles.OBSERVATION_CONTRACT
        assert saved['dataset']['observation_contract']!=data.description['observation_contract']
        if aligned:
            try:check_label_reference([m,dict(m,label_reference=LABEL_REFERENCE)],[])
            except ValueError:pass
            else:raise AssertionError('Aligned and historical LQR labels must not mix')
        result=dict(passed=True,optimizer_updates=0,records=len(rows),reanchored=sum(r['reanchor_count'] for r in rows),
            max_observation_error_rad=difference,rows=rows,dataset=data.description,source_audit=source,
            old_checkpoint_sha256=digest(args.old_checkpoint),old_checkpoint_loads_as_v1=True,
            shared_position_reference_aligned=aligned,
            corrupt_reference_rejected=True,source_checker_sha256=digest(__file__),
            scope='Actual teacher20 interface precheck, not a new trained student or full parking acceptance. Shared recovered trigger is separate from internal LQR DONE.')
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='dataset'},indent=2))

    p=argparse.ArgumentParser(description=check_wheel_angle_handover_data.__doc__)
    for name in ('dataset','old-checkpoint','output'):p.add_argument('--'+name,type=Path,required=True)
    check(p.parse_args())


def check_wheel_angle_observations():
    """Check reset-relative wheel-angle slots in the 39D profile; no learning."""
    from dataclasses import replace

    import torch
    from mjlab.managers.event_manager import EventTermCfg
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui import multimode_observations as observations
    from ct_mjlab.envs.chuanliantui.huananhu_observations import HuananhuObservationState
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML
    from ct_mjlab.wheel_angles import OBSERVATION_CONTRACT, WHEEL_ANGLES
    from ct_mjlab.smp.ppo import SmpCommandCfg, reset_pose


    @torch.inference_mode()
    def check(args):
        xml_hash = hashlib.sha256(MODEL_XML.read_bytes()).hexdigest()
        cfg, train = task_registry.get_cfgs('smp', play=True)
        assert not cfg.observations['actor'].terms['proprioception'].params['cfg'].wheel_angle_displacement
        cfg.auto_reset = False
        cfg.rewards = {}
        cfg.terminations = {}
        cfg.commands['standup'] = SmpCommandCfg()
        cfg.events['reset_pose'] = EventTermCfg(func=reset_pose, mode='reset')
        observations.configure_wheel_angle_observations(cfg)
        env, _ = task_registry.make_env('smp', env_cfg=cfg, train_cfg=train,
                                       num_envs=20, device=args.device)
        try:
            raw = env.unwrapped
            raw.reset(seed=42)
            state = observations.get_state(raw)
            assert state.cfg.wheel_angle_displacement and not state.cfg.noise and not state.cfg.delay
            ids = torch.arange(raw.num_envs, device=raw.device)
            adr = state._motor_q_adr[4:6]
            origin = state.wheel_angle_origin.clone()
            increments = torch.tensor([[2., -2.], [-2., 2.], [2., 2.], [0., 0.],
                                       [20*torch.pi, -20*torch.pi]], device=raw.device).repeat(4, 1)
            raw.sim.data.qpos[:, adr] = origin + increments
            raw.sim.forward()
            state.sample_substep()
            actor = state.actor()
            critic = state.critic()
            assert actor.shape == (20, 39) and critic.shape == (20, 82)
            torch.testing.assert_close(actor[:, 14:16], increments, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(critic[:, 14:16], increments, atol=2e-6, rtol=2e-6)
            # 独立调用旧传感器公式；其余37个actor通道和80个critic通道不变。
            saved_cfg = state.cfg
            history = state.delay.history.clone()
            state.cfg = replace(saved_cfg, wheel_angle_displacement=False)
            state.delay.history[:, :, 10:12] = 0.
            old_actor, old_critic = state.actor(), state.critic()
            state.cfg = saved_cfg
            state.delay.history.copy_(history)
            for current, old in ((actor, old_actor), (critic, old_critic)):
                keep = torch.ones(current.shape[-1], dtype=torch.bool, device=raw.device)
                keep[14:16] = False
                torch.testing.assert_close(current[:, keep], old[:, keep], atol=0, rtol=0)
            baseline = HuananhuObservationState.raw_sensors(state)
            assert not baseline[:, 10:12].any()
            torch.testing.assert_close(state.raw_sensors()[:, 16:18], baseline[:, 16:18], atol=0, rtol=0)
            # 观测读取不改物理、PD队列或轮角原点。
            action = raw.action_manager.get_term('pd')
            before = [x.clone() for x in (raw.sim.data.qpos, raw.sim.data.qvel,
                                          action._action_history, state.wheel_angle_origin)]
            torch.testing.assert_close(state.actor(), actor, atol=0, rtol=0)
            for current, old in zip((raw.sim.data.qpos, raw.sim.data.qvel,
                                     action._action_history, state.wheel_angle_origin), before):
                torch.testing.assert_close(current.clone(), old, atol=0, rtol=0)
            raw.sim.data.qpos[:, :2] += 10.
            raw.sim.forward()
            torch.testing.assert_close(state.actor(), actor, atol=0, rtol=0)
            # 两轮分别保留多圈位移，不取平均，也不按2π回绕；沿用位置槽±100限幅。
            raw.sim.data.qpos[:, adr] = origin + 125.
            state.sample_substep()
            assert torch.equal(state.actor()[:, 14:16], torch.full_like(increments, 100.))
            raw.sim.data.qpos[:, adr] = origin - 125.
            state.sample_substep()
            assert torch.equal(state.actor()[:, 14:16], torch.full_like(increments, -100.))
            # 新字段进入原位置组的历史，actor延迟/噪声与critic即时真值分别核对。
            state.cfg = replace(saved_cfg, noise=True, delay=True)
            state.delay.lags[:] = 0
            state.delay.lags[:, 2] = 2
            for tick in range(4):
                raw.sim.data.qpos[:, adr] = origin + tick + 1.
                state.sample_substep()
            state.noise[:] = 0.
            state.noise[:, 10:12] = state.noise.new_tensor([.01, -.02])
            delayed = state.delay.history[(state.delay.head-2) % state.delay.history.shape[0], :, 10:12]
            torch.testing.assert_close(state.actor()[:, 14:16], delayed+state.noise[:, 10:12], atol=0, rtol=0)
            torch.testing.assert_close(state.critic()[:, 14:16], torch.full_like(increments, 4.), atol=2e-6, rtol=2e-6)
            state.cfg = saved_cfg
            state.delay.lags[:] = 0
            state.sample_substep()
            keep_origin = state.wheel_angle_origin[1:].clone()
            keep_actor = state.actor()[1:].clone()
            keep_history = state.delay.history[:, 1:].clone()
            observations.reset_observations(raw, ids[:1], cfg=saved_cfg)
            assert not state.actor()[0, 14:16].any()
            assert not state.delay.history[:, 0, 10:12].any()
            torch.testing.assert_close(state.wheel_angle_origin[1:], keep_origin, atol=0, rtol=0)
            torch.testing.assert_close(state.actor()[1:], keep_actor, atol=0, rtol=0)
            torch.testing.assert_close(state.delay.history[:, 1:], keep_history, atol=0, rtol=0)
            # 真实20环境子步：每拍核对角差和轮速，无第40维或LQR速度旁路。
            raw.reset(seed=43)
            obs = raw.observation_manager.compute(update_history=True)
            assert obs['actor'].shape == (20, 39) and obs['critic'].shape == (20, 82)
            assert not obs['actor'][:, 14:16].any()
            for tick in range(50):
                expected = (state.wheel_angles()-state.wheel_angle_origin).clamp(-100., 100.)
                torch.testing.assert_close(obs['actor'][:, 14:16], expected, atol=0, rtol=0)
                torch.testing.assert_close(obs['critic'][:, 14:16], expected, atol=0, rtol=0)
                sensors = state.raw_sensors()
                torch.testing.assert_close(obs['actor'][:, 20:22], sensors[:, 16:18].clamp(-200., 200.)*.1, atol=0, rtol=0)
                assert obs['actor'].shape == (20, 39) and obs['critic'].shape == (20, 82)
                assert not hasattr(raw, '_bc_reference_observer')
                obs, _, _, _ = env.step(torch.zeros(20, 6, device=raw.device))
                assert all(torch.isfinite(value).all() for value in obs.values())
                if tick < 19:
                    assert not raw.sim.data.qfrc_actuator[:, action._motor_v_adr].any()
            assert hashlib.sha256(MODEL_XML.read_bytes()).hexdigest() == xml_hash
            report = dict(passed=True, optimizer_updates=0, num_envs=20, duration_s=.5,
                observation_contract=OBSERVATION_CONTRACT, wheel_angles=WHEEL_ANGLES,
                actor_dim=39, critic_dim=82, forward_velocity_channel_removed=True,
                no_LQR_reference_observer_created=True, old_default_wheel_slots_still_zero=True,
                native_axes_forward_reverse_turn_multiturn=True, clipping_checked=True,
                other_actor37_and_critic80_unchanged=True, wheel_velocity_unchanged=True,
                position_group_delay_and_noise_checked=True, critic_uses_current_angles=True,
                repeated_reads_do_not_write_physics_or_pd_fifo=True,
                world_translation_invariant=True, partial_reset_and_delay_history_isolated=True,
                full_reset_zero=True, startup_actual_force_zero=True, xml_sha256=xml_hash,
                scope='Observation arithmetic and finite simulation only; no trained behavior, PPO integration or hardware acceptance')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report, indent=2))
        finally:
            env.close()

    parser = argparse.ArgumentParser(description=check_wheel_angle_observations.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    check(parser.parse_args())


def check_wheel_lqr_reference():
    """Check shared wheel/LQR position resets and unchanged default controller; no training."""
    import argparse,importlib.util,json,math
    import numpy as np
    import torch
    from ct_mjlab.teacher.controller import LqrVmcController
    from scripts.agent.imitation.check_lqr_vmc import hip_angles


    @torch.inference_mode()
    def check(args):
        spec=importlib.util.spec_from_file_location('ct_mjlab.teacher._before_position_alignment',args.before)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        count=20;device='cpu';q=torch.tensor(hip_angles(.30,0.)).repeat(count,2,1)
        dq=torch.zeros_like(q);zero=torch.zeros(count);torque=torch.zeros_like(q)
        command=torch.tensor([0.,0.,.30]).repeat(count,1)
        common=dict(velocity_integral=True,dt=.01)
        original=module.LqrVmcController(count,device,**common);current=LqrVmcController(count,device,**common)
        for c in (original,current):c.reset(slice(None),standing=True)
        maximum=0.
        for tick in range(300):
            wheel=torch.full((count,2),.6+.3*math.sin(tick*.03));pitch=torch.full((count,),.01*math.sin(tick*.02))
            inputs=(q,dq,wheel,pitch,zero,zero,zero,zero,torch.ones(count),zero,zero,torque,command)
            a=original.step(*inputs);b=current.step(*inputs)
            maximum=max(maximum,float((a-b).abs().max()));torch.testing.assert_close(a,b,atol=0,rtol=0)
            torch.testing.assert_close(original.pos,current.pos,atol=0,rtol=0)
        shared=LqrVmcController(count,device,**common);shared.reset(slice(None),standing=True)
        latched=torch.zeros(count,dtype=torch.bool);first=latched.clone();total=torch.zeros(count,dtype=torch.long)
        for tick in range(40):
            if tick==10:latched[::2]=True
            if tick==20:latched[1::2]=True
            inputs=(q,dq,torch.ones(count,2),zero,zero,zero,zero,zero,torch.ones(count),zero,zero,torque,command)
            shared.step(*inputs,position_reference=latched)
            expected=latched & ~first
            torch.testing.assert_close(shared.position_reference_event,expected,atol=0,rtol=0)
            assert not shared.x[~latched,0].any()
            assert not shared.x[expected,0].any() and not shared.contributions[expected,:,0].any()
            total+=shared.position_reference_event.long();first=latched.clone()
        assert (total==1).all()
        # 只复位一个环境，其他环境的共享原点与积分历史不能跟着清空。
        saved=shared.pos[1:].clone();shared.reset(torch.tensor([0]),standing=True)
        assert not shared.position_reference_latched[0]
        torch.testing.assert_close(shared.pos[1:],saved,atol=0,rtol=0)
        shared.step(*inputs,position_reference=latched)
        assert shared.position_reference_event[0] and not shared.position_reference_event[1:].any()
        result=dict(passed=True,optimizer_updates=0,num_envs=count,default_samples=6000,
            max_default_torque_difference=maximum,default_position_trajectory_identical=True,
            before_anchor_position_feedback_zero=True,shared_first_event_zero_in_actual_feedback=True,
            each_environment_event_once=True,partial_reset_isolated=True,
            scope='Frozen-before Python default and direct shared-reference equations. Actual teacher records checked separately.')
        args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

    p=argparse.ArgumentParser(description=check_wheel_lqr_reference.__doc__);p.add_argument('--before',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);check(p.parse_args())


def diagnose_bc_wheel_input():
    """Zero-update diagnostic: retain a legacy actor and append a zero input column."""
    import copy
    import shutil
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset, BRAKING_SAMPLING, LEGACY_SAMPLING, expand_actor, load_actor
    from scripts.agent.imitation import eval_bc
    from scripts.agent.imitation import assess_bc_closed_loop


    from scripts.agent.shared.files import sha256 as digest


    def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


    @torch.inference_mode()
    def diagnose(args):
        torch.set_num_threads(1)
        args.output.mkdir(parents=True,exist_ok=False)
        old,saved=load_actor(args.checkpoint,args.device)
        assert old.mlp[0].in_features==39
        sampling=BRAKING_SAMPLING if args.corrections else LEGACY_SAMPLING
        data=ActionDataset([args.dataset],args.corrections,action_sampling=sampling,require_reference=True)
        assert data.observation_dim in (40,41)
        actor=expand_actor(old,data.observation_dim,args.device)
        before=copy.deepcopy(saved['actor_state_dict']);state=actor.state_dict();padded=[]
        for name,value in before.items():
            if value.shape==state[name].shape:
                state[name].copy_(value)
            else:
                assert value.shape==(256,39) and state[name].shape==(256,data.observation_dim)
                state[name].zero_();state[name][:,:39].copy_(value);padded.append(name)
        assert len(padded)==1
        actor.load_state_dict(state,strict=True)
        generator=torch.Generator().manual_seed(714)
        inputs,target=data.sample('validation',2048,generator)
        inputs=inputs.to(args.device);target=target.to(args.device)
        expected=old.mlp(inputs[:,:39].contiguous());actual=actor.mlp(inputs)
        difference=float((expected-actual).abs().max())
        torch.testing.assert_close(expected,actual,atol=2e-5,rtol=2e-5)
        changed=inputs.clone();changed[:,39:]=torch.linspace(-100,100,len(changed),device=args.device)[:,None]
        torch.testing.assert_close(actual,actor.mlp(changed),atol=0,rtol=0)
        original_sha=digest(args.checkpoint)
        # 仅诊断时用新清单选择同一批姿态，不改旧模型训练来源或保存新PT。
        runtime=copy.deepcopy(saved);runtime['dataset']=data.description
        source=dict(checkpoint_sha256=original_sha,original_training_dataset_fingerprint=saved['dataset']['fingerprint'],
            runtime_pose_dataset_fingerprint=data.description['fingerprint'],optimizer_updates=0,
            transform=f'Copy every learned parameter; append {data.observation_dim-39} zero first-layer columns; extra features ignored',
            padded_parameter=padded[0],max_offline_action_difference=difference,
            arbitrary_wheel_travel_minus100_to100_has_no_action_effect=True,
            checkpoint_written=False,diagnostic_only=True,scope='No claim that training on wheel travel improves or degrades control')
        write(args.output/'protocol.json',source)
        env_args=SimpleNamespace(dataset=args.dataset,corrections=args.corrections,checkpoint=args.checkpoint,
            device=args.device,split='validation',collect_corrections=False,full_precision=False,output=args.output/'evaluation')
        with patch.object(eval_bc,'load_actor',return_value=(actor,runtime)):
            eval_bc.run(env_args)
        result_path=args.output/'evaluation/result.json';result=json.loads(result_path.read_text())
        result.update(diagnostic_only=True,actor_transform=source['transform'],
            original_training_dataset_fingerprint=saved['dataset']['fingerprint'],
            dataset_fingerprint_scope='Runtime pose/observation manifest, not historical actor training data')
        write(result_path,result)
        assess_args=SimpleNamespace(run=args.output/'evaluation',previous=args.previous,checkpoint=args.checkpoint,
            dataset=args.dataset,expected_updates=saved['total_actor_updates'],output=args.output/'comparison.json')
        with patch.object(assess_bc_closed_loop,'load_actor',return_value=(actor,runtime)):
            assess_bc_closed_loop.assess(assess_args)
        for name,value in before.items():
            current=actor.state_dict()[name]
            if name==padded[0]:
                torch.testing.assert_close(current[:,:39],value,atol=0,rtol=0)
                assert not current[:,39:].any()
            else:
                torch.testing.assert_close(current,value,atol=0,rtol=0)
        assert digest(args.checkpoint)==original_sha
        with np.load(args.output/'evaluation/trace.npz') as d:
            wheel=d['observation'][:,:,39][d['alive']]
            wheel_range=[float(wheel.min()),float(wheel.max())]
        root=Path(__file__).resolve().parents[3]
        sources={}
        paths=list((root/'mjlab_training/src/ct_mjlab').rglob('*.py'))+[Path(__file__),
            root/'scripts/agent/imitation/eval_bc.py',root/'scripts/agent/imitation/assess_bc_closed_loop.py']
        for path in paths:
            name=path.relative_to(root);destination=args.output/'snapshot'/name
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination);sources[str(name)]=digest(path)
        outcome=dict(completed=True,optimizer_updates=0,source=source,wheel_observation_range_m=wheel_range,
            original_learned_parameters_preserved=True,new_checkpoint_written=False,
            strict_rise=result['strict_rise'],final_balance=result['final_balance'],qualified=result['qualified'],
            num_envs=result['num_envs'],source_sha256=sources,
            trace_sha256=digest(args.output/'evaluation/trace.npz'),
            interpretation='Tests observation plumbing with existing skill retained, not the effect of learning a displacement feature')
        write(args.output/'check.json',outcome)
        print(json.dumps({k:v for k,v in outcome.items() if k!='source_sha256'},indent=2))

    p=argparse.ArgumentParser(description=diagnose_bc_wheel_input.__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--corrections',type=Path,action='append',default=[])
    p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');diagnose(p.parse_args())


def diagnose_wheel_angle_bc():
    """Zero-update diagnosis of teacher fitting versus independent student state coverage."""
    import argparse,json,hashlib
    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,load_actor


    from scripts.agent.shared.files import sha256 as digest


    @torch.inference_mode()
    def diagnose(args):
        torch.set_num_threads(1)
        data=ActionDataset([args.dataset],require_reference=True)
        actor,saved=load_actor(args.checkpoint,args.device)
        assert saved['dataset']['fingerprint']==data.description['fingerprint']
        assert saved['dataset'].get('wheel_angles')
        before={k:v.clone() for k,v in actor.state_dict().items()}
        scale=saved['target_scale'].to(args.device)
        fits={}
        for split in ('train','validation'):
            fits[split]={}
            for name,pool in data.classes[split].items():
                x,y=(a[pool].to(args.device) for a in data.frames[split])
                prediction=torch.cat([actor.mlp(chunk) for chunk in x.split(4096)])
                error=prediction-y
                altered=x.clone();altered[:,14:16]=0.
                ablated=torch.cat([actor.mlp(chunk) for chunk in altered.split(4096)])
                fits[split][name]=dict(frames=len(x),scaled_mse=float((error/scale).square().mean()),
                    action_mae=error.abs().mean(0).tolist(),action_rmse=error.square().mean(0).sqrt().tolist(),
                    wheel_slots_zeroed_scaled_mse=float(((ablated-y)/scale).square().mean()))
        train=data.frames['train'][0].to(args.device)
        # 固定每十帧取一个训练状态；距离仅衡量覆盖，不视为这些状态上的教师动作。
        std=train.std(0,correction=0).clamp_min(.05)
        variable=(train.std(0,correction=0)>.001).nonzero().flatten()
        bank=train[::10,variable]/std[variable]
        def coverage(x):
            x=x[::max(1,len(x)//4096)][:4096].to(args.device)
            query=x[:,variable]/std[variable]
            distance=torch.cat([torch.cdist(chunk,bank).amin(-1) for chunk in query.split(128)])/len(variable)**.5
            return dict(sampled_frames=len(x),nearest_standardized_rms_quantiles=torch.quantile(distance,torch.tensor([.5,.9,.99],device=args.device)).tolist(),
                outside_training_range_fraction=((x<train.amin(0)-.001)|(x>train.amax(0)+.001)).float().mean(0).tolist(),
                wheel_angle_range_rad=torch.stack((x[:,14:16].amin(0),x[:,14:16].amax(0))).tolist())
        state_coverage={'teacher_validation_rise':coverage(data.frames['validation'][0][data.classes['validation']['rise']])}
        summaries={}
        for name,run in (('training_initial_states',args.train_run),('heldout_initial_states',args.heldout_run)):
            report=json.loads((run/'result.json').read_text())
            assert report['checkpoint_sha256']==digest(args.checkpoint)
            assert report['trace_sha256']==digest(run/'trace.npz')
            with np.load(run/'trace.npz') as d:
                time=d['time']-.01;alive=d['alive']
                bins={}
                for start,end in ((.2,.5),(.5,1.),(1.,2.),(2.,5.)):
                    mask=alive&((time>=start)&(time<end))[:,None]
                    if mask.any():bins[f'{start}-{end}s']=coverage(torch.from_numpy(d['observation'][mask].copy()))
                lengths=alive.sum(0)*.01
            state_coverage[name]=bins
            summaries[name]=dict(num_envs=report['num_envs'],strict_rise=report['strict_rise'],
                final_balance=report['final_balance'],qualified=report['qualified'],
                full_20s=sum(r['full_20s'] for r in report['rows']),duration_range_s=[float(lengths.min()),float(lengths.max())])
        for k,v in before.items():torch.testing.assert_close(v,actor.state_dict()[k],atol=0,rtol=0)
        result=dict(completed=True,optimizer_updates=0,checkpoint_sha256=digest(args.checkpoint),
            dataset_fingerprint=data.description['fingerprint'],fit=fits,independent_control=summaries,
            state_coverage=state_coverage,distance_training_bank_frames=len(bank),variable_observation_indices=variable.tolist(),
            no_weights_changed=True,checker_sha256=digest(Path(__file__)),
            scope='Offline prediction and descriptive state coverage; zeroed wheel inputs are an offline sensitivity check, not a trained ablation or causal proof')
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(fit=fits,independent_control=summaries,optimizer_updates=0),indent=2))

    p=argparse.ArgumentParser(description=diagnose_wheel_angle_bc.__doc__)
    for name in ('dataset','checkpoint','train-run','heldout-run','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');diagnose(p.parse_args())


def eval_wheel39_ppo_init():
    """Original40 nominal replay through the real PPO actor initialized from wheel39 BC; no updates."""
    import argparse,json
    from unittest.mock import patch
    import numpy as np
    import torch
    from scripts.agent.imitation import eval_bc
    from ct_mjlab.bc import load_actor
    from ct_mjlab.smp.ppo import configure_smp,WHEEL_PROFILE,checkpoint_smp_weight,checkpoint_bc_finetune
    from ct_mjlab.wheel_angles import HANDOVER_OBSERVATION_CONTRACT
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    @torch.inference_mode()
    def run(args):
        torch.set_num_threads(1)
        actor,saved=load_actor(args.checkpoint,args.device)
        ppo_path=getattr(args,'ppo_checkpoint',None)
        weight=checkpoint_smp_weight(ppo_path)
        original=eval_bc.task_registry.make_env;holder={};contributions=[]
        class Actor:
            @property
            def mlp(self):return holder['runner'].alg._raw_actor.mlp
            def state_dict(self):return holder['runner'].alg._raw_actor.state_dict()
        def make_env(*pos,**kw):
            # BC验收原本不算奖励；此处恢复任务项，再加入SMP，核对完整PPO奖励。
            kw['env_cfg'].rewards=eval_bc.task_registry.get_cfgs('smp',play=True)[0].rewards
            configure_smp(kw['env_cfg'],kw['train_cfg'],args.prior,play=True,policy_contract=HANDOVER_OBSERVATION_CONTRACT,
                          reward_weight=weight,bc_finetune=checkpoint_bc_finetune(ppo_path))
            env,cfg=original(*pos,**kw)
            runner,_=eval_bc.task_registry.make_alg_runner(env,'smp',train_cfg=kw['train_cfg'],device=args.device)
            if ppo_path is None:
                runner.initialize_from_bc(args.checkpoint)
                for key,value in actor.state_dict().items():torch.testing.assert_close(runner.alg._raw_actor.state_dict()[key],value,atol=0,rtol=0)
            else:
                runner.load(str(ppo_path),load_cfg={'actor':True},map_location=args.device)
                assert runner.bc_init['sha256']==digest(args.checkpoint)
            holder['runner']=runner
            assert not runner.alg.optimizer.state
            step=env.step
            holder['reward_names']=env.unwrapped.reward_manager.active_terms
            assert 'smp_motion' in holder['reward_names'] and len(holder['reward_names'])>1
            def measured_step(actions):
                result=step(actions)
                values=env.unwrapped.reward_manager._step_reward*env.unwrapped.step_dt
                torch.testing.assert_close(values.sum(-1),result[1],atol=2e-6,rtol=2e-5)
                contributions.append(values.cpu().numpy().copy())
                return result
            env.step=measured_step
            return env,cfg
        args.split='validation';args.collect_corrections=False;args.full_precision=False
        with patch.object(eval_bc,'load_actor',return_value=(Actor(),saved)), \
                patch.object(eval_bc.task_registry,'make_env',side_effect=make_env), \
                patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Training forbidden')):
            eval_bc.run(args)
        assert not holder['runner'].alg.optimizer.state
        path=args.output/'result.json';report=json.loads(path.read_text())
        report.update(diagnostic_only=True,ppo_profile=holder['runner'].experiment_profile,
            policy_source='Actual PPO actor initialized from BC; zero PPO optimizer updates',
            ppo_actor_weights_identical_to_bc=True,prior_sha256=digest(args.prior),
            entry_script_sha256=digest(__file__),
            scope='40 original heldout initial states and four2/4ms delays, nominal20s actual PPO actor/PD; no policy learning, randomization, hardware or parking improvement claim.')
        if ppo_path is not None:
            checkpoint=torch.load(ppo_path,map_location='cpu',weights_only=False)
            report.update(diagnostic_only=False,ppo_iterations=checkpoint['iter']+1,smp_reward_weight=weight,
                checkpoint_sha256=digest(ppo_path),bc_checkpoint_sha256=digest(args.checkpoint),
                ppo_actor_weights_identical_to_bc=False,policy_source='Trained PPO actor, evaluation optimizer updates0',
                scope='40 original heldout poses, nominal20s trained PPO actor, 2/4ms delays; no evaluation updates or hardware claim.')
        path.write_text(json.dumps(report,indent=2)+'\n')
        values=np.asarray(contributions);names=holder['reward_names'];index=names.index('smp_motion')
        np.savez_compressed(args.output/'rewards.npz',contributions=values,names=np.asarray(names))
        with np.load(args.output/'trace.npz') as trace:alive=trace['alive']
        shares={}
        for name,segment in (('startup_hold',slice(0,20)),('rise',slice(20,200)),('late5s',slice(1500,2000))):
            # 只统计原始回合，失败后的复位轨迹不能计入奖励占比。
            part=values[segment][alive[segment]];smp=part[:,index];task=np.delete(part,index,axis=-1)
            positive=task.clip(min=0).sum();penalty=-task.clip(max=0).sum()
            positive_total=float(smp.sum()+positive);absolute_total=positive_total+float(penalty)
            shares[name]=dict(valid_first_episode_steps=len(part),
                smp_mean_step=float(smp.mean()) if len(part) else None,
                task_mean_step=float(task.sum(-1).mean()) if len(part) else None,
                smp_share_of_positive=float(smp.sum()/positive_total) if positive_total else None,
                smp_share_of_absolute=float(smp.sum()/absolute_total) if absolute_total else None,
                contributions={key:float(part[:,i].sum()) for i,key in enumerate(names)})
        (args.output/'reward-shares.json').write_text(json.dumps(dict(optimizer_updates=0,
            scope='Frozen PPO mean actions, nominal40; evaluation only, reward weights unchanged',
            rewards_sha256=digest(args.output/'rewards.npz'),segments=shares),indent=2)+'\n')

    p=argparse.ArgumentParser(description=eval_wheel39_ppo_init.__doc__)
    for name in ('dataset','checkpoint','prior','pose-dataset','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--corrections',type=Path,action='append',default=[]);p.add_argument('--device',default='cuda:0')
    p.add_argument('--ppo-checkpoint',type=Path,help='Evaluate trained PPO; --checkpoint remains its BC source for pose/schema validation')
    run(p.parse_args())
