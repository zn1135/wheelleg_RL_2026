"""imitation / dataset checks. Run with python -m scripts.agent imitation <action>."""
from pathlib import Path


def check_bc_corrections():
    """Audit teacher queries on student trajectories and exclude heldout/truncated labels."""
    import argparse,json
    import mujoco
    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,load_actor
    from ct_mjlab.envs.chuanliantui.model import MODEL_XML,ACTUATED_JOINTS
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    @torch.inference_mode()
    def main():
     p=argparse.ArgumentParser(description=check_bc_corrections.__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--corrections',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
     torch.set_num_threads(1);base=ActionDataset([a.dataset]);mixed=ActionDataset([a.dataset],[a.corrections])
     from mjlab.utils.torch import configure_torch_backends
     configure_torch_backends()
     actor,_=load_actor(a.checkpoint,'cuda:0')
     r=json.loads((a.corrections/'result.json').read_text());assert r['teacher_queries_only'] and r['optimizer_updates']==0
     assert r['checkpoint_sha256']==digest(a.checkpoint)
     model=mujoco.MjModel.from_xml_path(str(MODEL_XML));ref=model.qpos0[[model.joint(n).qposadr[0] for n in ACTUATED_JOINTS]]
     with np.load(base.motion.episodes[0]['path']) as d:nominal=d['nominal_motor_positions'].copy()
     with np.load(a.corrections/'trace.npz') as d:
      valid=d['label_valid']&d['alive'];obs=torch.from_numpy(d['observation'][valid].copy());actions=torch.from_numpy(d['action'][valid].copy());labels=d['label'][valid].copy()
      # 与实际运行使用同一GPU精度及完整环境批次；CPU IEEE与GPU TF32不能作逐位对照。
      ticks=torch.linspace(0,len(d['observation'])-1,16).round().long().numpy()
      prediction=torch.stack([actor.mlp(torch.from_numpy(d['observation'][tick].copy()).cuda()).cpu() for tick in ticks])
      actual=torch.from_numpy(d['action'][ticks].copy())
      torch.testing.assert_close(prediction,actual,atol=2e-6,rtol=2e-6)
      max_action_difference=float((prediction-actual).abs().max())
      legs=[0,1,3,4];clipped=(abs(nominal[legs]+.5*labels[:,legs]-ref[legs])>3.14).any(-1)|(abs(labels[:,[2,5]])>15).any(-1)
      assert not clipped.any(),'Unrepresentable teacher labels must be filtered explicitly'
      errors=abs(actions.numpy()-labels).mean(0)
     assert torch.equal(base.frames['validation'][0],mixed.frames['validation'][0]) and torch.equal(base.frames['validation'][1],mixed.frames['validation'][1])
     result=dict(passed=True,optimizer_updates=0,valid_correction_frames=len(obs),training_pose_groups=len({e['group_id'] for e in base.motion.splits['train']}),
      heldout_poses_not_queried_for_training=True,heldout_frames_unchanged=True,actual_actions_match_independent_actor=True,
      clipped_valid_targets=0,max_recomputed_actual_action_difference=max_action_difference,
      teacher_query_action_mae=errors.tolist(),
      original_fingerprint=base.description['fingerprint'],augmented_fingerprint=mixed.description['fingerprint'],
      added_training_frames=len(mixed.frames['train'][0])-len(base.frames['train'][0]),
      source_trace_sha256=r['trace_sha256'],scope='Finite teacher labels on actual student trajectories, immutable heldout data and target limits; corrected policy not trained.')
     a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

    main()


def check_bc_init():
    """Check real BC actor initialization into fresh SMP PPO; no parameter updates."""
    import argparse,json,tempfile
    import torch
    from ct_mjlab.bc import load_actor
    from ct_mjlab.envs import task_registry
    from ct_mjlab.smp.ppo import configure_smp

    p=argparse.ArgumentParser(description=check_bc_init.__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    cfg,train=task_registry.get_cfgs('smp',play=True);cfg.seed=42;configure_smp(cfg,train,args.prior,play=True)
    env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=2,device='cuda:0')
    try:
     runner,_=task_registry.make_alg_runner(env,'smp',train_cfg=train,device='cuda:0')
     critic={k:v.clone() for k,v in runner.alg._raw_critic.state_dict().items()}
     runner.initialize_from_bc(args.checkpoint)
     actor,saved=load_actor(args.checkpoint,'cuda:0');obs=env.get_observations()
     torch.testing.assert_close(actor(obs),runner.alg._raw_actor(obs),atol=0,rtol=0)
     for k,v in critic.items():torch.testing.assert_close(runner.alg._raw_critic.state_dict()[k],v,atol=0,rtol=0)
     assert not runner.alg.optimizer.state
     torch.testing.assert_close(runner.alg._raw_actor.distribution.std_param,torch.full((6,),.05,device='cuda:0'))
     with tempfile.TemporaryDirectory() as d:
      path=Path(d)/'untrained_roundtrip.pt';runner.save(str(path));before=dict(runner.bc_init)
      runner.load(str(path));assert runner.bc_init==before
     r=dict(passed=True,optimizer_updates=0,bc_updates=saved['iteration'],actor_outputs_identical=True,critic_unchanged=True,ppo_optimizer_empty=True,bc_init_metadata_roundtrip=True,bc_init=runner.bc_init)
     args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
    finally:env.close()


def check_bc_preservation():
    """Check migration, train-only retained skills and the actual preserved sampler."""
    import argparse,copy,hashlib,json
    from types import SimpleNamespace
    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,load_actor,LEGACY_SAMPLING,PRESERVE_SAMPLING,PRESERVE_WEIGHTS
    from ct_mjlab.bc_preservation import PreservationDataset,migrate_wheel_actor
    from ct_mjlab.scripts.train_bc import train
    from scripts.agent.imitation.prepare_bc_wheel_dataset import audit_sources,digest,write


    def check(args):
        torch.set_num_threads(1)
        from mjlab.utils.torch import configure_torch_backends
        configure_torch_backends(allow_tf32=False)
        base=ActionDataset([args.dataset],require_reference=True)
        data=ActionDataset([args.dataset],[args.braking],action_sampling=PRESERVE_SAMPLING,require_reference=True)
        report=json.loads((args.braking/'result.json').read_text());audit=audit_sources(args.braking,report)
        assert not report['teacher_queries_only'] and report['legacy_zero_wheel'] and not report['heldout_used']
        assert report['checkpoint_sha256']==digest(args.init) and report['trace_sha256']==digest(args.braking/'trace.npz')
        assert {r['group_id'] for r in report['rows']}==set(base.description['group_split']['train'])
        actor,saved=load_actor(args.init,'cuda:0');before={k:v.clone() for k,v in actor.state_dict().items()}
        actor=migrate_wheel_actor(actor,saved,data.description)
        reference,_=load_actor(args.init,'cuda:0')
        with torch.no_grad():
            x,_=base.sample('validation',2048,torch.Generator().manual_seed(714));x=x.cuda();old_x=x.clone();old_x[:,14:16]=0.
            difference=float(abs(actor.mlp(x)-reference.mlp(old_x)).max());assert difference<=2e-6
        for name,value in before.items():
            expected=value.clone()
            if name=='mlp.0.weight':expected[:,14:16]=0
            torch.testing.assert_close(actor.state_dict()[name],expected,atol=0,rtol=0)
        for source,augmented in zip(base.frames['validation'],data.frames['validation']):torch.testing.assert_close(source,augmented,atol=0,rtol=0)
        for source,augmented in zip(base.sample('validation',2048,torch.Generator().manual_seed(714)),
                data.sample('validation',2048,torch.Generator().manual_seed(714))):torch.testing.assert_close(source,augmented,atol=0,rtol=0)
        preservation=PreservationDataset(args.preservation,data.description,digest(args.init))
        generator=torch.Generator().manual_seed(901)
        rise,feedback=preservation.loss(actor,generator,'cuda:0')
        assert rise.item()<1e-7 and feedback.item()<1e-7
        weak,_=load_actor(args.weak,'cuda:0')
        weak_rise,weak_feedback=preservation.loss(weak,torch.Generator().manual_seed(901),'cuda:0')
        assert weak_feedback.item()>feedback.item()+.01
        shifted=copy.deepcopy(actor)
        with torch.no_grad():
            [m for m in shifted.mlp.modules() if isinstance(m,torch.nn.Linear)][-1].bias.add_(.1)
        shifted_rise,shifted_feedback=preservation.loss(shifted,torch.Generator().manual_seed(901),'cuda:0')
        assert abs(shifted_feedback.item()-feedback.item())<1e-7 and shifted_rise.item()>rise.item()+1e-6
        obs,target=data.sample('train',1024,torch.Generator().manual_seed(42))
        loss=((actor.mlp(obs.cuda())-target.cuda())/data.frames['train'][1].std(0,correction=0).clamp_min(.1).cuda()).square().mean()+rise+feedback
        loss.backward();assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())
        assert actor.mlp[0].weight.grad[:,14:16].abs().sum()>0
        # 旧接口仍不能在没有显式迁移参数时静默进入新轮角训练。
        try:
            train(SimpleNamespace(iterations=1,batch_size=2,save_every=1,seed=42,device='cpu',dataset=[args.dataset],
                corrections=[],action_sampling=LEGACY_SAMPLING,init=args.init,expand_observations=False,
                output=args.output.parent/'forbidden-implicit-migration',lr=.0001))
        except ValueError as error:
            assert 'observation contracts differ' in str(error);rejection=str(error)
        else:raise AssertionError('Implicit legacy migration must remain rejected')
        assert not (args.output.parent/'forbidden-implicit-migration').exists()
        # 从采样返回值反查实际类别，排除专家采样误混入原教师起立动作。
        lookup={}
        for name in PRESERVE_WEIGHTS:
            for row in torch.cat(tuple(x[data.classes['train'][name]] for x in data.frames['train']),dim=-1).numpy():
                lookup.setdefault(hashlib.sha256(row.tobytes()).digest(),set()).add(name)
        x,y=data.sample('train',8192,torch.Generator().manual_seed(803));counts={name:0 for name in PRESERVE_WEIGHTS};ambiguous=0
        for row in torch.cat((x,y),-1).numpy():
            names=lookup[hashlib.sha256(row.tobytes()).digest()]
            if len(names)==1:counts[next(iter(names))]+=1
            else:ambiguous+=1
        assert ambiguous==0 and all(abs(counts[k]/8192-PRESERVE_WEIGHTS[k])<.025 for k in counts)
        assert digest(args.init)==report['checkpoint_sha256']
        result=dict(passed=True,optimizer_updates=0,checkpoint_sha256=digest(args.init),
            migration_action_difference=difference,other_parameters_preserved=True,
            heldout_tensors_and_fixed_sample_unchanged=True,heldout_used_for_preservation=False,
            initial_preserve_rise_loss=rise.item(),initial_preserve_feedback_loss=feedback.item(),
            weak_model_feedback_loss=weak_feedback.item(),constant_action_offset_feedback_loss=shifted_feedback.item(),
            constant_action_offset_rise_loss=shifted_rise.item(),finite_combined_loss_and_gradients=True,
            new_wheel_input_columns_have_gradient=True,implicit_migration_rejected=rejection,
            empirical_expert_sampling={name:counts[name]/8192 for name in counts},
            teacher_rise_excluded_from_expert_sampler=True,dataset=data.description,preservation=preservation.description,
            braking_source_audit=audit,checker_sha256=digest(Path(__file__)),
            scope='Migration, train/heldout isolation, loss behavior, source integrity, actual sampling and backward only; no optimizer step or behavior claim')
        write(args.output,result);print(json.dumps({k:v for k,v in result.items() if k not in ('dataset','preservation')},indent=2))

    p=argparse.ArgumentParser(description=check_bc_preservation.__doc__)
    for name in ('dataset','braking','preservation','init','weak','output'):p.add_argument('--'+name,type=Path,required=True)
    check(p.parse_args())


def check_bc_query_sync():
    """Check real QueryAction boundary masks and partial reset without physics or learning."""
    import argparse,json
    import numpy as np
    import torch
    from mjlab.managers.event_manager import EventTermCfg
    from ct_mjlab.envs import task_registry
    from ct_mjlab.smp.ppo import SmpCommandCfg,reset_pose
    from scripts.agent.imitation.eval_bc import QueryCfg
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    @torch.inference_mode()
    def check(args):
        cfg,train=task_registry.get_cfgs('smp',play=True)
        cfg.commands['standup']=SmpCommandCfg();cfg.events['reset_pose']=EventTermCfg(func=reset_pose,mode='reset')
        cfg.actions['pd']=QueryCfg(**{k:v for k,v in vars(cfg.actions['pd']).items() if k!='class_type'})
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=4,device='cuda:0')
        try:
            raw=env.unwrapped;raw.reset(seed=42);action=raw.action_manager.get_term('pd')
            with np.load(args.run/'trace.npz') as d:
                q=torch.from_numpy(d['qpos'][999,:4].copy()).to(raw.device)
                v=torch.from_numpy(d['qvel'][999,:4].copy()).to(raw.device)
            q[:,:2]=raw.scene.env_origins[:,:2]
            raw.sim.data.qpos.copy_(q);raw.sim.data.qvel.copy_(v);raw.sim.forward();action.reset()
            raw.episode_length_buf[:]=1000;raw.command_manager.get_term('standup').ground_start[:]=True
            # 人工设置499/500子步边界，仅检查采集控制逻辑；真实承重由主采集验收。
            hold=torch.tensor([499,500,700,0],device=raw.device)
            raw._source_probe=dict(live=torch.ones(4,dtype=torch.bool,device=raw.device),hold=hold)
            action.teacher._control_ticks[:]=10000
            c=action.teacher.controller;c.standup.phase[:]=4;c.standup.fault[:]=3
            inputs=torch.zeros(4,6,device=raw.device);inputs[:,2]=.1
            history=action._action_history.clone();head=action._history_head
            q0=raw.sim.data.qpos.clone();v0=raw.sim.data.qvel.clone()
            action.process_actions(inputs)
            expected=torch.tensor([False,True,True,False],device=raw.device)
            assert torch.equal(action.balance_synchronized,expected)
            assert (c.standup.phase[expected]==3).all() and (c.standup.fault[expected]==0).all()
            assert (c.standup.phase[~expected]==4).all()
            assert torch.equal(action.raw_action,inputs) and torch.equal(history,action._action_history) and head==action._history_head
            torch.testing.assert_close(raw.sim.data.qpos.clone(),q0,atol=0,rtol=0)
            torch.testing.assert_close(raw.sim.data.qvel.clone(),v0,atol=0,rtol=0)
            c.pos[2]=.2
            action.process_actions(inputs)
            assert abs(float(c.pos[2]))>.1,'Do not repeatedly relock the parking reference'
            # 局部复位只清该环境的同步历史；下一回合重新满足门槛后才同步。
            action.reset(torch.tensor([1],device=raw.device));raw.episode_length_buf[1]=0;hold[1]=0
            action.process_actions(inputs)
            assert not action.balance_synchronized[1] and action.balance_synchronized[2]
            raw.episode_length_buf[1]=1000;hold[1]=500;action.teacher._control_ticks[1]=10000
            c.standup.phase[1]=4;c.standup.fault[1]=3
            action.process_actions(inputs)
            assert action.balance_synchronized[1] and c.standup.phase[1]==3 and c.standup.fault[1]==0
            result=dict(passed=True,optimizer_updates=0,threshold_499_not_synced_500_synced=True,
                failed_teacher_enters_done_on_ready_mask=True,no_repeated_reference_relock=True,
                partial_reset_isolated=True,student_action_fifo_and_physics_unchanged_by_query=True,
                checker_sha256=digest(__file__),query_source_sha256=digest(Path(__file__).with_name('eval_bc.py')),
                scope='Real action/controller on recorded training states with synthetic support counters; no integrated behavior claim.')
            args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
        finally:env.close()

    p=argparse.ArgumentParser(description=check_bc_query_sync.__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);check(p.parse_args())


def check_bc_sampling():
    """Check braking sampling, legacy compatibility and gradients without optimizer updates."""
    import argparse,hashlib,json
    from collections import Counter
    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset,BRAKING_SAMPLING,BRAKING_WEIGHTS,load_actor


    from scripts.agent.shared.files import sha256 as digest


    def check(args):
        torch.set_num_threads(1)
        original=ActionDataset([args.dataset],args.corrections[:-1])
        data=ActionDataset([args.dataset],args.corrections,action_sampling=BRAKING_SAMPLING)
        actor,saved=load_actor(args.init,args.device)
        assert original.description['fingerprint']==saved['dataset']['fingerprint']
        assert len(data.classes['validation'])==2 and len(data.classes['train'])==5
        for a,b in zip(original.frames['validation'],data.frames['validation']):torch.testing.assert_close(a,b,atol=0,rtol=0)
        for a,b in zip(original.sample('validation',2048,torch.Generator().manual_seed(714)),
                       data.sample('validation',2048,torch.Generator().manual_seed(714))):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        indices=torch.cat(tuple(data.classes['train'].values()))
        assert len(indices)==len(indices.unique())==len(data.frames['train'][0])
        assert indices.min()==0 and indices.max()==len(indices)-1
        groups={s:{e['group_id'] for e in rows} for s,rows in data.motion.splits.items()}
        assert not groups['train']&groups['validation'] and len(groups['validation'])==10
        # 从实际返回的观测/目标反查类别，检查采样比例，不额外复刻采样器的随机步骤。
        rows=torch.cat(data.frames['train'],dim=-1).numpy()
        lookup={}
        for name,pool in data.classes['train'].items():
            for index in pool.numpy():
                key=hashlib.sha256(rows[index].tobytes()).digest()
                lookup.setdefault(key,set()).add(name)
        obs,target=data.sample('train',32768,torch.Generator().manual_seed(801))
        sampled=torch.cat((obs,target),dim=-1).numpy();counts=Counter();ambiguous=0
        for row in sampled:
            names=lookup[hashlib.sha256(row.tobytes()).digest()]
            if len(names)==1:counts[next(iter(names))]+=1
            else:ambiguous+=1
        assert ambiguous==0
        proportions={name:counts[name]/len(sampled) for name in BRAKING_WEIGHTS}
        assert all(abs(proportions[k]-v)<.015 for k,v in BRAKING_WEIGHTS.items())
        state={k:v.clone() for k,v in actor.state_dict().items()}
        x,y=(v[:256].to(args.device) for v in (obs,target));loss=(actor.mlp(x)-y).square().mean();loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in actor.mlp.parameters())
        for k,v in state.items():torch.testing.assert_close(actor.state_dict()[k],v,atol=0,rtol=0)
        result=dict(passed=True,optimizer_updates=0,sampling=BRAKING_SAMPLING,weights=BRAKING_WEIGHTS,
            class_frame_counts=data.description['class_frame_counts'],empirical_proportions=proportions,
            sampled_frames=32768,training_classes_disjoint_and_complete=True,heldout_tensors_and_sampling_unchanged=True,
            legacy_fingerprint_matches_original_checkpoint=True,group_disjoint=True,finite_gradient=True,
            initial_actor_updates=saved.get('total_actor_updates',saved['iteration']),initial_actor_sha256=digest(args.init),
            fingerprint=data.description['fingerprint'],description=data.description,checker_sha256=digest(__file__))
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='description'},indent=2),flush=True)

    p=argparse.ArgumentParser(description=check_bc_sampling.__doc__);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--corrections',type=Path,action='append',required=True);p.add_argument('--init',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');check(p.parse_args())


def check_bc_wheel_dataset():
    """Check new40D BC data, finite gradients and legacy replay/fail-closed training."""
    import argparse
    import json
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np
    import torch
    from ct_mjlab.bc import ActionDataset, BRAKING_SAMPLING, build_actor, load_actor
    from ct_mjlab.scripts.train_bc import train
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    def check(args):
        torch.set_num_threads(1)
        checkpoint_sha=digest(args.checkpoint)
        actor,saved=load_actor(args.checkpoint)
        old=ActionDataset([args.legacy_dataset],args.legacy_corrections,action_sampling=BRAKING_SAMPLING)
        assert old.description['fingerprint']==saved['dataset']['fingerprint']
        assert actor.mlp[0].in_features==39
        legacy_inputs,_=old.sample('validation',32,torch.Generator().manual_seed(714))
        assert torch.isfinite(actor.mlp(legacy_inputs)).all()
        data=ActionDataset([args.run/'paired/dataset.json'],[args.run/'braking69',args.run/'braking121'],
                           action_sampling=BRAKING_SAMPLING,require_reference=True)
        network=build_actor(observation_dim=40)
        before={k:v.clone() for k,v in network.state_dict().items()}
        inputs,targets=data.sample('train',512,torch.Generator().manual_seed(714))
        loss=(network.mlp(inputs)-targets).square().mean();loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in network.mlp.parameters())
        for k,v in before.items():torch.testing.assert_close(network.state_dict()[k],v,atol=0,rtol=0)
        # 禁止在核对失败时意外开始更新；实际调用训练入口，Adam一旦创建即失败。
        with tempfile.TemporaryDirectory() as name:
            output=Path(name)/'must-not-exist'
            cfg=SimpleNamespace(iterations=1,batch_size=512,save_every=1,seed=42,device='cpu',
                dataset=[args.legacy_dataset],corrections=args.legacy_corrections,
                action_sampling=BRAKING_SAMPLING,init=None,output=output)
            with patch('torch.optim.Adam',side_effect=AssertionError('No optimizer permitted in preflight')):
                try:
                    train(cfg)
                except ValueError as error:
                    assert 'unified label_reference' in str(error)
                else:
                    raise AssertionError('Unversioned training accepted')
                cfg.dataset=[args.run/'paired/dataset.json'];cfg.corrections=[args.run/'braking69',args.run/'braking121']
                cfg.init=args.checkpoint
                try:
                    train(cfg)
                except ValueError as error:
                    assert 'observation dimensions differ' in str(error)
                else:
                    raise AssertionError('39D actor silently initialized a 40D network')
            assert not output.exists()
        try:
            ActionDataset([args.run/'paired/dataset.json'],[args.legacy_corrections[0]],action_sampling=BRAKING_SAMPLING)
        except ValueError as error:
            assert 'parking label references' in str(error)
        else:
            raise AssertionError('Mixed shadow query reference accepted')
        # 与XML中实际轮轴和保存的回合初态交叉核对，不只用导出器自己的首帧定义。
        import mujoco
        from ct_mjlab.envs.chuanliantui.model import MODEL_XML
        model=mujoco.MjModel.from_xml_path(str(MODEL_XML))
        joints=[model.joint(n).id for n in ('lfwheel','rfwheel')]
        np.testing.assert_array_equal(model.jnt_axis[joints],[[0,1,0],[0,-1,0]])
        adr=model.jnt_qposadr[joints]
        for episode in data.motion.episodes:
            with np.load(episode['path']) as d:
                np.testing.assert_array_equal(d['source_motor_q'][0,[2,5]],d['initial_qpos'][adr])
                expected=.03*((d['source_motor_q'][:,2]-d['initial_qpos'][adr[0]])-
                              (d['source_motor_q'][:,5]-d['initial_qpos'][adr[1]]))
                np.testing.assert_allclose(d['observation'][:,39],expected,atol=3e-7,rtol=2e-6)
        for directory in (args.run/'braking69',args.run/'braking121'):
            with np.load(directory/'trace.npz') as d:
                q=d['source_q']
                np.testing.assert_array_equal(q[0][:,[2,5]],d['initial_qpos'][:,adr])
                expected=.03*((q[:,:,2]-d['initial_qpos'][None,:,adr[0]])-
                              (q[:,:,5]-d['initial_qpos'][None,:,adr[1]]))
                np.testing.assert_allclose(d['observation'][:,:,39],expected,atol=3e-7,rtol=2e-6)
        assert digest(args.checkpoint)==checkpoint_sha
        result=dict(passed=True,optimizer_updates=0,finite_gradient_loss=float(loss.detach()),
            actor40_shape=[40,256,128,64,6],old39_checkpoint_replay_compatible=True,
            old_dataset_fingerprint_preserved=old.description['fingerprint'],checkpoint_sha256=checkpoint_sha,
            new_dataset_fingerprint=data.description['fingerprint'],class_frame_counts=data.description['class_frame_counts'],
            unversioned_training_rejected_before_optimizer=True,old39_actor_init_into40_rejected_before_optimizer=True,
            shadow_queries_mixed_with_new_data_rejected=True,xml_wheel_axes_and_saved_initial_encoder_origins_checked=True,
            actor_parameters_unchanged=True,checker_sha256=digest(__file__),
            scope='Data, actor forward/backward and negative training preflight only; no optimizer or policy acceptance')
        args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

    p=argparse.ArgumentParser(description=check_bc_wheel_dataset.__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--legacy-dataset',type=Path,required=True);p.add_argument('--legacy-corrections',type=Path,action='append',required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);check(p.parse_args())


def check_shared_reference():
    """Check shared reference clock, readonly student observation and partial reset."""
    import argparse,json
    import numpy as np
    import torch
    from mjlab.managers.event_manager import EventTermCfg
    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui import multimode_observations as obs
    from ct_mjlab.smp.ppo import SmpCommandCfg,reset_pose
    from ct_mjlab.teacher.reference import controller_tensors
    from scripts.agent.imitation.check_lqr_student_closed_loop import digest


    @torch.inference_mode()
    def check(args):
        cfg,train=task_registry.get_cfgs('smp',play=True)
        assert cfg.observations['actor'].terms['proprioception'].func is obs.actor_observation
        assert cfg.observations['critic'].terms['proprioception'].func is obs.critic_observation
        cfg.auto_reset=False;cfg.rewards={};cfg.terminations={}
        cfg.commands['standup']=SmpCommandCfg();cfg.events['reset_pose']=EventTermCfg(func=reset_pose,mode='reset')
        obs.configure_reference_observations(cfg)
        env,_=task_registry.make_env('smp',env_cfg=cfg,train_cfg=train,num_envs=4,device='cuda:0')
        try:
            raw=env.unwrapped;raw.reset(seed=42);action=raw.action_manager.get_term('pd')
            state=raw._bc_reference_observer
            o=raw.observation_manager.compute(update_history=True)
            assert o['actor'].shape==(4,41) and o['critic'].shape==(4,84)
            for tick in range(30):
                ref=state.update();before=[value.clone() for value in controller_tensors(ref.teacher.controller)]
                q=raw.sim.data.qpos.clone();v=raw.sim.data.qvel.clone();ctrl=raw.sim.data.ctrl.clone();fifo=action._action_history.clone()
                a=obs.reference_actor_observation(raw);c=obs.reference_critic_observation(raw)
                torch.testing.assert_close(a[:,40:41],c[:,83:84],atol=0,rtol=0)
                for value,snapshot in zip(controller_tensors(ref.teacher.controller),before):torch.testing.assert_close(value,snapshot,atol=0,rtol=0)
                assert torch.equal(q,raw.sim.data.qpos) and torch.equal(v,raw.sim.data.qvel)
                assert torch.equal(ctrl,raw.sim.data.ctrl) and torch.equal(fifo,action._action_history)
                env.step(torch.zeros(4,6,device=raw.device))
            # 人工支持计数只检查499/500边界；实际接触由正式采集检查。
            state.synchronized.zero_();state.hold[:]=torch.tensor([499,500,700,0],device=raw.device)
            state.valid.zero_();state.update()
            assert torch.equal(state.synchronized,torch.tensor([False,True,True,False],device=raw.device))
            before=[value.clone() for value in controller_tensors(state.teacher.controller)]
            state.reset(torch.tensor([1],device=raw.device));state.update()
            keep=torch.tensor([0,2,3],device=raw.device)
            for value,snapshot in zip(controller_tensors(state.teacher.controller),before):
                if value.ndim and value.shape[0]==4:torch.testing.assert_close(value[keep],snapshot[keep],atol=0,rtol=0)
            assert not state.synchronized[1] and state.synchronized[2]
            result=dict(passed=True,optimizer_updates=0,actor_dim=41,critic_dim=84,
                default_ppo_observation_functions_unchanged=True,
                repeated_actor_critic_queries_do_not_advance_reference=True,
                observation_does_not_write_physics_or_pd_fifo=True,partial_reset_does_not_advance_other_observers=True,
                first_supported_anchor_499_500_checked=True,checker_sha256=digest(__file__),
                scope='Shared observer clock and reset on real simulator with synthetic support boundary; integrated teacher data checked separately')
            args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
        finally:env.close()

    p=argparse.ArgumentParser(description=check_shared_reference.__doc__);p.add_argument('--output',type=Path,required=True);check(p.parse_args())
