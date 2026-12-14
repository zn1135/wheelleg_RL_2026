"""supermimic / model checks. Run with python -m scripts.agent supermimic <action>."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def check_supermimic_action_clamp():
    """Check action bounds, noisy collection, imagination and ONNX without training."""
    import copy
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    from ct_mjlab.envs.chuanliantui.chuanliantui_split.env_cfg import command_cfg
    from ct_mjlab.supermimic.learner import Learner,ALGORITHM_CONTRACT
    from ct_mjlab.supermimic.networks import act,clip_action,ACTION_CLIP
    from ct_mjlab.supermimic.export import export
    from scripts.agent.supermimic.check_supermimic_motion import synthetic_buffer


    def main():
        p=argparse.ArgumentParser(description=check_supermimic_action_clamp.__doc__)
        p.add_argument('--checkpoint',type=Path,required=True)
        p.add_argument('--legacy',type=Path,required=True)
        p.add_argument('--output',type=Path,required=True)
        p.add_argument('--integration',action='store_true')
        args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
        torch.set_num_threads(2);torch.manual_seed(43)
        saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        curriculum=copy.deepcopy(saved['curriculum'])
        command=SimpleNamespace(cfg=command_cfg('walk'),checkpoint_state=lambda:copy.deepcopy(curriculum),
            load_checkpoint_state=lambda x:curriculum.update(copy.deepcopy(x)))
        learner=Learner('cpu');learner.load(args.checkpoint,command)
        raw=torch.tensor([5.,-5.,10.,.5,-.5,-10.])
        with torch.no_grad():
            learner.actor.mlp[-1].weight.zero_();learner.actor.mlp[-1].bias.copy_(raw)
        h=torch.zeros(4,125);expected=raw.clamp(-3,3).expand(4,-1)
        assert torch.equal(act(learner.actor,h),expected)
        assert torch.equal(act(learner.actor,h,unclipped=True),raw.expand(4,-1))
        x=raw.clone().requires_grad_(True)
        grad=torch.autograd.grad(clip_action(learner.actor,x).sum(),x)[0]
        assert torch.equal(grad,torch.tensor([0.,0.,0.,1.,1.,0.]))
        invalid=torch.tensor([float('nan'),float('inf'),-float('inf')])
        assert not clip_action(learner.actor,invalid).isfinite().any()
        calls=[];step=learner.world.step
        def observe_step(*a,**kw):
            assert torch.equal(a[2],raw.clamp(-3,3).expand_as(a[2]))
            result=step(*a,**kw)
            # Last six observation entries carry exactly the action used by dynamics.
            assert torch.equal(result[1][...,-6:],a[2]);calls.append(True)
            return result
        with patch.object(learner.world,'step',side_effect=observe_step):
            rollout=learner.imagination(synthetic_buffer().sample(4,4))
        assert calls and torch.isfinite(rollout[0])
        candidate=args.output/'saturated-fixture.pt'
        learner.save(candidate,command,config=saved['config'],iteration=0,transitions=0,world_updates=0)
        bounded_export=export(candidate,args.output/'bounded.onnx')
        assert bounded_export['action_clip']==ACTION_CLIP
        import numpy as np
        vectors=np.load(args.output/'bounded_reference_vectors.npz')
        assert np.array_equal(vectors['actions'],raw.clamp(-3,3).numpy()[None].repeat(32,0))
        # Historical inference/export must reproduce historical unbounded actions.
        learner.load(args.legacy,command,inference=True)
        assert learner.actor.supermimic_action_clip is None
        assert torch.equal(act(learner.actor,h),act(learner.actor,h,unclipped=True))
        legacy_export=export(args.legacy,args.output/'legacy.onnx')
        assert legacy_export['action_clip'] is None
        try:learner.load(args.legacy,command)
        except ValueError:pass
        else:raise AssertionError('Legacy full resume accepted')
        learner.load(candidate,command)
        assert learner.actor.supermimic_action_clip==ACTION_CLIP
        assert learner.optimizer_update_counts()==dict(world=0,encoder=0,actor=0,critic=0)
        report=dict(passed=True,algorithm_contract=ALGORITHM_CONTRACT,action_clip=ACTION_CLIP,
            clipped_action_and_gradient=True,nonfinite_preserved=True,imagination_action_and_history_equal=True,
            new_save_restore=True,legacy_inference_preserved=True,legacy_full_resume_rejected=True,
            bounded_onnx_error=bounded_export['numeric_max_error'],legacy_onnx_error=legacy_export['numeric_max_error'],
            optimizer_updates=0,scope='Finite interface checks only; no behavior or hardware acceptance')
        if args.integration:
            from ct_mjlab.envs import task_registry
            from ct_mjlab.supermimic.__main__ import collect
            from ct_mjlab.supermimic.buffer import ReplayBuffer
            from scripts.agent.supermimic.record_supermimic_physical_prediction import ObservedWalkRewardState
            cfg,train=task_registry.get_cfgs('supermimic',play=True)
            env,_=task_registry.make_env('supermimic',env_cfg=cfg,train_cfg=train,num_envs=12,seed=43,device='cuda:0')
            try:
                env.unwrapped._split_walk_rewards=ObservedWalkRewardState(env.unwrapped)
                l=Learner('cuda:0');l.load(candidate,env.unwrapped.command_manager.get_term('standup'))
                b=ReplayBuffer(4,12,'cuda:0');obs=env.get_observations()
                noise=torch.tensor([-3.,3.,-20.,.1,-.1,20.],device='cuda:0').expand(12,-1)
                expected=(raw.to('cuda:0')+noise).clamp(-3,3)
                random=torch.randn_like;real_step=env.step;sent=[]
                def fixed_noise(x,*a,**kw):
                    return noise.clone() if x.shape==noise.shape else random(x,*a,**kw)
                def observe_real(action):
                    assert torch.equal(action,expected);sent.append(action.clone());return real_step(action)
                with patch.object(torch,'randn_like',side_effect=fixed_noise),patch.object(env,'step',side_effect=observe_real):
                    obs,_,done=collect(env,l,b,obs,exploration=1.)
                assert len(sent)==1 and not done.any()
                assert torch.equal(b.data['action'][0],expected)
                assert torch.equal(obs['actor'][...,-6:],expected)
                assert torch.equal(b.data['next_frame'][0][...,-6:],expected)
                assert torch.equal(env.unwrapped._split_walk_rewards.record['action'],expected)
                # Nonfinite actions must stop before any simulator step, including Inf.
                with torch.no_grad():l.actor.mlp[-1].bias[0]=float('inf')
                with patch.object(env,'step',side_effect=AssertionError('Invalid action reached simulation')):
                    try:collect(env,l,None,obs,exploration=0.)
                    except FloatingPointError:pass
                    else:raise AssertionError('Nonfinite action accepted')
                assert l.optimizer_update_counts()==dict(world=0,encoder=0,actor=0,critic=0)
                report['integration']=dict(real_transitions=12,physical_substeps=60,
                    noise_before_clamp=True,simulation_replay_reward_history_equal=True,
                    nonfinite_stopped_before_simulation=True,optimizer_updates=0)
            finally:env.close()
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(report,ensure_ascii=False))

    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('No training allowed')):
        main()


def check_supermimic_contact_inputs():
    """V11 CPU contact encoding, fixed inputs and real V9/V10 actor compatibility; zero updates."""
    import copy
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from scripts.agent.supermimic.check_supermimic_bptt import fixture
    from ct_mjlab.supermimic import __main__ as entry
    from ct_mjlab.supermimic.learner import ALGORITHM_CONTRACT, Learner, asset_digest
    from ct_mjlab.supermimic.networks import (WorldModel, Critic, act, contact_parameters,
        normalize_contact_inputs)
    from ct_mjlab.supermimic.state import PHYS_DIM, STATE_DIM, PARAM_DIM, SOLREF, NOISE
    from ct_mjlab.envs.chuanliantui.chuanliantui_split.env_cfg import command_cfg

    V9='chuanliantui-supermimic-canonical-physics-path-derived-observation-reward-termination-v9'
    V10='chuanliantui-supermimic-canonical-physics-contact-kb-fixed-scale-nominal-mix-v10'
    V11='chuanliantui-supermimic-canonical-physics-fixed-support-scale-robust-wheel-angle-v11'


    from scripts.agent.shared.files import sha256 as digest


    def state_digest(module):
        result=hashlib.sha256()
        for name,value in sorted(module.state_dict().items()):
            result.update(name.encode());result.update(str(value.dtype).encode())
            result.update(str(tuple(value.shape)).encode());result.update(value.cpu().contiguous().numpy().tobytes())
        return result.hexdigest()


    def coefficients(pair):
        # Independent scalar reference: Warp constraint.py's k/b before common dmax factors.
        tau,zeta=map(float,pair);safe_tau=max(tau,2*.002)
        stiffness=1/(safe_tau*safe_tau*zeta*zeta) if tau>0 else -tau
        damping=2/safe_tau if zeta>0 else -zeta
        return stiffness,damping


    def encoding_check():
        pairs=[(.02,1.),(-2500.,-100.),(.001,1.),(.004,1.),(.008,.5),
               (.04,2.),(-10000.,-18.238),(-10000.,-37.389),(-5000.,-100.),(-2500.,-50.)]
        p=torch.arange(len(pairs)*PARAM_DIM,dtype=torch.float64).reshape(len(pairs),PARAM_DIM)*.001
        p[:,SOLREF]=torch.tensor(pairs,dtype=p.dtype);before=p.clone()
        encoded=contact_parameters(p)
        expected=torch.tensor([coefficients(pair) for pair in pairs],dtype=p.dtype)/torch.tensor([10000.,100.])
        torch.testing.assert_close(encoded[:,SOLREF],expected,atol=1e-12,rtol=1e-12)
        assert torch.equal(encoded[:,:SOLREF.start],p[:,:SOLREF.start])
        assert torch.equal(encoded[:,SOLREF.stop:],p[:,SOLREF.stop:]) and torch.equal(p,before)
        torch.testing.assert_close(encoded[0,SOLREF],encoded[1,SOLREF],atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(encoded[2,SOLREF],encoded[3,SOLREF],atol=0,rtol=0)
        assert encoded[0,SOLREF][0]!=encoded[8,SOLREF][0] and encoded[0,SOLREF][1]!=encoded[9,SOLREF][1]
        # Supported formats away from the REFSAFE kink must retain differentiable inputs.
        for pair in ((.02,.7),(-2500.,-100.),(.001,.8)):
            raw=torch.tensor(pair,dtype=torch.float64,requires_grad=True)
            def encode(value):
                params=torch.cat((torch.zeros(SOLREF.start,dtype=value.dtype),value,
                                  torch.zeros(PARAM_DIM-SOLREF.stop,dtype=value.dtype)))
                return contact_parameters(params)[SOLREF]
            assert torch.autograd.gradcheck(encode,(raw,),eps=1e-6,atol=1e-5,rtol=1e-4)
        return dict(raw_solref_pairs=pairs,encoded_K_over_10000_B_over_100=encoded[:,SOLREF].tolist(),
            positive_direct_equivalent=True,refsafe_2ms_min_tau_004=True,different_materials_distinct=True,
            finite_difference_gradient_checked=True,raw_parameters_unchanged=True,
            interpretation='Reference material coefficients before common dmax factors; not contact force.')


    def network_input_check():
        _,state,params,context=fixture(3);action=torch.zeros(3,6)
        reports=[]
        for kind,model,offset in (('world',WorldModel(),PHYS_DIM),('critic',Critic(),STATE_DIM)):
            norm=model.in_norm if kind=='world' else model.norm
            def values(p):
                return model.inputs(state,p,action,action,action) if kind=='world' else model.inputs(state,p,context)
            # Actual update statistics from a constant direct-format material exercise the variance floor.
            training=params.clone();training[:,SOLREF]=torch.tensor([-10000.,-28.])
            norm.update(values(training));baseline=state_digest(model)
            seen=[]
            hook=model.net[0].register_forward_pre_hook(lambda _module,args:seen.append(args[0]))
            raw=params.clone().requires_grad_()
            try:
                if kind=='world':
                    output=model.step(state,raw,action,torch.zeros(3,3),context,action,action,state[:,NOISE])
                    assert all(torch.isfinite(value).all() for value in output if value.dtype!=torch.bool)
                else:assert torch.isfinite(model(state,raw,context)).all()
            finally:hook.remove()
            assert len(seen)==1
            inputs=values(raw);lo,hi=offset+SOLREF.start,offset+SOLREF.stop
            expected=inputs[:,lo:hi]
            torch.testing.assert_close(seen[0][:,lo:hi],expected,atol=0,rtol=0)
            ordinary=norm(inputs)
            torch.testing.assert_close(seen[0][:,:lo],ordinary[:,:lo],atol=0,rtol=0)
            torch.testing.assert_close(seen[0][:,hi:],ordinary[:,hi:],atol=0,rtol=0)
            contact_grad=torch.autograd.grad(seen[0][:,lo:hi].sum(),raw)[0][:,SOLREF]
            assert torch.isfinite(contact_grad).all() and (contact_grad.abs()>0).all()
            assert state_digest(model)==baseline
            # Even deliberately extreme synthetic running statistics cannot change these input columns.
            with torch.no_grad():norm.mean[lo:hi]=torch.tensor([-10000.,10000.]);norm.var[lo:hi]=0.
            changed=normalize_contact_inputs(inputs,norm,offset)
            torch.testing.assert_close(changed[:,lo:hi],expected,atol=0,rtol=0)
            assert changed[:,lo:hi].abs().max()<=1. and ordinary[:,lo:hi].abs().max()>1.
            reports.append(dict(network=kind,input_columns=[lo,hi],actual_first_linear_contact=expected.detach().tolist(),
                contact_gradient=contact_grad.tolist(),norm_updates_for_synthetic_check=1,
                constant_material_variance_floor_and_extreme_mean_bypassed=True,
                other_input_columns_retain_running_normalization=True,model_state_frozen_during_forward=True))
        return reports


    def play_route_check():
        class StopBeforeConstruction(Exception):pass
        observed=[]
        def constructor(*args,**kwargs):
            observed.append(kwargs['env_cfg']);raise StopBeforeConstruction
        args=SimpleNamespace(task='chuanliantui_walk',num_envs=4,seed=55,device='cpu')
        with patch.object(entry.task_registry,'make_env',side_effect=constructor), \
                patch.object(entry,'supermimic_nominal_contact',side_effect=AssertionError('Coverage called in play')) as coverage:
            try:entry.make_env(args,play=True)
            except StopBeforeConstruction:pass
            else:raise AssertionError('Unexpected environment construction')
        assert len(observed)==1 and 'supermimic_nominal_contact' not in observed[0].events and coverage.call_count==0
        return dict(real_play_config_has_no_training_contact_event=True,coverage_calls=0,simulator_constructed=False)


    def compatibility_check(checkpoint,output,expected_contract):
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert expected_contract in (V9,V10)
        assert saved['algorithm_contract']==expected_contract and saved['asset_sha256']==asset_digest()
        version='v9' if expected_contract==V9 else 'v10'
        command=SimpleNamespace(cfg=command_cfg('walk'),load_checkpoint_state=lambda _state:None)
        learner=Learner('cpu');before={n:state_digest(getattr(learner,n)) for n in ('actor','world','critic')}
        for opt in ('opt_actor','opt_encoder','opt_world','opt_critic'):assert not getattr(learner,opt).state
        with patch.object(command,'load_checkpoint_state') as load_command:
            try:learner.load(checkpoint,command)
            except ValueError:pass
            else:raise AssertionError(f'{version} full resume accepted')
            assert load_command.call_count==0
        assert before=={n:state_digest(getattr(learner,n)) for n in before}
        learner.load(checkpoint,command,inference=True)
        assert all(torch.equal(v,saved['actor'][k]) for k,v in learner.actor.state_dict().items())
        for n in ('world','critic'):assert before[n]==state_digest(getattr(learner,n))
        transferred=Learner('cpu');cold={n:state_digest(getattr(transferred,n)) for n in ('world','critic')}
        initialization=transferred.init_actor(checkpoint,command,task='chuanliantui_walk')
        assert initialization['fresh_from_zero'] is False and initialization['parent_sha256']==digest(checkpoint)
        assert all(torch.equal(v,saved['actor'][k]) for k,v in transferred.actor.state_dict().items())
        assert cold=={n:state_digest(getattr(transferred,n)) for n in cold}
        for n in ('opt_actor','opt_encoder','opt_world','opt_critic'):assert not getattr(transferred,n).state
        assert transferred.world.in_norm.count==0 and transferred.world.delta_norm.count==0 and transferred.critic.norm.count==0
        # Real old encoder+MLP actions remain identical, including exported historical metadata.
        history=torch.randn(8,125)
        torch.testing.assert_close(act(learner.actor,history),act(transferred.actor,history),atol=0,rtol=0)
        from ct_mjlab.supermimic.export import export
        metadata=export(checkpoint,output/f'{version}_actor_only.onnx')
        assert metadata['algorithm_contract']==expected_contract
        return dict(real_checkpoint=str(checkpoint),checkpoint_algorithm_contract=expected_contract,
            checkpoint_sha256=digest(checkpoint),
            fullresume_rejected_before_network_or_curriculum_mutation=True,full_actor_inference_bitwise=True,
            full_actor_transfer_bitwise=True,new_world_value_and_four_optimizers_cold=True,
            initialization=initialization,old_actor_export_contract=metadata['algorithm_contract'],
            onnx_max_error=metadata['numeric_max_error'])


    def unchanged_task_sources(checkpoint):
        source=Path(__file__).resolve().parents[3]/'mjlab_training/src/ct_mjlab'
        manifest=checkpoint.parent/'source_sha256.json';saved=json.loads(manifest.read_text())
        protected={key:value for key,value in saved.items() if not key.startswith('supermimic/') or
            Path(key).name in ('state.py','analytic_reward.py','kinematics.py','buffer.py','export.py')}
        assert len([k for k in protected if not k.startswith('supermimic/')])==90
        for name,expected in protected.items():assert digest(source/name)==expected,name
        return dict(v9_source_manifest=str(manifest),manifest_sha256=digest(manifest),
            unchanged_source_sha256=protected,xml_sha256=asset_digest())


    def main():
        parser=argparse.ArgumentParser(description=check_supermimic_contact_inputs.__doc__)
        parser.add_argument('--v9-checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        parser.add_argument('--v10-checkpoint',type=Path)
        args=parser.parse_args();assert ALGORITHM_CONTRACT==V11 and not torch.cuda.is_initialized()
        if args.output.exists():raise FileExistsError(args.output)
        args.output.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(55)
        sources=unchanged_task_sources(args.v9_checkpoint)
        with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Optimizer step forbidden')) as steps:
            report=dict(algorithm_contract=ALGORITHM_CONTRACT,encoding=encoding_check(),network_inputs=network_input_check(),
                play_route=play_route_check(),compatibility=compatibility_check(args.v9_checkpoint,args.output,V9),
                compatibility_v10=(compatibility_check(args.v10_checkpoint,args.output,V10) if args.v10_checkpoint else None),
                unchanged_task=sources,actual_optimizer_steps=steps.call_count,device='cpu',physics_steps=0,
                scope='CPU mathematical/input/compatibility checks; real 25% contact coverage is checked separately by integration; no training or behavior evidence.')
        assert steps.call_count==0 and not torch.cuda.is_initialized()
        from ct_mjlab.supermimic import networks,learner,state
        report['source_sha256']={str(Path(m.__file__)):digest(m.__file__) for m in (networks,learner,state,entry)}
        report['checker_sha256']=digest(__file__)
        (args.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        print(json.dumps(report,indent=2,ensure_ascii=False))

    main()


def check_supermimic_control_endpoint():
    """Verify one10ms prediction/target and direct endpoint observations; no training."""
    import copy
    from unittest.mock import patch

    import torch
    from ct_mjlab.supermimic.learner import Learner,ALGORITHM_CONTRACT,WORLD_LOSS_RECIPE,ALTERNATING_RECIPE
    from ct_mjlab.supermimic.motion import WorldModel,delta46,integrate47,physical47_from_full64,expand_motion47_to_full64
    from ct_mjlab.supermimic.networks import MotionCritic,normalize_contact_inputs
    from ct_mjlab.supermimic.state import SENSORS,SENSOR_LAGS,NOISE
    from scripts.agent.supermimic.check_supermimic_motion import fixture,synthetic_buffer,equal

    ROOT=Path(__file__).resolve().parents[3]


    from scripts.agent.shared.files import sha256 as sha


    def main():
        parser=argparse.ArgumentParser(description=check_supermimic_control_endpoint.__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
        args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(301)
        learner=Learner('cpu');world=learner.world
        assert world.net[-1].out_features==46 and world.in_norm.mean.numel()==129
        with torch.no_grad():world.net[-1].weight.normal_(std=1e-4)
        s,p,c=fixture(4);a=torch.randn(4,6)*.05
        p[:,SENSOR_LAGS]=8;s[:,SENSORS]=torch.randn_like(s[:,SENSORS])*10
        result=world.step(s,p,a,torch.zeros(4,3),c,a*.5,a*.2,s[:,NOISE],return_path=True)
        ns,frame,reward,failure,features,path=result
        assert path.shape==(4,1,64)
        raw=world.net(normalize_contact_inputs(world.inputs(s,p,a),world.in_norm,47))
        expected=expand_motion47_to_full64(integrate47(physical47_from_full64(s[:,:64]),raw*world.delta_norm.std()+world.delta_norm.mean))
        torch.testing.assert_close(path[:,0],expected,atol=0,rtol=0)
        torch.testing.assert_close(ns[:,:64],expected,atol=0,rtol=0)
        assert torch.count_nonzero(ns[:,SENSORS])==0
        torch.testing.assert_close(features[:,9],expected[:,2],atol=0,rtol=0)
        other_state=ns.clone();other_state[:,SENSORS]=float('nan')
        zero_lag=p.clone();zero_lag[:,SENSOR_LAGS]=0
        assert equal(frame,world.adapter.actor_frame(other_state,zero_lag,torch.zeros(4,3),a))
        assert MotionCritic.STATE_WIDTH==66 and learner.critic.norm.mean.numel()==162
        assert equal(learner.critic.inputs(ns,p,c),learner.critic.inputs(other_state,p,c))
        torch.testing.assert_close(learner.critic(ns,p,c),learner.critic(other_state,p,c),atol=0,rtol=0)
        b=synthetic_buffer();batch=b.sample(8,8);altered=copy.deepcopy(batch)
        real_path=altered['path'].reshape(8,8,5,64);real_path[:,:,:4]=float('nan')
        altered['path']=real_path.flatten(-2)
        fresh=WorldModel();fresh.observe(batch);norm=copy.deepcopy(fresh.state_dict())
        second=WorldModel();second.observe(altered)
        for k in ('in_norm.mean','in_norm.var','in_norm.count','delta_norm.mean','delta_norm.var','delta_norm.count'):
            assert equal(norm[k],second.state_dict()[k])
        count=int(batch['mask'].bool().sum());assert int(fresh.in_norm.count)==int(fresh.delta_norm.count)==count
        endpoint=physical47_from_full64(batch['path'].reshape(8,8,5,64)[:,:,-1])
        before=physical47_from_full64(batch['state'][...,:64])
        target=delta46(before,endpoint)[batch['mask'].bool()]
        torch.testing.assert_close(fresh.delta_norm.mean,target.mean(0),atol=1e-7,rtol=1e-6)
        first_loss,first_info=learner.world_loss(batch);other_loss,other_info=learner.world_loss(altered)
        torch.testing.assert_close(first_loss,other_loss,atol=0,rtol=0)
        assert first_info['valid_world_positions']==other_info['valid_world_positions']
        damaged=copy.deepcopy(batch);damaged['path']=damaged['path'].reshape(8,8,5,64)
        damaged['path'][:,:,-1,2]+=.1;damaged['path']=damaged['path'].flatten(-2)
        damaged_loss,_=learner.world_loss(damaged);assert not torch.equal(damaged_loss,first_loss)
        # Check endpoint-only backpropagation through multiple imagined policy steps too.
        first_loss.backward();assert all(x.grad is None or torch.isfinite(x.grad).all() for x in world.parameters())
        for module in (learner.world,learner.actor,learner.critic):module.zero_grad(set_to_none=True)
        imagined=learner.imagination(batch);imagined[0].backward()
        assert torch.isfinite(imagined[0]) and all(x.grad is None or torch.isfinite(x.grad).all() for x in learner.actor.parameters())
        assert learner.optimizer_update_counts()==dict(world=0,encoder=0,actor=0,critic=0)
        report=dict(passed=True,algorithm_contract=ALGORITHM_CONTRACT,world_loss_recipe=WORLD_LOSS_RECIPE,alternating_recipe=ALTERNATING_RECIPE,
            world_input_dim=129,world_output_dim=46,predicted_endpoint_count=1,physics_recorded_substeps=5,
            one_increment_endpoint_exact=True,no_intermediate_interpolation_or_repeat=True,
            normalization_uses_control_interval_delta=True,norm_samples_per_transition=1,
            intermediate_truth_nan_does_not_affect_loss_or_norm=True,endpoint_truth_change_changes_loss=True,
            observations_and_reward_features_from_endpoint=True,imagined_sensor_queue_zero_and_unused=True,
            sensor_lag_parameters_do_not_delay_imagined_observation=True,critic_input_dim=162,
            world_and_imagination_backward_finite=True,optimizer_updates=0,simulator_steps=0,
            source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'mjlab_training/src/ct_mjlab/supermimic'/n for n in ('motion.py','motion_adapter.py','learner.py','networks.py')]+[Path(__file__)]},
            scope='CPU synthetic endpoint/target/gradient checks only; does not validate real delayed observation matching or behavior')
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n');print(json.dumps(report,ensure_ascii=False))

    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('No training')):main()


def check_supermimic_imagination_clamp():
    """Verify imagined-state guards without clipping world-fit labels or simulator state."""
    import copy
    from unittest.mock import patch

    import torch
    from mjlab.utils.lab_api.math import quat_apply
    from ct_mjlab.supermimic.learner import Learner,ALGORITHM_CONTRACT,ALTERNATING_RECIPE
    from ct_mjlab.supermimic.motion_adapter import IMAGINATION_CLAMP_RECIPE
    from ct_mjlab.supermimic.state import NOISE
    from scripts.agent.supermimic.check_supermimic_motion import fixture,synthetic_buffer,equal
    from scripts.agent.supermimic.check_supermimic_heading_inputs import transform
    from ct_mjlab.supermimic.state import rotation_quat

    ROOT=Path(__file__).resolve().parents[3]


    from scripts.agent.shared.files import sha256 as sha


    def main():
        p=argparse.ArgumentParser(description=check_supermimic_imagination_clamp.__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
        args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(41)
        learner=Learner('cpu');world=learner.world;adapter=world.adapter;s,params,context=fixture(2)
        physical=s[:,:64].clone();snapshot=physical.clone()
        assert torch.equal(adapter.sanitize_endpoint(physical),physical)
        bad=physical.clone();bad[:,2]=torch.tensor([-1.,3.]);bad[:,25:28]=torch.tensor([100.,-100.,30.]);bad[:,28:31]=torch.tensor([100.,-100.,30.])
        bad[:,7:25]=1000.;bad[:,31:49]=1000.
        original=bad.clone();bounded=adapter.sanitize_endpoint(bad)
        assert torch.equal(bad,original) and torch.equal(physical,snapshot)
        torch.testing.assert_close(bounded[:,2],torch.tensor([.02,2.]),atol=0,rtol=0)
        assert bounded[:,25:28].abs().max()<=20 and bounded[:,28:31].abs().max()<=40
        mask=adapter.imagination_q_limited
        assert torch.equal(bounded[:,7:25][:,mask],adapter.imagination_q_upper[mask].expand(2,-1))
        assert torch.equal(bounded[:,7:25][:,~mask],bad[:,7:25][:,~mask])
        speeds=adapter.imagination_joint_speed_limit>0
        assert speeds.sum()==2 and (bounded[:,31:49][:,speeds]==150).all()
        assert torch.equal(bounded[:,31:49][:,~speeds],bad[:,31:49][:,~speeds])
        inside=physical.clone().requires_grad_(True);grad=torch.autograd.grad(adapter.sanitize_endpoint(inside).sum(),inside)[0]
        torch.testing.assert_close(grad,torch.ones_like(grad),atol=0,rtol=0)
        outside=bad.clone().requires_grad_(True);gradient=torch.autograd.grad(adapter.sanitize_endpoint(outside).sum(),outside)[0]
        assert torch.isfinite(gradient).all() and (gradient[:,2]==0).all()
        assert (gradient[:,7:25][:,mask]==0).all() and (gradient[:,31:49][:,speeds]==0).all()
        invalid=physical.clone();invalid[0,2]=float('nan');invalid[1,33]=float('inf')
        preserved=adapter.sanitize_endpoint(invalid)
        assert torch.isnan(preserved[0,2]) and torch.isinf(preserved[1,33])
        assert adapter.hard_failure(preserved).all()
        yaw=rotation_quat(torch.tensor([[0.,0.,1.2],[0.,0.,-2.1]]));offset=torch.tensor([[2.,3.,0.],[-1.,2.,0.]])
        shifted=transform(bad,yaw,offset)
        expected=transform(bounded,yaw,offset)
        torch.testing.assert_close(adapter.sanitize_endpoint(shifted),expected,atol=1e-5,rtol=1e-5)
        with torch.no_grad():world.net[-1].weight.zero_();world.net[-1].bias.zero_();world.net[-1].bias[2]=3.
        action=torch.zeros(2,6)
        raw=world.step(s,params,action,torch.zeros(2,3),context,action,action,s[:,NOISE],return_path=True)
        imagined=world.step(s,params,action,torch.zeros(2,3),context,action,action,s[:,NOISE],return_path=True,imagination=True)
        assert (raw[-1][:,0,2]>2).all() and (imagined[-1][:,0,2]==2).all()
        manual=adapter.advance(s,params,adapter.sanitize_endpoint(raw[-1]),torch.zeros(2,3),action,action,action,context,s[:,NOISE])
        assert all(equal(a,b) for a,b in zip(manual,imagined[:-1]))
        sample=synthetic_buffer().sample(4,4);labels=copy.deepcopy(sample)
        with patch.object(adapter,'sanitize_endpoint',side_effect=AssertionError('World fitting must not sanitize')):
            world.observe(sample);loss,_=learner.world_loss(sample);loss.backward()
        assert equal(sample,labels) and torch.isfinite(loss)
        assert world.net[-1].bias.grad[2].abs()>0
        calls=[];method=world.step
        def observe_call(*a,**kw):
            calls.append(kw.get('imagination',False));return method(*a,**kw)
        with patch.object(world,'step',side_effect=observe_call):
            rollout=learner.imagination(sample)
        assert calls and all(calls)
        assert torch.isfinite(rollout[0])
        assert learner.optimizer_update_counts()==dict(world=0,encoder=0,actor=0,critic=0)
        report=dict(passed=True,algorithm_contract=ALGORITHM_CONTRACT,recipe=IMAGINATION_CLAMP_RECIPE,
            valid_states_bitwise_unchanged=True,height_and_body_velocity_bounds=True,XML_limited_joint_bounds=True,
            unlimited_joint_positions_preserved=True,wheel_speed_bound150=True,unverified_joint_speed_bounds_not_invented=True,
            in_range_gradient_identity=True,clipped_gradient_zero=True,nonfinite_not_hidden=True,
            planar_transform_consistent=True,world_default_raw_prediction_unclipped=True,
            imagined_observation_reward_and_survival_use_clipped_endpoint=True,
            world_fit_and_norm_never_call_sanitize=True,real_replay_tensors_unchanged=True,
            learner_imagination_enables_clamp_each_step=True,optimizer_updates=0,simulator_steps=0,
            source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'mjlab_training/src/ct_mjlab/supermimic'/n for n in ('motion.py','motion_adapter.py','learner.py')]+[Path(__file__)]},
            scope='CPU bound/gradient/call-path checks only; no training or behavior acceptance')
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n');print(json.dumps(report,ensure_ascii=False))

    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('No training')):main()


def check_supermimic_no_history():
    """Zero-optimizer checks for the129-input V13 dynamics and checkpoint boundary."""
    import copy
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    from ct_mjlab.envs.chuanliantui.chuanliantui_split.env_cfg import command_cfg
    from ct_mjlab.supermimic.learner import Learner,ALGORITHM_CONTRACT,WORLD_LOSS_RECIPE,ALTERNATING_RECIPE
    from ct_mjlab.supermimic.motion import WORLD_INPUT_DIM
    from ct_mjlab.supermimic.state import NOISE,ACTION_LAGS
    from scripts.agent.supermimic.check_supermimic_motion import fixture,synthetic_buffer,equal

    ROOT=Path(__file__).resolve().parents[3]


    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


    def main():
        parser=argparse.ArgumentParser(description=check_supermimic_no_history.__doc__)
        parser.add_argument('--output',type=Path,required=True)
        parser.add_argument('--parent',type=Path,default=ROOT/'logs/mjlab/chuanliantui_supermimic_walk/20261101_v13_continuation_to5200_r3/final.pt')
        parser.add_argument('--integration',action='store_true',help='Also collect16 frozen GPU steps in12 environments, without optimizer updates')
        args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
        torch.set_num_threads(2);torch.manual_seed(123)
        source_sha=sha(args.parent);old=torch.load(args.parent,map_location='cpu',weights_only=False,mmap=True)
        curriculum=copy.deepcopy(old['curriculum'])
        command=SimpleNamespace(cfg=command_cfg('walk'),checkpoint_state=lambda:copy.deepcopy(curriculum),load_checkpoint_state=lambda x:curriculum.update(copy.deepcopy(x)))
        learner=Learner('cpu',actor_lr=3e-5)
        transfer=learner.init_actor(args.parent,command,task='chuanliantui_walk')
        assert equal(learner.actor.state_dict(),old['actor'])
        world=learner.world
        assert WORLD_INPUT_DIM==129 and world.net[0].in_features==129 and world.in_norm.mean.shape==(129,)
        assert world.delta_norm.mean.shape==(46,) and world.net[-1].out_features==46
        # Nonzero head prevents a zero-initialized network from trivially passing invariance.
        with torch.no_grad():world.net[-1].weight.normal_(std=1e-4)
        s,p,c=fixture(4);a=torch.randn(4,6)*.1
        previous=torch.randn(4,6,requires_grad=True);previous2=torch.randn(4,6,requires_grad=True)
        action=a.clone().requires_grad_(True)
        first=world.step(s,p,action,torch.zeros(4,3),c,previous,previous2,s[:,NOISE],return_path=True)
        second=world.step(s,p,action,torch.zeros(4,3),c,previous+10,previous2-20,s[:,NOISE],return_path=True)
        assert equal(first[-1],second[-1])
        gradients=torch.autograd.grad(first[-1].square().sum(),(action,previous,previous2),allow_unused=True)
        assert gradients[0] is not None and torch.isfinite(gradients[0]).all() and gradients[0].abs().max()>0
        assert gradients[1] is gradients[2] is None
        p[:,ACTION_LAGS]=5
        delayed=world.step(s,p,a,torch.zeros(4,3),c,previous,previous2,s[:,NOISE],return_path=True)
        delayed_other=world.step(s,p,a,torch.zeros(4,3),c,previous+.1,previous2-.1,s[:,NOISE],return_path=True)
        assert equal(delayed[-1],delayed_other[-1])
        # Endpoint reward uses the current action, without reconstructing delayed execution.
        assert torch.equal(delayed[4][...,22:28],delayed_other[4][...,22:28])
        buffer=synthetic_buffer();batch=buffer.sample(8,8);modified=copy.deepcopy(batch)
        modified['previous'].fill_(float('nan'));modified['previous_previous'].fill_(float('nan'))
        world.observe(batch);normal=copy.deepcopy(world.state_dict())
        world.load_state_dict(normal);world.observe(batch);expected=copy.deepcopy(world.state_dict())
        world.load_state_dict(normal);world.observe(modified)
        assert equal(world.state_dict(),expected)
        world.load_state_dict(normal)
        altered=copy.deepcopy(batch);altered['previous']+=3;altered['previous_previous']-=7
        loss,_=learner.world_loss(batch);other,_=learner.world_loss(altered)
        torch.testing.assert_close(loss,other,atol=0,rtol=0)
        loss.backward();assert all(v.grad is None or torch.isfinite(v.grad).all() for v in world.parameters())
        rejected=[]
        def rejects(path):
            before={n:copy.deepcopy(getattr(learner,n).state_dict()) for n in ('actor','world','critic','opt_actor','opt_encoder','opt_world','opt_critic')}
            rng=torch.get_rng_state().clone()
            try:learner.load(path,command)
            except ValueError as e:rejected.append(str(e))
            else:raise AssertionError('Incompatible world checkpoint accepted')
            assert all(equal(before[n],getattr(learner,n).state_dict()) for n in before)
            assert torch.equal(rng,torch.get_rng_state())
        rejects(args.parent)
        spoof=copy.deepcopy(old);spoof['algorithm_contract']=ALGORITHM_CONTRACT
        spoof['config']['world_loss_recipe']=copy.deepcopy(WORLD_LOSS_RECIPE)
        spoof['config']['alternating_recipe']=copy.deepcopy(ALTERNATING_RECIPE)
        spoof_path=args.output/'incompatible-shape-fixture.pt';torch.save(spoof,spoof_path);rejects(spoof_path)
        config=copy.deepcopy(old['config']);config.update(world_loss_recipe=copy.deepcopy(WORLD_LOSS_RECIPE),alternating_recipe=copy.deepcopy(ALTERNATING_RECIPE),initialization=transfer)
        new_path=args.output/'zero-update-roundtrip.pt'
        learner.save(new_path,command,config=config,iteration=0,transitions=0,world_updates=0)
        restored=Learner('cpu',actor_lr=3e-5);restored.load(new_path,command,expected_config=config)
        assert all(equal(getattr(learner,n).state_dict(),getattr(restored,n).state_dict()) for n in ('actor','world','critic','opt_actor','opt_encoder','opt_world','opt_critic'))
        frozen=copy.deepcopy(learner.world.state_dict())
        learner.load(args.parent,command,inference=True)
        assert equal(learner.actor.state_dict(),old['actor']) and equal(learner.world.state_dict(),frozen)
        assert learner.optimizer_update_counts()==dict(world=0,encoder=0,actor=0,critic=0)
        assert sha(args.parent)==source_sha
        report=dict(passed=True,algorithm_contract=ALGORITHM_CONTRACT,world_input_dim=129,output_dim=46,
            history_inputs_removed=12,path_history_invariant_zero_and_nonzero_delay=True,
            path_history_gradient_absent=True,current_action_gradient_finite_nonzero=True,
            normalization_ignores_nan_history=True,world_loss_history_invariant=True,
            analytic_endpoint_PD_current_action_only=True,legacy_full_resume_rejected_before_mutation=True,
            spoofed_contract_wrong_shape_rejected_before_mutation=True,rejection_messages=rejected,
            legacy_actor_transfer_and_inference_bitwise_equal=True,new_checkpoint_roundtrip_equal=True,
            optimizer_updates=0,simulator_steps=0,parent_sha256=source_sha,
            source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'mjlab_training/src/ct_mjlab/supermimic/motion.py',ROOT/'mjlab_training/src/ct_mjlab/supermimic/learner.py',Path(__file__)]},
            scope='CPU tensors/backward/save-restore checks only; no training, physical behavior or hardware acceptance')
        if args.integration:
            from ct_mjlab.envs import task_registry
            from ct_mjlab.supermimic.__main__ import collect
            from ct_mjlab.supermimic.buffer import ReplayBuffer
            from scripts.agent.supermimic.record_supermimic_physical_prediction import ObservedWalkRewardState
            cfg,train=task_registry.get_cfgs('supermimic',play=True)
            env,_=task_registry.make_env('supermimic',env_cfg=cfg,train_cfg=train,num_envs=12,seed=43,device='cuda:0')
            try:
                raw=env.unwrapped;raw._split_walk_rewards=ObservedWalkRewardState(raw)
                l=Learner('cuda:0',actor_lr=3e-5)
                l.init_actor(args.parent,raw.command_manager.get_term('standup'),task='chuanliantui_walk')
                actor_before=copy.deepcopy(l.actor.state_dict());b=ReplayBuffer(24,12,'cuda:0');obs=env.get_observations()
                for _ in range(16):obs,_,_=collect(env,l,b,obs,exploration=0.)
                sample=b.sample(8,8);l.world.observe(sample)
                assert l.world.inputs(sample['state'],sample['parameters'],sample['action']).shape==(8,8,129)
                loss,_=l.world_loss(sample);loss.backward()
                assert torch.isfinite(loss) and all(v.grad is None or torch.isfinite(v.grad).all() for v in l.world.parameters())
                assert equal(actor_before,l.actor.state_dict())
                assert l.optimizer_update_counts()==dict(world=0,encoder=0,actor=0,critic=0)
                report['integration']=dict(transitions=192,physics_substeps=960,world_input_dim=129,world_loss_finite=True,backward_finite=True,actor_frozen=True,optimizer_updates=0,scope='Finite interface/data/backward check; not behavior acceptance')
                report['simulator_steps']=960
            finally:env.close()
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))

    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('No training allowed')):
        main()


def check_supermimic_v11_world_only():
    """Read-only CPU evidence audit for frozen-actor V11 world fitting, never training."""
    # Adapted from check_supermimic_world_only.py; original SHA256 79c69b2f9a1cdb698ec9db78c16c3d193eb611eee8f58ee4f654aa9583a3e7d4
    from datetime import datetime,timezone
    import os
    import re
    from types import SimpleNamespace

    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch

    from scripts.agent.supermimic import check_supermimic_training as formal
    from ct_mjlab.supermimic.learner import ALGORITHM_CONTRACT, WORLD_LOSS_RECIPE
    from ct_mjlab.supermimic.state import STATE_DIM,PARAM_DIM,PHYS_DIM,SUBSTEPS,SOLREF
    from ct_mjlab.envs.chuanliantui.standup_randomization import restitution_to_solref

    ROOT=Path(__file__).resolve().parents[3]
    PARENT=ROOT/'logs/mjlab/chuanliantui_supermimic_walk/20261031_v7_worldfit4_actortransfer3600/checkpoint_000615.pt'
    PARENT_SHA='50ee90a69e6f58344898277a77ff850d2504dbda31dd3ff4b8beb6473ef5105f'
    V10='chuanliantui-supermimic-canonical-physics-contact-kb-fixed-scale-nominal-mix-v10'
    V11='chuanliantui-supermimic-canonical-physics-fixed-support-scale-robust-wheel-angle-v11'
    RECIPE=dict(num_envs=128,seed=42,horizon=24,window=8,batch=128,buffer_steps=512,
                policy_warmup_updates=1000000000,actor_lr=3e-5)
    FROZEN_OPTS=('opt_actor','opt_encoder','opt_critic')


    def bitwise(first,second):
        if isinstance(first,torch.Tensor):
            return (isinstance(second,torch.Tensor) and first.dtype==second.dtype and first.shape==second.shape
                and first.detach().cpu().contiguous().numpy().tobytes()==second.detach().cpu().contiguous().numpy().tobytes())
        if isinstance(first,dict):
            return isinstance(second,dict) and first.keys()==second.keys() and all(bitwise(first[k],second[k]) for k in first)
        if isinstance(first,(tuple,list)):
            return isinstance(second,type(first)) and len(first)==len(second) and all(bitwise(a,b) for a,b in zip(first,second))
        return type(first)==type(second) and first==second


    def state_digest(state):
        digest=hashlib.sha256()
        for name,value in sorted(state.items()):
            digest.update(name.encode());digest.update(str(value.dtype).encode());digest.update(str(tuple(value.shape)).encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()


    def physics_checks(physics,initial,config,check):
        check('initial_physics_schema',physics['schema']=='supermimic-initial-physics-v1')
        check('initial_physics_identity',physics['algorithm_contract']==V11 and physics['task']==config['task']
            and physics['seed']==42 and physics['num_envs']==128 and physics['policy_dt_s']==.01 and physics['physics_dt_s']==.002)
        state,params=physics['state'],physics['parameters']
        check('initial_physics_shapes',state.shape==(128,STATE_DIM) and params.shape==(128,PARAM_DIM)
            and state.dtype==params.dtype==torch.float32 and state.device.type==params.device.type=='cpu')
        check('initial_physics_finite',not formal.finite_tree(physics),formal.finite_tree(physics))
        ids=torch.arange(128);expected_nominal=ids[ids%4==0]
        train,validation=ids[ids%10!=0],ids[ids%10==0]
        check('actual_replay_partition_ids',bitwise(physics['train_env_ids'],train) and bitwise(physics['validation_env_ids'],validation))
        geoms,solref,default=(physics[k] for k in ('robot_collision_geom_ids','robot_collision_solref','default_robot_collision_solref'))
        check('actual_collision_material_shapes',geoms.ndim==1 and len(geoms)>0 and geoms.dtype==torch.long
            and solref.shape==(128,len(geoms),2) and default.shape==(len(geoms),2))
        nominal=solref.new_tensor([.02,1.])
        check('actual_compiled_default_contact',torch.equal(default,nominal.expand_as(default)))
        check('all_robot_geometries_share_recorded_solref',torch.equal(solref,params[:,None,SOLREF].expand_as(solref)))
        observed=(solref==default[None]).all(dim=(-1,-2)).nonzero().flatten()
        check('actual_nominal_ids_exact_mod4',bitwise(observed,expected_nominal) and bitwise(physics['nominal_contact_env_ids'],observed))
        random_ids=ids[ids%4!=0];original=restitution_to_solref(physics['original_restitution'])
        check('original_restitution_range',physics['original_restitution'].shape==(128,)
            and ((physics['original_restitution']>=.6)&(physics['original_restitution']<=1.)).all())
        reference_error=float((params[random_ids,SOLREF]-original[random_ids]).abs().max())
        check('other_96_materials_match_original_randomization',
            (params[random_ids,SOLREF.start]==10000.*-1).all()
            and torch.isclose(params[random_ids,SOLREF],original[random_ids],atol=1e-5,rtol=1e-6).all(),
            dict(max_abs_error=reference_error,absolute_tolerance=1e-5,relative_tolerance=1e-6,
                 reason='Original GPU log/sqrt reference is recomputed on CPU; raw recorded values are unchanged.'))
        check('snapshot_contact_recipe_and_assumptions',physics['contact_training_recipe']==config['contact_training_recipe']
            and physics['contact_encoding_assumptions']==config['contact_encoding_assumptions'])
        check('capture_did_not_step_or_change_state',physics['state_and_parameters_unchanged_during_capture'] is True
            and physics['common_step_counter_before']==physics['common_step_counter_after'])
        check('capture_rng_bitwise_unchanged',physics['rng_unchanged_during_capture'] is True
            and bitwise(physics['torch_rng_before'],physics['torch_rng_after'])
            and bitwise(physics['cuda_rng_before'],physics['cuda_rng_after']))
        check('initial_checkpoint_rng_follows_capture',bitwise(physics['torch_rng_after'],initial['torch_rng'])
            and bitwise(physics['cuda_rng_after'],initial['cuda_rng']))
        nominal_set=set(observed.tolist())
        return dict(nominal_solref_environments=len(observed),original_direct_environments=len(random_ids),
            nominal_environment_ids=observed.tolist(),original_direct_environment_ids=random_ids.tolist(),
            train=dict(total=len(train),nominal=sum(i in nominal_set for i in train.tolist()),original_direct=sum(i not in nominal_set for i in train.tolist())),
            validation=dict(total=len(validation),nominal=sum(i in nominal_set for i in validation.tolist()),original_direct=sum(i not in nominal_set for i in validation.tolist())),
            scope='Nominal SOLREF only; all other original physical randomization remains active. Random replay batches need not contain exactly25% nominal samples.')


    def recipe_checks(config,check):
        check('v11_current_algorithm_contract',ALGORITHM_CONTRACT==V11)
        check('v11_world_only_recipe',all(config.get(k)==v for k,v in RECIPE.items()))
        check('v11_fixed_world_loss_recipe',config.get('world_loss_recipe')==WORLD_LOSS_RECIPE)


    def audit(args,report):
        checks=report['checks']
        def check(name,passed,detail=None):checks.append(dict(name=name,passed=bool(passed),detail=detail))
        run=args.run.resolve();config=json.loads((run/'config.json').read_text())
        recipe_checks(config,check)
        check('no_full_resume',config.get('resume') is None)
        check('parent_path_matches_config',Path(config['init_actor']).resolve()==args.parent_actor.resolve())
        protected={str(path):formal.sha256(path) for path in (args.parent_actor,run/'config.json',run/'initial_physics.pt',args.budget_record)}
        check('fixed_sm615_parent_sha256',protected[str(args.parent_actor)]==PARENT_SHA)
        parent=formal.load_checkpoint(args.parent_actor);initial=formal.load_checkpoint(run/'initial.pt')
        check('initial_full_actor_bitwise_sm615',bitwise(initial['actor'],parent['actor']))
        check('initial_world_and_value_cold_norms',all(float(initial[name][key])==0 for name,key in
            (('world','in_norm.count'),('world','delta_norm.count'),('critic','norm.count'))))
        check('initial_four_optimizers_empty',all(not initial[name]['state'] and formal.optimizer_steps(initial[name])==0 for name in formal.OPTIMIZERS))
        check('initial_world_counter_zero',initial['world_updates']==0 and initial['iteration']==0 and initial['transitions']==0)
        check('initial_physics_file_hash_matches_config',config.get('initial_physics_sha256')==protected[str(run/'initial_physics.pt')])
        physics=formal.load_checkpoint(run/'initial_physics.pt')
        report['actual_materials']=physics_checks(physics,initial,config,check)
        budget=json.loads(args.budget_record.read_text())
        check('budget_recipe_matches',budget['algorithm_contract']==V11
            and budget['world_loss_recipe']==WORLD_LOSS_RECIPE
            and budget['midpoint_threshold_s']==400
            and (ROOT/budget['actor_source']).resolve()==args.parent_actor.resolve()
            and budget['recipe']==RECIPE and budget['world_steps_per_update']==4
            and budget['training_loop_target_s']==config['seconds'] and budget['world_learning_rate']==.0003
            and budget['training_exploration_std']==.2)
        start=datetime.fromisoformat(budget['started_at_utc']);deadline=datetime.fromisoformat(budget['deadline_utc'])
        check('explicit_total_budget_timeline',(deadline-start).total_seconds()==budget['total_wall_clock_budget_s']==1800
            and budget['minimum_post_training_reserve_s']>=300)
        report['budget']=dict(path=str(args.budget_record.resolve()),sha256=formal.sha256(args.budget_record),contents=budget,
            scope='This audit covers fitting evidence; external capture/scoring receipts must separately finish inside the same total deadline.')
        lines=(run/'metrics.jsonl').read_bytes().splitlines(keepends=True)
        if args.startup and lines and not lines[-1].endswith(b'\n'):lines=lines[:-1]
        metrics=[json.loads(line) for line in lines if line.strip()]
        by_iteration={row['iteration']:row for row in metrics}
        candidates=sorted(run.glob('checkpoint_*.pt'),key=lambda p:int(p.stem.split('_')[1]))
        requested=args.checkpoint.resolve() if args.checkpoint else (run/'final.pt' if (run/'final.pt').is_file() else candidates[-1] if candidates else run/'initial.pt')
        check('selected_checkpoint_in_this_run',requested.parent==run and (requested.name in ('initial.pt','final.pt')
            or re.fullmatch(r'checkpoint_\d+\.pt',requested.name) is not None))
        if requested.name.startswith('checkpoint_') and args.checkpoint is not None:
            if args.selection_seconds is None:raise ValueError('--selection-seconds is required for a numbered selection')
            check('declared_midpoint_400_seconds',args.selection_seconds==budget['midpoint_threshold_s']==400)
            eligible=[p for p in candidates if by_iteration.get(int(p.stem.split('_')[1]),{}).get('elapsed_s',-1)>=args.selection_seconds]
            check('first_published_checkpoint_at_declared_time',bool(eligible) and eligible[0].resolve()==requested)
        selected_paths=[('initial',run/'initial.pt'),('selected',requested)]
        if (run/'final.pt').is_file() and requested.name!='final.pt':selected_paths.append(('final',run/'final.pt'))
        report['checkpoints']=[]
        for label,path in selected_paths:
            saved=initial if label=='initial' else formal.load_checkpoint(path)
            protected[str(path)]=formal.sha256(path)
            check(label+'_v11_config_identity',saved['algorithm_contract']==V11 and saved['config']==config
                and saved['asset_sha256']==initial['asset_sha256'] and saved['infos']==initial['infos'])
            check(label+'_all_networks_and_optimizers_finite',not formal.finite_tree({n:saved[n] for n in formal.NETWORKS+formal.OPTIMIZERS}))
            check(label+'_full_actor_bitwise_initial_and_sm615',bitwise(saved['actor'],initial['actor']) and bitwise(saved['actor'],parent['actor']))
            check(label+'_complete_critic_including_norm_bitwise_initial',bitwise(saved['critic'],initial['critic']))
            check(label+'_three_frozen_optimizers_bitwise_empty',all(not saved[n]['state'] and formal.optimizer_steps(saved[n])==0
                and bitwise(saved[n],initial[n]) for n in FROZEN_OPTS))
            steps=formal.optimizer_steps(saved['opt_world']);world_updates=saved['world_updates']
            check(label+'_actual_world_adam_steps',steps==world_updates and type(world_updates) is int
                and 0<=world_updates<RECIPE['policy_warmup_updates'] and world_updates%4==0)
            changed=formal.parameter_change(initial['world'],saved['world'])
            check(label+'_world_weights_change_iff_real_steps',bool(changed['changed_tensors'])==bool(steps))
            count=float(saved['world']['in_norm.count']);delta_count=float(saved['world']['delta_norm.count'])
            check(label+'_world_norm_counts_five_substeps',math.isfinite(count) and count>=0 and delta_count==SUBSTEPS*count
                and (count>0)==(steps>0))
            check(label+'_world_norm_state_changed_iff_real_steps',
                (not bitwise({k:v for k,v in saved['world'].items() if k.startswith(('in_norm.','delta_norm.'))},
                             {k:v for k,v in initial['world'].items() if k.startswith(('in_norm.','delta_norm.'))}))==bool(steps))
            if saved['iteration']>0:
                row=by_iteration.get(saved['iteration'])
                check(label+'_published_metric_counters',row is not None and row['world_updates']==world_updates
                    and row['transitions']==saved['transitions'] and row['updates_this_run']*4==world_updates)
            else:row=None
            report['checkpoints'].append(dict(label=label,path=str(path),sha256=protected[str(path)],iteration=saved['iteration'],
                transitions=saved['transitions'],world_updates=world_updates,optimizer_steps=dict(world=steps,encoder=0,actor=0,critic=0),
                world_input_norm_count=count,world_delta_norm_count=delta_count,world_parameter_change=changed,
                actor_state_sha256=state_digest(saved['actor']),critic_state_sha256=state_digest(saved['critic']),
                matching_metric=row))
        check('no_policy_metrics_anywhere',not any(set(row)&{'actor','critic','actor_grad','imagination_eligible_fraction'} for row in metrics))
        # Reuse the V11-aware comprehensive auditor for source99, task/XML, counters, provenance and actual exit.
        base=dict(checks=[])
        formal.audit(SimpleNamespace(run=run,startup=args.startup,exit_record=args.exit_record),base)
        report['formal_training_audit']=base
        check('formal_training_audit_all_passed',base['all_checks_passed'],[c['name'] for c in base['checks'] if not c['passed']])
        check('exact_99_training_sources',base['source']['archived_file_count']==99)
        if not args.startup:
            check('completed_requires_real_final',(run/'final.pt').is_file() and base['completion_verified'])
            receipt=json.loads(args.exit_record.read_text())
            finish=datetime.fromisoformat(receipt['finished_at'])
            check('real_training_inside_total_budget',datetime.fromisoformat(receipt['started_at'])>=start and finish<=deadline)
            reserve=(deadline-finish).total_seconds()
            check('actual_post_training_reserve_at_least_300s',reserve>=budget['minimum_post_training_reserve_s'])
            report['budget']['post_training_remaining_s']=reserve
            protected[str(args.exit_record)]=formal.sha256(args.exit_record)
        for path,sha in protected.items():check('immutable_'+Path(path).name,formal.sha256(path)==sha)
        report['protected_file_sha256']=protected
        report['all_checks_passed']=all(row['passed'] for row in checks)
        report['completion_verified']=bool(not args.startup and report['all_checks_passed'])
        report['status']=('world_only_startup_frozen_evidence_verified' if args.startup else 'world_only_training_completed_actor_value_frozen') if report['all_checks_passed'] else 'world_only_evidence_rejected'


    def selfcheck():
        from unittest.mock import patch
        from ct_mjlab.supermimic import __main__ as entry
        from ct_mjlab.supermimic.buffer import ReplayBuffer
        ids=torch.arange(128);geoms=torch.tensor([1,2]);default=torch.tensor([[.02,1.]]).expand(3,-1).clone()
        restitution=torch.full((128,),.8);solref=restitution_to_solref(restitution)[:,None].expand(-1,3,-1).clone()
        solref[ids[::4,None],geoms[None,:]]=default[geoms][None]
        state=torch.zeros(128,STATE_DIM);params=torch.zeros(128,PARAM_DIM);params[:,SOLREF]=solref[:,1]
        proof=dict(fixture='synthetic_only')
        raw=SimpleNamespace(num_envs=128,common_step_counter=0,step_dt=.01,physics_dt=.002,
            _standup_randomization=SimpleNamespace(collision_geom_ids=geoms,restitution=restitution),
            _supermimic_contact_encoding=proof,sim=SimpleNamespace(model=SimpleNamespace(geom_solref=solref),get_default_field=lambda _name:default))
        buffer=ReplayBuffer(1,128,'cpu')
        with patch.object(entry,'capture_state',return_value=state.clone()),patch.object(entry,'capture_parameters',return_value=params.clone()):
            physics=entry.capture_initial_physics(raw,buffer,task='chuanliantui_walk',seed=42)
        initial=dict(torch_rng=physics['torch_rng_after'],cuda_rng=physics['cuda_rng_after'])
        config=dict(RECIPE,task='chuanliantui_walk',world_loss_recipe=WORLD_LOSS_RECIPE.copy(),
            contact_training_recipe=entry.CONTACT_TRAINING_RECIPE.copy(),contact_encoding_assumptions=proof)
        rows=[]
        recipe_checks(config,lambda name,passed,detail=None:rows.append((name,bool(passed))))
        materials=physics_checks(physics,initial,config,lambda name,passed,detail=None:rows.append((name,bool(passed))))
        assert all(value for _,value in rows),rows
        assert materials['train']==dict(total=115,nominal=25,original_direct=90)
        assert materials['validation']==dict(total=13,nominal=7,original_direct=6)
        assert not bitwise(torch.tensor([-0.]),torch.tensor([0.]))
        corrupted=dict(physics,nominal_contact_env_ids=ids[1::4])
        bad=[];physics_checks(corrupted,initial,config,lambda name,passed,detail=None:bad.append((name,bool(passed))))
        assert ('actual_nominal_ids_exact_mod4',False) in bad
        old_physics=dict(physics,algorithm_contract=V10)
        old_rows=[];physics_checks(old_physics,initial,config,lambda name,passed,detail=None:old_rows.append((name,bool(passed))))
        assert ('initial_physics_identity',False) in old_rows
        missing=dict(config);missing.pop('world_loss_recipe')
        tampered=dict(config,world_loss_recipe=dict(WORLD_LOSS_RECIPE,wheel_vertical_force_scale_N=10.))
        for invalid in (missing,tampered):
            failures=[];recipe_checks(invalid,lambda name,passed,detail=None:failures.append((name,bool(passed))))
            assert ('v11_fixed_world_loss_recipe',False) in failures
        return dict(synthetic=True,actual_training_evidence=False,checks=len(rows),capture_helper_zero_rng_and_state_mutation=True,
            actual_helper_tested_without_simulator=True,material_ids_and_partitions_checked=True,wrong_ids_rejected=True,
            signed_zero_bitwise_difference_detected=True,v10_physics_contract_rejected=True,
            missing_world_loss_recipe_rejected=True,tampered_world_loss_recipe_rejected=True,
            optimizer_steps=0,physics_steps=0)


    def main():
        parser=argparse.ArgumentParser(description=check_supermimic_v11_world_only.__doc__)
        parser.add_argument('--run',type=Path);parser.add_argument('--checkpoint',type=Path)
        parser.add_argument('--selection-seconds',type=float);parser.add_argument('--parent-actor',type=Path,default=PARENT)
        parser.add_argument('--budget-record',type=Path);parser.add_argument('--exit-record',type=Path)
        parser.add_argument('--startup',action='store_true');parser.add_argument('--selfcheck',action='store_true')
        parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
        if args.output.exists():raise FileExistsError(args.output)
        if not args.selfcheck and (args.run is None or args.budget_record is None or not args.startup and args.exit_record is None):
            parser.error('--run and --budget-record required; completed audit also requires --exit-record')
        torch.set_num_threads(1)
        report=dict(algorithm_contract=ALGORITHM_CONTRACT,world_loss_recipe=WORLD_LOSS_RECIPE.copy(),
            original_v10_checker_sha256='79c69b2f9a1cdb698ec9db78c16c3d193eb611eee8f58ee4f654aa9583a3e7d4',
            checker_sha256=formal.sha256(__file__),formal_checker_sha256=formal.sha256(formal.__file__),
            audited_at_utc=datetime.now(timezone.utc).isoformat(),checks=[],device='cpu',model_forward_calls=0,
            optimizer_steps_performed=0,simulator_steps_performed=0,
            scope='Frozen-function/fitting provenance evidence only; no prediction accuracy, policy improvement or task acceptance.')
        try:
            if args.selfcheck:report.update(status='synthetic_interface_selfcheck_passed',selfcheck=selfcheck(),all_checks_passed=True,completion_verified=False)
            else:audit(args,report)
        except Exception as error:
            report.update(status='world_only_evidence_rejected',all_checks_passed=False,completion_verified=False,
                error=dict(type=type(error).__name__,message=str(error)))
        report['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(formal.json_safe(report),indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(output=str(args.output),status=report['status'],checks=len(report['checks']),
            failures=[row['name'] for row in report['checks'] if not row['passed']],error=report.get('error'))))
        if not report['all_checks_passed']:raise SystemExit(2)

    main()


def probe_supermimic_contact_encoding():
    """Frozen SOLREF-input sensitivity on already sealed V9 real-action windows.

Replacing a real contact parameter by a training mean is deliberately a false
model input. It tests sensitivity only; it is not a corrected physical model,
a change to the simulator, a new policy evaluation, or evidence of task success.
"""
    from contextlib import ExitStack
    import shutil
    from unittest.mock import patch

    import torch

    from scripts.agent.supermimic import score_supermimic_physical_prediction as score
    from ct_mjlab.supermimic.state import PHYS_DIM, SOLREF
    from ct_mjlab.supermimic.networks import RunningNorm
    from ct_mjlab.supermimic.learner import ALGORITHM_CONTRACT


    @torch.no_grad()
    def main():
        parser = argparse.ArgumentParser(description=probe_supermimic_contact_encoding.__doc__)
        parser.add_argument('--baseline', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args()
        if ALGORITHM_CONTRACT != 'chuanliantui-supermimic-canonical-physics-path-derived-observation-reward-termination-v9':
            raise ValueError('Raw SOLREF mean replacement is V9-only; use the sealed V9 source/tools snapshot. V10 uses fixed physical K/B inputs.')
        torch.set_num_threads(2)
        args.baseline, args.output = args.baseline.resolve(), args.output.resolve()
        baseline_path = args.baseline/'predictions.pt'
        baseline_sha = score.digest(baseline_path)
        baseline_report = json.loads((args.baseline/'score.json').read_text())
        assert baseline_sha == baseline_report['predictions_sha256']
        artifact = torch.load(baseline_path, map_location='cpu', weights_only=False)
        current = score.current_training_sources()
        expected = score.contracts(score.command_cfg('walk'))
        args.output.mkdir(parents=True, exist_ok=False)
        sources = {}
        for script in (Path(__file__).resolve(), Path(score.__file__).resolve()):
            relative = str(script.relative_to(score.ROOT))
            target = args.output/'snapshot'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(script, target)
            sources[relative] = score.digest(script)
        score.write(args.output/'script-sha256.json', sources)
        predictions, world_proofs = [], []
        parameter_copies = [w['truth']['parameters'].clone() for w in artifact['windows']]
        with ExitStack() as guards:
            guards.enter_context(patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No probe optimizer')))
            guards.enter_context(patch.object(RunningNorm, 'update', side_effect=AssertionError('No probe normalization update')))
            for index, proof in enumerate(artifact['worlds']):
                label = ('midpoint', 'final')[index]
                model = score.load_world(label, Path(proof['checkpoint']), current, expected)
                assert model['proof']['checkpoint_sha256'] == proof['checkpoint_sha256']
                world = model['world']
                for recording, original in enumerate(artifact['windows']):
                    for variant in ('solref_first_to_training_mean', 'solref_both_to_training_mean'):
                        parameters = original['truth']['parameters'].clone()
                        end = SOLREF.start+1 if variant == 'solref_first_to_training_mean' else SOLREF.stop
                        values = world.in_norm.mean[PHYS_DIM+SOLREF.start:PHYS_DIM+end]
                        parameters[..., SOLREF.start:end] = values
                        torch.testing.assert_close(parameters[..., :SOLREF.start],
                            original['truth']['parameters'][..., :SOLREF.start], atol=0, rtol=0)
                        torch.testing.assert_close(parameters[..., end:],
                            original['truth']['parameters'][..., end:], atol=0, rtol=0)
                        windows = dict(original, truth=dict(original['truth'], parameters=parameters))
                        predicted = score.predict(world, windows, 64)
                        predictions.append(dict(world_label=label, recording_index=recording,
                            variant=variant, replaced_parameter_indices=list(range(SOLREF.start, end)),
                            replacement_values=values.tolist(), tensors=predicted))
                model['proof']['world_state_sha256_after'] = score.state_digest(world)
                assert model['proof']['world_state_sha256_after'] == model['proof']['world_state_sha256_before']
                assert score.digest(Path(proof['checkpoint'])) == proof['checkpoint_sha256']
                world_proofs.append(model['proof'])
        sealed = args.output/'predictions.pt'
        torch.save(dict(baseline_path=str(baseline_path), baseline_sha256=baseline_sha,
            predictions=predictions, worlds=world_proofs, scope=probe_supermimic_contact_encoding.__doc__), sealed)
        sealed_sha = score.digest(sealed)
        del predictions
        replay = torch.load(sealed, map_location='cpu', weights_only=False)
        results = []
        for item in replay['predictions']:
            # The labels, masses, windows and masks always remain the real ones.
            windows = artifact['windows'][item['recording_index']]
            summary = score.summarize(item['tensors'], windows)
            results.append(dict(world_label=item['world_label'], recording_index=item['recording_index'],
                variant=item['variant'], replaced_parameter_indices=item['replaced_parameter_indices'],
                replacement_values=item['replacement_values'], groups=summary['groups'],
                curve_24_policy_steps=summary['curve_24_policy_steps']))
        for original, before in zip(artifact['windows'], parameter_copies):
            assert torch.equal(original['truth']['parameters'], before)
        assert score.digest(baseline_path) == baseline_sha
        assert score.digest(sealed) == sealed_sha
        assert score.current_training_sources() == current
        for relative, sha in sources.items():
            assert score.digest(score.ROOT/relative) == sha
        result = dict(scope=probe_supermimic_contact_encoding.__doc__, optimizer_steps=0, normalization_updates=0, simulator_steps=0,
            baseline=str(args.baseline), baseline_predictions_sha256=baseline_sha,
            original_recordings_unchanged=True, model_states_unchanged=True,
            probe_predictions_sha256=sealed_sha, worlds=world_proofs, results=results,
            source_sha256=sources,
            warning='False contact parameters are supplied only to the model; never treat these numbers as corrected nominal prediction or behavior acceptance.')
        score.write(args.output/'probe.json', result)
        print(json.dumps(dict(output=str(args.output), pairs=len(results),
            predictions_sha256=sealed_sha, optimizer_steps=0, simulator_steps=0)))

    main()
