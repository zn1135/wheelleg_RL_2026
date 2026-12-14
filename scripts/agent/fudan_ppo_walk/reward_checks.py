"""fudan_ppo_walk / reward checks. Run with python -m scripts.agent fudan_ppo_walk <action>."""
import argparse
import json
from pathlib import Path


def check_antishake_10hz():
    """Zero-update CUDA validation for the opt-in Walk gyro perturbation."""
    import gc
    from unittest.mock import patch

    import numpy as np
    import torch

    from ct_mjlab.envs import task_registry
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale, dr_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.roll_antishake import configure

    TASK = 'fudan_ppo_walk'
    N = 16
    DEVICE = 'cuda:0'


    def make(enabled=False, play=False, scale=1.):
        torch.manual_seed(39843)
        cfg, _ = task_registry.get_cfgs(TASK)
        configure_dr_scale(cfg, scale)
        configure(cfg, enabled)
        e, _ = task_registry.make_env(TASK, env_cfg=cfg, play=play, num_envs=N, seed=39843, device=DEVICE)
        return e


    def obs_pair(e):
        """Compare paths with the same legacy white-noise sample."""
        rng = torch.cuda.get_rng_state()
        observed,critic = e.observations()
        original_history = e._history_frame
        perturbation = vars(e).pop('_roll_antishake')
        torch.cuda.set_rng_state(rng)
        try:
            baseline,other_critic = e.observations()
        finally:
            e._roll_antishake = perturbation
            e._history_frame = original_history
        assert torch.equal(observed[:,1:],baseline[:,1:]) and torch.equal(critic,other_critic)
        delta = observed[:,0]-baseline[:,0]
        expected = perturbation.value(e.total_steps,e.dt)*e.cfg.normalization.angular_velocity
        torch.testing.assert_close(delta,expected,atol=2e-7,rtol=0.)
        return delta


    @torch.inference_mode()
    def check():
        disabled = {}
        vanilla,_ = task_registry.get_cfgs(TASK)
        false_config,_ = task_registry.get_cfgs(TASK)
        configure(false_config,False)
        assert dr_record(vanilla)==dr_record(false_config) and vanilla.rewards.scales==false_config.rewards.scales
        for name,flags in [('flag_off',{}),('play',dict(enabled=True,play=True)),('dr_zero',dict(enabled=True,scale=0.))]:
            e=make(**flags)
            try:
                assert not hasattr(e,'_roll_antishake') and 'walk_antishake_10hz' not in dr_record(e.cfg)
                obs,critic,h=e.reset()
                assert all(torch.isfinite(x).all() for x in (obs,critic,h))
                if name=='dr_zero':
                    assert all(e.cfg.rewards.scales[k]==vanilla.rewards.scales[k] for k in ('action_rate','action_smooth'))
                disabled[name]=dict(active=False,phase_state_allocated=False,finite=True)
            finally:
                e.close()
                gc.collect()
        for task in ('fudan_ppo_step','fudan_ppo_jump','smp','supermimic'):
            assert not getattr(task_registry.get_cfgs(task)[0],'walk_antishake_10hz',False)
        e=make(enabled=True)
        try:
            e.reset()
            p=e._roll_antishake
            age=e.total_steps
            measured=[]
            for offset in range(400):
                e.total_steps=age+offset
                measured.append(obs_pair(e).clone())
            e.total_steps=age
            v=torch.stack(measured).cpu().numpy()
            active=p.amplitude.cpu().numpy()>0.
            freq=np.fft.rfftfreq(len(v),e.dt)
            power=abs(np.fft.rfft((v-v.mean(0))*np.hanning(len(v))[:,None],axis=0))**2
            peaks=freq[power[:,active].argmax(0)]
            assert active.any() and not active.all() and ((peaks>=8)&(peaks<=12)).all()
            assert not v[:,~active].any()
            peer=[a[1:].clone() for a in (p.frequency,p.amplitude,p.phase,p.start_step)]
            before=p.frequency[0].clone()
            e.reset_idx(torch.tensor([0],device=DEVICE))
            assert not torch.equal(before,p.frequency[0])
            assert all(torch.equal(b,a[1:]) for a,b in zip((p.frequency,p.amplitude,p.phase,p.start_step),peer))
            assert p.start_step[0]==e.total_steps
            generator=torch.Generator(device=DEVICE).manual_seed(11963)
            assert e.cfg.rewards.scales['action_rate']==1.5*vanilla.rewards.scales['action_rate']
            for _ in range(50):
                u=torch.rand((N,6),generator=generator,device=DEVICE)*.4-.2
                obs,critic,r,_,_,history=e.step(u)
                assert all(torch.isfinite(x).all() for x in (obs,critic,r,history))
                assert torch.equal(obs,history[:,-25:])
                assert not e.env.sim.wp_data.overflow.numpy().any()
            return dict(passed=True,optimizer_updates=0,num_envs=N,policy_steps=50,capacity_overflows=0,
                        nonfinite=0,disabled=disabled,enabled_recipe=dr_record(e.cfg)['walk_antishake_10hz'],
                        measured_peaks_hz=peaks.tolist(),active_initial_envs=int(active.sum()),
                        actor_gyro_only=True,critic_and_peer_reset_untouched=True,history_last_frame_matches=True)
        finally:
            e.close()

    parser=argparse.ArgumentParser(check_antishake_10hz.__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    with patch('torch.optim.Adam.step',side_effect=AssertionError('Checks never update optimizers')):
        result=check()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def check_fall_termination():
    """Check immediate fallen-episode failure through the real task step; no physics."""
    from contextlib import ExitStack
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import section_dict
    from .reset_v2_fixture import fixture

    parser = argparse.ArgumentParser(check_fall_termination.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = {}
    def verify(name, value):
        checks[name] = bool(value)
        assert checks[name], name
    def forbidden(*a, **kw):
        raise AssertionError('No integration, network forward or update')
    with ExitStack() as stack:
        for name in ('mujoco.mj_step', 'mjlab.envs.ManagerBasedRlEnv.step', 'torch.nn.Linear.forward', 'torch.optim.Adam.step'):
            stack.enter_context(patch(name, side_effect=forbidden))
        env = fixture()
        env.cfg.env = SimpleNamespace(**section_dict(env.cfg.env))
        env.cfg.env.fail_ticks = 0
        env.robot.data.projected_gravity_b[0] = torch.tensor([1., 0., 0.])
        _, _, _, done, info, _ = env.step(torch.zeros(env.num_envs, 6), auto_reset=False, resample=False)
        verify('same_gravity_threshold', env.cfg.env.terminal_gravity_z == -.1)
        verify('fallen_only_immediate_failure', done.tolist() == [True, False, False, False])
        verify('failure_not_timeout_bootstrap', not info['time_outs'].any())
        env.step(torch.zeros(env.num_envs, 6), auto_reset=True, resample=False)
        verify('only_fallen_environment_reset', env.reset_calls[-1].tolist() == [0])
        env.env.sim.data.qvel[1, 0] = float('nan')
        try:
            env.step(torch.zeros(env.num_envs, 6), resample=False)
        except FloatingPointError:
            stopped = True
        else:
            stopped = False
        verify('nonfinite_guard_remains_error', stopped)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(passed=all(checks.values()), checks=checks,
        physics_steps=0, model_forwards=0, optimizer_updates=0), indent=2)+'\n')
    print(json.dumps(checks, indent=2))


def check_height_reward():
    """Check actual reward scaling, input preservation, metadata and precheck gate without training."""
    from contextlib import ExitStack
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import height_reward,posture_reward
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import command_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import record
    from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner
    from ct_mjlab.scripts import train
    from .reset_v2_fixture import fixture

    p=argparse.ArgumentParser(check_height_reward.__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);checks={};profile=height_reward.from_task_config()
    def check(name,value):checks[name]=bool(value);assert checks[name],name
    def forbidden(*args,**kwargs):raise AssertionError('No actual integration, policy forward or optimizer update')
    with ExitStack() as stack,tempfile.TemporaryDirectory() as tmp:
        for name in ('mujoco.mj_step','mjlab.envs.ManagerBasedRlEnv.step','torch.nn.Linear.forward','torch.optim.Adam.step'):
            stack.enter_context(patch(name,side_effect=forbidden))
        check('default_height_scale5_sigma001',profile['scale']==5. and profile['sigma']==.01)
        check('missing_old_metadata_restores_weight1',height_reward.from_record()==height_reward.LEGACY)
        for value in ({**profile,'scale':-1.},{**profile,'sigma':0.}):
            try:height_reward.from_record(value)
            except ValueError:pass
            else:raise AssertionError('Invalid height recipe accepted')
        check('invalid_height_parameters_rejected',True)
        env=fixture(6);env.randomized=False;model=env.env.sim.mj_model.model
        posture_reward.configure(env.cfg,posture_reward.from_task_config());env.posture_reward_profile=posture_reward.from_task_config()
        env.wheel_ids=torch.tensor([model.body(n).id for n in ('lfwheel','rfwheel')])
        env.hip_ids=torch.tensor([model.joint(n).id for n in ('lf0','rf0')])
        env.front_q=torch.tensor([int(model.joint(n).qposadr[0]) for n in ('lf0','lf1','rf0','rf1')])
        env.front_limits=torch.tensor([[-100.,100.]]*4)
        env.env.sim.data.xpos=torch.zeros(6,model.nbody,3);env.env.sim.data.xanchor=torch.zeros(6,model.njnt,3)
        env.commands[:,2]=.26;env.height=env.commands[:,2]+torch.tensor([0.,.01,.05,-.075,-.115,-.155])
        height_reward.configure(env.cfg,None);before_inputs=env.observations();before_history=env._history_frame.clone()
        old_total,old=FudanEnv.reward(env)
        narrow=dict(profile,sigma=.001);height_reward.configure(env.cfg,narrow);_,scaled=FudanEnv.reward(env)
        check('weight_alone_remains_five_times',torch.allclose(scaled['base_height'],5*old['base_height'],atol=1e-9,rtol=1e-6))
        height_reward.configure(env.cfg,profile);new_total,new=FudanEnv.reward(env)
        expected=.05*torch.exp(-(env.height-env.commands[:,2]).square()/.01)
        check('actual_wider_height_reward_matches_formula',torch.allclose(new['base_height'],expected,atol=1e-8,rtol=1e-6))
        check('widening_improves_nonzero_height_errors',new['base_height'][1:].gt(scaled['base_height'][1:]).all())
        check('height_cap_really_increases_to005',torch.isclose(new['base_height'][0],torch.tensor(.05),atol=1e-8))
        check('other16_reward_terms_exactly_unchanged',len(new)==17 and all(torch.equal(v,new[k]) for k,v in old.items() if k!='base_height'))
        check('logged_total_is_sum_of_terms',torch.equal(new_total,torch.stack(list(new.values())).sum(0)))
        check('total_difference_only_from_height',torch.allclose(new_total-old_total,new['base_height']-old['base_height'],atol=1e-8))
        after_inputs=env.observations()
        check('actor_critic_and_history_unchanged',all(torch.equal(x,y) for x,y in zip(before_inputs,after_inputs)) and torch.equal(before_history,env._history_frame))
        check('low_pose_has_measurable_height_reward',.01<float(new['base_height'][4])<.02)
        check('narrow_checkpoint_keeps_original_sigma',height_reward.configure(env.cfg,narrow)==narrow and env.cfg.rewards.height_sigma==.001)
        height_reward.configure(env.cfg,profile)
        env.action.leg_load=None;env.wheel_physics_profile=record('mechanical')
        learner=object.__new__(FudanRunner);learner.env=env;learner.log_dir=Path(tmp)
        learner.policy=SimpleNamespace(state_dict=lambda:{})
        learner.alg=SimpleNamespace(optimizer=SimpleNamespace(state_dict=lambda:{}),extra_optimizer=SimpleNamespace(state_dict=lambda:{}))
        for name in ('iteration','transitions','primary_updates','encoder_updates'):setattr(learner,name,0)
        learner.ppo_config={};learner.partial_update=False;learner.initialization='metadata_check_only';learner.resume_from=None
        saved=torch.load(learner.save('metadata-only.pt'),map_location='cpu',weights_only=False)
        check('actual_checkpoint_save_records_height_recipe',saved['height_reward']==profile and saved['iterations']==0)
        proof=dict(passed=True,reset_contract=RESET_CONTRACT,kind='physical-visible-precheck',num_envs=20,physics_steps=1,
            disturbances=from_task_config().record(),command_sampling=command_config(),posture_reward=posture_reward.from_task_config())
        path=Path(tmp)/'proof.json';path.write_text(json.dumps(proof))
        argv=['--task','fudan_ppo_walk','--num-envs','20','--iterations','1','--precheck',str(path),'--log-dir',str(Path(tmp)/'never-train')]
        class GatePassed(Exception):pass
        with patch.object(train.task_registry,'make_env',side_effect=GatePassed),patch('ct_mjlab.rsl_rl.runners.fudan_on_policy_runner.snapshot'):
            try:train.main(argv)
            except ValueError as exc:check('stale_height_precheck_rejected','height reward' in str(exc))
            else:raise AssertionError('Stale height precheck accepted')
            proof['height_reward']=narrow;path.write_text(json.dumps(proof))
            try:train.main(argv)
            except ValueError as exc:check('same_weight_narrow_precheck_rejected','height reward' in str(exc))
            else:raise AssertionError('Stale narrow precheck accepted')
            proof['height_reward']=profile;path.write_text(json.dumps(proof))
            try:train.main(argv)
            except GatePassed:check('matching_height_precheck_accepted',True)
            else:raise AssertionError('Matching height precheck did not reach environment gate')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    result=dict(passed=all(checks.values()),checks=checks,height_reward=profile,physics_steps=0,policy_forwards=0,optimizer_updates=0,
        scope='Actual reward/input/save/CLI functions with synthetic state; no learned behavior validation')
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


def check_high_yaw_commands():
    """Check actual command resampling on CPU/CUDA; no physics, inference or learning."""
    from contextlib import ExitStack
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import commands as sampling
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg

    p=argparse.ArgumentParser(check_high_yaw_commands.__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);checks={};actual={}
    def verify(name,value):checks[name]=bool(value);assert checks[name],name
    def environment(count,device,cfg=None):
        cfg=FudanWalkCfg() if cfg is None else cfg
        env=SimpleNamespace(cfg=cfg,num_envs=count,device=device,speed_limit=2.,commands=torch.zeros(count,3,device=device))
        sampling.initialize(env);return env
    with ExitStack() as stack:
        for method in ('torch.optim.Adam.step','torch.nn.Linear.forward','mjlab.envs.ManagerBasedRlEnv.step'):
            stack.enter_context(patch(method,side_effect=AssertionError('No physics, inference or learning')))
        cfg=sampling.command_config()
        verify('range_and_rule_recorded',cfg['yaw_range']==[-10.,10.] and cfg['zero_vx_above_yaw']==2.
               and cfg['version']=='fudan-high-yaw-parking-commands-v2')
        for device in ('cpu','cuda:0'):
            env=environment(10000,device);ids=torch.arange(env.num_envs,device=device);torch.manual_seed(721)
            sampling.reset_modes(env,ids);FudanEnv.resample(env,ids)
            regular=env.command_mode==0;high=regular & (env.commands[:,1].abs()>2.)
            low=regular & (env.commands[:,1].abs()<=2.)
            verify(device+'_high_yaw_has_no_vx',env.commands[high,0].eq(0).all() and high.any())
            verify(device+'_low_yaw_keeps_driving_turns',low.any() and env.commands[low,0].ne(0).any())
            verify(device+'_yaw_spans_both_sides',env.commands[:,1].min() < -9.5 and env.commands[:,1].max()>9.5)
            verify(device+'_yaw_bounded',env.commands[:,1].abs().le(10.).all())
            verify(device+'_standstill_still_zero',env.commands[env.command_mode==1,:2].eq(0).all())
            stop=env.command_mode==2
            verify(device+'_stopping_keeps_linear_only',env.commands[stop,1].eq(0).all()
                and env.commands[stop,0].abs().ge(.25).all() and env.commands[stop,0].abs().le(1.).all())
            actual[device]=dict(total=env.num_envs,high_yaw_fraction=float(high.float().mean()),
                yaw_minmax=[float(env.commands[:,1].min()),float(env.commands[:,1].max())])
            boundary=environment(9,device);values=torch.tensor([-10.,-2.0001,-2.,-1.,0.,1.,2.,2.0001,10.],device=device)
            calls=[0]
            def supplied_uniform(tensor,*args,**kwargs):
                calls[0]+=1
                return tensor.copy_(values) if calls[0]==2 else tensor.fill_(.26 if calls[0]==3 else 1.)
            with patch.object(torch.Tensor,'uniform_',supplied_uniform):FudanEnv.resample(boundary,torch.arange(9,device=device))
            verify(device+'_strict_signed_boundary',torch.equal(boundary.commands[:,0],(values.abs()<=2.).float()))
            before=boundary.commands.clone();ids=torch.tensor([1,7],device=device)
            FudanEnv.resample(boundary,ids)
            others=torch.tensor([0,2,3,4,5,6,8],device=device)
            verify(device+'_partial_resample_preserves_others',torch.equal(boundary.commands[others],before[others]))
            legacy_cfg=FudanWalkCfg();legacy_cfg.commands.yaw_range=[-2.,2.]
            legacy=environment(16,device,legacy_cfg);legacy.command_sampling=dict(sampling.LEGACY_COMMAND_SAMPLING)
            torch.manual_seed(725);expected=torch.empty(16,3,device=device)
            expected[:,0]=torch.empty(16,device=device).uniform_(-2.,2.)
            expected[:,1]=torch.empty(16,device=device).uniform_(-2.,2.)
            expected[:,2]=torch.empty(16,device=device).uniform_(.22,.30)
            state=torch.get_rng_state() if device=='cpu' else torch.cuda.get_rng_state()
            torch.manual_seed(725);FudanEnv.resample(legacy,torch.arange(16,device=device))
            after=torch.get_rng_state() if device=='cpu' else torch.cuda.get_rng_state()
            verify(device+'_old_recipe_commands_and_rng_preserved',torch.equal(legacy.commands,expected) and torch.equal(after,state))
        from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import FudanStepCfg
        step=FudanStepCfg();step_sampling=sampling.command_config(step)
        verify('step_yaw_and_sampling_unchanged',step.commands.yaw_range==[-.5,.5]
            and step_sampling['version']=='fudan-parking-commands-v1' and 'zero_vx_above_yaw' not in step_sampling)
        from scripts.agent.fudan_ppo_walk.reset_v2_fixture import fixture
        from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT
        env=fixture(32,RESET_CONTRACT);sampling.initialize(env)
        env.command_mode.zero_();FudanEnv.resample(env,torch.arange(32))
        obs,_=env.observations();high=env.commands[:,1].abs()>2.
        verify('actor_receives_zero_vx_and_high_yaw',high.any() and obs[high,6].eq(0).all()
               and torch.equal(obs[high,7],env.commands[high,1]*.25))
        env.command_mode[:]=2;env.command_elapsed[:]=300;env.stop_command_step[:]=300
        env.commands[:,:2]=1.;env.step(torch.zeros(32,6),auto_reset=False)
        verify('parking_timer_still_sets_both_commands_zero',env.commands[:,:2].eq(0).all())
        env.commands[:,0]=.3;env.commands[:,1]=8.;before=env.commands.clone()
        env.step(torch.zeros(32,6),auto_reset=False,resample=False)
        verify('fixed_evaluation_commands_are_not_resampled',torch.equal(env.commands,before))
    report=dict(passed=all(checks.values()),checks=checks,command_sampling=cfg,actual=actual,
        physics_steps=0,model_forwards=0,optimizer_updates=0,scope='Actual CPU/CUDA resampling and boundaries; not10rad/s behavior acceptance')
    with args.output.open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


def check_posture_reward():
    """Check split posture penalties, unchanged inputs and legacy metadata; no training."""
    from contextlib import ExitStack, redirect_stdout
    import io
    import math
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import posture_reward
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import command_config
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_record
    from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT, RESET_V2_CONTRACT
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner
    from ct_mjlab.scripts import train
    from .check_resume import equal
    from .reset_v2_fixture import fixture


    def gravity(roll, pitch, device='cpu'):
        r = torch.as_tensor(roll, device=device, dtype=torch.float32) * math.pi / 180.
        p = torch.as_tensor(pitch, device=device, dtype=torch.float32) * math.pi / 180.
        return torch.stack((p.sin(), -r.sin()*p.cos(), -r.cos()*p.cos()), -1)


    def main():
        parser = argparse.ArgumentParser(check_posture_reward.__doc__)
        parser.add_argument('--checkpoint', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args(); torch.set_num_threads(1)
        checks = []
        def verify(name, value):
            assert bool(value), name
            checks.append(name)
        def forbidden(*a, **kw):
            raise AssertionError('No actual physics, neural-network forward or optimizer update')
        profile = posture_reward.from_task_config()
        verify('default_forward_band0to5_and_ratio1over20',profile['pitch_range_deg']==[0.,5.] and profile['pitch_inner_ratio']==.05)
        verify('default_separate_roll_pitch17_rewards',len(FudanWalkCfg().rewards.scales)==17 and 'orientation' not in FudanWalkCfg().rewards.scales)
        verify('old_checkpoint_uses_legacy16_rewards',posture_reward.from_record(None)==posture_reward.LEGACY and len(posture_reward.reward_names(None))==16)
        for change in ({'pitch_inner_ratio':-1.},{'pitch_range_deg':[5.,0.]},{'roll_scale':float('nan')},{'version':'unknown'}):
            try:posture_reward.from_record(dict(profile,**change))
            except ValueError: rejected=True
            else: rejected=False
            verify('reject_'+next(iter(change)),rejected)

        with ExitStack() as stack, tempfile.TemporaryDirectory() as temporary:
            for name in ('mujoco.mj_step','mujoco.mj_step1','mujoco.mj_step2',
                         'mjlab.envs.ManagerBasedRlEnv.step','torch.nn.Linear.forward','torch.optim.Adam.step'):
                stack.enter_context(patch(name,side_effect=forbidden))
            for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
                g=gravity([0.,0.,0.,0.,3.,3.],[-2.,0.,2.,6.,0.,2.],device)
                env=SimpleNamespace(gravity=g,posture_reward_profile=profile);before=g.clone()
                values=posture_reward.penalties(env);two=math.radians(2.)**2
                verify(device+'_backward_pitch_keeps_full_strength',torch.isclose(values['pitch'][0],g.new_tensor(two),atol=1e-8))
                verify(device+'_forward2deg_uses_one_twentieth',torch.isclose(values['pitch'][2],g.new_tensor(two*.05),atol=1e-8))
                verify(device+'_zero_is_not_forced_to2deg',values['pitch'][1]==0 and values['pitch'][2]>0)
                verify(device+'_roll_is_independent_of_pitch',torch.isclose(values['roll'][4],values['roll'][5],atol=1e-8) and values['roll'][4]>0)
                verify(device+'_above5deg_increases_penalty',values['pitch'][3]>values['pitch'][2])
                boundary=SimpleNamespace(gravity=gravity([0.,0.],[4.9999,5.0001],device),posture_reward_profile=profile)
                edge=posture_reward.penalties(boundary)['pitch']
                verify(device+'_continuous_at_upper_boundary',abs(edge[1]-edge[0])<1e-7)
                verify(device+'_measurements_not_modified',torch.equal(g,before))
                env.posture_reward_profile=posture_reward.LEGACY
                verify(device+'_legacy_exact_original_gravity_penalty',torch.equal(posture_reward.penalties(env)['orientation'],g[:,:2].square().sum(-1)))

            # Exercise the real reward aggregation with synthetic geometry, not a copy of it.
            env=fixture(4);env.randomized=False;env.gravity=gravity([0.,0.,3.,0.],[2.,-2.,2.,6.])
            model=env.env.sim.mj_model.model
            env.wheel_ids=torch.tensor([model.body(x).id for x in ('lfwheel','rfwheel')])
            env.hip_ids=torch.tensor([model.joint(x).id for x in ('lf0','rf0')])
            env.front_q=torch.tensor([int(model.joint(x).qposadr[0]) for x in ('lf0','lf1','rf0','rf1')])
            env.front_limits=torch.tensor([[-100.,100.]]*4)
            env.env.sim.data.xpos=torch.zeros(4,model.nbody,3)
            env.env.sim.data.xanchor=torch.zeros(4,model.njnt,3)
            _,old_terms=FudanEnv.reward(env)
            posture_reward.configure(env.cfg,profile);env.posture_reward_profile=profile
            total,new_terms=FudanEnv.reward(env)
            verify('actual_reward_has17_terms_and_no_double_orientation',len(new_terms)==17 and 'orientation' not in new_terms)
            verify('other15_reward_contributions_unchanged',all(torch.equal(value,new_terms[name]) for name,value in old_terms.items() if name!='orientation'))
            verify('total_equals_sum_of_logged_terms',torch.equal(total,torch.stack(list(new_terms.values())).sum(0)))
            verify('independent_roll_pitch_clipping',new_terms['roll'].ge(-env.dt).all() and new_terms['pitch'].ge(-env.dt).all())
            for contract in (RESET_V2_CONTRACT,RESET_CONTRACT):
                env=fixture(4,contract);env.randomized=False
                before=env.observations();history=env._history_frame.clone()
                posture_reward.configure(env.cfg,profile);env.posture_reward_profile=profile
                after=env.observations()
                verify(contract+'_actor_critic_history_unchanged',all(torch.equal(a,b) for a,b in zip(before,after)) and torch.equal(history,env._history_frame))

            parent=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
            env=fixture(4,parent['reset_contract']);posture_reward.configure(env.cfg,profile);env.posture_reward_profile=profile
            env.command_sampling=command_config();env.disturbance_config=from_record(parent.get('disturbances'));env.action.leg_load=None
            with redirect_stdout(io.StringIO()):
                learner=FudanRunner(env,log_dir=Path(temporary)/'learner',device='cpu')
                restored=learner.load(args.checkpoint);saved=learner.save('metadata-check-only.pt')
            metadata=torch.load(saved,map_location='cpu',weights_only=False)
            verify('resume_records_legacy_source_and_split_target',restored['source_posture_reward']==posture_reward.LEGACY and restored['posture_reward']==profile)
            verify('new_checkpoint_records_profile_and17_reward_names',metadata['posture_reward']==profile and metadata['reward_names']==list(env.cfg.rewards.scales))
            for key in ('model_state_dict','optimizer_state_dict','encoder_optimizer_state_dict','torch_rng','cuda_rng'):equal(metadata[key],parent[key])
            verify('metadata_save_does_not_train',metadata['iterations']==parent['iterations']);learner.writer.close()

            proof=dict(passed=True,reset_contract=parent['reset_contract'],kind='physical-visible-precheck',num_envs=20,
                       physics_steps=1,disturbances=env.disturbance_config.record(),command_sampling=command_config())
            path=Path(temporary)/'synthetic-proof.json';path.write_text(json.dumps(proof))
            argv=['--task','fudan_ppo_walk','--num-envs','4','--iterations','1','--resume',str(args.checkpoint),
                  '--preserve-history-v2','--precheck',str(path),'--log-dir',str(Path(temporary)/'never-train')]
            with patch.object(train.task_registry,'make_env',side_effect=forbidden):
                try:train.main(argv)
                except ValueError as exc:verify('old_reward_precheck_rejected','posture reward' in str(exc))
                else:raise AssertionError('Stale precheck approved split rewards')
            class GatePassed(Exception):pass
            proof['posture_reward']=profile;path.write_text(json.dumps(proof))
            with patch.object(train.task_registry,'make_env',side_effect=GatePassed):
                try:train.main(argv)
                except GatePassed:verify('matching_profile_precheck_accepted',True)
                else:raise AssertionError('Expected mocked environment gate')

        result=dict(passed=True,count=len(checks),checks=checks,posture_reward=profile,
                    physics_steps=0,model_forwards=0,optimizer_updates=0,
                    scope='CPU/CUDA posture math, actual reward/input/metadata/CLI with nonphysical fixtures; no behavioral validation')
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))

    main()


def check_speed3():
    """Frozen5000 nominal GPU straight tracking at +/-2.5 and +/-3m/s; no learning."""
    from dataclasses import replace
    import sys
    import time
    from types import SimpleNamespace
    from unittest.mock import patch


    def main():
        p = argparse.ArgumentParser(check_speed3.__doc__)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--report-only', action='store_true')
        a = p.parse_args()
        out = a.output.resolve()
        if a.report_only:
            summarize(out)
            return
        out.mkdir(parents=True, exist_ok=False)
        from scripts.agent.fudan_ppo_walk import inspect_randomization_4000 as frozen
        run = frozen.ROOT/'logs/mjlab/fudan_ppo_walk/20261116_high_yaw10_resume4000_to5000_01'
        model = run/'model_final.pt'
        assert frozen.sha(model) == '010106ac0b2ee356a630ab27ebe1c85ab2a6c843d21a1b4362ab81f1aafe0222'
        for name, digest in json.loads((run/'source_sha256.json').read_text()).items():
            if name.startswith('mjlab_training/src/ct_mjlab/'):
                assert frozen.sha(run/'source/ct_mjlab'/name.removeprefix('mjlab_training/src/ct_mjlab/')) == digest
            elif name.startswith('resources/'):
                assert frozen.sha(frozen.ROOT/name) == digest
        frozen.RUN = run
        sys.meta_path.insert(0, frozen.FrozenTrainingSource())
        import numpy as np
        import torch
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_record
        from scripts.agent.fudan_ppo_walk import evaluate
        from scripts.agent.motion.acceptance import canonical
        torch.set_num_threads(1)
        source = torch.load(model, map_location='cpu', weights_only=False)
        conditions = replace(from_record(source['disturbances']), pushes=False,
                             external_force_range=(0., 0.), external_torque_range=(0., 0.))
        cases = []
        for height in (.22, .26, .30):
            for direction in (-1, 1):
                for speed in (2.5, 3.):
                    # 两个速度沿用同case哈希和种子，确保同高度同方向的初态逐值配对。
                    case = dict(id=f'forward_compare_{direction}_{height:g}',
                        category='forward' if direction > 0 else 'backward', duration=7.,
                        segments=[dict(start=0., duration=7., command=[direction*speed, 0., height])])
                    cases.append(dict(id=f'vx{direction*speed:g}_h{height:g}__50001', case=case, seed=50001, randomized=False))
        request = SimpleNamespace(checkpoint=model, output=out/'gpu', deadline=time.time()+600,
            diagnostic=True, diagnostic_height=None, batch_size=12, selection=None,
            leg_load_profile='legacy', response_parameters=None)
        with patch.object(evaluate, 'evaluation_items', return_value=cases), \
             patch.object(evaluate, 'from_sim2sim_config', return_value=conditions), \
             patch('torch.optim.Adam.step', side_effect=AssertionError('Speed probe cannot learn')):
            evaluate.gpu(request)
        summarize(out, frozen.LOADED)


    def summarize(out, modules=None):
        import numpy as np
        from scripts.agent.motion.acceptance import canonical
        from scripts.agent.fudan_ppo_walk import inspect_randomization_4000 as frozen
        cases = json.loads((out/'gpu/protocol.json').read_text())['samples']
        model = frozen.ROOT/'logs/mjlab/fudan_ppo_walk/20261116_high_yaw10_resume4000_to5000_01/model_final.pt'
        result = canonical(out/'gpu', 'fudan_ppo_walk')
        if not (out/'acceptance.json').exists():
            frozen.write(out/'acceptance.json', result)
        rows = []
        for sample, score in zip(cases, result['samples']):
            with np.load(out/'gpu/traces'/(sample['id']+'.npz')) as trace:
                selected = (trace['time'] >= 2.) & (trace['time'] < 7.)
                row = dict(sample_id=sample['id'], command=sample['case']['segments'][0]['command'],
                    vx_mean_m_s=float(trace['linear_body'][selected, 0].mean()),
                    vx_mae_m_s=float(np.abs(trace['linear_body'][selected, 0]-sample['case']['segments'][0]['command'][0]).mean()),
                    yaw_mae_rad_s=float(np.abs(trace['angular_body'][selected, 2]).mean()),
                    pitch_peak_deg=float(np.abs(trace['roll_pitch_deg'][selected, 1]).max()),
                    technical_passed=score['passed'], failure_reasons=score['failure_reasons'],
                    fell=score['v1_diagnostic']['fell'], complete=score['complete'])
                rows.append(row)
        paired = total = 0
        differences = []
        for i in range(0, len(cases), 2):
            with np.load(out/'gpu/fixtures'/(cases[i]['id']+'_initial.npz')) as left, \
                 np.load(out/'gpu/fixtures'/(cases[i+1]['id']+'_initial.npz')) as right:
                for key in left.files:
                    total += 1
                    if np.array_equal(left[key], right[key]):
                        paired += 1
                    else:
                        differences.append(dict(pair=i//2, field=key,
                            maximum_absolute_difference=float(np.abs(left[key]-right[key]).max())))
        frozen.write(out/'summary.json', dict(checkpoint=str(model), checkpoint_sha256=frozen.sha(model),
            rows=rows, matched_initial_arrays=paired, total_initial_arrays=total,
            initial_bitwise_equal=not differences, initial_differences=differences,
            optimizer_updates=0, frozen_modules=modules,
            scope='12 nominal flat-ground GPU cases; 2s response +5s measurement; no external disturbances; not slope capability or full acceptance'))
        for row in rows:
            print(json.dumps(row), flush=True)

    main()
