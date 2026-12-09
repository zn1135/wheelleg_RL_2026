"""Compare the default Jump rewards in-place and check clean-contact continuation on CUDA."""
import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.config import TASK, configure_clean_contact, recipe_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from ct_mjlab.scripts.train import train
from scripts.agent.fudan_ppo_jump.check import clean_contact_fixture
from scripts.agent.fudan_ppo_step.remote_training import same_state

SOURCE_SHA = 'cedde583b39b342933055724a0a9f23ddc2b38e993ad09c2a9cfc7df8a0a13ba'
WORLDS, STEPS = 16, 50
REWARD_STATE = ('last_contact','air_integral','grounded','in_jump','flight_ticks',
                'peak_clearance','totals','landing_ticks')


def make(*, enabled=False, scale=1., play=False, preapply=False):
    cfg, ppo = task_registry.get_cfgs(TASK, play=play)
    if preapply:
        configure_clean_contact(cfg, enabled)
    configure_dr_scale(cfg, scale)
    if not preapply:
        configure_clean_contact(cfg, enabled)
    env, _ = task_registry.make_env(TASK, env_cfg=cfg, train_cfg=ppo, play=play,
                                    num_envs=WORLDS, device='cuda:0')
    return env, ppo


def compare_default(reference, source):
    env, _ = make()
    checked = 0
    try:
        assert env.clean_contact is None and recipe_record(env.cfg) == source['jump_config']
        current = env.reward

        def checked_reward():
            nonlocal checked
            state = {name:getattr(env, name).clone() for name in REWARD_STATE}
            old, old_terms = reference(env)
            for name,value in state.items():
                setattr(env,name,value)
            new, new_terms = current()
            assert list(old_terms) == list(new_terms) and torch.equal(old,new)
            assert all(torch.equal(old_terms[k],new_terms[k]) for k in old_terms)
            checked += 1
            return new, new_terms

        gen = torch.Generator(device=env.device).manual_seed(6838)
        env.reset()
        with patch.object(env,'reward',checked_reward):
            for _ in range(STEPS):
                action = torch.rand((WORLDS,6),device=env.device,generator=gen) - .5
                env.step(action)
        assert checked == STEPS
    finally:
        env.close()
    return dict(exact_policy_steps=checked, recipe_matches_source=True)


def verify_isolation():
    from types import SimpleNamespace
    for task in ('fudan_ppo_walk','fudan_ppo_step','smp','supermimic','2027_wheelleg_walk'):
        try:
            train(SimpleNamespace(task=task,jump_clean_contact=True))
        except ValueError as error:
            assert str(error) == '--jump-clean-contact applies only to fudan_ppo_jump'
        else:
            raise AssertionError(task)
    cases={}
    for name,opts in (('play',dict(play=True)),('zero_dr',dict(scale=0.))):
        baseline, _ = make(**opts)
        try:
            nominal=recipe_record(baseline.cfg)
        finally:
            baseline.close()
        enabled, _ = make(enabled=True,preapply=True,**opts)
        try:
            assert recipe_record(enabled.cfg) == nominal and enabled.clean_contact is None
            assert 'jump_clean_contacts' not in enabled.env.cfg.metrics
            cases[name] = True
        finally:
            enabled.close()
    return cases


def verify_resume(checkpoint, source):
    env, ppo = make(enabled=True)
    try:
        fixture = clean_contact_fixture(env)
        with TemporaryDirectory() as directory:
            runner, _ = task_registry.make_alg_runner(env,TASK,train_cfg=ppo,log_dir=Path(directory), resume=checkpoint)
            try:
                saved=runner.save('reloaded.pt')
                restored=torch.load(saved,map_location='cpu',weights_only=False)
                fields=('model_state_dict','optimizer_state_dict','encoder_optimizer_state_dict','torch_rng','cuda_rng',
                        'iterations','transitions','primary_updates','encoder_updates','policy_steps','speed_limit')
                assert all(same_state(restored[k],source[k]) for k in fields)
                assert runner.alg.learning_rate == source['optimizer_state_dict']['param_groups'][0]['lr']
                wheels,other=env.ground_contacts()
                sample=other.clone().zero_()
                sample[0,0]=1.
                env.clean_contact_hits[1,0]=True
                with patch.object(env,'ground_contacts',return_value=(wheels,sample)):
                    _,terms=env.reward()
                torch.testing.assert_close(terms['collision'][:2], other.new_full((2,),-.09))
                obs, _, history = env.reset()
                positive_contact_steps=0
                for _ in range(STEPS):
                    action,_=runner.policy.act_inference(obs,history)
                    obs,critic,reward,_,info,history=env.step(action)
                    assert all(x.isfinite().all() for x in (obs,critic,reward,history,action,
                               env.env.sim.data.qpos,env.env.sim.data.qvel))
                    assert not env.env.sim.wp_data.overflow.numpy().any()
                    positive_contact_steps+=int((info['terms']['collision'] < 0.).sum())
                assert runner.iteration==source['iterations'] and runner.primary_updates==source['primary_updates']
                assert runner.encoder_updates==source['encoder_updates']
                assert same_state(source['model_state_dict'],runner.policy.state_dict())
                assert same_state(source['optimizer_state_dict'],runner.alg.optimizer.state_dict())
                assert same_state(source['encoder_optimizer_state_dict'],runner.alg.extra_optimizer.state_dict())
            finally:
                runner.writer.close()
    finally:
        env.close()
    return dict(fixture=fixture, restored_fields=list(fields), actual_contact_world_steps=positive_contact_steps,
                finite_steps=STEPS, capacity_overflows=0, optimizer_updates=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--reference-env',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert sha(args.checkpoint) == SOURCE_SHA
    spec=importlib.util.spec_from_file_location('jump_before_clean_contact',args.reference_env)
    archive=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    torch.set_num_threads(1)
    torch.manual_seed(1)
    source=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    with torch.inference_mode(),patch('torch.optim.Adam.step', side_effect=AssertionError('No optimizer update allowed')):
        result=dict(passed=True,device=torch.cuda.get_device_name(), num_envs=WORLDS,
                    checkpoint_sha256=SOURCE_SHA,reference_reward_sha256=sha(args.reference_env),
                    default=compare_default(archive.JumpEnv.reward,source),isolation=verify_isolation(),
                    continuation=verify_resume(args.checkpoint,source))
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
