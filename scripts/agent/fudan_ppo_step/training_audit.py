"""fudan_ppo_step / training audit. Run with python -m scripts.agent fudan_ppo_step <action>."""
import argparse
import hashlib
import json
from pathlib import Path


def inspect_github_training():
    """Pin and read selected public training sources; never imports or executes downloaded code."""
    import urllib.parse
    import urllib.request


    def read(url):
        request=urllib.request.Request(url,headers={'User-Agent':'Wheel-Legged-Gym-source-review'})
        with urllib.request.urlopen(request,timeout=45) as response:return response.read()


    def write(path,value):
        path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


    def main():
        p=argparse.ArgumentParser(inspect_github_training.__doc__);sub=p.add_subparsers(dest='mode',required=True)
        t=sub.add_parser('tree');t.add_argument('--repo',required=True);t.add_argument('--revision')
        t.add_argument('--output',type=Path,required=True)
        f=sub.add_parser('fetch');f.add_argument('--snapshot',type=Path,required=True);f.add_argument('--paths',nargs='+',required=True)
        args=p.parse_args()
        if args.mode=='tree':
            args.output.mkdir(parents=True,exist_ok=False)
            revision=args.revision or json.loads(read(f'https://api.github.com/repos/{args.repo}/commits?per_page=1'))[0]['sha']
            tree=json.loads(read(f'https://api.github.com/repos/{args.repo}/git/trees/{revision}?recursive=1'))
            assert not tree.get('truncated')
            write(args.output/'tree.json',tree)
            write(args.output/'manifest.json',dict(repository=args.repo,commit=revision,files={},executed=False))
            selected=[entry['path'] for entry in tree['tree'] if entry['type']=='blob' and
                      any(word in entry['path'].lower() for word in ('reward','curricul','terrain','config','readme')) and
                      entry['path'].endswith(('.py','.md','.yaml','.yml'))]
            print(json.dumps(dict(repo=args.repo,commit=revision,paths=selected),ensure_ascii=False))
        else:
            manifest=json.loads((args.snapshot/'manifest.json').read_text())
            index={entry['path']:entry for entry in json.loads((args.snapshot/'tree.json').read_text())['tree'] if entry['type']=='blob'}
            for name in args.paths:
                relative=Path(name)
                if relative.is_absolute() or '..' in relative.parts:raise ValueError('Relative repository path required')
                url=f'https://raw.githubusercontent.com/{manifest["repository"]}/{manifest["commit"]}/'+urllib.parse.quote(name)
                data=read(url)
                assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==index[name]['sha']
                target=args.snapshot/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as stream:stream.write(data)
                manifest['files'][name]=dict(url=url,sha256=hashlib.sha256(data).hexdigest(),git_blob=index[name]['sha'])
            write(args.snapshot/'manifest.json',manifest)
            print(json.dumps(dict(repository=manifest['repository'],commit=manifest['commit'],files=len(manifest['files']),executed=False)))

    main()


def profile_speed():
    """Local isolated sampling/gradient timing; Adam updates are forbidden."""
    from collections import defaultdict
    import time
    from unittest.mock import patch

    import torch


    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    parser = argparse.ArgumentParser(profile_speed.__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, default=4096)
    parser.add_argument('--rollouts', type=int, default=3)
    parser.add_argument('--whole-only', action='store_true', help='Time whole rollouts without per-stage instrumentation')
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import FudanStepCfg, FudanStepCfgPPO
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.env import StepEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.runner import StepRunner
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner

    torch.set_num_threads(1)
    env = runner = None
    report = dict(optimizer_updates=0, passed=False, num_envs=args.num_envs,
                  gpu=torch.cuda.get_device_name(0), whole_only=args.whole_only, stages={}, rollouts=[])
    calls = defaultdict(int)
    host = defaultdict(float)
    events = defaultdict(list)

    def timed(name, function):
        if args.whole_only: return function
        def measured(*a, **kw):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            tick = time.perf_counter(); start.record()
            result = function(*a, **kw)
            end.record(); host[name] += time.perf_counter() - tick
            events[name].append((start, end)); calls[name] += 1
            return result
        return measured

    def no_update(_runner, _optimizer, counter):
        calls['blocked_' + counter] += 1

    try:
        with patch('torch.optim.Adam.step', side_effect=AssertionError('Profiling cannot train')):
            env = StepEnv(args.num_envs, seed=1, cfg=FudanStepCfg(), randomized=True)
            runner = StepRunner(env, train_cfg=FudanStepCfgPPO(), log_dir=args.output/'runner', device='cuda:0')
            runner.load(args.checkpoint)
            frozen = {key: value.detach().cpu().clone() for key, value in runner.policy.state_dict().items()}
            optimizer_steps = [{key: float(value['step']) for key, value in opt.state_dict()['state'].items()}
                               for opt in (runner.alg.optimizer, runner.alg.extra_optimizer)]
            obs, critic, history = env.reset()
            # 热身不写PPO缓存，随后从同一恢复状态重新开始。
            with torch.inference_mode():
                for _ in range(10):
                    action, _ = runner.policy.act_inference(obs, history)
                    obs, critic, _, _, _, history = env.step(action)
            runner.load(args.checkpoint)
            with torch.inference_mode():
                obs, critic, history = env.reset()
            torch.cuda.synchronize()
            env.contacts.update = timed('contact_statistics', env.contacts.update)
            env.env.sim.step = timed('physics', env.env.sim.step)
            env.env.scene.update = timed('scene_and_sensors', env.env.scene.update)
            env._progress = timed('progress', env._progress)
            env.reset_idx = timed('resets', env.reset_idx)
            env.observations = timed('observations', env.observations)
            if hasattr(env, '_record_episodes'):
                env._record_episodes = timed('episode_logging', env._record_episodes)
            base_step = timed('base_environment', FudanEnv.step)
            with patch.object(FudanEnv, 'step', base_step), patch.object(FudanRunner, 'optimizer_step', no_update):
                for index in range(args.rollouts):
                    if time.time() >= args.deadline: raise TimeoutError('Profiling deadline')
                    torch.cuda.synchronize(); began = time.perf_counter()
                    with torch.inference_mode():
                        for _ in range(runner.num_steps_per_env):
                            action = timed('policy_sampling', runner.alg.act)(obs, history, critic)
                            obs, critic, reward, done, info, history = timed('environment', env.step)(action)
                            runner.alg.process_env_step(reward, done, info, obs)
                        runner.alg.compute_returns(torch.cat((critic, runner.policy.encode(history)), -1))
                    torch.cuda.synchronize(); sampled = time.perf_counter()
                    losses = runner.alg.update()
                    torch.cuda.synchronize(); updated = time.perf_counter()
                    log_tick = time.perf_counter(); runner.log_task_metrics(); runner.writer.flush()
                    report['rollouts'].append(dict(index=index, sample_s=sampled-began,
                        backward_no_adam_s=updated-sampled, log_s=time.perf_counter()-log_tick,
                        losses=[float(v) for v in losses]))
            torch.cuda.synchronize()
            assert all(torch.equal(value.cpu(), frozen[key]) for key, value in runner.policy.state_dict().items())
            assert optimizer_steps == [{key: float(value['step']) for key, value in opt.state_dict()['state'].items()}
                                       for opt in (runner.alg.optimizer, runner.alg.extra_optimizer)]
            report['stages'] = {name: dict(calls=calls[name], host_s=host[name],
                gpu_timeline_s=sum(start.elapsed_time(end) for start, end in pairs)/1000.)
                for name, pairs in events.items()}
            report.update(passed=True, all_weights_unchanged=True, optimizer_steps_unchanged=True,
                blocked_primary=calls['blocked_primary_updates'], blocked_encoder=calls['blocked_encoder_updates'],
                constraint_peak=int(env.contacts.constraint_peak), capacity_overflow=bool(env.contacts.capacity_overflow.any()),
                tensors={key:digest(value) for key,value in dict(qpos=env.env.sim.data.qpos,
                    qvel=env.env.sim.data.qvel,obs=obs,critic=critic,history=history).items()},
                gradients={key:digest(p.grad) for key,p in runner.policy.named_parameters() if p.grad is not None},
                scope='Local instrumented sampling and full PPO/anchor backward with all Adam calls blocked; not real training throughput.')
            assert not report['capacity_overflow']
    except BaseException as exc:
        report['error'] = repr(exc); raise
    finally:
        if runner is not None: runner.writer.close()
        if env is not None: env.close()
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['rollouts']))


def review_speed_optimization():
    """Audit isolated speed experiments and the decision to preserve the active remote run."""
    import statistics


    from scripts.agent.shared.files import sha256 as sha

    p=argparse.ArgumentParser(review_speed_optimization.__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.recording
    proof=json.loads((root/'equivalence-03/report.json').read_text())
    tensor=json.loads((root/'tensor-equivalence/report.json').read_text())
    assert proof['passed'] and tensor['passed'] and proof['optimizer_updates']==tensor['optimizer_updates']==0
    assert proof['all_contact_fields_bitwise_equal'] and proof['all_episode_fields_exact']
    fingerprints=json.loads((root/'candidate-fingerprints.json').read_text())
    for name,values in fingerprints.items():
        assert sha(root/'baseline-source'/name)==values['baseline_sha256']
        assert sha(root/'candidate-source'/name)==values['candidate_sha256']
        assert sha(Path(name))==values['baseline_sha256']
    samples={};reports={}
    source_sha=None
    for arm in ('baseline','candidate'):
        rows=[]
        for index in (1,2):
            name=f'raw-{arm}-{index:02d}';folder=root/name
            report=json.loads((folder/'report.json').read_text())
            restore=json.loads((folder/'runner/restore_report.json').read_text())
            assert report['passed'] and report['whole_only'] and report['optimizer_updates']==0
            assert report['all_weights_unchanged'] and report['optimizer_steps_unchanged']
            assert report['num_envs']==4096 and report['blocked_primary']==report['blocked_encoder']==60
            if source_sha is None:source_sha=restore['source']['sha256']
            assert restore['source']['sha256']==source_sha and restore['iterations']==200
            rows.extend(r['sample_s']+r['backward_no_adam_s']+r['log_s'] for r in report['rollouts'])
            reports[name]=report
        samples[arm]=rows
    means={key:statistics.mean(values) for key,values in samples.items()}
    profiled=json.loads((root/'baseline-profile-02/report.json').read_text())
    sample_total=sum(row['sample_s'] for row in profiled['rollouts'])
    share={key:profiled['stages'][key]['gpu_timeline_s']/sample_total for key in ('physics','contact_statistics')}
    before=(root/'remote-before.txt').read_text();after=(root/'remote-after.txt').read_text()
    assert '"pid": 7269' in before and '"pid": 7269' in after
    assert '"status": "training"' in after and '"budget": 3200' in after
    for name,values in fingerprints.items():
        assert values['baseline_sha256']+'  '+name in before
        assert values['baseline_sha256']+'  '+name in after
    result=dict(evidence_verified=True,switched=False,production_sources_restored=True,
        remote_pid=7269,remote_budget=3200,remote_sources_unchanged=True,
        optimizer_updates_during_validation=0,checkpoint_sha256=source_sha,
        same_input_contact_and_episode_equivalence=True,physics_contact_checks=proof['exact_contact_checks'],
        raw_samples_s=samples,mean_local_s=means,observed_local_reduction_fraction=1-means['candidate']/means['baseline'],
        sampling_phase_timeline_fraction=share,
        baseline_repeat_bitwise_equal=reports['raw-baseline-01']['tensors']==reports['raw-baseline-02']['tensors'],
        independent_baseline_candidate_bitwise_equal=reports['raw-baseline-01']['tensors']==reports['raw-candidate-01']['tensors'],
        l40_candidate_benchmarked=False,full_training_updates_compared=False,
        decision='Archive candidate only: modest local benefit, no target-GPU speed proof; preserve authorized active training.',
        scope='Local RTX4060 frozen sampling and full backward without Adam updates; no whole-training/L40 speedup or behavior claim.')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))
