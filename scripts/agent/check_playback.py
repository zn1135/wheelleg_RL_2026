"""GPU interface checks for playback. Temporary untrained actors never enter acceptance reports."""
import argparse
from dataclasses import asdict
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.envs.chuanliantui.fudan_ppo_up import config as up
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import wheel_physics
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import timing_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record
from ct_mjlab.fudan_ppo_walk.contract import CONTRACT, RESET_CONTRACT, make_network
from ct_mjlab.playback import flat, courses, independent
from ct_mjlab.playback.cli import build
from ct_mjlab.playback.courses import Course
from ct_mjlab.playback.independent import Independent, bc, smp, ManagerBasedRlEnv, RslRlVecEnvWrapper
from ct_mjlab.playback.plant import verified_assets
from ct_mjlab.validation import require_gpu


def options(checkpoint, device, prior=None):
    return SimpleNamespace(task=None, checkpoint=checkpoint, device=device, smp_prior=prior,
                           walk_checkpoint=None, height=None, speed=None, case=None)


def check_reset(run, root):
    case = run.cases[:1]
    try:
        run.open(case, 50001)
        with torch.inference_mode():
            start = run.physics.sim.data.qpos.clone()
            directory = root/run.task
            directory.mkdir()
            # 故意提前截断，验证不完整的上台、起立和巡航记录全部判失败。
            run.record(case, directory, islice(flat.scripted_steps(run, case), 12))
            protocol = dict(task=run.task, policy_dt=run.dt, physics_dt=run.physics.physics_dt,
                            samples=[dict(case=case[0])], actual=run.actual)
            evaluate = courses.score if run.task == up.TASK else independent.score
            result = evaluate(directory, protocol)
            assert result['total'] == 1 and result['technical_passed'] == 0
            with np.load(directory/'initial.npz', allow_pickle=False) as data:
                assert all(np.isfinite(data[k]).all() for k in data.files)
            run.reset(case)
            torch.testing.assert_close(run.physics.sim.data.qpos.clone(), start, rtol=0., atol=1e-6)
            for done in islice(flat.scripted_steps(run, case), 12):
                assert torch.isfinite(run.physics.sim.data.qpos).all()
                assert torch.isfinite(run.delivered).all() and run.delivered.shape == (1, 3)
            print('CHECK', run.task, run.actual['mass_kg'], run.actual['control_timing'], flush=True)
    finally:
        if hasattr(run, 'physics'):
            run.physics.close()


def check_up(root, device):
    cfg = up.FudanUpCfg()
    saved = dict(contract=CONTRACT, reset_contract=RESET_CONTRACT, training_recipe=up.recipe_record(cfg),
        k_ff=up.training_gain(3000), control=vars(cfg.control), control_timing=timing_record(cfg),
        physical_wheel_model=wheel_physics.record(cfg.sim.wheel_model), wheel_response=response_record(cfg),
        model_state_dict=make_network().state_dict())
    run = Course(up.TASK, options(root/'untrained-up.pt', device), saved)
    check_reset(run, root)


def check_bc(root, device):
    from ct_mjlab.envs.chuanliantui.multimode_observations import OBSERVATION_CONTRACT
    # 仅验证未训练网络与机器人接口，不伪造训练轮数或以此计算验收成绩。
    saved = dict(format=bc.FORMAT, dataset=dict(observation_contract=OBSERVATION_CONTRACT))
    with patch.object(bc, 'load_actor', return_value=(bc.build_actor(device).eval(), saved)):
        run = Independent('bc', options(root/'untrained-bc.pt', device), saved)
    check_reset(run, root)


def check_manager(task, root, device, prior):
    from ct_mjlab.supermimic.learner import Learner, WORLD_LOSS_RECIPE, ALTERNATING_RECIPE
    cfg, agent = task_registry.get_cfgs(task, play=True)
    cfg.scene.num_envs, cfg.seed = 1, 50001
    path = root/(task+'.pt')
    args = options(path, device)
    if task == 'smp':
        args.smp_prior = prior
        smp.configure_smp(cfg, agent, prior, play=True)
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        if task == 'smp':
            runner = smp.SmpOnPolicyRunner(RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions),
                                           asdict(agent), device=device)
            runner.save(str(path))
        else:
            cfg_sm = dict(mode='train', task='chuanliantui_walk', world_loss_recipe=WORLD_LOSS_RECIPE,
                          alternating_recipe=ALTERNATING_RECIPE, initialization={}, policy_warmup_updates=0)
            Learner(device).save(path, env.command_manager.get_term('standup'), config=cfg_sm,
                                 iteration=0, transitions=0, world_updates=0)
    finally:
        env.close()
    saved = torch.load(path, weights_only=False, map_location='cpu')
    assert saved.get('iteration', saved.get('iter')) == 0
    try:
        build(args)
    except ValueError as error:
        assert 'trained' in str(error)
    else:
        raise AssertionError('The public command must not score untrained fixtures')
    check_reset(Independent(task, args, saved), root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--smp-prior', type=Path)
    p.add_argument('--output', type=Path, required=True)
    tasks = ['fudan_ppo_up','bc','smp','supermimic']
    p.add_argument('--tasks', nargs='+', choices=tasks, default=tasks)
    args = p.parse_args()
    if 'smp' in args.tasks and not args.smp_prior:
        p.error('SMP interface check needs --smp-prior')
    require_gpu(args.device)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    for task in args.tasks:
        verified_assets(task)
        with TemporaryDirectory(dir=args.output) as tmp:
            root = Path(tmp)
            if task == 'fudan_ppo_up':
                check_up(root, args.device)
            elif task == 'bc':
                check_bc(root, args.device)
            elif task in ('smp','supermimic'):
                check_manager(task, root, args.device, args.smp_prior)
            assert callable(torch.distributions.Normal.set_default_validate_args)
    report = dict(tasks=args.tasks, interfaces_passed=True, optimizer_updates=0,
                  behavior_acceptance=False, truncated_trajectories_rejected=True)
    (args.output/'checks.json').write_text(json.dumps(report, indent=2)+'\n')
    print('PASS GPU interface checks only. No training or behavior approval.')


if __name__ == '__main__':
    main()
