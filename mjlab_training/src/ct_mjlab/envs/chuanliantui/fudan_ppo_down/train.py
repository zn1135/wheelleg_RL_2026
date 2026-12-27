"""独立下台任务训练入口。"""
import json
import time

import torch

from ct_mjlab.envs import task_registry
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha, snapshot

from ..fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale
from .config import RECIPE, V12_RECIPE, V14_RECIPE, TASK, SOURCE, SOURCE_SHA, V14_SOURCE_SHA, recipe_record


def train(args):
    if any(getattr(args, name, None) for name in ('smp_prior', 'smp_weight', 'bc_init', 'phase_mix',
           'wheel_std', 'bc_finetune', 'preserve_history_v2', 'migrate_history_v2', 'viewer',
           'terrain', 'critic_height_scan')):
        raise ValueError('These flags do not apply to the Down task')
    if args.resume and args.ppo_init:
        raise ValueError('--resume and --ppo-init are mutually exclusive')
    if args.log_dir is None or args.num_envs is None or args.precheck is None:
        raise ValueError('Provide --log-dir, --num-envs and --precheck for Down')
    if (args.iterations is None) == (args.deadline is None):
        raise ValueError('Supply exactly one --iterations or --deadline budget')
    if args.iterations is not None and args.iterations <= 0:
        raise ValueError('Iteration budget must be positive')
    if args.deadline is not None and args.deadline <= time.time():
        raise ValueError('Deadline expired')
    cfg, ppo = task_registry.get_cfgs(TASK)
    if torch.device(args.device).type != 'cuda' or args.num_envs < 4 or args.num_envs % ppo.algorithm.num_mini_batches:
        raise ValueError('Down requires GPU physics and an environment count divisible by the PPO minibatch count')
    if args.seed is not None:
        ppo.seed = args.seed
    configure_dr_scale(cfg, args.dr_scale)
    if cfg.down_recipe in (V14_RECIPE, RECIPE) and (args.resume or args.ppo_init is None):
        raise ValueError('v14/v15 starts fresh with --ppo-init Step v18')
    source = args.ppo_init or SOURCE
    expected_sha = V14_SOURCE_SHA if cfg.down_recipe in (V14_RECIPE, RECIPE) else SOURCE_SHA
    if not args.resume and sha(source) != expected_sha:
        raise ValueError('Down initialization checkpoint SHA differs')
    from scripts.agent.fudan_ppo_down.check import source_fingerprint
    proof = json.loads(args.precheck.read_text())
    if (not proof.get('passed') or proof.get('kind') != 'down_gpu_precheck' or
            proof.get('recipe') != recipe_record(cfg) or proof.get('num_envs') != 20 or
            proof.get('source_fingerprint') != source_fingerprint() or
            proof.get('optimizer_updates') != 0 or proof.get('physics_steps', 0) < 2000 or
            not args.resume and proof.get('initialization_sha256') != sha(source)):
        raise ValueError('Down needs a matching 20-environment zero-learning GPU precheck')
    if cfg.down_recipe == V12_RECIPE:
        reflex = proof.get('v12_reflex', {})
        if reflex.get('flat') != 0 or reflex.get('down', 0) <= 0:
            raise ValueError('Down v12 needs zero flat triggers and observed Down triggers in precheck')
    if cfg.down_recipe in (V14_RECIPE, RECIPE) and not proof.get('v13_s1', {}).get('contact_recovery'):
        raise ValueError('Down v13/v14/v15 Stage 1 needs the contact/recovery precheck')
    args.log_dir.mkdir(parents=True, exist_ok=False)
    snapshot(args.log_dir)
    torch.set_num_threads(1)
    torch.manual_seed(ppo.seed)
    env, _ = task_registry.make_env(TASK, env_cfg=cfg, train_cfg=ppo, num_envs=args.num_envs, device=args.device)
    try:
        runner, _ = task_registry.make_alg_runner(env, TASK, train_cfg=ppo, log_dir=args.log_dir,
                                                  resume=args.resume, device=args.device)
        if not args.resume:
            runner.initialize_from_ppo(source)
        max_iterations = None if args.iterations is None else runner.iteration + args.iterations
        result = runner.learn_until(float('inf') if args.deadline is None else args.deadline,
                                    max_iterations=max_iterations)
        print(json.dumps(result, indent=2))
    finally:
        env.close()
