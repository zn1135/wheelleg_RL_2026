"""Train a registered mjlab task (same flow as wheel_legged_gym/scripts/train.py)."""
from dataclasses import asdict
import math
from pathlib import Path

from ct_mjlab.envs import WHEELLEG_TASKS, task_registry
from ct_mjlab.utils.helpers import get_args


def training_viewer(env, port):
    """Display the actual rollout states; PPO remains the only simulation driver."""
    import time
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene

    server = viser.ViserServer(host='127.0.0.1', port=port, label='mjlab training')
    try:
        sim = env.unwrapped.sim
        scene = MjlabViserScene(server, sim.mj_model, env.num_envs,
            sim_model=sim.model, expanded_fields=sim.expanded_fields)
        scene.show_only_selected = False
        scene.create_scene_gui(camera_distance=6., show_debug_viz_control=False)
        server.gui.add_markdown(f'**Training: {env.num_envs} environments** — live PPO rollouts')
        scene.update(sim.data)
        original_step = env.step
        last_render = time.perf_counter()

        def step(actions):
            nonlocal last_render
            started = time.perf_counter()
            result = original_step(actions)
            # Limit simulation speed for viewing without adding steps or changing actions.
            time.sleep(max(0., env.unwrapped.step_dt - (time.perf_counter() - started)))
            if time.perf_counter() - last_render >= 1. / 30.:
                with server.atomic():
                    scene.update(sim.data)
                last_render = time.perf_counter()
            return result

        env.step = step
        print(f'Training viewer: http://127.0.0.1:{server.get_port()}', flush=True)
        return server, original_step
    except BaseException:
        server.stop()
        raise


def train(args):
    if getattr(args, 'walk_short_stop', False) and not getattr(args, 'walk_demo', False):
        raise ValueError('--walk-short-stop requires --walk-demo')
    if getattr(args, 'walk_demo', False) and args.task != 'fudan_ppo_walk':
        raise ValueError('--walk-demo requires --task fudan_ppo_walk')
    if getattr(args, 'walk_height_range', None) is not None and args.task != 'fudan_ppo_walk':
        raise ValueError('--walk-height-range requires --task fudan_ppo_walk')
    if getattr(args, 'walk_fudan_rewards', False) and args.task != 'fudan_ppo_walk':
        raise ValueError('--walk-fudan-rewards requires --task fudan_ppo_walk')
    if getattr(args, 'jump_clean_contact', False) and args.task != 'fudan_ppo_jump':
        raise ValueError('--jump-clean-contact applies only to fudan_ppo_jump')
    if args.task in WHEELLEG_TASKS:
        from importlib import import_module
        return import_module("ct_mjlab.envs.2027_wheelleg.train").train(args)
    if getattr(args, 'critic_height_scan', False) and args.task != 'fudan_ppo_walk':
        raise ValueError('--critic-height-scan applies only to fudan_ppo_walk')
    if getattr(args, 'terrain', None) is not None and args.task != 'fudan_ppo_walk':
        raise ValueError('--terrain applies only to fudan_ppo_walk')
    jump_flags = ('jump_landing', 'jump_stop_sink', 'jump_preload', 'jump_peak', 'jump_peak_additive',
                  'jump_peak_additive_short_delay', 'jump_sensor_dr', 'jump_real_handoff')
    if any(getattr(args, name, False) for name in jump_flags) and args.task != 'fudan_ppo_jump':
        raise ValueError('Jump reward flags require fudan_ppo_jump')
    if args.task == 'fudan_ppo_jump':
        from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import train as train_jump
        return train_jump(args)
    if args.task == 'fudan_ppo_down':
        from ct_mjlab.envs.chuanliantui.fudan_ppo_down.train import train as train_down
        return train_down(args)
    if args.task == 'fudan_ppo_up':
        from ct_mjlab.envs.chuanliantui.fudan_ppo_up.train import train as train_up
        return train_up(args)
    if args.task == 'fudan_ppo_step':
        from ct_mjlab.envs.chuanliantui.fudan_ppo_step.train import train as train_step
        return train_step(args)
    if args.task == "fudan_ppo_walk":
        return train_fudan(args)
    if args.task != "smp" or args.smp_prior is None:
        raise ValueError("Only retained BC/SMP PPO is supported; use --task smp --smp-prior, or ct_mjlab.supermimic")
    env_cfg, train_cfg = task_registry.get_cfgs(args.task)
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.iterations is not None:
        train_cfg.max_iterations = args.iterations
    env_cfg.seed = train_cfg.seed
    if args.smp_prior is not None:
        from ct_mjlab.smp.ppo import (configure_smp, policy_observation_contract,
                                     checkpoint_smp_weight, checkpoint_bc_finetune)
        contract=policy_observation_contract(args.bc_init or getattr(args, 'ppo_init', None) or args.resume,
                                             bc=args.bc_init is not None)
        weight = getattr(args, 'smp_weight', None)
        if weight is None:
            weight = checkpoint_smp_weight(args.resume)
        configure_smp(env_cfg, train_cfg, args.smp_prior,policy_contract=contract,reward_weight=weight,
                      bc_finetune=getattr(args, 'bc_finetune', False) or checkpoint_bc_finetune(args.resume))
    env, env_cfg = task_registry.make_env(
        args.task, env_cfg=env_cfg, train_cfg=train_cfg, num_envs=args.num_envs, device=args.device)
    viewer = None
    try:
        runner, train_cfg = task_registry.make_alg_runner(
            env, args.task, train_cfg=train_cfg, log_dir='default', resume=args.resume,
            run_name=args.run_name, device=args.device)
        if args.bc_init is not None:
            runner.initialize_from_bc(args.bc_init)
        if getattr(args, 'ppo_init', None) is not None:
            runner.initialize_from_ppo(args.ppo_init)
        if getattr(args, 'phase_mix', False):
            runner.enable_phase_mixing()
        if getattr(args, 'wheel_std', None) is not None:
            runner.alg.set_wheel_std(args.wheel_std)
        from mjlab.utils.os import dump_yaml
        log_dir = Path(runner.logger.log_dir)
        dump_yaml(log_dir / 'params' / 'env.yaml', asdict(env_cfg))
        dump_yaml(log_dir / 'params' / 'agent.yaml', asdict(train_cfg))
        runner.add_git_repo_to_log(__file__)
        if args.smp_prior is not None:
            import shutil
            shutil.copy2(args.smp_prior, log_dir / 'smp_prior.pt')
        if args.smp_prior is not None:
            import shutil
            source = Path(__file__).resolve().parents[1]
            shutil.copytree(source, log_dir / 'snapshot' / 'ct_mjlab',
                            ignore=shutil.ignore_patterns('__pycache__'))
        print(f'Training output: {log_dir}', flush=True)
        if args.viewer == 'viser':
            viewer, original_step = training_viewer(env, args.viser_port)
        runner.learn(num_learning_iterations=train_cfg.max_iterations)
    finally:
        if viewer is not None:
            env.step = original_step
            viewer.stop()
        env.close()



def train_fudan(args):
    import json
    import time
    import torch
    from ct_mjlab.fudan_ppo_walk.contract import RESET_CONTRACT, RESET_V2_CONTRACT
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config, from_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import command_config, configure_demo, configure_height_range, LEGACY_COMMAND_SAMPLING
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_dr_scale, dr_record
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha, snapshot
    if args.smp_weight is not None or any(getattr(args, name, None) for name in ('smp_prior', 'bc_init', 'ppo_init', 'phase_mix', 'wheel_std', 'bc_finetune', 'viewer')):
        raise ValueError('SMP/BC options and the generic viewer do not apply to Fudan training')
    if args.num_envs is None or args.log_dir is None or args.precheck is None:
        raise ValueError('Fudan training requires --num-envs, --log-dir and --precheck')
    if (args.deadline is None) == (args.iterations is None):
        raise ValueError('Fudan training requires exactly one deadline or iteration budget')
    if args.preserve_history_v2 and args.migrate_history_v2:
        raise ValueError('History preservation and migration are mutually exclusive')
    if not args.device.startswith('cuda'):
        raise ValueError('Fudan training requires the GPU physical backend')
    torch.set_num_threads(1)
    source = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume is not None else {}
    if args.preserve_history_v2 and (args.resume is None or source.get('reset_contract') != RESET_V2_CONTRACT):
        raise ValueError('--preserve-history-v2 requires a source v2 checkpoint')
    target_reset = RESET_V2_CONTRACT if args.preserve_history_v2 else RESET_CONTRACT
    env_cfg, train_cfg = task_registry.get_cfgs(args.task)
    configure_dr_scale(env_cfg, getattr(args, 'dr_scale', 1.))
    if getattr(args, 'walk_vx_accel_limit', None) is not None:
        env_cfg.commands.vx_accel_limit = args.walk_vx_accel_limit
    ground = getattr(args, 'walk_ground_friction_range', None)
    if ground is not None:
        env_cfg.domain_rand.ground_friction_range = ground
    if getattr(args, 'walk_antishake_10hz', False):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.roll_antishake import configure
        configure(env_cfg, True)
    if getattr(args, 'walk_parking_fix', False):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.parking_fix import configure
        configure(env_cfg, True)
    if getattr(args, 'walk_low_height_wheel_dr', False):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.low_height_wheel_dr import configure
        configure(env_cfg, True)
    if getattr(args, 'walk_pitch_step3', False):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.pitch_step3 import configure
        configure(env_cfg, True)
        if getattr(args, 'walk_reversal_ratio', None) is not None:
            if not getattr(env_cfg, 'walk_pitch_step3', False):
                raise ValueError('--walk-reversal-ratio requires active --walk-pitch-step3')
            env_cfg.commands.reversal_env_ratio = args.walk_reversal_ratio
    if getattr(args, 'walk_parking_hip_hold', False):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.parking_hip_hold import configure
        configure(env_cfg, True)
    if getattr(args, "walk_parking_damping", False):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.parking_damping import configure
        configure(env_cfg, True)
    if args.seed is not None:
        train_cfg.seed = args.seed
    env_cfg.reset_contract = target_reset
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import record as terrain_record, PLANE
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.drop_slope import configure as course
    course(env_cfg, getattr(args, 'terrain', None), getattr(args, 'walk_gentle', None),
           fast=getattr(args, 'walk_fast_approach', False),
           pitch_gate=getattr(args, 'walk_pitch_gated_tracking', False))
    if getattr(args, 'walk_fudan_rewards', False):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import configure_fudan_plane_rewards
        configure_fudan_plane_rewards(env_cfg)
    configure_height_range(env_cfg, getattr(args, 'walk_height_range', None))
    if getattr(args, 'walk_demo', False):
        configure_demo(env_cfg, short_stop=getattr(args, 'walk_short_stop', False))
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import critic_record, LEGACY_CRITIC
    if getattr(args, 'critic_height_scan', False):
        env_cfg.observations.critic_height_scan = True
    if getattr(args, 'walk_push', False):
        env_cfg.domain_rand.push_robots = True
    disturbances = from_task_config(env_cfg)
    proof = json.loads(args.precheck.read_text())
    if getattr(env_cfg, 'walk_pitch_step3', False):
        ratio = env_cfg.commands.reversal_env_ratio
        if (proof.get('dr', {}).get('walk_pitch_step3', {}).get('reversal_env_ratio') != ratio
                or proof.get('command_sampling', {}).get('reversal_env_ratio') != ratio):
            raise ValueError('Walk reversal ratio differs from the precheck')
    if ground is not None:
        measured = proof.get('ground_friction', {})
        if not measured.get('passed') or measured.get('range') != ground or proof.get('dr') != dr_record(env_cfg):
            raise ValueError('Walk ground friction range differs from the measured precheck')
    hip_spring_dr = any(any(getattr(env_cfg.domain_rand, field, ())) for field in
        ('hip_friction_range', 'spring_force_bias_range', 'spring_force_bias_diff_range'))
    if ('dr' in proof or env_cfg.dr_scale != 1. or hip_spring_dr) and proof.get('dr') != dr_record(env_cfg):
        raise ValueError('Physical precheck randomization ranges or noise differ from training')
    if (env_cfg.dr_scale != 1. or hip_spring_dr) and proof.get('parameter_source') != 'actual_training_startup':
        raise ValueError('This randomization recipe requires a precheck using actual training parameters')
    if ('reward_scales' in proof or hip_spring_dr) and proof.get('reward_scales') != env_cfg.rewards.scales:
        raise ValueError('Physical precheck reward scales differ from training')
    if getattr(args, 'walk_pitch_gated_tracking', False) and not proof.get('pitch_gate', {}).get('passed'):
        raise ValueError('Missing pitch gate precheck')
    if getattr(args, 'walk_fast_approach', False) and not proof.get('fast_approach', {}).get('passed'):
        raise ValueError('Missing fast approach precheck')
    if proof.get('terrain', PLANE) != terrain_record(env_cfg):
        raise ValueError('Physical precheck terrain differs from training')
    if proof.get('critic_observation', LEGACY_CRITIC) != critic_record(env_cfg):
        raise ValueError('Physical precheck critic observation differs from training')
    if getattr(env_cfg, 'walk_parking_hip_hold', False):
        gate = proof.get('parking_hip_hold', {})
        if (not gate.get('passed') or gate.get('core_hits') != 0 or gate.get('tail_hits') != 2000
                or not gate.get('reward_match') or proof.get('optimizer_updates') != 0
                or proof.get('validation_engine') != 'gpu' or not proof.get('parking_physics', {}).get('passed')):
            raise ValueError('Walk hip hold requires a passed zero-update GPU brake gate')
        if args.resume is None or proof.get('parking_checkpoint_sha256') != sha(args.resume):
            raise ValueError('Hip hold checkpoint differs from --resume')
    if getattr(env_cfg, "walk_parking_damping", False):
        gate = proof.get("parking_damping", {})
        if not gate.get("passed") or proof.get("optimizer_updates") != 0 or proof.get("validation_engine") != "gpu":
            raise ValueError("Walk parking damping requires a passed zero-update GPU brake gate")
        if args.resume is None or proof.get("parking_checkpoint_sha256") != sha(args.resume):
            raise ValueError("Parking damping checkpoint differs from --resume")
    if not proof['passed'] or proof.get('reset_contract') != target_reset or proof.get('kind') != 'physical-visible-precheck' or (proof.get('num_envs') != 20) or (proof.get('physics_steps', 0) <= 0):
        raise ValueError('A passed current reset/history physical precheck is required; older prechecks cannot approve this recipe')
    if getattr(env_cfg, 'walk_parking_fix', False):
        parking_physics = proof.get('parking_physics', {})
        if not parking_physics.get('passed') or parking_physics.get('physics_steps', 0) < 2000:
            raise ValueError('--walk-parking-fix requires a passed GPU low-height parking precheck')
        if args.resume is not None and proof.get('parking_checkpoint_sha256') != sha(args.resume):
            raise ValueError('Parking physical precheck checkpoint differs from --resume')
    if getattr(env_cfg, 'walk_low_height_wheel_dr', False):
        physics = proof.get('parking_physics', {})
        if not physics.get('passed') or physics.get('physics_steps', 0) < 2000 or not physics.get('wheel_friction'):
            raise ValueError('--walk-low-height-wheel-dr requires a passed three-height GPU wheel-friction precheck')
        if args.resume is not None and proof.get('parking_checkpoint_sha256') != sha(args.resume):
            raise ValueError('Low-height physical precheck checkpoint differs from --resume')
    if getattr(env_cfg.commands, 'reversal_env_ratio', 0.) > 0. and not proof.get('step3', {}).get('passed'):
        raise ValueError('Combined Walk recipe requires a passed reversal precheck')
    if from_record(proof.get('disturbances')) != disturbances:
        raise ValueError('Physical precheck disturbance settings differ from the requested training settings')
    if disturbances.pushes and proof.get('push_count') != [1] * 20:
        raise ValueError('Walk push requires one verified push per precheck environment')
    if proof.get('command_sampling', LEGACY_COMMAND_SAMPLING) != command_config(env_cfg):
        raise ValueError('Physical precheck command sampling differs from the requested training settings')
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import posture_reward
    if getattr(env_cfg, 'walk_pitch_step3', False) and posture_reward.from_task_config(env_cfg) == posture_reward.LEGACY:
        raise ValueError('walk_pitch_step3 pitch term conflicts with the legacy orientation penalty')
    if posture_reward.from_record(proof.get('posture_reward')) != posture_reward.from_task_config(env_cfg):
        raise ValueError('Physical precheck posture reward differs from the requested training settings')
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import height_reward
    if height_reward.from_record(proof.get('height_reward')) != height_reward.from_task_config(env_cfg):
        raise ValueError('Physical precheck height reward differs from the requested training settings')
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record,configure_response
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, timing_record
    from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_physics import record as wheel_record
    legacy_timing=dict(physics_dt=.002,pd_dt=.002,policy_dt=.01)
    if proof.get('control_timing',legacy_timing)!=timing_record(env_cfg):
        raise ValueError('Physical precheck PD/physics/policy timing differs from training')
    if proof.get('physical_wheel_model') != wheel_record(env_cfg.sim.wheel_model):
        raise ValueError('Physical precheck wheel plant differs from training')
    checked=FudanWalkCfg();configure_response(checked,proof.get('wheel_response'))
    if response_record(checked)!=response_record(env_cfg):
        raise ValueError('Physical precheck wheel response differs from the requested training settings')
    if args.migrate_history_v2 and args.resume is None:
        raise ValueError('--migrate-history-v2 requires --resume')
    if args.num_envs % train_cfg.algorithm.num_mini_batches:
        raise ValueError('Four equal reference minibatches required')
    if args.iterations is not None and args.iterations <= 0:
        raise ValueError('Iteration budget must be positive')
    if args.deadline is not None and time.time() >= args.deadline:
        raise ValueError('Training budget already expired')
    torch.manual_seed(train_cfg.seed)
    args.log_dir.mkdir(parents=True, exist_ok=False)
    snapshot(args.log_dir)
    env = None
    try:
        env, env_cfg = task_registry.make_env(
            args.task,
            env_cfg=env_cfg,
            train_cfg=train_cfg,
            num_envs=args.num_envs,
            seed=train_cfg.seed,
            device=args.device
        )
        options = {}
        if args.migrate_history_v2:
            options['migrate_history_v2'] = True
        if from_record(source.get('disturbances')) != disturbances:
            options['allow_disturbance_change'] = True
        if getattr(args, 'terrain', None) is not None:
            options['allow_terrain_change'] = True
        if getattr(args, 'critic_height_scan', False):
            options['allow_critic_observation_change'] = True
        runner, train_cfg = task_registry.make_alg_runner(
            env,
            args.task,
            train_cfg=train_cfg,
            log_dir=args.log_dir,
            resume=args.resume,
            resume_options=options,
            device=args.device
        )
        report = runner.learn_until(float('inf'), max_iterations=runner.iteration + args.iterations) if args.iterations is not None else runner.learn_until(args.deadline)
        print(json.dumps(report, indent=2), flush=True)
    except BaseException as exc:
        (args.log_dir / 'failure.json').write_text(json.dumps(dict(error=repr(exc), time=time.time()), indent=2) + '\n')
        if env is not None:
            import numpy as np
            np.savez_compressed(
                args.log_dir / 'failure_state.npz',
                qpos=env.env.sim.data.qpos.cpu().numpy(),
                qvel=env.env.sim.data.qvel.cpu().numpy()
            )
        raise
    finally:
        if env is not None:
            env.close()


def main(argv=None):
    args = get_args(__doc__, argv=argv, extra=(
        (('--log-dir',), dict(type=Path, default=None)),
        (('--deadline',), dict(type=float, default=None)),
        (('--precheck',), dict(type=Path, default=None)),
        (('--walk-fudan-rewards',), dict(action='store_true', help='Use the original 16 Fudan plane rewards')),
        (('--walk-demo',), dict(action='store_true', help='Assign 20%% of Walk episodes to the 19 cm driving demo')),
        (('--walk-short-stop',), dict(action='store_true', help='Short high-speed stops and +/-3 rad/s yaw with --walk-demo')),
        (('--walk-height-range',), dict(nargs=2, type=float, metavar=('MIN', 'MAX'), help='Walk command heights in metres, including parking')),
        (('--dr-scale',), dict(type=float, default=1., help='Fudan old-car tasks: scale physical randomization, noise and both delay ranges')),
        (('--walk-antishake-10hz',), dict(action='store_true', help='Walk-only training gyro perturbation and stronger action smoothing')),
        (('--walk-parking-fix',), dict(action='store_true', help='Walk-only parking rewards, height range and pitch inertia randomization')),
        (('--walk-low-height-wheel-dr',), dict(action='store_true', help='Walk-only low height coverage and independent wheel dry-friction randomization')),
        (('--walk-ground-friction-range',), dict(nargs=2, type=float, default=None, metavar=('LO', 'HI'),
                                                help='Walk-only sliding friction range for robot and terrain')),
        (('--walk-parking-hip-hold',), dict(action='store_true', help='Stabilize hips while preserving wheel corrections at rest')),
        (("--walk-parking-damping",), dict(action="store_true", help="Walk low-speed wheel and body damping")),
        (('--walk-pitch-step3',), dict(action='store_true', help='Walk-only large-pitch log-tail penalty and 5%% full-reversal sampling without parking_fix')),
        (('--walk-reversal-ratio',), dict(type=float, default=None, help='Override the Walk pitch-step3 reversal episode fraction')),
        (('--walk-vx-accel-limit',), dict(type=float, default=None,
                                        help='Walk-only policy-step vx command acceleration limit in m/s^2')),
        (('--walk-push',), dict(action='store_true', help='Enable periodic impulse pushes for Walk')),
        (('--walk-fast-approach',), dict(action='store_true', help='Walk fast drop/slope initial speeds')),
        (('--walk-pitch-gated-tracking',), dict(action='store_true', help='Fade only positive Walk velocity tracking between 5 and 10 degrees')),
        (('--walk-gentle',), dict(default=None, help='Walk opt-in YAML posture profile')),
        (('--terrain',), dict(choices=('plane', 'regions', 'drop_slope'), default=None,
                             help='Fudan walk: explicit flat or continuous pyramid/rough regions')),
        (('--critic-height-scan',), dict(action='store_true',
                                      help='Fudan walk: replace77 repeated heights with privileged terrain rays')),
        (('--preserve-history-v2',), dict(action='store_true')),
        (('--migrate-history-v2',), dict(action='store_true')),
        (('--jump-peak',), dict(action='store_true', help='Train for maximum simultaneous wheel clearance')),
        (('--jump-peak-additive',), dict(action='store_true', help='Add Jump wheel peak reward while retaining flight height')),
        (('--jump-peak-additive-short-delay',), dict(action='store_true', help='Widen Jump hip pure-delay DR lower bounds by -2 ms from additive-peak v6')),
        (('--jump-sensor-dr',), dict(action='store_true', help='Preload Jump with 0-5ms sensor delay, WALK PD/motor randomization and WALK observation noise')),
        (('--jump-real-handoff',), dict(action='store_true', help='Preload Jump with measured-delay randomization and 120ms touchdown stabilization')),
        (('--jump-preload',), dict(action='store_true', help='Prepare support before Jump touchdown')),
        (('--jump-stop-sink',), dict(action='store_true', help='Train Jump to stop sinking after both wheels load')),
        (('--jump-landing',), dict(action='store_true', help='Use phase rewards for Jump landing')),
        (('--jump-clean-contact',), dict(action='store_true', help='Penalize Jump non-wheel ground contact and low clearance during training')),
        (('--iterations',), dict(type=int, default=None, help='Override max_iterations')),
        (('--low-randomization',), dict(action='store_true', help='2027 wheelleg: reduced training perturbations')),
        (('--restore-randomization',), dict(action='store_true',
                                          help='2027 wheelleg: resume from reduced to default training perturbations')),
        (('--run-name',), dict(default='')),
        (('--viewer',), dict(choices=('viser',), default=None,
                            help='Show the actual training rollouts in a browser')),
        (('--viser-port',), dict(type=int, default=8093)),
        (('--resume',), dict(type=Path, default=None, help='Continue from a model_*.pt of the selected task')),
        (('--smp-prior',), dict(type=Path, default=None, help='Frozen prior_N.pt; enable SMP PPO with normal ground starts')),
        (('--smp-weight',), dict(type=float, choices=(0., 1.), default=None,
                               help='0: matched task-only comparison; default1 or resume checkpoint value')),
        (('--bc-init',), dict(type=Path, default=None, help='Initialize the SMP PPO actor from an aligned BC checkpoint')),
        (('--ppo-init',), dict(type=Path, default=None, help='Adjacent Isaac reward recipe: keep actor, fresh critic/optimizer')),
        (('--phase-mix',), dict(action='store_true', help='Physically stagger normal20s episodes before tight-v2 PPO sampling')),
        (('--wheel-std',), dict(type=float, choices=(.005, .01, .02, .05), default=None,
                              help='Tight-v2 fixed wheel exploration; leg std stays0.001')),
        (('--bc-finetune',), dict(nargs='?', const='v1', default=False, choices=('v1', 'v2', 'isaac-standup', 'isaac-standup-v2', 'isaac-standup-v3'),
                                help='Nominal BC refinement; isaac-standup uses Isaac pre-unlock task rewards')),
    ))
    if args.low_randomization and args.task not in WHEELLEG_TASKS:
        raise SystemExit('--low-randomization requires a 2027 wheelleg task')
    if args.jump_peak_additive_short_delay and (args.task != 'fudan_ppo_jump' or
            args.jump_real_handoff or args.jump_sensor_dr or args.jump_clean_contact):
        raise SystemExit('--jump-peak-additive-short-delay requires the unmodified Jump additive-peak recipe')
    if args.dr_scale != 1. and args.task not in ('fudan_ppo_walk', 'fudan_ppo_step', 'fudan_ppo_jump', 'fudan_ppo_down', 'fudan_ppo_up'):
        raise SystemExit('--dr-scale requires a Fudan old-car task')
    if args.walk_antishake_10hz and args.task != 'fudan_ppo_walk':
        raise SystemExit('--walk-antishake-10hz requires --task fudan_ppo_walk')
    if args.walk_parking_fix and args.task != 'fudan_ppo_walk':
        raise SystemExit('--walk-parking-fix requires --task fudan_ppo_walk')
    if args.walk_low_height_wheel_dr and args.task != 'fudan_ppo_walk':
        raise SystemExit('--walk-low-height-wheel-dr requires --task fudan_ppo_walk')
    if args.walk_ground_friction_range is not None:
        if args.task != 'fudan_ppo_walk':
            raise SystemExit('--walk-ground-friction-range requires --task fudan_ppo_walk')
        lo, hi = args.walk_ground_friction_range
        if not 0 < lo <= hi < math.inf:
            raise SystemExit('--walk-ground-friction-range requires finite 0 < LO <= HI')
    if args.walk_parking_hip_hold and args.task != 'fudan_ppo_walk':
        raise SystemExit('--walk-parking-hip-hold requires --task fudan_ppo_walk')
    if args.walk_parking_hip_hold and (args.walk_parking_fix or args.walk_parking_damping):
        raise ValueError('--walk-parking-hip-hold is mutually exclusive with parking fix and damping')
    if args.walk_parking_damping and args.task != "fudan_ppo_walk":
        raise SystemExit("--walk-parking-damping requires --task fudan_ppo_walk")
    if args.walk_parking_damping and args.walk_parking_fix:
        raise ValueError("--walk-parking-damping and --walk-parking-fix are mutually exclusive")
    if (args.walk_fast_approach or args.walk_pitch_gated_tracking) and args.task != 'fudan_ppo_walk':
        raise SystemExit('Fast approach and pitch gate require --task fudan_ppo_walk')
    if args.walk_gentle and args.task != 'fudan_ppo_walk':
        raise SystemExit('--walk-gentle requires --task fudan_ppo_walk')
    if args.walk_push and args.task != 'fudan_ppo_walk':
        raise SystemExit('--walk-push requires --task fudan_ppo_walk')
    if args.walk_reversal_ratio is not None:
        if args.task != 'fudan_ppo_walk' or not args.walk_pitch_step3:
            raise SystemExit('--walk-reversal-ratio requires --task fudan_ppo_walk and --walk-pitch-step3')
        if not 0. < args.walk_reversal_ratio <= .5:
            raise SystemExit('--walk-reversal-ratio requires 0 < RATIO <= 0.5')
    if args.walk_vx_accel_limit is not None:
        if args.task != 'fudan_ppo_walk':
            raise SystemExit('--walk-vx-accel-limit requires --task fudan_ppo_walk')
        if not math.isfinite(args.walk_vx_accel_limit) or args.walk_vx_accel_limit <= 0.:
            raise SystemExit('--walk-vx-accel-limit requires a finite positive value')
    if args.walk_pitch_step3 and args.task != 'fudan_ppo_walk':
        raise SystemExit('--walk-pitch-step3 requires --task fudan_ppo_walk')
    if args.walk_pitch_step3 and args.walk_parking_fix:
        raise SystemExit('--walk-pitch-step3 and --walk-parking-fix are mutually exclusive')
    if args.restore_randomization and args.task not in WHEELLEG_TASKS:
        raise SystemExit('--restore-randomization requires a 2027 wheelleg task')
    if args.task in ('fudan_ppo_walk', 'fudan_ppo_step', 'fudan_ppo_jump', 'fudan_ppo_down', 'fudan_ppo_up', *WHEELLEG_TASKS):
        if args.preserve_history_v2 and args.migrate_history_v2:
            raise SystemExit(2)
        return train(args)
    # Fail before building the GPU environment.
    if '/' in args.run_name or '\\' in args.run_name:
        raise SystemExit('--run-name must be a label, not a path')
    if args.resume is not None and not args.resume.is_file():
        raise SystemExit(f'--resume checkpoint not found: {args.resume}')
    if args.smp_prior is not None and (args.iterations is None or args.iterations < 1):
        raise SystemExit('SMP PPO requires an explicit positive --iterations budget')
    if args.smp_weight is not None and args.smp_prior is None:
        raise SystemExit('--smp-weight requires --smp-prior')
    if args.bc_init is not None and (args.resume is not None or args.smp_prior is None or not args.bc_init.is_file()):
        raise SystemExit('--bc-init requires an existing BC checkpoint, --smp-prior and no --resume')
    if args.ppo_init is not None and (args.bc_init is not None or args.resume is not None or
            args.smp_prior is None or args.bc_finetune not in ('isaac-standup-v2', 'isaac-standup-v3') or not args.ppo_init.is_file()):
        raise SystemExit('--ppo-init requires Isaac v1 checkpoint, --smp-prior, --bc-finetune isaac-standup-v2/v3 and no --bc-init/--resume')
    if args.bc_finetune and (args.smp_prior is None or (args.bc_init is None and args.resume is None and args.ppo_init is None)):
        raise SystemExit('--bc-finetune requires --smp-prior and --bc-init or a refinement --resume')
    if args.phase_mix and (args.smp_prior is None or args.bc_finetune not in ('isaac-standup-v2', 'isaac-standup-v3')):
        raise SystemExit('--phase-mix requires --smp-prior and --bc-finetune isaac-standup-v2/v3')
    if args.wheel_std is not None and (args.smp_prior is None or args.bc_finetune not in ('isaac-standup-v2', 'isaac-standup-v3')):
        raise SystemExit('--wheel-std requires --smp-prior and --bc-finetune isaac-standup-v2/v3')
    train(args)


if __name__ == '__main__':
    main()
