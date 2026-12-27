"""Bounded first-round runner; optimizer and physical budgets are explicit."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import torch
from torch.utils.tensorboard import SummaryWriter
from ct_mjlab.fudan_ppo_walk.contract import CONTRACT, REFERENCE, PPO_CONFIG, make_network, RESET_CONTRACT, RESET_V2_CONTRACT, WEIGHTS, validate_network_contract
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfgPPO, dr_record, section_dict, timing_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import FudanEnv
from ct_mjlab.rsl_rl.algorithms.fudan_ppo import PPO
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import DisturbanceConfig, from_record
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import LEGACY_COMMAND_SAMPLING
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk import posture_reward, height_reward
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.wheel_motor import response_record

class BudgetStop(Exception):
    pass

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def initialize_rollout(env):
    obs, critic, history = env.reset()
    env.episode_steps.copy_(torch.randint_like(env.episode_steps, high=env.max_episode_length))
    if hasattr(env, 'demo_commands'):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.commands import DEMO_MODE, SHORT_STOP_MODE
        # 普通回合随机错开，演示回合从头开始，避免首次超时截断动作。
        demo = (env.command_mode == DEMO_MODE) | (env.command_mode == SHORT_STOP_MODE)
        env.episode_steps[demo] = 0
        env.command_elapsed[demo] = 0
    env.env.episode_length_buf.copy_(env.episode_steps)
    return (obs, critic, history)

class FudanRunner:
    contract = CONTRACT

    def __init__(self, env, train_cfg=None, log_dir=None, device='cuda:0'):
        self.env = env if isinstance(env, FudanEnv) else FudanEnv(physics_env=env.unwrapped, device=device)
        self.train_cfg = FudanWalkCfgPPO() if train_cfg is None else train_cfg
        self.ppo_config = section_dict(self.train_cfg.algorithm)
        self.num_steps_per_env = self.train_cfg.runner.num_steps_per_env
        self.device = device
        self.policy = make_network(self.train_cfg).to(device)
        self.alg = PPO(self.policy, device=device, optimizer_step=self.optimizer_step, **self.ppo_config)
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, [25], [144], [125], [6])
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.log_dir))
        self.iteration = 0
        self.transitions = 0
        self.primary_updates = 0
        self.encoder_updates = 0
        self.initialization = f'random_from_scratch_seed_{self.train_cfg.seed}'
        self.resume_from = None
        self.history_migration = None
        self.deadline = float('inf')
        self.partial_update = False

    def optimizer_step(self, optimizer, counter):
        if time.time() >= self.deadline:
            raise BudgetStop()
        if any((p.grad is not None and (not torch.isfinite(p.grad).all()) for group in optimizer.param_groups for p in group['params'])):
            raise FloatingPointError('Non-finite optimizer gradient')
        # 成功更新后计数，保持先PPO、后Encoder的原有次序。
        result = optimizer.step()
        setattr(self, counter, getattr(self, counter) + 1)
        return result

    def load(self, path, *, migrate_history_v2=False, allow_disturbance_change=False, allow_terrain_change=False,
             allow_critic_observation_change=False):
        validate_network_contract(self.train_cfg)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import record as terrain_record, PLANE
        source_terrain = checkpoint.get('terrain', PLANE)
        target_terrain = terrain_record(self.env.cfg)
        if source_terrain != target_terrain and not allow_terrain_change:
            raise ValueError('Terrain differs; select --terrain explicitly with a matching regional precheck')
        if checkpoint.get('task', 'fudan_ppo_walk') != getattr(self.env, 'task_name', 'fudan_ppo_walk'):
            raise ValueError('Cross-task continuation requires explicit policy initialization, not --resume')
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import critic_record, LEGACY_CRITIC
        source_critic = checkpoint.get('critic_observation', LEGACY_CRITIC)
        target_critic = critic_record(self.env.cfg)
        if source_critic != target_critic and not allow_critic_observation_change:
            raise ValueError('Critic observation differs; select --critic-height-scan with a matching precheck')
        source_posture = posture_reward.from_record(checkpoint.get('posture_reward'))
        source_disturbances = from_record(checkpoint.get('disturbances'))
        target_disturbances = getattr(self.env, 'disturbance_config', DisturbanceConfig())
        control_migration = False
        if target_disturbances.direct_can and not source_disturbances.direct_can:
            from ct_mjlab.envs.chuanliantui.direct_can import source_config
            from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_task_config
            control_migration = source_disturbances == from_task_config(source_config(self.env.cfg, checkpoint))
        if source_disturbances != target_disturbances and not (allow_disturbance_change or control_migration):
            raise ValueError('Disturbance settings differ; use config.py with a matching precheck through the training entry')
        target_contract = getattr(self.env, 'reset_contract', RESET_CONTRACT)
        source_contract = checkpoint.get('reset_contract')
        migration = migrate_history_v2 and source_contract == RESET_V2_CONTRACT and (target_contract == RESET_CONTRACT)
        if migrate_history_v2 and (not migration):
            raise ValueError('Explicit history migration only supports PD-centred v2 to noisy5/clipped v3')
        source_ppo = {k: v for k, v in checkpoint['config'].items() if k != 'symmetry_loss_coef'}
        target_ppo = {k: v for k, v in self.ppo_config.items() if k != 'symmetry_loss_coef'}
        if (
            checkpoint['contract'] != self.contract
            or (
                source_contract != target_contract
                and not migration
            )
            or checkpoint['reference'] != REFERENCE
            or source_ppo != target_ppo
        ):
            raise ValueError('Checkpoint recipe or reset contract differs from this training task')
        if checkpoint['partial_update']:
            raise ValueError('Cannot resume a partial rollout/update checkpoint')
        iterations = checkpoint['iterations']
        if (
            iterations <= 0
            or checkpoint['primary_updates'] != iterations * self.ppo_config['num_learning_epochs'] * self.ppo_config['num_mini_batches']
            or checkpoint['encoder_updates'] != iterations * self.ppo_config['num_learning_epochs'] * self.ppo_config['num_mini_batches']
        ):
            raise ValueError('Checkpoint update counters differ from this training task')
        source_num_envs = checkpoint.get('num_envs')
        if source_num_envs is None:
            if checkpoint['initialization'] != 'random_from_scratch_seed_1':
                raise ValueError('Legacy resumed checkpoint lacks environment/clock metadata')
            source_num_envs = checkpoint['transitions'] // (iterations * self.num_steps_per_env)
            if source_num_envs <= 0 or checkpoint['transitions'] != iterations * source_num_envs * self.num_steps_per_env:
                raise ValueError('Legacy checkpoint rollout counters are inconsistent')
        self.policy.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.alg.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.alg.extra_optimizer.load_state_dict(checkpoint['encoder_optimizer_state_dict'])
        # Adam参数组和自适应学习率对象必须一起恢复。
        self.alg.learning_rate = self.alg.optimizer.param_groups[0]['lr']
        self.iteration = iterations
        self.transitions = checkpoint['transitions']
        self.primary_updates = checkpoint['primary_updates']
        self.encoder_updates = checkpoint['encoder_updates']
        self.env.speed_limit = checkpoint['speed_limit']
        if getattr(self.env, 'task_name', 'fudan_ppo_walk') == 'fudan_ppo_walk':
            # 旧模型可能已升到 3 m/s，续训不超过当前课程上限。
            self.env.speed_limit = min(self.env.speed_limit, self.env.cfg.commands.velocity_max)
        if getattr(self.env.cfg, 'walk_slope_trial', False):
            from copy import deepcopy
            teacher_path = Path(getattr(self.env.cfg, 'walk_teacher_checkpoint', ''))
            expected_sha = getattr(self.env.cfg, 'walk_teacher_sha256', None)
            if not teacher_path.is_file() or not expected_sha:
                raise ValueError('walk_slope_trial requires the frozen A6400 teacher checkpoint and its sha256')
            if sha(teacher_path) != expected_sha:
                raise ValueError('Frozen A6400 teacher checkpoint sha256 differs')
            teacher_source = torch.load(teacher_path, map_location=self.device, weights_only=False)
            teacher = deepcopy(self.policy).eval()
            teacher.load_state_dict(teacher_source['model_state_dict'], strict=True)
            teacher.requires_grad_(False)
            self.alg.teacher = teacher
            self.alg.flat_count = round(
                self.env.num_envs * float(getattr(self.env.cfg, 'walk_flat_fraction', .85)))
        self.env.total_steps = checkpoint.get('policy_steps', self.transitions // source_num_envs + 1)
        self.env.env.common_step_counter = self.env.total_steps
        self.initialization = 'resumed_learning_state_fresh_environment'
        self.resume_from = dict(path=str(Path(path).resolve()), sha256=sha(path), iterations=iterations)
        self.history_migration = dict(
            source_reset_contract=source_contract,
            target_reset_contract=target_contract,
            source=self.resume_from,
            changed=['initial_history_fill', 'history_clip_order'],
            learning_state_reset=False,
            physical_reset_changed=False
        ) if migration else checkpoint.get('history_migration')
        # 恢复完整学习状态；物理回合/历史仍按原规则重新初始化。
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['cuda_rng']])
        restored = dict(
            source=self.resume_from,
            iterations=self.iteration,
            transitions=self.transitions,
            primary_updates=self.primary_updates,
            encoder_updates=self.encoder_updates,
            learning_rate=self.alg.learning_rate,
            speed_limit=self.env.speed_limit,
            source_num_envs=source_num_envs,
            num_envs=self.env.num_envs,
            policy_steps=self.env.total_steps,
            environment_reinitialized=True,
            source_reset_contract=source_contract,
            target_reset_contract=target_contract,
            history_migration=self.history_migration,
            source_disturbances=source_disturbances.record(), direct_can_migration=control_migration,
            disturbances=target_disturbances.record(),
            source_command_sampling=checkpoint.get('command_sampling', LEGACY_COMMAND_SAMPLING),
            source_terrain=source_terrain,
            terrain=target_terrain,
            source_critic_observation=source_critic,
            critic_observation=target_critic,
            critic_learning_state_reset=False,
            command_sampling=getattr(self.env, 'command_sampling', LEGACY_COMMAND_SAMPLING),
            source_posture_reward=source_posture,
            posture_reward=posture_reward.from_record(getattr(self.env, 'posture_reward_profile', None)),
            source_height_reward=height_reward.from_record(checkpoint.get('height_reward')),
            height_reward=self.height_profile(),
            source_wheel_response=checkpoint.get('wheel_response'),
            wheel_response=response_record(self.env.cfg),
            symmetry_loss_coef=float(self.ppo_config.get('symmetry_loss_coef', 0.0)),
            restoration='Learning state and RNG restored; physics/history/episode state restarts'
        )
        if hasattr(self.env.cfg, 'dr_scale'):
            restored.update(source_dr=checkpoint.get('dr'), dr=dr_record(self.env.cfg))
        (self.log_dir / 'restore_report.json').write_text(json.dumps(restored, indent=2) + '\n')
        return restored

    def height_profile(self):
        return height_reward.from_task_config(self.env.cfg)

    def checkpoint_metadata(self):
        from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.terrain import record, critic_record
        cfg = self.env.cfg
        metadata = dict(terrain=record(cfg), critic_observation=critic_record(cfg))
        if hasattr(cfg, 'dr_scale'):
            metadata.update(dr_scale=cfg.dr_scale, dr=dr_record(cfg))
        if getattr(cfg, 'walk_slope_trial', False):
            fraction = float(getattr(cfg, 'walk_flat_fraction', .85))
            metadata['teacher'] = dict(
                checkpoint=str(getattr(cfg, 'walk_teacher_checkpoint', '')),
                checkpoint_sha256=getattr(cfg, 'walk_teacher_sha256', None),
                imitation_weight=1.0, flat_env_fraction=fraction,
                flat_env_count=int(round(self.env.num_envs * fraction)),
                lr_caps=[.00015, .00005], frozen=True)
        return metadata

    def save(self, name):
        from ct_mjlab.envs.chuanliantui.fitted_leg_load import parameter_record
        path = self.log_dir / name
        torch.save(
            dict(
                contract=self.contract,
                physical_leg_load=self.env.action.leg_load.record if self.env.action.leg_load is not None else parameter_record(False),
                physical_wheel_model=self.env.wheel_physics_profile,
                wheel_response=response_record(self.env.cfg),
                control=section_dict(self.env.cfg.control),
                control_timing=timing_record(self.env.cfg),
                reset_contract=getattr(self.env, 'reset_contract', RESET_CONTRACT),
                reference=REFERENCE,
                model_state_dict=self.policy.state_dict(),
                optimizer_state_dict=self.alg.optimizer.state_dict(),
                encoder_optimizer_state_dict=self.alg.extra_optimizer.state_dict(),
                iterations=self.iteration,
                transitions=self.transitions,
                primary_updates=self.primary_updates,
                encoder_updates=self.encoder_updates,
                partial_update=self.partial_update,
                speed_limit=self.env.speed_limit,
                config=self.ppo_config,
                initialization=self.initialization,
                resume_from=self.resume_from,
                history_migration=getattr(self, 'history_migration', None),
                disturbances=getattr(self.env, 'disturbance_config', DisturbanceConfig()).record(),
                command_sampling=getattr(self.env, 'command_sampling', LEGACY_COMMAND_SAMPLING),
                posture_reward=posture_reward.from_record(getattr(self.env, 'posture_reward_profile', None)),
                height_reward=self.height_profile(),
                reward_names=list(self.env.cfg.rewards.scales),
                num_envs=self.env.num_envs,
                policy_steps=self.env.total_steps,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
                **self.checkpoint_metadata()
            ),
            path
        )
        return path

    def initialize_rollout(self):
        return initialize_rollout(self.env)

    def log_task_metrics(self):
        pass

    def learn_until(self, deadline, max_iterations=None):
        initial_iteration = self.iteration
        initial_transitions = self.transitions
        initial_primary_updates = self.primary_updates
        initial_encoder_updates = self.encoder_updates
        self.deadline = deadline
        start = time.time()
        last_iteration_s = self.train_cfg.runner.minimum_iteration_s
        self.save('model_initial.pt')
        if time.time() >= deadline:
            raise BudgetStop()
        obs, critic, history = self.initialize_rollout()
        stage_next = start + self.train_cfg.runner.stage_interval_s
        reward_names = tuple(self.env.cfg.rewards.scales)
        try:
            while (max_iterations is None or self.iteration < max_iterations) and time.time() + max(
                self.train_cfg.runner.minimum_iteration_s,
                last_iteration_s * self.train_cfg.runner.iteration_time_factor
            ) < deadline:
                tick = time.time()
                reward_sum = obs.new_zeros(())
                term_sums = obs.new_zeros(len(reward_names))
                with torch.inference_mode():
                    if hasattr(self.alg, 'teacher'):
                        self.alg.flat_count = self.env.env.flat_count
                    for _ in range(self.num_steps_per_env):
                        if time.time() >= deadline:
                            raise BudgetStop()
                        actions = self.alg.act(obs, history, critic)
                        obs, critic, reward, done, info, history = self.env.step(actions)
                        self.alg.process_env_step(reward, done, info, obs)
                        reward_sum += reward.mean()
                        term_sums += torch.stack([info['terms'][name] for name in reward_names]).mean(dim=1)
                        self.transitions += self.env.num_envs
                    self.alg.compute_returns(torch.cat((critic, self.policy.encode(history)), -1))
                losses = self.alg.update()
                self.iteration += 1
                last_iteration_s = time.time() - tick
                if hasattr(self.alg, 'teacher'):
                    self.writer.add_scalar('Slope/flat_mse', self.alg.flat_mse, self.iteration)
                    self.writer.add_scalar('Slope/flat_count', self.alg.flat_count, self.iteration)
                self.writer.add_scalar('Loss/value', losses[0], self.iteration)
                self.writer.add_scalar('Loss/policy', losses[1], self.iteration)
                self.writer.add_scalar('Loss/velocity_estimator', losses[3], self.iteration)
                if getattr(self.alg, 'symmetry_loss_coef', 0.0) > 0.0:
                    self.writer.add_scalar('Loss/symmetry', self.alg.last_symmetry_loss, self.iteration)
                    self.writer.add_scalar('Loss/encoder_symmetry', self.alg.last_encoder_symmetry_loss, self.iteration)
                mean_reward = (reward_sum / self.num_steps_per_env).item()
                term_means = (term_sums / self.num_steps_per_env).tolist()
                self.writer.add_scalar('Train/reward', mean_reward, self.iteration)
                for name, value in zip(reward_names, term_means):
                    self.writer.add_scalar(f'Rewards/{name}', value, self.iteration)
                self.writer.add_scalar('Train/speed_limit', self.env.speed_limit, self.iteration)
                self.writer.add_scalar('Train/learning_rate', self.alg.learning_rate, self.iteration)
                self.log_task_metrics()
                if self.iteration == initial_iteration + 1:
                    self.writer.flush()
                if self.iteration == initial_iteration + 1 or self.iteration % self.train_cfg.runner.print_interval == 0:
                    print(
                        json.dumps(dict(
                            iteration=self.iteration,
                            transitions=self.transitions,
                            primary_updates=self.primary_updates,
                            encoder_updates=self.encoder_updates,
                            elapsed_s=time.time() - start,
                            iteration_s=last_iteration_s,
                            reward=mean_reward
                        )),
                        flush=True
                    )
                if self.iteration % self.train_cfg.runner.save_interval == 0:
                    self.save(f'model_{self.iteration}.pt')
                if time.time() >= stage_next:
                    self.save(f'stage_{self.iteration}.pt')
                    stage_next += self.train_cfg.runner.stage_interval_s
            self.partial_update = False
        except BudgetStop:
            self.partial_update = True
        finally:
            path = self.save('model_final.pt')
            self.writer.flush()
            self.writer.close()
        report = dict(
            training_wall_s=time.time() - start,
            iterations=self.iteration,
            transitions=self.transitions,
            primary_updates=self.primary_updates,
            encoder_updates=self.encoder_updates,
            partial_update=self.partial_update,
            checkpoint=str(path),
            checkpoint_sha256=sha(path),
            num_envs=self.env.num_envs,
            transitions_per_iteration=self.env.num_envs * self.num_steps_per_env,
            minibatch=self.env.num_envs * self.num_steps_per_env // self.ppo_config['num_mini_batches'],
            stopped_by='iteration_budget' if max_iterations is not None and self.iteration >= max_iterations else 'fixed_wall_clock_budget',
            iteration_budget=None if max_iterations is None else max_iterations - initial_iteration,
            target_iteration=max_iterations,
            initial_iterations=initial_iteration,
            iterations_added=self.iteration - initial_iteration,
            transitions_added=self.transitions - initial_transitions,
            primary_updates_added=self.primary_updates - initial_primary_updates,
            encoder_updates_added=self.encoder_updates - initial_encoder_updates,
            reset_contract=getattr(self.env, 'reset_contract', RESET_CONTRACT),
            history_migration=getattr(self, 'history_migration', None),
            disturbances=getattr(self.env, 'disturbance_config', DisturbanceConfig()).record(),
            command_sampling=getattr(self.env, 'command_sampling', LEGACY_COMMAND_SAMPLING),
            posture_reward=posture_reward.from_record(getattr(self.env, 'posture_reward_profile', None)),
            height_reward=self.height_profile(),
            reward_names=list(self.env.cfg.rewards.scales),
            wheel_response=response_record(self.env.cfg),
            control=section_dict(self.env.cfg.control),
            control_timing=timing_record(self.env.cfg),
            resume_from=self.resume_from,
            behavior_accepted=False,
            reward_logging=f'weighted_clipped_mean_over_{self.num_steps_per_env}_steps_and_all_environments'
        )
        if hasattr(self.env.cfg, 'dr_scale'):
            report.update(dr_scale=self.env.cfg.dr_scale, dr=dr_record(self.env.cfg))
        (self.log_dir / 'training_report.json').write_text(json.dumps(report, indent=2) + '\n')
        return report

def snapshot(output):
    output = Path(output)
    source = Path(__file__).resolve().parents[2]
    shutil.copytree(source, output / 'source/ct_mjlab', ignore=shutil.ignore_patterns('__pycache__'))
    root = source.parents[2]
    paths = [*source.rglob('*.py'), root / 'resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml', root / 'docs/mjlab-fudan-ppo-walk.md']
    parameters=root/'resources/robots/chuanliantui_new_1/mjlab/fitted_leg_load.json'
    target=output/'source/resources/robots/chuanliantui_new_1/mjlab/fitted_leg_load.json'
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(parameters,target);paths.append(parameters)
    wheel_parameters=root/'resources/robots/chuanliantui_new_1/mjlab/wheel_mechanical.json'
    shutil.copy2(wheel_parameters,target.with_name('wheel_mechanical.json'));paths.append(wheel_parameters)
    fitted_wheels = wheel_parameters.with_name('wheel_fitted_g1_symmetric.json')
    shutil.copy2(fitted_wheels, target.with_name(fitted_wheels.name));paths.append(fitted_wheels)
    hashes = {str(p.relative_to(root)): sha(p) for p in paths}
    (output / 'source_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
