"""保留复旦 PPO 网络合同，独立记录登顶事件与实际转向误差。"""
import json

import torch

from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner, sha

from ..fudan_ppo_step.runner import initialize_policy
from ..direct_can import source_config
from .config import ROUND2C_SHA, TASK, recipe_record, training_gain
from .env import YAW_ZONES


CRITIC_HEIGHTS = dict(version='fudan-up-yaw-height-grid-v1', slots=[46, 123],
    resolution_m=.1, grid_m=[1., .6], actor_terrain_input=False)


class UpRunner(FudanRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.env.collect_episodes = True

    def initialize_from_ppo(self, path):
        if self.iteration or self.alg.optimizer.state or self.alg.extra_optimizer.state:
            raise ValueError('Policy initialization requires a fresh runner')
        self.transfer = initialize_policy(self.policy, path, self.env.cfg)
        self.initialization = 'all_networks_from_walk_fresh_optimizers'
        (self.log_dir / 'initialization.json').write_text(json.dumps(self.transfer, indent=2) + '\n')
        return self.transfer

    def initialize_rollout(self):
        if self.iteration == 2500:
            self.writer.add_scalar('Up/k_ff', training_gain(self.iteration), self.iteration)
        self.env.k_ff = training_gain(self.iteration + 1)
        return self.env.reset()

    def checkpoint_metadata(self):
        return dict(task=TASK, k_ff=training_gain(self.iteration), training_recipe=recipe_record(self.env.cfg), critic_observation=CRITIC_HEIGHTS,
            transfer=getattr(self, 'transfer', None), terrain_levels=self.env.terrain.terrain_levels.cpu(),
            terrain_types=self.env.terrain.terrain_types.cpu())

    def load(self, path, **kwargs):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        expected = recipe_record(source_config(self.env.cfg, saved))
        from_round2c = sha(path) == ROUND2C_SHA
        if from_round2c:
            # 仅接受已核验的 2C 末轮，旧配方只有版本和两轮前馈与当前配置不同。
            if (saved['iterations'] != 2500 or saved['speed_limit'] != 1.15
                    or saved['config'] != self.ppo_config
                    or expected['up']['ff_action'][2::3] != [0., 0.]):
                raise ValueError('Unexpected Round 2C migration')
            expected['up']['version'] = 'rmuc2027-highland-3step-v2c-ctbc'
            expected['up']['ff_action'][2::3] = [.20, -.20]
        if (saved.get('task') != TASK or saved.get('training_recipe') != expected
                or saved.get('critic_observation') != CRITIC_HEIGHTS):
            raise ValueError('Unexpected Up resume recipe or Critic observation')
        if saved['num_envs'] != self.env.num_envs:
            raise ValueError('Up resume requires the original number of environments')
        for key in ('terrain_levels', 'terrain_types'):
            if not torch.equal(saved[key], getattr(self.env.terrain, key).cpu()):
                raise ValueError('Up resume terrain assignment differs')
        result = super().load(path, allow_critic_observation_change=True, **kwargs)
        self.transfer = saved.get('transfer')
        if from_round2c:
            from scripts.agent.fudan_ppo_step.remote_training import same_state
            speed_before = self.env.speed_limit
            checks = dict(
                networks_and_std=same_state(saved['model_state_dict'], self.policy.state_dict()),
                primary_adam=same_state(saved['optimizer_state_dict'], self.alg.optimizer.state_dict()),
                encoder_adam=same_state(saved['encoder_optimizer_state_dict'], self.alg.extra_optimizer.state_dict()),
                adaptive_lr=self.alg.learning_rate == saved['optimizer_state_dict']['param_groups'][0]['lr'],
                cpu_rng=torch.equal(torch.get_rng_state(), saved['torch_rng']),
                cuda_rng=same_state(torch.cuda.get_rng_state_all(), saved['cuda_rng']),
                counters=(self.iteration, self.transitions, self.primary_updates, self.encoder_updates,
                          self.env.total_steps) == (2500, 491520000, 50000, 50000, saved['policy_steps']),
                speed_limit=speed_before == saved['speed_limit'] and self.env.speed_limit == 1.15,
                terrain=all(torch.equal(saved[k], getattr(self.env.terrain, k).cpu())
                            for k in ('terrain_types','terrain_levels')),
            )
            if not all(checks.values()):
                raise RuntimeError(f'Incomplete Round 2C restoration: {checks}')
            result.update(speed_limit_before=speed_before, speed_limit=self.env.speed_limit)
            (self.log_dir / 'restore_report.json').write_text(json.dumps(result, indent=2)+'\n')
            self.restoration = dict(checks=checks, sha256=self.resume_from['sha256'],
                speed_limit_before=speed_before, speed_limit_after=self.env.speed_limit,
                source_version=expected['up']['version'], target_version=recipe_record(self.env.cfg)['up']['version'],
                initial_std=self.policy.std.detach().cpu().tolist(), policy_steps=self.env.total_steps,
                learning_rate=self.alg.learning_rate, encoder_lr=self.alg.extra_optimizer.param_groups[0]['lr'],
                initial_iteration=self.iteration, initial_transitions=self.transitions,
                initial_primary_updates=self.primary_updates, initial_encoder_updates=self.encoder_updates)
            (self.log_dir / 'resume_audit.json').write_text(json.dumps(self.restoration, indent=2)+'\n')
        return result

    def log_task_metrics(self):
        records = self.env.episode_records
        self.writer.add_scalar('Up/k_ff', self.env.k_ff, self.iteration)
        if records:
            with (self.log_dir / 'episodes.jsonl').open('a') as stream:
                for row in records:
                    stream.write(json.dumps(dict(iteration=self.iteration, **row), allow_nan=False) + '\n')
        for tier in range(len(self.env.cfg.up.fixed_fractions)):
            rows = [row for row in records if row['level'] == tier]
            group = f'Up/level{tier}'
            self.writer.add_scalar(f'{group}/episodes', len(rows), self.iteration)
            if not rows:
                continue
            self.writer.add_scalar(f'{group}/ff_trigger_rate',
                sum(row['ff_trigger_rate'] for row in rows) / len(rows), self.iteration)
            if tier:
                for key in ('step1_pass', 'step2_pass', 'step3_pass', 'handoff'):
                    self.writer.add_scalar(f'{group}/{key}_fraction',
                        sum(row[key] for row in rows) / len(rows), self.iteration)
            for key in ('side_contact', 'contact_failed', 'lift_trigger'):
                self.writer.add_scalar(f'{group}/{key}_fraction',
                    sum(row[key] for row in rows) / len(rows), self.iteration)
            for zone in YAW_ZONES:
                samples = f'yaw_{zone}_samples'
                error = f'yaw_{zone}_mae_rad_s'
                count = sum(row[samples] for row in rows)
                if count:
                    total = sum(row[error] * row[samples] for row in rows if row[samples])
                    self.writer.add_scalar(f'{group}/{error}', total / count, self.iteration)
            self.writer.add_scalar(f'{group}/nonwheel_contact_rate',
                sum(row['nonwheel_contact_rate'] for row in rows) / len(rows), self.iteration)
            self.writer.add_scalar(f'{group}/nonwheel_contact_peak_N',
                max(row['nonwheel_contact_peak_N'] for row in rows), self.iteration)

        # 按实际采样拍数加权，合并在途回合和本轮已结束回合。
        sums = self.env.yaw_error_sum.sum(0).tolist()
        counts = self.env.yaw_error_count.sum(0).tolist()
        for index, zone in enumerate(YAW_ZONES):
            samples = f'yaw_{zone}_samples'
            error = f'yaw_{zone}_mae_rad_s'
            count = counts[index] + sum(row[samples] for row in records)
            if count:
                total = sums[index] + sum(row[error] * row[samples] for row in records if row[samples])
                self.writer.add_scalar(f'Up/{error}', total / count, self.iteration)
        self.writer.add_scalar('Up/active_nonwheel_contact_rate',
            float((self.env.contacts.nonwheel_ticks / self.env.contacts.ticks.clamp_min(1.)).mean()), self.iteration)
        self.writer.add_scalar('Up/active_nonwheel_contact_peak_N', float(self.env.contacts.peak.max()), self.iteration)
        records.clear()
        # 公共训练循环在本轮更新后调用这里，下一批 48 拍统一使用下一轮的系数。
        self.env.k_ff = training_gain(self.iteration + 1)
