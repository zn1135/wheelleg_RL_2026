"""完整移植 Actor、估速、Critic 和 std，下台课程单独保存。"""
import json

import torch

from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner

from ..fudan_ppo_step.runner import initialize_policy
from .config import TASK, recipe_record


CRITIC_HEIGHTS = dict(version='fudan-down-yaw-height-grid-v1', slots=[46, 123],
    resolution_m=.1, grid_m=[1., .6], actor_terrain_input=False)


class DownRunner(FudanRunner):
    def initialize_from_ppo(self, path):
        if self.iteration or self.alg.optimizer.state or self.alg.extra_optimizer.state:
            raise ValueError('Policy initialization requires a fresh runner')
        self.transfer = initialize_policy(self.policy, path, self.env.cfg)
        self.initialization = 'all_networks_from_walk_fresh_optimizers'
        (self.log_dir / 'initialization.json').write_text(json.dumps(self.transfer, indent=2) + '\n')
        return self.transfer

    def initialize_rollout(self):
        # 保留完整首轮越坎时间，不对新生障碍回合做随机截短。
        return self.env.reset()

    def checkpoint_metadata(self):
        return dict(task=TASK, training_recipe=recipe_record(self.env.cfg), critic_observation=CRITIC_HEIGHTS,
            transfer=getattr(self, 'transfer', None),
            terrain_levels=self.env.terrain.terrain_levels.cpu(),
            terrain_types=self.env.terrain.terrain_types.cpu())

    def load(self, path, **kwargs):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('task') != TASK or saved.get('training_recipe') != recipe_record(self.env.cfg):
            raise ValueError('Down resume requires the identical saved training recipe')
        if saved['num_envs'] != self.env.num_envs:
            raise ValueError('Down resume requires the original number of environments')
        if not torch.equal(saved['terrain_types'], self.env.modes.cpu()):
            raise ValueError('Down resume terrain assignment differs')
        if saved.get('critic_observation') != CRITIC_HEIGHTS:
            raise ValueError('Down resume critic observation differs')
        result = super().load(path, allow_critic_observation_change=True, **kwargs)
        self.transfer = saved.get('transfer')
        self.env.terrain.terrain_levels.copy_(saved['terrain_levels'])
        return result

    def log_task_metrics(self):
        for level, (attempts, successes, bottom_outs, stalls) in enumerate(zip(
                self.env.attempts.tolist(), self.env.completions.tolist(),
                self.env.bottom_outs.tolist(), self.env.approach_stalls.tolist())):
            self.writer.add_scalar(f'Down/level{level}_episodes', attempts, self.iteration)
            if attempts:
                self.writer.add_scalar(f'Down/level{level}_success_fraction', successes / attempts, self.iteration)
                self.writer.add_scalar(f'Down/level{level}_bottom_out_fraction', bottom_outs / attempts, self.iteration)
                self.writer.add_scalar(f'Down/level{level}_stall_fraction', stalls / attempts, self.iteration)
