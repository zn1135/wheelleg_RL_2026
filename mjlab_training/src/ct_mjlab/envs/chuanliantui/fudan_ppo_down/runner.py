"""完整移植 Actor、估速、Critic 和 std，下台课程单独保存。"""
import json

import torch

from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner

from ..fudan_ppo_step.runner import initialize_policy
from ..direct_can import source_config
from .config import RECIPE, V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, TASK, V14_SOURCE_SHA, recipe_record


CRITIC_HEIGHTS = dict(version='fudan-down-yaw-height-grid-v1', slots=[46, 123],
    resolution_m=.1, grid_m=[1., .6], actor_terrain_input=False)


class DownRunner(FudanRunner):
    def initialize_from_ppo(self, path):
        if self.iteration or self.alg.optimizer.state or self.alg.extra_optimizer.state:
            raise ValueError('Policy initialization requires a fresh runner')
        if self.env.cfg.down_recipe in (V14_RECIPE, RECIPE):
            from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
            if sha(path) != V14_SOURCE_SHA:
                raise ValueError('v14/v15 requires the specified Step v18 checkpoint')
        self.transfer = initialize_policy(self.policy, path, self.env.cfg)
        self.initialization = 'all_networks_from_ppo_fresh_optimizers'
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
        if saved.get('task') != TASK or saved.get('training_recipe') != recipe_record(source_config(self.env.cfg, saved)):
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
        if hasattr(self.env, 'set_yaw_iteration'):
            self.env.set_yaw_iteration(self.iteration)
        return result

    def log_task_metrics(self):
        env = self.env
        if hasattr(env.cfg.down, 'yaw_start_range_deg'):
            yaw_lo, yaw_hi = env.set_yaw_iteration(self.iteration)
            self.writer.add_scalar('Down/yaw_min_deg', yaw_lo, self.iteration)
            self.writer.add_scalar('Down/yaw_max_deg', yaw_hi, self.iteration)
        counts = torch.stack((env.attempts, env.completions, env.bottom_outs, env.approach_stalls,
                              env.final_floor_arrivals, env.v2_completions, env.bottom_base, env.bottom_legs,
                              env.prelip_base_count, env.clean_full_count, env.approach_air_count))
        quantiles = None
        if env.stage1:
            histogram = env.base_peak_histogram.cumsum(1)
            ranks = histogram[:, -1:] * histogram.new_tensor([.5, .9], dtype=torch.float32)
            bins = (histogram[:, :, None] < ranks[:, None, :]).sum(1)
            # Return the bucket's upper bound (resolution 10 N above the 1 N bucket).
            quantiles = torch.where(bins==0, 1, bins*10).tolist()
        for level, (attempts, successes, bottom_outs, stalls, floor, v2, base, legs, prelip, full, air) in enumerate(counts.T.tolist()):
            prefix = f'Down/level{level}_'
            self.writer.add_scalar(prefix + 'episodes', attempts, self.iteration)
            if attempts:
                if quantiles is not None:
                    for label,value in zip(('base_peak_p50_N','base_peak_p90_N'),quantiles[level]):
                        self.writer.add_scalar(prefix + label,value,self.iteration)
                self.writer.add_scalar(prefix + 'success_fraction', successes / attempts, self.iteration)
                self.writer.add_scalar(prefix + 'bottom_out_fraction', bottom_outs / attempts, self.iteration)
                self.writer.add_scalar(prefix + 'stall_fraction', stalls / attempts, self.iteration)
                if env.cfg.down_recipe in (V10_RECIPE, V11_RECIPE, V12_RECIPE):
                    self.writer.add_scalar(prefix + 'approach_air_fraction', air / attempts, self.iteration)
                if env.cfg.down_recipe in (V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, RECIPE):
                    self.writer.add_scalar(prefix + 'prelip_base_fraction', prelip / attempts, self.iteration)
                    self.writer.add_scalar(prefix + 'clean_full_fraction', full / attempts, self.iteration)
            if env.final_floor_handoff:
                self.writer.add_scalar(prefix + 'bottom_base_link_count', base, self.iteration)
                self.writer.add_scalar(prefix + 'bottom_leg_count', legs, self.iteration)
                if attempts:
                    self.writer.add_scalar(prefix + 'final_floor_fraction', floor / attempts, self.iteration)
                    self.writer.add_scalar(prefix + 'v2_handoff_fraction', v2 / attempts, self.iteration)
