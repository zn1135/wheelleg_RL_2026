"""仅注册保留的算法环境；旧独立训练task已撤销。"""
from ct_mjlab.utils.task_registry import task_registry
from .multimode_env_cfg import make_multimode_env_cfg, make_multimode_ppo_cfg
from .multimode_runner import MultimodeOnPolicyRunner
from .chuanliantui_split.env_cfg import make_walk_env_cfg, make_walk_ppo_cfg
from .chuanliantui_split.runner import SplitOnPolicyRunner

task_registry.register('smp', env_cfg=make_multimode_env_cfg,
    train_cfg=make_multimode_ppo_cfg, runner_class=MultimodeOnPolicyRunner)
task_registry.register('supermimic', env_cfg=make_walk_env_cfg,
    train_cfg=make_walk_ppo_cfg, runner_class=SplitOnPolicyRunner)
from .fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, FudanWalkCfgPPO

task_registry.register('fudan_ppo_walk', env_cfg=lambda play=False: FudanWalkCfg(hip_spring_dr=not play),
    train_cfg=FudanWalkCfgPPO,
    task_class='ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk.FudanEnv',
    runner_class='ct_mjlab.rsl_rl.runners.fudan_on_policy_runner.FudanRunner')
from .fudan_ppo_step.config import FudanStepCfg, FudanStepCfgPPO

task_registry.register('fudan_ppo_step', env_cfg=lambda play=False: FudanStepCfg(real_plant_training=not play),
    train_cfg=FudanStepCfgPPO,
    task_class='ct_mjlab.envs.chuanliantui.fudan_ppo_step.env.make_step_env',
    runner_class='ct_mjlab.envs.chuanliantui.fudan_ppo_step.runner.StepRunner')
from .fudan_ppo_jump.config import jump_config, jump_ppo

task_registry.register('fudan_ppo_jump',
    env_cfg=lambda play=False: jump_config(play=play, real_plant_training=not play),
    train_cfg=lambda: jump_ppo(real_plant_training=True),
    task_class='ct_mjlab.envs.chuanliantui.fudan_ppo_jump.env.JumpEnv',
    runner_class='ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train.JumpRunner')
from .fudan_ppo_down.config import FudanDownCfg, FudanDownCfgPPO

task_registry.register('fudan_ppo_down',
    env_cfg=lambda play=False: FudanDownCfg(real_plant_training=not play),
    train_cfg=FudanDownCfgPPO,
    task_class='ct_mjlab.envs.chuanliantui.fudan_ppo_down.env.DownEnv',
    runner_class='ct_mjlab.envs.chuanliantui.fudan_ppo_down.runner.DownRunner')
from .fudan_ppo_up.config import FudanUpCfg, FudanUpCfgPPO

task_registry.register('fudan_ppo_up',
    env_cfg=lambda play=False: FudanUpCfg(real_plant_training=not play),
    train_cfg=FudanUpCfgPPO,
    task_class='ct_mjlab.envs.chuanliantui.fudan_ppo_up.env.UpEnv',
    runner_class='ct_mjlab.envs.chuanliantui.fudan_ppo_up.runner.UpRunner')
__all__ = ['task_registry']
