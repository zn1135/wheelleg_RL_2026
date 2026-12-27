"""保留已交付 SuperMimic 的导入入口。直连时序与老车 PPO 共用。"""
from ct_mjlab.envs.chuanliantui.direct_can import CORE, NOISE, TAU, TIMING, DirectFeedback
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk import PhysicalAction


class DirectAction(PhysicalAction):
    disturbance_type = DirectFeedback
    delay_legs = True
