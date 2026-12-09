"""独立下台训练配方，Actor 与实体控制沿用老车复旦底座。"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from ..fudan_ppo_step.config import SOURCE, SOURCE_SHA
from ..fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, FudanWalkCfgPPO, real_car_training_plant, section_dict

TASK = 'fudan_ppo_down'
RECIPE = 'rmuc2027-measured-center-v4'
PROFILE = Path(__file__).with_name('measured_profile.json')


@dataclass
class DownCourse:
    profile: dict
    patch_size: tuple = (16., 4.)
    edge_x: float = 8.
    curriculum: bool = False
    fixed_level_weights: tuple = (.15, .30, .35, .20)
    contact_capacity: int = 64
    constraint_capacity: int = 256
    contact_threshold_N: float = 1.
    contact_timeout_s: float = .20
    support_weight_fraction: float = .10
    support_timeout_s: float = .10
    landing_s: float = .08
    handoff_s: float = .5
    handoff_target_m_s: float = .45
    command_deceleration_m_s2: float = .8
    handoff_speed_error_m_s: float = .25
    handoff_lateral_speed_m_s: float = .18
    handoff_vertical_speed_m_s: float = .25
    handoff_yaw_rate_rad_s: float = .25
    handoff_accel_m_s2: float = 4.
    handoff_angle_deg: float = 5.
    handoff_soft_glitch_ticks: int = 2
    floor_extension_m: float = 2.5
    approach_speed_min_m_s: float = .5
    approach_progress_cap_m_s: float = 1.8
    stall_grace_s: float = 1.0
    stall_min_speed_fraction: float = .35
    stall_timeout_s: float = .8
    transition_before_edge_m: float = .45
    transition_pitch_scale: float = .05
    transition_after_edge_m: float = .65

    def levels(self):
        p = self.profile
        # 低台高度、抬升、第一落差、低台深度。最后一档使用中央开口量测。
        return (
            (.06, 0., .04, 1.5),
            (.10, .02, .08, 1.2),
            (.15, .035, .12, 1.0),
            (p['low_platform_m'], p['lip_rise_m'], p['drop_m'], p['landing_depth_m']),
        )


def FudanDownCfg(*, real_plant_training=False):
    cfg = FudanWalkCfg()
    cfg.env.num_envs = 4096
    cfg.env.episode_length_s = 8.
    cfg.env.reset_velocity_range = [0., 0.]
    cfg.commands.velocity_initial = 1.8
    cfg.commands.velocity_max = 1.8
    cfg.commands.yaw_range = [-.5, .5]
    cfg.commands.height_range = [.22, .30]
    cfg.domain_rand.ground_friction_range = [.7, .9]
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.external_force_range = [0., 0.]
    cfg.domain_rand.external_torque_range = [0., 0.]
    cfg.rewards.scales.update(down_progress=2.5, down_support=.6, down_bottom=-1., down_lip_clear=150.)
    cfg.down = DownCourse(json.loads(PROFILE.read_text()))
    if real_plant_training:
        real_car_training_plant(cfg)
    return cfg


def FudanDownCfgPPO():
    cfg = FudanWalkCfgPPO()
    cfg.experiment_name = TASK
    cfg.algorithm.symmetry_loss_coef = 0.
    return cfg


def recipe_record(cfg):
    record = {name: section_dict(getattr(cfg, name)) for name in
              ('env', 'sim', 'control', 'normalization', 'commands', 'domain_rand', 'rewards')}
    record['down'] = dict(version=RECIPE, **asdict(cfg.down))
    return json.loads(json.dumps(record))
