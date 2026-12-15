"""独立下台训练配方，Actor 与实体控制沿用老车复旦底座。"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from ..fudan_ppo_step.config import SOURCE, SOURCE_SHA
from ..fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, FudanWalkCfgPPO, real_car_training_plant, section_dict

TASK = 'fudan_ppo_down'
V4_RECIPE = 'rmuc2027-measured-center-v4'
V5_RECIPE = 'rmuc2027-measured-center-v5'
V6_RECIPE = 'rmuc2027-measured-center-v6'
V7_RECIPE = 'rmuc2027-measured-center-v7'
RECIPE = 'rmuc2027-measured-center-v8'
V6_SOURCE = 'logs/mjlab/fudan_ppo_down/20261214-213222_center_opening_v6_1000_l40/model_final.pt'
V6_SOURCE_SHA = '1e5182ecf74a93c5911242b0997049c5ad0ef43526c60f504c31072d4b44a40e'
V5_SOURCE = 'logs/mjlab/fudan_ppo_down/20261214-181048_center_opening_v5_500/model_300.pt'
V5_SOURCE_SHA = '339030acc450c03fe2e410d524c77a9ff821cf321b4a259f2052a7591b08ece4'
V4_SOURCE = 'logs/mjlab/fudan_ppo_down/20261209-114708_center_opening_v4_500/model_final.pt'
V4_SOURCE_SHA = '80bbc6892b46dafd440bf4b32499ad0162ddd91ad9d33f3c4cbf06f571845a6e'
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


@dataclass
class DownCourseV5(DownCourse):
    fixed_level_weights: tuple = (.10, .20, .35, .35)
    approach_speed_min_m_s: float = .9
    approach_height_range_m: tuple = (.28, .35)
    final_floor_tolerance_m: float = .005
    slow_tracking_weight: float = 2.


@dataclass
class DownCourseV6(DownCourseV5):
    handoff_target_m_s: float = .30
    command_deceleration_m_s2: float = 1.
    base_clearance_m: float = .06


@dataclass
class DownCourseV8(DownCourseV6):
    straight_fraction: float = .25
    reset_yaw_deg: float = 15.


@dataclass
class DownCourseV7(DownCourseV8):
    clearance_start_m: float = -1.2


def FudanDownCfg(*, real_plant_training=False, recipe=RECIPE):
    courses = {V4_RECIPE: DownCourse, V5_RECIPE: DownCourseV5, V6_RECIPE: DownCourseV6, V7_RECIPE: DownCourseV7, RECIPE: DownCourseV8}
    if recipe not in courses:
        raise ValueError(f'Unsupported Down recipe: {recipe}')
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
    cfg.down_recipe = recipe
    profile = json.loads(PROFILE.read_text())
    cfg.down = courses[recipe](profile)
    if recipe != V4_RECIPE:
        cfg.rewards.scales.update(down_lip_clear=100., down_mid_progress=2.5,
                                  down_handoff_success=250., down_bottom_once=-150.)
    if recipe in (V6_RECIPE, V7_RECIPE, RECIPE):
        cfg.rewards.scales.update(down_mid_progress=1., down_base_clearance=-.75)
    if recipe == V7_RECIPE:
        cfg.rewards.scales['down_prelip_base_once'] = -100.
    if real_plant_training:
        real_car_training_plant(cfg)
    return cfg


def FudanDownCfgPPO(*, recipe=RECIPE):
    cfg = FudanWalkCfgPPO()
    cfg.experiment_name = TASK
    cfg.algorithm.symmetry_loss_coef = 1. if recipe == RECIPE else 0.
    return cfg


def recipe_record(cfg):
    record = {name: section_dict(getattr(cfg, name)) for name in
              ('env', 'sim', 'control', 'normalization', 'commands', 'domain_rand', 'rewards')}
    record['down'] = dict(version=cfg.down_recipe, **asdict(cfg.down))
    return json.loads(json.dumps(record))
