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
V8_RECIPE = 'rmuc2027-measured-center-v8'
V9_RECIPE = 'rmuc2027-measured-center-v9'
V10_RECIPE = 'rmuc2027-measured-center-v10'
V11_RECIPE = 'rmuc2027-measured-center-v11'
V12_RECIPE = 'rmuc2027-measured-center-v12'
V13_S1_RECIPE = 'rmuc2027-measured-center-v13-s1'
V14_RECIPE = 'rmuc2027-measured-center-v14'
V15_RECIPE = 'rmuc2027-measured-center-v15'
RECIPE = V15_RECIPE
V14_SOURCE = 'logs/mjlab/fudan_ppo_step/20261216-155939_sysid4400_1p5_v18_500_l40/model_final.pt'
V14_SOURCE_SHA = '4b1c3b0dae28cbbc17aeec484614f0744abcea5c24a2311ceaed2f424e9a0b50'
V15_SOURCE = V14_SOURCE
V15_SOURCE_SHA = V14_SOURCE_SHA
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


@dataclass
class DownCourseV9(DownCourseV7):
    fixed_level_weights: tuple = (.10, .35, .35, .20)
    approach_height_range_m: tuple = (.33, .35)


@dataclass
class DownCourseV10(DownCourseV9):
    transition_before_edge_m: float = .18
    approach_lin_vel_z: float = -4.
    spawn_distance_m: tuple = (.55, 1.50)


@dataclass
class DownCourseV11(DownCourseV10):
    approach_speed_min_m_s: float = .8
    approach_progress_cap_m_s: float = 1.3
    wheel_radius_m: float = .06
    curb_tracking_scale: float = .15


@dataclass
class DownCourseV12(DownCourseV11):
    reflex_arc_rad: tuple = (0.14194829773, -0.41237233065, -0.14194829773, 0.41237233065)
    reflex_gain: float = 1.3
    reflex_height_m: float = .22
    reflex_pulse_ticks: tuple = (1, 6, 6)
    reflex_min_cmd: float = .4
    reflex_cmd_drop: float = .25
    reflex_yaw_jump: float = .3
    reflex_arm_ticks: int = 16
    reflex_block_ticks: int = 8
    reflex_cooldown_ticks: int = 100
    reflex_wheel_drop: float = .475
    reflex_gyro_rise: float = .10
    reflex_gyro_min: float = .76


@dataclass
class DownCourseV13S1(DownCourseV11):
    spawn_distance_m: tuple = (.45, 1.05)
    approach_height_range_m: tuple = (.30, .35)
    approach_speed_min_m_s: float = .9
    approach_progress_cap_m_s: float = 1.5
    transition_before_edge_m: float = .35
    transition_pitch_scale: float = .12
    transition_reward_scale: float = .12
    clean_bonus_multiplier: float = 1.5
    base_force_scale_N: float = 500.
    excessive_height_m: float = .12


@dataclass
class DownCourseV14(DownCourseV13S1):
    fixed_level_weights: tuple = (.05, .15, .35, .45)
    base_force_step_N: float = 50.
    low_impact_N: float = 200.
    low_impact_bonus_multiplier: float = 1.2


@dataclass
class DownCourseV15(DownCourseV13S1):
    fixed_level_weights: tuple = (.05, .15, .35, .45)
    flat_env_fraction: float = .30
    base_force_scale_N: float = 2500.
    low_impact_N: float = 200.
    low_impact_bonus_multiplier: float = 1.2
    straight_fraction: float = 0.
    yaw_start_range_deg: tuple = (10., 20.)
    yaw_end_range_deg: tuple = (3., 6.)
    yaw_curriculum_iters: int = 600


def FudanDownCfg(*, real_plant_training=False, recipe=RECIPE):
    courses = {V4_RECIPE: DownCourse, V5_RECIPE: DownCourseV5, V6_RECIPE: DownCourseV6, V7_RECIPE: DownCourseV7, V8_RECIPE: DownCourseV8, V9_RECIPE: DownCourseV9, V10_RECIPE: DownCourseV10, V11_RECIPE: DownCourseV11, V12_RECIPE: DownCourseV12, V13_S1_RECIPE: DownCourseV13S1, V14_RECIPE: DownCourseV14, V15_RECIPE: DownCourseV15}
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
    # 基础奖励权重统一从 configs/rewards/common.yaml + fudan_ppo_down.yaml 加载（下方按 recipe 叠加）。
    from ct_mjlab.utils.reward_yaml import load_reward_scales
    cfg.rewards.scales = load_reward_scales('fudan_ppo_down')
    cfg.down_recipe = recipe
    profile = json.loads(PROFILE.read_text())
    cfg.down = courses[recipe](profile)
    if recipe != V4_RECIPE:
        cfg.rewards.scales.update(down_lip_clear=100., down_mid_progress=2.5,
                                  down_handoff_success=250., down_bottom_once=-150.)
    if recipe in (V6_RECIPE, V7_RECIPE, V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, V15_RECIPE):
        cfg.rewards.scales.update(down_mid_progress=1., down_base_clearance=-.75)
    if recipe == V7_RECIPE:
        cfg.rewards.scales['down_prelip_base_once'] = -100.
    if recipe == V9_RECIPE:
        cfg.rewards.scales['base_height'] = 1.5
    if recipe in (V10_RECIPE, V11_RECIPE, V12_RECIPE):
        cfg.rewards.scales.update(base_height=5., down_approach_airborne=-15.)
    if recipe in (V11_RECIPE, V12_RECIPE):
        cfg.commands.velocity_initial = cfg.commands.velocity_max = 1.3
        cfg.rewards.scales.update(down_approach_leg_vel=-.003, down_curb_lift=2., down_mid_progress=1.5)
    if recipe in (V13_S1_RECIPE, V14_RECIPE, V15_RECIPE):
        cfg.commands.velocity_initial = cfg.commands.velocity_max = 1.5
        cfg.rewards.scales.update(base_height=2., lin_vel_z=-1., down_mid_progress=1.5,
                                  down_base_force=-3., down_excessive_height=-1.)
        del cfg.rewards.scales['down_bottom_once']
    if recipe == V14_RECIPE:
        cfg.rewards.scales.update(down_base_force=-12., down_base_force_step=-5.)
    if recipe == V15_RECIPE:
        cfg.domain_rand.ground_friction_range = [.5, 1.1]
        cfg.rewards.scales['down_base_force'] = -2.
    if real_plant_training:
        real_car_training_plant(cfg)
    return cfg


def FudanDownCfgPPO(*, recipe=RECIPE):
    cfg = FudanWalkCfgPPO()
    cfg.experiment_name = TASK
    cfg.algorithm.symmetry_loss_coef = 1. if recipe in (V8_RECIPE, V9_RECIPE, V10_RECIPE, V11_RECIPE, V12_RECIPE, V13_S1_RECIPE, V14_RECIPE, V15_RECIPE) else 0.
    return cfg


def recipe_record(cfg):
    record = {name: section_dict(getattr(cfg, name)) for name in
              ('env', 'sim', 'control', 'normalization', 'commands', 'domain_rand', 'rewards')}
    record['down'] = dict(version=cfg.down_recipe, **asdict(cfg.down))
    return json.loads(json.dumps(record))
