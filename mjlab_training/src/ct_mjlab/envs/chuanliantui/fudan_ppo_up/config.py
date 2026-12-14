"""独立上台配方，沿用老车策略接口和实机共享物理。"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from ..fudan_ppo_step.config import SOURCE, SOURCE_SHA
from ..fudan_ppo_walk.fudan_ppo_walk_config import (
    FudanWalkCfg, FudanWalkCfgPPO, real_car_training_plant, section_dict,
)

TASK = 'fudan_ppo_up'
RECIPE = 'rmuc2027-highland-3step-v3-ctbc'
ROUND2C = Path('logs/mjlab/fudan_ppo_up/20261211_highland_3step_v2c_ctbc_resume1500_to2500/model_final.pt')
ROUND2C_SHA = '9eeaa589485699ddeb1219661707df315f54a42f4a131c016d4838a8f5e57787'
PROFILE = Path(__file__).with_name('measured_profile.json')


def training_gain(iteration):
    # 以本次采样对应的绝对轮次为准，断点续训时不重启退火。
    progress = min(1., max(0., (iteration - 2500) / 1000.))
    return round(.70 + (.20 - .70) * progress, 6)


@dataclass
class UpCourse:
    profile: dict
    patch_size: tuple = (12., 4.)
    first_edge_m: float = 6.
    fixed_fractions: tuple = (.15, .20, .25, .25, .15)
    approach_distance_m: tuple = (1.2, 2.2)
    spawn_y_m: tuple = (-.08, .08)
    spawn_yaw_deg: float = 15.
    alignment_time_s: tuple = (.75, 1.25)
    turn_fraction: float = .60
    turn_period_s: float = .75
    low_speed_fraction: float = .25
    alignment_speed_m_s: tuple = (.35, .70)
    runup_speed_m_s: tuple = (.65, 1.15)
    flat_speed_m_s: tuple = (0., 1.20)
    flat_brake_s: float = 3.
    flat_duration_s: float = 4.5
    crossing_before_m: float = .32
    crossing_after_m: float = .12
    edge_margin_m: float = .018
    support_height_tolerance_m: float = .012
    lane_half_width_m: float = .58
    lift_reflex_s: float = .18
    k_ff: float = .70
    ff_duration_s: float = .24
    ff_cooldown_s: float = .04
    # 仅收髋，两个轮速维不叠加驱动。
    ff_action: tuple = (1.135358726, -1.127570145, 0., -1.135358726, 1.127570145, 0.)
    support_reward_s: float = .12
    contact_capacity: int = 64
    constraint_capacity: int = 256
    contact_threshold_N: float = 1.
    contact_timeout_s: float = .30
    support_weight_fraction: float = .10
    support_timeout_s: float = .20
    handoff_depth_m: float = .12
    handoff_s: float = .50
    handoff_target_m_s: float = .30
    command_deceleration_m_s2: float = 3.
    handoff_speed_error_m_s: float = .25
    handoff_lateral_speed_m_s: float = .18
    handoff_vertical_speed_m_s: float = .25
    handoff_yaw_rate_rad_s: float = .25
    handoff_command_yaw_rad_s: float = .15
    handoff_accel_m_s2: float = 4.
    handoff_angle_deg: float = 5.

    def levels(self):
        # 第四档按实测累计高度建模，避免逐级四舍五入带来的 0.1 mm 偏差。
        return (
            (.060, .120, .180, .450),
            (.110, .220, .330, .400),
            (.155, .310, .465, .350),
            (*self.profile['cumulative_heights_m'], self.profile['tread_depth_m']),
        )


def FudanUpCfg(*, real_plant_training=False):
    cfg = FudanWalkCfg()
    cfg.up = UpCourse(json.loads(PROFILE.read_text()))
    cfg.env.num_envs = 4096
    cfg.env.episode_length_s = 9.
    cfg.env.reset_velocity_range = [0., 0.]
    cfg.commands.velocity_initial = cfg.commands.velocity_max = cfg.up.runup_speed_m_s[1]
    cfg.commands.yaw_range = [-.5, .5]
    cfg.commands.height_range = [.30, .35]
    cfg.commands.standstill_env_ratio = cfg.commands.stop_env_ratio = 0.
    cfg.commands.parking_heights = [.30, .325, .35]
    cfg.domain_rand.ground_friction_range = [.55, .95]
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.external_force_range = [0., 0.]
    cfg.domain_rand.external_torque_range = [0., 0.]
    cfg.rewards.scales.update(
        tracking_ang_vel_enhance=0., base_height=1., nominal_state=-2.5,
        lin_vel_z=-2., ang_vel_xy=-.05, roll=-10., pitch=-10.,
        action_rate=-.03, action_smooth=-.03, collision=-1.,
        up_progress=2., up_support=2.5, up_lift_reflex=.5,
        up_step1=300., up_step2=500., up_step3=800., up_handoff=1200.,
    )
    if real_plant_training:
        real_car_training_plant(cfg)
    else:
        cfg.up.k_ff = 0.
    return cfg


def FudanUpCfgPPO():
    cfg = FudanWalkCfgPPO()
    cfg.experiment_name = TASK
    cfg.algorithm.symmetry_loss_coef = 0.
    return cfg


def recipe_record(cfg):
    record = {name: section_dict(getattr(cfg, name)) for name in
              ('env', 'sim', 'control', 'normalization', 'commands', 'domain_rand', 'rewards')}
    record['up'] = dict(version=RECIPE, **asdict(cfg.up))
    return json.loads(json.dumps(record))
