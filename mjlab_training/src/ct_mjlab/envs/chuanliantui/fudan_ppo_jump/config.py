"""复旦 Jump 平地训练；横条只用于冻结策略评估。"""
from copy import copy
import json
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, FudanWalkCfgPPO, real_car_training_plant

TASK = 'fudan_ppo_jump'
RECIPE = 'fudan-jump-8204e853-physical-v1'
LANDING_RECIPE = 'fudan-jump-landing-v2'
STOP_SINK_RECIPE = 'fudan-jump-stop-sink-v3'
PRELOAD_RECIPE = 'fudan-jump-preload-v4'
PEAK_RECIPE = 'fudan-jump-wheel-peak-v5'
ADDITIVE_PEAK_RECIPE = 'fudan-jump-wheel-peak-additive-v6'
SENSOR_DR_RECIPE = 'fudan-jump-sensor-dr-v7'
REAL_HANDOFF_RECIPE = 'fudan-jump-real-handoff-v7'
SHORT_DELAY_ADDITIVE_PEAK_RECIPE = 'fudan-jump-wheel-peak-additive-short-delay-v8'
LANDING_RECIPES = (LANDING_RECIPE, STOP_SINK_RECIPE, PRELOAD_RECIPE, PEAK_RECIPE, ADDITIVE_PEAK_RECIPE,
                   SENSOR_DR_RECIPE, REAL_HANDOFF_RECIPE, SHORT_DELAY_ADDITIVE_PEAK_RECIPE)
LANDING = dict(air_ticks=3, buffer_ticks=20, max_jump_ticks=140,
               reach_m=.30, compressed_m=.22, length_sigma_m=.045,
               wheel_level_sigma_m=.035, pitch_sigma_rad=.18)
TUCK, EXTEND, FLIGHT_HEIGHT = .16, .31, .65
BAR_X, BAR_DEPTH, BAR_HALF_WIDTH = 4., .05, 1.
HEIGHTS = (.05, .10)
TRIGGER, JUMP_TICKS = .9, 48


def jump_config(play=False, *, landing=False, stop_sink=False, preload=False, peak=False,
                peak_additive=False, sensor_dr=False, real_handoff=False, legacy_plant=False,
                real_plant_training=False, short_delay=False):
    cfg = FudanWalkCfg()
    cfg.jump_sensor_dr = sensor_dr
    peak_additive = peak_additive or short_delay
    preload = preload or peak or peak_additive or sensor_dr or real_handoff
    cfg.commands.velocity_initial = cfg.commands.velocity_max = 2.1
    cfg.commands.yaw_range = [-2., 2.]
    cfg.commands.resampling_steps = 2000
    cfg.commands.standstill_env_ratio = cfg.commands.stop_env_ratio = 0.
    cfg.normalization.command = [3., .25, 5.]
    cfg.normalization.noise_scales = [.05]*6 + [0.]*3 + [.02]*4 + [.075]*6 + [0.]*6
    if legacy_plant:
        cfg.sim.wheel_model = 'mechanical'
        cfg.sim.wheel_motor_delay_ms = 0.
        cfg.domain_rand.randomize_action_delay = cfg.domain_rand.randomize_sensor_delay = False
        cfg.domain_rand.delay_ms_range = [6., 14.]
        cfg.domain_rand.sensor_delay_ms_range = [2., 2.]
    cfg.domain_rand.kp_range = cfg.domain_rand.kd_range = [.9, 1.1]
    cfg.domain_rand.motor_strength_range = [.9, 1.1]
    cfg.domain_rand.added_mass_range = [-2., 3.]
    cfg.domain_rand.mass_scale_range = [.8, 1.2]
    cfg.domain_rand.com_range = [-.05, .05]
    cfg.domain_rand.ground_friction_range = None
    cfg.domain_rand.friction_range = [.1, 2.]
    cfg.domain_rand.restitution_range = [.5, 1.]
    # 本机实体适配首版关闭外推，避免外力制造假起跳。
    cfg.domain_rand.push_robots = False
    # 奖励权重统一从 configs/rewards/common.yaml + fudan_ppo_jump.yaml 加载。
    from ct_mjlab.utils.reward_yaml import load_reward_scales
    cfg.rewards.scales = load_reward_scales('fudan_ppo_jump')
    if landing or stop_sink or preload:
        cfg.rewards.landing = LANDING.copy()
        cfg.rewards.scales.update(landing_reach=2.5, landing_level=1.5,
            landing_upright=1.5, landing_compression=1.5, landing_support=2.5,
            landing_body=-2.5, landing_bounce=-1.5)
    if stop_sink or preload:
        cfg.rewards.landing.update(buffer_ticks=35, compressed_m=.25,
            stop_sink=dict(min_clearance_m=.06, clearance_width_m=.06, velocity_scale_m_s=.8))
        cfg.rewards.scales.update(landing_clearance=-2.5, landing_sink=-2.5, landing_support_loss=-1.5)
    if preload:
        cfg.rewards.landing['preload'] = dict(lead_s=.10, height_margin_m=.02,
            nominal_diff_rad=1.279, lead_diff_rad=.30, max_diff_rad=1.42,
            sigma_diff_rad=.25, support_diff_Nm=10., length_floor_m=.29)
        cfg.rewards.scales.update(landing_motor_target=2.5, landing_drive=2.5,
            landing_first_drive=2.5, landing_early_length=2.)
    if sensor_dr:
        if legacy_plant:
            cfg.domain_rand.randomize_sensor_delay = True
            cfg.domain_rand.sensor_delay_ms_range = [0., 5.]
        cfg.domain_rand.kp_range = cfg.domain_rand.kd_range = [.85, 1.15]
        cfg.domain_rand.motor_strength_range = [.85, 1.15]
        cfg.normalization.noise_scales = [.15] + [.075]*5 + [0.]*3 + [.03]*4 + [.1125]*6 + [0.]*6
    if peak and not peak_additive:
        del cfg.rewards.scales['base_height_flight']
    if peak or peak_additive:
        cfg.rewards.scales['wheel_peak_gain'] = 64.
    if real_handoff:
        cfg.sim.jump_handoff = dict(hip_delay_ms=(4,12), hip_tau_ms=(4,12), wheel_radius_m=.0525)
        if legacy_plant:
            cfg.sim.jump_handoff.update(wheel_armature=(.55,1.15), wheel_asymmetry=(.95,1.05),
                                        wheel_noload=(62.,70.), immediate_action_fraction=.20)
            cfg.domain_rand.randomize_action_delay = cfg.domain_rand.randomize_sensor_delay = True
            cfg.domain_rand.delay_ms_range = cfg.domain_rand.sensor_delay_ms_range = [0.,5.]
        cfg.commands.velocity_max = 3.
        cfg.commands.handoff_buckets = (.50,.30,.15,.05)
        cfg.normalization.noise_scales = [.035]*3 + [.015]*3 + [0.]*3 + [.008]*4 + [.04]*4 + [.03]*2 + [0.]*6
        cfg.rewards.landing['early_handoff_ticks'] = 12
        cfg.rewards.landing['preload']['lead_s'] = .12
        cfg.rewards.scales.update(landing_min_leg=-1.5, landing_pitch_rate=-1.5, air_wheel_excess=-1.)
    if real_plant_training and not play:
        if legacy_plant:
            cfg.domain_rand.added_mass_range = [0., 0.]
            cfg.domain_rand.mass_scale_range = [1., 1.]
        else:
            # 先保存 v8 的历史配方，再安装当前直连时序。旧权重仍能按原配方核对。
            real_car_training_plant(cfg, direct_can=False)
            if short_delay:
                assert [list(pair) for pair in cfg.domain_rand.hip_torque_delay_ms] == [[5., 9.5], [9., 14.]]
                cfg.domain_rand.hip_torque_delay_ms = [[3., 9.5], [7., 14.]]
                cfg.jump_short_delay = True
            from ..direct_can import configure
            configure(cfg)
    return cfg


def jump_ppo(*, real_plant_training=False):
    cfg = FudanWalkCfgPPO()
    cfg.experiment_name = TASK
    cfg.algorithm.symmetry_loss_coef = 1.0 if real_plant_training else 0.0
    return cfg

def configure_clean_contact(cfg, enabled=False):
    if enabled and getattr(cfg, 'dr_scale', 1.) != 0.:
        cfg.rewards.clean_contact = dict(force_threshold_n=.1, max_penalized_bodies=2,
                                         clearance_m=.04)
        cfg.rewards.scales.update(collision=-9., nonwheel_clearance=-.75)


def without_clean_contact(cfg):
    if not hasattr(cfg.rewards, 'clean_contact'):
        return cfg
    nominal = copy(cfg)
    nominal.rewards = copy(cfg.rewards)
    del nominal.rewards.clean_contact
    nominal.rewards.scales = cfg.rewards.scales.copy()
    nominal.rewards.scales['collision'] = -1.
    del nominal.rewards.scales['nonwheel_clearance']
    return nominal


def recipe_record(cfg):
    sections = ('sim', 'control', 'normalization', 'commands', 'domain_rand', 'env', 'rewards')
    record = {name: vars(getattr(cfg, name)) for name in sections}
    landing = getattr(cfg.rewards,'landing',None)
    version = RECIPE
    if landing:
        version = STOP_SINK_RECIPE if 'stop_sink' in landing else LANDING_RECIPE
    if landing and 'preload' in landing:
        version = PRELOAD_RECIPE
    if landing and 'preload' in landing and cfg.jump_sensor_dr:
        version = SENSOR_DR_RECIPE
    if 'wheel_peak_gain' in cfg.rewards.scales:
        version = ADDITIVE_PEAK_RECIPE if 'base_height_flight' in cfg.rewards.scales else PEAK_RECIPE
        if getattr(cfg, 'jump_short_delay', False):
            version = SHORT_DELAY_ADDITIVE_PEAK_RECIPE
    if getattr(cfg.sim,'jump_handoff',None) is not None:
        version = REAL_HANDOFF_RECIPE
    record.update(version=version, tuck_m=TUCK, extend_m=EXTEND, flight_height_m=FLIGHT_HEIGHT,
                  clip_single_reward=2.5)
    # 日志和检查点都用同一份可序列化配置，比对时列表与元组等价。
    return json.loads(json.dumps(record))
