"""复旦行走任务配置：修改这里的开关和参数后再运行。"""

from types import SimpleNamespace

from ..gas_spring import SPRING_FORCE_LIMIT
from .wheel_physics import FITTED_G1_SYMMETRIC


DR_ZERO_CENTERED = ('added_mass_range', 'com_range', 'nominal_offset_range',
                    'delay_ms_range', 'sensor_delay_ms_range')
DR_ONE_CENTERED = ('mass_scale_range', 'kp_range', 'kd_range', 'motor_strength_range')
WALK_TRAINING_DR = ('hip_friction_range', 'spring_force_bias_range', 'spring_force_bias_diff_range', 'spring_force_limit_n')
REAL_CAR_TRAINING_PLANT = dict(
    added_mass_range=(2.2, 5.2), scale_base_inertia_for_added_mass=True,
    com_range=(-.03, .03), com_offset=(.021, 0., 0.),
    hip_friction_range=(.2, 1.8), spring_force_bias_range=(100., 145.),
    spring_force_bias_diff_range=(-10., 10.), spring_force_limit_n=250.,
    randomize_action_delay=True, delay_ms_range=(10., 20.),
    randomize_sensor_delay=True, sensor_delay_ms_range=(0., 5.),
    hip_torque_delay_ms=((5., 9.5), (9., 14.)),
    hip_torque_tau_ms=((10., 16.), (9., 14.)),
)


class DomainRandomization(SimpleNamespace):
    # Class fallback keeps this default out of serialized historical recipes.
    com_offset: tuple[float, float, float] = (0., 0., 0.)


def real_car_training_plant(cfg, *, direct_can=True):
    from copy import deepcopy
    domain = cfg.domain_rand
    cfg._nominal_plant_dr = deepcopy({key: value for key, value in vars(domain).items()
                                     if key in REAL_CAR_TRAINING_PLANT})
    for key, value in REAL_CAR_TRAINING_PLANT.items():
        if isinstance(value, tuple):
            value = [list(part) if isinstance(part, tuple) else part for part in value]
        setattr(domain, key, value)
    if direct_can:
        from ..direct_can import configure
        configure(cfg)
    return cfg


class FudanWalkCfg:
    class observations:
        critic_height_scan = False  # 显式启用真实77点地形；旧模型继续使用重复高度。

    class terrain:
        mode = 'plane'  # 新分区用--terrain regions显式启用，保留历史平地入口。
        size = 32.
        resolution = .2  # 崎岖路面20cm采样间隔；坡面使用精确凸体，避免高度场接触溢出。
        slope_degrees = [5., 20.]
        pyramid_platform = 1.
        rough_amplitude = .01
        rough_spacing = .2
        seed = 30001

    class inference:
        # GPU评估未指定checkpoint时，使用用户选定的模型和图外停车参考。
        checkpoint = 'logs/mjlab/fudan_ppo_walk/20261102_parking_resume7000_to8000/model_final.pt'
        checkpoint_sha256 = '39fa104d176f82a33db8317a75b4db28749362daf6bc4d2e06cb83d2c5ae32c9'
        parking_pitch_deg = 2.

    class sim2sim:
        # 仅GPU sim2sim生效；上下限相同表示固定延迟，不改训练侧domain_rand。
        randomize_action_delay = True
        delay_ms_range = [10., 10.]
        randomize_sensor_delay = True
        sensor_delay_ms_range = [4., 4.]

    class parking_integral:
        # 独立停车积分试验；训练、普通评估和导出不自动接入。
        enabled = False
        gain = 1.  # s^-1；积分单位m，输出速度补偿m/s。
        integral_limit = .1
        compensation_limit = .1
        policy_dt = .01
        contact_dt = .002
        contact_window_s = .02
        gate_duration_s = .5
        angle_limit_deg = 10.
        wheel_contact_min_N = 1.
        body_contact_max_N = 1.

    class commands:
        velocity_initial = 2.
        velocity_max = 2.5
        velocity_increment = .1
        yaw_range = [-10., 10.]
        height_range = [.22, .30]
        resampling_steps = 500
        curriculum_threshold = .7
        curriculum_yaw_factor = .8
        # 按完整回合分配：10%原地保持、10%行驶后停车，其余沿用原采样。
        standstill_env_ratio = .1
        stop_env_ratio = .1
        stop_drive_time_s = [3.,5.]
        stop_speed_range = [.25,1.]  # m/s；前进/后退各半，之后保持零速至复位。
        parking_heights = [.22,.26,.30]  # 停车回合按三个高度均匀抽取。

    class domain_rand(DomainRandomization):
        kp_range = [.85, 1.15]
        kd_range = [.85, 1.15]
        motor_strength_range = [.85, 1.15]
        nominal_offset_range = [-.05, .05]
        added_mass_range = [-1.5, 3.]
        mass_scale_range = [.85, 1.15]
        com_range = [-.03, .03]
        friction_range = [.4, 1.6]
        ground_friction_range = [.8, .8]  # 相同上下限固定实际轮地滑动摩擦；None保留历史混合公式。
        restitution_range = [.4, 1.]
        friction_buckets = 64
        # 每环境初始化抽取动作延迟，独立于轮轴请求路径延迟。
        randomize_action_delay = True
        delay_ms_range = [5., 15.]

        # 每环境初始化抽取观测延迟，非逐拍抖动。
        randomize_sensor_delay = True
        sensor_delay_ms_range = [0., 5.]

        # 与复旦配置同名：主动推扰开关、间隔和冲量速度尺度。
        push_robots = False
        push_interval_s = 7.
        max_push_vel_xy = .3

        # 机身坐标系各轴每回合重抽，作用于机身质心并持续整回合。
        external_force_range = [0., 0.]  # N
        external_torque_range = [0., 0.]  # N·m

    class env:
        num_envs = 512
        play_num_envs = 20
        episode_length_s = 20.
        fail_ticks = 0  # 沿用倒地角度判据，倒地即失败重置，避免持续外矩下等待时发散。
        terminal_gravity_z = -.1
        reset_velocity_range = [-.5, .5]

    class sim:
        dt = .001
        wheel_model = FITTED_G1_SYMMETRIC
        fitted_leg_load = False  # Roll back to the original linear-spring plant.
        wheel_motor_gain = 1.  # 机械模式固定1；只有legacy_curve可使用旧输出倍率。
        wheel_motor_delay_ms = None  # None uses the selected plant's request delay.
        wheel_motor_time_constant_ms = 0.
        wheel_motor_time_constant_range_ms = None  # 可选回合随机范围；双轮共用，复位时重抽。
        wheel_motor_torque_limit_nm = None  # 额外轮轴输出上限；None沿用原模型。

    class control:
        decimation = 10
        pd_decimation = 5
        leg_stiffness = 20.
        leg_damping = 1.
        leg_position_scale = .5
        wheel_stiffness = .1
        wheel_damping = 0.
        wheel_velocity_scale = 10.
        max_wheel_velocity = 150.
        nominal_leg_positions = (-.6047205544565015, .6083241726212976, .6047205544560037, -.6083241726229305)

    class normalization:
        clip = 100.
        angular_velocity = .25
        command = [2., .25, 5.]
        joint_velocity = .05
        acceleration = .0025
        torques = .05
        height_center = .5
        height_scale = 5.
        # gyroX观测噪声±0.6rad/s；其余通道保持原幅度。
        noise_scales = [.15] + [.075]*5 + [0.]*3 + [.03]*4 + [.1125]*6 + [0.]*6

    class rewards:
        pitch_soft_range_deg = [0., 5.]  # 仅前倾范围内弱惩罚。
        pitch_inner_penalty_ratio = .05  # 区间内为原强度的1/20。
        tracking_sigma = .25
        tracking_enhance_sigma = 2.5
        height_sigma = .01  # 扩大高度奖励作用范围，低位抬升也能产生明显收益。
        soft_limit_half_span = .485
        from ct_mjlab.utils.reward_yaml import load_reward_scales as _load_reward_scales
        scales = _load_reward_scales('fudan_ppo_walk')

    def __init__(self, *, hip_spring_dr=False, direct_can=True):
        from copy import deepcopy
        for name, section in vars(type(self)).items():
            if isinstance(section, type):
                namespace = DomainRandomization if name == 'domain_rand' else SimpleNamespace
                setattr(
                    self,
                    name,
                    namespace(**{
                        key: deepcopy(value) for key,
                        value in vars(section).items() if not key.startswith('_')
                    })
                )
        if hip_spring_dr:
            real_car_training_plant(self, direct_can=direct_can)
            from ct_mjlab.utils.reward_yaml import load_reward_section
            self._nominal_action_rewards = {key: self.rewards.scales[key] for key in ('action_rate', 'action_smooth')}
            self.rewards.scales.update(load_reward_section('fudan_ppo_walk', 'conditional_additions', 'hip_spring_dr'))




class FudanWalkCfgPPO:
    seed = 1
    experiment_name = 'fudan_ppo_walk'
    run_name = ''
    @property
    def clip_actions(self):
        # 仅兼容旧配置访问；实际动作限幅读取环境normalization配置。
        return FudanWalkCfg.normalization.clip

    class policy:
        encoder_hidden_dims = [128, 64]
        actor_hidden_dims = [128, 64, 32]
        critic_hidden_dims = [256, 128, 64]
        activation = 'elu'
        init_noise_std = .5

    class algorithm:
        num_learning_epochs = 5
        num_mini_batches = 4
        clip_param = .2
        gamma = .99
        lam = .95
        value_loss_coef = 1.
        entropy_coef = .01
        learning_rate = .001
        extra_learning_rate = .001
        max_grad_norm = 1.
        use_clipped_value_loss = True
        schedule = 'adaptive'
        desired_kl = .005
        symmetry_loss_coef = 1.0

    class runner:
        num_steps_per_env = 48
        save_interval = 100
        stage_interval_s = 600.
        print_interval = 10
        minimum_iteration_s = 5.
        iteration_time_factor = 1.3

    __init__ = FudanWalkCfg.__init__


def configure_fudan_plane_rewards(cfg):
    from ct_mjlab.utils.reward_yaml import load_reward_section
    if cfg.terrain.mode != 'plane' or any(getattr(cfg, name, False) for name in (
        'walk_pitch_step3', 'walk_pitch_gate', 'walk_parking_fix', 'walk_parking_hip_hold',
        'walk_parking_damping', 'walk_antishake_10hz',
    )):
        raise ValueError('Fudan plane rewards require flat terrain without extra Walk reward options')
    # 在实车参数初始化后只替换奖励，保留髋关节和气弹簧随机化。
    cfg.rewards.scales = load_reward_section('fudan_ppo_walk', 'fudan_plane', 'scales')
    cfg.rewards.height_sigma = load_reward_section('fudan_ppo_walk', 'fudan_plane')['height_sigma']


def section_dict(section):
    return {name: value for name, value in vars(section).items() if not name.startswith('_')}


def without_real_car_training_plant(cfg):
    if hasattr(cfg, '_before_direct'):
        from ..direct_can import legacy
        cfg = legacy(cfg)
    parking = getattr(cfg, 'walk_parking_fix', False)
    low_height = getattr(cfg, 'walk_low_height_wheel_dr', False)
    pitch_step3 = getattr(cfg, 'walk_pitch_step3', False)
    hip_hold = getattr(cfg, 'walk_parking_hip_hold', False)
    damping = getattr(cfg, "walk_parking_damping", False)
    if not hasattr(cfg, '_nominal_plant_dr') and not getattr(cfg, 'walk_antishake_10hz', False) and not parking and not low_height and not pitch_step3 and not damping and not hip_hold:
        return cfg
    from copy import deepcopy
    cfg = deepcopy(cfg)
    if hip_hold:
        from .parking_hip_hold import configure
        configure(cfg, False)
    if damping:
        from .parking_damping import configure
        configure(cfg, False)
    if pitch_step3:
        from .pitch_step3 import configure
        configure(cfg, False)
    if low_height:
        from .low_height_wheel_dr import configure
        configure(cfg, False)
    if parking:
        from .parking_fix import configure
        configure(cfg, False)
    if getattr(cfg, 'walk_antishake_10hz', False):
        from .roll_antishake import configure
        configure(cfg, False)
    if not hasattr(cfg, '_nominal_plant_dr'):
        return cfg
    original = vars(cfg).pop('_nominal_plant_dr')
    for field in REAL_CAR_TRAINING_PLANT:
        vars(cfg.domain_rand).pop(field, None)
    vars(cfg.domain_rand).update(original)
    scale = getattr(cfg, 'dr_scale', 1.)
    for field in ('delay_ms_range', 'sensor_delay_ms_range'):
        setattr(cfg.domain_rand, field, [x * scale for x in getattr(cfg.domain_rand, field)])
    cfg.rewards.scales.update(vars(cfg).pop('_nominal_action_rewards', {}))
    return cfg


def configure_dr_scale(cfg, scale):
    if not 0. <= scale <= 1.:
        raise ValueError('--dr-scale must be between 0 and 1')
    cfg.dr_scale = scale
    if getattr(cfg, 'walk_low_height_wheel_dr', False):
        from . import low_height_wheel_dr
        if scale == 0.:
            low_height_wheel_dr.configure(cfg, False)
        else:
            low_height_wheel_dr.scale_friction(cfg, scale)
    if scale == 0. and getattr(cfg, 'walk_antishake_10hz', False):
        from .roll_antishake import configure
        configure(cfg, False)
    if scale == 0. and getattr(cfg, 'walk_parking_fix', False):
        from .parking_fix import configure
        configure(cfg, False)
    if scale == 0. and getattr(cfg, 'walk_parking_hip_hold', False):
        from .parking_hip_hold import configure
        configure(cfg, False)
    if scale == 0. and getattr(cfg, "walk_parking_damping", False):
        from .parking_damping import configure
        configure(cfg, False)
    if scale == 0. and getattr(cfg, 'walk_pitch_step3', False):
        from .pitch_step3 import configure
        configure(cfg, False)
    if scale == 1.:
        return
    for field in DR_ZERO_CENTERED:
        setattr(cfg.domain_rand, field, [value * scale for value in getattr(cfg.domain_rand, field)])
    for field in WALK_TRAINING_DR[:-1]:
        if hasattr(cfg.domain_rand, field):
            setattr(cfg.domain_rand, field, [value * scale for value in getattr(cfg.domain_rand, field)])
    if 'com_offset' in vars(cfg.domain_rand):
        cfg.domain_rand.com_offset = [value * scale for value in cfg.domain_rand.com_offset]
    for field in ('hip_torque_delay_ms', 'hip_torque_tau_ms'):
        if hasattr(cfg.domain_rand, field):
            setattr(cfg.domain_rand, field, [[value * scale for value in pair]
                                            for pair in getattr(cfg.domain_rand, field)])
    if scale == 0. and hasattr(cfg.domain_rand, 'spring_force_limit_n'):
        cfg.domain_rand.spring_force_limit_n = SPRING_FORCE_LIMIT
    for field in DR_ONE_CENTERED:
        setattr(cfg.domain_rand, field, [1. + (value - 1.) * scale for value in getattr(cfg.domain_rand, field)])
    cfg.normalization.noise_scales = [value * scale for value in cfg.normalization.noise_scales]
    if hasattr(cfg.domain_rand, 'direct_can'):
        from ..direct_can import configure
        configure(cfg, scale)


def dr_record(cfg):
    result = dict(scale=getattr(cfg, 'dr_scale', 1.), domain_rand=section_dict(cfg.domain_rand),
                  noise_scales=cfg.normalization.noise_scales)
    if getattr(cfg, 'walk_antishake_10hz', False):
        from .roll_antishake import record
        result['walk_antishake_10hz'] = record(cfg)
    if hasattr(cfg, 'walk_pitch_gate'):
        result['walk_pitch_gate'] = dict(cfg.walk_pitch_gate)
    if getattr(cfg, 'walk_parking_fix', False):
        from .parking_fix import record
        result['walk_parking_fix'] = record(cfg)
    if getattr(cfg, 'walk_parking_hip_hold', False):
        from .parking_hip_hold import record
        result['walk_parking_hip_hold'] = record(cfg)
    if getattr(cfg, "walk_parking_damping", False):
        from .parking_damping import record
        result["walk_parking_damping"] = record(cfg)
    if getattr(cfg, 'walk_pitch_step3', False):
        from .pitch_step3 import record
        result['walk_pitch_step3'] = record(cfg)
    elif getattr(cfg.commands, 'reversal_env_ratio', 0.) > 0.:
        result['walk_step3'] = dict(version='fudan-walk-step3-log-tail-v2', pitch_floor_dt=-4.,
                                    parking_settle_delay_s=cfg.rewards.parking_settle_delay_s,
                                    pitch_rate=cfg.rewards.scales['pitch_rate'])
    if getattr(cfg, 'walk_low_height_wheel_dr', False):
        from .low_height_wheel_dr import record
        result['walk_low_height_wheel_dr'] = record(cfg)
    return result


def timing_record(cfg):
    return dict(physics_dt=cfg.sim.dt,
                pd_dt=cfg.sim.dt * getattr(cfg.control, 'pd_decimation', 1),
                policy_dt=policy_dt(cfg))


def policy_dt(cfg=None):
    cfg = FudanWalkCfg() if cfg is None else cfg
    return cfg.sim.dt * cfg.control.decimation


def episode_steps(cfg=None):
    cfg = FudanWalkCfg() if cfg is None else cfg
    return round(cfg.env.episode_length_s / policy_dt(cfg))
