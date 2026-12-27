"""单级平台候选；这里的阈值是实验设计，不是已通过的运动成绩。"""
from types import SimpleNamespace
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, FudanWalkCfgPPO, real_car_training_plant

TASK = 'fudan_ppo_step'
UPSTAIRS3 = 'fudan-upstairs3-walk3000-v1'
UPSTAIRS3_STRAIGHT = 'fudan-upstairs3-straight-v2'
UPSTAIRS3_SINGLE50 = 'fudan-upstairs3-single50-v3'
UPSTAIRS3_STOP50 = 'fudan-upstairs3-single50-stop-v4'
SINGLE50_RECIPES = (UPSTAIRS3_SINGLE50, UPSTAIRS3_STOP50)
UPSTAIRS3_RECIPES = (UPSTAIRS3, UPSTAIRS3_STRAIGHT, *SINGLE50_RECIPES)
PLANE3000 = 'logs/mjlab/fudan_ppo_walk/20261226_fudan_plane_scratch3000_01_resume91/model_final.pt'
PLANE3000_SHA = '0ffb8837dab3707d4523587930bdfb030626dcbc4585122a6b5bead3430d07cb'
RECIPE = 'fixed200-restart-2mps-v11'
TIMED_RECIPE = 'fixed200-timed-restart-2mps-v12'
SYMMETRIC_RECIPE = 'fixed200-symmetric-wait-turn-2mps-v13'
FRICTION_RECIPE = 'fixed200-symmetric-wait-turn-friction-2mps-v14'
SYSID_EXPLORE = 'sysid4400-explore-1p5mps-v15'
SYSID_FIXED = 'sysid4400-fixed200-1p5mps-turn-v16'
SYSID_STOP = 'sysid4400-fixed200-settled-1p5mps-v17'
SYSID_ANCHOR = 'sysid4400-fixed200-park-anchor-1p5mps-v18'
SYSID_FULL = 'sysid4400-fixed200-fulldr-1p5mps-v19'
SYSID_HANDOFF = 'sysid4400-fixed200-nosplit-handoff-1p5mps-v20'
SYSID_RECIPES = (SYSID_EXPLORE, SYSID_FIXED, SYSID_STOP, SYSID_ANCHOR, SYSID_FULL, SYSID_HANDOFF)
WALK4400 = 'logs/mjlab/fudan_ppo_walk/20261210_walk_lowh_wheeldr_resume4000_to5000_01/model_4400.pt'
WALK4400_SHA = 'b4bbcc90b528184ee46870bd677c97a676f8039b3322ffe8f5aab391e34746b3'
SOURCE = 'logs/mjlab/fudan_ppo_walk/20261207_sysid_com_lag_resume1000_to3000_01/model_final.pt'
SOURCE_SHA = 'be02026e097baa965c3aec2408e07d8ea64c466ae969603488eee588ba0211dc'
LEGACY_WALK_SOURCE = 'logs/mjlab/fudan_ppo_walk/20261114_pd200_p20d1_half_random_delay_wide_resume1000_to3000_01/model_final.pt'
LEGACY_WALK_SHA = 'dfb221c09648d278d5c5e5c7b78e4d729b7a7a5a56458762b7313dc50831c4f8'


def FudanStepCfg(
    version=RECIPE,
    *,
    real_plant_training=False,
    enable_d430=False,
    d430_mount=None,
    d430_width=48,
    d430_height=27,
    d430_debug_vis=False,
    scan_debug_vis=False,
):
    # 创建独立实例，不能修改正在使用的平地类属性。
    cfg = FudanWalkCfg()
    if version in UPSTAIRS3_RECIPES:
        from ct_mjlab.utils.reward_yaml import load_reward_section
        cfg.inference.checkpoint, cfg.inference.checkpoint_sha256 = PLANE3000, PLANE3000_SHA
        cfg.env.num_envs = 4096
        cfg.commands.velocity_initial = cfg.commands.velocity_max = 2.3
        cfg.commands.yaw_range = [-2., 2.]
        cfg.commands.height_range = [.23, .33]
        cfg.commands.parking_heights = [.23, .28, .33]
        cfg.commands.standstill_env_ratio = cfg.commands.stop_env_ratio = 0.
        cfg.rewards.scales = load_reward_section(TASK, 'upstairs3', 'scales')
        cfg.rewards.height_sigma = load_reward_section(TASK, 'upstairs3')['height_sigma']
        # 上游地形生成器将标称 0.7 m 和各级高度向下取整到网格。
        tread = int(.7/.1)*.1
        cfg.step = SimpleNamespace(version=version, curriculum=True, start_level=5,
            patch_size=(8., 8.), columns=20, border_width=25., tread=tread,
            count=4, heights=tuple(int((.05+.18*(i/10))/.005)*.005 for i in range(10)),
            height_reference='mean_scan_77', reward_profile='fudan-upstairs3',
            flat_preservation_weight=0.)
        if version in SINGLE50_RECIPES:
            cfg.commands.velocity_initial = cfg.commands.velocity_max = 1.2
            cfg.commands.yaw_range = [0., 0.]
            cfg.commands.height_range = [.33, .33]
            cfg.commands.parking_heights = [.33]
            # 20 秒行程内只有一道上沿，不在台面末端引入下台任务。
            cfg.step = SimpleNamespace(version=version, curriculum=False, start_level=0,
                patch_size=(36.,4.), columns=1, border_width=32., count=1, heights=(.05,),
                approach_distance=1.2, width=64., depth=32., up_forward_speed=(1.,1.2), up_yaw_rate=0.,
                height_reference='mean_scan_77', reward_profile='fudan-upstairs3', flat_preservation_weight=0.)
            if version == UPSTAIRS3_STOP50:
                cfg.step.landing_clearance_m = .15
                cfg.step.landing_s = .1
                cfg.step.contact_threshold_N = 1.
        elif version == UPSTAIRS3_STRAIGHT:
            cfg.step.up_forward_speed = (1.5, 2.3)
            cfg.step.up_yaw_rate = 0.
        return real_car_training_plant(cfg) if real_plant_training else cfg
    cfg.inference.checkpoint = LEGACY_WALK_SOURCE
    cfg.inference.checkpoint_sha256 = LEGACY_WALK_SHA
    cfg.env.num_envs = 4096  # 用户指定的正式训练并行数；仍先做零学习容量检查。
    cfg.env.reset_velocity_range = [0., 0.]
    cfg.domain_rand.ground_friction_range = [.7, .9]
    # 参数/噪声幅度缩至v5的五分之一；执行时序与延迟继承共享底座。
    for name, value in dict(kp_range=[.985,1.015], kd_range=[.985,1.015],
            motor_strength_range=[.985,1.015], nominal_offset_range=[-.005,.005],
            added_mass_range=[-.15,.30], mass_scale_range=[.985,1.015],
            com_range=[-.003,.003], friction_range=[.7,.9], restitution_range=[.67,.73]).items():
        setattr(cfg.domain_rand, name, value)
    cfg.normalization.noise_scales = [.0075]*6+[0.]*3+[.003]*4+[.01125]*6+[0.]*6
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.external_force_range = [0., 0.]
    cfg.domain_rand.external_torque_range = [0., 0.]
    cfg.commands.velocity_initial = 2.5
    cfg.commands.velocity_max = 2.5
    cfg.commands.velocity_increment = .1
    cfg.commands.yaw_range = [0., 0.]
    cfg.commands.stop_speed_range = [2., 2.]
    cfg.commands.height_range = [.22, .35]
    cfg.commands.standstill_env_ratio = 0.
    cfg.commands.stop_env_ratio = 0.
    cfg.rewards.height_sigma = .001
    # 奖励权重统一从 configs/rewards/common.yaml + fudan_ppo_step.yaml 加载。
    from ct_mjlab.utils.reward_yaml import load_reward_scales
    cfg.rewards.scales = load_reward_scales('fudan_ppo_step')
    cfg.step = SimpleNamespace(
        version=RECIPE, heights=(0., .20),
        width=1.148, depth=2.09, patch_size=(26., 4.),
        border_width=2.,
        contact_capacity=64, constraint_capacity=256,
        terrain_weights=(.2, .4, .4), start_level=1, minimum_stair_level=1, curriculum=False,
        terrain_assignment='fixed_types', reward_profile='clearlab-velocity-adapted-v1',
        reference_commit='c354431e5633eb98d9663fa3fbe444201d2de383',
        command_curriculum='fixed_forward_2mps',
        approach_distance=(0., 1.2, .6),
        side_obstacle_level=1, side_obstacle_height=.55,
        approach_speed=(2., 2.), approach_angle_deg=20., max_approach_speed=3.,
        reverse_probability=0., height_range=(.35,.35), landing_s=.1,
        crossing_symmetry_factor=0.,
        contact_threshold_N=1., contact_timeout_s=.20,
        support_weight_fraction=.1, support_timeout_s=.10,
        parking_s=2., parking_speed=.05, parking_angle_deg=5.,
        # 越障允许临时搭沿；传感器原失败标记仍保留作诊断，停车必须脱离接触。
        allow_temporary_support=True, landing_clearance_m=.15,
        reference_motion_path='artifacts/fudan_ppo_step/20261116-contact-exploration-v7-01/reference/motion.npz',
        reference_motion_sha256='4ea3cc892b1a3035e106053d194371d4942a5b53a47a46a5f1f9feb0738183c3',
        flat_teacher_path=LEGACY_WALK_SOURCE, flat_teacher_sha256=LEGACY_WALK_SHA, flat_preservation_weight=.1,
        flat_regular_height_range=(.22,.30), turn_height=.35, turn_height_probability=.5,
        flat_teacher_height_max=.30, flat_cruise_s=7., flat_forward_limit_m=18.,
        restart_flat_probability=.5, delayed_stair_probability=.25,
        restart_initial_wait_s=(.75, 2.),
        restart_stable_s=.20, restart_first_drive_s=2.5, restart_second_drive_s=3.,
    )
    if version in (TIMED_RECIPE, SYMMETRIC_RECIPE, FRICTION_RECIPE, *SYSID_RECIPES):
        cfg.step.version = version
        del cfg.step.restart_stable_s
        cfg.step.restart_pause_s = (1.5, 3.)
        cfg.step.flat_spawn_yaw_deg = 0.
        cfg.step.flat_boundary_timeout = True
        cfg.step.down_lane_until_edge = True
    elif version != RECIPE:
        raise ValueError(f'Unknown step recipe: {version}')
    if version in (SYMMETRIC_RECIPE, FRICTION_RECIPE, *SYSID_RECIPES):
        cfg.step.traversing_requires_motion_command = True
        cfg.step.zero_vx_nominal_state_scale = -1.
        cfg.step.flat_turn_of_non_restart_probability = .4
        cfg.step.flat_spin_yaw_magnitude = (.5, 1.5)
        cfg.step.flat_drive_turn_yaw_magnitude = (.3, .6)
    if version == FRICTION_RECIPE:
        cfg.domain_rand.ground_friction_range = [.4, .95]
        cfg.domain_rand.friction_range = [.4, .95]
        cfg.step.zero_vx_nominal_state_scale = -2.5
        cfg.step.flat_turn_of_non_restart_probability = .45
        cfg.step.flat_spin_yaw_magnitude = (.5, 2.)
        cfg.step.flat_drive_turn_yaw_magnitude = (.5, 1.2)
        cfg.step.flat_turn_height_probability = .75
    if version in SYSID_RECIPES:
        from ..fudan_ppo_walk.low_height_wheel_dr import WHEEL_FRICTION_RANGE
        from ..fudan_ppo_walk.roll_antishake import FREQUENCY_HZ, AMPLITUDE_RAD_S, PROBABILITY
        explore = version == SYSID_EXPLORE
        cfg.inference.checkpoint = cfg.step.flat_teacher_path = WALK4400
        cfg.inference.checkpoint_sha256 = cfg.step.flat_teacher_sha256 = WALK4400_SHA
        # 复用 Walk 启动随机化的轮端开关，保留 Step 自己的命令与停车高度。
        cfg.walk_low_height_wheel_dr = True
        cfg.domain_rand.wheel_friction_range = list(WHEEL_FRICTION_RANGE)
        cfg.domain_rand.ground_friction_range = [.55 if explore else .4, .95]
        cfg.domain_rand.friction_range = list(cfg.domain_rand.ground_friction_range)
        cfg.step.terrain_weights = (.3, .7, 0.)
        cfg.step.curriculum = explore
        if explore:
            cfg.step.heights = (0., .02, .05, .08, .12, .16, .18, .20, .21, .22)
            cfg.step.side_obstacle_level = 7
        cfg.step.approach_speed = (.8, 1.8) if explore else (1.3, 1.7)
        cfg.step.command_curriculum = 'uniform_forward_with_1p5_start_and_turn'
        cfg.commands.velocity_initial = cfg.commands.velocity_max = cfg.step.approach_speed[1]
        cfg.commands.stop_speed_range = [1.5, 1.5]
        cfg.step.flat_drive_turn_yaw_magnitude = (.3, .8)
        cfg.step.flat_turn_height_probability = .6
        cfg.step.flat_turn_of_non_restart_probability = .45
        cfg.step.zero_vx_nominal_state_scale = -1. if explore else -2.5
        if version == SYSID_STOP:
            cfg.step.settled_tracking_sigma = .01
        if version == SYSID_ANCHOR:
            cfg.step.flat_stop_preservation_weight = .5
        # 延续 4400 的横滚陀螺仪扰动，仅在训练中注入。
        cfg.normalization.noise_scales[0] = FudanWalkCfg.normalization.noise_scales[0]
        cfg.step.gyro_perturbation = dict(hz=FREQUENCY_HZ, amplitude=AMPLITUDE_RAD_S, probability=PROBABILITY)
    if real_plant_training or version in SYSID_RECIPES:
        real_car_training_plant(cfg, direct_can=False)
    if version in (SYSID_FULL, SYSID_HANDOFF):
        # 与冻结 Walk 4400 的实机随机化范围对齐，保留台阶地面摩擦和任务奖励。
        walk = FudanWalkCfg()
        for name in ('kp_range', 'kd_range', 'motor_strength_range', 'mass_scale_range',
                     'nominal_offset_range', 'restitution_range'):
            setattr(cfg.domain_rand, name, getattr(walk.domain_rand, name))
        cfg.normalization.noise_scales = walk.normalization.noise_scales
    if version == SYSID_HANDOFF:
        cfg.step.zero_vx_nominal_state_scale = -5.
        cfg.step.split_swing_rad = .12
        cfg.step.split_length_m = .025
        cfg.step.handoff_s = .8
        cfg.step.handoff_support_s = .3
        cfg.step.handoff_rate_deg_s = 30.
        cfg.step.approach_band_mps = (-.05, .10)
        cfg.rewards.scales.update(split_swing=-.6, split_length=-60., align_length=-200.,
            handoff_support=.35, handoff_unloaded=-.45, handoff_tilt=-.08,
            handoff_rate=-.035, handoff_saturation=-.08, approach_band=-6.)
    if real_plant_training or version in SYSID_RECIPES:
        from ..direct_can import configure
        configure(cfg)
    cfg.step.scan_debug_vis = bool(scan_debug_vis)
    if enable_d430:
        from ct_mjlab.sensors import D430MountCfg, D430SensorCfg
        cfg.step.d430 = D430SensorCfg(
            enabled=True,
            width=int(d430_width),
            height=int(d430_height),
            mount=d430_mount if d430_mount is not None else D430MountCfg.cad_measured(),
            debug_vis=bool(d430_debug_vis),
        )
    else:
        cfg.step.d430 = None
    return cfg


def nominal_sysid(cfg):
    """在训练底座上固定名义参数，避免普通 play 移除增重、气弹簧和髋滞后。"""
    from copy import deepcopy
    from ..fudan_ppo_walk.wheel_physics import record
    cfg = deepcopy(cfg)
    d = cfg.domain_rand
    for key, value in dict(added_mass_range=3.7054, mass_scale_range=1., com_range=0.,
            kp_range=1., kd_range=1., motor_strength_range=1., nominal_offset_range=0.,
            delay_ms_range=15., sensor_delay_ms_range=3., restitution_range=.7,
            friction_range=.8, ground_friction_range=.8, hip_friction_range=1.,
            spring_force_bias_range=122.5, spring_force_bias_diff_range=0.,
            wheel_friction_range=record(cfg.sim.wheel_model)['frictionloss'][0]).items():
        setattr(d, key, [value, value])
    d.hip_torque_delay_ms = [[v, v] for v in (7.218, 11.485)]
    d.hip_torque_tau_ms = [[v, v] for v in (13.129, 11.454)]
    if getattr(d, 'direct_can', None):
        from ..direct_can import configure
        configure(cfg, 0.)
        cfg.dr_scale = 0.
    cfg.normalization.noise_scales = [0.] * 25
    return cfg


def FudanStepCfgPPO():
    cfg = FudanWalkCfgPPO()
    cfg.experiment_name = TASK
    cfg.algorithm.symmetry_loss_coef = 0.0
    return cfg


def recipe_record(cfg):
    def plain(value):
        if isinstance(value, SimpleNamespace):
            return {key: plain(val) for key, val in vars(value).items() if not callable(val)}
        if isinstance(value, dict):
            return {key: plain(val) for key, val in value.items()}
        if isinstance(value, (tuple, list)):
            return [plain(val) for val in value]
        return value
    return {name: plain(getattr(cfg, name)) for name in
            ('step', 'env', 'sim', 'control', 'normalization', 'commands', 'domain_rand', 'rewards')}
