"""2027 robot's independent walk parameters."""
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg, FudanWalkCfgPPO
from .model import standing_motor_positions

TASK = "2027_wheelleg_walk"
TASK_04 = "2027_wheelleg_04_walk"
TASKS = (TASK, TASK_04)


class WheellegCfg:
    def __init__(self):
        self.__dict__.update(vars(FudanWalkCfg()))
        self.env.num_envs = 512
        self.env.play_num_envs = 20
        self.commands.velocity_initial = .5
        self.commands.velocity_max = 2.
        self.commands.stop_speed_range = [.25, .5]
        self.commands.yaw_range = [-1., 1.]
        self.commands.height_range = [.24, .28]
        self.commands.parking_heights = [.24, .26, .28]
        self.control.nominal_leg_positions = standing_motor_positions()
        self.control.max_wheel_velocity = 58.4
        # Both 2027 assemblies use direct wheel torque, independent of the Fudan wheel fit.
        self.sim.wheel_model = "mechanical"
        self.domain_rand.nominal_offset_range = [-.02, .02]
        # 隔离旧车动作/传感器延迟改动，保留2027原默认延迟范围。
        self.domain_rand.delay_ms_range = [6., 14.]
        self.domain_rand.sensor_delay_ms_range = [2., 2.]
        # The shared recipe imports this helper inside the rewards class.
        vars(self.rewards).pop("load_reward_scales", None)
        self.rewards.scales["nominal_state"] = -1.
        self.inference.checkpoint = None
        self.inference.checkpoint_sha256 = None


class WheellegCfgPPO:
    def __init__(self, task=TASK):
        self.__dict__.update(vars(FudanWalkCfgPPO()))
        self.seed = 1
        self.experiment_name = task
        self.run_name = ""
        self.algorithm.symmetry_loss_coef = 0.0


def apply_low_randomization(cfg):
    """Reduce perturbation spreads for the flat-ground A/B training run."""
    domain = cfg.domain_rand
    for field in ("kp_range", "kd_range", "motor_strength_range", "mass_scale_range"):
        setattr(domain, field, [.97, 1.03])
    domain.nominal_offset_range = [-.004, .004]
    domain.added_mass_range = [-.3, .6]
    domain.com_range = [-.006, .006]
    domain.restitution_range = [.64, .76]
    domain.delay_ms_range = [10., 10.]
    cfg.env.reset_velocity_range = [-.1, .1]
    cfg.normalization.noise_scales = [value * .2 for value in cfg.normalization.noise_scales]


def randomization_record(cfg):
    return dict(domain=dict(vars(cfg.domain_rand)),
                reset_velocity_range=list(cfg.env.reset_velocity_range),
                observation_noise_scales=list(cfg.normalization.noise_scales))


def config_record(cfg):
    import json
    result = {name: vars(section) for name, section in vars(cfg).items()
              if hasattr(section, "__dict__")}
    return json.loads(json.dumps(result))
