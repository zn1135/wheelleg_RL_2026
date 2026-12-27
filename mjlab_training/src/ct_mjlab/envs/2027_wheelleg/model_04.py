"""04 fixed upper assembly with the 2027 leg reset and measured spring controller."""
import hashlib

import mujoco

from .config import TASK_04, WheellegCfg
from .env import WheellegEnv, make_env_cfg, wheel_profile
from .model import ROOT

MODEL_XML = ROOT / "resources/robots/2027_wheelleg_04/mjlab/wheelleg_2027_04.xml"


def load_spec():
    return mujoco.MjSpec.from_file(str(MODEL_XML))


def load_model():
    return load_spec().compile()


class Wheelleg04Env(WheellegEnv):
    task_name = TASK_04

    def __init__(self, *, num_envs, randomized=False, cfg=None, **kwargs):
        super().__init__(num_envs=num_envs, randomized=randomized,
                         cfg=WheellegCfg() if cfg is None else cfg, **kwargs)

    @staticmethod
    def physics_cfg_factory(**kwargs):
        cfg = make_env_cfg(**kwargs)
        # Identical leg geometry lets us reuse the 2027 motor centres and closed reset.
        cfg.scene.entities["robot"].spec_fn = load_spec
        return cfg

    @staticmethod
    def wheel_profile_factory(profile):
        record = wheel_profile(profile)
        record["model_sha256"] = hashlib.sha256(MODEL_XML.read_bytes()).hexdigest()
        return record
