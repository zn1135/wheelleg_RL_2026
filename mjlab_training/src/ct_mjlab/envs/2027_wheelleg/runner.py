"""PPO runner with an independent 2027 robot/checkpoint identity."""
import hashlib
import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.disturbances import from_record, from_task_config
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import FudanRunner
from .config import TASK, TASK_04, WheellegCfg, apply_low_randomization, randomization_record
from .model import MODEL_XML, NOMINAL_SPRING_FORCE_N
from .model_04 import MODEL_XML as MODEL_XML_04
from .gas_spring import extension_parameter_record, parameter_record
from .hip_resistance import parameter_record as hip_resistance_record

CONTRACT = "2027-wheelleg-walk-physical25-history125-v1"
CONTRACTS = {TASK: CONTRACT, TASK_04: "2027-wheelleg-04-walk-physical25-history125-v1"}
MODELS = {TASK: MODEL_XML, TASK_04: MODEL_XML_04}


def asset_roots(task):
    # 04 also depends on the original reset geometry and measured spring tables.
    return (MODEL_XML.parents[1], MODEL_XML_04.parents[1]) if task == TASK_04 else (MODEL_XML.parents[1],)


def robot_record(task=TASK):
    model = MODELS[task]
    base = model.parents[2] if task == TASK_04 else model.parents[1]
    assets = {str(path.relative_to(base)): hashlib.sha256(path.read_bytes()).hexdigest()
              for root in asset_roots(task) for path in sorted(root.rglob("*"))
              if path.is_file() and path.suffix.lower() in (".stl", ".xml", ".urdf", ".json")}
    return dict(
        robot=model.parents[1].name, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        asset_sha256=assets,
        wheel_reduction=15.7, nominal_spring_force_N=[NOMINAL_SPRING_FORCE_N, NOMINAL_SPRING_FORCE_N],
        spring_model=parameter_record(),
        extension_springs=extension_parameter_record(),
        hip_resistance=hip_resistance_record(),
    )


class WheellegRunner(FudanRunner):
    task = TASK
    contract = CONTRACT

    def __init__(self, env, *args, **kwargs):
        self.task = env.task_name
        self.contract = CONTRACTS[self.task]
        super().__init__(env, *args, **kwargs)

    def checkpoint_metadata(self):
        return dict(**super().checkpoint_metadata(), task=self.task, robot=robot_record(self.task),
                    training_randomization=randomization_record(self.env.cfg))

    def load(self, path, *, restore_randomization=False, **kwargs):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved.get("task") != self.task or saved.get("robot") != robot_record(self.task):
            raise ValueError("2027 resume requires a checkpoint of this robot and physical asset")
        source_randomization = saved.get("training_randomization")
        target_randomization = randomization_record(self.env.cfg)
        if restore_randomization:
            reference = WheellegCfg()
            full_randomization = randomization_record(reference)
            full_disturbances = from_task_config(reference)
            apply_low_randomization(reference)
            if source_randomization != randomization_record(reference) or target_randomization != full_randomization:
                raise ValueError("2027 randomization restoration requires the low profile and the default target profile")
            if (from_record(saved.get("disturbances")) != from_task_config(reference)
                    or self.env.disturbance_config != full_disturbances):
                raise ValueError("2027 randomization restoration requires the original delay profiles")
            kwargs["allow_disturbance_change"] = True
        elif "training_randomization" in saved and source_randomization != target_randomization:
            raise ValueError("2027 resume requires the matching training randomization profile")
        return super().load(path, **kwargs)
