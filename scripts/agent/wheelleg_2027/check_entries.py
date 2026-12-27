"""Check retained imports, syntax and rejection before any training update."""
from pathlib import Path
import argparse
import importlib
import json
import subprocess
from types import SimpleNamespace

root=Path.cwd()
modules=("ct_mjlab.supermimic.__main__","ct_mjlab.smp.ppo","ct_mjlab.bc",
         "ct_mjlab.envs.chuanliantui.fudan_ppo_step.train",
         "ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train",
         "ct_mjlab.envs.2027_wheelleg.train","ct_mjlab.envs.2027_wheelleg.play")
for name in modules:importlib.import_module(name)
changed=subprocess.check_output(["git","diff","--name-only"],text=True).splitlines()
files=[root/p for p in changed if p.endswith(".py") and (root/p).is_file()]
files+=list((root/"mjlab_training/src/ct_mjlab/envs/2027_wheelleg").glob("*.py"))
files+=list((root/"mjlab_training/src/ct_mjlab/envs/chuanliantui").rglob("*.py"))
files+=list((root/"scripts/agent/wheelleg_2027").glob("*.py"))
for path in set(files):
 compile(path.read_text(),str(path),"exec")
from ct_mjlab.envs import WHEELLEG_TASKS, task_registry
from ct_mjlab.scripts.train import train
from ct_mjlab.scripts.play import play
from unittest.mock import patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--foreign-checkpoint", type=Path,
                    default=root/"logs/mjlab/fudan_ppo_walk/20261102_parking_resume7000_to8000/model_final.pt")
parser.add_argument("--prechecks", nargs=2, type=Path, metavar=("ORIGINAL", "FIXED_04"))
args = parser.parse_args()
runner_module = importlib.import_module("ct_mjlab.envs.2027_wheelleg.runner")
config = importlib.import_module("ct_mjlab.envs.2027_wheelleg.config")


def expect_rejection(call, expected):
    try:
        call()
    except ValueError as error:
        assert expected in str(error), error
    else:
        raise AssertionError(f"Missing rejection: {expected}")


recipes = []
for index, task in enumerate(WHEELLEG_TASKS):
    cfg, ppo = task_registry.get_cfgs(task)
    assert ppo.experiment_name == task
    recipes.append((config.config_record(cfg), {k: vars(v) if hasattr(v, "__dict__") else v
                                              for k, v in vars(ppo).items() if k != "experiment_name"}))
    request = SimpleNamespace(task=task, num_envs=20, log_dir=Path("/tmp/not-created-2027"),
                              deadline=None, iterations=None, device="cuda:0")
    runner = runner_module.WheellegRunner.__new__(runner_module.WheellegRunner)
    runner.task = task
    expect_rejection(lambda: runner.load(args.foreign_checkpoint), "physical asset")
    # These guards must fail before any simulator or learner is created.
    with patch.object(task_registry, "make_env", side_effect=AssertionError("Unexpected environment")):
        expect_rejection(lambda: train(request), "budget")
        if args.prechecks:
            other = args.prechecks[1-index]
            assert json.loads(other.read_text())["task"] == WHEELLEG_TASKS[1-index]
            request.iterations, request.precheck = 1, other
            expect_rejection(lambda: train(request), "physical precheck")
            checkpoint = other.parent / "checkpoint/random_check.pt"
            expect_rejection(lambda: runner.load(checkpoint), "physical asset")
            expect_rejection(lambda: play(SimpleNamespace(task=task, checkpoint=checkpoint, device="cpu")),
                             "Playback checkpoint")
assert recipes[0] == recipes[1]
assert not Path("/tmp/not-created-2027").exists()
print(json.dumps(dict(imports=len(modules), compiled_files=len(set(files)), tasks=WHEELLEG_TASKS,
                      unauthorized_training_budget_rejected=True, cross_robot_resume_rejected=True,
                      identical_training_recipes=True, cross_task_checks=bool(args.prechecks))))
