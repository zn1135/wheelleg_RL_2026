"""Load shared + task-specific reward scales from mjlab_training/configs/rewards/."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# mjlab_training/src/ct_mjlab/utils/reward_yaml.py -> mjlab_training/configs/rewards/
REWARDS_DIR = Path(__file__).resolve().parents[3] / "configs" / "rewards"
COMMON_YAML = REWARDS_DIR / "common.yaml"


@lru_cache(maxsize=16)
def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Reward YAML not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Reward YAML must be a mapping: {path}")
    return data


def _merge_floats(target: dict[str, float], block: Any) -> None:
    if not block:
        return
    if not isinstance(block, dict):
        raise ValueError(f"Expected mapping for reward scales, got {type(block).__name__}")
    for key, value in block.items():
        if isinstance(value, (int, float)):
            target[str(key)] = float(value)


def load_reward_scales(task: str) -> dict[str, float]:
    """Merge common.yaml and <task>.yaml into a float dict of reward scales."""
    common = _load_yaml(COMMON_YAML)
    task_data = _load_yaml(REWARDS_DIR / f"{task}.yaml")
    scales: dict[str, float] = {}
    _merge_floats(scales, common.get("shared_all_tasks"))
    if task_data.get("include_shared_walk_and_step", False):
        _merge_floats(scales, common.get("shared_walk_and_step"))
    _merge_floats(scales, task_data.get("overrides"))
    _merge_floats(scales, task_data.get("task_specific"))
    return scales


def load_reward_section(task: str, *keys: str) -> dict[str, float]:
    """Load a nested dict of reward scale overrides/additions from <task>.yaml."""
    data: Any = _load_yaml(REWARDS_DIR / f"{task}.yaml")
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            raise KeyError(f"Missing section {'.'.join(keys)} in {task}.yaml")
        data = data[key]
    result: dict[str, float] = {}
    _merge_floats(result, data)
    return result
