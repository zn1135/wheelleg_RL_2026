"""Register robot-specific mjlab training tasks."""
from . import _legacy_imports
from .chuanliantui.tasks import task_registry
from importlib import import_module

WHEELLEG_TASKS = import_module(".2027_wheelleg", __name__).TASKS

__all__ = ["task_registry", "WHEELLEG_TASKS"]
