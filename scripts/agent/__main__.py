"""Run one experiment tool: python -m scripts.agent TASK ACTION [arguments]."""
import argparse
import importlib
from pathlib import Path
import re
import runpy
import sys

GROUPS = {
    'fudan_ppo_jump': (
        'flight_analysis', 'landing_analysis', 'sensor_analysis',
    ),
    'fudan_ppo_step': (
        'native_checks', 'replay_analysis', 'run_review',
        'training_audit',
    ),
    'fudan_ppo_walk': (
        'arena_checks', 'arena_geometry', 'parking_analysis',
        'plant_checks', 'replay_comparison', 'replay_diagnostics',
        'replay_rendering', 'reward_checks', 'run_analysis',
        'scene_views', 'startup_checks', 'tracking_analysis',
        'video_checks',
    ),
    'imitation': (
        'bc_checks', 'braking_analysis', 'dataset_checks',
        'dataset_preparation', 'policy_rendering', 'ppo_analysis',
        'ppo_checks', 'smp_checks', 'student_analysis',
        'teacher_checks', 'wheel_inputs',
    ),
    'isaac': (
        'ablation_media', 'reward_diagnostics', 'standup_checks',
    ),
    'jetson_rl': (
        'interface_checks',
    ),
    'real2sim': (
        'candidate_selection', 'capture_audit', 'fit_checks',
        'h7_capture_checks', 'h7_joint_checks', 'h7_policy_checks',
        'kinematic_checks', 'leg_comparison', 'leg_reports',
        'load_diagnostics', 'load_fitting', 'memory_fitting',
        'pace_reports', 'pace_segments', 'pose_reports',
        'response_inputs', 'response_search', 'spring_reports',
        'static_loads', 'sweep_fitting', 'usb_response',
        'usb_spectra', 'video_analysis', 'wheel_checks',
    ),
    'supermimic': (
        'model_checks', 'v13_diagnostics', 'v13_trials',
    ),
    'urdf': (
        'geometry_checks',
    ),
    'wheelleg_2027': (
        'cad_checks', 'no_spring_analysis', 'spring_measurements',
    ),
}

ROOT = Path(__file__).resolve().parent


def actions(task):
    """Resolve grouped functions and independently runnable scripts without loading any GPU code."""
    commands = {}
    for group in GROUPS.get(task, ()):
        mod = importlib.import_module('scripts.agent.' + task + '.' + group)
        for name, fn in vars(mod).items():
            if not name.startswith('_') and getattr(fn, '__module__', None) == mod.__name__:
                if name in commands:
                    raise RuntimeError('Duplicate action: ' + name)
                commands[name] = fn

    # Keep standalone training, verification and hardware workflows in their own modules.
    folder = ROOT if task == 'root' else ROOT / task
    for path in folder.glob('*.py'):
        if path.stem.startswith('_') or path.stem in GROUPS.get(task, ()):
            continue
        if re.search(r"""^if +__name__ *== *['"]__main__['"] *:""", path.read_text(), re.M):
            if path.stem in commands:
                raise RuntimeError('Duplicate action: ' + path.stem)
            commands[path.stem] = path
    return commands


def main():
    tasks = {'root'} | {p.name for p in ROOT.iterdir() if p.is_dir() and p.name.isidentifier()
                        and not p.name.startswith('_') and any(p.glob('*.py'))}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', nargs='?', choices=sorted(tasks))
    parser.add_argument('action', nargs='?')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.task:
        parser.print_help()
        return
    commands = actions(args.task)
    if not args.action:
        print('\n'.join(sorted(commands)))
        return
    if args.action not in commands:
        parser.error('Unknown action. List commands with python -m scripts.agent ' + args.task)
    cmd = commands[args.action]
    # Some diagnostic scripts do work immediately and ignore --help.
    if args.args in (['--help'], ['-h']):
        import ast
        import inspect
        text = cmd.read_text() if isinstance(cmd, Path) else inspect.getsource(cmd)
        if not re.search(r'\.parse_(known_)?args\(', text):
            print(ast.get_docstring(ast.parse(text)) if isinstance(cmd, Path) else cmd.__doc__ or args.action)
            return
    sys.argv = ['python -m scripts.agent ' + args.task + ' ' + args.action, *args.args]
    if isinstance(cmd, Path):
        prefix = '' if args.task == 'root' else args.task + '.'
        runpy.run_module('scripts.agent.' + prefix + args.action, run_name='__main__', alter_sys=True)
    else:
        cmd()


if __name__ == '__main__':
    main()
