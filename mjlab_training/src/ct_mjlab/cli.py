"""ct-mjlab / scripts/mjlab.sh entry: dispatch `<command> [args]` to ct_mjlab.scripts.<command>."""
from importlib import import_module
import os
import sys

COMMANDS = ('train', 'play', 'eval', 'accept', 'export', 'check', 'teacher', 'collect', 'train-prior', 'train-bc', 'fudan-ppo-walk')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in COMMANDS:
        sys.exit(f'usage: ct-mjlab {{{",".join(COMMANDS)}}} [args]  (use <command> --help)')
    command, sys.argv = argv[0], [f'ct-mjlab {argv[0]}', *argv[1:]]
    if command in ('play', 'eval', 'accept'):
        flags = {arg.split('=', 1)[0] for arg in sys.argv[1:]}
        if '--video' in flags and not os.getenv('DISPLAY'):
            os.environ.setdefault('MUJOCO_GL', 'egl')
        # 没有策略的初态预览和显式请求的起立/推倒诊断仍走原入口。
        preview = command == 'play' and (
            '--knockdown-every' in flags or not flags & {'--checkpoint','--recording','--help','-h'})
        recovery = command == 'eval' and '--task' not in flags and flags & {
            '--seeds','--start-mode','--terrain','--knockdown-at','--steps','--capture','--num-envs'}
        if not preview and not recovery and not (command == 'accept' and '--recording' in flags):
            from ct_mjlab.playback.cli import main as playback
            return playback(command, sys.argv[1:])
    if command == 'fudan-ppo-walk':
        return import_module('ct_mjlab.fudan_ppo_walk.__main__').main()
    return import_module(f'ct_mjlab.scripts.{command.replace("-", "_")}').main()


if __name__ == '__main__':
    main()
