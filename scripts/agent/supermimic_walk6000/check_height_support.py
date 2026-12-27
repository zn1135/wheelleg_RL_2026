"""用同一批 512 个起点隔离高度指令的影响。仅诊断轮载，冻结策略，不替代 30 秒验收。"""
import argparse
import json
from pathlib import Path

import torch

from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.supermimic_walk6000.stage2 import Adapter, evaluation_actor
from scripts.agent.supermimic_walk6000.diagnose_support import record
from scripts.agent.supermimic_walk6000.eval_clean import initial
from scripts.agent.supermimic_walk6000.eval_world import snapshot


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, help='Replay an earlier policy from the identical initial states')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(173)
    env = Adapter(None, 512, 173, 'cuda:0', 'clean', low_cmd=True)
    try:
        assert env.env.physics_dt == .001 and env.dt == .01 and env.obs.is_cuda
        env.action.record_substeps = True
        fixed, restore = initial(env), snapshot(env)
        actor = evaluation_actor(args.checkpoint, env.device)
        assert actor.bounded
        if args.baseline:
            baseline = evaluation_actor(args.baseline, env.device)
            assert baseline.bounded
            (args.output / 'baseline').mkdir()
        report = {}
        for height in (.186, .22, .26):
            restore()
            assert all(torch.equal(v, fixed[k]) for k, v in initial(env).items())
            cmd = fixed['commands'].clone()
            cmd[:, 2] = height
            update_evaluation_commands(env, cmd, env.obs)
            # 复位后五帧必须都带有相同的高度指令，其他观测保持原值。
            env.frames[:, 8::25] = env.obs[:, 8:9]
            start = initial(env)
            for name in ('obs', 'frames'):
                expected = fixed[name].clone()
                expected[:, 8::25] = height * env.cfg.normalization.command[2]
                assert torch.allclose(start[name], expected, atol=2e-7, rtol=0.)
            target = args.output / f'h{round(height * 1000)}'
            if args.baseline:
                # 两次独立建场会有数值差异。保存改好高度指令后的物理状态和动作队列。
                repeat = snapshot(env)
                record(env, baseline, start, args.baseline, True, args.output / 'baseline' / target.name)
                repeat()
            record(env, actor, start, args.checkpoint, True, target)
            row = json.loads((target / 'support.json').read_text())
            moving = row['support']['moving']
            report[target.name] = dict(height=height, complete=row['result']['completed'],
                                       moving=moving, sha256=row['sha256']['trace.npz'])
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    finally:
        env.close()


if __name__ == '__main__':
    main()
