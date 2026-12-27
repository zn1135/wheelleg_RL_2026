"""Replay the low-speed protocol on the identified plant for both checkpoints."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.supermimic_walk6000.course import CourseEnv
from ct_mjlab.supermimic_walk6000.stage2 import evaluation_actor
from ct_mjlab.supermimic_walk6000.terrain_policy import load_policy
from ct_mjlab.supermimic_walk6000.terrain_train import sha, INITIAL
from scripts.agent.shared.recording import write
from scripts.agent.supermimic_walk6000.assess import N, commands, record
from scripts.agent.supermimic_walk6000.eval_clean import initial
from scripts.agent.supermimic_walk6000.eval_world import snapshot


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial',type=Path,help='Optional original low-speed baseline for paired replay')
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--heights',type=float,nargs='+',default=[.186,.22,.26])
    args=parser.parse_args()
    device='cuda:0'
    torch.manual_seed(43)
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[3]
    if not __debug__ or (args.initial and sha(args.initial)!=INITIAL) or args.output.exists():
        parser.error('Use the archived old car actor and a new output')
    args.output.mkdir(parents=True)
    sources={}
    if (root/'source.sha256').is_file():
        for manifest in ('source.sha256','evaluation.sha256'):
            for entry in (root/manifest).read_text().splitlines():
                digest,name=entry.split('  ',1)
                assert sha(root/name)==digest
                sources[name]=digest
    else:
        # 在工作区直接复测时留存实跑源码，避免其他任务改动后无法核验历史录制。
        paths = list((root/'mjlab_training/src/ct_mjlab').rglob('*.py'))
        paths.extend((root/'mjlab_training/configs/rewards').glob('*.yaml'))
        paths.extend(root/name for name in ('mjlab_training/configs/chuanliantui_sysid.json',
            'mjlab_training/configs/models_and_tasks.yaml','scripts/agent/motion/assess.py',
            'scripts/agent/shared/recording.py','scripts/agent/supermimic/assess_chuanliantui_supermimic.py'))
        paths.extend(Path(__file__).parent.glob('*.py'))
        sources={str(path.relative_to(root)):sha(path) for path in paths}
    candidate=load_policy(args.checkpoint,device)
    models=[('candidate',candidate,args.checkpoint)]
    if args.initial:
        models.insert(0,('baseline',evaluation_actor(args.initial,device),args.initial))
    for height in args.heights:
        torch.manual_seed(43)
        d=args.output/f'h{round(height*1000)}'
        d.mkdir()
        for name, expected in sources.items():
            target=d/'source'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/name,target)
            assert sha(target)==expected
        env=CourseEnv(torch.zeros(N,device=device,dtype=torch.long),43,plane=True,direct=candidate.direct)
        try:
            env.action.record_substeps=True
            cases,schedule=commands(device,height)
            update_evaluation_commands(env,schedule[0],env.obs)
            env.frames.view(N,5,25)[:,:,6:9]=env.obs[:,None,6:9]
            fixed,restore=initial(env),snapshot(env)
            write(d/'plan.json',dict(seed=43,seconds=30,height=height,cases=cases,
                baseline=sha(args.initial) if args.initial else None,checkpoint=sha(args.checkpoint),plant=env.installed,assets=env.assets))
            for name,policy,path in models:
                restore()
                if name=='candidate':
                    policy.reset()
                record(env,policy,policy,path,d/name,cases,schedule,fixed,sources)
                report=d/name/'summary.json'
                info=json.loads(report.read_text())
                info.update(conditions='fixed identified old car, level floor, low speed',
                            plant=env.installed,assets=env.assets)
                write(report,info)
            if not args.initial:
                continue
            with np.load(d/'baseline/trajectory.npz') as old, np.load(d/'candidate/trajectory.npz') as new:
                keys=[k for k in old if k.startswith('fixed_') or k in ('commands','weight_N')]
                assert len(keys)==11 and all(np.array_equal(old[k],new[k]) for k in keys)
        finally:
            env.close()


if __name__=='__main__':
    main()
