"""为 H7 生成不含实机日志的 4500 步自动刹车板端复核输入。只走仿真和原生推理。"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ct_mjlab.playback import cli, flat
from export_direct_onnx import AUTO_STOP_PROFILE, checked_actor, configure, digest, IO


@torch.inference_mode()
def capture(source):
    args=SimpleNamespace(checkpoint=source,task='supermimic_walk6000',device='cuda:0',smp_prior=None,
                         walk_checkpoint=None,case='brake',speed=2.5,stop_decel='auto')
    run=cli.build(args)
    cases=[]
    for cm in range(26,36):
        args.height=cm/100.
        cases.extend(cli.select_cases(run,args))
    try:
        run.open(cases,50001)
        assert run.policy.stop_decel=='auto' and run.iteration==4500 and run.dt==.01
        steps=flat.steps(cases,run.dt)
        assert steps==1040 and run.actual['action_delay_ms']==5.
        obs=run.obs.new_empty((10,steps,25))
        actions=run.obs.new_empty((10,steps,6))
        for k in range(steps):
            run.command(flat.targets(cases,k,run.dt))
            obs[:,k]=run.obs
            done=run.advance()
            actions[:,k]=run.env.action.raw_action
            if done.any():
                raise ValueError(f'Unexpected termination at {k}')
        assert not run.physics.sim.wp_data.overflow.numpy().any()
        assert torch.isfinite(obs).all() and torch.isfinite(actions).all()
        return obs,actions
    finally:
        run.physics.close()


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','parent','out'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    configure(auto=True)
    actor=checked_actor(args.source,args.parent,auto=True)
    graph=json.loads((args.out/'graph.json').read_text())
    assert graph['sha256']==digest(args.out/'policy.onnx') and graph['checker_full']
    assert graph['pt_sha256']==digest(args.source) and graph['parent_sha256']==digest(args.parent)
    assert graph['stop_decel_profile']==AUTO_STOP_PROFILE and graph['signature']==IO and graph['steps']==4500
    obs,closed=capture(args.source)
    # 每次从零记忆开始，使用与部署相同的单车批量，和多车仿真动作另作对照。
    actions=obs.new_empty((10,1040,6))
    memory=obs.new_empty((10,1040,139))
    for j in range(len(obs)):
        actor.reset()
        for k in range(1040):
            actions[j,k]=actor.act(obs[j,k:k+1],None)[0]
            memory[j,k]=actor.memory[0]
        assert torch.equal(memory[j,0,:125],memory[j,0,:25].repeat(5))
        assert (memory[j,:,132]==1).all() and not memory[j,:,131].any()
        print('REFERENCE',j+26, 'cm',float(abs(actions[j]-closed[j]).max()),flush=True)
    error=float(abs(actions-closed).max())
    assert error<=1.e-4 and torch.isfinite(memory).all() and (actions.abs()<=actor.limit).all()
    labels=[f'brake_{cm}cm' for cm in range(26,36)]
    vectors=args.out/'replay_fp32.npz'
    with vectors.open('xb') as f:
        np.savez_compressed(f,obs=obs.flatten(0,1).cpu().numpy(),expected_actions=actions.flatten(0,1).cpu().numpy(),
            expected_memory_out=memory.flatten(0,1).cpu().numpy(),offsets=np.arange(11)*1040,
            labels=labels,quality=np.full(10400,5,dtype=np.uint8))
    report=dict(source_sha256=graph['pt_sha256'],parent_sha256=graph['parent_sha256'],onnx_sha256=graph['sha256'],
        vectors_sha256=digest(vectors),stop_decel_profile=AUTO_STOP_PROFILE,real_requests=0,simulated_frames=10400,
        seed=50001,source='Fresh simulated observations, one independent reset per height, no hardware logs',
        labels=labels,torch_batch1_vs_sim_max_abs=error,parameter_updates=0)
    with (args.out/'reference.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print('BRAKE_REFERENCE_OK',error,flush=True)


if __name__=='__main__':
    main()
