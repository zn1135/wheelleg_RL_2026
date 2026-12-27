"""G4 低速复测。每份权重还原同一份 3×128 初态，用原始指令、记录格式和评分函数。"""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.fudan_ppo_walk import measurement
from ct_mjlab.supermimic_walk6000.course import CourseEnv
from ct_mjlab.supermimic_walk6000.terrain_policy import load_policy, sensors
from ct_mjlab.validation import require_gpu
from scripts.agent.shared.recording import digest, write
from scripts.agent.supermimic_walk6000.assess import (
    N, SECONDS, LAYOUT, commands, actor_digest, summarize)
from scripts.agent.supermimic_walk6000.assess_course import parallel
from scripts.agent.supermimic_walk6000.eval_clean import initial
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def record(env, schedule, policy):
    steps,n,_=schedule.shape
    act=parallel([policy],n,env.device)
    live=torch.ones(n,dtype=torch.bool,device=env.device)
    ends=torch.full((n,),steps,device=env.device,dtype=torch.long)
    code=torch.zeros(n,device=env.device,dtype=torch.int)
    data=env.env.sim.data
    poses=data.qpos.new_empty(steps+1,n,25)
    poses[0]=data.qpos
    trace=poses.new_empty(steps*10,n,30)
    actions=poses.new_empty(steps,n,6)
    motors=env.action._motor_q_adr[[0,1,3,4]]
    original=measurement.gpu_row
    zeros=poses.new_zeros(n,3)
    def sample(raw):
        w,x,y,z=data.qpos[:,3:7].unbind(1)
        yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        return torch.cat((original(raw),env.commands,live[:,None],data.qpos[:,motors],yaw[:,None],zeros),1)
    with patch.object(measurement,'gpu_row',sample):
        for i,command in enumerate(schedule):
            env.set_command(command)
            u,flight=act(sensors(env.obs),command)
            action=u.masked_fill(~live[:,None],0.)
            done=env.transition(action,flight)
            assert torch.equal(command,env.commands) and len(env.action.substep_rows)==10
            trace[i*10:i*10+10]=torch.stack(env.action.substep_rows)
            actions[i]=action
            poses[i+1]=data.qpos
            first=live&done
            ends[first]=i+1
            code[first]=1+env.unloaded[first].int()+env.grounded[first].int()
            live &= ~first
            if i%500==0:
                print('low',i,live.view(-1,N).sum(1).tolist(),flush=True)
    assert not env.env.sim.wp_data.overflow.numpy().any()
    poses[:,:,:3]-=env.env.scene.env_origins
    return trace,poses,actions,ends,code


@torch.inference_mode()
def run(args):
    device='cuda:0'
    torch.set_num_threads(1)
    actors=[load_policy(path,device) for path in args.checkpoint]
    assert all(policy.direct and policy.low_brake for policy in actors)
    torch.manual_seed(43)
    heights=(.186,.22,.26)
    plans=[commands(device,h) for h in heights]
    schedule=torch.cat([plan for _,plan in plans],1)
    steps,n,_=schedule.shape
    assert steps==SECONDS*100 and n==N*3
    args.output.mkdir()
    sources={}
    for filename in ('source.sha256','evaluation.sha256'):
        for line in Path(filename).read_text().splitlines():
            sha,name=line.split('  ',1)
            assert digest(Path(name))==sha
            sources[name]=sha
    sources[str(Path(__file__).resolve().relative_to(Path.cwd()))]=digest(Path(__file__))
    env=CourseEnv(torch.zeros(n,device=device,dtype=torch.long),43,plane=True,direct=True)
    try:
        # 先复用原有 128 个起点，再只热身一次。独立热身可能产生微小的求解差异。
        scene=env.env.scene
        scene.env_origins.copy_(scene.terrain._compute_env_origins_grid(N,scene.env_spacing).repeat(3,1))
        env.obs,_,env.frames=env.reset()
        env.action.record_substeps=True
        env.set_command(schedule[0])
        env.frames.view(n,5,25)[:,:,6:9]=env.obs[:,None,6:9]
        fixed,restore=initial(env),snapshot(env)
        for path,policy in zip(args.checkpoint,actors):
            restore()
            env.enable_support(False)
            for key,val in initial(env).items():
                assert torch.equal(val,fixed[key]),key
            print('paired inputs match',path.name,len(fixed),n,flush=True)
            trace,poses,actions,ends,code=record(env,schedule,policy)
            for k,h in enumerate(heights):
                begin=k*N
                sl=slice(begin,begin+N)
                folder=args.output/path.stem/f'h{round(h*1000)}'
                folder.mkdir(parents=True)
                vals=trace[:,sl].contiguous().cpu().numpy()
                assert np.isfinite(vals).all()
                reason=[['duration','pose_failure','unloaded','ground_contact'][i] for i in code[sl].tolist()]
                weight=env.weight[sl].cpu().numpy()
                cases,plan=plans[k]
                assert torch.equal(plan,schedule[:,sl])
                report=summarize(vals,LAYOUT,cases,ends[sl].cpu().numpy()*.01,reason,weight,.001,SECONDS,h)
                frozen={}
                for key,val in fixed.items():
                    axis=1 if key in ('sensors','actions') else 0
                    frozen['fixed_'+key]=val.narrow(axis,begin,N).cpu().numpy()
                np.savez_compressed(folder/'trajectory.npz',values=vals,qpos=poses[:,sl].cpu().numpy(),
                    actions=actions[:,sl].cpu().numpy(),commands=plan.cpu().numpy(),weight_N=weight,
                    qpos_time_s=np.arange(steps+1)*.01,time_s=np.arange(1,steps*10+1)*.001,**frozen)
                write(folder/'summary.json',dict(**require_gpu(device),task='supermimic_walk6000',
                    checkpoint=str(path.resolve()),checkpoint_sha256=digest(path),actor_sha256=actor_digest(policy),
                    trajectory_sha256=digest(folder/'trajectory.npz'),sources=sources,parameter_updates=0,
                    layout=LAYOUT,seconds=SECONDS,height_m=h,seed=43,num_envs=N,cases=cases,plant=env.installed,
                    assets=env.assets,env_spacing_m=env.env.scene.env_spacing,policy_dt_s=.01,physics_dt_s=.001,
                    conditions='fixed direct CAN, level floor, low speed',summary=report))
                print(path.stem,h,report['survived'],report['motion_standard_passed'],flush=True)
            del trace,poses,actions
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,nargs='+',required=True)
    run(p.parse_args())
