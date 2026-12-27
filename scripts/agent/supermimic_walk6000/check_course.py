"""全地形 G4 预检。真实动力学、终止掩码、单策略推理和 16 拍求导，不更新任何优化器。"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ct_mjlab.supermimic_walk6000.course import TRACKS, LANES, height_table, ground_failure
from ct_mjlab.supermimic_walk6000.terrain_train import (
    CourseLearner, CourseReplay, Engine, HORIZON, Samples, WORLD_STEPS, sha)


def check(args):
    torch.manual_seed(71)
    torch.set_num_threads(1)
    device='cuda:0'
    model=CourseLearner(args.initial,device,args.resume)
    source=[p.detach().clone() for m in (model.actor,model.world,model.critic) for p in m.parameters()]
    samples=Samples(args.num_envs,71,device,model.actor)
    env=samples.env
    buffer=CourseReplay(args.num_envs,96,device)
    report=dict(gpu=torch.cuda.get_device_name(),source=sha('source.sha256'),initial=sha(args.initial),
                installed=env.installed,assets=env.assets,envs=args.num_envs,batch=args.batch,
                horizon=HORIZON,world_steps=WORLD_STEPS)
    try:
        assert abs(env.installed['mass_kg']-17.1)<1.e-4
        if args.resume:
            from ct_mjlab.supermimic_walk6000.direct_can import TIMING, NOISE
            assert env.direct and env.installed['action_delay_ms']==5.
            assert env.installed['sensor_delay_ms']==TIMING['feedback_ms']
            assert env.cfg.normalization.noise_scales==NOISE and env.randomized
            assert model.actor.low_brake and model.world.direct and model.world.causal.all()
            saved=torch.load(args.resume,map_location='cpu',weights_only=True)
            for name,net in [('actor',model.actor),('critic',model.critic),('world',model.world)]:
                for k,v in net.state_dict().items():
                    if name!='world' or k!='causal':
                        assert torch.equal(v.cpu(),saved[name][k]) and torch.isfinite(v).all()
            report.update(resume_sha256=sha(args.resume),parent_updates=model.start)
        else:
            assert env.installed['action_delay_ms']==15. and env.installed['sensor_delay_ms']==3.
        assert env.env.physics_dt==.001 and env.dt==.01 and HORIZON==16
        assert len(env.track.unique())==len(TRACKS) and set(env.track[buffer.holdout].tolist())==set(range(len(TRACKS)))
        loc=env.env.scene.env_origins
        assert torch.allclose(loc[:,1],loc.new_tensor(LANES)[env.track])
        assert env.measurement().abs().max()<.004
        profile=height_table()
        assert abs(profile[4].max()-.4)<1e-6 and abs(profile[8].max()-.32)<1e-6
        assert abs(profile[11].max()-.055)<1.e-6
        # 每条路通过编译后的碰撞体重新计算表面高度，不能只检查目标配置。
        mj=env.env.sim.mj_model
        from ct_mjlab.supermimic_walk6000.course import segments
        for i,name in enumerate(TRACKS):
            for j,(a,b,lo,hi) in enumerate(segments(i)):
                geom=mj.geom(f'{name}_{j}')
                assert geom.contype or geom.conaffinity
                import numpy as np
                import mujoco
                rot=np.empty(9)
                mujoco.mju_quat2Mat(rot,geom.quat)
                center=geom.pos+rot.reshape(3,3)[:,2]*geom.size[2]
                assert abs(float(center[2])-(lo+hi)*.5)<1.e-5
        force=env.obs.new_zeros(4,3,10,3)
        force[1,0,2,0]=1.01
        force[2,2,4,2]=-34.
        force[3,0,7,1]=1.
        assert ground_failure(force,env.weight[:4],0).tolist()==[False,True,True,False]
        # 含起跳脉冲、随机换向及部分复位的输入一致性。
        samples.plan[:64,1]=0.
        samples.plan[:64,3]=0.
        samples.plan[:64,4]=0.
        model.actor.reset()
        for i in range(72):
            cmd=samples.commands()
            env.set_command(cmd)
            expected=model.actor.act(env.obs,env.frames)
            row=samples.collect(0.)
            assert torch.allclose(expected,row['action'],atol=2.e-5,rtol=0.)
            assert torch.equal(row['command'],cmd)
            assert row['action'].abs().le(model.actor.limit).all()
            assert all(torch.isfinite(x).all() for x in row.values())
            if i==29:
                selected=torch.arange(args.num_envs,device=device)%7==0
                row['done'] |= selected
                env.reset_rows(selected)
                samples.mem[selected]=0.
                samples.roll(selected.nonzero().flatten())
            model.actor.reset(row['done'])
            assert torch.allclose(samples.mem,model.actor.memory,atol=2.e-5,rtol=0.)
            buffer.append(row)
        assert not env.env.sim.wp_data.overflow.numpy().any()
        window=buffer.window(6,8192)
        assert (~window['mask']).any() and (window['mask'] & window['done']).any()
        assert not (window['mask'][1:] & window['done'][:-1]).any()
        model.actor.reset()
        engine=Engine(model,buffer,args.batch)
        wm=engine.world.step(engine.world_batch(),learn=False)
        batch=engine.policy_batch()
        assert not batch['done'][0].any()
        with torch.no_grad():
            expected=model.actor(batch['state'][:,:16],batch['command'][0],batch['memory'])[0]
            _,_,_,u=model.imagine(batch)
            assert torch.equal(u[0],expected) and u.abs().le(model.actor.limit).all()
        # 捕获的图须对新输入重算，且每次重放从空梯度开始。
        with torch.no_grad():
            engine.policy.batch['command'].copy_(batch['command'])
        first=engine.policy.step(batch,learn=False)
        second=engine.policy.step(batch,learn=False)
        assert torch.allclose(first,second,rtol=2.e-4,atol=1.e-5)
        pi=engine.policy_step(False)
        assert torch.isfinite(wm).all() and torch.isfinite(pi).all() and min(wm[-1],pi[-2],pi[-1])>0
        if args.resume:
            for name,opt in engine.optimizers().items():
                original=saved['optimizers'][name]
                restored=opt.state_dict()
                assert restored['param_groups']==original['param_groups'] and restored['state'].keys()==original['state'].keys()
                for key,state in restored['state'].items():
                    for k,x in state.items():
                        assert torch.equal(x.cpu(),original['state'][key][k]) and torch.isfinite(x).all()
            # 合成输入干预只允许影响本拍可见的通道，不能提前移动旧的髋读数。
            inp=batch['state']
            a0=torch.zeros_like(u[0])
            y0=model.world(inp,a0,batch['history'],batch['ground'][0])[0]
            y1=model.world(inp,a0+1.,batch['history'],batch['ground'][0])[0]
            assert torch.equal(y0[:,6:12],y1[:,6:12]) and torch.equal(y0[:,13:15],y1[:,13:15])
            assert not torch.equal(y0[:,16:],y1[:,16:])
            report.update(direct_verified=True,optimizer_restore=True)
        else:
            assert all(not opt.state for opt in engine.optimizers().values())
        assert all(torch.equal(p,q) for p,q in zip(source,[p for m in (model.actor,model.world,model.critic)
                                                        for p in m.parameters()],strict=True))
        report.update(adam_updates=0,graph_repeat=True,world_gradient=float(wm[-1]),
                      policy_gradient=float(pi[-2]),critic_gradient=float(pi[-1]),
                      masked=int((~window['mask']).sum()),transitions=buffer.count*args.num_envs,
                      peak_bytes=torch.cuda.max_memory_allocated(),passed=True)
    finally:
        env.close()
    with args.output.open('x') as fp:
        json.dump(report,fp,indent=2,allow_nan=False)
    print('COURSE_CHECK_PASSED',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--num-envs',type=int,default=4096)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--initial',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--resume',type=Path)
    args=p.parse_args()
    if not __debug__ or args.output.exists():
        p.error('Require assertions and a new output file')
    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('No learning during preflight')):
        check(args)


if __name__=='__main__':
    main()
