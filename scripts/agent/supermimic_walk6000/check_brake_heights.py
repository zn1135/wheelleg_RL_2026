"""直连策略停车的高度筛查。仅取各车第一次终止前的轨迹，不做训练。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ct_mjlab.playback.cli import build
from ct_mjlab.playback.plant import sha
from scripts.agent.supermimic_walk6000.eval_clean import initial
from scripts.agent.supermimic_walk6000.eval_world import snapshot


@torch.inference_mode()
def check(args):
    torch.manual_seed(50001)
    if args.auto:
        args.stop_decel = 'auto'
    run = build(args)
    assert run.course and run.policy.direct
    # 三个速率分别用完全相同的高度、正反向和松键时刻。
    rows = [(cm, v, tick) for cm in range(26,36) for v in (2.5,-2.5) for tick in (465,505,540,575,620)]
    rates = [1.2,3.,4.]
    changes = []
    if args.auto:
        # 留出半厘米、不同松键时刻及中低速，避免仅在挑选参数的直线样本上有效。
        rows = [(i/2, v, tick) for i in range(52,71) for v in (2.5,-2.5,1.5,-1.5,.5,-.5)
                for tick in ((429,477,524,563,606) if abs(v)==2.5 else (438,588))]
        # 升降中松键。模拟每 100 ms 调整一次 Q/E，每次 5 mm。
        changes = [(h,v,k) for h in (26.,35.) for v in (2.5,-2.5) for k in (450,540,630)]
        rates = ['auto']
    steady_count = len(rows)
    rows += changes
    n = len(rows)
    plan = rows*len(rates)
    cases = [dict(segments=[dict(command=[0.,0.,h*.01])]) for h,_,_ in rows]
    try:
        run.open(cases,50001)
        env = run.env
        assert run.dt==.01 and run.actual['action_delay_ms']==5. and env.env.physics_dt==.001
        sim = env.env.sim
        h,v,release = env.obs.new_tensor(rows).T
        count = max(t for _,_,t in plan)+(1500 if args.auto else 500)
        buff = env.obs.new_empty((count,len(plan),10))
        active = torch.ones(n,device=args.device,dtype=torch.bool)
        def step(t, j, available):
            z = h*.01
            if changes:
                z[steady_count:] += (30.-h[steady_count:]).sign()*.005*min(18,max(0,(t-450)//10))
            cmd = torch.stack((v*((t>=160)&(release>t)), torch.zeros_like(v),z),1)
            env.set_command(cmd)
            action = run.policy.act(env.obs,env.history)
            done = env.transition(action.masked_fill(~available[:,None],0.),run.policy.flight)
            buff[t,j*n:(j+1)*n] = torch.stack((sim.data.qpos[:,0],sim.data.qpos[:,2],sim.data.qvel[:,0],
                sim.data.qvel[:,:2].norm(dim=1),env.gravity[:,0].clamp(-1.,1.).asin().rad2deg(),
                available,available & done,env.grounded,env.unloaded,env.failed),1)
            available &= ~done
        # 只进场一次，连同执行队列、轮载状态和网络记忆一起还原，避免独立热身产生偏差。
        split = min(t for _,_,t in rows)
        for t in range(split):
            step(t,0,active)
        assert active.all() and not sim.wp_data.overflow.numpy().any()
        fixed,restore = initial(env),snapshot(env)
        support = [x.clone() for x in (env.support.previous,env.support.age,env.support.streak)]
        memory = run.policy.memory.clone()
        for j,rate in enumerate(rates):
            restore()
            for x,y in zip((env.support.previous,env.support.age,env.support.streak),support):
                x.copy_(y)
            assert all(torch.equal(val,fixed[key]) for key,val in initial(env).items())
            run.policy.memory = memory.clone()
            run.policy.stop_decel = None if rate==1.2 else rate
            available = active.clone()
            if j:
                buff[:split,j*n:(j+1)*n] = buff[:split,:n]
            for t in range(split,count):
                step(t,j,available)
            assert not sim.wp_data.overflow.numpy().any()
            print(rate,'survived horizon',int(available.sum()),flush=True)
        a = buff.cpu().numpy()
        output=[]
        for i,(height,speed,k) in enumerate(plan):
            follow = {}
            if args.auto:
                # 主窗口仍为松键后五秒，另外核对第 5～15 秒的位移和速度。
                hold = a[k+499:k+1500,i]
                sustained = bool(hold[:,5].all() and not hold[:,6].any())
                follow = dict(end_cm=61.-height if i>=steady_count else height,held_15s=sustained,
                              drift_m=float(abs(hold[:,0]-hold[0,0]).max()) if sustained else None,
                              hold_peak_m_s=float(hold[:,3].max()) if sustained else None)
            x = a[:k+500,i]
            x = x[x[:,5]==1.]
            assert np.isfinite(x).all()
            complete = len(x)==k+500 and not x[-1,6]
            tail = x[k-1:]
            output.append(dict(cm=height,command=speed,tick=k,decel=rates[i//n],
                valid_s=len(x)*.01,complete=bool(complete),terminated=bool(x[-1,6]),
                grounded=bool(x[-1,7]),unloaded=bool(x[-1,8]),last_pitch=float(x[-1,4]),
                release_speed=float(tail[0,2]) if len(tail) else None,
                distance_m=float(((tail[:,0]-tail[0,0])*np.sign(speed)).max()) if complete else None,
                peak_abs_pitch_deg=float(abs(tail[:,4]).max()) if len(tail) else None,
                tail_peak_m_s=float(tail[-100:,3].max()) if complete else None,**follow))
        for height in sorted(set(h for h,_,_ in rows)):
            for rate in rates:
                group = [r for r in output if r['cm']==height and r['decel']==rate and
                         r.get('end_cm',height)==height and (args.auto or r['command']>0)]
                print(height,rate,'both' if args.auto else 'forward',sum(r['complete'] for r in group),
                      'tail_ok',sum(r['complete'] and r['tail_peak_m_s']<=.05 for r in group))
        args.output.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(args.output/'steps.npz',values=a)
        report=dict(task=run.task,iteration=run.iteration,checkpoint_sha256=sha(args.checkpoint),
            actual=run.actual,seed=50001,device=torch.cuda.get_device_name(),optimizer_updates=0,
            scope='height screen at 100 Hz, no resets, first termination only',
            layout=['x','z','vx','horizontal_speed','pitch_deg','valid','first_done','grounded','unloaded','failed'],
            trace_sha256=sha(args.output/'steps.npz'),rows=output)
        if args.auto:
            from ct_mjlab.supermimic_walk6000.terrain_policy import AUTO_STOP_PROFILE
            report.update(stop_decel_profile=AUTO_STOP_PROFILE,changes=len(changes),hold_s=15.)
            print('HOLD',sum(r['held_15s'] and r['hold_peak_m_s']<=.05 for r in output),'/',len(output))
        (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    finally:
        if hasattr(run,'physics'):
            run.physics.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--auto',action='store_true',help='Test the automatic setting at held-out speeds, heights and times')
    p.set_defaults(task='supermimic_walk6000',device='cuda:0',smp_prior=None,walk_checkpoint=None)
    check(p.parse_args())
