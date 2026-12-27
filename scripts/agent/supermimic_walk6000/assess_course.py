"""GPU rollout of one policy over all video tasks. Multiple files run in independent worlds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ct_mjlab.supermimic_walk6000.course import CourseEnv, TRACKS, APPROACH, WIDTH, segments, reset_tracks
from ct_mjlab.supermimic_walk6000.terrain_policy import load_policy, MEMORY, sensors
from ct_mjlab.supermimic_walk6000.terrain_train import sha, INITIAL, CourseLearner

DT = .01
STEPS = 1100


def cases():
    plan = []
    def add(kind, v=0., w=0., h=.28, track=0, pulse=0, push=0.):
        plan.append(dict(kind=kind, v=v, w=w, h=h, track=track, pulse=pulse, push=push))
    for h in (.186,.22,.26,.28,.30,.33,.35):
        add('still',h=h)
        add('sprint',3.,0.,h)
        add('reverse',-2.7,0.,h)
        add('spin',0.,12.,h)
        add('spin_move',1.4,8.,h)
        add('spin_move',.65,8.,h)
        add('spin_move',.5,8.,h)
    for h in (.32,.35,.365,.4):
        add('height',h=h)
        add('spin_height',w=12.,h=h)
    for v in (0.,1.,1.5,1.8):
        for h in (.20,.203,.22,.26,.28,.30):
            for pulse in (65,120,170,225):
                add('double_jump' if not v else 'running_jump',v,0.,h,pulse=pulse)
    for k in range(1,len(TRACKS)):
        heights = (.28,.30,.32,.34,.35,.355,.36) if k<=4 else (.20,.235,.26,.28,.30,.32,.34)
        for h in heights:
            for v in (1.,1.25,1.4,1.5,1.6,1.7,1.8,1.9,2.,2.2,2.5,2.8):
                add(TRACKS[k],v,0.,h,k)
        if k in (9,10,11,13):
            for h in (.25,.28,.30,.32):
                for v in (1.2,1.4,1.6,1.8):
                    add(TRACKS[k]+'_push',v,0.,h,k,push=.5)
    return plan


class StartAngle(CourseEnv):
    """相同的实车参数与碰撞体。只在复位时设置已注明的入射角和车头方向。"""

    def __init__(self,track,seed,rows,direct):
        self.angle = torch.tensor([row.get('entry_deg',0.) for row in rows], device=track.device).deg2rad()
        self.back = torch.tensor([row.get('backwards',False) for row in rows], device=track.device)
        super().__init__(track,seed,direct=direct)

    def physics_cfg_factory(self,**kwargs):
        cfg=super().physics_cfg_factory(**kwargs)
        def place(env,env_ids):
            if env_ids is None:
                env_ids=torch.arange(env.num_envs,device=env.device)
            reset_tracks(env,env_ids)
            angle=self.angle[env_ids]
            yaw=angle+torch.pi*self.back[env_ids]
            robot=env.scene['robot']
            root=robot.data.default_root_state[env_ids].clone()
            root[:,:3]=env.scene.env_origins[env_ids]
            root[:,1]-=4.6*angle.tan()
            root[:,2]+=env.action_manager.get_term('pd').reset_root_height[env_ids]
            root[:,3:7]=0.
            root[:,3],root[:,6]=(yaw/2).cos(),(yaw/2).sin()
            root[:,7:]=0.
            robot.write_root_state_to_sim(root,env_ids=env_ids)
        cfg.events['reset_pose'].func=place
        return cfg


def travel_cases():
    # 同一策略，两种操作方式。恒定前速在车头坐标系内会绕圈。
    return [dict(kind='spin_move',track=0,v=1.4,w=8.1,h=.24,pulse=0,push=0.,phase_sync=sync)
            for sync in (False,True)]


def commands(rows,device):
    x=torch.tensor([[c['v'],c['w'],c['h'],c['pulse']] for c in rows],device=device)
    v,w,h,pulse=x.T
    def tag(*names):
        return torch.tensor([c['kind'] in names for c in rows],device=device)
    t=torch.arange(STEPS,device=device)[:,None]
    move=tag('spin_move')
    speed=torch.where(move,((t-210.)/130.).clamp(0.,1.),(t>=70).float())*v
    speed=torch.where(tag('sprint') & (t>=510), -2.7, speed)
    speed=torch.where((t>=905) & tag('spin_move','spin_height','spin','sprint','reverse'),0.,speed)
    turn=w*((t>=105)&(t<905))
    wave=.5-.5*torch.cos(2.*torch.pi*((t-120).clamp(0,720)/360.))
    height=torch.where(tag('spin_height','height'), .20+(h-.20)*wave,h)
    height=torch.where((pulse>0)&((t==pulse)|(t==pulse+350)),.56,height)
    return torch.stack((speed,turn,height),2)


def assess(record,rows):
    out=[]
    for k,c in enumerate(rows):
        x=record[:,k]
        end=int(x[:,0].sum())
        tick=x[:max(1,end)]
        complete=end==len(x) and not bool(tick[-1,19])
        cause='complete' if complete else ('ground' if tick[-1,1] else 'unloaded' if tick[-1,13] else 'pose')
        m=dict(**c,id=k,complete=complete,reason=cause,end_s=round(end*.01,3),
               max_x=float(tick[:,6].max()),pitch_peak=float(abs(tick[:,4]).max()),
               max_lateral=float(abs(tick[:,7]).max()))
        if c['track']:
            line=max(b for _,b,_,_ in segments(c['track']))+.30
            crossed=np.flatnonzero(tick[:,6]>=line)
            crossing=(tick[:,6]>APPROACH-.18)&(tick[:,6]<line)
            inside=bool(crossing.any() and abs(tick[crossing,7]).max()<WIDTH*.5-.32) if 'entry_deg' in c else bool(m['max_lateral']<WIDTH*.5-.32)
            last=len(tick)-1
            if len(crossed):
                last=min(last,int(crossed[0])+125)
            good=bool(complete and len(crossed) and inside and
                      (not c['push'] or tick[:,14].sum()>0))
            m.update(finish_x=line,passed=good,inside=inside,exit_s=round((crossed[0]+1)*.01,3) if len(crossed) else None,
                     height_final=float(tick[-50:,2].mean()),
                     speed_after=float(tick[max(0,last-50):last+1,3].mean()),
                     rise=float(tick[:,8].max()-tick[0,8]),min_height=float(tick[:,2].min()),
                     push_ticks=int(tick[:,14].sum()))
        elif c['pulse']:
            events=[]
            for start in (c['pulse']+140,c['pulse']+490):
                active=x[start:start+115]
                airborne=(active[:,9]>.008)&(active[:,10]<.05)&(active[:,0]>0)
                ids=np.flatnonzero(airborne)
                land=np.flatnonzero((active[:,10]>.1)&(active[:,0]>0))
                land=land[land>ids[-1]] if len(ids) else []
                gap=float(np.max(active[airborne,9])) if len(ids) else 0.
                ok=bool(len(land) and gap>.01 and len(ids)>=4)
                bottom=None
                if len(land):
                    lo=start+int(land[0])
                    bottom=float(x[lo:min(lo+45,end),2].min())
                events.append(dict(gap=gap,air_s=len(ids)*.01,landed=ok,minimum_after=bottom))
            little=min(e['gap'] for e in events)
            m.update(jumps=events,gap=little,recovered_v=float(tick[-60:,3].mean()),
                     passed=bool(complete and all(e['landed'] for e in events) and little>=.361))
        else:
            travel=x[330:870]
            valid=travel[:,0]>0
            def mean(a):
                return float(a[valid].mean()) if valid.any() else None
            m.update(speed=mean(travel[:,3]),yaw=mean(travel[:,11]),horizontal=mean(travel[:,12]),
                     lo=float(tick[110:,2].min()) if end>110 else None,
                     hi=float(tick[110:,2].max()) if end>110 else None,
                     last_speed=float(tick[-50:,12].max()),passed=False)
            if complete:
                name=c['kind']
                if name=='sprint':
                    m.update(forward=float(x[365:495,3].mean()),backward=float(x[825:905,3].mean()),
                             maximum=float(x[200:510,3].max()),minimum=float(x[600:905,3].min()))
                    m['passed']=m['forward']>=2.90 and m['backward']<=-2.60
                elif name=='reverse':
                    m['passed']=m['speed']<=-2.60
                elif name=='spin':
                    m['passed']=abs(m['yaw']-12.)<=.2
                elif name=='spin_move':
                    m['passed']=abs(m['yaw']-8.)<=.25 and m['horizontal']>=1.4
                elif name in ('height','spin_height'):
                    m['passed']=abs(m['hi']-c['h'])<.025 and m['lo']<.225 and (not c['w'] or abs(m['yaw']-12.)<.35)
                else:
                    m['passed']=bool(tick[200:,12].max()<=.05 and abs(tick[200:,2]-c['h']).max()<=.03)
        out.append(m)
    return out


def parallel(actors, num, device):
    # 每个存档独立的环境片、历史和权重。所有分组执行相同命令。
    n=num*len(actors)
    obs=torch.zeros(n,16,device=device)
    cmd=torch.zeros(n,3,device=device)
    mem=torch.zeros(n,MEMORY,device=device)
    def forward():
        blocks=[actor(a,b,c) for actor,a,b,c in zip(actors,obs.split(num),cmd.split(num),mem.split(num),strict=True)]
        return tuple(torch.cat(group) for group in zip(*blocks))
    graph=torch.cuda.CUDAGraph()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            forward()
        with torch.cuda.graph(graph,stream=stream):
            outputs=forward()
    torch.cuda.current_stream().wait_stream(stream)
    def act(x,u):
        obs.copy_(x)
        cmd.copy_(u)
        graph.replay()
        action, next_mem, flight, _, _ = outputs
        mem.copy_(next_mem)
        return action,flight
    return act


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device='cuda:0'
    actors=[]
    for path in args.checkpoint:
        if sha(path)==INITIAL:
            actor=CourseLearner(path,device).actor.eval().requires_grad_(False)
        else:
            actor=load_policy(path,device)
        actors.append(actor)
    modes={getattr(actor,'direct',False) for actor in actors}
    if len(modes)!=1:
        raise ValueError('Cannot combine different control timings in one scene')
    direct=modes.pop()
    plan=travel_cases() if args.spin_travel else cases()
    if args.plan:
        plan=json.loads(args.plan.read_text())
    if not plan:
        raise ValueError('No cases')
    args.output.mkdir(parents=True,exist_ok=False)
    rows=plan*len(actors)
    track=torch.tensor([r['track'] for r in rows],device=device)
    push=torch.tensor([r['push'] for r in rows],device=device)
    if args.spin_travel:
        if args.plan or len(actors)!=1:
            raise ValueError('Use one frozen policy and no plan overrides for --spin-travel')
        env=CourseEnv(track,args.seed,plane=True,direct=direct)
    elif any('entry_deg' in row for row in rows):
        env=StartAngle(track,args.seed,rows,direct)
    else:
        env=CourseEnv(track,args.seed,direct=direct)
    try:
        assert env.env.sim.data.qpos.is_cuda and env.dt==.01
        act=parallel(actors,len(plan),device)
        schedule=commands(plan,device)
        if args.stop:
            # 原指令完整保留，11 秒后统一撤速度，附加 5 秒恢复。原窗口单独计分。
            rest=schedule.new_zeros(500,len(plan),3)
            rest[:,:,2]=.26
            schedule=torch.cat((schedule,rest),0)
        live=torch.ones_like(track,dtype=torch.bool)
        pushed=~live
        phase=push.clone()
        record=[]
        qpos=env.env.sim.data.qpos
        velocity=env.env.sim.data.qvel
        if args.poses:
            poses=[qpos.clone()]
            substeps=[]
            env.action.record_substeps=True
            inputs=[]
        print('cases',len(plan),'policies',len(actors),'robot',env.installed,flush=True)
        for idx,target in enumerate(schedule):
            if args.spin_travel:
                # 仅从延迟陀螺仪积分角度。固定方向的前速投影到旋转中的车头。
                phase += env.obs[:,2]*.04
                ramp=min(max((idx-225)/85.,0.),1.)*min(max((970.-idx)/100.,0.),1.)
                target[:,0]=0.
                if 230<=idx<970:
                    target[0,0]=1.4*ramp
                    target[1,0]=1.4*ramp*phase[1].cos()
                target[:,1]=8.1 if 230<=idx<970 else 0.
            command=target.repeat(len(actors),1)
            env.set_command(command)
            action,flight=act(sensors(env.obs),command)
            # 通过第二条减速带后沿前进方向叠加一次实测定义的 +0.50 m/s 速度扰动。
            impact=(push>0)&~pushed&live&(env.position[:,0]>=APPROACH+1.55)
            velocity[:,0].add_(push*impact)
            pushed |= impact
            a=action.masked_fill(~live[:,None],0.)
            done=env.transition(a,flight)
            loc=env.position-env.env.scene.env_origins
            pitch=env.gravity[:,0].clamp(-1.,1.).asin().rad2deg()
            record.append(torch.stack((live,env.grounded,env.height,env.linear[:,0],pitch,env.gravity[:,1],
                loc[:,0],loc[:,1],env.position[:,2],env.measurement().amin(1),env.load,env.angular[:,2],
                velocity[:,:2].norm(dim=1),env.unloaded,impact,velocity[:,0],velocity[:,1],env.angular[:,1],
                env.gravity[:,2],done),1))
            live=live & ~done
            if args.poses:
                poses.append(qpos.clone())
                inputs.append(a)
                raw=torch.stack(env.action.substep_rows)
                assert len(raw)==10
                substeps.append(raw[:,:,[6,7,8,9,10,11,12,13,14,15,16,17]].contiguous())
            if idx%250==0:
                print(idx,live.view(len(actors),-1).sum(1).tolist(),flush=True)
        assert not env.env.sim.wp_data.overflow.numpy().any()
        record=torch.stack(record).cpu().numpy()
        if not np.isfinite(record).all():
            raise FloatingPointError('Nonfinite measurement')
        if args.poses:
            poses=torch.stack(poses).cpu().numpy()
            poses[:,:,1]-=env.env.scene.env_origins[:,1].cpu().numpy()
            inputs=torch.stack(inputs).cpu().numpy()
            substeps=torch.cat(substeps).cpu().numpy()
            assert np.isfinite(poses).all() and np.isfinite(inputs).all() and np.isfinite(substeps).all()
        for i,path in enumerate(args.checkpoint):
            sl=slice(i*len(plan),(i+1)*len(plan))
            data=record[:,sl]
            results=assess(data[:STEPS],plan)
            if args.spin_travel:
                for j,sample in enumerate(results):
                    s=data[380:870,j]
                    sample['translation_window_s']=[3.8,8.7]
                    sample['mean_yaw']=float(s[:,11].mean())
                    sample['mean_speed']=float(s[:,12].mean())
                    sample['translation_speed']=float(np.linalg.norm(data[869,j,6:8]-data[379,j,6:8])/4.9)
                    sample['passed']=bool(sample['complete'] and abs(sample['mean_yaw']-8.)<=.25
                                          and sample['translation_speed']>=1.4)
            if args.stop:
                for j,sample in enumerate(results):
                    allrows=data[:,j]
                    sample['course_complete']=sample['complete']
                    sample['course_end_s']=sample['end_s']
                    sample['course_passed']=sample['passed']
                    sample['complete']=bool(allrows[-1,0] and not allrows[-1,19])
                    sample['end_s']=round(float(allrows[:,0].sum())*.01,3)
                    sample['passed']=sample['complete'] and sample['course_passed']
                    if sample['course_complete'] and not sample['complete']:
                        sample['reason']='recovery_failure'
                    sample['park_peak_10ms']=float(allrows[-200:,12].max())
                    sample['park_pitch_deg']=float(abs(allrows[-200:,4]).max())
            folder=args.output/path.stem
            folder.mkdir()
            summary=dict(actor=path.name,sha256=sha(path),seed=args.seed,gpu=torch.cuda.get_device_name(),
                backend='mujoco_warp_gpu',plant=env.installed,assets=env.assets,
                common_input='initial reset at rest',script_sha256=sha(__file__),updates=0,seconds=len(schedule)*.01,course_seconds=STEPS*.01,dt=DT,
                n=len(plan),phases={},samples=results)
            for kind in dict.fromkeys(item['kind'] for item in results):
                trials=[item for item in results if item['kind']==kind]
                summary['phases'][kind]=dict(n=len(trials),complete=sum(r['complete'] for r in trials),
                    passed=sum(r['passed'] for r in trials))
            if args.poses:
                np.savez_compressed(folder/'trace.npz',record=data,qpos=poses[:,sl],actions=inputs[:,sl],substeps=substeps[:,sl],
                    commands=schedule.cpu().numpy(),track=track[sl].cpu().numpy())
                summary['trace_sha256']=sha(folder/'trace.npz')
            (folder/'result.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
            print(path.stem,{k:v['passed'] for k,v in summary['phases'].items()})
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan',type=Path)
    p.add_argument('--poses',action='store_true')
    p.add_argument('--spin-travel',action='store_true',help='Compare constant and gyro-synchronized velocity requests')
    p.add_argument('--stop',action='store_true',help='Add a separately scored five-second stop after the full 11 s trial')
    p.add_argument('--seed',type=int,default=423)
    run(p.parse_args())
