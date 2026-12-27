"""相同直连复位、时间常数、噪声种子和延迟序列的短程停车诊断，独立于正式验收。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from ct_mjlab.supermimic_walk6000.course import CourseEnv
from ct_mjlab.supermimic_walk6000.terrain_policy import load_policy, sensors
from ct_mjlab.supermimic_walk6000.terrain_train import sha
from scripts.agent.supermimic_walk6000.assess_course import parallel
from scripts.agent.supermimic_walk6000.eval_world import snapshot


@torch.inference_mode()
def probe(args):
    device='cuda:0'
    torch.manual_seed(429)
    torch.set_num_threads(1)
    table=[(h,s) for h in (.186,.22,.26) for s in (-.5,0.,.5)]
    if args.auto_stop:
        table=[(h/100.,s) for h in range(26,36) for s in (2.5,-2.5)]
    n=len(table)*32
    actors=[load_policy(f,device) for f in args.checkpoint]
    assert all(actor.direct and actor.low_brake for actor in actors)
    if args.auto_stop:
        for actor in actors:
            actor.stop_decel='auto'
    env=CourseEnv(torch.zeros(n,device=device,dtype=torch.long),429,plane=True,training=True,direct=True)
    try:
        pd=env.action
        buf=pd.disturbances
        # 只在这项压力诊断纳入罕见旧帧。前半条件按原训练分布，后半条件含完整分布。
        with args.frequency.open() as f:
            rows=[tuple(map(int,row[1:9])) for row in list(csv.reader(f))[1:]]
        assert sum(row[-1] for row in rows)==37354
        full=buf.table.new_tensor(rows)
        buf.sensors=pd.sensor_frame()[None].expand(16,-1,-1).clone()
        def matched_draw():
            # 每档 16 组只用常见组合，16 组按全部频数取，政策间共用同一随机序列。
            index=torch.randint(37354,(n//2,),device=device)
            original()
            buf.ages[1::2]=full[torch.searchsorted(cumulative,index,right=True),:7]
        original=buf.draw
        cumulative=full[:,7].cumsum(0)
        buf.draw=matched_draw
        height,target=torch.tensor(table,device=device).repeat_interleave(32,dim=0).T
        t=torch.arange(1050,device=device)[:,None]*.01
        ramp=((t-1.).clamp(0.,.5)-(t-5.).clamp(0.,.5))*target.sign()
        if args.auto_stop:
            # 与直线急停窗口对齐，停车指令在第 540 拍直接归零。
            ramp=torch.zeros_like(ramp)
            ramp[160:540]=target
        commands=torch.stack((ramp,torch.zeros_like(ramp),height.expand_as(ramp)),2)
        pd.record_substeps=True
        restore=snapshot(env)
        outputs=[]; fingerprint=None
        for f,actor in zip(args.checkpoint,actors):
            act=parallel([actor],n,device)
            restore()
            env.support.reset(slice(None))
            live=torch.ones(n,dtype=torch.bool,device=device)
            series=[]; delays=[]
            digest=hashlib.sha256()
            for v in (env.env.sim.data.qpos,env.env.sim.data.qvel,env.obs,pd.hip_torque_time_constants_ms,torch.cuda.get_rng_state()):
                digest.update(v.cpu().numpy().tobytes())
            for command in commands:
                env.set_command(command)
                action,flight=act(sensors(env.obs),command)
                done=env.transition(action.masked_fill(~live[:,None],0.),flight)
                live &= ~done
                raw=torch.stack(pd.substep_rows)
                peak=raw[:,:,6:8].norm(dim=2).amax(0)
                series.append(torch.stack((peak,raw[:,:,3].mean(0),raw[:,:,13].abs().amax(0),env.height),1))
                delays.append(buf.ages.clone())
            data=torch.stack(series)
            history=torch.stack(delays)
            digest.update(history.cpu().numpy().tobytes())
            digest.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
            assert not env.env.sim.wp_data.overflow.numpy().any() and torch.isfinite(data).all()
            if fingerprint is None:
                fingerprint=digest.hexdigest()
            assert fingerprint==digest.hexdigest()
            peak=data[700:,:,0].amax(0)
            cruise=(data[300:500,:,1]-target).abs().mean(0)
            if args.auto_stop:
                peak=data[940:1040,:,0].amax(0)
                cruise=(data[440:540,:,1]-target).abs().mean(0)
            hold=(peak<=.05)&(cruise<=.10)&live
            row=dict(file=str(f),sha256=sha(f),passed=hold.nonzero().flatten().tolist(),conditions={})
            if args.auto_stop:
                from ct_mjlab.supermimic_walk6000.terrain_policy import AUTO_STOP_PROFILE
                row.update(profile=AUTO_STOP_PROFILE,live=live.tolist(),terminal_speed_peak=peak.tolist(),
                           cruise_mae=cruise.tolist(),pitch_peak=data[540:,:,2].amax(0).tolist())
            for k,name in enumerate(['core','including_tail']):
                match=live[k::2]
                row['conditions'][name]=dict(n=len(match),live=int(match.sum()),passed=int(hold[k::2].sum()),
                    peak_p95=float(peak[k::2][match].quantile(.95)) if match.any() else None,
                    by_height=hold[k::2].view(10 if args.auto_stop else 3,-1).sum(1).tolist(),
                    ages_over_five=int((history[:,k::2].amax(2)>5).sum()))
            outputs.append(row)
            print(f.name,row['conditions'],flush=True)
        with args.output.open('x') as fp:
            json.dump(dict(gpu=torch.cuda.get_device_name(),seed=429,seconds=10.5,n=n,updates=0,plant=env.installed,
                           table=table,initial_and_delays_sha256=fingerprint,models=outputs),fp,indent=2,allow_nan=False)
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path,nargs='+')
    p.add_argument('--frequency',required=True,type=Path)
    p.add_argument('--auto-stop',action='store_true',help='Fixed speed releases at 26 to 35 cm with live sensor variation')
    p.add_argument('--output',type=Path,required=True)
    probe(p.parse_args())
