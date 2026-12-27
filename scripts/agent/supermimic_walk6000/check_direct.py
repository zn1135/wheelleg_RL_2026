"""在老车实测模型上逐毫秒核对直连动作延迟与七通道观测，不执行学习。"""
import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ct_mjlab.supermimic_walk6000.course import CourseEnv
from ct_mjlab.supermimic_walk6000.direct_can import TIMING, CORE, NOISE, TAU
from ct_mjlab.supermimic_walk6000.terrain_policy import sensors


@torch.inference_mode()
def check(n, random):
    track = torch.zeros(n,dtype=torch.long,device='cuda:0')
    env = CourseEnv(track,43,plane=True,direct=True,training=random)
    try:
        pd = env.action
        buf = pd.disturbances
        assert env.env.physics_dt == .001 and pd.cfg.pd_decimation==5 and env.dt==.01
        assert (buf.action_steps==5).all() and (buf.sensor_steps==5).all()
        assert pd.delay_legs and pd.hip_torque_response_enabled
        assert env.installed['action_delay_ms']==5. and env.installed['sensor_delay_ms']==TIMING['feedback_ms']
        command=env.obs.new_tensor([0.,0.,.26]).expand(n,-1)
        action=env.obs.new_tensor([.1,-.1,.2,.1,-.1,.2]).expand(n,-1)
        frames=[]; requests=[]; controls=[]; torques=[]
        original=pd.apply_actions
        def capture():
            original()
            requests.append(pd._control_actions.clone())
            torques.append(pd._torques.clone())
            controls.append(env.env.sim.data.ctrl.clone())
        sample=buf.sample
        def read(x):
            frames.append(x.clone())
            sample(x)
        env.set_command(command)
        with patch.object(pd,'apply_actions',capture), patch.object(buf,'sample',read):
            env.transition(action,track.bool())
        assert len(requests)==len(frames)==10
        assert not torch.stack(requests[:5]).any()
        assert torch.equal(torch.stack(requests[5:]),action.expand(5,-1,-1))
        assert all(torch.equal(torques[k],torques[k//5*5]) for k in range(10))
        # 独立按时间、关节顺序从逐毫秒真值中取回本拍实际输入。
        ids=buf.ages[:,[0]*6+[1,2,3,4,1,2,5,3,4,6]]
        raw=torch.stack(frames).gather(0,(9-ids).unsqueeze(0)).squeeze(0)
        observed=sensors(env.obs)
        assert torch.equal(raw,buf.observed())
        error=abs(observed-raw)
        if random:
            scale=sensors(raw.new_tensor(NOISE)[None])
            assert (error<=scale+2.e-6).all() and (error[:,scale[0]>0].amax(0)>0).all()
            old=pd.hip_torque_time_constants_ms.clone()
            done=track.clone().bool()
            done[::2]=True
            keep=env.obs[~done].clone()
            env.reset_rows(done)
            current=pd.hip_torque_time_constants_ms
            assert torch.equal(old[~done],current[~done]) and not torch.equal(old[done],current[done])
            assert torch.equal(keep,env.obs[~done]) and not buf.actions[:,done].any()
            assert torch.equal(current[:,:2],current[:,2:])
            for i,(lo,hi) in enumerate(TAU):
                assert current[:,i].min()>=lo and current[:,i].max()<=hi
            counts=track.new_zeros(len(CORE))
            for _ in range(max(32,65536//n)):
                buf.draw()
                matched=(buf.ages[:,None]==buf.table[None,:,:7]).all(-1)
                assert matched.any(-1).all()
                counts+=matched.sum(0)
            deviation=abs(counts/counts.sum()-buf.table[:,7]/36857).max()
            assert deviation<.01
        else:
            assert not error.any() and torch.equal(buf.ages,track.new_tensor(TIMING['feedback_ms']).expand(n,-1))
        assert not env.env.sim.wp_data.overflow.numpy().any()
        return dict(plant=env.installed,gpu=torch.cuda.get_device_name(),gpu_envs=n,
                    max_noise=error.amax(0).tolist(),delay_histogram_max_error=float(deviation) if random else 0,
                    first_pd_ms=5,randomized=random,updates=0,passed=True)
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frequency',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=64)
    args=p.parse_args()
    if not __debug__ or args.output.exists():
        p.error('Requires assertions and fresh output')
    with args.frequency.open() as fp:
        rows=[tuple(map(int,row[1:9])) for row in csv.reader(fp) if row[0]=='core']
    assert tuple(rows)==CORE and sum(row[-1] for row in CORE)==36857
    results=[]
    for random in (False,True):
        results.append(check(args.num_envs,random))
        print('DIRECT_PASS',random,results[-1]['first_pd_ms'],flush=True)
    with args.output.open('x') as fp:
        json.dump(results,fp,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
