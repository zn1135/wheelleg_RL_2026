"""用老车直连的逐拍捕获、策略请求与原 ONNX 复核物理输入和五帧历史，不下发动作。"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.direct_can import TASKS
from ct_mjlab.envs.chuanliantui.fudan_ppo_walk.fudan_ppo_walk_config import FudanWalkCfg
from ct_mjlab.fudan_ppo_walk.contract import CONTRACT, RESET_CONTRACT

# 当前实机枚举尚无 Up，不能拿 Step 的 3 号代替。
PROFILES = {'fudan_ppo_walk':0, 'fudan_ppo_jump':1, 'fudan_ppo_down':2, 'fudan_ppo_step':3}
AXES = ('lf','lr','rf','rr','lw','rw')
SIGNS = np.array([1,1,-1,-1,1,-1],dtype='f')
CENTER = np.array([-.664720554,.667594582,.664720554,-.667594582],dtype='f')


def gravity(quat):
    """原始 IMU wxyz → 车体系 → 投影重力。俯仰参考只叠加一次。"""
    q=np.asarray(quat,dtype='f')[:,[0,2,1,3]].copy()
    q[:,1]*=-1
    norm2=sum(x*x for x in q.T)
    if not np.isfinite(norm2).all() or (norm2<1.e-6).any():
        raise ValueError('Invalid IMU quaternion')
    q/=np.sqrt(norm2)[:,None]
    w,x,y,z=q.T
    gx,gy,gz=2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1
    pitch=np.float32(-2.*np.pi/180.)
    c,s=np.cos(pitch),np.sin(pitch)
    return np.column_stack((c*gx+s*gz,gy,c*gz-s*gx))


def reconstruct(gyro,quat,position,velocity,command,previous,scale,starts):
    """按原部署代次固定髋角分支。动作历史保留 PPO 的实测上次动作。"""
    q=position*SIGNS[:4]
    period=np.float32(2*3.14159)
    first=np.maximum.accumulate(np.where(starts,np.arange(len(q)),0))
    q=q-np.floor((q[first]-CENTER)/period+.5)*period
    nominal=np.asarray(FudanWalkCfg.control.nominal_leg_positions,dtype='f')
    rates=(velocity*SIGNS)[:,[0,1,4,2,3,5]]
    obs=np.column_stack((gyro*.25,gravity(quat),command*scale,q-nominal,rates*.05,previous))
    if obs.shape!=(len(q),25) or not np.isfinite(obs).all():
        raise ValueError('Invalid direct observation')
    return np.clip(obs,-100.,100.)


def read(path):
    open_file=gzip.open if path.suffix=='.gz' else open
    with open_file(path,'rt',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def columns(rows,prefix,keys):
    return np.array([[r[prefix+str(k)] for k in keys] for r in rows],dtype='f')


def network(task,model):
    import onnxruntime as ort
    from ct_mjlab.envs.chuanliantui.fudan_ppo_jump.train import JumpRunner
    if not torch.cuda.is_available():
        raise RuntimeError('This check requires a GPU')
    spec=json.loads(model.with_name('interface.json').read_text())
    jump=task=='fudan_ppo_jump'
    expected=JumpRunner.contract if jump else CONTRACT
    if (spec.get('contract')!=expected or spec.get('reset_contract')!=RESET_CONTRACT
            or spec.get('task',task)!=task or hashlib.sha256(model.read_bytes()).hexdigest()!=spec['onnx_sha256']):
        raise ValueError('Expected the matching physical 25/125/6 export and interface')
    # Step 和 Down 的旧接口沿用 Walk 的合同，任务名写在配套的导出检查里。
    receipt=model.with_name('export-check.json')
    identified=spec.get('task')
    if receipt.is_file():
        verified=json.loads(receipt.read_text())
        identified=verified.get('task',identified)
        if (identified not in (None,task) or any(verified[k]!=spec[k] for k in ('checkpoint_sha256','onnx_sha256'))):
            raise ValueError('Mismatched task or ONNX export receipt')
    if not jump and task!='fudan_ppo_walk' and identified!=task:
        raise ValueError('Missing task identity in interface and export receipt')
    scale=np.array(spec.get('command_scale',[2.,.25,5.]),dtype='f')
    if not np.array_equal(scale,[3. if jump else 2.,.25,5.]):
        raise ValueError('Wrong task command scale')
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    opt.inter_op_num_threads=1
    sess=ort.InferenceSession(str(model),sess_options=opt,providers=[('CUDAExecutionProvider',{'use_tf32':0})])
    sess.disable_fallback()
    if sess.get_providers()[0]!='CUDAExecutionProvider':
        raise RuntimeError('CUDA execution provider not active')
    io=[(a.name,a.shape,a.type) for a in sess.get_inputs()+sess.get_outputs()]
    if io!=[('obs',[1,25],'tensor(float)'),('obs_history',[1,125],'tensor(float)'),('actions',[1,6],'tensor(float)')]:
        raise ValueError('Incompatible policy IO')
    return sess,scale,spec['onnx_sha256']


def replay(task,model,policy,capture,profile=None):
    profile_id=PROFILES.get(task)
    if profile is None:profile=profile_id
    if profile is None or profile<0 or (profile_id is not None and profile!=profile_id) or (
            task=='fudan_ppo_up' and profile in PROFILES.values()):
        raise ValueError('Specify a distinct, device-confirmed Up profile')
    sess,scale,digest=network(task,model)
    events=[r for r in read(policy) if int(r['profile'])==profile]
    req=[r for r in events if r['event']=='request']
    key=lambda r:(int(r['input_reset']),int(r['sequence']))
    keys=[key(r) for r in req]
    returned=[r for r in events if r['event']=='return' and r['valid']=='1' and r['accepted']=='1']
    answer={key(r):r for r in returned}
    if not req or len(keys)!=len(set(keys)) or len(answer)!=len(returned):
        raise ValueError('Missing requests or ambiguous reset/sequence pair')
    frames=read(capture)
    source={(int(r['reset_count']),int(r['now_ns'])):r for r in frames}
    if len(source)!=len(frames):
        raise ValueError('Duplicate capture timestamps within reset')
    matched=[source[(k[0],int(r['now_ns']))] for k,r in zip(keys,req)]
    if any(int(row['requested_seq'])!=k[1] for k,row in zip(keys,matched)):
        raise ValueError('Capture sequence differs at matched timestamp')
    if any(int(r['now_ns'])>=int(s['now_ns']) for r,s in zip(req,req[1:]) if r['input_reset']==s['input_reset']):
        raise ValueError('Requests out of order')
    adopted={}
    for r in frames:
        if r['applied_valid']=='1' and int(r['profile'])==profile:
            adopted.setdefault((int(r['reset_count']),int(r['adopted_seq'])),r)
    obs=columns(req,'obs_',range(25))
    history=columns(req,'history_',range(125))
    # 没有采用记录的尾拍仍核对传感器和推理，命令缺测单列。
    cmd=obs[:,6:9]/scale
    used=[i for i,k in enumerate(keys) if k in adopted]
    if used:
        cmd[used]=columns([adopted[keys[i]] for i in used],'model_',('vx','yaw','height_m'))
    starts=np.array([True]+[a!=b or s+1!=t for (a,s),(b,t) in zip(keys,keys[1:])])
    rebuilt=reconstruct(columns(matched,'body_g',('x_rad_s','y_rad_s','z_rad_s')),
        columns(matched,'quat_','wxyz'),columns(matched,'position_',AXES[:4]),columns(matched,'velocity_',AXES),
        cmd,columns(matched,'actions_used_',range(6)),scale,starts)
    # 裁剪日志或切入专项策略时沿用首拍已记录的四帧前缀，连续段只能用上一拍滚动。
    hist=np.empty_like(history)
    for i,first in enumerate(starts):
        hist[i,:100]=history[i,:100] if first else hist[i-1,25:]
        hist[i,100:]=rebuilt[i]
    def infer(x,h):
        return np.vstack([sess.run(['actions'],{'obs':o[None],'obs_history':p[None]})[0] for o,p in zip(x,h)])
    reference=infer(obs,history)
    pred=infer(rebuilt,hist)
    valid=[i for i,k in enumerate(keys) if k in answer]
    if not valid or any(answer[keys[i]]['request_ns']!=req[i]['now_ns'] for i in valid):
        raise ValueError('Missing or misaligned action return')
    actions=columns([answer[keys[i]] for i in valid],'actions_',range(6))
    err=abs(rebuilt-obs)
    checks=dict(observation=err.max(1),history=abs(hist-history).max(1),
                inference=abs(pred-reference).max(1),returned_action=abs(pred[valid]-actions).max(1))
    if any(not np.isfinite(v).all() for v in checks.values()):
        raise ValueError('Nonfinite result')
    limits=dict(observation=2.e-5,history=2.e-5,inference=1.e-4,returned_action=1.e-4)
    failures={k:[keys[valid[j] if k=='returned_action' else j] for j in np.flatnonzero(v>limits[k])]for k,v in checks.items()}
    return dict(task=task,model_sha256=digest,profile=profile,gpu=torch.cuda.get_device_name(),
        provider=sess.get_providers()[0],requests=len(req),segments=int(starts.sum()),adopted=len(used),
        command_unmatched=[k for k in keys if k not in adopted],returns=len(valid),
        return_unmatched=[k for k in keys if k not in answer],optimizer_updates=0,
        observation_field_max=err.max(0).tolist(),maximum={k:float(v.max()) for k,v in checks.items()},
        thresholds=limits,failures=failures,numeric_passed=not any(failures.values()),
        all_requests_matched=len(req)==len(used)==len(valid))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--profile',type=int,help='Only for a confirmed new Up profile')
    for k in ('model','policy','capture','output'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    report=replay(args.task,args.model,args.policy,args.capture,args.profile)
    with args.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(report['requests'],report['maximum'],report['numeric_passed'],report['all_requests_matched'])
    if not report['numeric_passed'] or not report['all_requests_matched']:raise SystemExit(1)
