"""Independent recurrent PyTorch reference for every original policy request."""
import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np
import torch

from direct_log_replay import read
from export_direct_onnx import configure, checked_actor, digest, IO, AUTO_STOP_PROFILE


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--auto-stop-4500',action='store_true')
    for name in ('source','parent','inputs','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    configure(args.auto_stop_4500)
    actor=checked_actor(args.source,args.parent,args.auto_stop_4500)
    rows,inputs,masks=read(args.inputs)
    root=args.out
    meta=json.loads((root/'graph.json').read_text())
    assert meta['pt_sha256']==digest(args.source) and meta['parent_sha256']==digest(args.parent) and meta['signature']==IO
    assert meta.get('stop_decel_profile')==(AUTO_STOP_PROFILE if args.auto_stop_4500 else None)
    assert meta['sha256']==digest(root/'policy.onnx') and meta['checker_full']
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat()
    begin=time.monotonic()
    # 原始日志从未要求跳跃。单独检查触发、滞回、二次脉冲和方向反转，绝不接电机。
    fixture=np.repeat(inputs[0][:1],800,axis=0).astype('f')
    fixture[:,6:9]=[0.,0.,1.3]
    fixture[100:225,6]=1.
    fixture[225:320,6]=-1.
    fixture[360:390,7]=.375
    fixture[440:490,8]=.93
    fixture[[21,496],8]=2.8
    fixture[500:700,19:]=.125
    inputs.append(fixture)
    masks.append(np.full(len(fixture),4,dtype=np.uint8))
    rows.append(dict(name='synthetic_shadow_only',n=len(fixture)))
    offsets=np.cumsum([0]+[len(x) for x in inputs])
    obs=np.concatenate(inputs)
    values=torch.as_tensor(obs,device='cuda:0')
    actions=values.new_empty(len(obs),6)
    memory=values.new_empty(len(obs),139)
    for index,row in enumerate(rows):
        lo,hi=offsets[index:index+2]
        actor.reset()
        for i in range(lo,hi):
            # 使用已验收加载逻辑的原生 act，不调用导出 wrapper。
            actions[i].copy_(actor.act(values[i:i+1],None)[0])
            memory[i].copy_(actor.memory[0])
        torch.cuda.synchronize()
        assert torch.equal(memory[lo,:125],memory[lo,:25].repeat(5))
        assert torch.all(memory[lo:hi,132]==1)
        print('REFERENCE',row['name'],hi-lo,round(time.monotonic()-begin,2),flush=True)
    assert torch.isfinite(actions).all() and torch.isfinite(memory).all()
    assert torch.all(actions.abs()<=actor.limit)
    assert not memory[:offsets[-2],131].any()
    assert int((memory[offsets[-2]:,131]==1).sum())==2
    target=root/'replay_fp32.npz'
    with target.open('xb') as fp:
        np.savez_compressed(fp,obs=obs,expected_actions=actions.cpu().numpy(),expected_memory_out=memory.cpu().numpy(),
            offsets=offsets,labels=np.array([r['name']for r in rows]),quality=np.concatenate(masks))
    info=dict(start_utc=utc,seconds=time.monotonic()-begin,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        source_sha256=meta['pt_sha256'],parent_sha256=meta['parent_sha256'],onnx_sha256=meta['sha256'],vectors_sha256=digest(target),
        real_requests=int(offsets[-2]),synthetic=int(offsets[-1]-offsets[-2]),original_resets=len(rows)-1,rows=rows,
        observed_commands_min=(obs[:offsets[-2],6:9]/[2,.25,5]).min(0).tolist(),
        observed_commands_max=(obs[:offsets[-2],6:9]/[2,.25,5]).max(0).tolist(),
        action_peak=actions[:offsets[-2]].abs().amax(0).cpu().tolist(),
        quality_counts=np.bincount(np.concatenate(masks)).tolist(),
        parameter_updates=0,contains_no_policy_weights_other_than_source=True)
    if args.auto_stop_4500:
        info['stop_decel_profile']=AUTO_STOP_PROFILE
    (root/'reference.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('REFERENCE_OK',info['quality_counts'],info['vectors_sha256'])


if __name__=='__main__':
    main()
