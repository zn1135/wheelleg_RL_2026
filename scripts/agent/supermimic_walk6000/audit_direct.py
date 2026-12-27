"""从旧存档到 Jetson 直连续训，复核权重、三组 Adam、时序和预算。"""
import argparse
import json
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ct_mjlab.playback.plant import verified_assets
from ct_mjlab.supermimic_walk6000.direct_can import TIMING, TAU, NOISE
from ct_mjlab.supermimic_walk6000.terrain_policy import DIRECT_CONTRACT
from ct_mjlab.supermimic_walk6000.terrain_train import sha
from scripts.agent.supermimic_walk6000.audit_course import saved


def audit(args):
    root=args.experiment
    g4=root/'g4'
    pre=json.loads((g4/'pre.json').read_text())
    tests=json.loads((g4/'direct.json').read_text())
    assert len(tests)==2 and [r['randomized'] for r in tests]==[False,True]
    assert all(t['updates']==0 and t['passed'] and t['gpu']==pre['gpu'] and t['first_pd_ms']==5 for t in tests)
    assert 'Blackwell' in pre['gpu'] and pre['passed'] and pre['direct_verified'] and pre['optimizer_restore']
    assert pre['adam_updates']==0 and pre['masked']>0 and pre['graph_repeat'] and pre['horizon']==16
    assert pre['transitions']==pre['envs']*72 and pre['assets']==dict(verified_assets('supermimic_walk6000'),direct_can=TIMING)
    parent=saved(args.parent)
    assert pre['resume_sha256']==sha(args.parent) and pre['initial']==parent['initialization_sha256']
    assert pre['parent_updates']=={k+'_updates':parent[k+'_updates'] for k in ['actor','critic','world']}
    source=root/'verified-source'
    assert pre['source']==sha(source/'source.sha256')
    for line in (source/'source.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert digest==sha(source/name)
    wall=float((g4/'train.end').read_text())-float((g4/'train.start').read_text())
    log=(g4/'train.log').read_text()
    assert int((g4/'train.exit').read_text())==0 and 0<wall<=args.seconds
    assert log.count('TRAINING_COMPLETE')==log.count('PREFLIGHT_VERIFIED')==log.count('RESTORED')==1
    assert 'Traceback' not in log and pre['resume_sha256'] in log
    hashes={}
    for line in (g4/'output.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        f=Path(name)
        assert f.parent.resolve()==args.run.resolve() and sha(f)==digest and f.name not in hashes
        hashes[f.name]=digest
    assert set(hashes)=={f.name for f in args.run.iterdir() if f.is_file()}
    end=saved(args.run/'final.pt')
    start=parent['actor_updates']
    total=end['actor_updates']
    assert 0<total-start<=args.updates and 0<end['elapsed_s']<=wall
    assert total-start==args.updates or wall>=args.seconds-35
    steps=sorted({step for step in range(start+1,total+1) if step%500==0 or step-start in (50,125,250) or step==10950})
    files=[f'course_{n}.pt' for n in steps]+['final.pt']
    assert {name for name in hashes if name.endswith('.pt')}==set(files)
    diff={}
    for name in files:
        c=saved(args.run/name)
        index=c['actor_updates']
        assert c['contract']==DIRECT_CONTRACT and c['parent_sha256']==pre['resume_sha256']
        assert c['input_sha256']==pre['source'] and c['assets']==pre['assets']
        assert c['parent_updates']==pre['parent_updates'] and c['new_actor_updates']==index-start
        assert name=='final.pt' or name==f'course_{index}.pt'
        assert c['actor_updates']==c['critic_updates'] and start<index<=total
        assert c['args']['updates']==args.updates and c['args']['seconds']<=args.seconds
        assert c['world_updates']==parent['world_updates']+4*c['args']['warmup']+2*(index-start)
        assert c['transitions']==pre['envs']*(64+c['args']['warmup']+index-start)
        assert c['rewards']==parent['rewards'] and c['world']['causal'].eq(1.).all()
        assert json.loads(json.dumps(c['plant']))==pre['installed']
        assert c['plant']['noise_scales']==NOISE and c['plant']['tau_range_ms']==TAU
        assert all(torch.equal(x,parent['actor'][k]) for k,x in c['actor'].items() if k.startswith('net.'))
        diff[name]=max(float((x-parent['actor'][k]).abs().max()) for k,x in c['actor'].items() if k.startswith('delta.'))
        assert diff[name]>0.
        for key in ('actor','critic','world'):
            assert all(torch.isfinite(t).all() for t in c[key].values())
            opt=c['optimizers'][key]
            assert set(opt['state'])==set(opt['param_groups'][0]['params']) and opt['state']
            for state in opt['state'].values():
                assert int(state['step'])==c[key+'_updates']
                assert all(torch.isfinite(x).all() for x in state.values())
    ev=EventAccumulator(str(args.run),size_guidance={'scalars':0}).Reload()
    curves={}
    for key in ('world','test','loss','value','actor_grad','critic_grad','done','contact'):
        points=ev.Scalars('course/'+key)
        assert [v.step for v in points]==[i for i in range(start+1,total+1) if i%50==0]
        assert torch.isfinite(torch.tensor([v.value for v in points])).all()
        curves[key]=dict(n=len(points),first=points[0].value,last=points[-1].value)
    return dict(verified=True,parent_step=start,step=total,additional=total-start,wall_s=wall,
                world_updates=end['world_updates'],transitions=end['transitions'],gpu=pre['gpu'],
                source=pre['source'],parent_sha256=pre['resume_sha256'],hashes=hashes,curves=curves,delta=diff)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['run','experiment','parent']:
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--updates',type=int,required=True)
    p.add_argument('--seconds',type=int,required=True)
    args=p.parse_args()
    if not __debug__:
        p.error('Run with assertions enabled')
    result=audit(args)
    with (args.experiment/'audit.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print({k:v for k,v in result.items() if k not in ('hashes','curves','delta')})
