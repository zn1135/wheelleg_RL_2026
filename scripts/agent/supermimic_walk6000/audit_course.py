"""Read-only G4 provenance, optimizer, budget, and inference checks for the all-terrain run."""
import argparse
import json
from pathlib import Path
import re

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ct_mjlab.supermimic_walk6000.terrain_train import INITIAL, HORIZON, sha, CourseLearner
from ct_mjlab.supermimic_walk6000.terrain_policy import CONTRACT, PARKING_CONTRACT
from ct_mjlab.playback.plant import verified_assets


def saved(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--selected',type=Path,required=True)
    args=p.parse_args()
    root,run=args.experiment,args.run
    if not __debug__ or (root/'audit.json').exists():
        p.error('Assertions and a fresh output are required')
    torch.set_num_threads(1)
    g4=root/'g4'
    receipt=g4/'check03'
    pre=json.loads((receipt/'pre.json').read_text())
    assert pre['passed'] and pre['adam_updates']==0 and pre['graph_repeat'] and pre['masked']>0
    assert pre['transitions']==294912 and pre['initial']==sha(args.initial)==INITIAL
    assert pre['horizon']==HORIZON==16 and pre['batch']==1024 and pre['envs']==4096
    assert 'Blackwell' in pre['gpu'] and pre['assets']==verified_assets('supermimic_walk6000')
    assert sha(receipt/'source.sha256')==pre['source']==sha(root/'verified-source/source.sha256')
    for line in (receipt/'source.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert sha(root/'verified-source'/name)==digest
    assert (receipt/'check03.exit').read_text().strip()=='0'
    assert (g4/'train.exit').read_text().strip()=='0'
    log=(g4/'train.log').read_text()
    assert 'PREFLIGHT_VERIFIED' in log and 'COURSE_TRAIN_EXIT_OK' in log
    assert len(re.findall('TRAINING_COMPLETE',log))==1 and 'Traceback' not in log
    hashes={}
    for line in (g4/'output.sha256').read_text().splitlines():
        expected,filename=line.split('  ',1)
        path=Path(filename)
        assert path.parent==run and sha(path)==expected and path.name not in hashes
        hashes[path.name]=expected
    assert set(hashes)=={f.name for f in run.iterdir() if f.is_file()}
    end=saved(run/'final.pt')
    count=end['actor_updates']
    wall=float((g4/'train.end').read_text())-float((receipt/'train.start').read_text())
    assert 0<count<=15950 and 0<end['elapsed_s']<=wall<=14400
    assert count==15950 or wall>14370
    assert ('PHASE_2' in log)==(count>10950)
    torch.manual_seed(end['args']['seed'])
    reference=CourseLearner(args.initial,'cpu')
    initial=reference.actor.state_dict()
    change={}
    checks=sorted([x for x in hashes if x.startswith('course_')],key=lambda s:int(s[7:-3]))
    expected_steps=sorted({t for t in (50,125,250,10950,*range(500,15951,500)) if t<=count})
    assert checks==[f'course_{n}.pt' for n in expected_steps]
    for filename in checks+['final.pt']:
        data=saved(run/filename)
        i=data['actor_updates']
        assert i==data['critic_updates'] and 1<=i<=count
        if filename!='final.pt':
            assert i==int(filename[7:-3])
        assert data['contract']==CONTRACT and data['initialization_sha256']==INITIAL
        assert data['input_sha256']==pre['source'] and data['plant']==pre['installed']
        assert data['assets']==pre['assets'] and data['rewards']==reference.rewards
        assert data['horizon']==16 and data['world_window']==6
        assert data['args']['updates']==15950 and data['args']['seconds']==14400
        assert data['world_updates']==650*4+2*i
        assert data['transitions']==(64+650+i)*4096
        assert all(torch.equal(x,initial[k]) for k,x in data['actor'].items() if k.startswith('net.'))
        diff=max(float((x-initial[k]).abs().max()) for k,x in data['actor'].items() if k.startswith('delta.2.'))
        assert diff>0.
        change[filename]=diff
        for key in ('world','actor','critic'):
            assert all(torch.isfinite(x).all() for x in data[key].values())
            opt=data['optimizers'][key]
            assert set(opt['state'])==set(opt['param_groups'][0]['params']) and opt['state']
            for state in opt['state'].values():
                assert int(state['step'])==data[key+'_updates']
                assert torch.isfinite(state['exp_avg']).all() and torch.isfinite(state['exp_avg_sq']).all()
    selected=saved(args.selected)
    assert selected['contract']==PARKING_CONTRACT and selected['inference_only']
    origin=f"course_{selected['actor_updates']}.pt"
    assert hashes[origin]==selected['source_sha256']
    base=saved(run/origin)['actor']
    assert base.keys()==selected['actor'].keys() and all(torch.equal(base[k],v) for k,v in selected['actor'].items())
    events=EventAccumulator(str(run),size_guidance={'scalars':0}).Reload()
    curves={}
    for tag in ('course/world','course/test','course/actor_grad','course/critic_grad','course/value','course/done','course/contact'):
        points=events.Scalars(tag)
        assert [x.step for x in points]==[1,*range(50,count+1,50)]
        values=torch.tensor([x.value for x in points])
        assert torch.isfinite(values).all()
        curves[tag]=dict(n=len(points),start=points[0].value,last=points[-1].value,maximum=float(values.max()))
    result=dict(verified=True,source_sha256=pre['source'],preflight_sha256=sha(receipt/'pre.json'),
              start_utc_epoch=float((receipt/'train.start').read_text()),end_utc_epoch=float((g4/'train.end').read_text()),
              wall_s=wall,elapsed_s=end['elapsed_s'],device=pre['gpu'],actor=count,critic=end['critic_updates'],
              world=end['world_updates'],transitions=end['transitions'],policy_trainable=sum(p.numel() for p in reference.act_params),
              frozen_balance_parameters=sum(p.numel() for p in reference.actor.net.parameters()),
              selected=origin,selected_output_sha256=sha(args.selected),initial_weights_sha256=INITIAL,
              output_layer_max_change=change,output_hashes=hashes,curves=curves)
    with (root/'audit.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print({k:v for k,v in result.items() if k not in ('curves','output_hashes','output_layer_max_change')})


if __name__=='__main__':
    main()
