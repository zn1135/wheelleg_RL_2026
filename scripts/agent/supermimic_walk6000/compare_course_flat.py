"""核对已辨识老车上原低速策略和单个全地形策略的正式 GPU 记录与逐例变化。"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def compare(path):
    plan=read(path/'plan.json')
    assert plan['seed']==43 and plan['seconds']==30 and abs(plan['plant']['mass_kg']-17.1)<1.e-4
    report=dict(height=plan['height'],plant=plan['plant'])
    fixed={}
    for k in ('baseline','candidate'):
        d=path/k
        info=read(d/'summary.json')
        score=read(path/(k+'-score')/'acceptance.json')
        assert info['validation_backend']=='mujoco_warp_gpu' and info['parameter_updates']==0
        assert info['physics_dt_s']==.001 and info['policy_dt_s']==.01
        assert info['assets']==plan['assets'] and info['plant']==plan['plant']
        assert plan['baseline' if k=='baseline' else 'checkpoint']==sha(info['checkpoint'])==info['checkpoint_sha256']
        assert info['trajectory_sha256']==sha(d/'trajectory.npz')
        assert score['backend_verified'] and score['total']==128 and not score['missing_capabilities']
        assert score['standard']=='wheelleg-unified-gpu-acceptance-v1'
        ids=sorted(int(sample['sample_id']) for sample in score['samples'] if sample['passed'])
        raw=info['summary']['per_environment']
        assert len(ids)==score['technical_passed']
        assert ids==[row['env'] for row in raw if row['survived'] and row['final_balanced'] and row['motion_standard_passed']]
        with np.load(d/'trajectory.npz') as f:
            keys=[s for s in f if s.startswith('fixed_') or s in ('commands','weight_N')]
            assert len(keys)==11
            for key in keys:
                item=f[key]
                assert np.array_equal(item,fixed.setdefault(key,item)),(k,key)
            assert np.allclose(f['commands'][:,:,2],plan['height'])
            v=f['values']
            assert v.shape==(30000,128,30) and np.isfinite(v).all()
            assert np.allclose(v[9::10,:,18:21],f['commands'])
            err=abs(v[2000:,:,2]-plan['height'])
            survival=np.array([s['survived'] for s in raw])
            h=survival & (err.max(0)<=.03)
            del v
        p=[q['phases']['parking'] for q in raw]
        c=[q['phases']['cruise'] for q in raw if 'cruise' in q['phases']]
        assert len(c)==96 and len(p)==128
        report[k]=dict(sha256=info['checkpoint_sha256'],survived=int(survival.sum()),
            technical=score['technical_thresholds_met'],passed=len(ids),passed_ids=ids,
            final_balance=sum(q['final_balanced'] for q in raw),
            parking=sum(x['motion_standard']['passed'] for x in p),
            cruise=sum(x['motion_standard']['passed'] for x in c),
            parking_peak=max(q['horizontal_speed_m_s']['max_abs'] for q in p if q['complete']),
            height_pass=int(h.sum()),height_mae_mm=1000*float(err[:,survival].mean()),
            height_peak_mm=1000*float(err[:,survival].max()),joint=sum(bool(h[j]) for j in ids))
    a,b=(set(report[k]['passed_ids']) for k in ('baseline','candidate'))
    report.update(fixed_inputs=sorted(fixed),lost=sorted(a-b),gained=sorted(b-a),
                  retained=sorted(a&b),rejected=bool(a-b))
    with (path/'comparison.json').open('x') as fp:
        json.dump(report,fp,indent=2,allow_nan=False)
    print(path,[(k,report[k]['passed'],report[k]['parking'],round(report[k]['parking_peak'],4)) for k in ('baseline','candidate')],len(a-b),'lost')


if __name__=='__main__':
    if not __debug__ or len(sys.argv)<2:
        raise ValueError('Provide one or more paired recording folders with assertions enabled')
    for name in sys.argv[1:]:
        compare(Path(name))
