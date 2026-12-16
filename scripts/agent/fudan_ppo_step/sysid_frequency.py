"""Two frozen real-car observation windows, simultaneous current and history perturbations."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import WALK4400, WALK4400_SHA
from ct_mjlab.fudan_ppo_walk.policy import load_policy
from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
from scripts.agent.real2sim import diagnose_sysid3000_log as field


def measure(paths, output):
    assert sha(WALK4400)==WALK4400_SHA
    windows_path = field.OUT/'data-verified.json'
    source = field.OUT/'normalized.npz'
    windows = json.loads(windows_path.read_text())['windows'][:2]
    assert [w['id'] for w in windows]==['specified_5_to_7','measured_max_band']
    with np.load(source,allow_pickle=False) as arrays:
        data = {k:arrays[k] for k in ('model_us','origin','history','obs')}
    select = (field.FREQ>=9.) & (field.FREQ<=11.)
    hz = field.FREQ[select]
    baseline = None
    results = []
    for path in [Path(WALK4400),*paths]:
        policy,meta = load_policy(path)
        assert not meta['partial_update']
        gains,_ = field.policy_frf(policy.eval().requires_grad_(False),data,windows)
        gain = np.array([gains[w['id']]['action_gain'] for w in windows])[:,select]
        if baseline is None:
            baseline = gain
            np.testing.assert_allclose(gain[:,hz==10.,:][:,0],[[.1743,.1796],[.1392,.1715]],atol=.0001)
        db = 20*np.log10(gain/baseline)
        assert np.isfinite(db).all()
        i,j,k = np.unravel_index(np.argmax(db),db.shape)
        results.append(dict(checkpoint=str(path),sha256=sha(path),iteration=meta['iterations'],
            gain=gain.tolist(),delta_db=db.tolist(),max_db=float(db.max()),passed=bool(db.max()<2.),
            worst=dict(anchor=windows[i]['id'],frequency=float(hz[j]),hip=('front','rear')[k])))
        print(json.dumps({k:v for k,v in results[-1].items() if k not in ('delta_db','gain')}))
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:
        json.dump(dict(windows=windows,anchor_sha256=sha(source),window_sha256=sha(windows_path),
            evaluator_sha256=sha(field.__file__),frequency_hz=hz.tolist(),axes=['front','rear'],
            samples_per_window=24,phases=10,gyro_x_rad_s=.02,optimizer_updates=0,
            scope='FP32 open-loop gain, no simulation or closed-loop stability claim',models=results),f,indent=2)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,nargs='*',default=[])
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with patch('torch.optim.Adam.step',side_effect=AssertionError('No updates')):
        measure(args.checkpoint,args.output)
