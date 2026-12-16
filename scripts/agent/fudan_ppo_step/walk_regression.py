"""Run the existing frozen walking evaluator and bind its recording to the candidate PT."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import torch
from scripts.agent.fudan_ppo_walk.evaluate import gpu


def sysid_regression(args):
    """沿用 Walk 4400 的实车配对夹具，固定每批 168，保留原始轨迹供 accept 复算。"""
    import importlib.util
    from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import WALK4400, WALK4400_SHA
    from ct_mjlab.rsl_rl.runners.fudan_on_policy_runner import sha
    if args.diagnostic:
        raise ValueError('The SYSID comparison uses the complete 987-case cohort')
    assert sha(WALK4400)==WALK4400_SHA
    noise = torch.load(WALK4400,map_location='cpu',weights_only=False)['dr']['noise_scales']
    root = Path(__file__).resolve().parents[3]
    path = root/'artifacts/fudan_ppo_walk/20261209-walk-parking-fix-screen-01/screen.py'
    spec = importlib.util.spec_from_file_location('frozen_sysid',path)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    args.batch_size = frozen.BATCH
    with frozen.plant(noise) as (_,_,checks):
        gpu(args)
    protocol = args.output/'protocol.json'
    p = json.loads(protocol.read_text())
    cohort,_ = frozen.fixture_hash(args.output/'fixtures',p['samples'])
    assert cohort==frozen.COHORT and len(p['samples'])==987
    p.update(physical_plant=frozen.frozen.PLANT,noise_scales=noise,checkpoint_sha256=sha(args.checkpoint),
             optimizer_updates=0,fixture_sha256=cohort,plant_script_sha256=sha(path),batches=checks)
    protocol.write_text(json.dumps(p,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True);p.add_argument('--batch-size',type=int,default=20)
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--sysid4400',action='store_true')
    a=p.parse_args();a.selection=None;a.response_parameters=None;a.leg_load_profile='legacy';a.diagnostic_height=None
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest();torch.set_num_threads(1)
    with patch('torch.optim.Adam.step',side_effect=AssertionError('Regression cannot train')):
        if a.sysid4400:
            sysid_regression(a)
        else:
            gpu(a)
    if hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()!=digest:
        raise ValueError('Checkpoint changed during walking regression')
    (a.output/'step-policy-receipt.json').write_text(json.dumps(dict(
        checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=digest,optimizer_updates=0,
        evaluator='scripts.agent.fudan_ppo_walk.evaluate',diagnostic=a.diagnostic),indent=2)+'\n')


if __name__=='__main__':main()
