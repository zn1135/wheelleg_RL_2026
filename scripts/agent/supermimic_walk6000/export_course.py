"""Save one inference policy with bounded zero-speed wheel feedback. No averaging or updates."""
import argparse
from pathlib import Path
import torch

from ct_mjlab.supermimic_walk6000.terrain_policy import CONTRACT, PARKING_CONTRACT, DIRECT_CONTRACT, load_policy
from ct_mjlab.supermimic_walk6000.terrain_train import sha, INITIAL


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    if saved['contract'] not in (CONTRACT,DIRECT_CONTRACT) or saved['initialization_sha256']!=INITIAL or saved['actor_updates']<1:
        raise ValueError('Expected a trained course checkpoint')
    data={k:saved[k] for k in ('actor','plant','assets','actor_updates','initialization_sha256','input_sha256')}
    contract=DIRECT_CONTRACT if saved['contract']==DIRECT_CONTRACT else PARKING_CONTRACT
    data.update(contract=contract,source_sha256=sha(args.checkpoint),inference_only=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as fp:
        torch.save(data,fp)
    actor=load_policy(args.output,'cpu')
    assert actor.low_brake and all(torch.equal(v,saved['actor'][k]) for k,v in actor.state_dict().items())
    print('inference_only',args.output,sha(args.output),'source',data['source_sha256'])


if __name__=='__main__':
    main()
