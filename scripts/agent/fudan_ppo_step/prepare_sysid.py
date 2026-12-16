"""Explicit Step-to-Step migration. Inherit the network, both optimizers, counters and RNG exactly."""
import argparse
import json
from pathlib import Path

import torch

from ct_mjlab.envs.chuanliantui.fudan_ppo_step.config import (
    FudanStepCfg, SYSID_FIXED, SYSID_RECIPES, TASK, WALK4400_SHA, recipe_record,
)
from ct_mjlab.envs.chuanliantui.fudan_ppo_step.runner import validate_source
from .remote_training import same_state, sha, write


def migrate(source, target, output):
    old = torch.load(source,map_location='cpu',weights_only=False)
    before = old['training_recipe']
    version = before['step']['version']
    assert version in SYSID_RECIPES and target!=version and old['task']==TASK
    assert before==recipe_record(FudanStepCfg(version))
    assert old['transfer']['sha256']==WALK4400_SHA and before['step']['flat_teacher_sha256']==WALK4400_SHA
    assert not old['partial_update'] and old['num_envs']==4096
    i = old['iterations']
    assert i>0 and old['transitions']==4096*48*i and old['primary_updates']==old['encoder_updates']==20*i
    assert all(t.isfinite().all() for t in old['model_state_dict'].values())
    for name in ('optimizer_state_dict','encoder_optimizer_state_dict'):
        assert {int(s['step']) for s in old[name]['state'].values()}=={20*i}
    cfg = FudanStepCfg(target)
    validate_source(old,cfg)
    after = recipe_record(cfg)
    assert after['step']['terrain_weights']==before['step']['terrain_weights']
    levels = old['terrain_levels'].clone()
    types = old['terrain_types']
    assert (types==0).sum()==1229 and (types==1).sum()==2867
    if not cfg.step.curriculum:
        assert cfg.step.heights==(0.,.2)
        levels[types==0] = 0
        levels[types==1] = 1
    else:
        assert cfg.step.heights==tuple(before['step']['heights'])
    migration = dict(source=str(source),source_sha256=sha(source),before_recipe=before,after_recipe=after,
        physical_episodes_reinitialized=True,learning_state_reset=False,previous_migration=old.get('recipe_migration'),
        before_speed_limit=old['speed_limit'],after_speed_limit=cfg.commands.velocity_max,
        before_levels=torch.bincount(old['terrain_levels']).tolist(),after_levels=torch.bincount(levels).tolist())
    changed = dict(recipe_migration=migration,training_recipe=after,terrain_levels=levels,
                   speed_limit=cfg.commands.velocity_max)
    output.mkdir(parents=True,exist_ok=False)
    path = output/'resume.pt'
    torch.save(dict(old,**changed),path)
    new = torch.load(path,map_location='cpu',weights_only=False)
    assert same_state(new,dict(old,**changed))
    untouched = sorted(old.keys()-changed.keys())
    assert all(same_state(old[key],new[key]) for key in untouched)
    write(output/'migration.json',dict(migration,passed=True,derived_sha256=sha(path),iterations=i,
        optimizer_updates=0,unchanged_keys=untouched))
    print(json.dumps(dict(iterations=i,target=target,sha256=sha(path),levels=migration['after_levels'])))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--target',choices=SYSID_RECIPES,default=SYSID_FIXED)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    migrate(args.source,args.target,args.output)
