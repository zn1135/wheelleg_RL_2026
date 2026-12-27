import argparse
import hashlib
import json
from pathlib import Path

import torch

from ct_mjlab.supermimic_walk6000.stage2 import (
    Adapter, Collector, CONTRACT, DEFAULT, SHA, WORLD_SHA, evaluation_actor)
from scripts.agent.motion.assess import phase_verdict
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def initial(env):
    data = env.env.sim.data
    return dict(qpos=data.qpos.clone(), qvel=data.qvel.clone(), params=env.params(),
                obs=env.obs.clone(), frames=env.frames.clone(), commands=env.commands.clone(),
                wrench=env.action.disturbances.episode_wrench.clone(),
                sensors=env.action.disturbances.sensors.clone(), actions=env.action.disturbances.actions.clone())


def rollout(env, policy, start):
    for key, value in initial(env).items():
        if not torch.equal(value, start[key]):
            raise RuntimeError(f'Initial mismatch: {key}')
    obs, frames = env.obs, env.frames
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    rows = []
    for _ in range(700):
        action = policy.act(obs, frames).masked_fill(~alive[:, None], 0.)
        obs, _, reward, done, _, frames = env.step(action, auto_reset=False, resample=False)
        pitch = env.gravity[:, 0].clamp(-1., 1.).asin().rad2deg()
        speed = env.env.sim.data.qvel[:, :2].norm(dim=1)
        rows.append(torch.cat((alive[:, None], done[:, None], reward[:, None], env.linear[:, :1],
                               env.angular[:, 2:3], speed[:, None], pitch[:, None], env.height[:, None],
                               env.commands, action), -1))
        alive = alive & ~done
    trace = torch.stack(rows)
    if not torch.isfinite(trace).all() or not (trace[:, :, 8:11] == start['commands']).all():
        raise RuntimeError('Invalid trace or changed command')
    return trace.cpu()


def score(trace):
    complete = ~trace[:, :, 1].bool().any(0)
    parking = (trace[0, :, 8:10] == 0).all(1)
    selected = torch.arange(len(trace)) >= 200
    passed = []
    for index, sample in enumerate(trace.transpose(0, 1).numpy()):
        verdict = phase_verdict(vx=sample[:, 3], yaw=sample[:, 4], horizontal_speed=sample[:, 5],
                                pitch_deg=sample[:, 6], vx_target=sample[0, 8], yaw_target=sample[0, 9],
                                selected=selected.numpy(), valid=sample[:, 0].astype(bool),
                                complete=complete[index].item(), parking=parking[index].item(),
                                command_vx=sample[:, 8], command_yaw=sample[:, 9])
        passed.append(verdict['passed'])
    passed = torch.tensor(passed)
    result = dict(completed=int(complete.sum()), passed=int(passed.sum()),
                  mean_return=float((trace[:, :, 2] * trace[:, :, 0]).sum(0).mean()),
                  mean_alive_s=float(trace[:, :, 0].sum(0).mean() * .01),
                  max_abs_action=float(trace[:, :, 11:].abs().max()))
    for key, mask in [('moving', ~parking), ('parking', parking)]:
        valid = mask & complete
        subset = trace[selected][:, valid]
        metrics = dict(count=int(mask.sum()), completed=int(valid.sum()), passed=int(passed[mask].sum()))
        if valid.any():
            metrics.update(vx_mae=float((subset[:, :, 3] - subset[:, :, 8]).abs().mean()),
                           yaw_mae=float((subset[:, :, 4] - subset[:, :, 9]).abs().mean()),
                           pitch_peak=float(subset[:, :, 6].abs().max()),
                           horizontal_peak=float(subset[:, :, 5].max()))
        result[key] = metrics
    return result, complete, passed


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(173)
    actor = evaluation_actor(args.checkpoint, 'cuda:0')
    collector = Collector(DEFAULT, 'cuda:0')
    env = Adapter(collector, 512, 173, 'cuda:0', 'full')
    report = dict(contract=CONTRACT, seed=173, mode='full_dr_only', num_envs=512,
                  protocol='fixed reset commands, response 2s, measure 5s, no autoreset, diagnostic',
                  actor_checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  collector_sha256=SHA, world_init=WORLD_SHA, updates=0,
                  columns='alive done reward vx yaw horizontal pitch_deg height cmd_vx cmd_yaw cmd_height action[6]')
    try:
        assert env.randomized and env.dt == .01
        start = initial(env)
        restore = snapshot(env)
        traces = {}
        masks = {}
        for name, policy in [('walk6000', collector), ('stage2', actor)]:
            restore()
            traces[name] = rollout(env, policy, start)
            report[name], complete, passed = score(traces[name])
            masks[name] = complete, passed
            print(name, report[name], flush=True)
        report['initial_equal'] = True
        for index, label in enumerate(('completion', 'motion')):
            old, new = masks['walk6000'][index], masks['stage2'][index]
            report[label] = dict(both=int((old & new).sum()), lost=int((old & ~new).sum()),
                                 gained=int((~old & new).sum()), neither=int((~old & ~new).sum()))
        torch.save(dict(initial={key: value.cpu() for key, value in start.items()}, **traces),
                   args.output / 'paired_traces.pt')
        with (args.output / 'eval_full_dr.json').open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    finally:
        env.close()


if __name__ == '__main__':
    main()
