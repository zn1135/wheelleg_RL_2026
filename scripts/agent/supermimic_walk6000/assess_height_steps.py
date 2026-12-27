"""独立种子配对诊断：静止后直接给正负速度，行驶中换高度，再停车。保留失败原始分母。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ct_mjlab.fudan_ppo_walk.measurement import update_evaluation_commands
from ct_mjlab.supermimic_walk6000.stage2 import Adapter, evaluation_actor
from ct_mjlab.validation import require_gpu
from scripts.agent.supermimic_walk6000.eval_clean import initial
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def plan(device):
    # 每档 128 例，正反方向各半，起步时没有外部速度斜坡。
    ids = torch.arange(512, device=device)
    heights = torch.tensor([.186, .22, .26, .30], device=device)
    commands = torch.zeros(1150, len(ids), 3, device=device)
    commands[:450, :, 2] = heights[ids % 4]
    commands[450:, :, 2] = heights[3-(ids % 4)]
    commands[200:750, :, 0] = torch.where(ids % 8 < 4, .5, -.5)
    return commands


def summarize(values, commands):
    assert np.isfinite(values).all()
    done = values[:, :, 0].astype(bool)
    complete = ~done.any(0)
    alive = values[:, :, 1].astype(bool)
    assert alive[0].all() and np.array_equal(alive[1:], done[:-1].cumsum(0)==0)
    ground = (values[:, :, 2] > .5) & alive
    error = abs(values[:, :, 3] - commands[:, :, 2])
    heights = np.concatenate((error[200:450], error[650:]))
    height_ok = (heights <= .03).all(0) & complete
    parking_ok = (values[950:, :, 5].max(0) <= .05) & complete
    def group(mask):
        valid = complete & mask
        r = dict(n=int(mask.sum()), completed=int(valid.sum()), start_ground=int((ground[200:450].any(0) & mask).sum()),
                 ground=int((ground.any(0) & mask).sum()), height_ok=int((height_ok & mask).sum()),
                 parking_ok=int((parking_ok & mask).sum()))
        if valid.any():
            r.update(first_mm=1000.*float(values[350:450, valid, 3].mean()),
                     second_mm=1000.*float(values[-100:, valid, 3].mean()),
                     height_mae_mm=1000.*float(heights[:, valid].mean()),
                     height_peak_mm=1000.*float(heights[:, valid].max()),
                     speed_mae=float(abs(values[350:450,valid,4]-commands[350:450,valid,0]).mean()),
                     parking_peak=float(values[950:, valid, 5].max()),
                     start_pitch_deg=float(abs(values[200:450, valid, 6]).max()))
        return r
    out = group(np.ones(512, bool))
    out['failed_ids'] = np.where(~complete)[0].tolist()
    out['groups'] = {str(i): group(np.arange(512)%4 == i) for i in range(4)}
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--trained', type=Path, help='Also replay the unmodified training checkpoint')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(917)
    env = Adapter(None, 512, 917, 'cuda:0', 'clean', low_cmd=True)
    try:
        assert env.dt == .01 and env.env.physics_dt == .001
        commands = plan(env.device)
        env.action.record_substeps = True
        update_evaluation_commands(env, commands[0], env.obs)
        env.frames.view(512, 5, 25)[:, :, 6:9] = env.obs[:, None, 6:9]
        start, restore = initial(env), snapshot(env)
        report = dict(**require_gpu(env.device), seed=917, updates=0, dt_s=.01, times_s=[0,2,4.5,7.5,11.5],
                      protocol='stationary, abrupt +/-0.5 m/s, height change, stop, end',
                      columns='done alive grounded height forward speed_peak_10ms pitch_deg internal_vx trim')
        arrays = dict(commands=commands.cpu().numpy(), **{'initial_'+k:v.cpu().numpy() for k,v in start.items()})
        report['load_columns'] = 'wheel load / weight at 1 ms, first eight poses at 10 ms including reset'
        for name, path in [('baseline', args.baseline), ('trained', args.trained), ('candidate', args.checkpoint)]:
            if path is None:
                continue
            actor = evaluation_actor(path, env.device)
            assert actor.bounded
            restore()
            env.enable_support(actor.control is not None)
            assert all(torch.equal(start[k],v) for k,v in initial(env).items())
            alive = torch.ones(512, dtype=torch.bool, device=env.device)
            obs, history = env.obs, env.history
            records, loads, unloaded = [], [], []
            # 八个固定编号覆盖四档高度和两个起步方向，保留首次失败帧供回放。
            poses = [env.env.sim.data.qpos[:8].clone()]
            for cmd in commands:
                obs = update_evaluation_commands(env, cmd, obs)
                u = actor.act(obs, history).masked_fill(~alive[:, None], 0.)
                obs, _, _, done, _, history = env.step(u, auto_reset=False, resample=False)
                assert torch.equal(env.commands, cmd) and torch.equal(u, env.action.raw_action)
                substeps = torch.stack(env.action.substep_rows)
                speed = substeps[:, :, 6:8].norm(dim=2).amax(0)
                loads.append(substeps[:, :, 14:16].sum(2) / substeps[:, :, 17])
                unloaded.append(alive & env.unloaded & ~env.grounded)
                poses.append(env.env.sim.data.qpos[:8].clone())
                pitch = env.gravity[:, 0].clamp(-1.,1.).asin().rad2deg()
                ref = cmd[:,0] if actor.control is None else actor.control.state[:,4]/2.
                trim = torch.zeros_like(ref) if actor.control is None else actor.control.state[:,5]
                records.append(torch.stack((done,alive,env.grounded,env.height,env.linear[:,0],speed,pitch,ref,trim),1))
                alive = alive & ~done
            assert not env.env.sim.wp_data.overflow.numpy().any()
            arrays[name] = torch.stack(records).cpu().numpy()
            arrays[name+'_load'] = torch.cat(loads).cpu().numpy()
            arrays[name+'_unloaded'] = torch.stack(unloaded).cpu().numpy()
            qpos = torch.stack(poses)
            qpos[:, :, :3] -= env.env.scene.env_origins[:8]
            arrays[name+'_qpos'] = qpos.cpu().numpy()
            report[name] = summarize(arrays[name],arrays['commands'])
            report[name]['sustained_unload'] = int(arrays[name+'_unloaded'].any(0).sum())
            assert np.isfinite(arrays[name+'_load']).all() and np.isfinite(arrays[name+'_qpos']).all()
            report[name]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            print(name, {k:v for k,v in report[name].items() if k not in ('groups','failed_ids')}, flush=True)
        np.savez_compressed(args.output/'steps.npz', **arrays)
        report['recording_sha256'] = hashlib.sha256((args.output/'steps.npz').read_bytes()).hexdigest()
        (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    finally:
        env.close()


if __name__ == '__main__':
    main()
