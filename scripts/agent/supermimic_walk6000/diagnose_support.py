"""同初态复测轮载与机身接触，默认沿用原 512 例。仅测冻结模型，不作为正式验收。"""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.model import MODEL_XML
from ct_mjlab.supermimic_walk6000.stage2 import Adapter, Collector, evaluation_actor
from scripts.agent.supermimic_walk6000.eval_clean import initial, rollout, score
from scripts.agent.supermimic_walk6000.eval_world import snapshot


def summarize(trace, loads, extra, complete, passed, balanced):
    data = trace.numpy()
    command = data[0, :, 8:11]
    moving = (command[:, :2] != 0).any(1)
    groups = {}
    for name, mask in (('moving', moving), ('stationary', ~moving),
                       ('walking', abs(command[:, 0]) >= .2)):
        ids = mask & complete.numpy()
        group = groups[name] = dict(count=int(mask.sum()), completed=int(ids.sum()),
                                    passed=int(passed.numpy()[mask].sum()),
                                    final_balanced=int(balanced[mask].sum()),
                                    passed_and_balanced=int((balanced & passed.numpy() & mask).sum()))
        if not ids.any():
            continue
        rows, forces = data[200:, ids], loads[2000:, ids]
        left, right, base, weight = forces.transpose(2, 0, 1)
        wheel_ratio = (left + right) / weight
        # 按每个样本先算 5 秒平均承重，再统计样本分布。
        both = (left >= np.maximum(.1 * weight, 5)) & (right >= np.maximum(.1 * weight, 5))
        group.update(
            mean_weight_N=float(weight.mean()),
            mean_wheel_N=forces[:, :, :2].mean((0, 1), dtype=np.float64).tolist(),
            mean_wheel_fraction=float(wheel_ratio.mean()),
            wheel_fraction_p05_p50_p95=np.percentile(wheel_ratio.mean(0), [5, 50, 95]).tolist(),
            both_wheels_loaded_fraction=float(both.mean()),
            wheel_fraction_below_10pct=int((wheel_ratio.mean(0) < .1).sum()),
            base_above_1N_fraction=float((base > 1.).mean()),
            base_above_1N_whole_window=int((base > 1.).all(0).sum()),
            mean_base_contact_N=float(base.mean()),
            median_height_m=float(np.median(rows[:, :, 7])),
            median_target_height_m=float(np.median(command[ids, 2])),
            mean_abs_vx=float(abs(rows[:, :, 3]).mean()),
            mean_abs_yaw=float(abs(rows[:, :, 4]).mean()),
            median_wheel_action=np.median(rows[:, :, [13, 16]], (0, 1)).tolist(),
            wheel_target_clipped_fraction=(abs(rows[:, :, [13, 16]]) > 15.).mean((0, 1)).tolist(),
            mean_abs_wheel_speed_rad_s=abs(extra[200:, ids, :2]).mean((0, 1)).tolist(),
            mean_abs_wheel_torque_Nm=abs(extra[200:, ids, 2:4]).mean((0, 1)).tolist(),
            mean_nonwheel_vertical_N=extra[200:, ids, 4:].mean((0, 1), dtype=np.float64).tolist())
    return groups


def record(env, policy, start, path, low, output):
    output.mkdir()
    scene = env.env.scene
    nonwheel = scene['undesired_contact']
    wheel_ids = env.action._motor_v_adr[[2, 5]]
    original = env.step
    loads, extra, poses, tail = [], [], [], []

    def measure(action, **kwargs):
        result = original(action, **kwargs)
        assert len(env.action.substep_rows) == 10
        # 复用逐毫秒采集器，末秒另存横滚和俯仰的角速度、角度。
        samples = torch.stack(env.action.substep_rows)
        loads.append(samples[:, :, 14:18].contiguous())
        if len(loads) > 600:
            tail.append(samples[:, :, [9, 10, 12, 13]])
        data = env.env.sim.data
        extra.append(torch.cat((data.qvel[:, wheel_ids], env.action.wheel_motor.last_shaft_torque,
                                -nonwheel.data.force[:, :, 2]), -1))
        pose = data.qpos.clone()
        pose[:, :3] -= scene.env_origins
        poses.append(pose)
        return result

    with patch.object(env, 'step', measure):
        trace = rollout(env, policy, start)
    result, complete, passed = score(trace)
    loads, tail = (torch.cat(part).cpu().numpy() for part in (loads, tail))
    extra, poses = (torch.stack(part).cpu().numpy() for part in (extra, poses))
    assert all(np.isfinite(x).all() for x in (loads, tail, extra, poses))
    assert not env.env.sim.wp_data.overflow.numpy().any()
    # 双轮平衡 v3.1。必须在最后一秒的每个物理步满足全部条件。
    left, right, base, weight = loads[-1000:].transpose(2, 0, 1)
    balanced = complete.numpy() & ((np.minimum(left, right) >= np.maximum(.1 * weight, 5))
        & (left + right >= .8 * weight) & (left + right <= 1.2 * weight) & (base <= 1.)
        & (abs(tail[:, :, 2:]).max(-1) <= 35.) & (np.linalg.norm(tail[:, :, :2], axis=2) <= .5)).all(0)
    group = summarize(trace, loads, extra, complete, passed, balanced)
    np.savez_compressed(output / 'trace.npz', trace=trace.numpy(), loads=loads, extra=extra, tail=tail,
                        qpos=poses, passed=passed.numpy(), complete=complete.numpy(), balanced=balanced,
                        **{key: value.cpu().numpy() for key, value in start.items() if key != 'qpos'},
                        initial_qpos=start['qpos'].cpu().numpy())
    report = dict(checkpoint=path.name, seed=env.env.cfg.seed, num_envs=env.num_envs, clean_low_cmd=low,
                  device=torch.cuda.get_device_name(), validation_backend='mujoco_warp_gpu',
                  optimizer_updates=0, protocol='fixed reset commands, 2s + 5s, no autoreset, diagnostic',
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (path, MODEL_XML, Path(__file__), output / 'trace.npz')},
                  loads_1ms='left_N right_N base_norm_N weight_N',
                  extra_10ms=['left_rad_s', 'right_rad_s', 'left_Nm', 'right_Nm'] + nonwheel.primary_names,
                  result=result, support=group)
    (output / 'support.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(path.name, group['moving'], flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path, nargs='+')
    parser.add_argument('--walk6000', type=Path)
    parser.add_argument('--seed', type=int, default=173)
    parser.add_argument('--num-envs', type=int, default=512)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    low = torch.load(args.checkpoint[0], map_location='cpu', weights_only=True)['args'].get('clean_low_cmd', False)
    env = Adapter(None, args.num_envs, args.seed, 'cuda:0', 'clean', **({'low_cmd': True} if low else {}))
    try:
        assert env.dt == .01 and env.env.physics_dt == .001
        assert env.action.cfg.max_wheel_velocity / env.action.cfg.wheel_velocity_scale == 15.
        env.action.record_substeps = True
        start, restore = initial(env), snapshot(env)
        for path in args.checkpoint:
            saved = torch.load(path, map_location='cpu', weights_only=True)
            assert saved['args']['clean_baseline'] and saved['args'].get('clean_low_cmd', False) == low
            assert list(env.layout.items()) == list(saved['layout'].items())
            restore()
            record(env, evaluation_actor(path, 'cuda:0'), start, path, low, args.output / path.stem)
        if args.walk6000:
            restore()
            record(env, Collector(args.walk6000, 'cuda:0'), start, args.walk6000, low, args.output / 'walk6000')
    finally:
        env.close()


if __name__ == '__main__':
    main()
