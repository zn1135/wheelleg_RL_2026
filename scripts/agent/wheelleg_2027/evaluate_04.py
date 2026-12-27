"""Record a frozen 04 walking policy on its own flat-ground GPU command matrix."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

TASK = "2027_wheelleg_04_walk"
PROTOCOL = "wheelleg-04-fixed-flat-v1"


def samples():
    # Same number of repeats per command. Braking follows the standard 7 + 8 s window.
    commands = [("zero", 0., 0.)]
    for sign in (1, -1):
        commands.extend(("forward" if sign > 0 else "backward", sign * v, 0.) for v in (.5, 1., 2.))
        commands.append(("spin", 0., float(sign)))
        commands.extend(("turn", sign * .5, yaw) for yaw in (-1., 1.))
        commands.append(("stop_forward" if sign > 0 else "stop_backward", sign * .5, 0.))
    items = []
    for category, vx, yaw in commands:
        for h in (.24, .26, .28):
            name = f"{category}_{vx:g}_{yaw:g}_{h:g}"
            segments = [dict(start=0., duration=7., command=[vx, yaw, h])]
            if category.startswith("stop_"):
                segments.append(dict(start=7., duration=8., command=[0., 0., h]))
            case = dict(id=name, category=category, segments=segments,
                        duration=sum(s["duration"] for s in segments))
            for seed in (50001, *range(51001, 51021)):
                items.append(dict(id=f"{name}__{seed}", seed=seed, randomized=seed != 50001, case=case))
    return sorted(items, key=lambda item: item["case"]["duration"])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_batch(policy, batch, output, seed):
    import numpy as np
    import torch
    from ct_mjlab.envs import task_registry
    from ct_mjlab.fudan_ppo_walk.measurement import arrays, configure_samples, gpu_row, update_evaluation_commands

    env, cfg = task_registry.make_env(TASK, num_envs=len(batch), device="cuda:0", seed=seed)
    try:
        assert env.task_name == TASK and env.env.sim.data.qpos.is_cuda
        dt = cfg.sim.dt
        steps = round(batch[0]["case"]["duration"] / env.dt)
        assert all(item["case"]["duration"] == batch[0]["case"]["duration"] for item in batch)
        obs, _ = configure_samples(env, batch, output / "fixtures", task_domain=True)
        env.action.record_substeps = True
        data = env.env.sim.data
        poses = [data.qpos.cpu().numpy().copy()]
        rows = [gpu_row(env.env).cpu().numpy()]
        done = [np.zeros(len(batch), dtype=bool)]
        commands = []
        with torch.inference_mode():
            for step in range(steps):
                # Update the command slots in both the current observation and its history.
                if step == 0 or step == round(7. / env.dt):
                    targets = [s["case"]["segments"][int(step > 0)]["command"] for s in batch]
                    update_evaluation_commands(env, targets, obs)
                commands.append(env.commands.clone())
                action, _ = policy.act_inference(obs, env.history)
                obs, _, _, ended, _, _ = env.step(action, auto_reset=False, resample=False)
                assert len(env.action.substep_rows) == cfg.control.decimation
                rows.extend(torch.stack(env.action.substep_rows).cpu().numpy())
                poses.append(data.qpos.cpu().numpy().copy())
                done.extend([ended.cpu().numpy().copy()] * cfg.control.decimation)
                if step % 100 == 0:
                    print(f"batch seed {seed}, step {step}/{steps}", flush=True)
        rows, poses, done = np.asarray(rows), np.asarray(poses), np.asarray(done)
        poses[:, :, :3] -= env.env.scene.env_origins.cpu().numpy()
        commands = torch.stack(commands).cpu().numpy()
        for i, item in enumerate(batch):
            for segment in item["case"]["segments"]:
                lo = round(segment["start"] / env.dt)
                hi = lo + round(segment["duration"] / env.dt)
                assert np.allclose(commands[lo:hi, i], segment["command"], atol=1e-6, rtol=0)
            trace = arrays(rows[:, i], poses[:, i], terminated=done[:, i], physics_dt=dt, policy_dt=env.dt)
            np.savez_compressed(output / "traces" / (item["id"] + ".npz"), **trace, commands=commands[:, i])
    finally:
        env.close()


def main():
    import torch
    from ct_mjlab.envs import task_registry
    from ct_mjlab.fudan_ppo_walk import measurement
    from ct_mjlab.fudan_ppo_walk.contract import make_network
    from ct_mjlab.validation import require_gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic", action="store_true", help="Two seeded cases for recorder checks only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = "cuda:0"
    runner = importlib.import_module("ct_mjlab.envs.2027_wheelleg.runner")
    cfg, ppo = task_registry.get_cfgs(TASK)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (saved["task"] != TASK or saved["contract"] != runner.CONTRACTS[TASK]
            or saved["robot"] != runner.robot_record(TASK)):
        raise ValueError("Checkpoint does not match this fixed 04 assembly")
    if not args.diagnostic and (saved["iterations"] <= 0 or saved["partial_update"]):
        raise ValueError("A completed trained checkpoint is required")
    policy = make_network(ppo).to(device).eval()
    policy.load_state_dict(saved["model_state_dict"], strict=True)
    items = samples()
    if args.diagnostic:
        items = [s for s in items if s["id"] in ("stop_forward_0.5_0_0.26__50001", "stop_backward_-0.5_0_0.26__51001")]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "traces").mkdir()
    protocol = dict(task=TASK, protocol=PROTOCOL, mode="diagnostic" if args.diagnostic else "formal_task_samples",
                    samples=items, policy_dt=cfg.sim.dt * cfg.control.decimation, physics_dt=cfg.sim.dt,
                    checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint),
                    iterations=saved["iterations"], robot=saved["robot"], recorder_sha256=digest(__file__),
                    measurement_sha256=digest(measurement.__file__), **require_gpu(device),
                    conditions="Flat floor, closed reset, seeded base velocities +/-0.5, training delays. "
                    "50001: nominal mass/gains, noise off. 51001-51020: task DR and observation noise.",
                    windows="2s response, 5s tracking. Brake at 7s, settle within 3s then observe 5s.")
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    for duration in (7., 15.):
        group = [s for s in items if s["case"]["duration"] == duration]
        for offset in range(0, len(group), 420):
            record_batch(policy, group[offset:offset+420], out, 50001 + offset + int(duration))
    assert len(list((out / "traces").glob("*.npz"))) == len(items)
    (out / "execution.json").write_text(json.dumps(dict(complete_traces=len(items), optimizer_updates=0,
                                                        **require_gpu(device)), indent=2) + "\n")


if __name__ == "__main__":
    main()
