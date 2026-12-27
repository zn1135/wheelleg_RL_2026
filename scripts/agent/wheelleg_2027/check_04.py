"""Check the independent 04 assembly and run 20 GPU environments without training."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

robot = importlib.import_module("ct_mjlab.envs.2027_wheelleg.model_04")
baseline = importlib.import_module("ct_mjlab.envs.2027_wheelleg.model")
reset = importlib.import_module("ct_mjlab.envs.2027_wheelleg.reset_geometry")


def check_assembly():
    model, old = robot.load_model(), baseline.load_model()
    assert model.nbody == old.nbody + 2
    assert (model.nq, model.nv, model.nu, model.neq) == (old.nq, old.nv, 8, 6)
    for name, parent in (("yaw", "base_link"), ("yaw-p", "yaw")):
        body = model.body(name)
        assert body.jntnum[0] == 0 and body.parentid[0] == model.body(parent).id
    for field in ("jnt_axis", "jnt_range", "jnt_bodyid", "dof_armature", "dof_damping",
                  "eq_data", "eq_obj1id", "eq_obj2id", "actuator_gear", "actuator_ctrlrange",
                  "actuator_forcerange", "actuator_trnid", "site_pos", "site_quat"):
        np.testing.assert_array_equal(getattr(model, field), getattr(old, field))
    for i in range(2, old.nbody):
        assert model.body(i).name == old.body(i).name
        for field in ("pos", "quat", "mass", "ipos", "iquat", "inertia"):
            np.testing.assert_array_equal(getattr(model.body(i), field), getattr(old.body(i), field))
    for mesh in (baseline.MODEL_XML.parents[1] / "meshes").glob("*.STL"):
        if mesh.stem != "base_link":
            assert mesh.read_bytes() == (robot.MODEL_XML.parents[1] / "meshes" / mesh.name).read_bytes()

    pose = reset.nominal_reset_pose()
    data = mujoco.MjData(model)
    data.qpos[2] = pose["height"]
    for name, value in pose["joint_positions"].items():
        data.joint(name).qpos[0] = value
    mujoco.mj_forward(model, data)
    gap = baseline.closed_chain_residual(model, data)
    clearance = min(reset.mesh_vertices(model, data, i)[:, 2].min()
                    for i in range(model.ngeom) if model.geom_contype[i] and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH)
    assert gap < 1e-6 and clearance >= 0.
    return dict(model_sha256=hashlib.sha256(robot.MODEL_XML.read_bytes()).hexdigest(),
                body_mass_kg=float(model.body_mass.sum()), fixed_gimbal_kg=sum(
                    float(model.body(n).mass[0]) for n in ("yaw", "yaw-p")),
                reset_gap_m=gap, clearance_m=float(clearance),
                reset_com_world_m=data.subtree_com[0].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    report = check_assembly()
    env = robot.Wheelleg04Env(num_envs=20)
    try:
        model = env.env.sim.mj_model
        assert env.wheel_physics_profile["model_sha256"] == report["model_sha256"]
        assert abs(model.body_mass.sum() - report["body_mass_kg"]) < 1e-8
        obs, critic, history = env.reset()
        assert (obs.shape, critic.shape, history.shape) == ((20, 25), (20, 141), (20, 125))
        ids = [model.actuator(f"robot/{s}_gas_spring_motor").id for s in ("left", "right")]
        data = env.env.sim.data
        actions = torch.zeros(20, 6, device=env.device)
        forces = []
        completed = 0
        for _ in range(200):
            obs, critic, reward, done, _, history = env.step(actions)
            for value in (obs, critic, reward, history, data.qpos, data.qvel):
                assert value.is_cuda and torch.isfinite(value).all()
            forces.append(data.ctrl[:, ids].clone())
            completed += int(done.sum())
        force = torch.stack(forces)
        assert (force > 0).all() and (force < 2000).all()
        report.update(passed=True, num_envs=20, physics_steps=200 * env.cfg.control.decimation,
                      policy_steps=200, optimizer_updates=0, episode_completions=completed,
                      spring_slider_force_range_N=[float(force.min()), float(force.max())])
    finally:
        env.close()
    result = json.dumps(report, indent=2)
    (args.output / "report.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
