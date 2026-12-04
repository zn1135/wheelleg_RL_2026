"""Check table interpolation, gravity bookkeeping and geometric virtual work."""
import argparse
import importlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous-checkpoint", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    robot = importlib.import_module("ct_mjlab.envs.2027_wheelleg.model")
    spring = importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
    model = robot.load_model()
    lookup = spring.GasSpringLookup(model, "cpu", prefix="")
    data = mujoco.MjData(model)
    for name, value in robot.standing_pose().items():
        data.qpos[model.joint(name).qposadr[0]] = value
    table = json.loads(spring.TABLE_PATH.read_text())
    for index, side in enumerate(("left", "right")):
        values = np.array(table["sides"][side]["rows"])
        query = torch.tensor(np.column_stack([values[:, 0]] * 2), dtype=torch.float32)
        np.testing.assert_allclose(lookup.radial_force(query)[:, index], values[:, 1], atol=5e-5)
        midpoint = (query[:-1] + query[1:]) / 2
        np.testing.assert_allclose(lookup.radial_force(midpoint)[:, index],
                                   (values[:-1, 1] + values[1:, 1]) / 2, atol=2e-4)
        outside = torch.tensor([[0., 0.], [1., 1.]])
        np.testing.assert_allclose(lookup.radial_force(outside)[:, index], values[[0, -1], 1], atol=5e-5)
        evidence = table["sides"][side]["evidence"]
        np.testing.assert_allclose(values[:, 1],
            [p["gravity_holding_radial_N"] - p["holding_radial_N"] for p in evidence], atol=1e-10)
    peak_work_error = 0.
    forces = []
    for magnitude in np.linspace(.033, .96, 101):
        knee = torch.tensor([[magnitude, -magnitude]], dtype=torch.float32)
        force = lookup.force(knee).numpy()[0]
        length, _, _ = lookup.geometry(knee)
        radial = lookup.radial_force(length).numpy()[0]
        for index, (side, prefix, sign) in enumerate((("left", "lf", 1), ("right", "rf", -1))):
            address = int(model.joint(prefix + "1").qposadr[0])
            samples = []
            for epsilon in (-1e-6, 1e-6):
                data.qpos[address] = sign * (magnitude + epsilon)
                mujoco.mj_kinematics(model, data)
                r = data.body(prefix + "wheel").xpos - data.body(prefix + "0").xpos
                d = data.site(side + "_gas_spring_lower").xpos - data.site(side + "_gas_spring_upper").xpos
                samples.append([np.linalg.norm(r[[0, 2]]), np.linalg.norm(d[[0, 2]])])
            derivatives = (np.array(samples[1]) - samples[0]) / 2e-6
            error = abs(force[index] * derivatives[1] - radial[index] * derivatives[0])
            peak_work_error = max(peak_work_error, float(error))
            np.testing.assert_allclose(float(length[0, index]), np.mean(samples, axis=0)[0], atol=1e-7)
        forces.append(force)
    forces = np.array(forces)
    assert np.isfinite(forces).all() and forces.min() > 0 and forces.max() < spring.FORCE_LIMIT_N
    assert peak_work_error < 1e-3, peak_work_error
    directional = spring.GasSpringLookup(model, "cpu", prefix="", with_extensions=True)
    for side, path in enumerate(spring.EXTENSION_TABLE_PATHS.values()):
        extension_nodes = np.array(json.loads(path.read_text())["rows"])
        query = torch.tensor(np.repeat(extension_nodes[:, :1], 2, axis=1), dtype=torch.float32)
        flag = torch.ones_like(query, dtype=torch.bool)
        measured_extension = directional.radial_force(query, flag).numpy()[:, side]
        np.testing.assert_allclose(measured_extension, extension_nodes[:, 1], atol=2e-5, rtol=0)
    q = torch.linspace(.033, .96, 101)
    knee = torch.stack((q, -q), dim=1)
    old_slider = lookup.force(knee)
    extension = torch.ones_like(knee, dtype=torch.bool)
    new_slider = directional.force(knee, extension)
    torch.testing.assert_close(old_slider, directional.force(knee, ~extension), rtol=0, atol=0)
    for extending_side in range(2):
        other = 1 - extending_side
        mixed = extension.clone()
        mixed[:, other] = False
        actual = directional.force(knee, mixed)
        torch.testing.assert_close(actual[:, other], old_slider[:, other], rtol=0, atol=0)
        torch.testing.assert_close(actual[:, extending_side], new_slider[:, extending_side], rtol=0, atol=0)
    assert (new_slider > 0.).all() and (new_slider < old_slider).all()
    previous_rejected = None
    if args.previous_checkpoint is not None:
        runner_module = importlib.import_module("ct_mjlab.envs.2027_wheelleg.runner")
        runner = runner_module.WheellegRunner.__new__(runner_module.WheellegRunner)
        try:
            runner.load(args.previous_checkpoint)
        except ValueError as error:
            assert "2027 resume requires" in str(error)
            previous_rejected = True
        else:
            raise AssertionError("A previous physical model was accepted")
    report = dict(passed=True, scope="static interpolation/gravity/virtual-work checks; GPU dynamics separate",
                  spring=spring.parameter_record(), points_per_side=20,
                  extension_springs=spring.extension_parameter_record(), extension_nodes_matched=True,
                  extension_below_retract_over_knee_range=True, independent_side_selection=True,
                  extension_slider_range_N_by_side=torch.stack((new_slider.amin(0), new_slider.amax(0)), dim=1).tolist(),
                  gravity_bookkeeping=True, endpoint_hold=True, midpoint_interpolation=True,
                  previous_physics_checkpoint_rejected=previous_rejected,
                  max_virtual_work_error_Nm=peak_work_error,
                  slider_force_range_N=[float(forces.min()), float(forces.max())])
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
