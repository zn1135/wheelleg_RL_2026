"""wheelleg_2027 / cad checks. Run with python -m scripts.agent wheelleg_2027 <action>."""
import argparse
import json
from pathlib import Path


def check_mass():
    """Audit CAD mass and inertias and account for added 2027 spring bodies.

This checks arithmetic and physical inertia conditions. Real total weight,
the CAD material assignments and copied spring masses need independent data.
"""
    from xml.etree import ElementTree as ET

    import mujoco
    import numpy as np

    parser = argparse.ArgumentParser(description=check_mass.__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--mjcf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = ET.parse(args.urdf).getroot()
    rows = {}
    invalid = []
    for link in root.findall("link"):
        inertial = link.find("inertial")
        mass = float(inertial.find("mass").get("value"))
        a = {name: float(value) for name, value in inertial.find("inertia").attrib.items()}
        matrix = np.array([[a["ixx"], a["ixy"], a["ixz"]],
                           [a["ixy"], a["iyy"], a["iyz"]],
                           [a["ixz"], a["iyz"], a["izz"]]])
        eigenvalues = np.linalg.eigvalsh(matrix)
        if mass <= 0 or eigenvalues[0] <= 0 or eigenvalues[2] > eigenvalues[:2].sum() + 1e-12:
            invalid.append(link.get("name"))
        rows[link.get("name")] = dict(
            mass_kg=mass,
            com_local_m=np.fromstring(inertial.find("origin").get("xyz"), sep=" ").tolist(),
            principal_inertia_kg_m2=eigenvalues.tolist(),
            principal_gyration_radius_m=np.sqrt(eigenvalues / mass).tolist(),
        )
    cad_mass = sum(row["mass_kg"] for row in rows.values())
    side_masses = [sum(value["mass_kg"] for name, value in rows.items() if name.startswith(prefix))
                   for prefix in ("lf", "rf")]
    model = mujoco.MjModel.from_xml_path(str(args.mjcf.resolve()))
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_kinematics(model, data)
    mass = model.body_mass.sum()
    com = (model.body_mass[:, None] * data.xipos).sum(axis=0) / mass
    additions = {model.body(i).name: float(value) for i, value in enumerate(model.body_mass)
                 if model.body(i).name not in rows and value > 0}
    assert abs(cad_mass + sum(additions.values()) - mass) < 1e-10
    report = dict(
        cad_mass_kg=cad_mass, mjcf_mass_kg=float(mass),
        base_mass_kg=rows["base_link"]["mass_kg"],
        base_mass_fraction=rows["base_link"]["mass_kg"] / cad_mass,
        left_right_cad_mass_kg=side_masses,
        added_bodies_kg=additions,
        mjcf_com_at_initial_pose_m=com.tolist(),
        links=rows, invalid_mass_or_inertia=invalid,
        pending=[
            f"Compare the complete physical robot weight with URDF {cad_mass:.6f} kg and the MJCF spring additions.",
            "Compare the current base mass/inertia against the selected CAD assembly and its material assignments.",
            "Spring barrel/rod masses are copied from chuanliantui, pending 001 measurement.",
            "400 N per spring is a nominal force; the actual force-length curve and damping remain uncalibrated.",
        ],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({name: value for name, value in report.items() if name != "links"},
                     ensure_ascii=False, indent=2))
    assert not invalid, invalid


def check_spring_lookup():
    """Check table interpolation, gravity bookkeeping and geometric virtual work."""
    import importlib

    import mujoco
    import numpy as np
    import torch

    parser = argparse.ArgumentParser(description=check_spring_lookup.__doc__)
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


def compare_sides():
    """Compare paired CAD mass/COM/inertias in aligned frames across the Y mirror.

This is a read-only parameter comparison. It cannot establish true hardware
symmetry or independently validate the CAD material assignments.
"""
    from xml.etree import ElementTree as ET

    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    ASSET = Path("resources/robots/2027_wheelleg")
    OUTPUT = Path("artifacts/2027_wheelleg/20261126-side-mass-review/report.json")


    def properties(link):
        inertial = link.find("inertial")
        origin = inertial.find("origin")
        attributes = {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
        tensor = np.array([
            [attributes["ixx"], attributes["ixy"], attributes["ixz"]],
            [attributes["ixy"], attributes["iyy"], attributes["iyz"]],
            [attributes["ixz"], attributes["iyz"], attributes["izz"]],
        ])
        rotation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        return dict(
            mass=float(inertial.find("mass").get("value")),
            com=np.fromstring(origin.get("xyz"), sep=" "),
            inertia=rotation @ tensor @ rotation.T,
        )


    def main():
        parser = argparse.ArgumentParser(description=compare_sides.__doc__)
        parser.add_argument("--output", type=Path, default=OUTPUT)
        args = parser.parse_args()
        root = ET.parse(ASSET / "urdf/wheelleg_2027.urdf").getroot()
        links = {link.get("name"): link for link in root.findall("link")}
        mirror = np.diag([1., -1., 1.])
        pairs = []
        for suffix in ("0", "1", "wheel", "00", "01", "02", "03", "001", "002", "04", "05"):
            left, right = properties(links["lf" + suffix]), properties(links["rf" + suffix])
            reflected = mirror @ left["inertia"] @ mirror
            diff = right["inertia"] - reflected
            mass_delta = right["mass"] - left["mass"]
            row = dict(
                left="lf" + suffix, right="rf" + suffix,
                left_mass_kg=left["mass"], right_mass_kg=right["mass"],
                right_minus_left_mass_g=mass_delta * 1000,
                mass_difference_fraction=mass_delta / ((left["mass"] + right["mass"]) / 2),
                left_Iyy_kg_m2=float(left["inertia"][1, 1]),
                right_Iyy_kg_m2=float(right["inertia"][1, 1]),
                Iyy_difference_fraction=float((right["inertia"][1, 1] - left["inertia"][1, 1]) /
                                              ((right["inertia"][1, 1] + left["inertia"][1, 1]) / 2)),
                mirrored_tensor_relative_difference=float(np.linalg.norm(diff) / np.linalg.norm(reflected)),
                local_com_right_minus_mirrored_left_mm=((right["com"] - mirror @ left["com"]) * 1000).tolist(),
            )
            pairs.append(row)
            print(row["left"], row["right"], "mass kg", row["left_mass_kg"], row["right_mass_kg"],
                  "delta g", round(row["right_minus_left_mass_g"], 6),
                  "Iyy relative delta %", round(row["Iyy_difference_fraction"] * 100, 4))

        model = mujoco.MjModel.from_xml_path(str(ASSET / "mjlab/wheelleg_2027.xml"))
        spring_mass = {}
        for side in ("left", "right"):
            spring_mass[side] = sum(float(model.body(f"{side}_spring{i}").mass[0]) for i in (1, 2))
        left_total = sum(row["left_mass_kg"] for row in pairs)
        right_total = sum(row["right_mass_kg"] for row in pairs)
        np.testing.assert_allclose(left_total + right_total + properties(links["base_link"])["mass"]
                                   + properties(links["imu-link"])["mass"],
                                   sum(float(node.get("value")) for node in root.findall(".//mass")), atol=1e-12)
        assert spring_mass["left"] == spring_mass["right"]
        base = properties(links["base_link"])
        report = dict(
            source_urdf=str(ASSET / "urdf/wheelleg_2027.urdf"),
            left_cad_components_kg=left_total, right_cad_components_kg=right_total,
            right_minus_left_g=(right_total - left_total) * 1000,
            total_side_difference_fraction=(right_total - left_total) / ((left_total + right_total) / 2),
            paired_parts=pairs, spring_assembly_mass_kg=spring_mass,
            shared_base_mass_kg=base["mass"],
            shared_base_principal_gyration_radius_mm=(np.sqrt(np.linalg.eigvalsh(base["inertia"]) / base["mass"]) * 1000).tolist(),
            scope="Per-link CAD parameters around their own centers of mass, mirrored through Y. The single base_link combines both chassis sides.",
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "paired_parts"}, indent=2))

    main()


def verify_bilateral_extension():
    """Fit the right spring from right-leg feedback and compare both extension tables on Warp."""
    import importlib

    import mujoco
    import numpy as np

    from scripts.agent.wheelleg_2027.compare_spring_resistance import ARTIFACTS, FRICTION, replay, split_table
    from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
    from scripts.agent.wheelleg_2027.refit_extension_assist import (
        HELD_TARGETS_MM, PRIOR, SOURCE, apparent_force, fit_table, summary_plot,
    )
    from scripts.agent.wheelleg_2027.replay_no_spring import digest

    LEFT_SOURCE = ARTIFACTS / "20261128-extension-assist-refit-02/candidate_extension_assist.json"
    METRICS = ("length_mm", "swing_deg", "front_request_Nm", "rear_request_Nm")
    LABELS = ("原助力表", "双腿伸腿分表")


    def branch_metrics(data, cases):
        error = data["pose"] - data["observed_pose"][:, :, None]
        error[..., 1] = (error[..., 1] + np.pi) % (2 * np.pi) - np.pi
        error *= [1000, 180 / np.pi]
        torque = data["request_Nm"] - data["logged_request_Nm"][:, :, None]
        all_errors = np.concatenate((error, torque.reshape(*error.shape[:4], 2)), axis=-1)
        all_errors[~data["score_mask"]] = np.nan
        by_target = np.sqrt(np.nanmean(all_errors**2, axis=0))
        held = np.array([c["target_mm"] in HELD_TARGETS_MM for c in cases])
        return {
            group: {
                side: {
                    label: dict(zip(METRICS, np.sqrt(np.mean(by_target[mask, b, i]**2, axis=0)).tolist()))
                    for b, label in enumerate(LABELS)
                }
                for i, side in enumerate(("left", "right"))
            }
            for group, mask in (("all", np.ones_like(held)), ("held_lengths", held))
        }, by_target


    def main():
        p = argparse.ArgumentParser(description=verify_bilateral_extension.__doc__)
        p.add_argument("--output", required=True, type=Path)
        args = p.parse_args()
        output = args.output
        output.mkdir(parents=True, exist_ok=False)

        import warp as wp
        wp.init()
        spring = importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
        runtime = importlib.import_module("ct_mjlab.envs.2027_wheelleg.hip_resistance")
        baseline = json.loads((PRIOR / "report.json").read_text())
        meta = json.loads((SOURCE / "controller.json").read_text())
        left = json.loads(LEFT_SOURCE.read_text())
        if (left["frozen_resistance"] != runtime.parameter_record()
                or baseline["spring_model"] != spring.parameter_record()
                or left["source_archive_sha256"] != meta["archive_sha256"]):
            raise ValueError("Source profile or data identity changed")
        keep = {row["target_mm"] for row in left["approach_directions"] if row["extension"]}
        solver = StaticGeometry()
        rows = []
        trace_path = PRIOR / "extend_trace.npz"
        with np.load(trace_path) as z:
            observed, feedback, mask, time = (z[k] for k in ("observed_pose", "logged_feedback_Nm", "score_mask", "time_s"))
        for i, case in enumerate(meta["cases"]):
            target = case["target_mm"]
            if target not in keep:
                continue
            valid = mask[:, i]
            force = apparent_force(*observed[valid, i, 1].T, feedback[valid, i, 2:4],
                                   time[valid], solver, None, side="right")
            rows.append(dict(target_mm=target, split="held_lengths" if target in HELD_TARGETS_MM else "fit", **force))
        right, best, cv = fit_table(rows)
        profile = dict(side="right", direction="extend", columns=left["columns"],
                       right_extension_assist=right.tolist(), observations=rows, selected_cv=best, cv=cv,
                       held_lengths_mm=list(HELD_TARGETS_MM), source_archive_sha256=meta["archive_sha256"],
                       source_trace_sha256=digest(trace_path), left_extension_sha256=digest(LEFT_SOURCE),
                       right_resistance="original CAD right hip values; no separate bare-leg resistance fitted")
        (output / "candidate_right_extension_assist.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n")

        old = np.array(json.loads(spring.TABLE_PATH.read_text())["sides"]["right"]["rows"])
        summary_plot(output, old, right, rows, side_label="右腿")
        model = mujoco.MjModel.from_binary_path(str(SOURCE / "current_knee_limits/fixed.mjb"))
        fit = json.loads(FRICTION.read_text())
        cases, data, _, checks = replay(model, SOURCE, keep, spring, fit, split_table(spring, fit), 2,
                                        extension_assist=np.array(left["left_extension_assist"]), right_extension_assist=right)
        metrics, by_target = branch_metrics(data, cases)
        np.savez_compressed(output / "trace.npz", **data)
        report = dict(metrics=metrics, targets_mm=[c["target_mm"] for c in cases], held_lengths_mm=list(HELD_TARGETS_MM),
                      per_target_rmse=by_target.tolist(), metric_order=list(METRICS), branch_order=list(LABELS),
                      side_order=["left", "right"], checks=checks, source_controller=meta["controller_gain"],
                      left_extension_sha256=digest(LEFT_SOURCE), right_extension_sha256=digest(output / "candidate_right_extension_assist.json"),
                      source_inputs_sha256=digest(SOURCE / "controller-inputs.npz"), left_hip_resistance=runtime.parameter_record(),
                      scope="with-spring fixed-body held-length comparison in 6120 logs; no RL optimization")
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(dict(held_lengths=metrics["held_lengths"], checks=checks), ensure_ascii=False, indent=2), flush=True)

    main()
