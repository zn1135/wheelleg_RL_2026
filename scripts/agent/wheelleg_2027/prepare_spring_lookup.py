"""Build the 2027 lookup from measured radial holding load and CAD gravity."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry


def angles_at(length, phi):
    theta = np.pi / 2 - phi
    alpha = np.arccos((.21 ** 2 + length ** 2 - .25 ** 2) / (2 * .21 * length))
    return np.array([theta + alpha - np.pi, theta - alpha])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = json.loads(args.statistics.read_text())
    solver = StaticGeometry()
    sides = {}
    for side in ("left", "right"):
        rows, evidence = [], []
        for point in data["points"]:
            if point["side"] != side:
                continue
            length, phi = point["length_m_mean"], point["phi_rad_mean"]
            pose = solver.solve(side, angles_at(length, phi))
            derivatives = []
            for epsilon in (1e-5, 5e-6):
                minus = solver.solve(side, angles_at(length - epsilon, phi), pose["q"])
                plus = solver.solve(side, angles_at(length + epsilon, phi), pose["q"])
                derivatives.append(float(9.81 * np.sum(solver.model.body_mass *
                    (plus["com"][:, 2] - minus["com"][:, 2])) / (2 * epsilon)))
            if abs(derivatives[0] - derivatives[1]) > 1e-3:
                raise ValueError("Gravity derivative did not converge")
            # Gravity already extends the suspended leg in the simulation.
            assist = derivatives[1] - point["axial_N_mean"]
            if assist <= 0:
                raise ValueError("Measured assist must push in the extension direction")
            rows.append([length, assist])
            evidence.append(dict(target_m=point["target_m"], phi_rad=phi,
                                 holding_radial_N=point["axial_N_mean"], gravity_holding_radial_N=derivatives[1],
                                 selected_rows=point["selected_rows"], source_csv_sha256=point["source_sha256"]))
        sides[side] = dict(columns=["actual_leg_length_m", "equivalent_radial_assist_N"],
                           rows=rows, evidence=evidence)
    robot = importlib.import_module("ct_mjlab.envs.2027_wheelleg.model")
    result = dict(profile="2027-measured-radial-assist-lookup-v1", sides=sides,
                  source_archive_sha256=data["archive_sha256"],
                  statistics_sha256=hashlib.sha256(args.statistics.read_bytes()).hexdigest(),
                  gravity_model_xml_sha256=hashlib.sha256(robot.MODEL_XML.read_bytes()).hexdigest(),
                  machine_parameters=data["machine_parameters"],
                  interpolation="piecewise linear, endpoint hold outside measured lengths",
                  scope="equivalent radial spring/friction assist from static contraction-side measurements",
                  assumptions=["level fixed chassis and current CAD mass/COM for gravity subtraction",
                               "length-only lookup evaluated at each measured swing angle",
                               "no independently identified velocity damping or extension-side hysteresis"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({side: sides[side]["rows"] for side in sides}))


if __name__ == "__main__":
    main()
