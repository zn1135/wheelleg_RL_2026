"""Plot lookup nodes and evaluate held-out lengths and an earlier hold window."""
import argparse
import hashlib
import importlib
import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.agent.wheelleg_2027.analyze_spring_handoff import analyze
from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at


def metrics(error):
    error = np.asarray(error)
    return dict(mae_N=float(abs(error).mean()), rmse_N=float(np.sqrt(np.mean(error ** 2))),
                maximum_absolute_N=float(abs(error).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    statistics = json.loads(args.statistics.read_text())
    spring = importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
    bundle = json.loads(spring.TABLE_PATH.read_text())
    solver = StaticGeometry()
    lookup = spring.GasSpringLookup(solver.model, "cpu", prefix="")
    result = dict(scope="lookup interpolation and within-trial temporal comparison; independent trials pending",
                  spring=spring.parameter_record(), sides={})
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 10, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    colors = ("#2563a8", "#df7c24")
    with zipfile.ZipFile(statistics["archive"]) as archive:
        root = next(n.rsplit("/", 1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        for index, side in enumerate(("left", "right")):
            points = [p for p in statistics["points"] if p["side"] == side]
            table = np.array(bundle["sides"][side]["rows"])
            x, y = table.T
            dense = np.linspace(x.min(), x.max(), 800)
            query = torch.tensor(np.column_stack([dense, dense]), dtype=torch.float32)
            prediction = lookup.radial_force(query).numpy()[:, index]
            node_query = torch.tensor(np.column_stack([x, x]), dtype=torch.float32)
            node_prediction = lookup.radial_force(node_query).numpy()[:, index]
            held_out = np.array([np.interp(x[i], np.delete(x, i), np.delete(y, i)) for i in range(1, len(x) - 1)])
            # The same length is withheld on both sides, keeping paired trials together.
            held_error = held_out - y[1:-1]
            earlier = []
            for point in points:
                raw = archive.read(root + "/" + point["source_csv"])
                if hashlib.sha256(raw).hexdigest() != point["source_sha256"]:
                    raise ValueError("Source CSV hash mismatch")
                data = np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")), delimiter=",", names=True)
                # End 1 ms before the lookup-training window starts; no shared rows.
                earlier_end = point["window_end_ms"] - 2001
                observed, _ = analyze(data, side, point["target_m"], statistics["speed_limit_rad_s"], earlier_end)
                if observed["selected_rows"] == 0:
                    raise ValueError("Earlier window has no eligible samples")
                length, phi = observed["length_m_mean"], observed["phi_rad_mean"]
                pose = solver.solve(side, angles_at(length, phi))
                epsilon = 5e-6
                minus = solver.solve(side, angles_at(length - epsilon, phi), pose["q"])
                plus = solver.solve(side, angles_at(length + epsilon, phi), pose["q"])
                gravity = float(9.81 * np.sum(solver.model.body_mass *
                    (plus["com"][:, 2] - minus["com"][:, 2])) / (2 * epsilon))
                assist = np.interp(length, x, y)
                predicted_hold = gravity - assist
                earlier.append(dict(target_m=point["target_m"], selected_rows=observed["selected_rows"],
                                    window_end_ms=earlier_end, actual_length_m=length,
                                    measured_holding_N=observed["axial_N_mean"], predicted_holding_N=predicted_hold,
                                    error_N=predicted_hold - observed["axial_N_mean"],
                                    phi_rad=phi, length_error_mm=observed["error_mm_mean"]))
            temporal_error = np.array([p["error_N"] for p in earlier])
            result["sides"][side] = dict(node_reconstruction=metrics(node_prediction - y),
                                        interior_leave_one_trial_out=metrics(held_error),
                                        relative_held_out_mae_percent=float(np.mean(abs(held_error) / y[1:-1]) * 100),
                                        held_out_target_m=[p["target_m"] for p in points[1:-1]],
                                        held_out_error_N=held_error.tolist(),
                                        earlier_same_trial_window=metrics(temporal_error), earlier_points=earlier,
                                        maximum_held_out_error_target_m=points[1 + np.argmax(abs(held_error))]["target_m"])
            axis = axes[0, index]
            name = "左腿" if side == "left" else "右腿"
            axis.plot(dense * 100, prediction, color=colors[index], linewidth=2, label="当前线性查表")
            gravity_nodes = np.array([p["gravity_holding_radial_N"] for p in bundle["sides"][side]["evidence"]])
            low = gravity_nodes - [p["axial_N_p95"] for p in points]
            high = gravity_nodes - [p["axial_N_p05"] for p in points]
            axis.fill_between(x * 100, low, high, color=colors[index], alpha=.14, label="保持窗口内5～95百分位")
            axis.scatter(x * 100, y, facecolors="white", edgecolors=colors[index], s=32, zorder=3, label="实测节点经重力扣除")
            axis.set(title=name, ylabel="等效径向助力 / N", xlabel="实际腿长 / cm")
            axis.legend(fontsize=8)
            axes[1, 0].plot(x[1:-1] * 100, held_error, "o-", color=colors[index], label=name)
            axes[1, 1].plot(x * 100, temporal_error, "o-", color=colors[index], label=name)
    for axis in axes[1]:
        axis.axhline(0, color="#64748b", linewidth=1)
        axis.set(xlabel="实际腿长 / cm", ylabel="预测值减实测值 / N")
        axis.legend()
    axes[1, 0].set_title("留出一个长度点，用两侧相邻节点预测")
    axes[1, 1].set_title("同次试验较早2秒窗口对照")
    for axis in axes.flat:
        axis.grid(alpha=.2)
    fig.suptitle("2027轮腿实测查表效果", fontsize=16)
    fig.text(.5, .015, "留点误差覆盖15～32 cm；早窗对照使用同一试次，独立重复试验仍待补充", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .96))
    fig.savefig(args.output / "lookup_effect.png", dpi=180)
    (args.output / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({s: {k: v for k, v in r.items() if k not in ("earlier_points", "held_out_error_N", "held_out_target_m")}
                      for s, r in result["sides"].items()}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
