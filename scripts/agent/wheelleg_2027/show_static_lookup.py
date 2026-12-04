"""Fixed-pose static holding-torque comparison for the measured lookup."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry
from scripts.agent.wheelleg_2027.prepare_spring_lookup import angles_at
from scripts.agent.wheelleg_2027.replay_spring_log import display_model, transmission

JOINT_NAMES = ("左前髋", "左后髋", "右前髋", "右后髋")


def build(args):
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = json.loads(args.lookup.read_text())
    baseline = Path(bundle["baseline"])
    model = mujoco.MjModel.from_binary_path(str(baseline / "fixtures/fixed.mjb"))
    mujoco.mj_saveModel(model, str(args.output / "model.mjb"))
    solver = StaticGeometry()
    targets = sorted(p["target_mm"] for p in bundle["sides"]["left"]["points"])
    poses, records = [], []
    for target in targets:
        combined = solver.baseline.copy()
        observed, predicted, cad_required, limitations = [], [], [], []
        lengths = []
        for side_index, (side, prefix, sign) in enumerate((("left", "lf", 1), ("right", "rf", -1))):
            table = bundle["sides"][side]
            point = next(p for p in table["points"] if p["target_mm"] == target)
            length, phi = point["length_m"], point["phi_rad"]
            angles = angles_at(length, phi)
            pose = solver.solve(side, angles)
            transform = transmission(solver.model, solver.data, side, angles)
            for j in range(model.njnt):
                name = model.joint(j).name
                if name.startswith(prefix) or name.startswith(side + "_spring"):
                    address = int(solver.model.joint(name).qposadr[0])
                    combined[address] = solver.data.qpos[address]
            _, gravity = solver.derivatives(side, angles, pose, 5e-6)
            passive = np.array([np.interp(length, table["length_m"], np.array(table["passive_cad_torque_Nm"])[:, j]) for j in range(2)])
            required = gravity[1] * sign - passive
            # Compare in the original log's joint directions after calculating CAD balance.
            measured_coordinates = np.linalg.solve(transform, required)
            observed.extend(point["torque_Nm"])
            predicted.extend(measured_coordinates.tolist())
            cad_required.extend(required.tolist())
            limitations.extend(pose["limits"])
            lengths.append(length)
        fixed_pose = np.array([combined[int(solver.model.joint(model.joint(j).name).qposadr[0])] for j in range(model.njnt)])
        poses.append(fixed_pose)
        error = np.array(predicted) - observed
        over = [JOINT_NAMES[j] for j in range(4) if abs(cad_required[j]) > 40]
        records.append(dict(target_mm=target, actual_lengths_m=lengths,
                            observed_feedback_Nm=observed, model_holding_Nm=predicted,
                            error_Nm=error.tolist(), required_cad_motor_Nm=cad_required,
                            knee_limit_conflicts=limitations, motor_limit_conflicts=over))
    poses = np.array(poses)
    errors = np.array([r["error_Nm"] for r in records])
    result = dict(scope="fixed-pose static holding-torque calculation on calibration holding samples",
                  model_assumption="level fixed chassis, current CAD mass/COM and work mapping to log coordinates",
                  pose_display="prescribed original holding pose; position agreement is imposed for static comparison",
                  physics_steps=0, optimizer_updates=0, cases=records,
                  lookup_sha256=hashlib.sha256(args.lookup.read_bytes()).hexdigest(),
                  joint_rmse_Nm=np.sqrt(np.mean(errors ** 2, axis=0)).tolist())
    (args.output / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    np.save(args.output / "poses.npy", poses)
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 11, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    x = np.array(targets) / 10
    for j, axis in enumerate(axes.T.flat):
        axis.plot(x, [r["observed_feedback_Nm"][j] for r in records], "o", label="日志保持段中位数", color="#2875bc")
        axis.plot(x, [r["model_holding_Nm"][j] for r in records], "-", label="模型同姿态所需保持力矩", color="#df8227")
        axis.set(title=JOINT_NAMES[j], ylabel="反馈力矩 / N·m", xlabel="目标腿长 / cm")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle("固定在日志保持姿态下的静态力矩对照", fontsize=15)
    fig.tight_layout()
    fig.savefig(args.output / "static_torque.png", dpi=180)
    plt.close(fig)
    render_summary(args)
    print(json.dumps(dict(joint_rmse_Nm=result["joint_rmse_Nm"], example_220mm=records[targets.index(220)]), indent=2, ensure_ascii=False))


def render_summary(args):
    report = json.loads((args.output / "report.json").read_text())
    records = report["cases"]
    targets = [r["target_mm"] for r in records]
    poses = np.load(args.output / "poses.npy")
    model = mujoco.MjModel.from_binary_path(str(args.output / "model.mjb"))
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 11, "axes.unicode_minus": False})
    # Render one representative pose alongside its four holding torques.
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 700, 600
    model.vis.headlight.ambient[:] = [.4, .4, .4]
    model.vis.headlight.diffuse[:] = [.8, .8, .8]
    data = mujoco.MjData(model)
    index = targets.index(220)
    data.qpos[:] = poses[index]
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 1.25, -12., 15.
    camera.lookat[:] = [0., 0., .65]
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    with mujoco.Renderer(model, width=700, height=600) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=option)
        image = renderer.render().copy()
    item = records[index]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    axes[0].imshow(image)
    axes[0].axis("off")
    axes[0].set_title("22 cm固定姿态 · 左右腿同时显示")
    positions = np.arange(4)
    axes[1].bar(positions-.18, item["observed_feedback_Nm"], width=.35, color="#2875bc", label="日志保持段中位数")
    axes[1].bar(positions+.18, item["model_holding_Nm"], width=.35, color="#df8227", label="模型所需保持力矩")
    for offset, field in ((-.18, "observed_feedback_Nm"), (.18, "model_holding_Nm")):
        for j, value in enumerate(item[field]):
            axes[1].text(j+offset, value+(1 if value>0 else -1), f"{value:.1f}", ha="center", va="bottom" if value>0 else "top", fontsize=10)
    axes[1].set(xticks=positions, xticklabels=JOINT_NAMES, ylabel="力矩 / N·m", ylim=(-43, 43))
    axes[1].axhline(0, color="gray", linewidth=.7)
    axes[1].grid(axis="y", alpha=.2)
    axes[1].legend(fontsize=9, loc="center")
    fig.suptitle("静态对照 · 同一姿态下比较保持力矩", fontsize=16)
    fig.text(.5, .015, "姿态由显示条件固定，比较静态力矩一致性；数据来自拟合所用的保持段。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .96))
    fig.savefig(args.output / "static_220mm.png", dpi=180)
    plt.close(fig)


def compare(args):
    report = json.loads((args.output / "report.json").read_text())
    bundle = json.loads(args.lookup.read_text())
    poses = np.load(args.output / "poses.npy")
    model = mujoco.MjModel.from_binary_path(str(args.output / "model.mjb"))
    if (args.output / "display.mjb").exists():
        display = mujoco.MjModel.from_binary_path(str(args.output / "display.mjb"))
    else:
        display = display_model(Path(bundle["baseline"]) / "fixtures/fixed.xml", args.output)
    paired = np.zeros((len(poses), display.nq))
    for tag in ("log", "fit"):
        for j in range(model.njnt):
            name = model.joint(j).name
            paired[:, display.joint(tag + "/" + name).qposadr[0]] = poses[:, model.joint(j).qposadr[0]]
    np.save(args.output / "comparison_poses.npy", paired)
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 500, 500
    model.vis.headlight.ambient[:] = [.25, .25, .25]
    model.vis.headlight.diffuse[:] = [.6, .6, .6]
    data = mujoco.MjData(model)
    index = next(i for i, item in enumerate(report["cases"]) if item["target_mm"] == 220)
    data.qpos[:] = poses[index]
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 1.05, -12., 15.
    camera.lookat[:] = [0., 0., .65]
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    leg_geometry = [j for j in range(model.ngeom)
                    if model.body(int(model.geom_bodyid[j])).name.startswith(("lf", "rf", "left_spring", "right_spring"))]
    base_geometry = np.flatnonzero(model.geom_bodyid == model.body("base_link").id)
    model.geom_rgba[base_geometry, 3] = .35
    images = []
    with mujoco.Renderer(model, width=500, height=500) as renderer:
        for color in ((.2, .5, .9), (.95, .5, .16)):
            model.geom_rgba[leg_geometry, :3] = color
            renderer.update_scene(data, camera=camera, scene_option=option)
            images.append(renderer.render().copy())
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 11, "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    for axis, image, title in zip(axes[:2], images, ("实机日志重建姿态", "模型 · 同姿态静态计算")):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    item = report["cases"][index]
    positions = np.arange(4)
    for offset, field, color, label in ((-.18, "observed_feedback_Nm", "#2875bc", "实机日志保持力矩"),
                                        (.18, "model_holding_Nm", "#df8227", "模型所需保持力矩")):
        axes[2].bar(positions + offset, item[field], width=.35, color=color, label=label)
        for j, value in enumerate(item[field]):
            axes[2].text(j + offset, value + (1 if value > 0 else -1), f"{value:.1f}", ha="center",
                         va="bottom" if value > 0 else "top", fontsize=9)
    axes[2].set(xticks=positions, xticklabels=JOINT_NAMES, ylabel="力矩 / N·m", ylim=(-43, 43))
    axes[2].axhline(0, color="gray", linewidth=.7)
    axes[2].grid(axis="y", alpha=.2)
    axes[2].legend(loc="center", fontsize=9)
    fig.suptitle("22 cm静态对照 · 实机日志重建与模型", fontsize=16)
    fig.text(.5, .015, "双方采用同一固定姿态，比较保持力矩。实机栏依据日志与CAD重建。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .96))
    fig.savefig(args.output / "real_log_vs_model_220mm.png", dpi=180)
    plt.close(fig)
    (args.output / "comparison.json").write_text(json.dumps(dict(
        source="measured holding logs reconstructed with CAD geometry", prescribed_same_pose=True,
        comparison="measured holding torque versus model-required holding torque", static_points=len(poses),
        physics_steps=0, optimizer_updates=0), indent=2) + "\n")
    print(args.output / "real_log_vs_model_220mm.png")


def serve(args):
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene
    report = json.loads((args.output / "report.json").read_text())
    paired = (args.output / "comparison_poses.npy").exists()
    poses = np.load(args.output / ("comparison_poses.npy" if paired else "poses.npy"))
    model = mujoco.MjModel.from_binary_path(str(args.output / ("display.mjb" if paired else "model.mjb")))
    model.stat.center[:] = [0., 0., .65]
    data = mujoco.MjData(model)
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="2027静态保持力矩对照")
    server.gui.configure_theme(control_layout="collapsible", control_width="small", dark_mode=True)
    scene = MjlabViserScene(server, model, 1)
    scene.camera_tracking_enabled = False
    scene.create_scene_gui(camera_distance=2.8 if paired else 1.6, camera_azimuth=65. if paired else 15.,
                           camera_elevation=15., show_debug_viz_control=False)
    labels = [f"{c['target_mm']/10:g} cm" for c in report["cases"]]
    selector = server.gui.add_dropdown("静态腿长", options=labels, initial_value="22 cm")
    status = server.gui.add_markdown("")
    server.gui.add_markdown("**固定原日志保持姿态，计算并比较所需保持力矩。** 可旋转查看双腿，选择20个静态点。")
    if paired:
        server.gui.add_markdown("**蓝色为实机日志重建，橙色为模型固定同姿态。** 力矩表中的日志列来自实机反馈。")
    selected = None
    (args.output / "viewer.json").write_text(json.dumps(dict(url=f"http://127.0.0.1:{server.get_port()}")) + "\n")
    print(f"Static comparison http://127.0.0.1:{server.get_port()}", flush=True)
    try:
        while True:
            if selector.value != selected:
                selected = selector.value
                i = labels.index(selected)
                item = report["cases"][i]
                data.qpos[:] = poses[i]
                mujoco.mj_forward(model, data)
                scene.update_from_arrays(data.xpos[None], data.xmat.reshape(1, model.nbody, 3, 3),
                                         qpos=data.qpos[None], qvel=data.qvel[None], ctrl=data.ctrl[None])
                lines = ["|髋关节|日志|模型|误差|", "|---|---:|---:|---:|"]
                for j, name in enumerate(JOINT_NAMES):
                    lines.append(f"|{name}|{item['observed_feedback_Nm'][j]:.2f}|{item['model_holding_Nm'][j]:.2f}|{item['error_Nm'][j]:+.2f}|")
                text = f"**{selected}静态点，力矩单位N·m**\n\n" + "\n".join(lines)
                if item["knee_limit_conflicts"]:
                    text += "\n\n**该日志姿态与当前模型膝限位冲突。**"
                if item["motor_limit_conflicts"]:
                    text += "\n\n**模型轴端需求超过40 N·m的关节** " + "、".join(item["motor_limit_conflicts"])
                status.content = text
            time.sleep(.05)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def background(args):
    with (args.output / "viewer-console.txt").open("ab") as stream:
        process = subprocess.Popen([sys.executable, "-m", "scripts.agent.wheelleg_2027.show_static_lookup", "serve",
                                    "--output", str(args.output.resolve()), "--port", str(args.port)],
                                   env=os.environ.copy(), cwd=Path.cwd(), stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(pid=process.pid, port=args.port)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "render", "compare", "serve", "background"))
    parser.add_argument("--lookup", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    {"build": build, "render": render_summary, "compare": compare, "serve": serve, "background": background}[args.mode](args)


if __name__ == "__main__":
    main()
