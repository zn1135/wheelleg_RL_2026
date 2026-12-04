"""Compare reconstructed 6117 log poses with measured-torque Warp GPU replay."""
import argparse
import copy
import hashlib
import importlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import zipfile

import mujoco
import numpy as np
import torch

from ct_mjlab.envs.chuanliantui.model import _SIDES
from scripts.agent.wheelleg_2027.fit_static_spring import StaticGeometry, foot_position


def transmission(model, data, side, angles):
    """Preserve virtual work while mapping the two mechanisms' motor coordinates."""
    _, hip, knee, passive, pairs, _ = next(r for r in _SIDES if r[0] == side)
    active = [int(model.joint(n).dofadr[0]) for n in (hip, passive[0])]
    dependent = [int(model.joint(n).dofadr[0]) for n in (knee, *passive[1:])]
    constraints = []
    for a, b in pairs:
        ja, jb = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, ja, None, model.site(a).id)
        mujoco.mj_jacSite(model, data, jb, None, model.site(b).id)
        constraints.extend((ja - jb)[[0, 2]])
    constraints = np.asarray(constraints)
    dependent_map = -np.linalg.solve(constraints[:, dependent], constraints[:, active])
    jacobian = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacobian, None, model.body(hip[:2] + "wheel").id)
    cad = jacobian[[0, 2]][:, active] + jacobian[[0, 2]][:, dependent] @ dependent_map
    logged = np.column_stack([(foot_position(angles + np.eye(2)[i] * 1e-6)
                               - foot_position(angles - np.eye(2)[i] * 1e-6)) * [1, -1] / 2e-6
                              for i in range(2)])
    return cad.T @ np.linalg.inv(logged.T)


def display_model(xml_path, output, shared=None):
    if shared is not None and (shared / "display.mjb").exists():
        for name in ("display.mjb", "display.xml"):
            os.link(shared / name, output / name)
        return mujoco.MjModel.from_binary_path(str(output / "display.mjb"))
    root = ET.parse(xml_path).getroot()
    original = root.find("worldbody/body")
    for tag in ("actuator", "sensor", "equality", "custom"):
        element = root.find(tag)
        if element is not None:
            root.remove(element)
    world = root.find("worldbody")
    world.remove(original)
    for label, offset, color in (("log", -.48, ".2 .5 .9 1"), ("fit", .48, ".95 .5 .16 1")):
        body = copy.deepcopy(original)
        body.set("pos", f"{offset} 0 .8")
        for node in body.iter():
            if "name" in node.attrib:
                node.set("name", label + "/" + node.get("name"))
            if node.tag == "geom" and node.get("group") != "3":
                node.set("rgba", color)
        body.find("geom").set("rgba", ".45 .48 .52 .3")
        world.append(body)
    ET.SubElement(world, "geom", type="plane", size="2 2 .1", rgba=".15 .18 .22 1", contype="0", conaffinity="0")
    ET.SubElement(world, "light", pos="0 -1 2", dir="0 1 -2")
    path = output / "display.xml"
    path.write_text(ET.tostring(root, encoding="unicode"))
    model = mujoco.MjModel.from_xml_path(str(path))
    mujoco.mj_saveModel(model, str(output / "display.mjb"))
    if shared is not None:
        for name in ("display.mjb", "display.xml"):
            os.link(output / name, shared / name)
    return model


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    statistics = json.loads(args.statistics.read_text())
    robot = importlib.import_module("ct_mjlab.envs.2027_wheelleg.model")
    spring = importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
    sources = [next(p for p in statistics["points"] if p["side"] == side
                    and round(p["target_m"] * 1000) == args.target_mm) for side in ("left", "right")]
    with zipfile.ZipFile(statistics["archive"]) as archive:
        root = next(n.rsplit("/", 1)[0] for n in archive.namelist() if n.endswith("数据清单_训练端.csv"))
        tables = []
        for point in sources:
            raw = archive.read(root + "/" + point["source_csv"])
            if hashlib.sha256(raw).hexdigest() != point["source_sha256"]:
                raise ValueError("CSV identity mismatch")
            tables.append(np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")), delimiter=",", names=True))
    left, right = tables
    for column in left.dtype.names[:40]:
        if not np.array_equal(left[column], right[column]):
            raise ValueError("Paired log channels differ")
    full_trial = getattr(args, "full_trial", False)
    row_times = left["elapsed_ms"] / 1000
    if full_trial:
        start, end = float(row_times[0]), float(row_times[-1])
    else:
        eligible = (left["phase"] == 3) & (left["strategy"] == 5) & (left["valid_mask"].astype(int) == 15)
        start = float(left["elapsed_ms"][eligible].min()) / 1000
        end = min(start + args.seconds, float(left["elapsed_ms"][eligible].max()) / 1000)
    dt, frame_dt = .002, .02
    times = np.arange(start, end, dt)
    frame_times = times[::10]
    if full_trial:
        frame_times = np.r_[frame_times, end]
    frame_rows = np.searchsorted(row_times, frame_times, side="right") - 1
    solver = StaticGeometry()
    full_poses, maps, limit_count, frame_limits = [], [], 0, []
    previous_poses = {}
    for frame, row in enumerate(frame_rows):
        pose = solver.baseline.copy()
        frame_maps = []
        violations = 0
        for side, prefix, front, rear in (("left", "lf", "lf", "lr"), ("right", "rf", "rf", "rr")):
            angles = np.array([left[front + "_angle_rad"][row], left[rear + "_angle_rad"][row]])
            solved = solver.solve(side, angles, initial=previous_poses.get(side))
            previous_poses[side] = solved["q"]
            frame_maps.append(transmission(solver.model, solver.data, side, angles))
            limit_count += len(solved["limits"])
            violations += len(solved["limits"])
            for name in [prefix + s for s in ("0", "00", "1", "01", "02", "03")] + [side + "_spring1_joint", side + "_spring2_joint"]:
                address = int(solver.model.joint(name).qposadr[0])
                pose[address] = solver.data.qpos[address]
        full_poses.append(pose)
        maps.append(frame_maps)
        frame_limits.append(violations)
        if frame % 100 == 0:
            print(f"Reconstructed {frame}/{len(frame_rows)} log frames", flush=True)
    full_poses, maps = np.array(full_poses), np.array(maps)
    if limit_count and not full_trial:
        raise ValueError(f"Selected replay contains {limit_count} out-of-limit reconstructed joints")
    tree = ET.parse(robot.MODEL_XML)
    tree.find("compiler").set("meshdir", str((robot.MODEL_XML.parent / "../meshes").resolve()))
    base = tree.find("worldbody/body")
    base.remove(base.find("freejoint"))
    base.set("pos", "0 0 .8")
    option = ET.SubElement(tree.getroot(), "option")
    option.attrib.update(timestep=str(dt), integrator="implicitfast", solver="Newton", iterations="100", tolerance="1e-10", jacobian="dense")
    model_path = args.output / "fixed.xml"
    tree.write(model_path, encoding="unicode")
    shared = getattr(args, "fixtures", None)
    if shared is not None and (shared / "fixed.mjb").exists():
        if model_path.read_bytes() != (shared / "fixed.xml").read_bytes():
            raise ValueError("Physical model changed during the playlist preparation")
        os.link(shared / "fixed.mjb", args.output / "fixed.mjb")
        model = mujoco.MjModel.from_binary_path(str(args.output / "fixed.mjb"))
    else:
        model = mujoco.MjModel.from_xml_path(str(model_path))
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = 10.
        model.geom_contype[:] = model.geom_conaffinity[:] = 0
        mujoco.mj_saveModel(model, str(args.output / "fixed.mjb"))
        if shared is not None:
            os.link(args.output / "fixed.mjb", shared / "fixed.mjb")
            os.link(model_path, shared / "fixed.xml")
    addresses = [int(solver.model.joint(model.joint(i).name).qposadr[0]) for i in range(model.njnt)]
    real = full_poses[:, addresses]
    data = mujoco.MjData(model)
    data.qpos[:] = real[0]
    # Initialize all dependent velocities from the reconstructed log trajectory.
    mujoco.mj_differentiatePos(model, data.qvel, frame_dt, real[0], real[1])
    motor_ids = [model.actuator(n + "_motor").id for n in ("lf0", "lf00", "rf0", "rf00")]
    spring_ids = [model.actuator(s + "_gas_spring_motor").id for s in ("left", "right")]
    row_ids = np.searchsorted(row_times, times, side="right") - 1
    feedback = np.column_stack([left[p + "_feedback_torque_Nm"][row_ids] for p in ("lf", "lr", "rf", "rr")])
    valid = (left["valid_mask"][row_ids].astype(int) & 15) == 15
    for p in ("lf", "lr", "rf", "rr"):
        age = left[p + "_feedback_age_us"][row_ids] + (times - row_times[row_ids]) * 1e6
        valid &= (age >= 0) & (age <= 5000)
    if not valid[0] and not full_trial:
        raise ValueError("Initial torque feedback is stale")
    if not valid[0]:
        feedback[0] = 0.
    for i in range(1, len(times)):
        if not valid[i]:
            feedback[i] = feedback[i - 1]
    matrix = np.empty((len(times), 2, 2, 2))
    for s in range(2):
        for i in range(2):
            for j in range(2):
                matrix[:, s, i, j] = np.interp(times, frame_times, maps[:, s, i, j])
    requested = np.einsum("tsij,tsj->tsi", matrix, feedback.reshape(-1, 2, 2)).reshape(-1, 4)
    limits = model.actuator_ctrlrange[motor_ids]
    applied = np.clip(requested, limits[:, 0], limits[:, 1])
    import warp as wp
    import mujoco_warp as mw
    wp.init()
    started = time.monotonic()
    frames, lengths, slider_forces, radial_forces = [], [], [], []
    with wp.ScopedDevice("cuda:0"):
        gm = mw.put_model(model)
        gd = mw.put_data(model, data, nworld=1, nconmax=16, njmax=128)
        qpos = wp.to_torch(gd.qpos)
        ctrl = wp.to_torch(gd.ctrl)
        lookup = spring.GasSpringLookup(model, "cuda:0", prefix="")
        torque = torch.tensor(applied, dtype=torch.float32, device="cuda:0")
        mw.forward(gm, gd)
        with wp.ScopedCapture() as capture:
            mw.step(gm, gd)
        for step in range(len(times)):
            knee = qpos[:, lookup.knee_addresses]
            force = lookup.force(knee)
            ctrl.zero_()
            ctrl[:, motor_ids] = torque[step]
            ctrl[:, spring_ids] = force
            if step % 10 == 0:
                saved = qpos[0].cpu().numpy().copy()
                if not np.isfinite(saved).all():
                    raise ValueError("GPU replay became nonfinite")
                frames.append(saved)
                length = lookup.geometry(knee)[0]
                lengths.append(length[0].cpu().numpy().copy())
                slider_forces.append(force[0].cpu().numpy().copy())
                radial_forces.append(lookup.radial_force(length)[0].cpu().numpy().copy())
            wp.capture_launch(capture.graph)
        if full_trial:
            # Preserve the final source timestamp; GPU integration resolution is 2 ms.
            knee = qpos[:, lookup.knee_addresses]
            length = lookup.geometry(knee)[0]
            frames.append(qpos[0].cpu().numpy().copy())
            lengths.append(length[0].cpu().numpy().copy())
            slider_forces.append(lookup.force(knee)[0].cpu().numpy().copy())
            radial_forces.append(lookup.radial_force(length)[0].cpu().numpy().copy())
    fitted = np.array(frames)
    display = display_model(model_path, args.output, shared)
    combined = np.zeros((len(real), display.nq))
    for branch, poses in (("log", real), ("fit", fitted)):
        for i in range(model.njnt):
            name = model.joint(i).name
            combined[:, display.joint(branch + "/" + name).qposadr[0]] = poses[:, model.joint(i).qposadr[0]]
    measured_length = np.column_stack([table[s + "_length_m"][frame_rows] for table, s in ((left, "left"), (right, "right"))])
    error_mm = (np.array(lengths) - measured_length) * 1000
    np.savez_compressed(args.output / "replay.npz", time_s=frame_times, qpos=combined,
                        log_qpos=real, fit_qpos=fitted, log_length_m=measured_length,
                        fit_length_m=lengths, slider_force_N=slider_forces, radial_assist_N=radial_forces,
                        log_phase=left["phase"][frame_rows], log_limit_violations=frame_limits,
                        input_time_s=times, mapped_feedback_torque_Nm=applied, feedback_valid=valid)
    report = dict(target_mm=args.target_mm, log_window_s=[float(times[0]), float(times[-1])], frame_dt_s=frame_dt,
                  physics_dt_s=dt, gpu_physics_steps=len(times), optimizer_updates=0,
                  full_trial=full_trial, source_window_s=[float(row_times[0]), float(row_times[-1])],
                  saved_window_s=[float(frame_times[0]), float(frame_times[-1])],
                  log_pose_limit_violation_frames=int(np.count_nonzero(frame_limits)),
                  initial_log_pose_limit_violations=frame_limits[0],
                  source_csv=[p["source_csv"] for p in sources], source_csv_sha256=[p["source_sha256"] for p in sources],
                  spring=spring.parameter_record(), fixed_model_xml_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  input="recorded feedback torque transformed by Cartesian virtual work between H7 and CAD mechanisms",
                  pose_reconstruction="match logged H7 planar wheel position with closed CAD linkage",
                  initialization="first reconstructed pose and first 20ms pose difference for velocity",
                  stale_feedback_hold_steps=int((~valid).sum()), clipped_motor_torque_steps=int(np.any(applied != requested, axis=1).sum()),
                  length_rmse_mm=np.sqrt(np.mean(error_mm ** 2, axis=0)).tolist(),
                  length_max_error_mm=np.max(abs(error_mm), axis=0).tolist(),
                  elapsed_compute_s=time.monotonic() - started,
                  limitations=["fixed level chassis; actual fixture orientation absent", "static lookup with no identified dynamic friction/damping",
                               "open-loop feedback-torque replay; recorded controller is not closed around the simulation",
                               "pose mapping uses H7 wheel geometry; mechanical encoder offsets remain unconfirmed"])
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def prepare_all(args):
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = args.output / "fixtures"
    fixtures.mkdir(exist_ok=True)
    points = json.loads(args.statistics.read_text())["points"]
    targets = sorted({round(p["target_m"] * 1000) for p in points}, reverse=True)
    cases = []
    old_manifest = args.output / "playlist.json"
    previous = json.loads(old_manifest.read_text())["cases"] if old_manifest.exists() else []
    spring = importlib.import_module("ct_mjlab.envs.2027_wheelleg.gas_spring")
    for number, target in enumerate(targets, 1):
        finished = next((c for c in previous if c["target_mm"] == target), None)
        if finished is not None:
            report = json.loads((args.output / finished["folder"] / "report.json").read_text())
            expected_hashes = [p["source_sha256"] for p in points if round(p["target_m"] * 1000) == target]
            if (report["spring"] != spring.parameter_record() or not report.get("full_trial")
                    or set(report["source_csv_sha256"]) != set(expected_hashes)):
                raise ValueError("Completed replay does not match the current input and lookup")
            cases.append(finished)
            continue
        case = copy.copy(args)
        case.output = args.output / f"target_{target}mm"
        retry = 0
        while case.output.exists():
            retry += 1
            case.output = args.output / f"target_{target}mm_retry{retry}"
        case.target_mm, case.full_trial, case.fixtures = target, True, fixtures
        print(f"Full trial {number}/{len(targets)} target {target} mm", flush=True)
        prepare(case)
        report = json.loads((case.output / "report.json").read_text())
        cases.append(dict(target_mm=target, folder=case.output.name,
                          source_window_s=report["source_window_s"],
                          saved_window_s=report["saved_window_s"],
                          length_rmse_mm=report["length_rmse_mm"]))
        manifest = dict(complete=len(cases) == len(targets), expected_trials=len(targets),
                        source_csv_count=len(points), cases=cases,
                        order="actual acquisition order, 330mm down to 140mm")
        (args.output / "playlist.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_replay(folder):
    report = json.loads((folder / "report.json").read_text())
    model = mujoco.MjModel.from_binary_path(str(folder / "display.mjb"))
    with np.load(folder / "replay.npz") as source:
        trace = {k: source[k].copy() for k in source.files}
    return report, model, trace


def serve(args):
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene
    playlist_path = args.output / "playlist.json"
    cases = {}
    case_folders = {}
    if playlist_path.exists():
        playlist = json.loads(playlist_path.read_text())
        if not playlist["complete"]:
            raise ValueError("Playlist preparation is incomplete")
        for number, case in enumerate(playlist["cases"], 1):
            label = f"{number:02d} · {case['target_mm']/10:g} cm · {case['source_window_s'][1]:.3f} s"
            report, case_model, trace = load_replay(args.output / case["folder"])
            if number == 1:
                model = case_model
            cases[label] = (report, trace)
            case_folders[label] = args.output / case["folder"]
    else:
        report, model, trace = load_replay(args.output)
        cases[f"{report['target_mm']/10:g} cm"] = (report, trace)
        case_folders[f"{report['target_mm']/10:g} cm"] = args.output
    labels = list(cases)
    desired_target = playlist.get("initial_target_mm") if playlist_path.exists() else None
    initial_label = next((label for label, value in cases.items() if value[0]["target_mm"] == desired_target), labels[0])
    report, trace = cases[initial_label]
    data = mujoco.MjData(model)
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label=report.get("viewer_title", "2027实测日志与查表模型"))
    server.gui.configure_theme(control_layout="collapsible", control_width="small", dark_mode=True, show_share_button=False)
    model.stat.center[:] = [0., 0., .68]
    scene = MjlabViserScene(server, model, 1)
    scene.camera_tracking_enabled = False
    scene.create_scene_gui(camera_distance=3., camera_azimuth=90., camera_elevation=15., show_debug_viz_control=False)
    server.scene.add_label("/log_label", "实测日志姿态", position=(-.48, 0., 1.02))
    server.scene.add_label("/fit_label", report.get("fit_label", "查表模型 · 实测力矩自由仿真"), position=(.48, 0., 1.02))
    with server.gui.add_folder("同步回放", expand_by_default=True):
        selector = server.gui.add_dropdown("完整试次", options=labels, initial_value=initial_label)
        variant_specs = report.get("replay_variants")
        if variant_specs:
            options = [v["label"] for v in variant_specs]
            variant = server.gui.add_dropdown("驱动输入", options=options, initial_value=options[0])
        else:
            variant = (server.gui.add_dropdown("模型查表", options=("平滑新表", "此前原表"), initial_value="平滑新表")
                       if "qpos_previous" in trace else None)
        playing = server.gui.add_checkbox("播放", initial_value=True)
        slider = server.gui.add_slider(report.get("time_axis_label", "日志时间 / 秒"), min=float(trace["time_s"][0]), max=float(trace["time_s"][-1]),
                                       step=.02, initial_value=float(trace["time_s"][0]))
        status = server.gui.add_markdown("")
        server.gui.add_markdown(report.get("viewer_description", f"共 **{len(cases)} 次双腿同步试验**，按采集顺序连续循环。左侧按日志重建姿态，右侧为MuJoCo Warp GPU自由响应。固定水平机身，使用当前训练查表。"))
    chart = None
    if (case_folders[initial_label] / "signals.png").exists():
        import imageio.v2 as imageio
        with server.gui.add_folder("腿长与负载曲线", expand_by_default=False):
            chart = server.gui.add_image(imageio.imread(case_folders[initial_label] / "signals.png"), label="记录曲线")
    position = float(trace["time_s"][0])
    last_slider, previous = position, time.monotonic()
    selected = initial_label
    (args.output / "viewer.json").write_text(json.dumps(dict(url=f"http://127.0.0.1:{server.get_port()}",
        trials=len(cases), source_csv_count=2*len(cases), auto_advance=True, labels=labels), ensure_ascii=False) + "\n")
    print(f"MuJoCo replay http://127.0.0.1:{server.get_port()}", flush=True)
    try:
        while True:
            now = time.monotonic()
            if selector.value != selected:
                selected = selector.value
                report, trace = cases[selected]
                position = float(trace["time_s"][0])
                slider.min = position
                slider.max = float(trace["time_s"][-1])
                slider.value = position
                last_slider = slider.value
                if chart is not None:
                    chart.image = imageio.imread(case_folders[selected] / "signals.png")
            if slider.value != last_slider:
                position = slider.value
            elif playing.value:
                position += min(now - previous, .1)
                if position > trace["time_s"][-1]:
                    selector.value = labels[(labels.index(selected) + 1) % len(labels)]
                    selected = None
                    previous = now
                    continue
            previous = now
            i = max(0, min(int(np.searchsorted(trace["time_s"], position, side="right") - 1), len(trace["qpos"]) - 1))
            variant_specs = report.get("replay_variants")
            spec = next(v for v in variant_specs if v["label"] == variant.value) if variant_specs else None
            use_previous = variant is not None and variant.value == "此前原表"
            qpos_key = spec["qpos"] if spec else ("qpos_previous" if use_previous else "qpos")
            data.qpos[:] = trace[qpos_key][i]
            mujoco.mj_forward(model, data)
            scene.update_from_arrays(data.xpos[None], data.xmat.reshape(1, model.nbody, 3, 3),
                                     qpos=data.qpos[None], qvel=data.qvel[None], ctrl=data.ctrl[None])
            slider.value = float(trace["time_s"][i])
            last_slider = slider.value
            measured = trace["log_length_m"][i] * 1000
            length_key = spec["length"] if spec else ("previous_length_m" if use_previous else "fit_length_m")
            fitted = trace[length_key][i] * 1000
            phase = int(trace.get("log_phase", np.zeros(len(trace["time_s"])))[i])
            phase_name = {0:"未运行", 1:"预备", 2:"初始保持", 3:"目标保持", 5:"返回后保持", 6:"失败", 7:"收腿过渡", 8:"返回"}.get(phase, str(phase))
            outside = bool(trace.get("log_limit_violations", np.zeros(len(trace["time_s"])))[i])
            warning = "\n\n**该帧日志姿态超出当前模型膝限位，模型响应受限位影响。**" if outside else ""
            if report["clipped_motor_torque_steps"]:
                warning += f"\n\n本次输入有 **{report['clipped_motor_torque_steps']} 个2ms步**触发模型40 N·m限矩。"
            drift_text = ""
            if spec and spec.get("angle"):
                angles = trace[spec["angle"]]
                real_angles = trace["log_swing_rad"]
                angle_drift = (angles[i]-angles[0]+np.pi)%(2*np.pi)-np.pi
                length_drift = (trace[length_key][i]-trace[length_key][0])*1000
                drift_text = (f"\n\n模型腿长漂移 **{length_drift[0]:+.2f} / {length_drift[1]:+.2f} mm**"
                              f"\n\n实机摆角 **{np.rad2deg(real_angles[i,0]):.2f} / {np.rad2deg(real_angles[i,1]):.2f}°**"
                              f"\n\n模型摆角漂移 **{np.rad2deg(angle_drift[0]):+.2f} / {np.rad2deg(angle_drift[1]):+.2f}°**")
            variant_text = f"对照方案 **{variant.value}**\n\n" if variant is not None else ""
            context = report.get("context_description", "")
            torque_text = ""
            if spec and spec.get("torque"):
                torque = trace[spec["torque"]][i]
                real_torque = trace["real_torque_feedback_Nm"][i]
                fmt = lambda values: " / ".join(f"{value:+.1f}" for value in values)
                torque_text = (f"\n\n实机反馈矩（左前/左后/右前/右后） **{fmt(real_torque)} N·m**"
                               f"\n\n{report.get('torque_label', '模型输出矩（日志坐标）')} **{fmt(torque)} N·m**")
            status.content = (f"第 **{labels.index(selected)+1}/{len(labels)}** 次，目标 **{report['target_mm']} mm**\n\n"
                              f"{variant_text}{context}\n\n"
                              f"时间 **{slider.value:.2f}/{trace['time_s'][-1]:.3f} s**，阶段 **{phase_name}**\n\n"
                              f"日志左右腿长 **{measured[0]:.1f} / {measured[1]:.1f} mm**\n\n"
                              f"模型左右腿长 **{fitted[0]:.1f} / {fitted[1]:.1f} mm**\n\n"
                              f"误差 **{fitted[0]-measured[0]:+.1f} / {fitted[1]-measured[1]:+.1f} mm**" + drift_text + torque_text + warning)
            time.sleep(.02)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def render(args):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
    report, model, trace = load_replay(args.output)
    disable_model_sameframe_shortcuts(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 1200, 600
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 1.8, -8., 90.
    camera.lookat[:] = [0., 0., .64]
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 22)
    with mujoco.Renderer(model, width=1200, height=600) as renderer, imageio.get_writer(args.output / "comparison.mp4", fps=50, codec="libx264", quality=8) as writer:
        for i, qpos in enumerate(trace["qpos"]):
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=option)
            image = Image.fromarray(renderer.render().copy())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 1200, 78), fill="#18212b")
            draw.text((16, 5), "实测日志姿态", font=font, fill="#69b4ff")
            draw.text((610, 5), "查表模型 · 实测力矩自由响应", font=font, fill="#ffb56a")
            draw.text((16, 40), f"{report['target_mm']/10:g}cm目标保持段  |  日志 {trace['time_s'][i]:.2f}s  |  正常速度1×", font=font, fill="white")
            real, fitted = trace["log_length_m"][i] * 1000, trace["fit_length_m"][i] * 1000
            draw.rectangle((0, 546, 1200, 600), fill="#18212b")
            draw.text((16, 557), f"左/右腿长  {real[0]:.1f} / {real[1]:.1f} mm", font=font, fill="white")
            draw.text((610, 557), f"左/右腿长  {fitted[0]:.1f} / {fitted[1]:.1f} mm", font=font, fill="white")
            writer.append_data(np.asarray(image))
            if i == 100:
                image.save(args.output / "preview.png")
    print(args.output / "comparison.mp4")


def serve_background(args):
    # A separate session keeps the requested viewer independent of a terminal tool call.
    with (args.output / "viewer-console.txt").open("ab") as stream:
        process = subprocess.Popen(
            [sys.executable, "-m", "scripts.agent.wheelleg_2027.replay_spring_log", "serve",
             "--output", str(args.output.resolve()), "--port", str(args.port)],
            cwd=Path.cwd(), env=os.environ.copy(), stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    (args.output / "viewer-process.json").write_text(json.dumps(dict(pid=process.pid, port=args.port)) + "\n")
    print(json.dumps(dict(pid=process.pid, port=args.port)))


def audit(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    report, _, trace = load_replay(args.output)
    model = mujoco.MjModel.from_binary_path(str(args.output / "fixed.mjb"))
    data = mujoco.MjData(model)
    if not all(np.isfinite(v).all() for v in trace.values()):
        raise ValueError("Nonfinite saved replay")
    np.testing.assert_allclose(trace["log_qpos"][0], trace["fit_qpos"][0], atol=1e-7)
    maximum_gap, first_limit = 0., [None, None]
    for index, pose in enumerate(trace["fit_qpos"]):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        for side_index, (side, prefix) in enumerate((("left", "lf"), ("right", "rf"))):
            for a, b in (("rear_pin1", "front_pin1"), ("rear_pin2", "front_pin2"), ("spring_tip", "gas_spring_lower")):
                gap = np.linalg.norm(data.site(side + "_" + a).xpos - data.site(side + "_" + b).xpos)
                maximum_gap = max(maximum_gap, float(gap))
            knee = model.joint(prefix + "1")
            value = float(data.qpos[knee.qposadr[0]])
            if first_limit[side_index] is None and min(abs(value - knee.range)) < 2e-4:
                first_limit[side_index] = float(trace["time_s"][index])
    audit_report = dict(saved_frames=len(trace["time_s"]), initial_pose_equal=True,
                        saved_arrays_finite=True, sampled_max_closed_loop_gap_mm=maximum_gap * 1000,
                        first_compression_limit_log_time_s=first_limit,
                        length_rmse_mm=report["length_rmse_mm"],
                        scope="50Hz saved-pose audit; limit portions remain in error metrics")
    (args.output / "audit.json").write_text(json.dumps(audit_report, indent=2) + "\n")
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 11, "axes.unicode_minus": False})
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i, (name, color) in enumerate((("左腿", "#3b82f6"), ("右腿", "#e79631"))):
        axes[0].plot(trace["time_s"], trace["log_length_m"][:, i] * 1000, color=color, label=name + "日志")
        axes[0].plot(trace["time_s"], trace["fit_length_m"][:, i] * 1000, "--", color=color, label=name + "模型")
        axes[2].plot(trace["time_s"], trace["radial_assist_N"][:, i], color=color, label=name)
    for i, name in enumerate(("左前", "左后", "右前", "右后")):
        axes[1].plot(trace["input_time_s"], trace["mapped_feedback_torque_Nm"][:, i], label=name, linewidth=1)
    interval = "完整日志" if report.get("full_trial") else "日志保持段"
    axes[0].set(ylabel="实际腿长 / mm", title=f"{report['target_mm']/10:g} cm{interval}与查表模型自由响应")
    axes[1].set(ylabel="映射后输入力矩 / N·m")
    axes[2].set(ylabel="查表径向助力 / N", xlabel="原日志时间 / s")
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend(ncol=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.output / "signals.png", dpi=160)
    print(json.dumps(audit_report, indent=2))


def audit_all(args):
    manifest = json.loads((args.output / "playlist.json").read_text())
    if not manifest["complete"]:
        raise ValueError("Playlist is incomplete")
    csv_hashes, seconds, frames, steps, results = set(), 0., 0, 0, []
    for case in manifest["cases"]:
        child = copy.copy(args)
        child.output = args.output / case["folder"]
        audit(child)
        report, _, trace = load_replay(child.output)
        np.testing.assert_allclose(report["source_window_s"], report["saved_window_s"], atol=1e-9)
        np.testing.assert_allclose(trace["time_s"][[0, -1]], report["source_window_s"], atol=1e-9)
        csv_hashes.update(report["source_csv_sha256"])
        seconds += report["source_window_s"][1] - report["source_window_s"][0]
        frames += len(trace["time_s"])
        steps += report["gpu_physics_steps"]
        results.append(dict(target_mm=report["target_mm"],
                            log_pose_limit_violation_frames=report["log_pose_limit_violation_frames"],
                            length_rmse_mm=report["length_rmse_mm"],
                            phases=sorted(set(trace["log_phase"].astype(int).tolist()))))
    assert len(csv_hashes) == manifest["source_csv_count"] == 40
    assert len(results) == manifest["expected_trials"] == 20
    result = dict(passed=True, scope="source coverage, finite saved states and replay integrity; dynamic errors reported per trial",
                  trials=len(results), unique_source_csv_files=len(csv_hashes),
                  total_source_duration_s=seconds, saved_frames=frames, gpu_physics_steps=steps,
                  all_source_endpoints_preserved=True, optimizer_updates=0, cases=results)
    (args.output / "all-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "prepare-all", "serve", "serve-background", "render", "audit", "audit-all"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--statistics", type=Path)
    parser.add_argument("--target-mm", type=int, default=220)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--port", type=int, default=8098)
    args = parser.parse_args()
    {"prepare": prepare, "prepare-all": prepare_all, "serve": serve, "serve-background": serve_background, "render": render,
     "audit": audit, "audit-all": audit_all}[args.mode](args)


if __name__ == "__main__":
    main()
