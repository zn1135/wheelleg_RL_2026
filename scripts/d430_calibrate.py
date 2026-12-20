#!/usr/bin/env python3
"""Intel RealSense D430 标定与仿真退化拟合工具。

适配 7x6 对称圆点标定板（center_distance_mm = 10），不依赖工业相机或云台驱动。
默认参数：
  - 分辨率/帧率: 848x480 @ 30 FPS（可由 --width/--height/--fps 修改）
  - 标定板: pattern_cols=7, pattern_rows=6, center_distance_mm=10.0
  - 输出目录: artifacts/d430_calibration/

常用命令：
  # 1. 查看并导出 D430 出厂内参/基线/固件信息
  python scripts/d430_calibrate.py info

  # 2. 用圆点标定板复核左红外内参（自动关散斑避免干扰圆点检测）
  python scripts/d430_calibrate.py intrinsics

  # 3. 采集深度噪声、偏差与空洞率，拟合 sigma_z(Z) = a*Z^2 + b*Z + c
  #    支持标定板近距真值(SPACE) + 白墙卷尺中远距(W)
  python scripts/d430_calibrate.py depth

  # 4. 装车后静态标定 6-DoF 外参（输出相机相对标定板/底盘的位姿）
  python scripts/d430_calibrate.py extrinsics --board-in-base 0.60,0.0,0.0,0,0,0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

DEFAULT_OUT_DIR = Path("artifacts/d430_calibration")


def require_deps(need_rs: bool = True, need_cv: bool = True):
    missing = []
    np_mod = cv2_mod = rs_mod = None
    try:
        import numpy as np_mod
    except ImportError:
        missing.append("numpy")
    if need_cv:
        try:
            import cv2 as cv2_mod
        except ImportError:
            missing.append("opencv-python")
    if need_rs:
        try:
            import pyrealsense2 as rs_mod
        except ImportError:
            missing.append("pyrealsense2")
    if missing:
        print(
            f"[错误] 缺少依赖: {', '.join(missing)}\n"
            "建议在独立虚拟环境中安装（不要装进 mjlab_training/.venv）：\n"
            "  python3 -m venv .venv_d430\n"
            "  .venv_d430/bin/pip install numpy opencv-python pyrealsense2\n"
            "  .venv_d430/bin/python scripts/d430_calibrate.py info",
            file=sys.stderr,
        )
        sys.exit(1)
    return np_mod, cv2_mod, rs_mod


def make_object_points(np, cols: int, rows: int, dist_mm: float):
    obj = np.zeros((rows * cols, 3), dtype=np.float32)
    idx = 0
    for r in range(rows):
        for c in range(cols):
            obj[idx, 0] = c * dist_mm
            obj[idx, 1] = r * dist_mm
            obj[idx, 2] = 0.0
            idx += 1
    return obj


def make_blob_detector(cv2):
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 10
    params.maxThreshold = 220
    params.filterByArea = True
    params.minArea = 6
    params.maxArea = 4000
    params.filterByCircularity = True
    params.minCircularity = 0.55
    params.filterByConvexity = True
    params.minConvexity = 0.7
    params.filterByInertia = True
    params.minInertiaRatio = 0.35
    params.filterByColor = True
    params.blobColor = 0
    return cv2.SimpleBlobDetector_create(params)


def detect_circle_grid(cv2, gray, pattern_size, blob_detector):
    flags = cv2.CALIB_CB_SYMMETRIC_GRID
    ok, centers = cv2.findCirclesGrid(gray, pattern_size, flags=flags, blobDetector=blob_detector)
    if not ok:
        ok, centers = cv2.findCirclesGrid(
            gray, pattern_size, flags=flags | cv2.CALIB_CB_CLUSTERING, blobDetector=blob_detector
        )
    return ok, centers


def set_emitter(depth_sensor, rs, enabled: bool):
    if depth_sensor.supports(rs.option.emitter_enabled):
        depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if enabled else 0.0)


def start_pipeline(rs, width: int, height: int, fps: int, enable_depth: bool = True, enable_ir: bool = True):
    pipeline = rs.pipeline()
    config = rs.config()
    if enable_ir:
        config.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, fps)
        config.enable_stream(rs.stream.infrared, 2, width, height, rs.format.y8, fps)
    if enable_depth:
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = pipeline.start(config)
    device = profile.get_device()
    depth_sensor = device.first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    return pipeline, profile, device, depth_sensor, depth_scale


def intrinsics_to_dict(intr):
    return {
        "width": int(intr.width),
        "height": int(intr.height),
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "ppx": float(intr.ppx),
        "ppy": float(intr.ppy),
        "model": str(intr.model),
        "coeffs": [float(c) for c in intr.coeffs],
        "hfov_deg": float(2.0 * math.degrees(math.atan(intr.width / (2.0 * intr.fx)))),
        "vfov_deg": float(2.0 * math.degrees(math.atan(intr.height / (2.0 * intr.fy)))),
    }


def factory_K_D(np, intr):
    K = np.array(
        [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    D = np.array(intr.coeffs[:5], dtype=np.float64).reshape(-1, 1)
    return K, D


def wait_ir_and_depth(pipeline, n_skip: int = 0):
    frames = None
    for _ in range(max(1, n_skip + 1)):
        frames = pipeline.wait_for_frames(5000)
    return frames


def fit_plane_ls(np, pts):
    """Fit plane z = a*x + b*y + c (camera optical frame, meters)."""
    X = pts[:, 0]
    Y = pts[:, 1]
    Z = pts[:, 2]
    A = np.column_stack([X, Y, np.ones_like(X)])
    coef, _, _, _ = np.linalg.lstsq(A, Z, rcond=None)
    pred = A @ coef
    res = Z - pred
    rms = float(np.sqrt(np.mean(res ** 2)))
    return coef, res, rms


def rot_to_rpy_deg(np, R):
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def rpy_deg_to_rot(np, roll_d: float, pitch_d: float, yaw_d: float):
    r, p, y = map(math.radians, (roll_d, pitch_d, yaw_d))
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[已保存] {path}")


def cmd_info(args):
    np, _, rs = require_deps(need_rs=True, need_cv=False)
    pipeline, profile, device, _, depth_scale = start_pipeline(
        rs, args.width, args.height, args.fps, enable_depth=True, enable_ir=True
    )
    try:
        ir1_p = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir2_p = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        dep_p = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        ext_12 = ir1_p.get_extrinsics_to(ir2_p)
        baseline_m = float(np.linalg.norm(ext_12.translation))
        info = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "device": {
                "name": device.get_info(rs.camera_info.name),
                "serial": device.get_info(rs.camera_info.serial_number),
                "firmware": device.get_info(rs.camera_info.firmware_version),
                "usb_type": device.get_info(rs.camera_info.usb_type_descriptor),
            },
            "depth_scale_m_per_unit": float(depth_scale),
            "stereo_baseline_m": baseline_m,
            "intrinsics": {
                "ir1_left": intrinsics_to_dict(ir1_p.get_intrinsics()),
                "ir2_right": intrinsics_to_dict(ir2_p.get_intrinsics()),
                "depth": intrinsics_to_dict(dep_p.get_intrinsics()),
            },
        }
        print(json.dumps(info, indent=2, ensure_ascii=False))
        save_json(Path(args.out_dir) / "factory_info.json", info)
    finally:
        pipeline.stop()


def cmd_intrinsics(args):
    np, cv2, rs = require_deps(need_rs=True, need_cv=True)
    pattern_size = (args.cols, args.rows)
    obj_pts_template = make_object_points(np, args.cols, args.rows, args.center_distance_mm)
    blob_detector = make_blob_detector(cv2)

    pipeline, profile, device, depth_sensor, _ = start_pipeline(
        rs, args.width, args.height, args.fps, enable_depth=True, enable_ir=True
    )
    ir1_p = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    factory_intr = intrinsics_to_dict(ir1_p.get_intrinsics())

    # 标定内参时关闭散斑，避免激光点干扰圆点识别
    set_emitter(depth_sensor, rs, False)
    obj_points = []
    img_points = []
    img_size = (args.width, args.height)

    print(
        f"\n[内参标定] 标定板: {args.cols}x{args.rows}, 圆心距: {args.center_distance_mm} mm\n"
        "  已自动关闭红外散斑。请在不同角度/位置/距离（建议 0.30~0.60 m）移动标定板。\n"
        "  操作: [SPACE] 采样当前帧 | [U] 撤销上一帧 | [C/ENTER] 开始标定 | [Q/ESC] 退出\n"
    )

    try:
        while True:
            frames = pipeline.wait_for_frames(5000)
            ir_frame = frames.get_infrared_frame(1)
            if not ir_frame:
                continue
            gray = np.asanyarray(ir_frame.get_data())
            ok, centers = detect_circle_grid(cv2, gray, pattern_size, blob_detector)
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if ok:
                cv2.drawChessboardCorners(vis, pattern_size, centers, ok)
            status_color = (0, 230, 118) if ok else (0, 100, 255)
            cv2.putText(
                vis,
                f"Detected: {'YES' if ok else 'NO'} | Samples: {len(obj_points)} (need >= 10)",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                status_color,
                2,
            )
            cv2.putText(
                vis,
                "SPACE: capture | U: undo | C: calibrate | Q: quit",
                (16, vis.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (230, 230, 230),
                1,
            )
            cv2.imshow("D430 IR Intrinsics Calibration", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("已取消。")
                return
            elif key == ord(" ") and ok:
                obj_points.append(obj_pts_template.copy())
                img_points.append(centers.copy())
                print(f"  [采样 #{len(obj_points)}] 成功")
            elif key == ord("u") and obj_points:
                obj_points.pop()
                img_points.pop()
                print(f"  [撤销] 当前剩余 {len(obj_points)} 帧")
            elif key in (ord("c"), 13):
                if len(obj_points) < 8:
                    print(f"  [提示] 当前只有 {len(obj_points)} 帧，建议至少采 10~20 帧。")
                    continue
                break
    finally:
        set_emitter(depth_sensor, rs, True)
        pipeline.stop()
        cv2.destroyAllWindows()

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-12)
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None, flags=cv2.CALIB_FIX_K3, criteria=criteria
    )
    err_sum = 0.0
    total_pts = 0
    for op, ip, rv, tv in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, D)
        err_sum += float(np.sum(np.linalg.norm(ip - proj, axis=2)))
        total_pts += len(op)
    mean_reproj = err_sum / max(1, total_pts)

    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "serial": device.get_info(rs.camera_info.serial_number),
        "board": {"cols": args.cols, "rows": args.rows, "center_distance_mm": args.center_distance_mm},
        "num_samples": len(obj_points),
        "image_size": [img_size[0], img_size[1]],
        "rms_reproj_error_px": float(rms),
        "mean_reproj_error_px": float(mean_reproj),
        "camera_matrix": K.reshape(-1).tolist(),
        "distort_coeffs": D.reshape(-1).tolist(),
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "ppx": float(K[0, 2]),
        "ppy": float(K[1, 2]),
        "factory_ir1_intrinsics": factory_intr,
    }
    print("\n=== 内参标定结果 ===")
    print(f"重投影误差: mean={mean_reproj:.4f} px, rms={rms:.4f} px")
    print(
        f"实标: fx={K[0,0]:.2f}, fy={K[1,1]:.2f}, cx={K[0,2]:.2f}, cy={K[1,2]:.2f}\n"
        f"出厂: fx={factory_intr['fx']:.2f}, fy={factory_intr['fy']:.2f}, "
        f"cx={factory_intr['ppx']:.2f}, cy={factory_intr['ppy']:.2f}"
    )
    print(f"camera_matrix: {result['camera_matrix']}")
    print(f"distort_coeffs: {result['distort_coeffs']}")
    save_json(Path(args.out_dir) / "intrinsics.json", result)


def analyze_depth_stack(np, depth_stack, depth_scale: float, fx: float, fy: float, cx: float, cy: float, roi_slice, z_gt_plane=None, z_true_wall_m: Optional[float] = None):
    """统计一组深度帧的空间平面 RMS、时域噪声、偏差与空洞率。"""
    y0, y1, x0, x1 = roi_slice
    roi_m = depth_stack[:, y0:y1, x0:x1].astype(np.float64) * depth_scale
    valid_mask = roi_m > 0.05
    fill_rate = float(np.mean(valid_mask))

    # 时域标准差（仅统计有效帧数 >= 50% 的像素）
    valid_cnt = np.sum(valid_mask, axis=0)
    min_cnt = max(5, depth_stack.shape[0] // 2)
    keep = valid_cnt >= min_cnt
    if np.any(keep):
        masked = np.where(valid_mask, roi_m, np.nan)
        t_std_map = np.nanstd(masked, axis=0)
        temporal_std_m = float(np.nanmedian(t_std_map[keep]))
    else:
        temporal_std_m = float("nan")

    # 最后一帧做空间平面拟合
    last = roi_m[-1]
    ys, xs = np.nonzero(last > 0.05)
    if len(xs) < 30:
        return None
    zs = last[ys, xs]
    z_med = float(np.median(zs))
    inlier = np.abs(zs - z_med) < max(0.08, 0.15 * z_med)
    ys, xs, zs = ys[inlier] + y0, xs[inlier] + x0, zs[inlier]
    if len(zs) < 30:
        return None
    X = (xs - cx) * zs / fx
    Y = (ys - cy) * zs / fy
    pts = np.column_stack([X, Y, zs])
    coef, res, spatial_rms_m = fit_plane_ls(np, pts)
    # 估算板面/墙面入射角
    normal = np.array([-coef[0], -coef[1], 1.0], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    incidence_deg = float(math.degrees(math.acos(np.clip(abs(normal[2]), 0.0, 1.0))))

    out = {
        "measured_z_med_m": z_med,
        "fill_rate": fill_rate,
        "hole_rate": 1.0 - fill_rate,
        "spatial_rms_m": spatial_rms_m,
        "temporal_std_m": temporal_std_m,
        "incidence_deg": incidence_deg,
        "num_frames": int(depth_stack.shape[0]),
    }

    if z_gt_plane is not None:
        # z_gt_plane = (n_vec, d_val) where n^T * P = d  =>  for pixel ray r=[(x-cx)/fx, (y-cy)/fy, 1], Z = d / (n^T r)
        n_vec, d_val = z_gt_plane
        rx = (xs - cx) / fx
        ry = (ys - cy) / fy
        denom = n_vec[0] * rx + n_vec[1] * ry + n_vec[2]
        good = np.abs(denom) > 1e-4
        z_gt = d_val / denom[good]
        err = zs[good] - z_gt
        out["gt_source"] = "circle_board_pnp"
        out["gt_z_med_m"] = float(np.median(z_gt))
        out["bias_m"] = float(np.median(err))
        out["mae_m"] = float(np.mean(np.abs(err)))
    elif z_true_wall_m is not None:
        out["gt_source"] = "manual_wall_distance"
        out["gt_z_med_m"] = float(z_true_wall_m)
        out["bias_m"] = float(z_med - z_true_wall_m)
        out["mae_m"] = float(abs(z_med - z_true_wall_m))
    return out


def fit_quadratic_noise(np, samples):
    """拟合 sigma_z(Z) = a*Z^2 + b*Z + c（单位：米）。"""
    valid = [s for s in samples if np.isfinite(s["spatial_rms_m"]) and s["measured_z_med_m"] > 0.1]
    if len(valid) < 3:
        return None
    zs = np.array([s["measured_z_med_m"] for s in valid], dtype=np.float64)
    sigs = np.array([s["spatial_rms_m"] for s in valid], dtype=np.float64)
    # 最小二乘: [Z^2, Z, 1]
    A = np.column_stack([zs ** 2, zs, np.ones_like(zs)])
    coef, _, _, _ = np.linalg.lstsq(A, sigs, rcond=None)
    pred = A @ coef
    fit_rmse = float(np.sqrt(np.mean((sigs - pred) ** 2)))
    return {
        "formula": "sigma_z(Z) = a*Z^2 + b*Z + c (meters)",
        "a": float(coef[0]),
        "b": float(coef[1]),
        "c": float(coef[2]),
        "fit_rmse_m": fit_rmse,
        "num_points": len(valid),
    }


def cmd_depth(args):
    np, cv2, rs = require_deps(need_rs=True, need_cv=True)
    pattern_size = (args.cols, args.rows)
    obj_pts_template = make_object_points(np, args.cols, args.rows, args.center_distance_mm)
    blob_detector = make_blob_detector(cv2)

    pipeline, profile, device, depth_sensor, depth_scale = start_pipeline(
        rs, args.width, args.height, args.fps, enable_depth=True, enable_ir=True
    )
    ir1_intr = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile().get_intrinsics()
    dep_intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    K, D = factory_K_D(np, ir1_intr)

    # 若存在已标定的 intrinsics.json 且分辨率一致，优先使用
    intr_path = Path(args.out_dir) / "intrinsics.json"
    if intr_path.exists():
        saved = json.loads(intr_path.read_text(encoding="utf-8"))
        if saved.get("image_size") == [args.width, args.height]:
            K = np.array(saved["camera_matrix"], dtype=np.float64).reshape(3, 3)
            D = np.array(saved["distort_coeffs"], dtype=np.float64).reshape(-1, 1)
            print(f"[信息] 已加载复核内参: {intr_path}")

    set_emitter(depth_sensor, rs, True)
    samples = []
    roi_w, roi_h = min(240, args.width // 2), min(160, args.height // 2)
    cx_i, cy_i = args.width // 2, args.height // 2
    wall_roi = (cy_i - roi_h // 2, cy_i + roi_h // 2, cx_i - roi_w // 2, cx_i + roi_w // 2)

    print(
        f"\n[深度噪声与偏差拟合] 分辨率: {args.width}x{args.height} @ {args.fps} FPS\n"
        "  操作:\n"
        "    [SPACE] 标定板模式（0.3~0.6m）：自动关散斑做 PnP 真值，再开散斑采深度帧\n"
        "    [W]     白墙模式（0.4~2.5m）：采中心框深度帧，可在终端输入卷尺实测距离(m)\n"
        "    [F]     完成并拟合 sigma_z(Z) = a*Z^2 + b*Z + c，保存 d430_profile.json\n"
        "    [Q/ESC] 退出\n"
    )

    try:
        while True:
            frames = pipeline.wait_for_frames(5000)
            dep_f = frames.get_depth_frame()
            ir_f = frames.get_infrared_frame(1)
            if not dep_f or not ir_f:
                continue
            dep = np.asanyarray(dep_f.get_data())
            gray = np.asanyarray(ir_f.get_data())
            dep_vis = cv2.applyColorMap(
                cv2.convertScaleAbs(dep, alpha=255.0 / 3000.0), cv2.COLORMAP_JET
            )
            y0, y1, x0, x1 = wall_roi
            cv2.rectangle(dep_vis, (x0, y0), (x1, y1), (255, 255, 255), 2)
            cv2.putText(
                dep_vis,
                f"Samples: {len(samples)} | SPACE: board | W: wall | F: fit | Q: quit",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
            )
            ir_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            both = np.hstack([
                cv2.resize(ir_vis, (args.width // 2, args.height // 2)),
                cv2.resize(dep_vis, (args.width // 2, args.height // 2)),
            ])
            cv2.imshow("D430 Depth Fitting (Left: IR, Right: Depth)", both)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                print("已取消。")
                return
            elif key == ord(" "):
                print("  [标定板采样] 正在关闭散斑识别圆点...")
                set_emitter(depth_sensor, rs, False)
                frames_off = wait_ir_and_depth(pipeline, n_skip=8)
                ir_off = np.asanyarray(frames_off.get_infrared_frame(1).get_data())
                ok, centers = detect_circle_grid(cv2, ir_off, pattern_size, blob_detector)
                if not ok:
                    print("  [失败] 未检测到标定板圆点（确保在 0.3~0.6m 且无强反光）。")
                    set_emitter(depth_sensor, rs, True)
                    continue
                ok_pnp, rvec, tvec = cv2.solvePnP(
                    obj_pts_template, centers, K, D, flags=cv2.SOLVEPNP_IPPE
                )
                if not ok_pnp:
                    print("  [失败] solvePnP 求解失败。")
                    set_emitter(depth_sensor, rs, True)
                    continue
                R_b2c, _ = cv2.Rodrigues(rvec)
                t_b2c_m = tvec.reshape(3) / 1000.0
                n_vec = R_b2c[:, 2]
                d_val = float(np.dot(n_vec, t_b2c_m))

                # 取标定板角点包围盒作为 ROI（略微内缩避开边缘飞点）
                pts2d = centers.reshape(-1, 2)
                bx0 = max(0, int(np.min(pts2d[:, 0])) + 4)
                bx1 = min(args.width, int(np.max(pts2d[:, 0])) - 4)
                by0 = max(0, int(np.min(pts2d[:, 1])) + 4)
                by1 = min(args.height, int(np.max(pts2d[:, 1])) - 4)
                if bx1 - bx0 < 20 or by1 - by0 < 20:
                    print("  [失败] 标定板像素区域太小，请靠近到 0.3~0.6m。")
                    set_emitter(depth_sensor, rs, True)
                    continue

                print(f"  [标定板采样] 正在打开散斑采集 {args.frames} 帧深度...")
                set_emitter(depth_sensor, rs, True)
                wait_ir_and_depth(pipeline, n_skip=10)
                stack = np.stack(
                    [np.asanyarray(pipeline.wait_for_frames(5000).get_depth_frame().get_data()) for _ in range(args.frames)],
                    axis=0,
                )
                st = analyze_depth_stack(
                    np, stack, depth_scale, dep_intr.fx, dep_intr.fy, dep_intr.ppx, dep_intr.ppy,
                    (by0, by1, bx0, bx1), z_gt_plane=(n_vec, d_val),
                )
                if st:
                    samples.append(st)
                    print(
                        f"  [#{len(samples)} 板] Z_meas={st['measured_z_med_m']:.3f}m, "
                        f"Z_gt={st['gt_z_med_m']:.3f}m, bias={st['bias_m']*1000:+.1f}mm, "
                        f"RMS={st['spatial_rms_m']*1000:.2f}mm, t_std={st['temporal_std_m']*1000:.2f}mm, "
                        f"fill={st['fill_rate']*100:.1f}%, angle={st['incidence_deg']:.1f}deg"
                    )
            elif key == ord("w"):
                print(f"  [白墙采样] 正在采集中心 ROI {args.frames} 帧深度...")
                stack = np.stack(
                    [np.asanyarray(pipeline.wait_for_frames(5000).get_depth_frame().get_data()) for _ in range(args.frames)],
                    axis=0,
                )
                z_true = None
                raw = input("  请输入卷尺实测距离(米)，直接回车跳过真值偏差: ").strip()
                if raw:
                    try:
                        z_true = float(raw)
                    except ValueError:
                        print("  [提示] 输入无效，跳过真值偏差。")
                st = analyze_depth_stack(
                    np, stack, depth_scale, dep_intr.fx, dep_intr.fy, dep_intr.ppx, dep_intr.ppy,
                    wall_roi, z_true_wall_m=z_true,
                )
                if st:
                    samples.append(st)
                    bias_str = f", bias={st['bias_m']*1000:+.1f}mm" if "bias_m" in st else ""
                    print(
                        f"  [#{len(samples)} 墙] Z_meas={st['measured_z_med_m']:.3f}m{bias_str}, "
                        f"RMS={st['spatial_rms_m']*1000:.2f}mm, t_std={st['temporal_std_m']*1000:.2f}mm, "
                        f"fill={st['fill_rate']*100:.1f}%, angle={st['incidence_deg']:.1f}deg"
                    )
            elif key == ord("f"):
                if not samples:
                    print("  [提示] 还没有采集任何样本。")
                    continue
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    noise_fit = fit_quadratic_noise(np, samples)
    biases = [s["bias_m"] for s in samples if "bias_m" in s]
    holes = [s["hole_rate"] for s in samples]
    profile_out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "serial": device.get_info(rs.camera_info.serial_number),
        "firmware": device.get_info(rs.camera_info.firmware_version),
        "resolution": [args.width, args.height],
        "fps": args.fps,
        "depth_scale_m_per_unit": float(depth_scale),
        "intrinsics_depth": intrinsics_to_dict(dep_intr),
        "noise_model_quadratic": noise_fit,
        "summary": {
            "num_samples": len(samples),
            "mean_hole_rate": float(np.mean(holes)),
            "median_bias_m": float(np.median(biases)) if biases else None,
            "z_min_observed_m": float(min(s["measured_z_med_m"] for s in samples)),
            "z_max_observed_m": float(max(s["measured_z_med_m"] for s in samples)),
        },
        "samples": samples,
    }
    print("\n=== D430 仿真拟合参数汇总 ===")
    if noise_fit:
        print(
            f"噪声曲线: sigma_z(Z) = {noise_fit['a']:.5f}*Z^2 + {noise_fit['b']:.5f}*Z + {noise_fit['c']:.5f} m "
            f"(fit RMSE={noise_fit['fit_rmse_m']*1000:.2f} mm)"
        )
    else:
        print("样本少于 3 个，未拟合二次噪声曲线（建议至少采 3~5 个不同距离）。")
    print(f"平均空洞率: {profile_out['summary']['mean_hole_rate']*100:.2f}%")
    if biases:
        print(f"中位测距偏差: {profile_out['summary']['median_bias_m']*1000:+.1f} mm")
    save_json(Path(args.out_dir) / "d430_profile.json", profile_out)


def cmd_extrinsics(args):
    np, cv2, rs = require_deps(need_rs=True, need_cv=True)
    pattern_size = (args.cols, args.rows)
    obj_pts_template = make_object_points(np, args.cols, args.rows, args.center_distance_mm)
    blob_detector = make_blob_detector(cv2)

    pipeline, profile, device, depth_sensor, _ = start_pipeline(
        rs, args.width, args.height, args.fps, enable_depth=True, enable_ir=True
    )
    ir1_intr = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile().get_intrinsics()
    K, D = factory_K_D(np, ir1_intr)
    intr_path = Path(args.out_dir) / "intrinsics.json"
    if intr_path.exists():
        saved = json.loads(intr_path.read_text(encoding="utf-8"))
        if saved.get("image_size") == [args.width, args.height]:
            K = np.array(saved["camera_matrix"], dtype=np.float64).reshape(3, 3)
            D = np.array(saved["distort_coeffs"], dtype=np.float64).reshape(-1, 1)
            print(f"[信息] 已加载复核内参: {intr_path}")

    set_emitter(depth_sensor, rs, False)
    print(
        f"\n[装车外参标定] 标定板: {args.cols}x{args.rows}, 圆心距: {args.center_distance_mm} mm\n"
        "  已自动关闭散斑。请将标定板固定在底盘前方已知位置，按 [SPACE] 求解，[Q/ESC] 退出。\n"
    )
    best = None
    try:
        while True:
            frames = pipeline.wait_for_frames(5000)
            ir_f = frames.get_infrared_frame(1)
            if not ir_f:
                continue
            gray = np.asanyarray(ir_f.get_data())
            ok, centers = detect_circle_grid(cv2, gray, pattern_size, blob_detector)
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if ok:
                cv2.drawChessboardCorners(vis, pattern_size, centers, ok)
            cv2.putText(
                vis,
                f"Board: {'YES' if ok else 'NO'} | SPACE: solve | Q: quit",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 230, 118) if ok else (0, 100, 255),
                2,
            )
            cv2.imshow("D430 Extrinsics Calibration", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return
            elif key == ord(" ") and ok:
                ok_pnp, rvec, tvec = cv2.solvePnP(
                    obj_pts_template, centers, K, D, flags=cv2.SOLVEPNP_IPPE
                )
                if not ok_pnp:
                    print("  [失败] solvePnP 求解失败。")
                    continue
                R_b2c, _ = cv2.Rodrigues(rvec)
                t_b2c = tvec.reshape(3) / 1000.0
                T_b2c = np.eye(4, dtype=np.float64)
                T_b2c[:3, :3] = R_b2c
                T_b2c[:3, 3] = t_b2c
                T_c2b = np.linalg.inv(T_b2c)
                best = (T_b2c, T_c2b)
                break
    finally:
        set_emitter(depth_sensor, rs, True)
        pipeline.stop()
        cv2.destroyAllWindows()

    T_b2c, T_c2b = best
    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "serial": device.get_info(rs.camera_info.serial_number),
        "T_board_to_cam_optical": T_b2c.tolist(),
        "T_cam_optical_to_board": T_c2b.tolist(),
        "cam_in_board_pos_m": T_c2b[:3, 3].tolist(),
        "cam_in_board_rpy_deg": rot_to_rpy_deg(np, T_c2b[:3, :3]),
    }
    print("\n=== 外参标定结果 ===")
    print(f"相机光心在标定板系下位置 (m): {[round(x, 4) for x in result['cam_in_board_pos_m']]}")
    print(f"相机姿态在标定板系下 RPY (deg): {[round(x, 2) for x in result['cam_in_board_rpy_deg']]}")

    if args.board_in_base:
        vals = [float(v) for v in args.board_in_base.split(",")]
        if len(vals) != 6:
            print("[警告] --board-in-base 格式应为 x,y,z,roll_deg,pitch_deg,yaw_deg，已跳过底盘变换。")
        else:
            T_b2base = np.eye(4, dtype=np.float64)
            T_b2base[:3, :3] = rpy_deg_to_rot(np, vals[3], vals[4], vals[5])
            T_b2base[:3, 3] = vals[:3]
            T_c2base = T_b2base @ T_c2b
            result["board_in_base_input"] = vals
            result["T_cam_optical_to_base_link"] = T_c2base.tolist()
            result["cam_in_base_pos_m"] = T_c2base[:3, 3].tolist()
            result["cam_in_base_rpy_deg"] = rot_to_rpy_deg(np, T_c2base[:3, :3])
            print(f"相机光心在 base_link 下位置 (m): {[round(x, 4) for x in result['cam_in_base_pos_m']]}")
            print(f"相机姿态在 base_link 下 RPY (deg): {[round(x, 2) for x in result['cam_in_base_rpy_deg']]}")

    save_json(Path(args.out_dir) / "extrinsics.json", result)


def main():
    p = argparse.ArgumentParser(description="RealSense D430 标定与仿真退化拟合工具")
    p.add_argument("--width", type=int, default=848)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--cols", type=int, default=7, help="标定板列数 (默认 7)")
    p.add_argument("--rows", type=int, default=6, help="标定板行数 (默认 6)")
    p.add_argument("--center-distance-mm", type=float, default=10.0, help="圆心距 mm (默认 10.0)")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))

    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="读取并导出 D430 出厂内参/基线")
    sub.add_parser("intrinsics", help="使用圆点标定板复核左红外内参")
    pd = sub.add_parser("depth", help="采集深度噪声/偏差/空洞并拟合二次噪声曲线")
    pd.add_argument("--frames", type=int, default=60, help="每个位置采集的深度帧数")
    pe = sub.add_parser("extrinsics", help="装车后静态标定 6-DoF 外参")
    pe.add_argument(
        "--board-in-base",
        type=str,
        default="",
        help="标定板原点在 base_link 下的位姿: x,y,z,roll_deg,pitch_deg,yaw_deg",
    )

    args = p.parse_args()
    {"info": cmd_info, "intrinsics": cmd_intrinsics, "depth": cmd_depth, "extrinsics": cmd_extrinsics}[args.cmd](args)


if __name__ == "__main__":
    main()
