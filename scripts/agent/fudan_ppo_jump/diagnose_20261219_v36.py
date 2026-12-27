"""Read-only diagnostics for 2026-12-19 Jump v8 6500 v36 (output_scale=0.9) handoff package.

Run from repo root:
PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python \
    scripts/agent/fudan_ppo_jump/diagnose_20261219_v36.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

OUT = Path("artifacts/fudan_ppo_jump/20261219-v8-6500-v36-diag")
PKG = OUT / "extracted/handoff_v36_0.9_success_20261219"
FULL = OUT / "full_session/session-30e22918c6214ec38b8711b3e9aea05e"
ONNX_PATH = Path("exports/fudan_ppo_jump/20261218-v8-short-delay-6500/policy.onnx")
EXPECTED_ONNX_SHA = "e8238486635a4ca61f51fe1c9902c241a957108977ff653f3c484209335b096e"
STAGE2_1217 = Path("artifacts/fudan_ppo_jump/20261217-real40nm-jump-step-diag/stage2_real_diag.json")
HIPS = ("LF", "LB", "RF", "RB")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def detect_phases(t_ms: np.ndarray, fn_mean: np.ndarray) -> tuple[float | None, float | None]:
    """Same rule as 12-17: FN_mean < 35 N for 30 ms (6 PD ticks) -> takeoff;
    then FN_mean > 35 N for 50 ms (10 PD ticks) -> landing.
    """
    air_idx = None
    run = 0
    for i, val in enumerate(fn_mean):
        if val < 35.0:
            run += 1
            if run == 6:  # 30 ms at 5 ms PD cadence
                air_idx = i
                break
        else:
            run = 0
    if air_idx is None:
        return None, None
    land_idx = None
    run = 0
    for i in range(air_idx + 1, len(fn_mean)):
        if fn_mean[i] > 35.0:
            run += 1
            if run == 10:  # 50 ms at 5 ms PD cadence
                land_idx = i
                break
        else:
            run = 0
    return float(t_ms[air_idx]), float(t_ms[land_idx]) if land_idx is not None else None


def leg_metrics_calc(t_ms: np.ndarray, left_mm: np.ndarray, right_mm: np.ndarray,
                     air_ms: float, land_ms: float) -> dict[str, float]:
    """Exact copy of 12-17 tools/leg_metrics.py calc()."""
    ix = np.flatnonzero((t_ms >= air_ms - 0.01) & (t_ms <= land_ms - 50.0 + 0.01))
    both = np.maximum(left_mm, right_mm)
    k = ix[np.argmin(both[ix])]
    ib = np.flatnonzero(t_ms <= air_ms + 10.0)
    avg = 0.5 * (left_mm + right_mm)
    ext = ib[np.argmax(avg[ib])]
    li = ix[np.argmin(left_mm[ix])]
    ri = ix[np.argmin(right_mm[ix])]
    preland_idx = int(np.argmin(np.abs(t_ms - (land_ms - 50.0))))

    def longest(limit: float) -> float:
        r = np.flatnonzero(np.diff(np.r_[False, both[ix] <= limit, False].astype(int))).reshape(-1, 2)
        return float(max([0] + [5 * (b - a) for a, b in r]))

    return {
        "tuck_ms": float(t_ms[k]),
        "ext_ms": float(t_ms[ext]),
        "extension_mm": float(avg[ext]),
        "L_mm": float(left_mm[k]),
        "R_mm": float(right_mm[k]),
        "both_mm": float(both[k]),
        "gap_mm": float(abs(left_mm[k] - right_mm[k])),
        "lag_ms": float(abs(t_ms[li] - t_ms[ri])),
        "shrink_mm": float(avg[ext] - avg[k]),
        "longest180_ms": longest(180.0),
        "both170_ms": float(5 * np.sum(both[ix] <= 170.0)),
        "both160_ms": float(5 * np.sum(both[ix] <= 160.0)),
        "preland_avg_mm": float(avg[preland_idx]),
        "air_ms": float(air_ms),
        "land_ms": float(land_ms),
        "air_to_land_ms": float(land_ms - air_ms),
        "initial_L_mm": float(left_mm[0]),
        "initial_R_mm": float(right_mm[0]),
        "initial_avg_mm": float(avg[0]),
    }


def xcorr_lag_and_rmse(req: np.ndarray, fb: np.ndarray, max_shift: int = 10) -> dict[str, Any]:
    """Normalized cross-correlation lag (0..50 ms in 5 ms steps), req leading fb."""
    n = len(req)
    best_lag = 0
    best_corr = -2.0
    best_rmse = float("nan")
    for s in range(max_shift + 1):
        a = req[: n - s] if s > 0 else req
        b = fb[s:] if s > 0 else fb
        if len(a) < 8 or len(a) < n // 2:
            continue
        an = a - a.mean()
        bn = b - b.mean()
        denom = np.linalg.norm(an) * np.linalg.norm(bn)
        corr = float(np.dot(an, bn) / denom) if denom > 1e-12 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_lag = s * 5
            best_rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    raw_rmse = float(np.sqrt(np.mean((req - fb) ** 2)))
    return {
        "lag_ms": int(best_lag),
        "corr": best_corr,
        "raw_rmse": raw_rmse,
        "aligned_rmse": best_rmse,
    }


def decode_dm_temps(raw_can_rows: list[dict[str, str]], t0_ns: int, t1_ns: int) -> dict[str, dict[str, Any]]:
    """Decode Damiao DM motor feedback frames (can_id 17..20 = 0x11..0x14)."""
    out: dict[str, dict[str, Any]] = {}
    for cid in (17, 18, 19, 20):
        name = f"h{cid - 17}(0x{cid:02x})"
        frames = [r for r in raw_can_rows if int(r["can_id"]) == cid and t0_ns <= int(r["rx_ns"]) <= t1_ns]
        if not frames:
            out[name] = {"count": 0}
            continue
        mos = []
        rotor = []
        errs = {}
        rx_ns = []
        for r in frames:
            b = bytes.fromhex(r["payload_hex"])
            if len(b) >= 8:
                err_nibble = (b[0] >> 4) & 0x0F
                errs[err_nibble] = errs.get(err_nibble, 0) + 1
                mos.append(b[6])
                rotor.append(b[7])
                rx_ns.append(int(r["rx_ns"]))
        gaps_ms = np.diff(rx_ns) * 1e-6 if len(rx_ns) >= 2 else np.array([0.0])
        out[name] = {
            "count": len(frames),
            "mos_c_min": int(min(mos)),
            "mos_c_max": int(max(mos)),
            "rotor_c_min": int(min(rotor)),
            "rotor_c_max": int(max(rotor)),
            "err_nibbles": errs,
            "max_rx_gap_ms": float(np.max(gaps_ms)),
            "median_rx_gap_ms": float(np.median(gaps_ms)),
            "last_rx_rel_ms": float((rx_ns[-1] - t0_ns) * 1e-6),
        }
    return out


def analyze_policy_slice(policy_rows: list[dict[str, str]], sess: ort.InferenceSession,
                         input_name: str, output_name: str) -> dict[str, Any]:
    jump_rows = [r for r in policy_rows if r["profile"] == "1" and r["event"] == "return"
                 and r["valid"] == "1" and r["accepted"] == "1"]
    if not jump_rows:
        return {"count": 0}
    max_onnx_err = 0.0
    max_hist_err = 0.0
    obs_cols = [f"obs_{i}" for i in range(25)]
    hist_cols = [f"history_{i}" for i in range(125)]
    act_cols = [f"actions_{i}" for i in range(6)]
    prev_reset = None
    prev_hist = None
    prev_seq = None
    for r in jump_rows:
        obs = np.array([float(r[c]) for c in obs_cols], dtype=np.float32)
        hist = np.array([float(r[c]) for c in hist_cols], dtype=np.float32)
        act_logged = np.array([float(r[c]) for c in act_cols], dtype=np.float32)
        if r["input_reset"] == prev_reset and int(r["sequence"]) == prev_seq + 1:
            expected_hist = np.concatenate([prev_hist[25:], obs])
            err_h = float(np.max(np.abs(hist - expected_hist)))
            if err_h > max_hist_err:
                max_hist_err = err_h
        pred = sess.run([output_name], {"obs": obs[None, :], "obs_history": hist[None, :]})[0][0]
        err_o = float(np.max(np.abs(pred - act_logged)))
        if err_o > max_onnx_err:
            max_onnx_err = err_o
        prev_reset = r["input_reset"]
        prev_hist = hist
        prev_seq = int(r["sequence"])
    return {
        "count": len(jump_rows),
        "max_onnx_abs_err": max_onnx_err,
        "max_history_err": max_hist_err,
        "passed": max_onnx_err < 1e-5 and max_hist_err == 0.0,
    }


def analyze_successes() -> dict[str, Any]:
    from scripts.agent.real2sim.fit_leg_length_response import leg_pose
    onnx_sha = sha256(ONNX_PATH)
    assert onnx_sha == EXPECTED_ONNX_SHA, f"ONNX SHA mismatch: {onnx_sha}"
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    manifest = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
    trials = {}
    all_clip = 0
    all_hip_ticks = 0
    phase_clip = {"pushoff": 0, "tuck": 0, "land": 0}
    phase_total = {"pushoff": 0, "tuck": 0, "land": 0}

    for entry in manifest["successes"]:
        sdir = PKG / entry["slice_dir"]
        sid = sdir.name
        ctrl = load_csv(sdir / "control.csv")
        pol = load_csv(sdir / "control.csv.policy.csv")
        cap = load_csv(sdir / "control.csv.capture.csv")
        raw_can = load_csv(sdir / "control.csv.raw_can.csv")
        pwr = load_csv(sdir / "control.csv.power.csv")

        pol_check = analyze_policy_slice(pol, sess, in_name, out_name)

        # Jump core rows at 5 ms PD dispatch cadence
        j_all = [r for r in ctrl if r["policy_applied_profile"] == "1"]
        j_pd = [r for r in j_all if r["dispatch"] == "1"]
        t_ns = np.array([int(r["now_ns"]) for r in j_pd], dtype=np.int64)
        t_ms = (t_ns - t_ns[0]) * 1e-6

        q = np.array([[float(r[f"q{i}"]) for i in range(4)] for r in j_pd], dtype=np.float64)
        leg_m, _, _ = leg_pose(q)
        leg_mm = leg_m * 1000.0
        fn_l = np.array([float(r["FN_left"]) for r in j_pd], dtype=np.float64)
        fn_r = np.array([float(r["FN_right"]) for r in j_pd], dtype=np.float64)
        fn_mean = 0.5 * (fn_l + fn_r)

        air_ms, land_ms = detect_phases(t_ms, fn_mean)
        assert air_ms is not None and land_ms is not None, f"Phase detect failed for {sid}"
        lmet = leg_metrics_calc(t_ms, leg_mm[:, 0], leg_mm[:, 1], air_ms, land_ms)

        req = np.array([[float(r[f"h{i}"]) for i in range(4)] for r in j_pd], dtype=np.float64)
        fb = np.array([[float(r[f"feedback_torque{i}"]) for i in range(4)] for r in j_pd], dtype=np.float64)
        roll = np.array([float(r["roll_deg"]) for r in j_pd], dtype=np.float64)
        pitch = np.array([float(r["pitch_deg"]) for r in j_pd], dtype=np.float64)
        wvel = np.array([[float(r["wheel_velocity0"]), float(r["wheel_velocity1"])] for r in j_pd], dtype=np.float64)

        # Commands from capture.csv during jump
        j_cap = [r for r in cap if r["profile"] == "1" and r["applied_valid"] == "1"]
        cmd_vx_max = max((abs(float(r["model_vx"])) for r in j_cap), default=0.0)
        cmd_yaw_max = max((abs(float(r["model_yaw"])) for r in j_cap), default=0.0)

        # Clipping at 36.0 N·m (output_scale=0.9 * 40.0)
        clip_mask = np.abs(req) >= 35.999
        sat_pct = float(100.0 * clip_mask.mean())
        any_sat_pct = float(100.0 * clip_mask.any(axis=1).mean())
        all_clip += int(clip_mask.sum())
        all_hip_ticks += int(clip_mask.size)

        # Per-phase clipping
        p_masks = {
            "pushoff": t_ms < air_ms,
            "tuck": (t_ms >= air_ms) & (t_ms < land_ms - 50.0),
            "land": t_ms >= land_ms - 50.0,
        }
        per_phase = {}
        for pname, pm in p_masks.items():
            sub_req = req[pm]
            sub_fb = fb[pm]
            sub_c = np.abs(sub_req) >= 35.999
            phase_clip[pname] += int(sub_c.sum())
            phase_total[pname] += int(sub_c.size)
            per_phase[pname] = {
                "pd_ticks": int(pm.sum()),
                "sat_pct": float(100.0 * sub_c.mean()) if sub_c.size else 0.0,
                "sat_per_hip": sub_c.sum(axis=0).tolist() if sub_c.size else [0, 0, 0, 0],
                "req_peak": float(np.max(np.abs(sub_req))) if sub_req.size else 0.0,
                "req_rms": float(np.sqrt(np.mean(sub_req ** 2))) if sub_req.size else 0.0,
                "fb_peak": float(np.max(np.abs(sub_fb))) if sub_fb.size else 0.0,
                "fb_rms": float(np.sqrt(np.mean(sub_fb ** 2))) if sub_fb.size else 0.0,
            }

        # Lag (whole Jump core, matching 12-17)
        lags = [xcorr_lag_and_rmse(req[:, i], fb[:, i]) for i in range(4)]

        # Pre-jump wheel proxy speed (100 ms before jump)
        pre_rows = [r for r in ctrl if int(r["now_ns"]) < t_ns[0] and int(r["now_ns"]) >= t_ns[0] - 100_000_000]
        pre_v = 0.0
        if pre_rows:
            wv = np.array([[float(r["wheel_velocity0"]), float(r["wheel_velocity1"])] for r in pre_rows])
            pre_v = float(np.mean(0.5 * (wv[:, 0] + wv[:, 1])) * 0.0525)

        # Max slew rate (N·m/s) across 5 ms PD steps
        dreq = np.diff(req, axis=0) / 0.005
        max_slew = float(np.max(np.abs(dreq)))

        # Feedback age max ms (all 1 kHz jump rows)
        max_age_ms = {
            f"h{i}": float(max((int(r["now_ns"]) - int(r[f"h{i}_rx"])) * 1e-6 for r in j_all))
            for i in range(4)
        }

        can_temps = decode_dm_temps(raw_can, int(t_ns[0]), int(t_ns[-1]))
        vdd_min = min((float(r["vdd_in_mv"]) for r in pwr), default=float("nan"))

        trials[sid] = {
            "core_ms": float(t_ms[-1] + 5.0),
            "pd_ticks": len(j_pd),
            "policy_check": pol_check,
            "cmd_vx_max": cmd_vx_max,
            "cmd_yaw_max": cmd_yaw_max,
            "pre_v_mps": pre_v,
            "leg": lmet,
            "roll_peak_deg": float(np.max(np.abs(roll))),
            "pitch_peak_deg": float(np.max(np.abs(pitch))),
            "sat_pct": sat_pct,
            "any_sat_pct": any_sat_pct,
            "req_peak_nm": float(np.max(np.abs(req))),
            "req_rms_nm": float(np.sqrt(np.mean(req ** 2))),
            "fb_peak_nm": float(np.max(np.abs(fb))),
            "fb_rms_nm": float(np.sqrt(np.mean(fb ** 2))),
            "max_slew_nm_s": max_slew,
            "lags": lags,
            "per_phase": per_phase,
            "max_age_ms": max_age_ms,
            "can_temps": can_temps,
            "vdd_in_min_mv": vdd_min,
            "wheel_vel_median": np.median(wvel, axis=0).tolist(),
        }

    # Medians across 8 successes
    def med(fn):
        return float(np.median([fn(v) for v in trials.values()]))

    medians = {
        "extension_mm": med(lambda v: v["leg"]["extension_mm"]),
        "both_mm": med(lambda v: v["leg"]["both_mm"]),
        "gap_mm": med(lambda v: v["leg"]["gap_mm"]),
        "lag_mm_ms": med(lambda v: v["leg"]["lag_ms"]),
        "shrink_mm": med(lambda v: v["leg"]["shrink_mm"]),
        "longest180_ms": med(lambda v: v["leg"]["longest180_ms"]),
        "both170_ms": med(lambda v: v["leg"]["both170_ms"]),
        "both160_ms": med(lambda v: v["leg"]["both160_ms"]),
        "preland_avg_mm": med(lambda v: v["leg"]["preland_avg_mm"]),
        "air_ms": med(lambda v: v["leg"]["air_ms"]),
        "land_ms": med(lambda v: v["leg"]["land_ms"]),
        "air_to_land_ms": med(lambda v: v["leg"]["air_to_land_ms"]),
        "sat_pct": med(lambda v: v["sat_pct"]),
        "any_sat_pct": med(lambda v: v["any_sat_pct"]),
        "req_rms_nm": med(lambda v: v["req_rms_nm"]),
        "fb_peak_nm": med(lambda v: v["fb_peak_nm"]),
        "fb_rms_nm": med(lambda v: v["fb_rms_nm"]),
        "roll_peak_deg": med(lambda v: v["roll_peak_deg"]),
        "pitch_peak_deg": med(lambda v: v["pitch_peak_deg"]),
        "hip_lag_ms": [float(np.median([v["lags"][i]["lag_ms"] for v in trials.values()])) for i in range(4)],
        "hip_aligned_rmse": [float(np.median([v["lags"][i]["aligned_rmse"] for v in trials.values()])) for i in range(4)],
        "max_slew_nm_s": med(lambda v: v["max_slew_nm_s"]),
    }

    return {
        "onnx_sha256": onnx_sha,
        "count": len(trials),
        "all_policy_checks_passed": all(v["policy_check"]["passed"] for v in trials.values()),
        "pooled_sat_pct": float(100.0 * all_clip / all_hip_ticks),
        "phase_pooled_sat_pct": {k: float(100.0 * phase_clip[k] / phase_total[k]) for k in phase_clip},
        "medians": medians,
        "trials": trials,
    }


def analyze_failures() -> list[dict[str, Any]]:
    """Extract the 2 h1 DmTimeout failures from full_session and inspect raw CAN + torque + temps."""
    manifest = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
    failures = manifest["failures"]

    # Stream control.csv once to extract [start_ns - 500ms, end_ns + 200ms] for both failures
    windows = [(f["order"], int(f["start_ns"]), int(f["end_ns"]), int(f["start_ns"]) - 500_000_000, int(f["end_ns"]) + 200_000_000) for f in failures]
    ctrl_buf = {w[0]: [] for w in windows}
    with (FULL / "control.csv").open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            ns = int(row["now_ns"])
            for order, s, e, lo, hi in windows:
                if lo <= ns <= hi:
                    ctrl_buf[order].append(row)

    can_buf = {w[0]: [] for w in windows}
    with (FULL / "control.csv.raw_can.csv").open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            ns = int(row["rx_ns"])
            for order, s, e, lo, hi in windows:
                if lo <= ns <= hi:
                    can_buf[order].append(row)

    pwr_buf = {w[0]: [] for w in windows}
    with (FULL / "control.csv.power.csv").open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            ns = int(row["read_begin_ns"])
            for order, s, e, lo, hi in windows:
                if lo <= ns <= hi:
                    pwr_buf[order].append(row)

    results = []
    for order, start_ns, end_ns, lo, hi in windows:
        rows = ctrl_buf[order]
        j_rows = [r for r in rows if start_ns <= int(r["now_ns"]) <= end_ns]
        j_pd = [r for r in j_rows if r["dispatch"] == "1"]
        t_ns = np.array([int(r["now_ns"]) for r in j_pd], dtype=np.int64)
        t_ms = (t_ns - start_ns) * 1e-6

        req = np.array([[float(r[f"h{i}"]) for i in range(4)] for r in j_pd], dtype=np.float64)
        fb = np.array([[float(r[f"feedback_torque{i}"]) for i in range(4)] for r in j_pd], dtype=np.float64)
        fn_l = np.array([float(r["FN_left"]) for r in j_pd], dtype=np.float64)
        fn_r = np.array([float(r["FN_right"]) for r in j_pd], dtype=np.float64)
        fn_mean = 0.5 * (fn_l + fn_r)

        # Find exact moment each hip's rx stopped updating (age > 10 ms)
        age_all = {f"h{i}": np.array([(int(r["now_ns"]) - int(r[f"h{i}_rx"])) * 1e-6 for r in j_rows]) for i in range(4)}
        t_all_ms = np.array([(int(r["now_ns"]) - start_ns) * 1e-6 for r in j_rows])
        h1_age = age_all["h1"]
        # Last time h1_rx was fresh (< 6 ms) before fault
        fresh_idx = np.flatnonzero(h1_age < 6.0)
        last_fresh_ms = float(t_all_ms[fresh_idx[-1]]) if len(fresh_idx) else None
        last_fresh_row = j_rows[fresh_idx[-1]] if len(fresh_idx) else None
        last_fresh_req = [float(last_fresh_row[f"h{i}"]) for i in range(4)] if last_fresh_row else None
        last_fresh_fb = [float(last_fresh_row[f"feedback_torque{i}"]) for i in range(4)] if last_fresh_row else None
        last_fresh_rx = int(last_fresh_row["h1_rx"]) if last_fresh_row else None

        # Match last_fresh_rx to CAN ID in raw_can
        matched_can_id = None
        for r in can_buf[order]:
            if last_fresh_rx is not None and abs(int(r["rx_ns"]) - last_fresh_rx) < 50_000:
                matched_can_id = f"{r['can_id']}(0x{int(r['can_id']):02x})"
                break

        # Clipping before h1 stopped responding
        pre_stop_mask = t_ms <= (last_fresh_ms if last_fresh_ms is not None else 9999.0)
        clip_at_stop = (np.abs(req[pre_stop_mask]) >= 35.999).tolist()[-3:] if pre_stop_mask.any() else []
        dreq = np.diff(req, axis=0) / 0.005
        max_slew = float(np.max(np.abs(dreq))) if len(dreq) else 0.0

        # Check all 4 hips' rx timeline around jump
        can_during = decode_dm_temps(can_buf[order], start_ns, end_ns)
        can_before = decode_dm_temps(can_buf[order], lo, start_ns - 1)

        # Save slice CSV for reference
        fdir = OUT / f"failure_{order:02d}"
        fdir.mkdir(parents=True, exist_ok=True)
        with (fdir / "timeline_5ms.csv").open("w", encoding="utf-8", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["t_ms", "h0", "h1", "h2", "h3", "fb0", "fb1", "fb2", "fb3", "fn_mean", "h1_age_ms", "status", "output_fault_status"])
            for k, r in enumerate(j_pd):
                w.writerow([
                    f"{t_ms[k]:.2f}",
                    *[f"{req[k, i]:.3f}" for i in range(4)],
                    *[f"{fb[k, i]:.3f}" for i in range(4)],
                    f"{fn_mean[k]:.2f}",
                    f"{(int(r['now_ns']) - int(r['h1_rx'])) * 1e-6:.3f}",
                    r["status"], r["output_fault_status"],
                ])

        results.append({
            "order": order,
            "duration_ms": float((end_ns - start_ns) * 1e-6),
            "rows_1khz": len(j_rows),
            "pd_ticks": len(j_pd),
            "first_fault_status": int(j_rows[-1]["output_fault_status"]),
            "h1_matched_can_id": matched_can_id,
            "last_fresh_h1_ms": last_fresh_ms,
            "last_fresh_h1_req_nm": last_fresh_req,
            "last_fresh_h1_fb_nm": last_fresh_fb,
            "last_3_pd_clip_36nm": clip_at_stop,
            "req_peak_nm_before_fault": float(np.max(np.abs(req))),
            "fb_peak_nm_before_fault": float(np.max(np.abs(fb))),
            "h1_req_at_last_fresh_nm": last_fresh_req[1] if last_fresh_req else None,
            "h1_fb_at_last_fresh_nm": last_fresh_fb[1] if last_fresh_fb else None,
            "fn_mean_at_last_fresh_n": float(0.5 * (float(last_fresh_row["FN_left"]) + float(last_fresh_row["FN_right"]))) if last_fresh_row else None,
            "fn_mean_max_n": float(np.max(fn_mean)),
            "max_slew_nm_s": max_slew,
            "max_ages_ms": {k: float(np.max(v)) for k, v in age_all.items()},
            "can_before_jump": can_before,
            "can_during_jump": can_during,
            "power_vdd_min_mv": min((float(r["vdd_in_mv"]) for r in pwr_buf[order]), default=float("nan")),
            "power_mw_max": max((float(r["power_mw"]) for r in pwr_buf[order]), default=float("nan")),
        })
    return results


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    succ = analyze_successes()
    fails = analyze_failures()
    out = {"successes": succ, "failures": fails}
    (OUT / "stage1_2_real_diag.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== STAGE 1+2 DONE ===")
    print("ONNX SHA:", succ["onnx_sha256"])
    print("All 8 policy checks passed:", succ["all_policy_checks_passed"])
    print("Max ONNX err across 8:", max(v["policy_check"]["max_onnx_abs_err"] for v in succ["trials"].values()))
    print("Max hist err across 8:", max(v["policy_check"]["max_history_err"] for v in succ["trials"].values()))
    print("Pooled 36Nm sat %:", round(succ["pooled_sat_pct"], 2), "by phase:", {k: round(v, 2) for k, v in succ["phase_pooled_sat_pct"].items()})
    print("\n--- Medians (8 successes, 0.9 / 36 N·m) ---")
    for k, v in succ["medians"].items():
        print(f"  {k}: {v}")
    print("\n--- Failures (2 h1 DmTimeout) ---")
    for f in fails:
        print(f"  Order {f['order']}: dur={f['duration_ms']:.1f}ms, last_fresh_h1={f['last_fresh_h1_ms']:.1f}ms, "
              f"matched_can_id={f['h1_matched_can_id']}, h1_req@last_fresh={f['h1_req_at_last_fresh_nm']:.2f}, "
              f"h1_fb@last_fresh={f['h1_fb_at_last_fresh_nm']:.2f}, fn@last_fresh={f['fn_mean_at_last_fresh_n']:.1f}N")


if __name__ == "__main__":
    main()
