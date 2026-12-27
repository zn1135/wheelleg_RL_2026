"""Offline only. Run with the target's existing NumPy and ONNX Runtime environment."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import onnxruntime as ort

MODEL = "213269b33d0c7c5041dcec2ba223b4a2269c30b3469b7e9cbd367580af40242c"
MANIFEST = "e41cd6bad06235d9c150ba7c5b48028de53e85de56bb653841286cd1aa6cbb56"
CONTRACT = "aa-v20-unified-d430-physical25-state229-v1"


def verify(folder):
    manifest = (folder / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Unexpected manifest")
    for row in manifest.decode().splitlines():
        expected, name = row.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
    spec = json.loads((folder / "interface.json").read_text(encoding="utf-8"))
    if spec["onnx_sha256"] != MODEL or spec["contract"] != CONTRACT:
        raise ValueError("Wrong policy")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(folder / "policy.onnx"), options, providers=["CPUExecutionProvider"])
    for side, items in (("input", session.get_inputs()), ("output", session.get_outputs())):
        if {n.name: n.shape for n in items} != spec[side] or any(n.type != "tensor(float)" for n in items):
            raise ValueError(side)
    with np.load(folder / "reference-vectors-256.npz", allow_pickle=False) as vectors:
        arrays = dict(vectors)
    for name, shape in {**spec["input"], **spec["output"]}.items():
        x = arrays[name]
        if x.shape != (256, *shape[1:]) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(name)
    device = Path("/proc/device-tree/model")
    report = dict(arch=platform.machine(), device=device.read_bytes().rstrip(b"\0").decode() if device.exists() else None,
                  runtime=ort.__version__, providers=session.get_providers(), sha256=MODEL, contract=CONTRACT)
    for mode in ("single", "recursive"):
        state = np.zeros((1, 1, 229), np.float32)
        worst = {"action": 0., "h_out": 0.}
        elapsed = []
        for i in range(256):
            feed = {k: arrays[k][i:i+1] for k in spec["input"]}
            # 金标 obs 已含上拍动作。递推只回传网络状态，不改写金标观测。
            if mode == "recursive":
                feed["h_in"] = state
            start = time.perf_counter_ns()
            action, state = session.run(["action", "h_out"], feed)
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
            for name, output in (("action", action), ("h_out", state)):
                if not np.isfinite(output).all():
                    raise ValueError(f"{mode} {i} {name} NaN/Inf")
                worst[name] = max(worst[name], float(np.max(np.abs(output - arrays[name][i:i+1]))))
        report[mode] = dict(count=256, max_abs=worst, nonfinite=0, run_max_ms=max(elapsed),
                            over_or_equal_10ms=sum(ms >= 10 for ms in elapsed))
    report["numeric_pass"] = all(max(report[m]["max_abs"].values()) < 1e-4 for m in ("single", "recursive"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    result = verify(parser.parse_args().package)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["numeric_pass"] else 1)
