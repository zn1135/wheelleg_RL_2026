#!/usr/bin/env bash
# 仅加载本目录的离线模型与向量，无电机、CAN、串口和服务操作。
set -euo pipefail
cd -- "$(dirname -- "$0")"
sha256sum --check --quiet SHA256SUMS
echo "95216e125954c3c897c856f21d1895fe16e80b852c6ceb7b97f01bb700422f86  policy.onnx" | sha256sum -c -
py=${JETSON_PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d "${RESULTS_DIR:-$PWD}/offline-4500-XXXXXXXX")
echo "OUTPUT $out"
exec > >(tee "$out/run.log") 2>&1
"$py" - <<'PY'
import platform,sys,numpy,tensorrt
print("TARGET",platform.machine(),"Python",sys.version.split()[0],"numpy",numpy.__version__,"TensorRT",tensorrt.__version__)
PY
if command -v "${CXX:-g++}" >/dev/null; then
    "${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -fno-fast-math verify_direct_state.cpp -o "$out/test_memory"
    "$out/test_memory"
else
    echo "SHADOW_STATE_NOT_BUILT (C++17 compiler unavailable)"
fi
# 先从 ONNX 构建，再在独立进程重新加载同一个引擎；两次都需通过。
"$py" verify_jetson.py --backend trt --save-engine "$out/local_fp32.engine" --report "$out/build.json" --per-frame "$out/build-errors.npz"
"$py" verify_jetson.py --backend trt --engine "$out/local_fp32.engine" --report "$out/reload.json" --per-frame "$out/reload-errors.npz"
"$py" - "$out" <<'PY'
import hashlib,json,sys
from pathlib import Path
folder=Path(sys.argv[1])
engine=hashlib.sha256((folder/'local_fp32.engine').read_bytes()).hexdigest()
for name in ('build','reload'):
    report=json.loads((folder/(name+'.json')).read_text())
    if not (report['passed'] and report['simulated_frames']==10400 and report['execution']['engine_sha256']==engine
            and report.get('stop_decel_profile')=='direct-height-stop-v2' and report['hardware_outputs_sent']==0):
        raise SystemExit('Failed to verify offline results')
PY
(cd "$out";sha256sum build.json reload.json build-errors.npz reload-errors.npz local_fp32.engine > RESULT_SHA256SUMS)
echo "OFFLINE_REPLAY_PASS $out"
echo "No actuator, CAN or service integration was performed."
