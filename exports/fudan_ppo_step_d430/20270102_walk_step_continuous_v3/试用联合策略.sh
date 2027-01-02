#!/usr/bin/env bash
# 从当前工作区打开 v3 联合策略实时仿真
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
source artifacts/fudan_ppo_step_d430_aa/20270101_down25_01/down25_env.sh
export WS="$T/20270101_walk_step_01" KIT="$T/20270101_down25_01/bc" JB="$T/20270101_joint25_01"
export MUJOCO_GL=glfw PYTHONPATH=mjlab_training/src:.
exec "$PY" -c "
import sys
from scripts.agent.aa_joint import continuous_policy, continuous_drive
continuous_policy.DOWN_SHA = 'f0e94f9f805f31a18eefd17dffc1d1085a268b12f5a5e831e50e1869771b79ea'
sys.argv = ['continuous_drive', '--checkpoint', '$here/policy.onnx'] + sys.argv[1:]
continuous_drive.main()
" "$@"
