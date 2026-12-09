#!/usr/bin/env bash
# Colab 一键环境：克隆/更新仓库、uv 同步 mjlab 虚拟环境、日志软链到 Drive。
# 用法（Colab 单元，先挂载 Drive）：
#   !bash setup_colab.sh [分支] [Drive内日志目录]
# 仅配置环境，不启动训练。训练命令仍须带明确预算和新 log-dir。
set -euo pipefail
BRANCH=${1:-26_wheelleg}
DRIVE_LOGS=${2:-/content/drive/MyDrive/wheelleg_logs}
REPO_URL=https://github.com/zn1135/wheelleg_RL_2026.git
ROOT=/content/Wheel-Legged-Gym

if [[ ! -d /content/drive/MyDrive ]]; then
    echo '请先在单元中运行: from google.colab import drive; drive.mount("/content/drive")' >&2
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv || { echo '未启用GPU运行时' >&2; exit 1; }

if [[ -d $ROOT/.git ]]; then
    git -C "$ROOT" fetch origin "$BRANCH" && git -C "$ROOT" checkout "$BRANCH" && git -C "$ROOT" pull --ff-only
else
    git clone --branch "$BRANCH" "$REPO_URL" "$ROOT"
fi

pip -q install uv
uv sync --project "$ROOT/mjlab_training" --locked --python 3.12

# 日志落在 Drive，断线后可续训
mkdir -p "$DRIVE_LOGS"
if [[ ! -e $ROOT/mjlab_training/logs ]]; then
    ln -s "$DRIVE_LOGS" "$ROOT/mjlab_training/logs"
fi

"$ROOT/mjlab_training/.venv/bin/python" -c \
    'import torch, warp; print("cuda:", torch.cuda.is_available(), torch.__version__, warp.__version__)'
echo "完成。训练用: cd $ROOT && scripts/mjlab.sh train --task <任务> ..."
