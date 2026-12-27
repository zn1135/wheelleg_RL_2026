#!/usr/bin/env bash
# 自动轮询抢 Colab GPU 卡（支持 G4 / A100 / L4 / T4 / H100）
# 用法: bash scripts/colab/grab_gpu.sh [GPU优先级...]
# 示例: bash scripts/colab/grab_gpu.sh G4 A100 L4
# 可调环境变量:
#   SLEEP_SEC    每轮失败后等待秒数（默认 30）
#   MAX_ROUNDS   最大轮数（默认 60）
#   ALLOW_MULTI  设为 1 时允许已有活跃会话时继续尝试多开（默认 0）
set -u

if [[ $# -eq 0 ]]; then
  GPUS=(G4 A100 L4)
else
  GPUS=("$@")
fi

SLEEP_SEC=${SLEEP_SEC:-30}
MAX_ROUNDS=${MAX_ROUNDS:-60}
ALLOW_MULTI=${ALLOW_MULTI:-0}

for ((round=1; round<=MAX_ROUNDS; round++)); do
  # 默认检测到服务端已有活跃会话时立即停止，避免重复开卡扣费
  if [[ "$ALLOW_MULTI" != "1" ]]; then
    active=$(colab sessions 2>/dev/null || true)
    if echo "$active" | grep -q "Hardware:"; then
      echo "[$(date +%T)] 检测到已有活跃会话，停止抢卡："
      echo "$active"
      exit 0
    fi
  fi

  echo "[$(date +%T)] 第 $round/$MAX_ROUNDS 轮尝试: ${GPUS[*]}"
  for gpu in "${GPUS[@]}"; do
    sess="wheelleg-${gpu,,}"
    echo "  -> Trying $gpu ($sess) ..."
    # 不强杀 colab new，避免服务端留下僵尸会话
    if colab new --gpu "$gpu" -s "$sess"; then
      echo "[$(date +%T)] ✅ 抢卡成功: $sess ($gpu)"
      printf '\a'
      command -v notify-send >/dev/null 2>&1 && notify-send "Colab 抢卡成功" "$sess ($gpu)"
      echo "连接命令: colab ssh -s $sess"
      exit 0
    fi
    sleep 3
  done

  echo "[$(date +%T)] 本轮未抢到，等待 ${SLEEP_SEC}s 后重试..."
  sleep "$SLEEP_SEC"
done

echo "[$(date +%T)] 达到最大轮数 $MAX_ROUNDS，未抢到卡。"
exit 1
