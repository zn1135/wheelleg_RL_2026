# Walk 6000 · 阶段 2

## 低速从零训练

本轮用 `--clean-baseline --clean-low-cmd`，不传教师、初始世界模型或续训权重。参考轮腿版先做 800 轮世界模型预热，每轮 4 次更新。之后每次策略更新配 4 次世界模型更新和 1 次价值更新。90 分钟从开始采集计时，包含预热。达到 2000 次策略更新或时间上限后保存实际计数。旧模型仅能按对应版本推理，不能直接续训本轮。详见[接触、时序与动作接口](../../../docs/interfaces/20261226-supermimic-walk6000-clean.md)。

在仓库根目录预检，输出必须是新文件。只有本轮授权范围内才执行训练，重复执行需要新预算。

```bash
export PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl
PY=mjlab_training/.venv/bin/python
A=scripts/agent/supermimic_walk6000
D=$(mktemp -d artifacts/supermimic/clean-check-XXXXXXXX)
"$PY" scripts/agent/real2sim/promote_model.py --robot chuanliantui_new_1 --slot active_mjcf \
  --assert-active resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml
"$PY" "$A/check_aligned.py" --output "$D/aligned.json"
"$PY" "$A/check_repairs.py" --num-envs 4096 --batch 512 --output "$D/repairs.json"
```

两份报告均应为 `passed=true`、`adam_updates=0`。核对前后髋和轮动作首次响应在第 7、11、12 个子步（从 0 算），24 拍等效轮动作误差为 0，轮载与逐毫秒采集器一致，失败当拍已保存且跨回合位置已屏蔽。本地有之前的轨迹时，可在第二条检查追加 `--recordings artifacts/supermimic/20261226-reproduce-01`。

```bash
RUN=logs/mjlab/supermimic_walk6000/20261226_kaggle_lowcmd_support_01
"$PY" -u -m ct_mjlab.supermimic_walk6000.stage2 --clean-baseline --clean-low-cmd \
  --privileged-critic --grad-value-clip 0.1 --exploration-std 0.2 --horizon 24 \
  --actor-updates 2000 --seconds 5400 --wm-only-iters 800 --world-updates 4 \
  --num-envs 4096 --buffer-steps 256 --batch 512 --save-interval 500 --seed 71 --log-dir "$RUN"
"$PY" -m tensorboard.main --logdir "$RUN" --port 6006
```

Kaggle 在 `/kaggle/working` 下保存同名日志目录。使用 `eval_clean.py --low-cmd` 复测固定 512 例，另用 `assess.py` 采集 30 秒起步、巡航、制动和停车数据，再执行 `scripts/mjlab.sh accept --task supermimic`。预检通过不表示学会行走。

### 2026-12-26 的跨机续训

按用户指定在 Kaggle 第 1000 步保存后停下，校验 [T4 交接记录](../../../artifacts/supermimic/20261226-walk6000-fix01/kaggle/checks/receipt.json)与 [G4 实际启动参数](../../../artifacts/supermimic/20261226-walk6000-fix01/g4/continue.sh)。G4 以 `--resume stage2_1000.pt` 恢复三个网络及其 Adam 状态。策略目标仍为累计 2000 步，剩余时间向下取整为 2404 秒。仿真与回放重新建立，先采集 32 拍，不重复 800 轮预热。原版 README 示例混采教师并训练更久，本轮从零训练不使用教师。两段日志可在本地用 TensorBoard 合看，本轮未启动该服务。

```bash
mjlab_training/.venv/bin/python -m tensorboard.main --logdir logs/mjlab/supermimic_walk6000 --port 6006
```

### 从第 2000 步检查低位轮载和停车

本轮使用 [低速稳定性奖励](../../../mjlab_training/configs/rewards/supermimic_walk6000.yaml)，仅影响 `clean_low_cmd`。原有 2000 步存档不含新增的 `stability_cfg`，可载入原网络、归一化状态和三个 Adam 优化器。新存档再续训时要匹配这组权重。机器人、关节时序和策略输出不变。新训练与对照使用原版的 2 m 环境间距，历史 3 m 间距另测。

下列命令仅检查。使用原始的 4096 环境配置，512 个冻结样本，非零微扰只用于核对训练信号的方向。查看 `passed`、`adam_updates`、低位 `load_rms` 和停车 `speed`。要求微扰后两项都下降，且没有学习更新。完整验收仍须用未加微扰的冻结策略。

```bash
export PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl
PY=mjlab_training/.venv/bin/python
A=scripts/agent/supermimic_walk6000
RUN=logs/mjlab/supermimic_walk6000/20261226_g4_lowcmd_support_from1000_01
D=$(mktemp -d artifacts/supermimic/verify-stability-XXXXXXXX)
"$PY" scripts/agent/real2sim/promote_model.py --robot chuanliantui_new_1 --slot active_mjcf \
  --assert-active resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml
"$PY" "$A/check_stability.py" --checkpoint "$RUN/stage2_2000.pt" --output "$D/stability.json"
```

本轮 [实际 G4 命令](../../../artifacts/supermimic/20261226-walk6000-fix02/g4/run.sh) 使用累计目标 4000 步、3600 秒上限，达到任一上限即停。重新执行训练需新的授权和预算。[检查与比较口径](../../../artifacts/supermimic/20261226-walk6000-fix02/protocol.md)。本地查看本轮日志可用

```bash
mjlab_training/.venv/bin/python -m tensorboard.main \
  --logdir logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01 --port 6006
```

### 从第 3500 步修正高度和突然起步

仅在 `--clean-baseline --clean-low-cmd --height-start` 下，用四髋角估算高度并补偿收放腿，限制网络内部前进参考每 10 ms 改变 0.01 m/s。奖励和验收仍以外部指令为准。读取 [v3 控制接口](../../../docs/interfaces/20261226-supermimic-walk6000-height-start.md) 时要保留五拍参考、髋补偿和镜像计算。每次换批调用 `actor.control.reset()`，环境单独结束则调用 `actor.control.reset(done)`。

以下只做预检。要求完整恢复三套权重和优化器，24 拍动作偏差小于 0.00002，直接起步和静止后起步两组各 512 例无触地且高度达标，`adam_updates=0`。

```bash
export PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl
PY=mjlab_training/.venv/bin/python
A=scripts/agent/supermimic_walk6000
RUN=logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01
D=$(mktemp -d artifacts/supermimic/verify-height-start-XXXXXXXX)
"$PY" scripts/agent/real2sim/promote_model.py --robot chuanliantui_new_1 --slot active_mjcf \
  --assert-active resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml
"$PY" "$A/check_height_start.py" --checkpoint "$RUN/stage2_3500.pt" --output "$D/height.json"
```

本轮 [G4 实际启动脚本](../../../artifacts/supermimic/20261226-walk6000-fix03/g4/run.sh) 限累计 5500 步或采集学习 3600 秒，已达到步数上限。存档间隔 125 步，输入与输出校验见[续训审计](../../../artifacts/supermimic/20261226-walk6000-fix03/audit.json)。预检、独立换高诊断和 30 秒统一验收[分别记录](../../../artifacts/supermimic/20261226-walk6000-fix03/protocol.md)。在本机查看本轮日志用

```bash
mjlab_training/.venv/bin/python -m tensorboard.main \
  --logdir logs/mjlab/supermimic_walk6000/20261226_g4_height_start_from3500_01 --port 6006
```

### 只读推理与换高复查

[离线推理文件](../../../artifacts/supermimic/20261226-walk6000-fix03/limited/limited.pt)取第 3500、3750、3875、4000 步的策略权重并加上受限轮速反馈，不能传给 `--resume`。与完整训练存档使用同一 `evaluation_actor` 入口，内部控制由存档版本决定。[复测命令](../../../artifacts/supermimic/20261226-walk6000-fix03/reproduce.md)按原始 512 例、独立 1024 例、换高 512 例和三档 30 秒验收分别列出。换高时按 1 ms 轮载复核失载原因，原命令、接触保护和停车窗口保持不变。

## 历史 Full DR 配方

Bash，仓库根目录。使用阶段 1 清单锁定仿真、XML、网格、配置、奖励、依赖和采集器；替换隔离模块和脚本，增加 v2 权重和本机报告。不复制虚拟环境。已有包跳过打包；重打时换新产物目录并放入预检报告。

## 本地打包

```bash
set -euo pipefail
set -C
P=artifacts/supermimic/20261222-walk6000-stage2-prep/review
OLD=artifacts/supermimic/20261222-walk6000-world-stage1-prep/SHA256SUMS
WORLD=artifacts/supermimic/20261222-walk6000-world-l40-5000-causal/logs/mjlab/supermimic_walk6000/l40_5000_causal_20261222_215647/final.pt
A=scripts/agent/supermimic_walk6000
grep -vE 'stage1-prep/|supermimic_walk6000/' "$OLD" | sha256sum --quiet -c -
{
  grep -vE 'stage1-prep/|supermimic_walk6000/' "$OLD"
  sha256sum "$WORLD" "$P"/check_local*.json "$A"/*.py "$A"/STAGE2.md mjlab_training/src/ct_mjlab/supermimic_walk6000/*.py
} > "$P/SHA256SUMS"
sha256sum --quiet -c "$P/SHA256SUMS"
test ! -e "$P/walk6000-stage2.tar.gz"
cut -c67- "$P/SHA256SUMS" | tar -czf "$P/walk6000-stage2.tar.gz" "$P/SHA256SUMS" -T -
(cd "$P" && sha256sum walk6000-stage2.tar.gz > walk6000-stage2.tar.gz.sha256)
```

## 用户确认开机后，传到新的空目录

```bash
set -euo pipefail
P=artifacts/supermimic/20261222-walk6000-stage2-prep/review
L40=g2yqrt8h-1t6afhyn.root@g2yqrt8h-1t6afhyn.ah02restapi.gpufree.cn
REMOTE=/root/gpufree-data/walk6000_stage2_$(date +%Y%m%d_%H%M%S)
echo "$REMOTE"
ssh -p 30022 "$L40" "mkdir '$REMOTE'"
scp -P 30022 "$P"/walk6000-stage2.tar.gz{,.sha256} "$L40:$REMOTE/"
```

## L40：先 cd 到上面打印的新目录，以下在同一 Bash 会话执行

```bash
set -euo pipefail
sha256sum -c walk6000-stage2.tar.gz.sha256
tar -xzkf walk6000-stage2.tar.gz
P=artifacts/supermimic/20261222-walk6000-stage2-prep/review
sha256sum --quiet -c "$P/SHA256SUMS"
VENV=/root/gpufree-data/supermimic_walk6000_stage1_20261222/mjlab_training/.venv
test -x "$VENV/bin/python"
ln -s "$VENV" mjlab_training/.venv
export PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl
PY=mjlab_training/.venv/bin/python
WORLD=artifacts/supermimic/20261222-walk6000-world-l40-5000-causal/logs/mjlab/supermimic_walk6000/l40_5000_causal_20261222_215647/final.pt
"$PY" scripts/agent/supermimic_walk6000/check_stage2.py --init-world "$WORLD" \
  --num-envs 20 --output "$P/check_l40_$(date +%Y%m%d_%H%M%S).json"
```

必须确认 passed、sampled_frame_passed、adam_updates=0、H1 梯度为零、延迟轮速梯度非零。obs_max 使用上一子步角度和终态速度，要求小于 1e-5；motion_only_obs_max 仅记录终态近似误差，不作放行门槛。并非运动验收。

## 仅在另行批准 500 次 Actor 更新后

```bash
RUN=logs/mjlab/supermimic_walk6000/l40_stage2_500_$(date +%Y%m%d_%H%M%S)
echo "$RUN"
"$PY" -m ct_mjlab.supermimic_walk6000.stage2 --init-world "$WORLD" \
  --num-envs 4096 --buffer-steps 256 --batch 512 --horizon 12 --seed 71 \
  --collector-mix 0.8 --world-updates 2 --actor-updates 500 --log-dir "$RUN"
"$PY" -m tensorboard.main --logdir "$RUN" --port 6006
```

32 拍采集器热身。之后按环境编号的固定随机排列逐步移交，教师占比从 80% 线性降到 0，学生采集噪声标准差 0.1。世界模型仅微调网络，固定阶段 1 归一化。想象从带噪历史出发，后续固定命令，使用干净帧，不重放传感器子步延迟、推力或噪声。停车计数随想象速度更新。软存活不是连续倒地计数的精确替代。

## 配对评估接口

从 stage2 导入 evaluation_actor，调用 evaluation_actor(path, 'cuda:0').act(obs, history)，与 Collector.act 同签名。两者分别在 Adapter(..., 'full') 的相同初态、命令和 DR 下传给 env.collect(action)，评估时不加探索噪声。输出不做 ±3 裁剪。正式验收另按统一 GPU 标准，不能用本预检替代。
