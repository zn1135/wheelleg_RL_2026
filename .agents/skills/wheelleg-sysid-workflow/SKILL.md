---
name: wheelleg-sysid-workflow
description: >-
  Standard automated workflow for Wheel-Legged-Gym (walk/step/jump/down/up):
  check the single-source-of-truth models_and_tasks.yaml, prevent stale URDF/MJCF
  parameters in validation/acceptance via promote_model.py, stage A/B sysid
  candidates and promote verified models atomically, edit shared/task reward
  YAMLs, and record distilled lessons. Use when starting a walk/step/jump task,
  after system identification, when tuning rewards, or before running verification.
---

# Wheel-Legged-Gym 辨识→训练→验收自动化工作流

本 Skill 把“**辨识更新模型 → A/B 对比 → 确认即转正 → YAML 管配置与奖励 → 验证防误用旧参数**”固化为标准流程。每次涉及 `walk`、`step`、`jump`、`down`、`up` 的辨识、调参、验证或交接时自动按此执行。

## 单一数据源（先看这里，不翻旧聊天猜参数）

- 任务与模型总表：[models_and_tasks.yaml](../../../mjlab_training/configs/models_and_tasks.yaml)
- 奖励配置目录：[configs/rewards/](../../../mjlab_training/configs/rewards/)（`common.yaml` 公用 + 各任务独立 `<task>.yaml`）
- 模型校验与替换工具：[promote_model.py](../../../scripts/agent/real2sim/promote_model.py)
- 实战经验库：[training-lessons.md](../../../docs/ai/training-lessons.md)（已批准与待审条目分区记录）
- 读日志生成调优工单：[log_tune_workflow.py](../../../scripts/agent/real2sim/log_tune_workflow.py)

## 快捷入口：拿到新日志／交接包直接跑一条命令

```bash
mjlab_training/.venv/bin/python scripts/agent/real2sim/log_tune_workflow.py \
  --task fudan_ppo_jump \
  --log <日志目录或.zip路径> \
  --note "本次测试说明"
```
自动完成：防旧参数 SHA256 体检 → 列出当前开关与应避开旧口径 → 扫描日志摘要（CSV 行数/列名或 ZIP 清单）→ 列出 `scripts/agent/<task>/` 现成诊断脚本 → 实时读取 YAML 奖励权重表 → 生成 `artifacts/<task>/log_tune_<时间>/TUNING_BRIEF.md`（含 `C01–C06` 检查表与调优提案模板）。

## 标准 5 步闭环

### 1. 开工体检（必做，防误用旧参数）
```bash
mjlab_training/.venv/bin/python scripts/agent/real2sim/promote_model.py --check
```
- 核对目标任务在 `models_and_tasks.yaml` 中的：`active_mjcf` / `train_urdf`、`plant_profile`、`active_switches`、`legacy_switches_avoid`、`current_export`、`reward_config`。
- 若输出出现 `[CANDIDATE]`，明确告知用户当前正处于 A/B 对比期；未确认转正前不混用口径。

### 2. 新辨识参数：先登记候选并同口径 A/B 对比
```bash
mjlab_training/.venv/bin/python scripts/agent/real2sim/promote_model.py \
  --robot chuanliantui_new_1 \
  --slot active_mjcf \
  --candidate <新辨识.xml或.urdf> \
  --stage \
  --source <辨识报告路径> \
  --note "本次辨识说明"
```
- 对比时使用 `--assert-active <路径> --allow-candidate` 放行候选模型。
- 遵守经验规则：`C01`（新噪声/DR 必须同口径重跑前后权重）、`C05`（退化先拆单变量与轮电机正功）、`C06`（小样本先验证最简偏置、留出帧只评分）。

### 3. 确认新参数正确：一键转正并清空候选
```bash
mjlab_training/.venv/bin/python scripts/agent/real2sim/promote_model.py \
  --robot chuanliantui_new_1 \
  --from-candidate \
  --apply
```
- 自动备份旧模型到 `artifacts/model_promotions/<时间戳>_<robot>/`（含 `metadata.json`）。
- 原子替换目标文件，同步更新 `models_and_tasks.yaml` 的 SHA256、`identification`、`history`，并自动清空 `candidate`。
- 若同步修改了 Python 侧物理开关（如 `real_plant_training` / 延迟下界），一并更新总表的 `plant_profile` 与 `active_switches`。

### 4. 奖励与配置修改（统一走 YAML）
- 公用项改 [common.yaml](../../../mjlab_training/configs/rewards/common.yaml)；单任务独有/覆盖项改对应 `<task>.yaml`。
- 改完后用项目虚拟环境验证配置加载正常（**不用系统 Python**）：
```bash
mjlab_training/.venv/bin/python -c "
from ct_mjlab.utils.reward_yaml import load_reward_scales
for t in ('fudan_ppo_walk','fudan_ppo_step','fudan_ppo_jump','fudan_ppo_down','fudan_ppo_up'):
    s = load_reward_scales(t)
    print(t, len(s), 'keys OK')
"
```

### 5. 验证／验收／交接与经验沉淀
- 先按[窗口验收流程](../../../docs/commands/mjlab-playback.md)确认模型对应的任务和车辆。下例只适用于老车，2027 和 04 分别查总表的 `active_mjcf`。老车还要核对 `evaluation_plant` 的校验值及实际加载的质量、延迟和时序。
```bash
mjlab_training/.venv/bin/python scripts/agent/real2sim/promote_model.py \
  --robot chuanliantui_new_1 --slot active_mjcf \
  --assert-active resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml
```
- 默认只测用户所看的固定工况。看一遍并验收用 `scripts/mjlab.sh play --checkpoint <模型> --output <新目录> --video`。评分后必须保留同参数实时仿真窗口供用户试用。重开试用用 `play --checkpoint <原模型> --match-recording <录制目录>`，核对命令、车重、延迟和控制周期。精确复看用 `play --recording`，不能替代用户试用。按[构建与验证](../../../docs/ai/build-test.md)检查轨迹、报告和视频的对应关系。随机矩阵、其他高度和交接专项按需单列。
- 遵守经验规则：`C02`（总分微涨不能掩盖名义零退化）、`C03`（Step/Jump 与 Walk 交接单独冻结验收）、`C04`（专项改动回归旧成功样本）。
- 有新封包模型时更新 `models_and_tasks.yaml` 的 `current_export` / `fallback_export` / `status`。
- 出现新的高频坑或有效结论时，按 **`Cue + Lesson + Evidence`** 三要素追加到 [training-lessons.md](../../../docs/ai/training-lessons.md) 待审区，不把经验只埋在 `project-log.md` 长文里。

## 安全红线
- 不在未经用户明确授权下启动训练、修改 H7 侧代码、覆盖 `source_urdf` 或执行 git commit/push。
- 涉及 `active_mjcf` 替换时，确认 `mjlab_training/.venv/bin/python` 下 MuJoCo 编译检查通过；且默认交付命令由用户确认后执行。
