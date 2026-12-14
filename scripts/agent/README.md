# 辅助脚本导航

从仓库根目录用 `python -m scripts.agent 任务 操作 [原参数]`。在[旧命令对照表](COMMANDS.md)中搜索旧文件名去掉 `.py` 的部分，可找到新命令和维护文件。独立脚本仍可按原路径运行，已合并的操作用空格分隔任务和操作。

以下命令只列出任务、操作和参数，不启动训练。

```bash
export PYTHONPATH="$PWD/mjlab_training/src:$PWD"
mjlab_training/.venv/bin/python -m scripts.agent
mjlab_training/.venv/bin/python -m scripts.agent real2sim
mjlab_training/.venv/bin/python -m scripts.agent real2sim analyze_usb_leg_spectrum --help
```

### 复用实机频谱分析

`analyze_usb_body_axes` 分析机身横滚和俯仰，`analyze_usb_leg_spectrum` 分析各腿角度、速度和力矩请求。两者都读取实验目录中的 `rl_valid.csv`。只有实机日志时使用 `--real-only`，有配套仿真轨迹时可用 `--simulation` 指向包含 `traces/` 的目录。省略这两个选项沿用原实验对照路径。

```bash
PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent real2sim analyze_usb_leg_spectrum \
  --experiment artifacts/real2sim/model3000-usb-pd500-20261113-01 --real-only \
  --output 'artifacts/real2sim/<新实验目录>'
```

把输出路径换成未使用的目录名，完成后查看 `summary.json` 和 `spectra.png`。原始日志不变。历史源码快照按其生成时的命令复核。单级平台预检会校验整个任务脚本目录，改版后训练需用当前代码重新预检，旧报告仍保留。

找报告和数据请先看 [Word 与实验资料](../../docs/word/README.md)。这里按用途区分脚本，目录名不能证明作者或判断文件能否删除。

## 先分清脚本用途

| 用途 | 如何识别 | 实例 |
| --- | --- | --- |
| 训练与验收依赖 | 训练或验收入口直接调用，或要求其产生的预检报告 | 见下表。移动或改名会影响调用或复核。 |
| 可复用工具 | 接受不同实验输入，做相同的回放、分析或检查 | [真机日志回放](real2sim/view_usb_pd_logs.py)、[实机与仿真差异分析](real2sim/usb_response.py) |
| 单次实验脚本 | 绑定特定日期、参数或输出文件，可能分布在本目录和实验目录 | [双腿负载 Word 生成器](real2sim/write_leg_fit_handoff.py)会写入正式 Word 路径。[零漂报告更新脚本](../../artifacts/fudan_ppo_walk/zero-speed-solution-word-20261103/update_word.py)使用旧路径。 |
| 历史代码副本 | 保存当时如何得到结果，随实验或训练记录保留 | [延迟对照源码快照](../../artifacts/fudan_ppo_walk/fudan-parking-delay-replay-20261103/source/)。日常改动查[现行工具](fudan_ppo_walk/compare_sim2sim_delays.py)。 |

## 训练和验收实际调用了什么

| 入口 | 依赖和作用 |
| --- | --- |
| [单级平台训练](../../mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_step/train.py)、[下台训练](../../mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_down/train.py)、[上台训练](../../mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_up/train.py) | 各自调用 [Step](fudan_ppo_step/check.py)、[Down](fudan_ppo_down/check.py)、[Up](fudan_ppo_up/check.py) 的 `source_fingerprint`，检查训练源码与预检时是否一致。 |
| [上台训练状态恢复](../../mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_up/runner.py) | 调用 [remote_training.py](fudan_ppo_step/remote_training.py) 的 `same_state` 比较状态。Up 预检也会使用 Down 的检查工具。 |
| [2027 训练](../../mjlab_training/src/ct_mjlab/envs/2027_wheelleg/train.py) | 读取 [2027 预检](wheelleg_2027/check.py)生成的报告，核对机器人和配置。 |
| [统一验收入口](../../mjlab_training/src/ct_mjlab/scripts/accept.py) | 调用 [motion/acceptance.py](motion/acceptance.py)，按任务使用[行走评分](fudan_ppo_walk/score_v2.py)、[台阶评估](fudan_ppo_step/evaluate.py)或[跳跃评估](fudan_ppo_jump/evaluate.py)。 |

## 历史行走训练与续训

[统一启动器](fudan_ppo_walk/train_walk_experiment.py)读取[历史机械轮基准参数](../../mjlab_training/configs/fudan_walk_mechanical.json)。仅该启动器的子进程使用这套历史配方。当前主线行走训练仍走 `scripts/mjlab.sh`。

| 原脚本 | `--recipe` | 用途 |
| --- | --- | --- |
| `train_mechanical_3000` | `mechanical` | 从零训练，保持机械轮和原外力设置 |
| `train_mechanical_no_external_1500` | `no-external` | 关闭外力、外矩和推扰 |
| `train_mechanical_height_wide_1500` | `height-wide` | 关闭外力，身高奖励权重 5、宽度参数 0.01 |
| `resume_output_gain_14179`、`resume_output_gain_14679` | `output-gain` | 从完整 v2 模型续训。首次加倍率前检查轮端响应，已有倍率时核对父模型源码并在续训后自动评估 |

先用以下命令查看参数，不开始训练。

```bash
PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_walk train_walk_experiment prepare --help
```

1. `prepare` 需要 `--recipe`、`--iterations`、`--output`（新实验目录）和 `--log-dir`（新训练日志目录）。轮数只计本次新增量。续训还需 `--resume` 和 `--sha256`，使用模型副本时用 `--parent-log` 指向包含原始 `model_final.pt` 的目录。核对生成的 `budget.json` 中起始轮数、目标轮数和日志路径。
2. 本次训练已获授权并确定预算后，`run` 只接收同一个 `--output`，自动做 20 环境预检、训练和审计。单独 `precheck` 仅供诊断，完成后要另建实验目录才能重新执行完整流程。旧日志源码与当前版本不一致时会拒绝同配方续训。
3. 训练曲线用 `mjlab_training/.venv/bin/python -m tensorboard.main --logdir <准备时指定的训练日志目录>` 查看。结束后检查 `training-audit.json` 或 `resume-audit.json` 的轮数与通过标记，行为验收另做。

## 复用轮端增益 0.45 的评估

[统一评估入口](fudan_ppo_walk/evaluate_output_gain.py)替代 `evaluate_output_gain_14679`、`evaluate_output_gain_17679` 和 `inspect_output_gain_checkpoint`。相同配方更换轮数时，直接传入新的续训实验目录。历史实验的源码副本保留在各自的实验目录。

| 场景 | 传给 `scripts.agent.fudan_ppo_walk.evaluate_output_gain` 的参数 |
| --- | --- |
| 续训结束，对照父模型与最终模型 | `--experiment <续训目录> --output <新目录>` |
| 中途检查，复用父模型的轨迹 | 在上面两个参数基础上增加 `--checkpoint <阶段模型.pt> --baseline-evaluation <父模型评估目录>` |

续训目录需有 `budget.json`，最终评估还需要通过的 `resume-audit.json`。源码必须匹配训练时的快照。两种模式都运行 GPU 评估，不更新策略。[评估方法及历史对照](../../docs/ai/build-test.md)

## 按任务查工具

| 分类 | 内容 |
|---|---|
| [fudan_ppo_walk](fudan_ppo_walk/) | 平地行走、停车、训练预检和行为评分 |
| [fudan_ppo_step](fudan_ppo_step/)、[fudan_ppo_up](fudan_ppo_up/)、[fudan_ppo_down](fudan_ppo_down/) | 单级平台、上台和下台专项检查 |
| [fudan_ppo_jump](fudan_ppo_jump/) | 跳跃、落地和越条验证 |
| [wheelleg_2027](wheelleg_2027/) | 2027 机器人检查、预检与实测对照 |
| [supermimic](supermimic/) | 世界模型／策略检查、预测与行为评分、诊断及报告 |
| [imitation](imitation/) | LQR教师、示范采集、BC、SMP及BC初始化PPO |
| [motion](motion/) | 统一运动标准与保存的SuperMimic轨迹复算 |
| [shared](shared/) | 保留线所需的渲染、物理采集与静态几何函数 |
| [real2sim](real2sim/) | 实采、标定、CPU镜像与部署侧核对 |
| [isaac](isaac/) | Isaac历史工具，本次未清理该训练环境 |
| [maintenance](maintenance/) | 保留线检查、迁移审计与源码保全 |

mjlab 使用 `mjlab_training/.venv/bin/python`，Isaac 保留原 Python 3.8 环境和导入顺序。统一入口不切换环境，不转换模型，也不改变训练预算和日志目录。

[命令导航](../../COMMANDS.md) · [原路径迁移表](MIGRATION.md) · [清理范围及验证](../../docs/maintenance/20261101-retain-678-review.md) · [批准保留的经验](../../docs/ai/training-lessons.md)
