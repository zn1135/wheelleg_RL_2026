# 用同一次仿真看动作和验收

从仓库根目录运行。模型文件会决定任务和车辆。每次给一个新输出目录，原模型和历史记录保持原样。

老车复旦 PPO 五项的直连存档自动使用 [Jetson 实测时序](../interfaces/20261227-fudan-direct-can.md)。旧存档保留原固定工况，给 `play --checkpoint` 或 `accept --checkpoint` 加 `--direct-can` 可在新时序下复测。用 `--match-recording` 会自动匹配所录时序，`--recording` 只读原轨迹。

## 自动评分后必须开窗试用

下面以老车 Walk 第 4500 轮为例。先在窗口看停车、前进、刹停、原地转向、行进转弯、倒车、停车。程序生成 `report/README.md` 和视频后，复位同一 GPU 环境，打开实时窗口停在起点，等用户亲自操作。即使自动评分失败，也要开放试用。

```bash
model=logs/mjlab/fudan_ppo_walk/20261226_fudan_plane_demo20_4000_to4500_01/model_final.pt
out="artifacts/fudan_ppo_walk/$(date +%Y%m%d-%H%M%S)-window"
scripts/mjlab.sh play --checkpoint "$model" --height .19 --speed 2.5 --output "$out" --video
```

- 评分阶段锁定驾驶和重置，提前关窗按未完成处理。试用阶段独立运行，手动操作不改写原轨迹、报告或视频。
- 本地窗口用方向键直接驾驶，松开回零，X 停车，Q/E 降低或升高 0.5 厘米，R 按原高度复位，D 重跑预设动作，P 开始或暂停。专项任务用 P 开始，D 重试。浏览器窗口用 `--viewer viser`，打开显示的地址，用“开始 / 暂停”和滑杆操作。
- 验收时实际确认窗口可见、可操作，核对权重、车辆、质量、延迟、控制周期、工况、速度和目标高度。保持窗口开放，用户亲自试过后再记录反馈。自动评分和用户确认分开，未确认时标为“待用户试用”。
- 想直接进入评分后的试用窗口，用下面的命令。只做诊断可以显式加 `--viewer none`。无窗口诊断、限时预览、批量测试和离线复算不能替代用户试用。

```bash
out="artifacts/fudan_ppo_walk/$(date +%Y%m%d-%H%M%S)-accept"
scripts/mjlab.sh accept --checkpoint "$model" --height .19 --speed 2.5 --output "$out" --video
```

## 用已有验收参数重新试驾

从对应的 `recording` 读取工况和种子，用原模型重建实时仿真。程序核对模型校验值、机器人、配套策略、实际物理参数和时序。参数不匹配会报错。批量记录需要用 `--case` 指定其中一个工况，Jump 和 SMP 仍需配套文件。

```bash
scripts/mjlab.sh play --checkpoint "$model" --match-recording "$out/recording"
```

直连版 `supermimic_walk6000` 用 `--case brake` 查看直线松键。前 5.4 秒沿用连续演示的初始停车和前进段，随后保持零指令 5 秒。4500 步模型用 `--stop-decel auto` 在 26～35 cm 按车高和速度调整制动，右侧 `Stop limit` 显示内部减速度上限，单位 m/s²。见[十档本机验证](../../artifacts/supermimic/20261227-direct-4500-auto-stop-01/README.md)。省略时保留原版 1.2，`--stop-decel 3` 和 `--stop-decel 4` 用于[旧固定档对照](../../artifacts/supermimic/20261227-direct-4500-stop-compare-01/README.md)，高位可能前倾失稳。`--match-recording` 从录制恢复对应模式。

## 精确复看已验收的那一遍

GPU 单独重跑时，即便初态和指令相同，接触之后的轨迹也可能分开。核对报告就打开原来的 `recording`。以下两条命令都不重新推理或推进物理。

```bash
scripts/mjlab.sh play --recording "$out/recording"
scripts/mjlab.sh accept --task fudan_ppo_walk --recording "$out/recording" --output "$out/review" --video
```

本地回放按 P 暂停，左右键前后跳 1 秒，D 回到开头。浏览器回放用 `--viewer viser`，暂停后拖动时间条。视频按记录时间戳匹配画面和传感器数据，50 帧每秒。仿真中的车身高度指令指机身原点离平地的目标高度，刚复位时车身会从模型的起始姿态向目标调整。

## 模型与默认动作

| 任务 | 默认动作和模型要求 |
|---|---|
| `fudan_ppo_walk` | 老车串联腿，17.10 kg，拟合 G1 轮端。读取模型的指令范围。第 4000 和 4500 轮默认 19 cm、2.5 m/s，训练高度 19～22 cm |
| `2027_wheelleg_walk` | 原 2027 组合。24 cm、2 m/s，转向上限 1 rad/s |
| `2027_wheelleg_04_walk` | 04 固定云台，使用 04 独立模型和参数。24 cm、2 m/s，转向上限 1 rad/s |
| `supermimic_walk6000` | 使用第二阶段动作策略。最低停车高度 18.6 cm，低速模型限 0.5 m/s、0.5 rad/s，保留其内部速度参考与收腿补偿 |
| `fudan_ppo_step` | 复旦「上台阶3」各版用 `platform_21cm_drive` 只验最高档 210 mm，越沿后继续直行。原停车场景仍保留，50 mm 版默认 5 cm、1.1 m/s、33 cm，另有 `platform_5cm_1mps` 和 `platform_5cm_1.2mps`。多级训练版默认单级 20 cm、1.5 m/s、33 cm |
| `fudan_ppo_jump` | 5 cm 横杆，2 m/s、26 cm。另给 `--walk-checkpoint <匹配的Walk模型.pt>` 用于接近和落地。可选 `--case bar_10cm` |
| `fudan_ppo_down` | 中央开口实测落差，按对应配方过沿、减速并判断落地交接 |
| `fudan_ppo_up` | 实测三级台阶，保留模型记录的收腿前馈和登顶交接 |
| `supermimic` | 原独立策略，26 cm、0.5 m/s，保留原加速斜率、巡航、停车和末秒双轮平衡判据 |
| `bc` | 读取学生策略的观测格式，从地面起立。起立和最后 5 秒静站分别报告 |
| `smp` | 加载策略和配套动作先验。默认找模型同目录的 `smp_prior.pt`，也可给 `--smp-prior <先验.pt>`。校验配对后从地面起立 |

老车的机身、髋关节和气弹簧取自[冻结辨识参数](../../mjlab_training/configs/chuanliantui_sysid.json)。复旦和 Walk6000 使用实测轮端响应、15 ms 动作队列和 3 ms 传感器延迟，髋关节使用分组力矩响应。旧版 SuperMimic、BC、SMP 保留本任务轮端控制和时序。两台 2027 使用[各自的资产](../../mjlab_training/configs/models_and_tasks.yaml)、气弹簧表和左髋阻力，动作与传感器延迟固定为各自模型训练范围的中值。

主要输入是训练后的策略文件。Step、Down 也能读带 `interface.json` 和 `export-check.json` 的 25+125 输入 ONNX，Jump 读取带完整跳跃配方的接口文件。ONNX 使用本地 CPU 推理，物理仍为 MuJoCo Warp GPU。深度相机策略和旧车机械轮历史模型走各自专用测试。不同车辆、任务、动作先验或时序不匹配时停止，不自动换模型。

## 只验复旦最高档 210 mm，连续通过

从距上沿 1.2 m 处正对单级台阶起步，机身高度指令 0.33 m、摩擦系数 0.8。用 `--speed 2.5` 指定前进速度为 2.5 m/s，全程不发停车指令。双轮中心均过沿 15 cm 并在台面连续承重 0.1 秒后，继续测 1 秒直行。结束时检查双轮仍在台面承重，并用统一标准核对这一秒的前进速度、转向和俯仰。最长观察 9 秒，未登台、摔倒或观察不足均不通过。

该工况允许指定大于 0 且不超过 3 m/s 的速度。超过 1.5 m/s 时台面向后延长到 4 m，给过沿后直行留足距离，台阶前沿位置、高度和宽度不变。不传速度时沿用模型原始工况，50 mm 配方用 1.1 m/s，多级配方用 1.5 m/s。`--match-recording` 自动还原录制中的速度。

```bash
model=logs/mjlab/fudan_ppo_step/20261226_upstairs3_single50_700_to1700_01/model_1400.pt
out="artifacts/fudan_ppo_step/$(date +%Y%m%d-%H%M%S)-drive210"
scripts/mjlab.sh play --checkpoint "$model" --case platform_21cm_drive --speed 2.5 --output "$out" --video
```

## 如何判断结果

复现老车短促给速后松键，用 `--case short_stop --height .22 --speed 2.5`。它先静止 1.6 秒，给速 1.1 秒，第 2.7 秒目标归零，再观察 2.3 秒。模型保存有 `vx_accel_limit` 时，窗口和报告自动区分原始目标、限幅后指令与实际速度。4 m/s² 档从 2.5 m/s 减至零用 63 拍。无该字段的旧模型仍直接给速。配对检查以最后一个候选的限幅统一测试所有权重，避免把减速放缓误作训练改善。短暂加速段的速度误差包含起步响应，需结合松键时速度、触地、俯仰和停车漂移一起看。详见[短距离急停配方](../mjlab-fudan-ppo-walk.md#低位高速短距离急停)。

- 默认只跑上表的一种场景。不混入随机载荷、其他高度和历史成绩。窗口和验收采用相同的参数、指令和终止条件。可用 `--task` 指定期望任务，模型不匹配会报错。
- 连续演示按每段末 1 秒统计速度、转向、停车和姿态。另看整段机身触地、双轮承重、命令送达、高度和提前结束。第 13 秒反向切换时，先看触地时间、俯仰峰值，再看倒车误差。运动门槛沿用[统一 GPU 标准](../interfaces/20261102-unified-gpu-acceptance.md)。
- `report/acceptance.json` 的 `window_passed` 只回答这次指定动作是否达标。起立在 `rise` 单列。完整任务、跨仿真器和真机验收各有独立要求。旧协议的 `technical_thresholds_met` 不会因一次窗口演示通过而置真。
- 需要其他动作时，先用 `scripts/mjlab.sh play --checkpoint "$model" --list-cases`，把同一 `--case` 传给 `play` 或 `accept`。例如 `--case forward_2.5_0.19` 单独测 7 秒直行。速度和高度覆盖只适用于连续行走演示。稳定工况用 `accept --suite` 单独运行，保留 2 秒响应和 5 秒测量。
- 同任务对照可追加 `--baseline <旧报告的acceptance.json>`。只有动作、初态、控制周期和物理参数相同才比较。原先通过的工况丢失即记退化。
- 历史 Walk 987 例与旧诊断仍可通过 `PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_walk.evaluate --legacy --help` 查看。原 04 随机矩阵、SMP 批量起立与推倒测试、Isaac 旧环境也各自保留，均需单独选择。

## 交付前复核

1. 在 `recording/protocol.json` 核对任务、模型轮次、机器人、实际车重、控制周期和指令。老车核对辨识配置，2027 和 04 分别核对组合模型。发现错车、错模型或参数不符时，先修正加载配置，另建目录重录。
2. 在仓库根目录用刚才的 `$out` 检查原始轨迹。程序会查找同一输出目录下的 `report/acceptance.json` 和配套视频。单独复算的报告可将下面的 `"$out/recording"` 换成 `"$out/review/acceptance.json"`。

```bash
PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.motion.check_window \
  --recordings "$out/recording" --output "$out/check-$(date +%Y%m%d-%H%M%S)"
```

3. 在新目录的 `checks.json` 看 `checks_passed`，它只表示检查流程正常。每条记录的 `report_checked` 和 `video_checked` 表示是否核过相应文件。要交付视频时两者都应为真。模型本次是否达标看 `window_passed`，缺少训练权重只报告接口检查。

同一工况重跑后出现轨迹分叉时，回到原记录复看。对比两个模型时，先核对相同工况和初态，再看原先达标的动作有没有丢失。交换两份报告或把另一轮的视频放入当前目录后，校验应失败。
