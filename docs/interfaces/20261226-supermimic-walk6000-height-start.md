# 串联腿 SuperMimic 高度和起步接口

2026-12-26。Codex 在训练侧记录。仅仿真研究，未改 H7、XML、关节控制频率或旧版模型。H7 核对和独立复查待确认。

## 版本与恢复

- 从 [v2 的第 3500 步](../model-deliveries/20261226-supermimic-walk6000-stability.md) 继续。输入存档的策略版本为 `walk6000-supermimic-support-hip-wheel-v2`。新策略为 `walk6000-supermimic-height-start-v3`。世界模型仍为 `walk6000-world-hip-delay-wheel-target-v3`。
- 第一次从 v2 迁入时检查低速配方、原支撑项、稳定性配置、参数次序、更新计数和 Adam 完整性。网络维度不变，三个网络与优化器全量恢复。新控制状态从空白开始，随后严格核对 `height_start_cfg`。旧存档按原来的策略执行。
- 训练入口仍是 `ct_mjlab.supermimic_walk6000.stage2`。仅显式选择 `--height-start` 和低速 clean 配方时启用新逻辑。[实际训练源码清单](../../artifacts/supermimic/20261226-walk6000-fix03/source.sha256) SHA-256 为 `4b5931d986921b626ad086eb4e2e680c96fa4448a4b98fe3155157f01879f5a2`。运行于 [训练仓库](https://github.com/zn1135/wheelleg_RL_2026) 的 `26_wheelleg` 分支，基线 `c9cb50b04b075827454ffdf594a0dee98489992e`，含未提交与未跟踪内容。

## 控制链

[原接口](20261226-supermimic-walk6000-clean.md)中的 25 维观测、125 维历史、6 路动作顺序及 1/5/10 ms 周期均保留。新策略使用一个共享权重网络的两种方向输入，并包含每个环境独立的 6 个内部状态。只导出网络裸权重会漏掉这部分计算。

1. [HeightStart.prepare](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/height_start.py)只在观测副本中更新前进速度参考。内部状态的前五项是从旧到新的五拍速度参考，单位是放大两倍的观测值。每 10 ms 最多变化 0.02，物理值 0.01 m/s。外部请求、实际记录与评分使用原值。角速度、目标高度、上一拍已执行动作保持原语义。
2. 位置误差用第 9～12 通道的相对髋角及第 8 通道除以 5 的目标高度，两者均从 0 计数。四个髋角按左前、左后、右前、右后取 `(+ − − +) / 4`。三次多项式由当前闭链标定，只适用已核对的标称关节中心和两轮落地工况。真正的高度与接触力仅用于训练监督及验收。
3. 第六个状态为对称收腿补偿，单位与策略动作一致。每拍把估计高度和目标的误差限制到 ±0.04 m，乘以 32 和 0.01 秒后累积，限制于 −0.8～0.95。符号顺序为 `(+ − 0 − + 0)`，对两轮不直接加偏置。
4. [Actor.forward](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/stage2.py)按原车 [XZ 平面镜像](../../mjlab_training/src/ct_mjlab/rsl_rl/algorithms/symmetry.py)对输入做左右对照，同一个网络计算两行，动作反变换后平均，再加髋补偿。探索噪声只在训练采集出现。六路最终动作裁剪到 ±3，实际动作进入物理状态、历史和回放。想象从保存的内部速度参考历史和髋补偿起步，以同样规则推进，预测终止过渡宽度为 2 mm，真实低位失败线仍为 160 mm。

## 推理与复位

用 `evaluation_actor` 读取对应存档，单独一批环境开始时执行 `actor.control.reset()`。每个控制拍仅调用一次 `actor.act(obs, history)`，传入原始任务观测及五帧历史。批次内部只有部分环境结束时，调用 `actor.control.reset(done)`，其中 `done` 是与批次同设备、长度等于环境数的布尔掩码。换一批环境也要清空旧状态。验证时记录原始请求以及发给电机的动作。实际姿态和速度不能从仿真器真值馈入策略。

[本机预检](../../artifacts/supermimic/20261226-walk6000-fix03/pre/verify01/height.json)和 [G4 预检](../../artifacts/supermimic/20261226-walk6000-fix03/g4/checks/height.json)逐项核对复位、回放和 24 步推理一致性，未更新任何参数。导出、实时控制预算、板端状态管理、起立和真机均未验证。

## 单独的轮速反馈推理文件

仅策略版本为 `walk6000-supermimic-height-start-wheel-feedback-v1` 或 `walk6000-supermimic-height-start-wheel-feedback-v2` 且标有 `inference_only=True` 的文件加载 [WheelFeedback](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/height_start.py)。训练期间没有使用这项修正。原始第 3500 步、所有 G4 存档以及未带此标记的平均策略仍按各自原版本执行。完整存档可用于后续研究，推理文件没有世界模型、价值网络和优化器，不能用于续训。

速度修正只使用原始历史。按 [frame()](../../mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk.py) 的 0 起始编号，15 和 18 分别为左右轮角速度乘 0.05。先按[轮轴符号和半径](../../mjlab_training/src/ct_mjlab/wheel_odometry.py)将两轮相减，乘 0.5 和 0.06 m，再除以 0.05，对 5 帧取平均。轮胎滑动时它与机身速度存在偏差，只作平地推理输入。验收用独立记录的真实运动。

- 额外保存一项以 m/s 为单位的速度补偿。目标前速绝对值大于 0.05 m/s，且当前轮速方向与目标一致、偏差小于 0.28 m/s 时，按截断后的误差乘增益和 0.01 秒累加。第一版截到 ±0.2 m/s，增益 1.2，每拍最多累加 0.0024 m/s。第二版截到 ±0.06 m/s，增益 0.85，每拍最多累加 0.00051 m/s，以减轻车身刚起步时的过度补偿。两版补偿总量都限制在 ±0.2 m/s，外部最高请求 0.5 m/s 时，内部参考最高可到 0.7 m/s。该限制不保证实测速度上限。
- 反向指令与上一拍内部参考异号时清空旧补偿。目标绝对值不超过 0.05 m/s 时清空累积量，以估速乘 −0.2 做制动补偿，上限 ±0.08 m/s。修正后仍以 1 m/s² 限制内部参考的变化。偏航和高度指令原样保留。
- 原始观测及历史仍由环境维护，不能把私有速度写回原始缓冲区。复位调用与上文相同，额外状态同步清零。[接口检查](../../artifacts/supermimic/20261226-walk6000-fix03/feedback/interface.json)核对同权重、输入不变、动作限幅、局部复位与换向。

[第一版推理复测清单](../../artifacts/supermimic/20261226-walk6000-fix03/eval-feedback/source.sha256)与[第二版清单](../../artifacts/supermimic/20261226-walk6000-fix03/eval-limited/source.sha256)都基于 G4 快照，只有 `height_start.py`、`stage2.py` 两项不同，另加独立检查脚本。第二版加载器保留第一版的速度修正幅度。[第二版接口检查](../../artifacts/supermimic/20261226-walk6000-fix03/limited/interface.json)核对首拍修正量和总量上限。行为证据和使用范围见[本轮交付记录](../model-deliveries/20261226-supermimic-walk6000-height-start.md)。
