# 老车 Walk 8300 混合地形策略接口

2026-12-30，训练侧由 Codex 整理。供 Jetson 和 H7 负责人核对，独立复查、板端时序和实机验证待确认。

| 项目 | 说明 |
|---|---|
| 机器人 | 老车 `chuanliantui_new_1` 实体闭链，任务 `fudan_ppo_walk`。实物版本待核实 |
| 基线 | [Walk 7000](../model-deliveries/20261222-walk-rev10-push-model7000.md) 的张量和历史格式。训练接续自 7800 轮 |
| 策略接口 | `fudan-ppo-walk-physical25-history125-critic144-v1` |
| 复位与历史 | `fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3` |
| 时序 | [Jetson 直连约定](20261227-fudan-direct-can.md) `chuanliantui-jetson-direct-5ms-v1` |
| 导出 | [interface.json](../../exports/fudan_ppo_walk/20261230_walk_mixed_200mm_model8300_v3/interface.json) 与 [校验结果](../../exports/fudan_ppo_walk/20261230_walk_mixed_200mm_model8300_v3/export-check.json) |
| 版本与验证依据 | [模型交付记录](../model-deliveries/20261230-walk-mixed-model8300.md)，含训练及部署参照版本、文件校验值、验证结果和回退说明 |

## 推理端要核对的变化

| 项目 | 7800 轮 | 8300 轮 |
|---|---|---|
| 目标车高 | 19～22 cm | 26～30 cm，传入米，乘 5 |
| 速度与转向 | 前后 ±2.5 m/s，普通转向和专项原地自转 | 前后 ±2.5 m/s，转向 ±2 rad/s，独立采样 |
| 前后速度指令 | 4 m/s² 限幅 | 保持。策略每 10 ms 最多变 0.04 m/s，复位从零开始，图外处理 |
| 训练动作与反馈 | 动作延迟 10～20 ms，传感延迟 0～5 ms | 六路动作等 5 ms，七路反馈按实测组合采样。固定仿真反馈回看 1、5、5、4、4、1、1 ms，依次为 IMU、四髋、双轮 |

`interface.json` 中 `sensor_delay_ms` 的 5 ms 是训练缓冲区的最大回看时长。实机不额外叠加仿真延迟、噪声或电机响应。随机出生和地形仅在训练环境中生成。切换模型时要同时核对高度、转向、速度限幅和时序。

## 不变的接口

- ONNX opset 17，单车 float32 输入 `obs[1,25]`、`obs_history[1,125]`，输出 `actions[1,6]`。图内含历史编码器和动作网络。输入归一化、五帧历史、动作裁剪和电机控制在图外。
- 当前帧按下表组装，裁剪至 ±100。复位用同一帧填满五帧，此后每拍丢最旧一帧、追加当前帧，按旧到新展开。末帧与当前帧一致。上一动作使用裁剪后的动作。
- 机体前方为 +x，偏航命令按机体竖轴定义。实机 IMU 原始四元数按直连约定变换为 `(w,-y,x,z)`，归一化并施加一次 −2° 俯仰参考。已转换的输入不重复变换。

| 观测区间（右端不含） | 字段与单位 |
|---|---|
| 0～3 | 机体系角速度 rad/s × 0.25 |
| 3～6 | 机体系投影重力 xyz |
| 6～9 | 前后速度 m/s × 2，偏航速度 rad/s × 0.25，高度 m × 5 |
| 9～13 | 左前、左后、右前、右后四髋相对默认位置的角度 rad |
| 13～19 | 左前髋、左后髋、左轮、右前髋、右后髋、右轮，速度 rad/s × 0.05。仿真按 1 ms 角差回绕采样 |
| 19～25 | 上一拍的六个动作，顺序与六轴速度相同 |

动作按 `lf0, lf00, lfwheel, rf0, rf00, rfwheel` 排列，输出裁剪至 ±100。四髋默认角约为 −0.604721、0.608324、0.604720、−0.608324 rad，精确值见校验结果。髋目标为默认角加动作 × 0.5 rad，受参考角 ±3.14 rad 约束。轮目标为动作 × 10 rad/s，限 ±150 rad/s。髋、轮比例/微分增益分别为 20/1 和 0.1/0，力矩上限分别为 40 和 3.9 N·m。物理、电机、策略周期分别为 1、5、10 ms。

权威实现见 [观测和历史](../../mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_walk/fudan_ppo_walk.py)、[直连时序](../../mjlab_training/src/ct_mjlab/envs/chuanliantui/direct_can.py)、[电机目标](../../mjlab_training/src/ct_mjlab/envs/chuanliantui/huananhu_action.py)及 [Policy.forward](../../mjlab_training/src/ct_mjlab/fudan_ppo_walk/export.py)。本包只交付行走策略，不含起立、接管许可和停机保护。部署侧先离线复核参考向量，再单独核对实机映射、控制周期和保护逻辑。未变更部署代码或授权实车使用。
