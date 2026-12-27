# 串联腿老车 SuperMimic 4500 步自动刹车接口

2026-12-27，训练侧整理，交给 H7 部署负责人。上板与独立复查待确认。机器人 `chuanliantui_new_1`，任务 `supermimic_walk6000`。部署时首先阅读包内 [H7 接入交接](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/H7.md)。

| 项目 | 版本与依据 |
|---|---|
| 训练仓 | [wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026)，`26_wheelleg`，基线 `c9cb50b04b075827454ffdf594a0dee98489992e`，带工作区改动。实际策略源码 SHA-256 为 `931b78adefc7da711f84bb6382eb4ca942aca75b13c07f8aab31c18ad00d9864` |
| 部署侧参照 | [RL-Deployment](https://github.com/ynzz33/RL-Deployment)，`codex/jetson-direct`，基线 `5804223576363cd79cb7ee4820504983a4b5fc2a`，已有本地改动。仅查阅，实车已装版本待核 |
| 推理图 | 沿用 [直连旧版](20261227-supermimic-8500-onnx.md) 的 `walk6000-supermimic-course-direct-v2`，新增必核对的 `stop_decel_profile=direct-height-stop-v2` 和 `steps=4500`。只按张量形状无法区分两个版本 |
| 权威实现 | [CourseActor.forward 和 auto_stop](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/terrain_policy.py)、[导出入口](../../scripts/agent/supermimic_walk6000/export_direct_onnx.py)、[机读接口](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/interface.json) |

## 控制与状态

- 25 维当前观测、139 维内部状态、六个关节目标的顺序和缩放见 [H7 接入交接](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/H7.md)。四个独立 FP32 张量，输入为 `obs` 和 `memory_in`，输出为 `actions` 和 `memory_out`。复位时清零，每个有效的 10 ms 请求只接收一次返回状态。旧 PPO 的 125 维历史不兼容。
- 只在前进和偏航指令同时为零、目标高度至少 0.26 m 且没有跳跃动作时使用新制动。取髋角估算高度与命令高度较大者 H，上一拍速度参考为 v。减速度上限为 `clip(1.75 + 32 × clip(0.35 − H, 0, 0.06) + 0.9 × (|v| − 1.25), 0.9, 4)`，高度单位 m，速度单位 m/s，限幅单位 m/s²。
- 高位使用轮速反馈补偿前漂。内部参考不超过 0.15 m/s 且滤波轮速小于 0.08 m/s 时，复用记忆下标 129 的积分项修正余速。离开停车阶段后清理停车补偿，保持原有网络维度。ONNX 已包含整套逻辑，不应在外部叠加同一制动或在外部重建积分状态。
- [直连机械接口](20261227-supermimic-direct-can.md)的闭链映射、PD 增益、轮端响应、机体坐标和六轴顺序不变。仿真周期 1/5/10 ms，实际控制沿用原有安全门控。未经车端核对不放宽高度、力矩、速度或保护参数。

## 交付边界

按[模型交付记录](../model-deliveries/20261227-supermimic-4500-auto-H7.md)的校验值识别文件。对照部署仓的 `src/control/rl/tensorrt_policy.cpp`、`rl_controller.cpp`、`src/robot/config/board_parameters.cpp` 与目标机实际代码。旧加载器只接受三张量，普通 Walk 的机高上限为 30 cm。新图只在独立入口试验。旧版回退保留在用发布、控制器和原配套模型，不能复用新图的记忆。

训练侧完成本机仿真、ONNX 数值核验和离线示例。H7 负责人接手目标 Jetson 的构建、独立数值复核、无出力旁路、全链路时限和现场安全检查。未修改 H7 固件或部署仓。
