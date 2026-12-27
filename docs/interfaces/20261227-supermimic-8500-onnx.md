# 直连老车 SuperMimic 第 8500 步 ONNX 接口

2026-12-27，Codex 训练侧核对。供用户、Jetson 部署侧离线复验和无出力影子接入。独立复查与现场负责人确认待完成。仅处理 `chuanliantui_new_1` 串联闭链老车的 `supermimic_walk6000`。

- [原始 PT 契约](20261227-supermimic-direct-can.md)和新 ONNX 均为 `walk6000-supermimic-course-direct-v2`。权重、观测含义、动作和时序不变。原先在 CourseActor.act 中维护的内部记忆变成显式输入输出。旧 PPO 的 25 / 125 / 6 三绑定不能用这份图。
- 训练仓 [wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026) 分支 26_wheelleg，HEAD c9cb50b04b075827454ffdf594a0dee98489992e，有既有和本轮未提交文件。[实跑训练快照](../../artifacts/supermimic/20261227-jetson-course-01/verified-source/source.sha256)与[导出脚本指纹](../../artifacts/supermimic/20261227-jetson-onnx8500-01/sealed/SEAL)为本次依据。
- 只读核对 [RL-Deployment](https://github.com/ynzz33/RL-Deployment) 分支 codex/jetson-direct，HEAD 5804223576363cd79cb7ee4820504983a4b5fc2a，已有本地更改。参考 `src/robot/estimation/feedback_estimator.cpp`、`src/control/rl/rl_controller.cpp`、`src/control/rl/tensorrt_policy.cpp`。部署仓、硬件配置、CAN 和自启动服务都未改。当前设备实际版本待现场核对。

## 接入

| 张量 | 类型与形状 | 对应操作 |
|---|---|---|
| obs | FP32 [1,25] | 原车已构造观测。使用前 19 项，最后 6 项在此图中不读取 |
| memory_in | FP32 [1,139] | 按代次复位为零，此后一次有效策略请求只接收一次前序状态 |
| actions | FP32 [1,6] | 模型动作 LF、LR、LW、RF、RR、RW。不能当作力矩 |
| memory_out | FP32 [1,139] | 按序号和代次单独接收。禁止与输入缓冲原位重叠 |

- 固定 batch 1、ONNX opset 17、IR 8。角速度 ×0.25，原始 IMU 四元数映射为 w、−y、x、z，归一化后构造重力方向，再应用一次 −2° 俯仰参考。模型前速、偏航角速度、机高尺度为 2、0.25、5。保持原有关节零位、方向、周期回绕和物理反馈采样，四髋相对标称角按 LF、LR、RF、RR 排列，六轴速度按动作顺序乘 0.05。
- 内部状态 0～124 是从旧到新的五帧历史，125～132 是参考、滤波、积分、相位和初始化状态，133～138 是内部基础动作。首拍由图内填充历史。复位、退出、输入失效或代次改变必须丢弃旧状态。原有 PD 和保护链不在图中。仿真使用 1 ms 物理步，PD 5 ms，策略 10 ms。延迟、噪声、转矩响应都不在 ONNX 内。
- 机高超过 0.45 m 的命令会触发跳跃逻辑。保留策略原有的髋位置与轮速尺度、增益和保护上限，详见[原控制契约](20261227-supermimic-direct-can.md)。本次没有下发，也没有授权修改上位机或板端控制逻辑。

[机读接口](../../exports/supermimic_walk6000/20261227_jetson_direct_8500_v1/SM8500_Jetson_FP32/interface.json) · [部署说明](../../exports/supermimic_walk6000/20261227_jetson_direct_8500_v1/SM8500_Jetson_FP32/INTEGRATION.md) · [独立状态示例](../../scripts/agent/supermimic_walk6000/jetson_direct_state.hpp) · [交付与验证](../model-deliveries/20261227-supermimic-8500-onnx.md)

仅用该次验证过的 ONNX 在目标 Jetson 上构建和核对引擎。不能直接复用 G4 引擎，见 [NVIDIA TensorRT Support Matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)。部署适配完成前保持旧入口不变，撤销本次影子试验只需停止离线程序。
