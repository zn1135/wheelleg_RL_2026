# 2026-12-27 老车 SuperMimic 8500 步 Jetson 测试包

**G4 数值复验通过。供用户在目标 Jetson 上离线复验与无出力影子测试。** Codex 训练侧整理，设备端构建与独立复查待确认，未接入实车或下发任何电机指令。无部署仓改动、提交或 PR。

[交接 ZIP](../../exports/supermimic_walk6000/20261227_jetson_direct_8500_v1/SM8500_Jetson_FP32.zip) · [包内说明](../../exports/supermimic_walk6000/20261227_jetson_direct_8500_v1/SM8500_Jetson_FP32/README.md) · [四张量接口与仓库版本](../interfaces/20261227-supermimic-8500-onnx.md) · [原始训练、配置和模拟结果](20261227-supermimic-direct-can.md)

| 文件 | SHA-256 |
|---|---|
| [完整存档](../../logs/mjlab/supermimic_walk6000/20261227_g4_jetson_course_01/course_8500.pt) | `d2f33cfb8f7351e3672ec822c55dbbf698f00c25a23cccad4792efac3aa9a19b` |
| [推理 PT](../../artifacts/supermimic/20261227-jetson-course-01/on-g4/policy/direct_8500.pt) | `70c410f0c9661ae2552246c87aa4a73b1260bc495977b0bf2c82e47bb25bd7b8` |
| [ONNX](../../exports/supermimic_walk6000/20261227_jetson_direct_8500_v1/SM8500_Jetson_FP32/policy.onnx) | `179460507fd69690301d67e9909e65766e85ef82ed6b694afb2ce0d78ce7540f` |
| 交接 ZIP | `270bbb21127751d5eeb785aead46dcf4c0b0a43194f2bde11daffaee5a5214e9` |

## 核验

2026-12-27 北京时间，Colab G4，RTX PRO 6000 Blackwell Server Edition，Python 3.12.3，PyTorch 2.14.0+cu130，ONNX 1.23.2，ONNX Runtime GPU 1.26.0，TensorRT 10.14.1.48.post1。ONNX Runtime 使用本次隔离运行库，检查 CUDA 算子落点并关闭 TF32。[执行器配置说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)提供 use_tf32 的定义。仅在 G4 执行模型导出与推理，训练更新为 0。

| 核对 | 实际结果 |
|---|---|
| 权重与图 | 核对完整存档和推理 PT 的策略张量逐值相同，图检查通过，固定 FP32、batch 1、opset 17、IR 8 |
| 参考 | 原生 CourseActor.act 逐拍回放，不读取旧策略输出作为真值。完整 13 段 57,738 个请求，57,734 个实际采用，其中 57,733 个质量合格。另有 800 个合成输入，全部保留。每段独立复位 |
| 单拍与连续回写 | 六动作、139 维状态均按全量最大绝对误差 ≤0.0001。ORT 连续最大 0.000002265，TRT 连续最大 0.000004650。独立 ReferenceEvaluator 的 256 组最大误差小于 0.000001 |
| 原始传感器 | 欧拉角近似方案超限，改为部署原四元数映射后全部 57,738 拍传感器输入一致。另有四个未采用的尾部请求不能独立核对首次 PD 命令，保留日志原命令。端到端动作最大误差 0.000004650 |
| 封装 | ZIP 解压后重建引擎并回放，再加载新引擎复跑，返回码均为 0。篡改副本在构建前被拒绝。未分发 G4 平台的 engine 或板端库 |
| 未验收 | 目标 Jetson 的 TensorRT 兼容性、最坏延迟、护栏、复位与实车闭环均待核对。此前 26 cm 连续驾驶仍未通过急停和反向，起立未测，不允许据此判断可以落地自主行驶 |

[逐段验证与逐帧误差](../../exports/supermimic_walk6000/20261227_jetson_direct_8500_v1/SM8500_Jetson_FP32/VALIDATION.md) · [命令、日志与复现](../../artifacts/supermimic/20261227-jetson-onnx8500-01/README.md) · [解压复验回执](../../artifacts/supermimic/20261227-jetson-onnx8500-01/sealed/package-test.json)

本次包不覆盖旧控制器或模型槽。原版本仍可按[直连训练记录](20261227-supermimic-direct-can.md)复核。建议先在目标设备执行包内离线检查，出现任何绑定、标定或误差不一致即保留原部署，交由部署方复核。
