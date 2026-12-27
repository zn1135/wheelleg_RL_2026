# H7 交付记录 · 老车 SuperMimic 4500 步自动刹车

**交给 H7 的文件是 [Jetson 离线包](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32.zip) 和 [H7.md](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/H7.md)。** 同一份说明也在 ZIP 内。只交付候选模型，未安装到车辆。目标机验证、独立复查及出力测试由 H7 负责人另行安排。

2026-12-27，训练侧 Codex 整理。任务 `supermimic_walk6000`，串联闭链老车 `chuanliantui_new_1`。训练仓、部署参照、源文件版本和控制变化见[接口记录](../interfaces/20261227-supermimic-4500-auto.md)。本轮没有改动控制器、H7 或实机服务。

| 交付物 | SHA-256 |
|---|---|
| [交接 ZIP](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32.zip) | `4ce31ab2fefa250e80636c1f13edb9b7c6b3aee9004ed453ae51301a3d6e4d18` |
| [内置自动制动的 ONNX](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/policy.onnx) | `95216e125954c3c897c856f21d1895fe16e80b852c6ceb7b97f01bb700422f86` |
| [原始推理权重](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/direct_4500.pt) | `decae5fa6c9539aa31a6523dcefdb011fd253869f0e1e08a448876314452569e` |
| [完整存档](../../logs/mjlab/supermimic_walk6000/20261227_g4_jetson_course_01/course_4500.pt) | `eaedce12b491168e59c97c562a2f75b496cc1fa4c8ebab7421933921a3edd141` |

## 来源与复现

训练配置、代码快照、辨识资产和续训过程见[原直连交付记录](20261227-supermimic-direct-can.md)。从第 2500 步续训，seed 71，第 4500 步为新增 2000 步的完整中途存档。本次固定该权重，自动制动只在推理侧启用，没有训练或导出优化器。PT 复现须显式传 `--stop-decel auto`，本包 ONNX 已内嵌自动制动。

```bash
dir=exports/supermimic_walk6000/20261227_jetson_auto_4500_v1
scripts/mjlab.sh play --checkpoint "$dir/direct_4500.pt" --case brake --height .35 --speed 2.5 --stop-decel auto
```

重新导出需原完整存档。以下命令仅生成新图，不覆盖交付包。

```bash
export PYTHONPATH=mjlab_training/src:. NVIDIA_TF32_OVERRIDE=0
mjlab_training/.venv/bin/python scripts/agent/supermimic_walk6000/export_direct_onnx.py \
  --source exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/direct_4500.pt \
  --parent logs/mjlab/supermimic_walk6000/20261227_g4_jetson_course_01/course_4500.pt \
  --auto-stop-4500 --out "artifacts/supermimic/$(date +%Y%m%d-%H%M%S)-reexport-4500"
```

## 验证

本机 RTX 4060 Laptop GPU，Python 3.12.3，PyTorch 2.14.0+cu130，ONNX 1.23.2，ONNX Runtime 1.26.0 CUDA，TF32 关闭。FP32、固定 batch 1、opset 17、IR 8。动作与记忆的单拍和连续回写最大绝对差均要求 ≤0.0001。

| 检查 | 实际结果 |
|---|---|
| 权重和图 | 完整与推理 PT 的策略参数逐项相同。[图检查](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/graph.json)通过，独立 ONNX ReferenceEvaluator 核对 256 组，误差小于 0.000001 |
| 仿真行为 | [十档数据](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/evidence/braking.csv)为本机平地 2.5 m/s 指令，26～35 cm 停车 10/10，距离 2.02～3.43 m。原连续演示短停车时段仍有前滑。详见[原始验证](../../artifacts/supermimic/20261227-direct-4500-auto-stop-01/README.md) |
| 单车图与仿真输入 | 另采十档复验数据，各自清零状态，共 10400 拍。[GPU 对拍](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/evidence/brake-ort.json)最大误差 0.00000740 |
| 历史实机日志 | [13 段 57738 拍及 800 合成拍](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/evidence/real-ort.json)最大误差 0.00000191。原始四元数和电机输入重建前 19 项逐值一致。4 拍缺采用记录，仅沿用已记命令，另有 1 拍质量未通过。日志最高 30 cm，不能据此认可高位实车行为 |
| 主机交接 | C++ 观测及状态边界检查通过。包内 256 组单拍和 10400 拍连续向量只含仿真数据，不分发实际车载输入、凭据或主机引擎 |
| 未验收 | 未在目标 Jetson 构建或实测最坏时延，未执行实机动作、起立或全地形复验。Isaac 旧环境不属于该模型链路。H7 复查及现场许可待确认 |

出现不一致时退出候选，保留原引擎、原配置和原日志。板端请先按 [H7.md](../../exports/supermimic_walk6000/20261227_jetson_auto_4500_v1/SM4500_AUTO_Jetson_FP32/H7.md) 复验，不能用旧 Walk 的三张量实现直接替换。
