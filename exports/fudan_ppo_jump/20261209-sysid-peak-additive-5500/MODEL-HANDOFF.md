# Jump 5500 模型交付记录

| 项目 | 内容 |
|---|---|
| 日期、交付、复查 | 2026-12-09，训练侧。Jetson/H7 部署负责人待核对 |
| 对象 | 旧车串联闭链轮腿，`fudan_ppo_jump`，固定 17.10 kg 实车参数仿真 |
| 用途 | 抗抖 Walk 4000 + Jump 5500 平地单次起跳的仿真／真机对照 |
| 训练来源 | `26_wheelleg` 冻结包基线 `5dd191adc45c852ec7299e766c893078259c6a93` 加当时工作区快照。以训练归档的 input-manifest、source_sha256 和 source 目录识别实际运行源码 |
| 导出来源 | `26_wheelleg`，导出工作区头见 interface.json。沿用策略加载与历史 Jump 5200 导出器的 encoder／actor 结构 |
| 部署来源 | 仓内旧车部署同步源 `c673414ff85781823c89aad4e94b3bda77a89ad4`。现有生产 Walk stage 见 interface.json，运行中的二进制版本待现场核对 |
| 训练 | NVIDIA L40，4096 环境，种子 1，DR 1.0，恢复完整 4500 网络、双 Adam、RNG 和计数。仅增加 `wheel_peak_gain=64` 后续训 1000 轮 |
| 恢复源 | Jump 4500，SHA-256 `20e88131778d0086fa29830ea833eb8f4becfd826533fd9644bd725832371202` |
| 机器人 XML | `resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml`，训练包 SHA-256 `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11` |
| 模型与日志 | `logs/mjlab/fudan_ppo_jump/20261209_sysid_peak_additive_resume4500_to5500_01/`，包含 5500 权重、训练报告、恢复记录及 TensorBoard |
| 模型来源校验 | checkpoint、ONNX 和参考文件 SHA-256 见 interface.json 和 SHA256SUMS |
| H7 固件 | 此次为模型包准备，关联部署 PR 不适用，现场固件版本与独立复查待核对 |

训练详细命令在训练归档的 `run-remote.sh`，运行时、环境与文件 SHA-256 见 `validation/environment.json`、`input-manifest.json` 和训练目录的 `source_sha256.json`。训练使用 Python 3.12、mjlab 1.6.0、MuJoCo Warp 3.11.0、PyTorch 2.14.0。导出工具准确版本见接口 JSON。

| 验证阶段 | 结果 |
|---|---|
| GPU 训练及恢复 | 5500 预算完成，训练回传审核通过。证据见训练归档 validation |
| 本机 GPU 行为 | 平地全程 Jump 最高双轮 34.19 cm，配对 28.72 cm。隧道 0/140 严格通过 |
| ONNX 图与 CPU 数值 | 256 组通过，最大误差 9.5367431640625e-06，详见 interface.json |
| Jetson TensorRT 与实测延迟 | 待执行，SSH 连接超时。独立验证入口见 README |
| 宿主切换与真机 | 待联调，既有 Walk 4000 作为停用跳跃时的对照。H7 负责人待确认 |

训练归档 `artifacts/fudan_ppo_jump/20261209-sysid-peak-additive-resume4500-to5500-01/` 的 `RESULTS.md` 保存平地、横条和隧道成绩。复导出从仓库根目录使用本仓 mjlab 虚拟环境运行 `export_jump5500.py <Jump PT> <Walk PT> <新目录>`。建议先完成独立 stage 验证，再进行真机流程。
