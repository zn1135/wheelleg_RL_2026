# 2026-12-07 老车 Walk 4000 轮 ONNX 交付

此包供串联腿老车（`chuanliantui`）在保护绳下与 A0/DR100-3000 做 A/B 对比。桌面 ONNX 接口与数值核验通过，GPU 技术验收未通过。H7 负责人核对待确认，Jetson 原机推理与真机结果待确认。

## 来源与训练配方

| 项目 | 记录 |
|---|---|
| 交付日期、交付人、接收人、独立复查 | 2026-12-07，训练侧导出，操作者与 H7 负责人待确认 |
| 任务与接口 | `fudan_ppo_walk`；复旦实体 25/125/6，history v3。参见 [部署约定](../deployment-contract.md) 和 [实体接口](../interfaces/20261101-fudan-ppo-walk.md) |
| 本地导出源码 | Wheel-Legged-Gym 仓库 `26_wheelleg`，HEAD `782d675f01403df63d2e98936d36e51c38aab056`，工作区有既有改动。HEAD 仅标识导出工作区 |
| 原训练源码 | 按本次训练的 [文件哈希清单](../../logs/mjlab/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_resume3000_to4000_01/source_sha256.json) 核对。该清单 SHA-256 为 `2d22e47ff59e1be323fd3f3b2fa573c96bc16404ffa41af2649f582aad2a60aa`。训练时的完整 Git 提交、原始命令行、seed 和运行设备待核实 |
| 部署源码 | 同仓提交下的 [Jetson 3000 轮历史快照](../../deployment/rl-ynzz_33/shadow-policy3000PD200/)；实际 Jetson／H7 运行版本待核实。无关联 PR |
| 续训与恢复 | 实际 512 环境，A0/DR100 第 3000 轮续训到第 4000 轮，新增 1000 完整轮，双 Adam 各新增 20,000 步，起始网络、双 Adam 和 RNG 逐值恢复。[训练报告](../../logs/mjlab/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_resume3000_to4000_01/training_report.json) · [恢复记录](../../logs/mjlab/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_resume3000_to4000_01/restore_report.json) |
| 本轮配方 | 四髋干摩擦 DR `[0.2, 1.8] N·m`，气弹簧偏置 DR `[100, 150] N/侧`、上限 `220 N`，对称损失系数 `1.0` |
| A0 控制与物理 | 训练积分／PD／策略为 1／5／10 ms，髋 PD 20/1，轮 PD 0.1/0，动作／观测随机延迟 5–15／0–5 ms。XML SHA-256 为 `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`。轮模型为 `fitted_g1_symmetric`，参数 SHA-256 为 `1066bec147fb6e3c2759da44288a1ac5c50caec41545ebaec4d9b73a214847d6` |

源 [4000 轮 checkpoint](../../logs/mjlab/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_resume3000_to4000_01/model_final.pt) SHA-256 为 `02db3276742e1433101ed6798d19313e9d2e98166ba9523e8d1109ab688c6c71`。续训源 [3000 轮 checkpoint](../../logs/mjlab/fudan_ppo_walk/20261205_a0_dr100_resume1000_to3000_01/model_final.pt) SHA-256 为 `b96304ec2ee8e7f24cb85af3d75d42f3e021a9bc95c782f74cab75246b327bb6`。

## 导出与接口核验

| 文件 | 用途 |
|---|---|
| [policy.onnx](../../exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3/policy.onnx) | encoder 和 actor，固定 batch 1，float32，opset 17，IR 8。SHA-256 `6ba381ee05e7e143d3ea2893d1e77cd47ac0048e11f8bf14922a18d9b61dbdc0` |
| [interface.json](../../exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3/interface.json) | 部署接口与训练时序 |
| [export-check.json](../../exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3/export-check.json) | 数值结果、全字段差异、实际 ONNX 图签名与 Jetson 固定哈希证据 |
| [reference-vectors-256.npz](../../exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3/reference-vectors-256.npz) | 复用 3000 轮包的 `obs` 和 `obs_history`，`actions` 为 4000 轮的 PyTorch 输出 |
| [SHA256SUMS](../../exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3/SHA256SUMS) | 四个有效载荷的 SHA-256，逐文件校验通过 |

通过仓库入口 `scripts/mjlab.sh fudan-ppo-walk export --checkpoint <源权重> --output <新临时目录>` 生成 ONNX。导出器源码 SHA-256 为 `c958fc347c81574efde2b9f4b1293d4ca62180b80eb9d8d2609707813863a1c8`。入口会在原始 JSON 写入历史 2 ms PD，打包时从源 checkpoint 读取 `control_timing` 和 `control`，将 PD 记录为 5 ms 并补齐轮参数、控制增益和轮数。两次导出的 ONNX 逐字节一致。

桌面使用 Python 3.12.3、PyTorch 2.14.0+cu130、ONNX 1.22.0、ONNX Runtime 1.26.0 CPUExecutionProvider。ONNX 全图检查通过。256 组固定 batch 1 参考向量均通过，最大动作绝对误差为 **5.7220458984375e-6 < 1e-4**，均值 **5.714355211239308e-7**，输入与两侧输出均为有限数。校验可从仓库根目录执行 `cd exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3 && sha256sum -c SHA256SUMS`。

| 字段 | 3000 轮与 4000 轮共同值 |
|---|---|
| `contract` | `fudan-ppo-walk-physical25-history125-critic144-v1` |
| `reset_contract` | `fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3` |
| 输入／输出 | `obs [1,25]`、`obs_history [1,125]` → `actions [1,6]`，float32 |
| 历史 | 五帧按旧到新排列，clip ±100，初次填同一裁剪观测 |
| `policy_dt_s`／`pd_dt_s` | 0.01／0.005 |
| 髋／轮 PD | 20/1、0.1/0 |

与 [3000 轮接口](../../exports/fudan_ppo_walk/20261205_a0_dr100_model3000_v3/interface.json) 的 17 个契约及配置字段逐项一致，字段集合一致。四处值变化为 `checkpoint_sha256`、`onnx_sha256`、`cpu_onnx_max_abs_error` 和 `checkpoint_iterations`，见 [机器可读 diff](../../exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3/export-check.json)。

Jetson 历史快照的 TensorRT 加载器按 [模型头文件](../../deployment/rl-ynzz_33/shadow-policy3000PD200/deployment/jetson_rl/src/model.hpp#L4) 中固定的 ONNX 哈希核验转换和引擎元数据，目前会拒绝直接替换候选文件。张量读写逻辑具备相同接口。实机前由部署负责人核对运行版本，为候选登记新的模型指纹，生成独立的 TensorRT 引擎并用本包参考向量复验原机输出和耗时。

## 分阶段验证与使用边界

| 阶段 | 结论 |
|---|---|
| 训练完整性 | 实际停在 4000 轮，权重有限，无半轮。[训练审计](../../artifacts/fudan_ppo_walk/20261207-hip-spring-real-dr-sym-resume3000-to4000-01/training_audit.json) |
| 标准底座 MuJoCo Warp GPU | 名义 50 N 底座，完整 987 同夹具，整体 181→36 通过，名义 47→20，151 例退化、6 例新增 |
| 实车机械底座 MuJoCo Warp GPU | 固定四髋非对称摩擦、refit180 和 15 ms 往返延迟，完整 987 同夹具。通过 3→59，摔倒 64→0，高度 MAE 32.3→3.6 mm。两模型均未摔倒的 336 个直走样本中，腿摆角差 P95 7.57°→2.46°，下降 67.5%；腿长差 P95 39.69→8.69 mm，下降 78.1% |
| 站立与停车 | 实车底座站立 0/63，停车 0/126。4000 轮随机站立的稳定窗水平峰速中位数为 0.181 m/s，严格门槛为 0.05 m/s。随机停车仅 4/120 例有可评分停车峰速，双方共同有效窗口为 0/120 |
| 板端、Jetson、真机 | H7 侧部署核对与真机结果待确认。未在本次交付连接实机运行 |

[完整 GPU 对照报告及视频](../../artifacts/fudan_ppo_walk/20261207-hip-spring-real-dr-sym-resume3000-to4000-01/RESULTS.md)。闭链平地仿真采用两组各 987 例、同初态、同指令、同随机种子的方案。保护绳 A/B 前，优先在目标 Jetson 复验参考向量和实际 100 Hz／200 Hz 时序，再按相同时序与限值对照低速直行和停车。以实录的峰速是否回到 0.05 m/s 以内、姿态及保护门控是否稳定评估试跑，之后再决定 Step／Jump 是否开展各自验证。回退使用 [A0/DR100-3000 导出包](../../exports/fudan_ppo_walk/20261205_a0_dr100_model3000_v3/SHA256SUMS) 及经现场核对的对应引擎。
