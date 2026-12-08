# 2026-12-07 老车 Walk 新共享底座 3000 轮 ONNX 候选交付

此包供串联腿老车 `chuanliantui` 在保护绳下与上一版做 A/B 对照。桌面 ONNX 接口和数值核验通过，GPU 标准技术门槛未通过。**H7 负责人核对、Jetson 原机复验和真机结果均待确认。**

## 来源与训练配方

| 项目 | 记录 |
|---|---|
| 交付日期、交付人、接收人、独立复查 | 2026-12-07，训练侧导出。试跑操作者和接收人待确认，H7／Jetson 负责人复查待确认 |
| 任务与接口 | `fudan_ppo_walk`，复旦实体 25／125／6，history v3。[部署约定](../deployment-contract.md) · [实体接口](../interfaces/20261101-fudan-ppo-walk.md) |
| 本地导出源码 | `26_wheelleg`，HEAD `ff235bf9940d7d92c760960e6b09e79894b30e68`，保留既有工作区改动。HEAD 标识导出工作区，实际训练输入以下列清单为准 |
| 原训练源码 | A100 和 L40 训练使用同一套 385 个源码及资产文件。L40 [训练源码 SHA 清单](../../logs/mjlab/fudan_ppo_walk/20261207_sysid_com_lag_resume1000_to3000_01/source_sha256.json) 的 SHA-256 为 `e95db79abb0e9e6408d700baaf9c2e5e8fde6947dc5c8d3ba26973b13b28a3a9`。[A100 输入清单](../../artifacts/fudan_ppo_walk/20261207-sysid-com-lag-scratch1000-01/input-manifest.json) · [L40 输入清单](../../artifacts/fudan_ppo_walk/20261207-sysid-com-lag-resume1000-to3000-01/input-manifest.json) |
| 部署源码 | 只读核对同仓 Jetson [3000 轮历史快照](../../deployment/rl-ynzz_33/shadow-policy3000PD200/) 和 [4000 轮历史快照](../../deployment/rl-ynzz_33/shadow-policy4000PD200/)。目标设备运行版本待确认。本次无部署 PR |
| 从头训练 | A100-SXM4-80GB，4096 环境，`dr_scale=1.0`，随机种子 1，从第 0 轮到第 1000 轮。双 Adam 各累计 20,000 次更新，完整周期权重通过审计。[训练与关机报告](../../artifacts/fudan_ppo_walk/20261207-sysid-com-lag-scratch1000-01/RESULTS.md) |
| 续训与恢复 | L40，4096 环境，`dr_scale=1.0`，第 1000→3000 轮，新增 2000 完整轮。网络、双 Adam、随机数及计数逐值恢复。按仓库流程重新初始化物理回合及观测历史。双 Adam 各新增 40,000 次、累计 60,000 次更新。[训练报告](../../logs/mjlab/fudan_ppo_walk/20261207_sysid_com_lag_resume1000_to3000_01/training_report.json) · [恢复记录](../../logs/mjlab/fudan_ppo_walk/20261207_sysid_com_lag_resume1000_to3000_01/restore_report.json) |
| 共用控制 | 物理／PD／策略为 1／5／10 ms，髋 PD 20/1，轮 PD 0.1/0。轮模型 `fitted_g1_symmetric`，参数 SHA-256 `1066bec147fb6e3c2759da44288a1ac5c50caec41545ebaec4d9b73a214847d6`，轮端请求延迟约 2.713 ms。XML SHA-256 `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11` |
| 共享底座训练配方 | 以 17.10 kg 为中心，机身加重 2.2–5.2 kg 并同步缩放惯量，COM X 中心 +2.1 cm。四髋干摩擦随机化 0.2–1.8 N·m。气弹簧使用现行弹性曲线、50 N·s/m 阻尼、100–145 N 共用偏置加左右各 ±10 N，限幅 250 N。前髋后置纯延迟 5–9.5 ms、时间常数 10–16 ms，后髋两项均为 9–14 ms。髋通道绕过前置动作延迟，轮动作 FIFO 10–20 ms，观测 FIFO 0–5 ms，`gyro_x` 直通。[物理门控回执](../../artifacts/fudan_ppo_walk/20261207-sysid-com-lag-resume1000-to3000-01/validation/shared-base-receipt.json) |
| 固定实车机械验收口径 | 17.10 kg，COM X +2.1 cm，完整 `refit180` 气弹簧限幅 250 N，四髋实测摩擦依次为 1.66／1.54／1.29／1.10 N·m（LF／LR／RF／RR）。固定 Stage 0 前髋延迟／时间常数 7.218／13.129 ms，后髋 11.485／11.454 ms，轮动作延迟 15 ms，观测延迟 3 ms，`gyro_x` 直通。完整 `refit180` 曲线和固定参数用于这组验收，训练按上行口径随机化 |

源 [3000 轮 checkpoint](../../logs/mjlab/fudan_ppo_walk/20261207_sysid_com_lag_resume1000_to3000_01/model_final.pt) SHA-256 为 `be02026e097baa965c3aec2408e07d8ea64c466ae969603488eee588ba0211dc`。续训源 [1000 轮 checkpoint](../../logs/mjlab/fudan_ppo_walk/20261207_sysid_com_lag_scratch1000_01/model_final.pt) SHA-256 为 `bb108b6ce3a7058dd189eab224b25e2cac649c6369bc848b2879ced51d9cca60`。两者均与本地文件逐字节核对。

## 导出与接口核验

| 文件 | 用途 |
|---|---|
| [policy.onnx](../../exports/fudan_ppo_walk/20261207_sysid_com_lag_model3000_v3/policy.onnx) | encoder 和 actor，固定 batch 1，float32，opset 17，IR 8。SHA-256 `8ea72335630eedfae9bac2c8c2fb95af6e72bf834435fc5ba39252e06f2669c5` |
| [interface.json](../../exports/fudan_ppo_walk/20261207_sysid_com_lag_model3000_v3/interface.json) | 与历史包相同的 21 个顶层字段，记录部署接口、训练时序及训练随机化元数据 |
| [export-check.json](../../exports/fudan_ppo_walk/20261207_sysid_com_lag_model3000_v3/export-check.json) | 数值、图签名、双次导出、两份接口全字段 diff、直通证据与 Jetson 固定哈希 |
| [reference-vectors-256.npz](../../exports/fudan_ppo_walk/20261207_sysid_com_lag_model3000_v3/reference-vectors-256.npz) | 复用旧 A0-3000 包的 `obs` 和 `obs_history`，动作列由新权重重新计算 |
| [SHA256SUMS](../../exports/fudan_ppo_walk/20261207_sysid_com_lag_model3000_v3/SHA256SUMS) | 四个有效载荷逐文件 SHA-256 校验通过 |

使用仓库正式入口 `scripts/mjlab.sh fudan-ppo-walk export --checkpoint <源权重> --output <新临时目录>` 连续导出两次，两份 ONNX 逐字节一致。导出器源码 SHA-256 为 `c958fc347c81574efde2b9f4b1293d4ca62180b80eb9d8d2609707813863a1c8`。原始导出器 JSON 写的是历史 2 ms PD，打包时从 checkpoint 的 `control_timing` 与 `control` 读取 5 ms PD 并记录控制增益、轮参数和第 3000 轮。保留历史包的扁平时序字段，完整 `control_timing` 写入校验 JSON。

桌面使用仓库虚拟环境 Python 3.12.3、PyTorch 2.14.0+cu130、ONNX 1.22.0 和 ONNX Runtime 1.26.0。虚拟环境引用的外部依赖目录已不存在，本次从本机缓存临时挂接依赖，未安装包或改写虚拟环境。ONNX 全图检查通过。CPUExecutionProvider 按固定 batch 1 逐组运行全部 256 组输入，两侧输出和输入的 NaN／Inf 均为 0。最大动作绝对误差 **6.154179573059082e-6**，均值 **6.028882732304434e-7**，通过 `1e-4` 门槛。

| 字段 | 两份历史包与本候选的共同值 |
|---|---|
| `contract` | `fudan-ppo-walk-physical25-history125-critic144-v1` |
| `reset_contract` | `fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3` |
| 输入／输出 | `obs [1,25]`、`obs_history [1,125]` → `actions [1,6]`，float32 |
| 历史 | 五帧从旧到新，clip ±100，首次填同一裁剪观测 |
| 策略／PD 周期与髋轮 PD | 10／5 ms，髋 20/1，轮 0.1/0 |
| `gyro_x` | 三套训练源码快照的传感函数一致，直接取角速度并归一化，候选另有 GPU 预检回执。目标设备是否直通待确认 |

分别与 [A0-3000 接口](../../exports/fudan_ppo_walk/20261205_a0_dr100_model3000_v3/interface.json) 和 [实车 DR 4000 轮接口](../../exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3/interface.json) 核对。17 项契约和配置顶层字段中有 **16 项原值一致**。唯一一项配置差异是 `training_disturbances.action_delay_ms` 由历史的 5–15 ms 变为本次训练的 10–20 ms，该队列在 ONNX 图外，运行时接口差异为 0。其余变化为源模型哈希、ONNX 哈希、数值误差和相对 4000 轮包的迭代数差。两套图签名及操作符计数一致。[机器可读全字段 diff](../../exports/fudan_ppo_walk/20261207_sysid_com_lag_model3000_v3/export-check.json)

Jetson 历史 TensorRT 加载器对 ONNX 和引擎元数据均核对固定哈希。[3000 轮 model.hpp](../../deployment/rl-ynzz_33/shadow-policy3000PD200/deployment/jetson_rl/src/model.hpp#L4) 固定 `212b7e9829d97efe36046fb59ac8022bcd0ed6ac7af1e508641ce571f32d75d1`。[4000 轮 model.hpp](../../deployment/rl-ynzz_33/shadow-policy4000PD200/deployment/jetson_rl/src/model.hpp#L4) 固定 `3be34e5244eb729df25ad51ea570ed03c86fa3691d02e3051f506d371311aefa`。两份加载器均会拒绝直接替换。部署负责人需在目标 Jetson 核对运行版本、登记候选哈希、生成独立引擎并复验参考向量、耗时和控制时序。

## 分阶段验证与使用边界

| 阶段 | 结论 |
|---|---|
| 训练完整性 | 通过。累计 3000 轮，新增 2000 轮，权重与优化器有限，无半轮。25 条 TensorBoard 曲线连续覆盖 1001–3000 轮。[训练审计](../../artifacts/fudan_ppo_walk/20261207-sysid-com-lag-resume1000-to3000-01/validation/training-audit.json) |
| 桌面 ONNX | 双次导出一致，全图、256 组参考向量及 SHA-256 校验通过 |
| 实车机械底座 MuJoCo Warp GPU | RTX 4060 三方同夹具 987 例齐全，夹具 SHA-256 `41c592d93d386d36105154a2680f94d91877a73e8a6bd3ed27d9690acd7929d3`。标准技术门槛未通过。[GPU 报告](../../artifacts/fudan_ppo_walk/20261207-sysid-com-lag-resume1000-to3000-01/RESULTS.md) · [逐例增退](../../artifacts/fudan_ppo_walk/20261207-sysid-com-lag-resume1000-to3000-01/paired-acceptance.json) |
| H7、Jetson、真机 | H7 负责人核对待确认，Jetson 原机复验待确认，真机结果待确认 |

| GPU 指标 | A0-3000 | 新底座 1000 轮 | 新底座 3000 轮 |
|---|---:|---:|---:|
| 总通过 | 8/987 | 25/987 | 39/987 |
| 名义通过 | 8/47 | 22/47 | 28/47 |
| 随机通过 | 0/940 | 3/940 | 11/940 |
| 摔倒 | 2 | 0 | 0 |
| 高度 MAE（mm） | 11.93 | 7.01 | 4.39 |
| 随机站立峰速中位数（m/s） | 0.161 | 0.141 | 0.212 |
| 随机停车峰速中位数（m/s） | 0.163 | 0.127 | 0.206 |
| 站立 | 0/63 | 0/63 | 0/63 |
| 前进 | 1/189 | 3/189 | 9/189 |
| 后退 | 5/189 | 5/189 | 12/189 |
| 转向 | 2/378 | 16/378 | 18/378 |
| 停车 | 0/126 | 0/126 | 0/126 |
| 变高 | 0/42 | 1/42 | 0/42 |

新 3000 轮较新底座 1000 轮新增通过 25 例、失效 11 例，其中 9 例为名义工况。站立和停车峰速仍高于严格的 0.05 m/s 门槛。此包定位为保护绳下的对照候选。由负责人先核对 H7／Jetson 观测量、实际 100 Hz 策略／200 Hz PD、限值、保护门控和独立引擎，再在保护绳下与上一版进行原地站立、低速直行和停车 A/B。**两侧真机均须关闭 8 Hz `gyro_x` 低通并确认信号直通**，对照记录停车稳定段是否达到 0.05 m/s。回退使用现场核对过的上一版引擎及对应模型，归档 [A0-3000 校验清单](../../exports/fudan_ppo_walk/20261205_a0_dr100_model3000_v3/SHA256SUMS) 与 [4000 轮校验清单](../../exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3/SHA256SUMS)。
