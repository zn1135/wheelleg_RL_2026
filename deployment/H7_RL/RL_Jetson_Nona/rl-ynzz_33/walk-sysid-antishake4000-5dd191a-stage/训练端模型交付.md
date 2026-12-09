# 2026-12-08 老车 Walk 抗抖4000 ONNX 候选交付

此包供串联腿老车 `chuanliantui` 在保护绳下与 SYSID-3000 做 A/B 对照。桌面 ONNX 接口和数值核验通过，GPU 统一技术门槛未通过。**H7 负责人核对、Jetson 原机复验和真机结果均待确认。**

## 来源与训练配方

| 项目 | 记录 |
|---|---|
| 交付日期、范围与独立复查 | 2026-12-08，训练侧候选导出。接收人和试跑操作者待确认，H7／Jetson 负责人复查待确认 |
| 任务与接口 | `fudan_ppo_walk`，复旦实体 25／125／6，`history v3`。[部署约定](../deployment-contract.md) · [实体接口](../interfaces/20261101-fudan-ppo-walk.md) |
| 本地导出源码 | `26_wheelleg`，HEAD `eeab5fe72d47d29871c60cd26e736d3ce7e06cd3`，有既有未提交改动。导出器 SHA-256 `c958fc347c81574efde2b9f4b1293d4ca62180b80eb9d8d2609707813863a1c8`。实际训练来源以归档快照为准 |
| 0→1000 | A100-SXM4-80GB，4096 环境，`dr_scale=1.0`，种子 1，双 Adam 各 20,000 次更新。[阶段报告](../../artifacts/fudan_ppo_walk/20261207-sysid-com-lag-scratch1000-01/RESULTS.md) · [输入清单](../../artifacts/fudan_ppo_walk/20261207-sysid-com-lag-scratch1000-01/input-manifest.json) |
| 1000→3000 | L40，4096 环境，`dr_scale=1.0`，从第 1000 轮恢复双 Adam、网络、随机数和计数，新增 2000 轮。[训练与导出谱系](20261207-model3000-sysid-com-lag.md) |
| 3000→4000 | L40，4096 环境，`dr_scale=1.0`，以 `--task fudan_ppo_walk --device cuda:0 --num-envs 4096 --dr-scale 1.0 --iterations 1000 --resume <SYSID-3000 checkpoint> --walk-antishake-10hz` 配合匹配的预检证明续训。双 Adam 各新增 20,000 次更新，累计各 80,000 次。Python 3.12.3、Torch 2.14.0／CUDA 13.0、MuJoCo／MuJoCo Warp 3.11.0。[训练报告](../../logs/mjlab/fudan_ppo_walk/20261208_sysid_antishake10hz_resume3000_to4000_01/training_report.json) · [恢复记录](../../logs/mjlab/fudan_ppo_walk/20261208_sysid_antishake10hz_resume3000_to4000_01/restore_report.json) · [环境证明](../../artifacts/fudan_ppo_walk/20261208-sysid-antishake10hz-resume3000-to4000-01/validation/environment.json) |
| 末段训练快照 | [训练源码 SHA 清单](../../logs/mjlab/fudan_ppo_walk/20261208_sysid_antishake10hz_resume3000_to4000_01/source_sha256.json) SHA-256 `3ca094b0c5d7be331fa62b5f09b0eaa4014e535f486208bd148aff8c9e200a3e`。[远端输入清单](../../artifacts/fudan_ppo_walk/20261208-sysid-antishake10hz-resume3000-to4000-01/input-manifest.json) SHA-256 `823a5be336703bb222aef29f246e11079fcfc64e3fe008aeed49c15afdd3d04e` |
| SYSID 共享底座 | 训练以 17.10 kg 为中心、COM X +2.1 cm、气弹簧 250 N 限幅，并沿用四髋摩擦随机化和前后髋 Stage 0 滞后链。物理／PD／策略为 1／5／10 ms，髋 PD 20/1，轮 PD 0.1/0。`fitted_g1_symmetric` 轮参数 SHA-256 `1066bec147fb6e3c2759da44288a1ac5c50caec41545ebaec4d9b73a214847d6`。XML SHA-256 `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`。[完整训练和固定验收口径](20261207-model3000-sysid-com-lag.md#来源与训练配方) |
| 本次消抖配方 | 约 70% 环境在复位时独立采样 8–12 Hz、0–1.8 rad/s 和随机初相，训练时将正弦项叠加到 actor 的 `obs[0]`，随后写入五帧历史。`action_rate` 和 `action_smooth` 各从 `−0.03` 变为 `−0.045`（×1.5）。推理沿用原有图外预处理和控制，`gyro_x` 直通。[16 环境自检](../../artifacts/fudan_ppo_walk/20261208-sysid-antishake10hz-resume3000-to4000-01/local-selfcheck.json) |

源 [抗抖4000 checkpoint](../../logs/mjlab/fudan_ppo_walk/20261208_sysid_antishake10hz_resume3000_to4000_01/model_final.pt) SHA-256 为 `81becccf64d36ae317de064e8310c3e60608c81abf402a2735d1c992d10b9269`。续训起点 [SYSID-3000 checkpoint](../../logs/mjlab/fudan_ppo_walk/20261207_sysid_com_lag_resume1000_to3000_01/model_final.pt) SHA-256 为 `be02026e097baa965c3aec2408e07d8ea64c466ae969603488eee588ba0211dc`。两份权重均已在导出前校验。

## 导出与接口核验

| 文件 | 记录 |
|---|---|
| [policy.onnx](../../exports/fudan_ppo_walk/20261208_sysid_antishake10hz_model4000_v3/policy.onnx) | 固定 batch 1、float32、opset 17、IR 8。SHA-256 `630551558fdf5cff38302f7b79625cf66722b55fd3d43d50152be944ca7acdeb` |
| [interface.json](../../exports/fudan_ppo_walk/20261208_sysid_antishake10hz_model4000_v3/interface.json) | 保留原 21 个字段名，补录 `control_timing`，记录髋／轮 PD、轮参数及 `checkpoint_iterations=4000` |
| [export-check.json](../../exports/fudan_ppo_walk/20261208_sysid_antishake10hz_model4000_v3/export-check.json) | 两次导出、ONNX 全图和数值校验、三版接口完整 diff、`gyro_x` 直通证据及 Jetson 固定哈希 |
| [reference-vectors-256.npz](../../exports/fudan_ppo_walk/20261208_sysid_antishake10hz_model4000_v3/reference-vectors-256.npz) | 逐项复用 A0-3000 的 `obs [256,25]` 和 `obs_history [256,125]`，`actions [256,6]` 由本次 PyTorch 模型重新计算 |
| [SHA256SUMS](../../exports/fudan_ppo_walk/20261208_sysid_antishake10hz_model4000_v3/SHA256SUMS) | 四份有效载荷逐文件校验，4/4 通过 |

使用 `scripts/mjlab.sh fudan-ppo-walk export --checkpoint <源权重> --output <新临时目录>` 连续导出两次，两个 ONNX 逐字节一致。正式入口的原始 JSON 仍写历史 2 ms PD，打包从 checkpoint 记录正确的 5 ms PD，保留扁平 `policy_dt_s`／`pd_dt_s`，另补录完整 `control_timing`。

桌面使用本仓虚拟环境 Python 3.12.3、Torch 2.14.0+cu130、ONNX 1.22.0、ONNX Runtime 1.26.0，沿用本机只读依赖缓存挂接。`onnx.checker.check_model` 全图通过，CPUExecutionProvider 固定 batch 1 逐组跑完 256 组。输入与两侧输出均为 0 NaN／Inf，最大动作绝对误差 **4.76837158203125e-6**，平均 **5.714100552722812e-7**，通过 `1e-4` 门槛。

| 运行时契约 | 核验值 |
|---|---|
| `contract` | `fudan-ppo-walk-physical25-history125-critic144-v1` |
| `reset_contract` | `fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3`，五帧从旧到新，裁剪 ±100，首帧重复填充 |
| 输入与输出 | `obs [1,25]`、`obs_history [1,125]` → `actions [1,6]`，float32 |
| 控制周期与增益 | 策略 10 ms、PD 5 ms，四髋 20/1，双轮 0.1/0 |
| `gyro_x` 与推理图 | 四版模型的归档传感函数一致，角速度直接读取并归一化。新图的 7 个 `Gemm`、5 个 `Elu`、1 个 `Concat` 节点与三个基线逐节点一致。训练期正弦扰动仅在仿真环境中注入。目标设备信号链待确认 |

与 [SYSID-3000](../../exports/fudan_ppo_walk/20261207_sysid_com_lag_model3000_v3/interface.json)、[A0-3000](../../exports/fudan_ppo_walk/20261205_a0_dr100_model3000_v3/interface.json) 和 [Walk-4000](../../exports/fudan_ppo_walk/20261207_a0_hip_spring_real_dr_sym_model4000_v3/interface.json) 比对，**三者的运行时接口差异均为 0**。相对 SYSID-3000，17 项既有契约与配置原值一致。相对 A0-3000／Walk-4000，16 项原值一致，训练态动作 FIFO 元数据从 5–15 ms 变为 10–20 ms。完整时序是补录的元数据，原扁平周期值一致。其它差异见模型指纹、迭代和数值验证字段。[全字段 diff](../../exports/fudan_ppo_walk/20261208_sysid_antishake10hz_model4000_v3/export-check.json)

Jetson 历史 TensorRT 加载器固定核对 ONNX 哈希及引擎元数据。[3000 轮 model.hpp](../../deployment/rl-ynzz_33/shadow-policy3000PD200/deployment/jetson_rl/src/model.hpp#L4) 固定 `212b7e9829d97efe36046fb59ac8022bcd0ed6ac7af1e508641ce571f32d75d1`。[4000 轮 model.hpp](../../deployment/rl-ynzz_33/shadow-policy4000PD200/deployment/jetson_rl/src/model.hpp#L4) 固定 `3be34e5244eb729df25ad51ea570ed03c86fa3691d02e3051f506d371311aefa`。两份快照的加载器都会拒绝直接替换。目标 Jetson 运行版本待确认，由负责人登记候选哈希后生成独立引擎，并在目标设备复验参考向量、推理耗时和控制时序。

## 分阶段验证与使用边界

| 阶段 | 状态与证据 |
|---|---|
| 训练完整性 | 通过。新增 1000 整轮，累计 4000 轮，参数及优化器有限。末段 25 条 TensorBoard 曲线覆盖第 3001–4000 轮。[训练审计](../../artifacts/fudan_ppo_walk/20261208-sysid-antishake10hz-resume3000-to4000-01/validation/training-audit.json) |
| 桌面 ONNX | 双次字节一致、全图、256 组参考向量和四项 SHA-256 通过 |
| 策略离线开环频响 | 通过离线对照确认 9–11 Hz 前后髋响应减弱。实录最强窗在 9.9–11 Hz 相对 SYSID-3000 降 10.09–11.39 dB，相对 Walk-4000 降约 7.0–11.1 dB（实测 6.94–11.15 dB）。9.0 Hz 相对 SYSID-3000 前／后髋降 10.60／9.71 dB，相对 Walk-4000 降 11.02／6.96 dB。[四频点完整数据](../../artifacts/fudan_ppo_walk/20261208-sysid-antishake10hz-resume3000-to4000-01/field-frf.json) |
| MuJoCo Warp GPU 行为 | RTX 4060、17.10 kg SYSID 实车机械底座、987 个同初态夹具。统一技术门槛未通过。夹具 SHA-256 `41c592d93d386d36105154a2680f94d91877a73e8a6bd3ed27d9690acd7929d3`。[GPU 报告](../../artifacts/fudan_ppo_walk/20261208-sysid-antishake10hz-resume3000-to4000-01/RESULTS.md) · [逐例增退](../../artifacts/fudan_ppo_walk/20261208-sysid-antishake10hz-resume3000-to4000-01/paired-acceptance.json) |
| H7、Jetson、真机 | **H7 负责人核对待确认，Jetson 原机复验待确认，真机结果待确认。** |

| 配对 GPU 指标 | A0-3000 | SYSID-3000 | 抗抖4000 |
|---|---:|---:|---:|
| 总通过 | 8/987 | 39/987 | 57/987 |
| 名义通过 | 8/47 | 28/47 | 31/47 |
| 随机通过 | 0/940 | 11/940 | 26/940 |
| 摔倒 | 2 | 0 | 0 |
| 高度 MAE（mm） | 11.93 | 4.39 | 3.79 |
| 随机站立峰速中位数（m/s） | 0.161 | 0.212 | 0.198 |
| 随机停车峰速中位数（m/s） | 0.163 | 0.206 | 0.197 |
| 站立 | 0/63 | 0/63 | 0/63 |
| 前进 | 1/189 | 9/189 | 12/189 |
| 后退 | 5/189 | 12/189 | 12/189 |
| 转向 | 2/378 | 18/378 | 32/378 |
| 停车 | 0/126 | 0/126 | 0/126 |
| 变高 | 0/42 | 0/42 | 1/42 |

相对 SYSID-3000 新增通过 22 例、失效 4 例，名义 0 退化。随机停车峰速中位数 0.197 m/s，高于 0.05 m/s 判线。离线频响的 dB 降幅只量化同一组真机观测下策略对陀螺扰动的反应，真机闭环横滚幅值仍待实测。

设备负责人核对观测顺序、实际 100 Hz 策略／200 Hz PD、限值、保护门控和独立引擎后，方可在保护绳下与 SYSID-3000 做原地站立、低速直行、停车和同指令变高 A/B。**两版真机均须关闭 8 Hz `gyro_x` 低通并核实信号直通。** 对照记录变高段 `gyro_x` 的 8–13 Hz 带通幅值，并检查停车稳定段峰速是否达到 0.05 m/s。回退使用现场已核对的上一版引擎和模型。[SYSID-3000 校验清单](../../exports/fudan_ppo_walk/20261207_sysid_com_lag_model3000_v3/SHA256SUMS)

此次交付范围为独立 ONNX 候选包及本记录。训练、部署代码和历史产物保留原样。
