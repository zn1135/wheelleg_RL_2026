# 2026-12-18 · Jump v8 6500 模型交付记录

**仅作老车 40 N·m 接 Walk 4400 平地直跳保护绳对照首测候选。统一 GPU 验收未过，未替换 Jump 5500。** 训练侧完成本地封包，接收人为 H7/Jetson 部署侧，独立复查待确认。本次没有部署代码、固件或 PR 变更。

## 来源和版本

| 项目 | 记录 |
|---|---|
| 机器人与任务 | 老车串联闭链轮腿，fudan_ppo_jump，训练配方 fudan-jump-wheel-peak-additive-short-delay-v8 |
| 接口 | fudan-jump-physical25-history125-v1，复位 fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3。沿用 [部署契约](../../../docs/deployment-contract.md)，控制时序和动作语义未改，[接线与缩放说明](README.md) |
| 训练与导出 | Wheel-Legged-Gym，26_wheelleg，560f61cedd11801868b2f6b267475063d7c3f200，工作区有改动。运行版本以冻结包和源码快照为准，未跟踪诊断脚本不参与训练 |
| 部署版本 | 仓内旧车同步来源 c673414ff85781823c89aad4e94b3bda77a89ad4。现场分支、提交、工作区、宿主、引擎及固件版本待确认 |
| [训练归档](../../../artifacts/fudan_ppo_jump/20261217-v8-short-delay-resume5500-to6500-01/) | inputs.tar.gz SHA-256 `f2f17d854a2f77e1b1d5b363d9f92cddd37108fba39394151d3bdef658fb1c25`，input-manifest.json SHA-256 `bf522285d805f540830571c02249cd40438072b3aaedba02301fba04b821afbd`。实际命令见 run-remote.sh，配置见训练目录 source 和本包 interface.json |
| XML | resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml，SHA-256 `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`，关联资产见输入清单 |
| 训练 | 2026-12-17 至 18，L40，Python 3.12.3，Torch 2.14.0，CUDA 13.0，mjlab 1.6.0，MuJoCo / MuJoCo Warp 3.11.0。种子 1，4096 环境，DR 1.0，完整恢复网络、双 Adam、随机状态和计数。仅将前后髋纯延迟下界 5/9 ms 降到 3/7 ms，上界仍为 9.5/14 ms |
| [日志及 TensorBoard](../../../logs/mjlab/fudan_ppo_jump/20261217_v8_short_delay_resume5500_to6500_l40/) | source_sha256.json 的 SHA-256 为 `ab7933129a9dd0947072c2906c498928962d2ebdb35aad831baa5eb41f1f7144`。5500→6500，新增 196,608,000 条转移，双 Adam 各增 20,000 步，250/250 回传校验通过 |

## 模型身份与回退

下表为文件 SHA-256。完整路径见 [interface.json](interface.json)，包内文件见 [SHA256SUMS](SHA256SUMS)。

| 模型 | PT | ONNX |
|---|---|---|
| Jump 6500（含编码器） | `3e4295c5a866106609eaae7943c95cbe5fa209649bde035085902d682f60aeb1` | `e8238486635a4ca61f51fe1c9902c241a957108977ff653f3c484209335b096e` |
| [Walk 4400](../../fudan_ppo_walk/20261211_walk_lowh_wheeldr_model4400_v3/) | `b4bbcc90b528184ee46870bd677c97a676f8039b3322ffe8f5aab391e34746b3` | `c7dfbdec68647809912eba8198de5dd5adde977acf8de9a29e4e6229540e5c4b` |
| [Jump 5500 续训源及回退](../20261209-sysid-peak-additive-5500/MODEL-HANDOFF.md) | `cc152c4ad34e7f757192ae6e55bcc992c44426953336bf39571d9d7c455b4481` | `8d861d51b6f5fb6a8c277f9f546dcd92295422192d8b2858888285f8315efa16` |

保留 Walk 4400 和 Jump 5500 原包、对应宿主配置与引擎。候选失败时停用候选，由部署负责人核对旧哈希和匹配引擎后回退。旧包的历史 Walk 4000 记录不代表本次配对。

## 验证结论

- 2026-12-18 本地执行 [导出命令](README.md)，退出码 0。Torch 2.14.0+cu130、ONNX 1.23.2、ONNX Runtime 1.26.0。两次独立加载导出逐字节一致。opset 17、dynamo=False，FP32 固定 obs[1,25]、obs_history[1,125] → actions[1,6]，完整图检查通过，7 Gemm、5 Elu、1 Concat。Walk 4400 PT 控制、时序、复位及正式 ONNX 输入输出匹配，速度缩放不同。
- CPUExecutionProvider，种子 6500 的 256 组最大绝对误差 8.821487426757812e-6，N11 实测 75 组为 2.86102294921875e-6。均小于 2e-5，atol=2e-5、rtol=1e-5。完整策略与独立 Policy 两组均逐值相等。N11 来自 Jump 5500 的历史观测，仅验证 v8 对同一输入的数值一致性。
- [冻结 GPU 报告、日志与逐编号结果](../../../artifacts/fudan_ppo_jump/20261217-v8-short-delay-resume5500-to6500-01/RESULTS.md)。Walk 4400，种子 20261217，重点 9 条标准组双腿最短 / 同时 ≤180 mm 持续由 164.74 mm / 65 ms 改善至 157.61 mm / 70 ms，左右差 1.76→1.09 mm。−4 ms 组 178.49 mm / 25 ms → 172.73 mm / 55 ms。标准转向左右差 3.55→13.30 mm，45 条再离轮 33→39，等时长髋限幅 3.89%→5.07%，落地俯仰 P95 12.14°→15.17°。
- Walk 6838 单独验收，每档 20 初态。5/10 cm 完整越障与技术通过均为 2/20、0/20，复测相同，两次均丢失旧成功样本。未通过。独立站立、起立与全场景行走未测，Isaac 不适用。
- H7/Jetson 负责人复查、板端 TensorRT 引擎复验、最坏推理和控制耗时、宿主交接、真机结果均**待确认**。本包未生成板端引擎或固件，未上传或切换服务。
