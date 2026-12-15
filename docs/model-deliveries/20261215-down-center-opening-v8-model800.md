# 2026-12-15 老车 Down 中央开口 v8 第 800 轮候选交付

**放行状态为红灯，暂缓带保护绳上机。** 本包供 H7／Jetson 接口复查和原机离线验证。通过机械承载、原机时序、切换逻辑与运动风险复核并获得现场放行后，**仅限保护绳下限定工况首测**。H7/Jetson 负责人复查、原机引擎复验与真机结果均待确认。

训练侧整理，接收人、独立复查人、现场操作人和部署仓实际版本待确认。对象为老车串联腿闭链机构 `chuanliantui`，任务 `fudan_ppo_down`，目标为 RMUC 2027 中央开口下台并切回 Walk 停车。本次只交付 Down 的 ONNX 候选，现场仍需独立的 Walk 引擎和模式控制。关联 PR、板端编译及烧录均未执行。[部署约定](../deployment-contract.md) · [Walk 4400／5000 交付记录](20261211-model4400-5000-walk-lowh-wheeldr.md)

## 交付包与校验

| 产物 | SHA-256 |
|---|---|
| [源检查点 model_800.pt](../../logs/mjlab/fudan_ppo_down/20261215-075613_center_opening_v8_1000_l40/model_800.pt) | `b8f4ab591efebe29c6840ac27659e1a195ba50d0a8b8d568708dc266564a2161` |
| [policy.onnx](../../exports/fudan_ppo_down/20261215_center_opening_v8_model800_v3/policy.onnx) | `8af504fe1e5cea55c69fa5524459f138ce8ea7ac396c3f2686494bf00f5e3896` |
| [interface.json](../../exports/fudan_ppo_down/20261215_center_opening_v8_model800_v3/interface.json) | `ac6358c152b4da75ab65c089601e153744166ea3d9bb39a7b85c07517a4524f9` |
| [export-check.json](../../exports/fudan_ppo_down/20261215_center_opening_v8_model800_v3/export-check.json) | `d085a8b9c31c31fc9b107e1bddfd7cb13d9246f06348077a2ad116538e513a15` |
| [reference-vectors-256.npz](../../exports/fudan_ppo_down/20261215_center_opening_v8_model800_v3/reference-vectors-256.npz) | `80a52faad4ac5c6ed6b06d4702f483a617d6d35a95c364da0dd48631e0e5eb86` |

2026-12-15 在本机使用仓库虚拟环境和已有只读依赖，Python 3.12.3、PyTorch 2.14.0+cu130、ONNX 1.22.0、ONNX Runtime 1.26.0。正式入口向两个独立空目录连续导出，退出码均为 0，两份 ONNX 逐字节一致，均通过 `onnx.checker.check_model(full_check=True)`。[候选包](../../exports/fudan_ppo_down/20261215_center_opening_v8_model800_v3/) · [四项校验清单](../../exports/fudan_ppo_down/20261215_center_opening_v8_model800_v3/SHA256SUMS)

- 复用 Walk 5000 的 256 组当前帧和历史输入，逐条以 Down PyTorch FP32 结果生成 `actions` 参考值。ONNX Runtime 的 `CPUExecutionProvider` 对照 1,536 个输出，最大绝对误差 **1.1444091796875 × 10⁻⁵**，平均 **1.1685746130751795 × 10⁻⁶**。最大误差位于从零开始的第 32 组、第 5 个动作。输入输出全部有限，最大误差小于 1 × 10⁻⁴。优化器更新 0，文件和策略张量指纹复核一致。
- 共享合同 `fudan-ppo-walk-physical25-history125-critic144-v1`，历史合同 `fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3`。固定 batch 1，FP32，opset 17，IR 8，输入 `obs [1,25]`、`obs_history [1,125]`，输出 `actions [1,6]`。估速网络和 Actor 在图内，Critic、指令调度、历史队列与 PD 在图外。
- 与 [Walk 5000](../../exports/fudan_ppo_walk/20261211_walk_lowh_wheeldr_model5000_v3/) 逐节点核对 7 个 Gemm、5 个 Elu、1 个 Concat，连接和属性、参数名称与形状一致。22 个接口字段中，仅检查点 SHA、ONNX SHA、数值误差、训练命令采样及训练轮次不同。运行接口差异为 0。`training_command_sampling` 中的 v5 是采样规则版本，训练配方为 v8。
- 交付包依据检查点补齐控制、轮端模型、时序和轮次字段，接口误差取上述 256 组实测值。旧的 `check_h7_export.py` 要求 history v2 及特定 C 工程，本次 v3 包的主机校验范围为 ONNX 和运行接口。板端生成网络与时序待复验。

从仓库根目录复现原始导出并核验交付包。两个临时子目录须由导出器创建。校验命令已通过 4/4。

```bash
runtime="$PWD/artifacts/fudan_ppo_down/20261208-lip-drop-setup-01/runtime-links"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$runtime:$PWD/mjlab_training/src:$PWD"
export LD_LIBRARY_PATH="$runtime/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ck="logs/mjlab/fudan_ppo_down/20261215-075613_center_opening_v8_1000_l40/model_800.pt"
pkg="exports/fudan_ppo_down/20261215_center_opening_v8_model800_v3"
work=$(mktemp -d)
for pass in one two; do
  scripts/mjlab.sh fudan-ppo-walk export --checkpoint "$ck" --output "$work/$pass" || exit 1
done
cmp "$work/one/policy.onnx" "$work/two/policy.onnx"
cmp "$work/one/policy.onnx" "$pkg/policy.onnx"
(cd "$pkg" && sha256sum -c SHA256SUMS)
```

## 训练与验证来源

- 训练仓 Wheel-Legged-Gym，分支 `26_wheelleg`，导出时 HEAD `9a277b72f6317ffc91e60369bf6b5ab1d2c129e0`，工作区有未提交改动。实际训练版本以归档快照和清单为准。训练源码清单 SHA-256 `a5b8aab66171aa160b960281f33a44343dbc01ebcfa75d9f549c9e54382030c6`，导出器 SHA-256 `6e747c26c654a918e545a288857becfe462aff3117b7c6ab76117d493d5ae74a`。仓库远程地址按交付要求省略。[归档源码](../../logs/mjlab/fudan_ppo_down/20261215-075613_center_opening_v8_1000_l40/source/) · [源码清单](../../logs/mjlab/fudan_ppo_down/20261215-075613_center_opening_v8_1000_l40/source_sha256.json) · [输入与资源清单](../../artifacts/fudan_ppo_down/20261215-center-opening-v8-setup-01/inputs.sha256)
- v1 建立中央开口与四档几何，v2 从 v1 第 200 轮起步，引入 50 拍交接。v3 固定分档后出现停滞，v4 回到 v2 第 300 轮初始化并加入停滞终止。v5 接续 v4，正式交接限定最终地面。v6 从 v5 第 300 轮出发，增加沿后净空保护并降低交接目标。v7 从 v6 试验沿前撞击扣分与奖励封锁。v8 直接取 v6 第 1000 轮，保留偏航随机化，解除封锁并开启对称正则。[v4 配方](../../artifacts/fudan_ppo_down/20261209-center-opening-v4-setup-01/RESULTS.md) · [v7 对照](../../artifacts/fudan_ppo_down/20261215-center-opening-v7-train1000-01/RESULTS.md)
- 源 v6 SHA-256 `1e5182ecf74a93c5911242b0997049c5ad0ef43526c60f504c31072d4b44a40e`。继承 Actor、估速网络、Critic 和动作标准差，重建双 Adam，轮次从零开始。L40、seed 1、4096 环境、1000 轮完整结束，退出码 0。命令为 `scripts/mjlab.sh train --task fudan_ppo_down --device cuda:0 --num-envs 4096 --ppo-init "$v6" --precheck checks/precheck20.json --iterations 1000 --log-dir "$run"`。本包选第 800 轮，训练事件和参数快照见归档。[训练入口](../../artifacts/fudan_ppo_down/20261215-center-opening-v8-setup-01/remote.sh) · [预检与配置](../../artifacts/fudan_ppo_down/20261215-center-opening-v8-setup-01/precheck20.json) · [训练日志](../../logs/mjlab/fudan_ppo_down/20261215-075613_center_opening_v8_1000_l40/) · [训练审计](../../artifacts/fudan_ppo_down/20261215-center-opening-v8-train1000-01/training_summary.json)
- 配方 `rmuc2027-measured-center-v8`，`symmetry_loss_coef=1.0`，下台初始偏航 25% 直线、75% 在 ±15° 内均匀抽样。沿后底盘净空目标 60 mm，权重 −0.75。RMUC 2027 中央开口坎高约 52.5 mm，两级跌落约 150 / 202 mm，中间低台长 800 mm。使用老车闭链模型，XML SHA-256 `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`。[几何参数](../../mjlab_training/src/ct_mjlab/envs/chuanliantui/fudan_ppo_down/measured_profile.json)

## 离线行为与风险

本机 RTX 4060 Laptop、MuJoCo Warp GPU，冻结 Down 800 与 Walk 4400，使用正式 50 拍判据在线切换，切回即停车 2.5 s。科研线与实用线分别要求末秒水平峰速 ≤0.05 / ≤0.12 m/s，同时要求完整交接、切后横滚及俯仰 ≤5°、无沿后砸底或跌倒、轮心距第二沿 ≤1.477539 m。沿前撞击单列。每例失败保留在分母中。原始行为证据来自 PyTorch 策略，ONNX 本次完成桌面数值对齐。[v8 复核报告](../../artifacts/fudan_ppo_down/20261215-center-opening-v8-train1000-01/RESULTS.md) · [逐例记录](../../artifacts/fudan_ppo_down/20261215-center-opening-v8-train1000-01/cases.csv)

| 工况 | 科研线 | 实用线 | 主要现象 |
|---|---:|---:|---|
| 固定 12 例 | 3/12 | 4/12 | 沿后腿杆砸底 3 例 |
| 核心 8 例 | 6/8 | 8/8 | 沿后砸底 0/8，沿前撞击 8/8 |
| 偏角单因素 | 34/60 | 38/60 | 沿后机身砸底 0/60，腿杆砸底 9/60 |
| 摩擦单因素 | 13/36 | 13/36 | μ=0.5 时 9/12 砸底，仅 2/12 通过 |
| 动作延迟与训练幅度噪声 | 0/36 | 15/36 | 延迟 10、15、20 ms |
| 实机参数随机化（DR） | 2/36 | 9/36 | 质量、质心、髋摩擦及气弹簧等变化 |
| 场地碰撞体 108 例 | 15/108 | 28/108 | 沿后机身触地 2 例、腿杆 11 例，1 例超长、1 例碰坡 |

−10° / +10° 科研线分别 8/12、6/12，实用线均为 8/12 且逐例一致。−15° / +15° 两条线均分别为 8/12、6/12，仍有两对工况出现不同结果。以下各格为**实用线通过 / 沿后砸底 / 轮下射线缺测**。三列分母分别为 22、6、18，测试点之间没有连续区间验证。

| 速度 m/s | 机高 m | 单因素 | DR | 场地 |
|---:|---:|---:|---:|---:|
| 1.5 | 0.30 | 15 / 3 / 0 | 3 / 1 / 0 | 6 / 0 / 12 |
| 1.5 | 0.35 | 15 / 4 / 0 | 3 / 1 / 0 | 9 / 1 / 8 |
| 1.8 | 0.30 | 19 / 3 / 0 | 1 / 1 / 0 | 7 / 0 / 10 |
| 1.8 | 0.35 | 17 / 3 / 0 | 2 / 0 / 0 | 5 / 0 / 13 |

**沿前承载是路线 B 的机械前提。** 场地 108/108 均有沿前机身触碰，实用线通过的 28 例仿真峰值约 399–937 N。底盘前缘防撞件或滑板必须能承受约 400–940 N 这一量级的沿前撞坎。场地全样本峰值约 986 N，DR 峰值约 2000 N。940 N 不能用作结构安全上限，实物承载、紧固和冲击响应均待机械负责人验证。

**速度与摩擦禁区。严禁 ≤1.2 m/s 慢速下坎，严禁低摩擦滑面（μ=0.5）。** 1.2 m/s 单因素两档机高合计 0/44 通过、18/44 砸底。场地 43 例轮下支撑射线缺测导致提前结束，均按失败计。Critic 地形扫描通道另有 75 例缺测，仅记录诊断。场地横坡、收口及后续约 17.5° 上坡已包含在碰撞体回放中。

## H7 / Jetson 交接与首测限制

1. **原机复核。** 接收侧按清单核验四项文件，为 Down 800 单独登记 ONNX 哈希并构建 TensorRT 引擎，保留已核对的 Walk 引擎及哈希映射。用本包 256 组向量复验原机输出，记录最大误差、最坏推理耗时、丢拍和传感到动作的实际延迟。H7／Jetson 版本、引擎、板端实测和独立签认均待确认。
2. **命令与时序。** 物理 / PD / 策略为 1 / 5 / 10 ms，腿 P20/D1、轮 P0.1/D0。动作顺序为 `lf0 / lf00 / lfwheel / rf0 / rf00 / rfwheel`。保持原观测缩放、陀螺仪直通和 ±100 裁剪。冷启动首帧重复填充 5 次，历史按旧到新排列。Down 与 Walk 在线交接沿用同一历史及延迟队列，保持上一拍动作连续。仿真噪声、外力和延迟队列由图外处理。
3. **待放行后的限定首测。** 仅限保护绳和现场急停可用、机械承载已核实、正常摩擦 μ≈0.8 的中央开口。进入开口前切 Down，接近速度指令限定 1.5–1.8 m/s、机高 0.30–0.35 m、偏角在 ±10° 内。首次越沿后按 1.0 m/s² 向 0.30 m/s 交接目标减速。上述范围是候选试验边界，尚无通过全部压力项的安全窗口。
4. **切回条件。** 确认双轮均越过各自第二外沿 15 mm，并在最终 0 mm 地面有效支撑，沿后无砸底且累计 50 个合格策略拍。中间低台不得触发切回。期间最多 2 拍软抖动暂停计数，硬中断清零。Jetson／H7 负责人须先核实实物可用的地面、支撑及速度信号，ONNX 仅输出动作，未提供地形识别或模式切换信号。
5. **切回与回退。** 落稳后切回 Walk 4400，立即发零速，机高高于 0.30 m 时用 0.5 s 平滑回到 0.30 m。记录 IMU、轮载、轮速、实际地速、动作、模式和护绳受力。出现保护触发、护绳受力、异常撞击或持续失稳时立即停止，撤回候选并恢复现场已核验的基线。原机重新核对和风险复测完成前维持红灯。[Walk 4400 引擎源包](../../exports/fudan_ppo_walk/20261211_walk_lowh_wheeldr_model4400_v3/)
