# 2026-12-26 串联腿 SuperMimic 高度跟踪与起步

本记录由 Codex 交给训练侧用户，用于老车 `chuanliantui_new_1` 平地低速仿真复核。完整训练存档与只供推理的合成策略分开存放。未改 H7、固件、物理参数、已部署模型或其他任务，无 PR。独立复查和 H7 负责人核对待确认。

## 训练来源

| 项目 | 记录 |
|---|---|
| 训练仓库 | [zn1135/wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026)，分支 `26_wheelleg`，基线 `c9cb50b04b075827454ffdf594a0dee98489992e`，含未提交及未跟踪文件 |
| 轮腿参考 | [RadiantForever/supermimic_wheelbipe](https://github.com/RadiantForever/supermimic_wheelbipe/tree/0bf3456299a9f754289da58dce6c97c46afd3f03)，[本机查阅的源码指纹](../../artifacts/supermimic/20261226-walk6000-fix03/pre/reference.sha256)。沿用高度指数项及裁剪后二次项，保留本机物理接触保护 |
| 训练实际输入 | [冻结快照](../../artifacts/supermimic/20261226-walk6000-fix03/verified-source/) 的 157 项[文件清单](../../artifacts/supermimic/20261226-walk6000-fix03/source.sha256) SHA-256 为 `4b5931d986921b626ad086eb4e2e680c96fa4448a4b98fe3155157f01879f5a2` |
| 相对基线差异 | [已跟踪文件的差异](../../artifacts/supermimic/20261226-walk6000-fix03/tracked.patch) `c7225a588c55a6a754ed10ed13fba0823037c0cc741536b16f3a88ff11565a25` 和 [33 项未跟踪输入](../../artifacts/supermimic/20261226-walk6000-fix03/untracked.sha256) `2ede96723ffdc249db9a656737646d3afbfc510813749b89b312f0c280121c8a` |
| 仿真资产 | [闭链 XML](../../resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml) `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`，网格见输入清单。积分 1 ms，关节控制 5 ms，策略 10 ms |
| G4 环境 | [启动环境与预检](../../artifacts/supermimic/20261226-walk6000-fix03/g4/check.log)记录 NVIDIA RTX PRO 6000 Blackwell Server Edition、Python 3.12.3、PyTorch 2.14.0、CUDA 13.0、MuJoCo 与 mujoco-warp 3.11.0、Warp 1.17.0、mjlab 1.6.0 |
| 续训输入 | [第 3500 步原始存档](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/stage2_3500.pt) `aba8a59237e44bc2c8d78e336ad4d00e783b1adef0d25de9bfdffb6b5c4b9cff`。恢复策略、世界模型、价值网络、归一化、三个 Adam 优化器及环境顺序。重建仿真和回放，先采 32 拍，不重复预热 |
| 启动 | [实际脚本](../../artifacts/supermimic/20261226-walk6000-fix03/g4/run.sh) `97faa722ee1ffe790ae3728be86ff39faa3aafdb405ae306018d51a7880a6861`。seed 71，4096 环境，24 拍展开，批量 2048，策略学习率 0.000015，探索标准差 0.1，无教师混采 |
| 原始输出 | [16 份定期存档、最终存档与 TensorBoard 事件](../../logs/mjlab/supermimic_walk6000/20261226_g4_height_start_from3500_01/)的[逐项 SHA-256](../../artifacts/supermimic/20261226-walk6000-fix03/g4/output.sha256)。[训练日志](../../artifacts/supermimic/20261226-walk6000-fix03/g4/continue.log)及[查看和复测命令](../../artifacts/supermimic/20261226-walk6000-fix03/reproduce.md) |
| 评估来源 | [10 项评估辅助文件](../../artifacts/supermimic/20261226-walk6000-fix03/evaluation.sha256) `595b28f72047b9817305e149d89554bbbec222e78181812dd82984620c2276e4`。支持轮速反馈的[评估源码清单](../../artifacts/supermimic/20261226-walk6000-fix03/eval-feedback/source.sha256) `fae007ced592dd83955c944f8080d63719808f870ced06d914f9fc6062fa93ce` |

## 模型文件与接口

序列化文件指纹与张量相等性分别核对。训练保留 [v3 六项控制状态](../interfaces/20261226-supermimic-walk6000-height-start.md)，25 维观测、125 维历史、6 路动作。使用 `ct_mjlab.supermimic_walk6000.stage2.evaluation_actor` 加载，调用 `actor.act`，环境结束后按掩码复位。直接调用裸网络会漏掉内部参考、镜像和高度补偿。

| 产物 | 用途 | SHA-256 |
|---|---|---|
| [第 5500 步](../../logs/mjlab/supermimic_walk6000/20261226_g4_height_start_from3500_01/stage2_5500.pt) | 训练末档 | `0b796cbe3addb00fb1eca6ec7c1a8b56c35bb623ecdd999e82ec7fef322ef5b0` |
| [final.pt](../../logs/mjlab/supermimic_walk6000/20261226_g4_height_start_from3500_01/final.pt) | 完整退出存档，与末档的三个网络张量相等 | `d1e894c09af669e9806d7f51515a341feb1076461fae967040165e7c65895155` |
| [anchor.pt](../../artifacts/supermimic/20261226-walk6000-fix03/anchor/anchor.pt) | 第 3500 步占一半，本轮第 3750、3875、4000 步各占六分之一，仅推理 | `86297943f6e4059992184f6ee0dee0fa7cf898f327800160a13a587772145189` |
| [feedback.pt](../../artifacts/supermimic/20261226-walk6000-fix03/feedback/feedback.pt) | 与 anchor 参数相同，增加一项轮速补偿状态，仅推理 | `6ce56f51d0c28866544d7cf8d510c73380baa5c8821769bbe4bfd4113302b2ec` |
| [limited.pt](../../artifacts/supermimic/20261226-walk6000-fix03/limited/limited.pt) | 同一份策略参数，减小每拍可累加的补偿，仅推理 | `09a21ed6a0775af73016dd4abfb0cc9d4642da190c814c280ccc3b8cfb85d3c5` |

三份派生文件均无世界模型、价值网络及优化器。推理权重计算和轮速反馈发生在 G4 训练之后，优化器更新为零。[从四份存档独立复算](../../artifacts/supermimic/20261226-walk6000-fix03/weight-audit.json)后，三份派生文件的 73094 个参数逐项相等。[来源与权重](../../artifacts/supermimic/20261226-walk6000-fix03/limited/limited.json)和[第二版反馈复位检查](../../artifacts/supermimic/20261226-walk6000-fix03/limited/interface.json)可独立核对。未导出 ONNX、C 网络或烧录板端。

第二版[推理源码清单](../../artifacts/supermimic/20261226-walk6000-fix03/eval-limited/source.sha256) SHA-256 为 `4da3a60dc20214ebb12c125ac0c5da2a51245d2eabcc5de9e12044c785ec144c`。额外记录[独立初态](../../artifacts/supermimic/20261226-walk6000-fix03/holdout-check/runner.sha256)和[换高轮载](../../artifacts/supermimic/20261226-walk6000-fix03/holdout-check/steps.sha256)的采集程序。当前工作区其他任务仍在变化，复查优先用本次冻结的源码。

## 分阶段验证

- 本机与 G4 均在第 3500 步冻结网络，核对状态恢复、回放与 24 拍预测动作。直接给速、静止后给速各 512 例均无触地，2 秒后均在 ±30 mm 内。详见[本机](../../artifacts/supermimic/20261226-walk6000-fix03/pre/verify01/height.json)和 [G4](../../artifacts/supermimic/20261226-walk6000-fix03/g4/checks/height.json)。
- 2026-12-26 12:27:59 至 13:06:51 UTC，[恢复与预算审计](../../artifacts/supermimic/20261226-walk6000-fix03/audit.json)通过。采集学习 2308.71 秒，策略及价值各新增 2000 次更新，世界模型新增 8000 次，新增 8323072 条转移。达到 5500 步上限，退出码为 0。
- 本机 RTX 4060 Laptop 复测。原始第 5500 步在 186 mm [长测](../../artifacts/supermimic/20261226-walk6000-fix03/final-186/comparison.json)中实际均高 185.50 mm，三类指令中直行速度不足，运动及平衡 64/128，通过数低于原第 3500 步的 96/128，丢失 32 个旧成功编号，判退化。
- [独立 1024 例起步](../../artifacts/supermimic/20261226-walk6000-fix03/holdout-2601/review.json)中，原 3500 步机身触地 2 例、右腿先撑地 1 例，原 5500 步综合 345/1024，两份带轮速反馈的推理策略均为 1024/1024。压力样本 499 的短时速度仍达到约 0.70 m/s。
- [512 例行驶换高](../../artifacts/supermimic/20261226-walk6000-fix03/steps-limited/summary.json)中，原 5500 步 246 例连续失载，限幅版全部完成，高度误差均值 1.61 mm、最大 10.31 mm。按每毫秒轮载计算，所有提前结束的时刻均与失载判据相符。[轮载证据](../../artifacts/supermimic/20261226-walk6000-fix03/steps-limited/load_audit.json)
- 两种轮速反馈策略各自通过三档 384/384 例 30 秒统一 GPU 验收。第二版[186 mm](../../artifacts/supermimic/20261226-walk6000-fix03/limited-186/comparison.json)、[220 mm](../../artifacts/supermimic/20261226-walk6000-fix03/limited-220/comparison.json)、[260 mm](../../artifacts/supermimic/20261226-walk6000-fix03/limited-260/comparison.json)实际均高分别为 185.29、219.41、259.65 mm，均无旧成功样本丢失。低位停车最大水平速度 0.0490 m/s，接近 0.05 m/s 门槛。三档采用相同的标称平地参数，测试只说明当前范围内的表现。
- [完整实验报告](../../artifacts/supermimic/20261226-walk6000-fix03/README.md)单列固定回归、独立起步和换高、统一运动评分及原速视频。只测平地低速仿真，视频待用户复核。起立、跨引擎、板端时序与真机未测，保留原部署和历史模型。
