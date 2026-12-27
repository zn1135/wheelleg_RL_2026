# 2026-12-26 串联腿 SuperMimic 低位与停车续训

## 任务与接口

本记录由 Codex 提交给训练侧用户，用于老车 `chuanliantui_new_1` 的平地低速仿真研究。目标是降低低位指令下轮载波动并改善行驶后刹停。接续[从零训练的第 2000 步](20261226-supermimic-walk6000-clean.md)，动作与观测仍按[串联腿 SuperMimic 接口](../interfaces/20261226-supermimic-walk6000-clean.md)。没有修改 H7、部署仓、已有部署模型或实体物理参数。无 PR、无新固件，独立复查及 H7 负责人核对待确认。

## 训练来源

| 项目 | 记录 |
|---|---|
| 训练仓库 | [zn1135/wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026)，分支 `26_wheelleg`，基线 `c9cb50b04b075827454ffdf594a0dee98489992e`，工作区有未提交和未跟踪改动 |
| 实际训练输入 | [冻结快照](../../artifacts/supermimic/20261226-walk6000-fix02/verified-source/) 的 153 项[文件清单](../../artifacts/supermimic/20261226-walk6000-fix02/source.sha256) SHA-256 为 `e6fe6f4da3b9d760576af3c94dd76a206f685d22719538fa626aff7595f136f1` |
| 运行版本相对基线的差异 | [已跟踪输入的差异](../../artifacts/supermimic/20261226-walk6000-fix02/tracked.patch) `91e439643ea98a7dde69d4eff300e48ac3ad5f06011c51d31938da493b7a3eeb`，[31 个未跟踪输入](../../artifacts/supermimic/20261226-walk6000-fix02/untracked.sha256) `a38f1d67c6761259748141708a55c9c533543b74fdd4f7b94e80e187b7e99792`，均以实际执行的快照为准 |
| 资产 | [闭链 XML](../../resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml) `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`，网格逐项见输入清单。积分、关节控制和策略周期保持 1、5、10 ms |
| 运行环境 | [Colab G4 预检日志](../../artifacts/supermimic/20261226-walk6000-fix02/g4/check.log)，RTX PRO 6000 Blackwell Server Edition、Python 3.12.3、PyTorch 2.14.0、CUDA 13.0、MuJoCo 与 mujoco-warp 3.11.0、Warp 1.17.0、mjlab 1.6.0。未使用 Isaac Gym |
| 启动 | 实际 [G4 命令](../../artifacts/supermimic/20261226-walk6000-fix02/g4/run.sh) `2fe650de446345340bd58b20f9acefbbe914a4c4e9b4da0b068a9f80033be748`。seed 71，4096 环境，24 拍展开，批量 2048，策略学习率 0.00004，探索标准差 0.1，无 PPO 或教师混采 |
| 加载 | [第 2000 步输入](../../logs/mjlab/supermimic_walk6000/20261226_g4_lowcmd_support_from1000_01/stage2_2000.pt) `a69fe82f237d41c101a9bc48b7ff510265a55aa84206fb6974f372d2d04f8860`。完整恢复策略、世界模型、价值网络、归一化、三个 Adam 优化器及环境顺序。重建仿真和回放，先采集 32 拍，未重做预热 |
| 训练目录 | [模型及 TensorBoard 事件文件](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/) · [训练日志](../../artifacts/supermimic/20261226-walk6000-fix02/g4/continue.log) · [查看日志和复测命令](../../artifacts/supermimic/20261226-walk6000-fix02/reproduce.md) |
| 验收来源 | [评估辅助文件指纹](../../artifacts/supermimic/20261226-walk6000-fix02/evaluation.sha256) `ef7159cea946e5ae22cdfbd9b03caa2a2c26d2e43693e9ebd5f29e603c2c82bc`。主线使用 2 m 场景间距，额外复测沿用上轮 3 m 间距，各自从相同物理状态比较 |

运行时共享仓库还有其他修改，归档含已有改动。本轮输入比第 2000 步的清单多出两个预检脚本，另外包含共享 Walk 文件中未启用的指定高度范围功能。当前低速路径不调用这项功能。冻结后未将其他任务的后续改动带入 G4 或本机配对复测。

## 模型与导出产物

以下均为本机留存的完整训练存档，含策略、世界模型、价值网络和优化器。策略输入为 25 维当前帧和 125 维历史，没有独立编码器。第 4000 步与最终存档的三个网络张量逐项相等，序列化文件指纹不同。

| 策略更新步数 | 完整存档 SHA-256 |
|---|---|
| [2250](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/stage2_2250.pt) | `5419cfdcd76defd13403f6af23f3f01c638496f7436d863075508ac349f27755` |
| [2500](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/stage2_2500.pt) | `bf1fefec5e3c771c01eca94983876c3943db3818009e7f46e23b5a7563a63328` |
| [2750](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/stage2_2750.pt) | `f9193aecffe2558ac5c7b679f51512c0857abd4d6f988cb60c9991a1f8a43177` |
| [3000](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/stage2_3000.pt) | `b450b7605b7ca60f92af30cbc3d5d5a8ba65c850d6a5b4fff65d3867fc85251c` |
| [3250](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/stage2_3250.pt) | `51cd04cad75fe5b6703a6ec1e1f9a5d0bb17bd978fb2544a7cb0765e49f81f70` |
| [3500](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/stage2_3500.pt) | `aba8a59237e44bc2c8d78e336ad4d00e783b1adef0d25de9bfdffb6b5c4b9cff` |
| [3750](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/stage2_3750.pt) | `0eedf80d7283c6b55c242cbdf4d5d015262617924042be65c54716cf7ea971cd` |
| [4000](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/stage2_4000.pt) | `f535d35b7d1eb75e488963e04fe95fe17cc82172a9f70beca77030cc2eda63ff` |
| [最终存档](../../logs/mjlab/supermimic_walk6000/20261226_g4_stability_from2000_01/final.pt) | `eede49c91619a96d00631ad04aba2b21d9f87573eefa73f8d26b695b307f8380` |

本轮只交付研究用 PT 文件。没有导出 ONNX 或生成板端网络，没有替换原有部署模型。

## 分阶段验证

| 阶段 | 结论与依据 |
|---|---|
| 预检 | [本机](../../artifacts/supermimic/20261226-walk6000-fix02/pre/frozen/check_stability.json)及 [G4](../../artifacts/supermimic/20261226-walk6000-fix02/g4/checks/stability.json)通过，均为零优化器更新。初次沿用 3 m 间距时瞬时载荷估算未过，改用原版的 2 m 间距后按原门槛通过 |
| G4 续训 | [恢复、步数、时间和权重核验](../../artifacts/supermimic/20261226-walk6000-fix02/audit.json)通过。2026-12-26 10:49 UTC 启动，11:31 UTC 结束，进程退出码 0。采集和学习 2465.57 秒，策略与价值网络各新增 2000 次更新，世界模型新增 8000 次，采集 8323072 条新转移，达到步数上限即停止 |
| Isaac 回放 | 本轮为 mjlab 串联腿任务，不适用 |
| 起立、ONNX、板端闭环与真实机器人 | 未测试，不作为真机放行依据，H7 确认待定 |
| MuJoCo 行走 | [第 3500 步三档对照及复核](../../artifacts/supermimic/20261226-walk6000-fix02/tables.md)的 186、220、260 mm 组分别通过 96、128、128 例，低位巡航慢且丢失 7 个原成功样本。第 4000 步在原布局下低位停车 0/128。均只作研究，未通过完整放行 |
| 离线推理对照 | 第 3250 与 3500 步的策略参数等权平均，三个高度各 128/128 通过 30 秒测试。[混合高度起步](../../artifacts/supermimic/20261226-walk6000-fix02/paired-512/comparison.json)仅 506/512，丢失 6 个 Walk 成功样本，判退化 |

### 额外推理文件

[actor_mean.pt](../../artifacts/supermimic/20261226-walk6000-fix02/mean-3250-3500/actor_mean.pt) 的 SHA-256 为 `fe93319ea60e7e834b475e9a1333fab5684343b892f163a17c8309308fbd55e3`。单网络，73094 个策略参数。只读取本轮两个原始存档的策略张量，未更新优化器、未改变动作或指令。使用 `ct_mjlab.supermimic_walk6000.stage2.evaluation_actor` 加载，不能续训。[版本与计算记录](../../artifacts/supermimic/20261226-walk6000-fix02/mean-3250-3500/info.json) · [仿真和复测方法](../../artifacts/supermimic/20261226-walk6000-fix02/reproduce.md)

本机 RTX 4060 Laptop 的正式采集、评分及交付视频解码均以完成并校验的记录为准。仅适用于冻结模型对照。186 mm 指令下平均策略的停车高度约 230 mm。三档 30 秒成绩不覆盖突然起步和实车工况，最终视频复核待用户确认。训练侧保留第 3500 步用于后续研究，已有 Walk 6000 仅作冻结对照，原部署保持不变。
