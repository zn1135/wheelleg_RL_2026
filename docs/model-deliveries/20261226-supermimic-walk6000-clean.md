# 2026-12-26 串联腿 SuperMimic 低速训练存档

## 任务与接口

本记录由 Codex 提供给训练侧用户。目标为老车 `chuanliantui_new_1` 平地低速前进、后退、转向和停车，仿真为 MuJoCo Warp 闭链。训练策略版本 `walk6000-supermimic-support-hip-wheel-v2`，预测版本 `walk6000-world-hip-delay-wheel-target-v3`。[动作、观测、控制时序与接触约定](../interfaces/20261226-supermimic-walk6000-clean.md)。只交付研究用 PyTorch 权重，独立复查和 H7 核对待确认。没有部署仓改动、PR 或固件交付。

## 代码与训练来源

| 项目 | 记录 |
|---|---|
| 训练仓库 | [zn1135/wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026)，分支 `26_wheelleg`，基线 `c9cb50b04b075827454ffdf594a0dee98489992e`，有未提交和未跟踪修改 |
| 运行用源码与资产 | [运行快照](../../artifacts/supermimic/20261226-walk6000-fix01/verified-source/) 完整 151 项，[清单](../../artifacts/supermimic/20261226-walk6000-fix01/source.sha256) SHA-256 为 `c43de8f4c6a5700cedad015b3b83dbf41bdf9152061514f6da54ea7ee9fe9ed2`。仅包含本次运行输入，含工作区既有改动 |
| 与基线的差异 | [已跟踪输入补丁](../../artifacts/supermimic/20261226-walk6000-fix01/tracked.patch) `7e278917b040b7c881d58a582b9a4909f75c217dda5d6ca8aca66d532e6f2cfc`，另有 [29 项未跟踪输入](../../artifacts/supermimic/20261226-walk6000-fix01/untracked.sha256) `a692f71cea75287470c65d3bc76bf89142ae41bc4b2e0f46e3b7ee4973f66eb1`。原件均在运行快照内 |
| 生效配置 | [最终存档中的参数](../../artifacts/supermimic/20261226-walk6000-fix01/settings.json) `d280f37500fee714942d031b968447230fb49d3445fddc0caafc96ce41b92c2c`，物理参数见[预检记录](../../artifacts/supermimic/20261226-walk6000-fix01/g4/checks/aligned.json)，无 PPO 更新 |
| 物理资产 | [串联腿 XML](../../resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml) `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`，网格逐项见运行清单 |
| 硬件与软件 | [Kaggle T4](../../artifacts/supermimic/20261226-walk6000-fix01/kaggle/notebook/notebook9e88b9c244.ipynb) 与 [Colab G4 RTX PRO 6000 Blackwell](../../artifacts/supermimic/20261226-walk6000-fix01/g4/runtime.txt)，CPython 3.12.3、PyTorch 2.14.0、CUDA 13.0、MuJoCo 与 mujoco-warp 3.11.0、Warp 1.17.0、mjlab 1.6.0。未用 Isaac Gym |
| 实际命令与日志 | seed 71，[Kaggle 命令](../../artifacts/supermimic/20261226-walk6000-fix01/kaggle/checks/receipt.json)与 [T4 运行目录](../../logs/mjlab/supermimic_walk6000/20261226_kaggle_lowcmd_support_01/)，[G4 命令](../../artifacts/supermimic/20261226-walk6000-fix01/g4/continue.sh)与 [G4 运行目录](../../logs/mjlab/supermimic_walk6000/20261226_g4_lowcmd_support_from1000_01/)。TensorBoard 事件均保存在对应目录，[查看命令](../../scripts/agent/supermimic_walk6000/STAGE2.md) |
| 交接 | T4 无预训练权重或教师混采。第 1000 步保存后停止，G4 恢复三个网络和 Adam 一阶矩、二阶矩及计数。仿真和回放重新建立，续训前采集 32 拍。两段预热合计 800 轮 |

## 模型与导出产物

每个训练存档都含策略、价值网络、世界模型及优化器。策略使用当前 25 维和历史 125 维拼接，无独立历史编码器。SHA-256 对整个文件计算，第 2000 步定期存档和最终存档的三个网络参数逐项相等。

| 存档 | SHA-256 |
|---|---|
| [500](../../logs/mjlab/supermimic_walk6000/20261226_kaggle_lowcmd_support_01/stage2_500.pt) | `01d8fd4ffa6fd03ca1291bbd84dea2621de2077b8befaab8077bdfef0249aeee` |
| [1000，G4 输入](../../logs/mjlab/supermimic_walk6000/20261226_kaggle_lowcmd_support_01/stage2_1000.pt) | `a825be756fab92d6c379fa666b54f6d8afe3537271f8eda5da421793be12e6b2` |
| [1500](../../logs/mjlab/supermimic_walk6000/20261226_g4_lowcmd_support_from1000_01/stage2_1500.pt) | `239b3f92c519eb431f7e5bfcd773ea4cf9d8f85072a4dcf0c4d4b46aa8da17ad` |
| [2000](../../logs/mjlab/supermimic_walk6000/20261226_g4_lowcmd_support_from1000_01/stage2_2000.pt) | `a69fe82f237d41c101a9bc48b7ff510265a55aa84206fb6974f372d2d04f8860` |
| [最终模型](../../logs/mjlab/supermimic_walk6000/20261226_g4_lowcmd_support_from1000_01/final.pt) | `126c00bbf03674bd22cbe4bf4bb2848b7f4c41b540af0d754f00e426a12d9a31` |
| [原 Walk 6000 冻结对照](../../artifacts/supermimic/20261226-reproduce-01/model_6000.pt) | `cc2757149a5739cc6be34b9f77e4bb2c01b8ca461dd0c36670acb05b5b6260bd` |

## 分阶段验证

下列记录均为 2026-12-26。本机为 RTX 4060 Laptop，仿真步长 1 ms、关节控制 5 ms、策略周期 10 ms。[输入指纹、重跑命令与详细结果](../../artifacts/supermimic/20261226-walk6000-fix01/README.md)。

| 阶段 | 状态 | 证据与限制 |
|---|---|---|
| 训练和交接 | 通过 | [核验结果](../../artifacts/supermimic/20261226-walk6000-fix01/audit.json)。第 1000 步按指示中断 T4，退出码 −2。G4 退出码 0，累计策略更新 2000 次，计入交接共 4006.39 秒 |
| Isaac 回放 | 不适用 | 本轮专用 mjlab 模型 |
| MuJoCo 接口 | 通过 | [预检](../../artifacts/supermimic/20261226-walk6000-fix01/pre/final-repairs.json)与[训练后轮速等效复核](../../artifacts/supermimic/20261226-walk6000-fix01/trained-equivalence.json)，退出码 0 |
| 平衡、起立 | 限定高度平衡通过，起立未测 | 260 mm 的 30 秒组末秒平衡 128/128。另测 512 个起点，186 mm 末秒平衡 0/512。未执行起立矩阵 |
| 行走与停车 | 失败，退化 | [验收原始报告](../../artifacts/supermimic/20261226-walk6000-fix01/accept-final/candidate-score/acceptance.json)及[正常速度视频](../../artifacts/supermimic/20261226-walk6000-fix01/accept-final/paired.mp4)。采集、评分和解码退出码均为 0，巡航 80/96、停车 0/128、整体 0/128。同初态 Walk 6000 通过的 21 例全部失效 |
| ONNX、板端时序与真机 | 未执行 | 本次不导出，不生成板端模型。部署负责人未核对，实车未验证 |

仅在平地、低速 ±0.5 m/s、偏航 ±0.5 rad/s 条件下训练。基线控制器和原有部署保持原状，无需部署回退。训练侧可复查第 1000 步存档，不能以较早权重代替已通过的部署版本。下次优先分别验证低位轮载与停车，未经新授权不再学习更新。
