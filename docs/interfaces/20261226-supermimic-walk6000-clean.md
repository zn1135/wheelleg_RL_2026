# 串联腿 SuperMimic 从零训练的动作、接触与预测接口

2026-12-26，Codex 记录。训练侧实验，独立复查与 H7 核对待确认。没有修改固件、XML、共享 Walk 的物理模型或控制频率。

| 项目 | 内容 |
|---|---|
| 任务 | 串联腿 chuanliantui_new_1，`ct_mjlab.supermimic_walk6000.stage2 --clean-baseline` |
| 代码 | [训练仓库](https://github.com/zn1135/wheelleg_RL_2026)，`26_wheelleg`，基线 `c9cb50b04b075827454ffdf594a0dee98489992e`，含未提交源码 |
| 本轮输入 | [151 项文件指纹](../../artifacts/supermimic/20261226-walk6000-fix01/source.sha256)及[运行快照](../../artifacts/supermimic/20261226-walk6000-fix01/verified-source/)，清单 SHA-256 为 `c43de8f4c6a5700cedad015b3b83dbf41bdf9152061514f6da54ea7ee9fe9ed2` |
| 原算法 | [12 月 23 日和 25 日复查](../../artifacts/supermimic/20261226-reproduce-01/README.md)，`walk6000-supermimic-causalhist3-actor-bptt-v1` 与 `walk6000-world-only-endpoint-causalhist3-v2` |
| 新算法 | `walk6000-supermimic-support-hip-wheel-v2` 与 `walk6000-world-hip-delay-wheel-target-v3` |
| 部署侧 | 本轮无 H7 补丁、部署模型、板端时序或真机验收。训练 PT 不能直接用于现有部署加载器。 |

## 保持不变

- 实体前向为机体 +x，偏航为机体系 z 角速度。25 维当前帧和从旧到新的 5 帧历史共 125 维。当前帧依次为角速度 ×0.25、重力投影、前向速度／偏航／高度指令 ×[2,0.25,5]、四腿相对默认角、六电机速度 ×0.05、上一拍 6 动作。复位后用新帧填满历史。
- 六路动作顺序 lf0、lf00、lfwheel、rf0、rf00、rfwheel。腿位置尺度 0.5 rad，轮速尺度 10 rad/s。腿增益 20/1、轮增益 0.1/0，请求力矩上限分别为 40 和 3.9 N·m。积分、关节控制和策略周期为 1、5、10 ms。实体轮速目标上限 150 rad/s，轮端另有约 2.713 ms 电机延迟。
- [共享串联腿 XML](../../resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml) 的 SHA-256 为 `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`。闭链与弹簧的真实解算仍在 MuJoCo Warp。

## 改变的部分

1. [采集器](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/env_adapter.py)逐毫秒读取接触。机身力模超过 1 N、非轮向上支撑超过体重的 20%、根高低于 0.16 m 或倾斜约 40° 时，本控制步判失败并复位。仅轮子暂时离地时保留起步 0.5 秒宽限，其后检查 20 ms 均值连续 100 ms 低于体重的 80%。超时与失败分开。前髋延迟 7.25 ms、后髋 11.5 ms、轮动作队列 10 ms，均为本轮固定参数。
2. [想象奖励](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/walk_terms.py)对碰撞网格做可微几何计算。平地上估计轮底与地面的距离和非轮最低点，加入连续惩罚与软终止。想象几何无法直接测量支撑力，最终以 GPU 实测为准。[专用权重](../../mjlab_training/configs/rewards/supermimic_walk6000.yaml)只在本任务启用。
3. [世界模型](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/world_model.py)按各髋实际延迟决定当前输入是否可见。限制轮动作及其历史到物理等效区间 ±15。新策略采集先加探索噪声，再把全部动作裁剪到 ±3，想象、回放、历史和推理保持相同范围。±3 是策略限制，不改变机械轮速上限。
4. [训练循环](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/stage2.py)参考 RadiantForever/supermimic_wheelbipe `0bf3456299a9f754289da58dce6c97c46afd3f03` 的 `train.py`、`env.py`、`mdp.py` 和 `buffer.py`。保留首次失败前到失败终点的真实转移，后续屏蔽至采样窗口结束。预测预热不更新策略和值网络。实际设备的延迟、接触判据与低位阈值按本机测量适配。

## 兼容与验证

老策略可按原限幅语义冻结推理。旧学习状态不能当作新版本继续训练。原 Full DR 教师路径仍要求对应存档的任务配置和 v2 世界模型，不能把不同版本的速度范围混用。原机器人、旧 V13 与本次串联腿 Walk6000 不互套模型。

[20 环境与历史轨迹](../../artifacts/supermimic/20261226-walk6000-fix01/pre/final-repairs.json) · [4096 环境](../../artifacts/supermimic/20261226-walk6000-fix01/pre/repairs08.json) · [新旧行为的实验记录](../ai/project-log.md)。程序校验、控制表现、起立和实车核对分开判断。

[本次训练存档](../model-deliveries/20261226-supermimic-walk6000-clean.md)只供研究。第 2000 步策略未通过停车验收。[低位对照](../../artifacts/supermimic/20261226-walk6000-fix01/height-loads.png)还表明轮子贴地时总支撑力仍可能反复越界，几何项无法代替实测轮载。

## 第 2000 步以后的低速续训

本轮保留观测、动作、网络和控制周期。预测回报增加由整车质心三帧高度计算的轮载波动惩罚，真实采集用十个子步的实测承重。零速惩罚只看水平速度，前进和偏航指令必须同时为零。奖励定义、环境间距变更与冻结验证见[本轮口径](../../artifacts/supermimic/20261226-walk6000-fix02/protocol.md)。实测轮载、触地失败和提前结束的标准保持不变。

原第 2000 步存档可完整恢复，新存档另存 `stability_cfg` 并核对后续续训的奖励配置。第 3250 步和 3500 步另做了等权平均推理对照。该文件只含策略参数，不能恢复训练。尚未做部署侧接口变更或实车验证。[本轮模型记录](../model-deliveries/20261226-supermimic-walk6000-stability.md)
