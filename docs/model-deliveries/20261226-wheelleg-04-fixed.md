# 2026-12-26 · 04 固定云台仿真资产交付

Codex 在本地工作区生成，供训练侧核对装配。[接口定义](../interfaces/20261226-wheelleg-04-fixed.md)与[模型说明](../../resources/robots/2027_wheelleg_04/README.md)。独立复查待完成。无 H7 交付、PR、部署、训练或权重导出。

| 项目 | 记录 |
|---|---|
| 训练仓 | [wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026) 分支 26_wheelleg，HEAD 为 c9cb50b04b075827454ffdf594a0dee98489992e。工作区已有未提交改动，本次新增内容未提交 |
| 仿真资产 | [独立资产包](../../artifacts/2027_wheelleg/20261226-04-fixed/2027_wheelleg_04.zip) 含 26 个 STL、2 个 URDF、1 个 XML 和说明。SHA-256 为 ded7324147fdc7e3a1cc9f9d7e141f75c04a89a8f4a397fb2a5c756d243351fc。Python 控制器和实测表需使用本仓工作区 |
| 版本标识 | [原资产校验](../../artifacts/2027_wheelleg/20261226-04-fixed/original.sha256) · [组合资产与入口校验](../../artifacts/2027_wheelleg/20261226-04-fixed/assembly.sha256)。组合清单 SHA-256 为 f2b5196839e451dcee8879a99fdfb143e36d5f0c8bd9d606e9b0a33636f58d58 |
| 检查环境 | RTX 4060 Laptop，Python 3.12.3、PyTorch 2.14.0+cu130、CUDA 13.0、MuJoCo 3.11.0。独立检查入口 seed 1，20 环境、200 个策略步、2000 个物理步、0 学习更新 |
| 装配与质量 | [源数据对照](../../artifacts/2027_wheelleg/20261226-04-fixed/source_check.json) · [质量审计](../../artifacts/2027_wheelleg/20261226-04-fixed/mass.json)。URDF 19.515513 kg，XML 19.761354 kg。车身和云台惯量按 04 导出值，实物待核 |
| 运行结果 | [04 GPU 报告](../../artifacts/2027_wheelleg/20261226-04-fixed/gpu-04-1/report.json)。复位最大连接误差 7.33×10⁻⁹ m，最低离地约 2 mm，内部滑杆输出采样 597～1043 N。无非有限状态。未验证策略运动、真机或板端时序 |
| 基线限制 | 原任务预检在 config_record 写入 JSON 时遇到 rewards.load_reward_scales 函数，未进入 GPU 阶段；当前共享配置默认轮模型也与 2027 直接轮矩要求不符。[原入口日志](../../artifacts/2027_wheelleg/20261226-04-fixed/gpu-2027.log)。未修改原任务或用组合检查代替其验收 |

复核用同一复位姿态渲染了[原模型](../../artifacts/2027_wheelleg/20261226-04-fixed/wheelleg_2027_210.png)和[组合模型](../../artifacts/2027_wheelleg/20261226-04-fixed/wheelleg_2027_04_210.png)。整机重心升高约 53.3 mm。下一步优先确认上装实物与 CAD 的计重范围。

## 2026-12-26 后续接入行走任务

[04 行走入口](../mjlab-2027-wheelleg.md#04-固定云台独立行走任务) 使用原组合模型，未更换任何 URDF、XML、网格或实测参数。配置显式使用 2027 直接轮矩，移除从共享奖励配置带入的函数引用。原版和 04 共用训练参数，各自校验任务和物理资产。上文组合清单对应接入训练任务前的版本。

[新入口与资产快照清单](../../artifacts/2027_wheelleg/20261226-04-walk/cli-04/source_sha256.json) · [04 GPU 检查](../../artifacts/2027_wheelleg/20261226-04-walk/gpu-04/report.json) · [原版 GPU 检查](../../artifacts/2027_wheelleg/20261226-04-walk/gpu-original/report.json) · [配置与隔离检查](../../artifacts/2027_wheelleg/20261226-04-walk/isolation.json)

原入口默认外车检查引用的 8000 轮权重本机缺失。本次指定本地复旦 Walk 的 `20261226_fudan_plane_h019_022_3000_to4000_01/model_final.pt` 检查外车拒绝，另用两份本次预检的零更新权重双向核对任务隔离。04 回放仅用预检随机网络确认入口，未执行 PPO 学习，无可部署策略。
