# 老车单 ONNX 联合策略交付记录

2027-01-02，Codex，训练侧本地交付。用户试用与 H7、部署端负责人独立核对待确认。适用 17.09998 kg 闭链串联腿 chuanliantui_new_1，任务 fudan_ppo_walk、fudan_ppo_step、fudan_ppo_down。板卡版本待核实。

**联合模型用于仿真与离线联调。** 运行时每个控制实例只创建一个 ONNX Runtime 会话。选择 Walk 或 Step 仍由外层发起。图内预读分上阶、直下、斜下。直下 2.5 m/s 档使用新策略，零速停车阶段保留视觉记忆。见 [aa-walk-step-continuous-v2 接口](../interfaces/20270102-walk-step-continuous.md)和[验证摘要](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/export-check.json)。

在[导出目录](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2)运行 `sha256sum -c SHA256SUMS` 核对三个文件。推理只加载 `policy.onnx`，可参考 [Joint](../../scripts/agent/aa_joint/continuous_policy.py)。重新合并需要训练侧的原始直下权重与视觉环境。真机数据、完整仿真工作区和训练日志不随模型发布。

## 版本与复现

| 项目 | 内容 |
|---|---|
| [训练仓](https://github.com/zn1135/wheelleg_RL_2026) | 分支 26_wheelleg，ce89b0253b87eb65956e953bcbfa6b6e5ac60ac7。导出时的工作区含未提交改动，以下指纹对应当时的本机快照 |
| [部署仓](https://github.com/ynzz33/RL-Deployment) | 实测包的历史基线 b4bd39daf67d50fba6f475f83cb89d140791a77a，当前分支、实际版本及工作区待核实。此次未进入部署侧修改，无 H7 补丁或 PR |
| 代码和配置 | 本机源码快照 `540109ffaaec179669af4d0f12e93b393bbfd4f22e5b3d6eb71f8775b2cd6f56`，含前序训练及验证依赖。相对 HEAD 的已跟踪文件差异 `beee5beb6afabca25bfa0202550574e196e553b2afa8fed6a2801d1d56c2e304`。源码快照及差异保留在训练侧 |
| 本机和资产 | RTX 4060 Laptop，Python 3.12.3、PyTorch 2.14.0、CUDA 13、MuJoCo 与 MuJoCo Warp 3.11.0、Warp 1.17.0、mjlab 1.6.0、ONNX 1.23.2、ORT 1.26.0。原 URDF 8a4fa63158fe…、训练 URDF 0175d22d37bd…、XML ed817cf8b0d4…、辨识 ec4976fd8997… |
| 来源 | [联合 v1](20270101-walk-step-manual.md)提供 Walk 8300、上阶 37-12、斜下及原分档逻辑。直下学生提供连续视觉与落地控制，教师第 60 轮、学生第 35 轮。独立直下训练快照及日志保留在训练侧 |
| 本次运行 | 仅合并和验证。无训练命令、新增训练轮次、优化器恢复、TensorBoard 运行或新训练快照。固定仿真种子 100023。环境使用原地面内部接触复核 `interior-plane-recheck-v1`，保持原动力学和门限 |

## 文件与 SHA-256

| 文件 | SHA-256 |
|---|---|
| [联合 v2，6,094,187 字节](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/policy.onnx) | `2dd07a5b41bbd0669e2bb366aeadbb49c04688d3e7bc9bd8bf5ee304d71477e3` |
| [接口说明](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/interface.json) | `e08aaf1470a3dac26a5ec810bc50fb247d4235e93cd0a5fb043ac141a8a1d5df` |
| [合并代码](../../scripts/agent/aa_joint/continuous_switch.py) | `c83327dee35ec4fe8e97be043cfe865161c65cb37089470998268484973a426b` |
| [原联合 v1](../../exports/fudan_ppo_step_d430/20270101_walk_step_manual_v1/policy.onnx) | `37cc9d9d799e1b080305b0ff5b09871b056c3631166f075ae0f1a04b13336d45` |
| 直下独立版 | `2668c1eca308191ca22e82b0022adb33c9869e18810a5fc4218a5148a1d59b12` |
| 五组起点 | `c2ca6d981d953eaf65708ba11ac7e35a86549791465f85fe3a887028fd8ebbb3` |

固定 batch 1，opset 17，FP32 输入 obs [1,25]、depth [1,1,27,48]、h_in [1,1,232]、obs_history [1,125] 以及布尔标量 step_mode。输出 action [1,6] 和 h_out [1,1,232]。图内参数完整，部署侧需另外验证嵌套 If 支持。板端网络与固件未生成。

## 验证边界

- **图和数值**　完整图检查、[输入回放](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/export-check.json)通过。Walk 和原 Step 子图序列化字节不变。W01 330 拍、U01～U05 共 1610 拍及 5 个预读，与联合 v1 对照动作和记忆最大差都是 0。与记录的电机前动作另按绝对误差 1e−5 比较。参考向量、原斜下、低速档、无效预读也有覆盖。
- **闭环五组**　[单车 GPU](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/export-check.json) 5/5。各组 32 项初态与独立直下版本逐项相同。D01 主测均为 4.39 s，联合版 D04、D06、D07、D08 分别为 3.85、3.99、4.01、4.36 s。D01 [附加 5 次](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/export-check.json)为 4.30、4.33、4.29、4.16、4.36 s。全程未碰底盘、未触底。主测视频及报告一致性通过。录像和评分来自同次轨迹。
- **切换**　[六个场景](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/export-check.json)都完成接管、连续站稳 2 s、切回 Walk 并再运行 1 s。前一轮 [8.5 s 短窗上阶](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/export-check.json)已登顶，连续站稳 1.64 s，短窗未通过。按旧切换检查的 13 s 上限独立复测，两个上阶分别需 8.42、9.67 s，均有非轮接触。切换检查仅证明本次场景能衔接，未做全行走、完整上阶及起立验收。
- **策略合并**　[切换和初态复核](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/export-check.json)覆盖 4667 个控制拍。旧分支对照原联合模型，直下对照原学生。仅离线对照程序读入多个模型。每个仿真控制实例只打开合并后的模型，[加载审计](../../exports/fudan_ppo_step_d430/20270102_walk_step_continuous_v2/export-check.json)记录一个 ONNX 和一个推理会话。
- **真机与回退**　只回放旧实测输入，未验证实车动作、部署端帧同步、端侧数值、最坏耗时和用户操控。Isaac 与本次 mjlab 任务无关。未覆盖更宽的下阶速度、距离和姿态分布，切入条件变化后的稳定性仍待核对。旧版文件未覆盖，回退使用联合 v1 与其配套调用逻辑。优先在 5800H 上断开执行器，核对逐拍输入、输出及推理时间，再决定是否转入实车验证。
