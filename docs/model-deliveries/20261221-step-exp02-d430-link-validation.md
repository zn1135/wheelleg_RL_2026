# exp02 单级 20 cm · D430 / Jetson 视觉推理链路交付

**仅用于一级 20 cm 台阶 + D430/Jetson 视觉推理链路联调。禁止用于 A-A 双段凸唇高台首测。** H7 负责人 **待确认**，Jetson 负责人 **待确认**。本次只做离线导出和对齐，未替换部署模型、未烧录、未执行带动力测试。

- 2026-12-21，训练侧整理，接收人和独立复查人待确认。老车 `chuanliantui_new_1` 实体闭链，任务 `fudan_ppo_step`，硬件版本及实机标定待确认。
- [导出目录](../../exports/fudan_ppo_step_d430/20261221_exp02_single_level_d430_v1/) · [新接口和状态机](../interfaces/20261221-step-exp02-d430-link-validation.md) · [训练和评估报告](../../artifacts/fudan_ppo_step_d430/20261221_1632_exp02/RESULTS.md)
- 新接口 `fudan-step-exp02-d430-physical25-state229-v1`。旧包使用外部历史和单一动作输出，**不能直接替换旧双输入引擎**。本次导出不含切模、台阶检测、停车外环或电机控制。

[下载五文件联调包](../../artifacts/fudan_ppo_step_d430/20261221_exp02_export_v1/20261221_exp02_single_level_d430_v1.zip) · [独立压缩包复核](../../artifacts/fudan_ppo_step_d430/20261221_exp02_export_v1/zip-check.json)。ZIP 的 SHA-256 为 `5a9ae2c4195efb05bd0c03798e8ad5811343133a46a78378c0872590ff6eab64`。在不加载任何 PT 的独立进程中，从 ZIP 读取图和向量完成 256 组单步及递推复核，结果与下表一致。

## 接收方先核对

固定 batch=1，单步，FP32，opset 17，IR 8。按名称绑定。

|方向|名称|形状|联调要点|
|---|---|---|---|
|输入|`obs`|[1,25]|当拍本体，图外缩放并裁剪至 ±100|
|输入|`depth`|[1,1,27,48]|图外准备，NCHW，范围 [0,1]|
|输入|`h_in`|[1,1,229]|初始全零，之后使用上拍的完整 h_out|
|输出|`action`|[1,6]|六轴原始动作，外部再限幅和映射|
|输出|`h_out`|[1,1,229]|保存全部 229 个值，禁止只保留 128 个|

**历史在图内。** 无 history 或 obs_history 输入。状态索引 0–127 为 GRU 记忆，128–227 为前四拍 25 维本体，228 为有效位。复位、重新接入或切换模型须将整个状态和上一动作清零。第一拍自动复制同一份当前帧补齐五帧。以后每 10 ms 只推进一次，即使相机未刷新也要回传状态；相机缓存不可跨复位沿用。

**深度在图外。** 848×480 原始 Z16 按设备深度单位转米，档案值 0.001 m/单位。左 7% 盲区置零，保留全图视场不横向拉伸。像素中心最近邻缩采到 48×27，左 3 列为零。有效深度闭区间 [0.25,2.50] m，用 `(z−0.25)/2.25` 归一化。无效、非有限、空洞或超量程置零。训练直接使用 48×27 仿真射线距离；实机输出光轴 Z，缩采映射和几何差异尚需在目标端比对。原始 7% 取 59 列；采样公式、帧龄和故障处理见[接口记录](../interfaces/20261221-step-exp02-d430-link-validation.md)。

六轴依次为 `lf0 / lf00 / lfwheel / rf0 / rf00 / rfwheel`。动作图外裁剪至 ±100，按原顺序回填下一拍 obs[19:25]。训练物理 / PD / 策略周期为 1 / 5 / 10 ms，四腿目标为名义角加 0.5 倍动作，双轮目标速度为 10 倍动作。实际 H7 轴序转换、限位、标定、延迟和联锁须由负责人核对。

## 权重与交付文件

|源文件|SHA-256|
|---|---|
|[exp02 学生，第 240 轮](../../logs/mjlab/fudan_ppo_step_d430/20261221_1632_exp02/depth_encoder_best.pt)|`30111df7c94ff35beee3930640a7988ee2597202f49262f631c4d1d6ed01c91e`|
|[盲 v19，第 3400 轮 model_final.pt](../../logs/mjlab/fudan_ppo_step/20261216-173314_sysid4400_1p5_v19_1000_l40/model_final.pt)|`dfafb43b898f8e8eee13bc262e5ec9a869a96993ceb579f68968f58e2da377ee`|

学生文件含 `history_residual_v1` 的完整深度骨干与校正网络，无 Actor、无优化器。按实际字典严格加载，一并装入冻结 v19 的 28→128→64→32→6 Actor。未把 Teacher 原估速分支或 Critic 打进图中。[20261216 的旧 ONNX](../../exports/fudan_ppo_step/20261216_sysid4400_1p5mps_v19_model3300_v3/interface.json) 来自 **model_3300.pt**，源 SHA-256 为 `27f8e37c8ac628df4525a2cff781a3bfff0165b827cb9377fbd983b38ff1f1c3`。本次没有使用这份旧 ONNX 拼接。

|交付物|SHA-256|
|---|---|
|[policy.onnx](../../exports/fudan_ppo_step_d430/20261221_exp02_single_level_d430_v1/policy.onnx)|`c195981588958d4f345a03b6f4943f56b233e428a5ef157a083097840b8c0ec4`|
|[interface.json](../../exports/fudan_ppo_step_d430/20261221_exp02_single_level_d430_v1/interface.json)|`8a395800520fd230ebf2ec531e1a880eabc964b66045acd00f036a8523624164`|
|[export-check.json](../../exports/fudan_ppo_step_d430/20261221_exp02_single_level_d430_v1/export-check.json)|`232316127904f07a912d8f128cfa6bcff2d45dc095af1c7fd165f6982f721fa9`|
|[reference-vectors-256.npz](../../exports/fudan_ppo_step_d430/20261221_exp02_single_level_d430_v1/reference-vectors-256.npz)|`56e7c5a9cf846ca10d9ccb495c1d862a0b5dbf00d01959a36c728f1353eb4e0d`|
|[SHA256SUMS](../../exports/fudan_ppo_step_d430/20261221_exp02_single_level_d430_v1/SHA256SUMS)|`4518b2699f6ec57729b1efe402be3dbc6ea8adbddd8c63b807701e9de1e7c4a5`|

## 导出和数值验收

2026-12-21 本地，Python 3.12.3、PyTorch 2.14.0+cu130、NumPy 2.4.6、ONNX 1.23.2、ONNX Runtime 1.26.0，CPUExecutionProvider。19:11:34–19:11:43 [导出日志](../../artifacts/fudan_ppo_step_d430/20261221_exp02_export_v1/export.log)，19:11:52–19:12:01 [新进程复核](../../artifacts/fudan_ppo_step_d430/20261221_exp02_export_v1/verify.log)，均为北京时间，退出码均为 0。使用原包同一导出路径机制 `dynamo=False`，有旧导出器弃用提示。零优化更新，两次导出模型字节一致，完整 ONNX checker、固定形状、权重有限性、输出有限性及 4/4 校验和均通过。

|256 组 FP32 向量|动作最大绝对误差|动作平均绝对误差|状态最大绝对误差|
|---|---:|---:|---:|
|逐条使用 PyTorch 的 h_in|7.629395e−6|6.832494e−7|5.960464e−8|
|ONNX 自行回传 h_out|7.510185e−6|6.863562e−7|6.705523e−8|

通过要求为动作和状态的最大绝对误差均严格小于 `1e-4`，所有输入输出 NaN/Inf 为 0，历史缓存和有效位逐值一致。PyTorch 原生 GRU 与展开的单步运算在这些向量上最大差为 0。固定观测和初始状态，只换深度图，动作最大变化 0.014123，说明深度确实参与推理；这不是视觉改善越障成功率的证据。

向量为确定性合成数据，共四段，每段 64 拍，涵盖全零深度、固定深度、带孔阶跃、随机深度及重复帧。NPZ 键与图中五个张量同名，读第 i 条用 `v[key][i:i+1]` 保持 batch=1。单步先按保存的 h_in 检查。递推时在 0、64、128、192 处清零，其他拍回传引擎自身的 h_out，逐条与 action、h_out 金标比较。合成向量仅用于数值核对，不送电机。

在仓库根目录复核。重新导出须将 `--output` 指向不存在的新目录并去掉 `--verify-only`，原包禁止覆盖。

```bash
pkg=exports/fudan_ppo_step_d430/20261221_exp02_single_level_d430_v1
(cd "$pkg" && sha256sum -c SHA256SUMS)
mjlab_training/.venv/bin/python -B -m scripts.agent.fudan_ppo_step.export_exp02_d430 \
  --output "$pkg" --verify-only
```

[导出脚本](../../scripts/agent/fudan_ppo_step/export_exp02_d430.py) 的 SHA-256 为 `4102e965ce797efac68688aefd23fc309f82aefda87749de1e038727a85cda22`。完整复核需要两份本地权重、学生构造源码、配置和历史评估 JSON。仅有部署包时，直接按上述 NPZ 流程核验目标引擎，不需要 Teacher PT。

## 训练与复现来源

- 训练仓 [wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026)，导出分支 `26_wheelleg`，HEAD `5b9692dee674e70d89bd43c581c61103f060f368`，工作区有改动。导出 HEAD 不能代表训练时完整快照。部署仓实际版本、分支、提交、工作区修改、接收人和复查人待确认；无 PR。
- [导出关联差异](../../artifacts/fudan_ppo_step_d430/20261221_exp02_export_v1/export-context.patch) SHA-256 `b87045255c31da6ae660bf76312a7572450fc21bc3ef8087398844f51528921e`。[关键源码、未跟踪依赖及证据快照](../../artifacts/fudan_ppo_step_d430/20261221_exp02_export_v1/export-sources.tar.gz) SHA-256 `0c41f4523609bbebbf0d4bedf4ed7ab47fb14e619a75cb063ec224d2e13ec50d`。仅记录与本次导出相关的本地运行内容，未对其他工作区变更作交付。[输入指纹](../../artifacts/fudan_ppo_step_d430/20261221_exp02_export_v1/inputs.sha256)。
- 原训练为 `20261221_1632_exp02`，2026-12-21 16:32–16:39，L40、MuJoCo Warp GPU，seed 1，512 环境 × 24 步 × 240 轮。原入口为 `mjlab_training/.venv/bin/python artifacts/fudan_ppo_step_d430/20261221_iterations/train_history.py 20261221_1632_exp02`，仅作历史追溯，不要向该目录重跑。监督蒸馏采用 AdamW 固定 3e−4，纯 Teacher 驱动，冻结深度骨干，训练校正网络。未恢复优化器、未做 PPO 或 DAgger 混合。初始化自 [预训练末轮](../../logs/mjlab/fudan_ppo_step_d430/20261221_pretrain_01/depth_encoder_final.pt)，SHA-256 `7f2d636f867bd39d1b1ab5d4ecc84ee3fae0a4a060ce8ca7f90ca6279b4b07e8`。
- [原始配置](../../logs/mjlab/fudan_ppo_step_d430/20261221_1632_exp02/config.json) SHA-256 `980073e2540c2dd5f2eddea023826b97048293ba7346f60947853c7a4aef03bc`，含源码指纹。[训练曲线](../../logs/mjlab/fudan_ppo_step_d430/20261221_1632_exp02/train_curve.json)。最低 20 轮滑动动作 MAE 为 0.033978，第 240 轮。原实验无 TensorBoard 事件文件。训练端版本记录见[实验台账](../../artifacts/fudan_ppo_step_d430/EXPERIMENT_LOG.md)，完整远程训练工作区和运行时驱动版本未重新取证。
- [实体闭链 XML](../../resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml) SHA-256 `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`。原传感器档案 SHA-256 `da5973f727847e5616204c3a365c92a9419e78100c61e037cee571c9a91c58fd`。

## 行为证据与交接边界

[历史 GPU 闭环明细](../../artifacts/fudan_ppo_step_d430/20261221_1632_exp02/eval_summary.json) 使用名义物理，seed 42、100，每种子每组 20 平地 + 44 个固定 20 cm 单级上台，接近速度范围 1.3–1.7 m/s、目标高度 0.35 m。每组每环境仅计首次终止。上台需完成越沿和连续 2 秒稳定停车。平地不触发登台成功事件。

|已有 PyTorch 结果|上台完整稳停|平地摔倒|平地边界截断|
|---|---:|---:|---:|
|盲 v19 Teacher|88/88|0/40|10/40|
|exp02 名义 D430|88/88|0/40|10/40|
|exp02 强退化及抖动|88/88|0/40|10/40|

未做该模型深度置零闭环、ONNX 物理回放、统一行走或起立验收。Isaac 不适用。exp02 蒸馏的是盲 v19 的速度估计与动作，不能将上述统计解释为能凭视觉提前判断高度或通过双段凸唇。**禁止用于 A-A 双段凸唇高台首测。**

1. **Jetson 负责人待确认**。按新哈希独立建引擎，记录运行库、精度、构建参数和引擎校验值。先断开动力离线比对 256 组动作及状态，再回放实录核对深度方向、盲区、数据龄、复位和最坏端到端延迟。目标设备的 TensorRT 解析、算子、FP16 误差和 10 ms 周期均未验证。
2. **H7 负责人待确认**。逐槽核对本体、上一动作、闭链标定、保护、5 ms PD、10 ms 策略与掉线处理。未改固件、未生成板端网络、未编译烧录或上车。任何缺帧、复位或数值机制未核实前不放行。
3. **回退**。保留已核验的原模型和对应输入适配程序；参考[旧版交付记录](20261216-step-sysid4400-1p5mps-v19-model3300.md)。回退须整体恢复旧引擎、旧双输入历史和运行配置，不混传新状态。现场原部署版本和可回退性待负责人确认。
