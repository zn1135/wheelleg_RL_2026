# Jump 5500 · Jetson 独立候选包

供老车串联闭链轮腿机器人做平地仿真到真机差异摸底。17.10 kg 是本轮固定实车参数仿真底座。训练使用相应共享物理底座和 DR 1.0，叠加双轮峰值奖励 64，保留预载、止沉和原机身高度奖励。交付日期 2026-12-09，训练侧自检完成，H7 负责人独立核对待确认。

## 权重与接口

- 源文件 `logs/mjlab/fudan_ppo_jump/20261209_sysid_peak_additive_resume4500_to5500_01/model_final.pt`，SHA-256 为 `cc152c4ad34e7f757192ae6e55bcc992c44426953336bf39571d9d7c455b4481`。
- ONNX SHA-256 为 `8d861d51b6f5fb6a8c277f9f546dcd92295422192d8b2858888285f8315efa16`。Opset 17，FP32，静态 batch 1。输入 `obs [1,25]`、`obs_history [1,125]`，输出 `actions [1,6]`。图内由 ELU encoder 与 actor 推理。
- Jump 契约为 `fudan-jump-physical25-history125-v1`。与已归档抗抖 Walk 4000 stage 对应 checkpoint 的完整 `control`、`control_timing` 和 `reset_contract` 逐项一致。腿 PD 20/1，轮 PD 0.1/0。积分/PD/策略 1/5/10 ms，实机 PD/策略 200/100 Hz。两边使用 `fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3`，五帧从旧到新。现场观测沿当前宿主正常处理，`gyro_x` 直通。
- 当前帧和 Jump 历史的指令均按 `[vx × 3.0, yaw × 0.25, height × 5.0]` 编码。Walk 使用 `[2.0, 0.25, 5.0]`，所以来自 Walk 已编码帧的 vx 应乘 1.5。分别维护两套指令编码，不对已缩放的历史再次乘倍率。对照评估的高度指令为 0.26 m，对应观测 1.30，训练范围 0.22–0.30 m。动作仍六维，具体物理映射、控制增益和限矩沿既有已验证链路。
- 本机 `onnx.checker.check_model` 和 256 组 PyTorch／ONNXRuntime CPU 对照通过，最大绝对误差 `9.5367431640625e-06`，容差 `atol=2e-5, rtol=1e-5`。参考向量由种子 5500 生成，两个 BIN 为小端 float32。每条输入由 25 个当前值后接 125 个历史值组成，输出每条 6 个值。

## 上机独立验证

从工作站运行 `bash ./stage-and-verify.sh`。脚本要求已确认 Jetson 主机指纹、有 SSH 访问权限，并在机器人失能的空闲窗口执行。它只创建 Jetson 上的新 `jump5500-sysid-peak-stage`，复用现有 Walk 4000 二进制的离线 `convert` 和 `vectors` 子命令，构建独立 FP32 引擎并关闭 TF32。完成后回传 `export-check.json`，其中包含 256 组的 TensorRT 最大误差、P95 和最大推理耗时。该流程不打开串口，也不管理 systemd。Jetson 从本机 SSH 超时，TensorRT 实测待执行。

## 真机首轮测试

1. 出力保持失能，确认急停和保护绳有效，先在隔离平地测试。核对板端反馈新鲜、无故障、禁能时零力矩请求，原四髋 ±40 N·m 限矩生效。
2. 先通过独立 TensorRT 验证。经确认后在独立 Jetson 宿主候选中绑定 5500 的 ONNX 哈希及引擎，记录模型 ID 5500，保持 Walk 4000。仓库中的历史 Jump 宿主快照含旧哈希、旧高度指令和 80 ms 缓冲，实际部署宿主版本需另查。试跑方案使用首次有效轮支撑确认后 **200 ms** 切回 Walk，先在伪串口核实选择、复位、超时和缓冲时序。缓冲属于宿主控制，ONNX 只做推理。
3. 由现场负责人确认后再做单次平地低速起跳，记录原始 JRL2、实际推理输入与动作、轮载、姿态、触地与切模时间以及视频。对仿真和实机使用相同速度、机高和切换口径。出现故障、连续丢帧、大幅摆腿或倾倒趋势即退出，保留日志。5500 等尺寸隧道仿真 0/140 严格通过，本轮适用范围为平地摸底。

[交付与来源记录](MODEL-HANDOFF.md) · [接口清单](interface.json) · [文件校验](SHA256SUMS)
