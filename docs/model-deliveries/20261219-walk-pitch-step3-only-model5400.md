# 老车 Walk pitch-step3-only 5400 模型交付记录

- **日期**：2026-12-19
- **任务**：`fudan_ppo_walk`（平地行走，无 `parking_fix`，纯 `--walk-pitch-step3`）
- **基线模型**：`logs/mjlab/fudan_ppo_walk/20261210_walk_lowh_wheeldr_resume4000_to5000_01/model_4400.pt`（SHA-256 `b4bbcc90b528184ee46870bd677c97a676f8039b3322ffe8f5aab391e34746b3`）
- **候选模型**：`logs/mjlab/fudan_ppo_walk/20261218_walk4400_pitch_step3_only_to5400_01/model_5400.pt`（SHA-256 `7e6fad9648afcbdb337303023ffabbd5e0d656f89db82ea6410079cc2fe6682a`）
- **正式导出包**：[20261219_walk_pitch_step3_only_model5400_v3](../../exports/fudan_ppo_walk/20261219_walk_pitch_step3_only_model5400_v3/)（[SHA256SUMS](../../exports/fudan_ppo_walk/20261219_walk_pitch_step3_only_model5400_v3/SHA256SUMS)）

## 1. 接口与导出校验

- **网络接口**：与 `Walk 4400` 完全一致，无需改动部署代码
  - Contract：`fudan-ppo-walk-physical25-history125-critic144-v1`
  - Reset / history：`fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3`（5 帧、每帧 25 维、clip ±100、`repeat_same_noisy_clipped_frame5`）
  - 输入：`obs [1, 25]`、`obs_history [1, 125]`；输出：`actions [1, 6]`
  - 时序：`physics_dt=0.001 s`、`pd_dt=0.005 s`、`policy_dt=0.01 s`
  - PD：`leg Kp=20.0 / Kd=1.0`，`wheel Kp=0.1 / Kd=0.0`
- **ONNX 校验**：
  - `policy.onnx` SHA-256：`6bb648418b11d3464e59872aa337f09706be339f29488fd692066586ffb8c821`
  - 两次独立导出逐字节一致（`True`）
  - `onnx.checker.check_model(..., full_check=True)` 通过
  - 256 组参考向量：`onnxruntime` CPU 最大绝对误差 `5.722×10⁻⁶`（均值 `5.633×10⁻⁷`），`ReferenceEvaluator` 最大 `7.629×10⁻⁶`，零 NaN/Inf
  - 四项文件 `SHA256SUMS` 校验 4/4 通过

## 2. 关键仿真验收摘要（GPU 0 更新）

详见 [RESULTS.md](../../artifacts/fudan_ppo_walk/20261219-walk5400-pitch-step3-only-accept-01/RESULTS.md)（`wheelleg-unified-gpu-acceptance-v1`，`mujoco_warp_gpu`，同初态 987 组）：

| 指标 | Walk 4400 | pitch-step3-only 5400 | 变化 |
|---|---:|---:|---|
| 987 总通过 | 54 / 987 | 56 / 987 | +2（新增 12 / 退化 10，0 摔倒） |
| 987 名义 47 例 | 34 / 47 | 32 / 47 | -2（`spin_0_-2_0.26__50001` yaw_mae 0.1046、`height_1__50001` vx_mae 0.1179） |
| 9–11 Hz 最大增益变化 | 基线 | +0.037 dB | 几乎持平（警戒线 +2 dB） |
| 冻结 `-3→+3` 低/中/高档俯仰峰 | 18.05° / 19.19° / 6.27° | 2.69° / 4.44° / 4.12° | -85.1% / -76.9% / -34.4% |
| 冻结 `+3→-3` 低/中/高档俯仰峰 | 17.42° / 22.60° / 3.03° | 9.99° / 7.17° / 5.77° | -42.6% / -68.3% / +2.7° |
| 冻结 `+3→0` 低/中/高档俯仰峰 | 6.45° / 5.27° / 5.42° | 5.79° / 4.93° / 6.11° | 保住下蹲刹车（未退化） |
| 冻结 `R06_8301` 实车窗口 | 17.01° | 5.48° | -67.8% |
| 冻结 4 档停车尾速峰（含 0.17648 m） | 0.190 / 0.191 / 0.249 / 0.242 m/s | 0.157 / 0.175 / 0.170 / 0.215 m/s | 4 档全降，膝余量全正 |

## 3. 限制与待确认项

- **起立能力**：未测
- **回退方案**：保留 `Walk 4400` ONNX（`20261211_walk_lowh_wheeldr_model4400_v3`）作为回退
- **部署端与真机**：`deployment/` 未修改；H7/Jetson 负责人复查、板端引擎复验、实机 `-3↔+3 m/s` 阶跃及真机行为均**待确认**
