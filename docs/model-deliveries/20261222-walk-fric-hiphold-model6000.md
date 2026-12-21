# 老车 Walk fric-hiphold 6000 模型交付记录

- **日期**：2026-12-22
- **任务**：`fudan_ppo_walk`（保留 `--walk-pitch-step3`，新增地面摩擦 DR `[0.4, 1.2]` + 稳髋放轮 `--walk-parking-hip-hold`）
- **起点模型**：`logs/mjlab/fudan_ppo_walk/20261218_walk4400_pitch_step3_only_to5400_01/model_5400.pt`（SHA-256 `7e6fad9648afcbdb337303023ffabbd5e0d656f89db82ea6410079cc2fe6682a`）
- **候选模型**：`logs/mjlab/fudan_ppo_walk/20261221_walk5400_fric_hiphold_to6400_01/model_6000.pt`（SHA-256 `cc2757149a5739cc6be34b9f77e4bb2c01b8ca461dd0c36670acb05b5b6260bd`）
- **正式导出包**：[20261222_walk_fric_hiphold_model6000_v3](../../exports/fudan_ppo_walk/20261222_walk_fric_hiphold_model6000_v3/)（[SHA256SUMS](../../exports/fudan_ppo_walk/20261222_walk_fric_hiphold_model6000_v3/SHA256SUMS)）

## 1. 接口与导出校验

- **网络接口**：与 `Walk 4400 / 5400` 完全一致，无需改动部署代码
  - Contract：`fudan-ppo-walk-physical25-history125-critic144-v1`
  - Reset / history：`fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3`
  - 输入：`obs [1, 25]`、`obs_history [1, 125]`；输出：`actions [1, 6]`
  - 时序：`physics_dt=0.001 s`、`pd_dt=0.005 s`、`policy_dt=0.01 s`
  - PD：`leg Kp=20.0 / Kd=1.0`，`wheel Kp=0.1 / Kd=0.0`
- **ONNX 校验**：
  - `policy.onnx` SHA-256：`1b102ae3130dec6d07d9f71545416b748158f922f42559d221b541eaff19151f`
  - 两次独立导出逐字节一致（`True`）
  - `onnx.checker.check_model(..., full_check=True)` 通过
  - 256 组参考向量：`onnxruntime` CPU 最大绝对误差 `4.768×10⁻⁶`（均值 `5.419×10⁻⁷`），`ReferenceEvaluator` 最大 `7.629×10⁻⁶`，零 NaN/Inf
  - 四项文件 `SHA256SUMS` 校验 4/4 通过

## 2. 筛选与对比摘要（冻结实车物理，0 更新）

详见 [screen_summary.json](../../artifacts/fudan_ppo_walk/20261222-walk6400-fric-hiphold-accept-01/screen/screen_summary.json)：

| 轮次 | `0.17648 m` 停车 | `0.186 m` 停车 | `0.23824 m` 停车 | `0.30 m` 停车 | 12 组 `±3 m/s` 最坏俯仰 | `R06_1924` | `R12_3218` | `+3→0` 最坏 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `5400` | `0.159 (0/6)` | `0.176 (0/6)` | `0.170 (0/6)` | `0.220 (0/6)` | `11.56°` | `26.94°` | `23.05°` | `6.18°` |
| **`6000` ★** | **`0.049 (6/6)`** | **`0.050 (6/6)`** | `0.066 (0/6)` | `0.073 (0/6)` | **`6.26°`** | **`8.17°`** | `21.25°` | **`6.26°`** |
| `6400` | `0.033 (6/6)` | `0.035 (6/6)` | `0.043 (6/6)` | `0.060 (0/6)` | `28.42°` | `5.97°` | `6.13°` | `6.89°` |

*(注：`6400` 在完整 987 GPU 验收为 `68/987`、名义 `39/47`、9–11 Hz `-0.808 dB`，因冻结 `±3 m/s` 阶跃反弹至 `28.42°` 未选为本次导出；`6000` 尚未单独跑完整 987 和实车。)*

## 3. 限制与待确认项

- **未测项**：`model_6000.pt` 完整 987 GPU 验收、9–11 Hz 抗抖、起立能力均未单测
- **回退方案**：保留 `Walk 5400`（`20261219_walk_pitch_step3_only_model5400_v3`）与 `Walk 4400` 作为回退
- **部署端与真机**：`deployment/` 未修改；H7/Jetson 负责人复查、板端引擎复验及真机行为均**待确认**
