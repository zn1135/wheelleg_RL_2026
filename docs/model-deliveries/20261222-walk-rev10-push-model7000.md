# 老车 Walk rev10-push 7000 模型交付记录（含风险提示）

- **日期**：2026-12-22
- **任务**：`fudan_ppo_walk`（保留 `pitch_step3` + 地面摩擦 DR `[0.4, 1.2]` + 稳髋放轮 `parking_hip_hold`，叠加 `reversal_env_ratio=0.10` 与冲量推扰 `--walk-push`）
- **接续链路**：`Walk 6000` → `rev10 6300`（`8a069ef6…`）→ `rev10+push 7000`
- **候选模型**：`logs/mjlab/fudan_ppo_walk/20261222_walk6300_rev10_push_to7000_01/model_7000.pt`（SHA-256 `a6d64e8a5285310f57cfd65722e88706fea9e1afdf58e91cbdb503a2cb82324a`）
- **正式导出包**：[20261222_walk_rev10_push_model7000_v3](../../exports/fudan_ppo_walk/20261222_walk_rev10_push_model7000_v3/)（[SHA256SUMS](../../exports/fudan_ppo_walk/20261222_walk_rev10_push_model7000_v3/SHA256SUMS)）

## 1. 接口与导出校验

- **网络接口**：与 `Walk 4400 / 5400 / 6000` 完全一致，无需改动部署代码
  - Contract：`fudan-ppo-walk-physical25-history125-critic144-v1`
  - Reset / history：`fudan-physical-pd-centred-warmup-noisy5-clipped-history-v3`
  - 输入：`obs [1, 25]`、`obs_history [1, 125]`；输出：`actions [1, 6]`
  - 时序：`physics_dt=0.001 s`、`pd_dt=0.005 s`、`policy_dt=0.01 s`
- **ONNX 校验**：
  - `policy.onnx` SHA-256：`2c176826d95b1be6a3f695a98592e3ae37b71039779f4ded791e600925e4a74a`
  - 两次独立导出逐字节一致（`True`）
  - `onnx.checker.check_model(..., full_check=True)` 通过
  - 256 组参考向量：`onnxruntime` CPU 最大绝对误差 `5.722×10⁻⁶`（均值 `6.145×10⁻⁷`），`ReferenceEvaluator` 最大 `9.060×10⁻⁶`，零 NaN/Inf
  - 四项文件 `SHA256SUMS` 校验 4/4 通过

## 2. 验收对比摘要（详见 [RESULTS.md](../../artifacts/fudan_ppo_walk/20261222-walk6000-6300-6900-7000-accept-01/RESULTS.md)）

| 模型 | 987 总过 | 名义/47 | 冻结 4 档停车（过/24） | 冻结 `±3 m/s` 最坏俯仰 | 重复压测倒地 | 9–11 Hz 抗抖 |
|---|---:|---:|---:|---:|---:|---:|
| `6000`（推荐基线） | 59 | `43/47` | `0.049/0.049/0.066/0.071` (`12/24`) | `6.26°` | `0/144` | `+0.00 dB` |
| `6900`（推扰备选） | `64` | `38/47` | `0.069/0.071/0.089/0.085` (`0/24`) | `7.93°` | `0/144` | `-0.48 dB` |
| **`7000`（本次用户指定导出）** | **`64`** | `38/47` | `0.086/0.084/0.079/0.082` (`0/24`) | `22.11°`（复跑 `89.17°`） | **`3/48`（高档 `+3→-3`）** | `+1.11 dB` |

## 3. 安全风险与待确认项

- **高风险提示**：`7000` 在冻结重复压测中，高档 `+3→-3 m/s` 出现 **3/48 次摔倒（最大 89.2°）**，中档 `+3→-3 m/s` **48/48 超过 20°**；**上车实测务必使用保护绳**。
- **回退方案**：保留 `Walk 6000`（`20261222_walk_fric_hiphold_model6000_v3`）与 `Walk 5400` 作为回退。
- **未测项与待确认**：起立未测；`deployment/` 未修改；H7/Jetson 复查、板端引擎复验及真机行为均**待确认**。
