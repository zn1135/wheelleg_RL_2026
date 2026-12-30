# 老车 Walk 混合地形第 8300 轮模型交付

**供离线联调。** ONNX 数值校验通过。已测的 23° 单次上下坡有机身触地，高度、双轮承重未达标。未替换现用模型，未做实车验证。

2026-12-30，训练侧由 Codex 整理，接收方为 Jetson / H7 负责人，独立复查待确认。机器人为老车 `chuanliantui_new_1` 实体闭链，任务 `fudan_ppo_walk`。实物版本待核实。训练侧在维护分支直接交付，无 PR。部署侧代码未改，板端版本及负责人签认待确认。

[接口、图外处理与兼容性](../interfaces/20261230-walk-mixed-model8300.md) · [ONNX](../../exports/fudan_ppo_walk/20261230_walk_mixed_200mm_model8300_v3/policy.onnx) · [256 组参考向量](../../exports/fudan_ppo_walk/20261230_walk_mixed_200mm_model8300_v3/reference-vectors-256.npz) · [文件校验清单](../../exports/fudan_ppo_walk/20261230_walk_mixed_200mm_model8300_v3/SHA256SUMS)

## 版本与来源

- 训练仓 [wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026)，分支 `26_wheelleg`，训练基线 `f4cc7ca26d2cde1c4d28d8a6b327e0fda76e2672`，运行时有未提交改动。导出器与训练快照一致。
- 部署侧沿用[直连记录](../interfaces/20261227-fudan-direct-can.md)所指的 [RL-Deployment](https://github.com/ynzz33/RL-Deployment) 分支 `codex/jetson-direct`、提交 `5804223576363cd79cb7ee4820504983a4b5fc2a` 作为参照。核对时工作区有改动，未用于本次训练或导出。训练仓内置 H7 同训练仓基线，实际部署版本待确认。
- 训练运行目录为 `logs/mjlab/fudan_ppo_walk/20261230_walk7800_mixed_to8300_01/`，下称 `RUN`。证据目录为 `artifacts/fudan_ppo_walk/20261230_walk7800_mixed_to8300_01/`，下称 `EVIDENCE`。这些目录只保留于训练工作区，未纳入 Git。接收方如需复训须另取原始权重及训练快照。
- 训练环境为 NVIDIA L40、Python 3.12.3、PyTorch 2.14.0+cu130、CUDA 13.0、mjlab 1.6.0、MuJoCo 和 MuJoCo Warp 3.11.0、Warp 1.17.0。Isaac 不适用。机器人资产沿用[任务总表](../../mjlab_training/configs/models_and_tasks.yaml)的老车组合，部署行为不能由仿真推定。

| 训练工作区文件 | SHA-256 |
|---|---|
| `RUN/model_final.pt`，含编码器和优化器 | `d7a974a013d81e9cd2d9057006c3386a2438d2ccb5dbb83fe74e0259026e3fa9` |
| `RUN/training_report.json` | `9bf204329f21e5919a985205dda6bb4fb0a15ba6f9064a72eec32efcf6eff8a3` |
| `RUN/source_sha256.json` | `b8c35b05771d66c259a589a1fc7017c7171ae142238ba642108ec9a2ac8cef9b` |
| `EVIDENCE/inputs.sha256`，远程冻结输入清单 | `1dbed970656ce0f12b114becef645c3bd81fcfd74d2b3cc1f7fe06e3f2b5acd4` |
| `EVIDENCE/export8300/training.patch`，Walk 相关已跟踪差异 | `620f03c557fd8d8ac837986d9f5eda27ba559d1c17b9fe4063d64a5850d1cd34` |
| `EVIDENCE/export8300/training-new-files.json`，混合地形与预检源码 | `70a250c30f92642e4d6762c7a5c7487829275471764c41fb360b64dac857735b` |
| `EVIDENCE/remote/precheck/report.json`，实际参数 | `d08616e165bb7674cf35001fe63d6a2c0ca943e4d9fc5023677556be6c80ed34` |
| `EVIDENCE/audit.json`，续训审计 | `fc69376d9896da1f6f6f9f019b1706c2f6da4bc67c70492296fc728d83cf6d30` |
| 老车训练 URDF | `0175d22d37bd3f25530ae6c3e4b2c8faefb2155bbd3efbb1bd902fd4b450c698` |
| 老车闭链 `mjlab/chuanliantui.xml` | `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11` |
| `policy.onnx`，opset 17，float32，25 + 125 → 6 | `5941c68957d1cfc90127615bb2c2a64c121373288ccef815093ef459d6411279` |

## 训练与导出

从第 7800 轮完整恢复网络、双优化器和随机数状态，物理回合和历史重建，使用当前 Jetson 直连时序。父模型 SHA-256 为 `c9d95d386f2ee2dc53e78f2df23c090415a4f8839aa6ed4e031ff08b62755932`。A6400 平地参考模型 SHA-256 为 `1f38617d22ec3e567e1247c2c8c0d56cd796d861eb8cde9624ba08c82e0b5983`。

4096 个环境中平地、四面坡、崎岖路段各占 50%、25%、25%。平地摩擦系数 0.4～1.2，其他路面固定 0.8。平台高 200 mm，坡度 5°、10°、15°、23°。随机位置和朝向，车高 26～30 cm，每 5 秒换指令。旧坡向专项逻辑不参与。远程训练于北京时间 04:52～06:38 执行并正常退出，500 轮新增 98,304,000 条样本，两个优化器各更新 10,000 次，日志覆盖 7801～8300 轮。

以下为冻结训练环境中的命令记录。需使用原训练快照与对应预检。历史目录不应重用。

```bash
run=logs/mjlab/fudan_ppo_walk/20261230_walk7800_mixed_to8300_01
parent=logs/mjlab/fudan_ppo_walk/20261226_v25_h019_022_ramp4_orient_resume6800_to7800_01/model_final.pt
proof=artifacts/fudan_ppo_walk/20261230_walk7800_mixed_to8300_01/precheck/report.json
scripts/mjlab.sh train --task fudan_ppo_walk --terrain mixed --resume "$parent" \
  --num-envs 4096 --iterations 500 --seed 1 --device cuda:0 --precheck "$proof" --log-dir "$run"
mjlab_training/.venv/bin/python -m tensorboard.main --logdir "$run"
```

导出与复核在本机运行，退出码均为 0。以下复现命令使用新目录。两次导出的权重和图一致。单组随机自检的误差字段可能随输入变化，256 组固定向量另行复核。

```bash
export PYTHONPATH=mjlab_training/src:.
dest=artifacts/fudan_ppo_walk/export-8300-$(date +%Y%m%d-%H%M%S)
scripts/mjlab.sh fudan-ppo-walk export --checkpoint "$run/model_final.pt" --output "$dest/a"
scripts/mjlab.sh fudan-ppo-walk export --checkpoint "$run/model_final.pt" --output "$dest/b"
mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_walk.check_walk_export \
  --checkpoint "$run/model_final.pt" --folder "$dest/a" --repeat "$dest/b" \
  --vectors exports/fudan_ppo_walk/20261222_walk_rev10_push_model7000_v3/reference-vectors-256.npz
(cd "$dest/a" && sha256sum -c SHA256SUMS)
```

## 验证与交接边界

2026-12-30 北京时间，训练与检查的原始证据保留在 `EVIDENCE` 目录。远程 `remote/train.log` 和 `remote/train.exit` 记录训练命令的输出和退出状态。06:38～06:41 本机用 `8300-ramp/ramp_run.py` 和 `7800-ramp-direct/ramp_run.py` 采集 GPU 轨迹，分别通过 `scripts/mjlab.sh accept --task fudan_ppo_walk --recording <录制目录> --output <新报告目录> --video` 复算，并由 `scripts.agent.motion.check_window` 复核，两步退出码均为 0。8300 轮轨迹 SHA-256 为 `8ca0a3df0489333dce6c83b26aa1222140e67b8c961aa8d33f550b4ec690552d`，原速视频为 `8300-ramp/report/replay.mp4`。08:24～08:26 的导出与数值检查记录在 `export8300/`。

- **数值通过。** 两次独立导出的 ONNX 逐字节一致。ONNX 1.23.2 完整图检查通过。复用上次 256 组单车输入，按本次 PyTorch 输出重新生成参考值。ONNX Runtime 1.26.0 CPU 最大绝对误差 8.5831×10⁻⁶，参考执行器为 1.0967×10⁻⁵，均小于交付容差 10⁻⁴。参考执行器计算 ELU 时有临时溢出警告，所有节点返回值均有限。另用 20 组训练预检观测和 1 组坡道观测复查，最大误差 1.3114×10⁻⁶，未出现警告。详见[数值结果](../../exports/fudan_ppo_walk/20261230_walk_mixed_200mm_model8300_v3/export-check.json)。
- **运动未通过。** 本机 RTX 4060 Laptop 用 MuJoCo Warp GPU 分别测试两版 PyTorch 权重，各一次。老车 17.10 kg，直连 5 ms，30 cm、2.5 m/s、23°、高 200 mm、摩擦 0.8。两版均越过平台，机身触地 28 → 16 ms，峰值 3465 → 3651 N。8300 轮双轮承重与高度未达标。各自预热后的姿态、速度不同，30 cm 超出 7800 轮原训练范围。录制、报告和视频复核通过。复核文件为 `EVIDENCE/8300-ramp/check/checks.json`，SHA-256 为 `4cb1b4f0533bc85d06909c765327151b02495847bbaac052d8a37760a3580238`。
- **待确认。** 起立、完整任务、Jetson 引擎、板端数值与最坏时序、H7 负责人复核、真机行为均未完成。未下发控制、烧录或发布到车端。使用前先核对接口和 256 组向量。
- **回退。** 车端维持原版本。若离线联调需回退，按原配方成套恢复，旧 [Walk 7000](20261222-walk-rev10-push-model7000.md) 的 ONNX SHA-256 为 `2c176826d95b1be6a3f695a98592e3ae37b71039779f4ded791e600925e4a74a`。该包仅作历史参照，实际在用车端版本待负责人确认。
