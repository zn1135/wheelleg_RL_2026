# 11 月 15 日实机版本复盘

[打开 Word](20261115-轮腿机器人实机最佳版本问题总结.docx) · [全部报告](README.md)

报告中的“最佳版本”指当时选用的双延迟 3000 轮模型。先看[实机与仿真差异报告](../../artifacts/real2sim/model3000-pd200-logs-20261115-01/gap-analysis-final/REPORT.md)和[停车后轮速曲线](../../artifacts/real2sim/model3000-pd200-logs-20261115-01/gap-analysis-final/zero-command-tracking.png)。

| 要核对的内容 | 对应文件 |
| --- | --- |
| 真机记录 | [5 段原始二进制日志](../../exports/fudan_ppo_walk/20261114_model3000_pd200_delay10to20_v3/rl_logs/) · [25,387 帧解码与重建报告](../../artifacts/real2sim/model3000-pd200-logs-20261115-01/report.json) |
| 使用的模型 | [训练权重](../../artifacts/fudan_ppo_walk/models/20261114_model3000_pd200_p20d1_half_random_delay10to20.pt) · [导出模型](../../exports/fudan_ppo_walk/20261114_model3000_pd200_delay10to20_v3/policy3000PD200.onnx) · [输入输出说明](../../exports/fudan_ppo_walk/20261114_model3000_pd200_delay10to20_v3/interface.json) |
| 仿真基准 | [3000 轮 GPU 回放结果](../../artifacts/fudan_ppo_walk/20261114-pd200-delay-resume1000-3000-01/final-3000-01/RESULTS.md) · [电机轨迹](../../artifacts/fudan_ppo_walk/20261114-pd200-delay-resume1000-3000-01/final-3000-01/motor-pd200.npz) |
| 真机回放 | [实录姿态播放器说明](../../artifacts/real2sim/model3000-pd200-logs-20261115-01/README.md) · [回放画面](../../artifacts/real2sim/model3000-pd200-logs-20261115-01/player.jpg)。画面根据实测关节角重建，无法据此测量整机位移。 |
| 仿真视频 | [原地](file:///home/zn/Documents/Codex/2026-11-13/z-m/outputs/扩大延迟_3000轮效果/zero.mp4) · [前进停车](file:///home/zn/Documents/Codex/2026-11-13/z-m/outputs/扩大延迟_3000轮效果/stop_forward.mp4) · [后退停车](file:///home/zn/Documents/Codex/2026-11-13/z-m/outputs/扩大延迟_3000轮效果/stop_backward.mp4)。三段都在本机仓库外，路径和校验值见[视频清单](../../artifacts/fudan_ppo_walk/20261114-pd200-delay-resume1000-3000-01/final-3000-01/video-index.json)。 |

## 版本与依据

- 排查经过见[关节响应验证](../../artifacts/real2sim/h7-response-validation-20261104-01/README.md)、[关节拟合](../../artifacts/real2sim/h7-joint-response-fit-20261104-02/README.md)和[三模型控制与噪声对照](../../artifacts/real2sim/three-model-pd-noise-20261111-01/README.md)。
- 选用分支从[半幅随机化](../../artifacts/fudan_ppo_walk/20261114-pd200-half-random-height1-scratch3000-01/README.md)的 1000 轮继续训练，经过 [2000 轮评估](../../artifacts/fudan_ppo_walk/20261114-pd200-delay-resume1000-3000-01/interim-2000-01/RESULTS.md)到 [3000 轮结束记录](../../artifacts/fudan_ppo_walk/20261114-pd200-delay-resume1000-3000-01/COMPLETED.md)。
- 另行对照的版本有[机械轮 3000](../../artifacts/fudan_ppo_walk/20261113-mechanical-scratch3000-01/RESULTS.md)、[续训 3500](../../artifacts/fudan_ppo_walk/20261113-p20d1-resume3000-to3500-01/README.md)和[首轮 PD200](../../artifacts/fudan_ppo_walk/20261113-pd200-p20d1-delay10to20-scratch3000-01/README.md)。

## 对应脚本

[回放工具](../../scripts/agent/real2sim/view_usb_pd_logs.py)读取实录。[差异分析工具](../../scripts/agent/real2sim/usb_response.py)负责对照，历史复核可查看[当时的脚本副本](../../artifacts/real2sim/model3000-pd200-logs-20261115-01/gap-analysis-final/analysis-source.py)。[报告生成和排版检查](../../artifacts/real2sim/model3000-pd200-logs-20261115-01/summary-word-20261115/)单独保存。
