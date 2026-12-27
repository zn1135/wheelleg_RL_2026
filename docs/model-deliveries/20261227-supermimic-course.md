# 老车 SuperMimic 全地形仿真模型

2026-12-27，训练侧记录。交付给用户在本机 GPU 复核，范围是 `chuanliantui_new_1`。仿真研究版，完整验收未通过。未改已有部署模型、机身几何、轮电机参数、H7、Jetson 或其他车辆。没有提交、推送或创建 PR。真机、起立、板端控制接口和独立复查待确认。

## 来源与版本

| 项目 | 证据 |
|---|---|
| 仓库 | [zn1135/wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026)，当前分支 `26_wheelleg`，工作区基线 `c9cb50b04b075827454ffdf594a0dee98489992e`，含未提交及未跟踪输入 |
| 对照 | [用户提供的 B 站视频](https://www.bilibili.com/video/BV178UizuEyc/)及 [RadiantForever 公开版](https://github.com/RadiantForever/supermimic_wheelbipe/tree/0bf3456299a9f754289da58dce6c97c46afd3f03)。公开版 README 链接的是早期视频。新视频的训练配方依据作者简介，未取得其新版权重或未公开源码 |
| 旧模型 | [上轮低速推理网络](../../artifacts/supermimic/20261226-walk6000-fix03/limited/limited.pt) SHA-256 为 `09a21ed6a0775af73016dd4abfb0cc9d4642da190c814c280ccc3b8cfb85d3c5`。本轮只继承平衡特征，不加载上次的优化器或价值网络 |
| 实跑训练输入 | [165 个输入文件](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/verified-source/source.sha256)，清单 `95beaf36631a464d5265f250ac622b34bcd7914f2ba592061f7d68cc7f7b4392`。[冻结训练包](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/g4/check03/input.tar.gz)包含版次对应的源文件、资产和初始 PT。共享目录中的后续修改未写回 |
| 实际物理 | [原车 XML](../../resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml) `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`。辨识 JSON `ec4976fd899758ab46f64741cafde2b7a04cde388eebd475c102bf0148501fd5`。[控制链与实测配置](../interfaces/20261227-supermimic-course.md) |
| 训练程序 | [G4 脚本](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/g4/train.sh) `7b6b4acf04382ffe34d9260b25d2c782986bff1588be566c1c01347a8005d1b0`，[日志](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/g4/train.log)。单张 RTX PRO 6000 Blackwell，4096 环境，seed 71，批量 1024，预采 64 拍，预热 650 轮，预测 16 拍，真实控制 100 Hz。无教师策略和 PPO 更新 |
| 预算 | 按本轮授权累计 15950 次策略更新或 14400 秒。北京时间 2026-12-26 23:55:32 至次日 00:32:20，程序内约 2201.44 秒，启动到退出 2207.64 秒，退出码 0。策略、价值网络各 15950 次更新，世界模型 34500 次，68255744 条真实转移。[计数、权重和日志审计](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/audit.json) |
| 训练产物 | [36 份 PT 与事件文件](../../logs/mjlab/supermimic_walk6000/20261226_g4_allterrain_01/) · [逐项 SHA-256](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/g4/output.sha256)，清单 `7bd34db1eaeebce62067c77e9d323b1e5a0a2581f1aae0e03b6fdd806a293ebf` |
| 推理复测 | [推理清单](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/replay-source/all.sha256) `981b4340b811e316ac8f74b834bc153f2cf3d21aa50f3331814314fc41e01533`。同一策略在冻结后另外启用有界低位制动反馈。所有演示镜头都使用下面同一个推理文件 |

## 文件

| 文件 | 用途 | SHA-256 |
|---|---|---|
| [allterrain_2500.pt](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/policy/allterrain_2500.pt) | 推荐的仿真试用文件，包含控制版本，不能续训 | `cc49c42d6b639fa66520705db1af0f2c5253c89bf38b3a816782870110dc84fa` |
| [course_2500.pt](../../logs/mjlab/supermimic_walk6000/20261226_g4_allterrain_01/course_2500.pt) | 单个原始训练存档，演示版所有网络张量与其相同 | `8e80ed11912d08da06a4ed108f4a645e24b4c8e4abbcc390c58d61d76c8409f1` |
| [final.pt](../../logs/mjlab/supermimic_walk6000/20261226_g4_allterrain_01/final.pt) | 第 15950 步，包含三个网络和优化器 | `9db036bf5a46f1902d062508b06b75b1e4137ee7d3a4bf35d37947969a2efc3d` |

## 行为与限制

- [预检](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/g4/check03/pre.json)通过，优化器更新为零。完成动作时序、终止后屏蔽、地形构建及梯度复核。训练只更新 16518 项增量层参数及世界模型和价值网络，76166 项基础平衡网络参数保持冻结。高层参考和蹬伸时序由控制代码提供。
- [三档正式低速验收与多地形结果](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/weight-table.md)分别报告。低速 384/384，原成功编号无丢失。推理文件 1393 例挑战通过 703 例，相比对应第 2500 步原档丢失 40 个达标编号，新增 31 个，按配对规则判退化。选模优先保留原地与行进跳、变腿自旋、高台和坡面等多项能力，低位反馈用于减少停车漂移。没有把某一项最好的权重拼接成演示。
- [同次连续驾驶录像](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/window/report/replay.mp4)和[检查结果](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/window/checked/checks.json)已经核对，26 cm 高度、2.5 m/s 的短时间急停、换向和转速跟踪未达到统一门槛。实时窗口已显示并进入手动试用，13.82 秒仿真后正常关闭，用户结论待确认。用户试用和最终放行独立于文件校验。
- [原速演示](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/film/course.mp4) · [全时段同步回放](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/full/twelve.mp4) · [未通过片段](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/failures/course.mp4) · [试驾与复现](../../artifacts/supermimic/20261226-wheelbipe-allterrain-01/reproduce.md)。还没有实现 4 cm 直角楼梯、0.40 m 持续站高和 8 rad/s 下的 1.4 m/s 净平移。未授权追加训练。如需回看上轮版本，保留[高度与起步交付记录](20261226-supermimic-walk6000-height-start.md)。
