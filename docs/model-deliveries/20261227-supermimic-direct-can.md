# 2026-12-27 老车 SuperMimic 直连续训交付

训练侧 Codex 交给用户做 G4 仿真复核。任务 `supermimic_walk6000`，老车 `chuanliantui_new_1`。独立复查、板端适配及用户试用均待确认。此轮只修改训练仓，未提交、推送或创建 PR。

## 代码和数据

| 项目 | 记录 |
|---|---|
| 接口 | [walk6000-supermimic-course-direct-v2](../interfaces/20261227-supermimic-direct-can.md)，单个全地形策略，PyTorch float32，输入 25 维和策略内部历史状态，输出 6 动作 |
| 训练仓 | [wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026) 的 26_wheelleg，HEAD 为 c9cb50b04b075827454ffdf594a0dee98489992e，含已有变更和未跟踪源码。按[实跑文件快照](../../artifacts/supermimic/20261227-jetson-course-01/verified-source/)复核 |
| 部署仓 | 本次不改部署，H7 与 Jetson 分支、SHA、部署时序和保护待负责人独立核对 |
| 输入包 | [172 项输入指纹](../../artifacts/supermimic/20261227-jetson-course-01/verified-source/source.sha256)，SHA-256 `14de2258ef06ba6e9661ce30b3fc57ab6e2213bd1ac2e1f637ec6bd159d3069e`，包含配置、奖励、机器人资源、旧存档和本轮训练代码 |
| 物理 | [旧车 MJCF](../../resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml) `ed817cf8b0d41bc3625021c97deef33549f0c8aef7ec4e98a49d6d6a9ac2bb11`。[原辨识配置](../../mjlab_training/configs/chuanliantui_sysid.json) `ec4976fd899758ab46f64741cafde2b7a04cde388eebd475c102bf0148501fd5`。直连时序运行时覆盖见[代码](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/direct_can.py) |
| 续训起点 | [第 2500 步](../../logs/mjlab/supermimic_walk6000/20261226_g4_allterrain_01/course_2500.pt) `8e80ed11912d08da06a4ed108f4a645e24b4c8e4abbcc390c58d61d76c8409f1`。恢复策略、世界模型、价值网络及其三组 Adam，重建仿真和回放，改变当前动作的可见通道，保留低位制动反馈。只训练原有修正层、世界模型与价值网络 |
| 计算环境 | Colab G4 NVIDIA RTX PRO 6000 Blackwell Server Edition。Python 3.12.3，PyTorch 2.14.0+cu130，CUDA 13.0，MuJoCo / MuJoCo Warp 3.11.0，mjlab 1.6.0。未运行 Isaac |
| 实际参数 | [启动单元](../../artifacts/supermimic/20261227-jetson-course-01/g4/train.cell)，种子 71，4096 环境、批量 1024，64 个采集步、650 个预测预热步，6 拍预测训练和 16 拍策略展开。上限 6000 次策略更新或 7200 秒，先到即停 |
| 实际开销 | 策略和价值各由 2500 至 8500，世界模型由 7600 至 22200，新增 27,500,544 条仿真转移。程序计时 564.83 秒，启动到退出 571.06 秒，退出码 0 |
| 日志 | [20261227_g4_jetson_course_01](../../logs/mjlab/supermimic_walk6000/20261227_g4_jetson_course_01/) 含原始训练事件和完整存档。[各文件校验值](../../artifacts/supermimic/20261227-jetson-course-01/g4/output.sha256) · [G4 复核回执](../../artifacts/supermimic/20261227-jetson-course-01/on-g4/audit.json) |

## 主要文件

| 模型 | 用途 | SHA-256 |
|---|---|---|
| [4500 步推理版](../../artifacts/supermimic/20261227-jetson-course-01/on-g4/policy/direct_4500.pt) | 按预设三档低速、技能覆盖和 13 组等权指标入选 | `decae5fa6c9539aa31a6523dcefdb011fd253869f0e1e08a448876314452569e` |
| [8500 步推理版](../../artifacts/supermimic/20261227-jetson-course-01/on-g4/policy/direct_8500.pt) | 预算终点对照 | `70c410f0c9661ae2552246c87aa4a73b1260bc495977b0bf2c82e47bb25bd7b8` |
| [8500 步完整存档](../../logs/mjlab/supermimic_walk6000/20261227_g4_jetson_course_01/course_8500.pt) | 保留网络和全部 Adam 状态 | `d2f33cfb8f7351e3672ec822c55dbbf698f00c25a23cccad4792efac3aa9a19b` |

详细结果、原始轨迹和已知问题见[本轮实验](../../artifacts/supermimic/20261227-jetson-course-01/README.md)。没有生成 ONNX 或 TensorRT，未做运行时数值对齐、起立和真机测试。旧版 PT 与原物理配置保留，可按[原版记录](20261227-supermimic-course.md)复现。
