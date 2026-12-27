# 常用命令

从仓库根目录执行。维护⑥SuperMimic、⑦BC／BC初始化PPO、⑧SMP先验／SMP辅助PPO，以及新增的复旦PPO行走适配；模型采纳状态见[项目实验记录](docs/ai/project-log.md)。

| 操作 | 入口 |
|---|---|
| Colab 远程训练 | [连接网页已开的 GPU、核对卡型和排查断线](scripts/colab/README.md) |
| 辅助脚本、历史命令迁移 | [统一入口用法](scripts/agent/README.md) · [旧命令对照表](scripts/agent/COMMANDS.md) |
| SuperMimic训练／回放／导出 | `PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m ct_mjlab.supermimic`，见[SuperMimic说明](docs/mjlab-chuanliantui-supermimic.md) |
| BC训练 | `scripts/mjlab.sh train-bc`，见[BC说明](docs/mjlab-behavior-cloning.md) |
| SMP先验训练 | `scripts/mjlab.sh train-prior`，见[SMP说明](docs/mjlab-smp-prior.md) |
| BC初始化／SMP辅助PPO | `scripts/mjlab.sh train --task smp --smp-prior <prior>`；须明确训练预算，见[保留线命令](docs/commands/mjlab.md) |
| 仿真和验收 | `scripts/mjlab.sh accept --checkpoint <模型> --output <新目录>` 评分后打开同参数试用窗口。已有录制用 `scripts/mjlab.sh play --checkpoint <模型> --match-recording <录制目录>`。见[各任务示例](docs/commands/mjlab-playback.md) |
| 检查与行为验收 | [构建与验证](docs/ai/build-test.md)、[统一运动标准](docs/interfaces/chuanliantui-motion-acceptance-v1.md) |
| 示范采集／传统控制对照 | `scripts/mjlab.sh teacher`、`scripts/mjlab.sh collect`，见[教师说明](docs/mjlab-lqr-vmc-teacher.md) |
| 实采／标定 | [实采命令](docs/commands/real2sim.md) |
| RMUC2027赛场交互（中央装置已移除、安装孔已补平） | `scripts/rmuc2027.sh`；方向键行走、G 小陀螺、T 台阶、松 ↑ 停车、空格跳一次；浏览器用`--viewer viser --port 8790`，见[场地接入](docs/interfaces/20261115-rmuc2027-playground.md)；原生MuJoCo体验，不作正式验收 |
| 分区地形MuJoCo交互 | `scripts/rmuc2027.sh --terrain regions`；前后±3m/s、G原地10rad/s小陀螺、X停车；数字1平地/2～5坡/6崎岖，V全图；[交互说明](docs/interfaces/20261115-rmuc2027-playground.md#分区地形交互) |
| 独立跳跃任务 | 平地从零学跳跃，横条 GPU 验收。可视预检、训练与 TensorBoard、验收命令见[跳跃任务](docs/mjlab-fudan-ppo-jump.md) |
| 独立单级平台任务 | `scripts/mjlab.sh train --task fudan_ppo_step`；需20环境GPU预检、预算和新日志目录，完整训练/TensorBoard配对命令见[台阶任务](docs/mjlab-fudan-ppo-step.md) |
| 多高度台阶MuJoCo交互 | `scripts/rmuc2027.sh --terrain steps`；行走6838：方向键3m/s/2rad/s、G原地10rad/s；T切台阶3200：1m/s/0.5rad/s/机身0.35m，再T回行走；0平地、1～9切20～220mm平台；[按键与模型说明](docs/interfaces/20261115-rmuc2027-playground.md#独立多高度台阶场) |
| 精确复看和复算 | `scripts/mjlab.sh play --recording <录制目录>` 复看。用 `accept --task <任务> --recording <录制目录> --output <新目录>` 复算。[统一 GPU 标准](docs/interfaces/20261102-unified-gpu-acceptance.md) |
| Isaac历史环境 | [Isaac说明](docs/commands/isaac.md)，不混用mjlab Python |

旧task `chuanliantui`、`chuanliantui_stand`、`chuanliantui_stand_v2`、`chuanliantui_getup`、`chuanliantui_walk`不再注册。当前注册名为`smp`、`supermimic`、`fudan_ppo_walk`、`fudan_ppo_step`、`fudan_ppo_jump`；前两者分别承载⑦⑧及⑥，三项复旦PPO分别维护行走、单级平台与跳跃配方；SuperMimic使用自己的算法入口，不通过普通PPO训练。

每次训练命令同时给出对应TensorBoard命令；仅改初态或复位分布时先做20环境可视预检。未给预算不启动训练。源码清理与资产例外见[清理记录](docs/maintenance/20261101-retain-678-review.md)。

## 2027 轮腿机器人

原车 `2027_wheelleg_walk` 与 [04 固定云台 `2027_wheelleg_04_walk`](docs/mjlab-2027-wheelleg.md#04-固定云台独立行走任务) 分别预检。20 环境 GPU 预检、限额训练和 TensorBoard 命令见 [2027 训练说明](docs/mjlab-2027-wheelleg.md)。

## 复旦 PPO 行走适配

历史 987 例的 `--leg-load-profile` 默认 `legacy`，仅在显式选择 `fitted` 时复现旧双腿负载拟合。[历史范围](docs/interfaces/20261110-leg-load-rollback.md)。

复旦扩大随机化/六轴持续外载已用于新阶段：首次在10009数值失败后，保留全部幅度，只将同阈值倒地等待100→0拍（按失败重置），从10009接原预算剩991轮至11000。2ms积分/PD、10ms策略及NaN停机保持。[当前运行/TensorBoard](artifacts/fudan_ppo_walk/20261110-wide-wrench-resume10009-to11000-02/README.md)、[终止规则](docs/interfaces/20261110-fudan-fallen-episode-termination.md)。

窗口与验收默认采用同一份老车实车辨识参数和模型指令范围。复看已有记录用 `play --recording`。[旧 8000 轮停车补偿](docs/interfaces/20261103-fudan-selected-pitch2.md)仅供指定历史复现。

需要复算历史 Walk 987 例时，使用 `PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_walk.evaluate --legacy --checkpoint <model.pt> --output <新GPU目录> --deadline <截止Unix秒>`。可追加 `--diagnostic` 做原诊断。见[旧 GPU 验证约定](docs/interfaces/20261102-fudan-gpu-validation.md)。

任务 `fudan_ppo_walk`训练统一使用 `scripts/mjlab.sh train --task fudan_ppo_walk`（仍须明确预算、预检和新log-dir）；旧`fudan-ppo-walk train`只兼容转入同一注册链路，导出仍用`fudan-ppo-walk export`；20环境可视预检、期限参数、GPU987样本矩阵与TensorBoard命令见[冻结规格](docs/mjlab-fudan-ppo-walk.md)。普通SMP训练入口及五个旧任务禁用规则保持。

复旦初始化修正版本为reset/history v2；新20环境可视预检尚未执行，旧trial01预检不能放行。命令和新预算建议见[修正交付](artifacts/fudan_ppo_walk/fudan-reset-v2-20261101/README.md)。
