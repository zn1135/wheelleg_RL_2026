# 接口记录：复旦三任务共享底座 A0

| 项目 | 内容 |
|---|---|
| 日期／作者／复查 | 2026-12-05／本次训练侧修改／H7 负责人待核对 |
| 机构／任务 | `chuanliantui_new_1` CAD 闭链，`fudan_ppo_walk`、`fudan_ppo_step`、`fudan_ppo_jump`（含 real_handoff） |
| 旧接口 | [复旦 GPU 验证](20261102-fudan-gpu-validation.md)、[机械轮](20261112-fudan-mechanical-wheels.md)、[独立轮端响应](20261112-fudan-wheel-motor-response.md) |
| 新接口 | `fudan-fitted-g1-symmetric-v1` 轮端物理标识及同一复旦默认控制口径。演员模型接口标识保持原有定义 |
| 训练仓 | 当前 `26_wheelleg`，起点 `d7ba28f15a5fed13dd4e758552a38a6475bc0ac9`，未提交工作区 |
| 权威实现 | `fudan_ppo_walk_config.py` 及共用 `FudanEnv`、`wheel_physics.py`、`wheel_motor.py`、`wheel_fitted_g1_symmetric.json` |
| 证据来源 | [冻结方案](../../artifacts/real2sim/20261205-unified-base-freeze-01/shared-base-freeze.json)、[闭环质量和质心核对](../../artifacts/real2sim/20261205-closedloop-com-sysid-01/RESULTS.md) |

## 接口定义与变化

| 项目 | 旧定义 | 新默认 |
|---|---|---|
| 物理、PD 与策略周期 | Walk 2／2／10 ms，Step 和 Jump 1／5／10 ms | 三任务 1／5／10 ms |
| PD | Walk 髋 30/2，Step 和 Jump 20/1，轮 0.1/0 | 髋 20/1，轮 0.1/0，髋矩 ±40 N·m，轮请求 ±3.9 N·m |
| 动作与观测延迟 | Walk 6–14／2 ms，Step 10–20／10–20 ms，Jump 按变体开关和抽样 | 三任务动作 5–15 ms、观测 0–5 ms。统一缓冲取样，仍使用既有观测字段与 DR |
| 四髋和闭链 | 当前 CAD、质量、质心、闭链、限位和附加惯量 | 同一 XML，四髋附加惯量 0.03159 kg·m²/轴，关节黏性阻尼和干摩擦为 0 |
| 气弹簧 | 名义线性 | 预压 10 mm、1666.67 N/m、50 N·s/m、偏置 0 N，推力 0–150 N |
| 双轮 | `mechanical` 基础物理，部分 Jump real_handoff 另有轮端覆盖 | 两侧附加惯量 0.003980075 kg·m²、阻尼 0.001580271 N·m·s/rad、干摩擦 0.101290986 N·m，单位输出增益 |
| 轮端请求链 | 单位增益直通或旧版变体覆盖 | PD 限矩后因果插值 2.713 ms，再在 `τ × ω > 0` 时从 55.768 至 63.787 rad/s 线性降矩。制动保持单位增益 |
| 观测、动作和导出 | Actor 25、历史 125、六路动作，各任务指令缩放和奖励 | 保留原字段、顺序、单位、命令缩放、动作含义、历史、复位和 ONNX 布局 |

分数延迟写入的是限幅后的轮力矩请求。1 ms 下按当前步往前第 2、3 个样本插值，依据仿真此刻的轮速判断是否降矩。观测与动作各自的缓冲在其原控制位置处理。新版 real_handoff 保留髋端执行响应和跳跃专项逻辑，轮惯量与降矩只走共用轮端层。历史轮端变体可由相符的旧配置回放。

## 兼容性与同步

新训练默认使用该底座。GPU 回放按 checkpoint 中保存的物理版本识别新旧模型；Walk 旧模型沿用原 GPU 回放时序配置，Jump 旧 real_handoff 可复现自己的轮端覆盖。Step 初始化可从兼容观测、控制和时序的旧机械轮策略迁移网络，优化器重新建立，配方中仍记录本次实际物理与延迟。历史 Step/Jump 同配方恢复的校验依旧有效。已有权重未重新训练或导出。

| 仓库 | 同步范围 | 状态 |
|---|---|---|
| 训练仓 | 三任务共用默认参数、轮端执行链、GPU 核验与历史回放路径 | 当前工作区 |
| H7_RL | 另行核对板端时序、执行链、限幅和真机验证 | 此次未改，负责人核对待办 |

## 验证依据

新增[共享底座检查](../../scripts/agent/fudan_ppo_walk/check_shared_base.py)用真实 GPU 环境逐项对照时序及实测执行器写入。任务正式预检报告和核验摘要保存于[本次验证报告](../../artifacts/shared_validation/20261205-fudan-shared-base-01/RESULTS.md)。这些检查覆盖环境、执行器与无学习的训练预检。板端、真机以及新底座上的训练后行为留待独立验收。
