# 2027 轮腿机器人训练移植

[固定窗口验收](commands/mjlab-playback.md)按模型读取原 2027 或 04 组合的控制时序、气弹簧和左髋阻力。两者默认 24 cm、2 m/s，禁止互换权重。下文随机矩阵只按需运行。

资源位于 `resources/robots/2027_wheelleg/`，环境位于 `mjlab_training/src/ct_mjlab/envs/2027_wheelleg/`。本次先接入复旦 PPO 行走任务 `2027_wheelleg_walk`，算法和网络复用公共 `rsl_rl/`，机器人、复位几何、物理控制与检查点身份独立维护。

旧机器人的五个注册任务集中在 `envs/chuanliantui/tasks.py`，相关行走、台阶、跳跃和保留的共用环境实际代码位于 `envs/chuanliantui/` 内。旧导入由 `envs/_legacy_imports.py` 映射到新位置，原任务名称继续使用。

## 04 固定云台独立行走任务

`2027_wheelleg_04_walk` 使用 [04 组合模型](../resources/robots/2027_wheelleg_04/README.md)。原 `2027_wheelleg_walk` 保留原机器人。两者共用 [WheellegCfg 和 WheellegCfgPPO](../mjlab_training/src/ct_mjlab/envs/2027_wheelleg/config.py)，改这两处会同时影响两个任务。任务名、实验名、预检、模型校验和权重分开。只复用原 2027 训练配置，不能把原任务权重当成 04 续训起点。

04 含两根气弹簧的 XML 总质量为 19.761354 kg，云台固定在导出零位。车身和云台质量与惯量暂用 04 导出值，待核实。训练快照同时包含 04 资产、原 2027 复位几何与实测弹簧表、共用奖励 YAML。下文旧 CAD 质量与历史实验均指原 2027。

在仓库根目录预检。指定新的输出目录，默认做 20 环境 GPU 零动作检查，无学习更新。加 `--viewer viser --steps 2000 --port 8097` 可观察复位过程。

```bash
PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.wheelleg_2027.check \
  --task 2027_wheelleg_04_walk --output artifacts/2027_wheelleg/04-walk-precheck-01
```

训练时只使用本任务、同一配置和资产版本的预检报告。以下示例需预先设置正整数环境变量 `ITERATIONS` 作为轮数预算。每次使用新的日志目录，TensorBoard 指向同一目录。

```bash
scripts/mjlab.sh train --task 2027_wheelleg_04_walk --device cuda:0 --num-envs 512 \
  --iterations "${ITERATIONS:?请先设置训练轮数}" \
  --precheck artifacts/2027_wheelleg/04-walk-precheck-01/report.json \
  --log-dir logs/mjlab/2027_wheelleg_04_walk/first

mjlab_training/.venv/bin/python -m tensorboard.main --logdir logs/mjlab/2027_wheelleg_04_walk/first --port 6006
```

低随机化对照需要在预检和训练命令中同时加 `--low-randomization`。从低随机化权重恢复默认配置时，用默认预检和 `--resume`、`--restore-randomization`。训练后可用本任务检查点回放。

```bash
scripts/mjlab.sh play --task 2027_wheelleg_04_walk --device cuda:0 --num-envs 1 --viewer viser --viser-port 8097 \
  --checkpoint logs/mjlab/2027_wheelleg_04_walk/first/model_final.pt
```

## 模型与质量核查

| 项目 | 当前值或结论 |
|---|---|
| 原 CAD 总质量 | 14.606061706 kg |
| 当前 URDF 总质量 | 13.262079113 kg，车身使用用户确认的新CAD数据，左右腿质量/镜像惯量以右侧统一 |
| 当前车身质量 | 9.407 kg，来自用户确认的2027新CAD截图 |
| 当前左、右侧连杆组件 | 1.926020798 / 1.926020798 kg，按用户要求以右侧质量和镜像惯量统一，重心使用各自 CAD 安装坐标 |
| 新增气弹簧筒、杆质量 | 每侧 0.0305218 + 0.0923989 kg，沿用参考模型，待称重 |
| 训练模型总质量 | 13.507920513 kg |
| CAD 惯量矩阵 | 24 个连杆均满足正质量、正定和主惯量三角不等式 |
| 车身惯量来源 | 按新CAD截图中重心处数据换算，Ixx/Iyy/Izz为0.116086939/0.138426327/0.211918467 kg·m²；等效回转半径111～150 mm，已核单位与正张量符号 |
| 实机总质量 | 待整机称重核对 |
| 气弹簧 | 每根标称 400 N；当前使用20261126实测左右独立腿长—等效助力查表，先扣除模型腿轮重力，再换算内部滑杆推力；纯弹簧曲线、阻尼与伸腿滞回待测 |

质量报告位于 `artifacts/2027_wheelleg/20261126-cad-base-mass-verified/mass_audit.json`。上述物理可行性检查只能排除明显无效矩阵，本次车身参数已与用户确认的CAD截图同步；截图显示精度之外的数值和实物总质量仍待原始精度数据/称重核对。

## 2027 模型接口

- 四个髋轴按用户确认设为连续转动。后支链六个被动关节随闭链自由转动。
- 两侧膝范围为左 `[0.033, 0.96]`、右 `[-0.96, -0.033]` rad。近零端按 001 止挡网格避开相交，另一端沿用 001 CAD 范围。
- MuJoCo 使用自由机身、四条腿部闭环和两条气弹簧闭环。训练资产包含六个直接关节力矩电机和两个内部气弹簧执行器。
- 动作顺序为 `lf0, lf00, lfwheel, rf0, rf00, rfwheel`。腿、轮限矩分别 40 / 3.9 N·m，轮子减速比记录为 15.7，动作按轮轴端力矩处理。
- 当前轮端使用单位力矩增益和 001 的 CAD 刚体惯量。减速后的转子附加惯量、传动摩擦与损耗待标定。
- 当前策略输入 25 维、五帧历史 125 维、环境 Critic 141 维，网络 Critic 再拼 3 维估速。初始机身高度由 001 几何计算，约 0.262 m。
- 当前先用 0.5 m/s 初始速度课程、0.24～0.28 m 高度命令。参数集中在 `envs/2027_wheelleg/config.py`。
- XML 内保留机体系 IMU 的角速度、加速度、四元数传感器。实际硬件安装方向待部署核对。

新任务使用独立检查点身份，原 chuanliantui 权重的直接恢复会被拒绝。H7 接口与负责人核对状态为待确认。

## 检查与训练命令

在仓库根目录执行。20 环境可视预检展示真实 GPU 状态，检查完成会关闭服务。可增加 `--steps 2000` 延长观察时间，零动作检查不执行学习更新。

```bash
PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python   -m scripts.agent.wheelleg_2027.check   --viewer viser --steps 2000 --port 8097   --output artifacts/2027_wheelleg/visible-precheck-01
```

浏览器打开 `http://127.0.0.1:8097`，核对 20 个环境能正确复位、闭链相连、气弹簧随腿运动。报告中 `passed=true` 表示有限物理与接口检查通过，训练后的行走能力仍须独立验收。

训练前先将 `<轮数预算>` 替换为本次确定的正整数，并使用新的日志子目录。以下命令同时给出对应 TensorBoard 入口。

```bash
scripts/mjlab.sh train --task 2027_wheelleg_walk   --device cuda:0 --num-envs 512 --iterations <轮数预算>   --precheck artifacts/2027_wheelleg/visible-precheck-01/report.json   --log-dir logs/mjlab/2027_wheelleg_walk/20261126_first

mjlab_training/.venv/bin/python -m tensorboard.main   --logdir logs/mjlab/2027_wheelleg_walk/20261126_first --port 6006
```

训练后可以用 GPU 浏览器回放。将检查点路径替换为实际生成的文件。

```bash
scripts/mjlab.sh play --task 2027_wheelleg_walk --device cuda:0   --num-envs 1 --viewer viser --viser-port 8097   --checkpoint logs/mjlab/2027_wheelleg_walk/20261126_first/model_final.pt
```

## 本次验证范围

已执行质量检查、53 个迁移文件的函数体 AST 等价检查、旧导入身份检查、旧 8000 轮行走权重加载、原行走正式静态检查，以及新任务 20 环境 GPU 零学习检查。新任务检查覆盖注册入口、闭链复位、有限动力学、400 N 执行通道、网络形状、初始检查点网络参数往返与未训练检查点恢复拒绝。

正式 train CLI 已完成环境创建、运行器和新机器人资源快照检查，PPO 学习调用在检查中被拦截，更新数为0。play CLI 也已创建 GPU 浏览器回放服务并进入回放循环，使用随机检查网络作12秒受限检查。

本次未启动 PPO 学习。旧任务的全部行为回归、新机器人训练后的运动验收和真机验证待执行。

## 实测气弹簧等效助力查表

[分析脚本及统计结果](../data/README.md)按采集日期归档。

用户选择按实机数据查表。参数文件为 `resources/robots/2027_wheelleg/mjlab/gas_spring_lookup.json`，计算与逐物理步施力位于 `envs/2027_wheelleg/gas_spring.py` 和 `PhysicalAction2027.apply_actions`。

交接包给出的实机上/下杆长为0.21/0.25m，角度、反馈力矩直接使用已解码值。每侧20个实际腿长节点，范围约0.14～0.33m，节点间线性插值，超出范围保持最近端点值。输入为髋轴到轮轴的平面距离。左右数据各自保存。

悬挂试验测得整腿保持负载。表中等效伸腿助力采用 `F_assist = dU/dL - F_hold`，其中 `dU/dL` 是当前CAD在该实测摆角、机身水平时的重力保持力，避免重力重复施加。24cm处左右约228.7/237.7N。运行时按虚功关系 `F_slide*ds = F_assist*dL` 换算到模型已有滑动执行器，每2ms更新。

内部滑杆执行器上限设为2000N，用于容纳机构换算后的通道数值。400N继续记录为厂家标称值。整个合法膝范围静态扫描的内部推力约764～1374N，20环境GPU检查约762～1032N。表及物理身份一起保存，训练资源快照包含JSON，旧400N检查点和预检按原物理身份保留。

本表来自收腿进入目标后的静态保持，含未分离的摩擦和电机反馈估计偏差。重力扣除依赖CAD质量/重心及水平机身假设，实际姿态变化、伸腿方向与速度阻尼仍待独立验证。H7负责人核对待确认。

已完成表节点/中点/边界插值、重力记账、与MuJoCo几何数值导数的虚功对照，以及正式入口20环境1000物理步GPU检查、网络参数保存/恢复，0学习更新。证据位于 `artifacts/2027_wheelleg/20261126-spring-lookup/`。

```bash
PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python \
  -m scripts.agent wheelleg_2027 check_spring_lookup \
  --output artifacts/2027_wheelleg/<新目录>/static-check

PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python \
  -m scripts.agent.wheelleg_2027.check --steps 200 \
  --output artifacts/2027_wheelleg/<新目录>/gpu-precheck
```

新训练的 `--precheck` 使用该物理版本新生成的报告。起始姿态与行走配方沿当前任务定义，训练轮数预算仍由当次用户指定。

### 左髋收伸阻力（2026-11-28）

当前训练按用户选择使用原滑杆表＋左腿收伸阻力。参数位于 `resources/robots/2027_wheelleg/mjlab/left_hip_resistance.json`，按腿长和收伸方向查表并转换到左前、左后髋的 CAD 广义力。两个滑杆保留原助力表，右腿沿用原阻力。靠近零腿长速度时保留该环境上次方向，复位时重置。网络、动作和控制时序沿原接口，checkpoint 单独记录阻力参数 SHA。

[20 环境 GPU 入口预检](../artifacts/2027_wheelleg/20261128-left-resistance-gpu-precheck-02/report.json)覆盖 1000 个物理子步、双侧滑杆施力、左髋耗散和 checkpoint 权重往返，0 学习更新。[11 月 27 日另批有弹簧实机日志复验](../artifacts/2027_wheelleg/20261128-left-resistance-heldout-02/findings.md)显示摆角改善、请求力矩未改善。伸腿后保持的腿长及力矩仍有差距，待分方向建立助力表并做整机运动验收。

### 双腿伸腿助力分表（2026-11-28）

左、右伸腿分别读取 `left_extension_assist.json` 与 `right_extension_assist.json`。左右按各自实际腿长速度换向，±0.1 mm/s 内保留该侧上次方向，复位回到原表。收腿沿用原助力表，左髋阻力保持已标定值。右腿助力使用右腿反馈矩单独拟合，原右髋阻力沿用。左右伸腿表 SHA 都写入 checkpoint 物理身份。

[双腿 GPU 查表预检和平地 1000 轮试训命令](../artifacts/2027_wheelleg/20261128-flat-bilateral-extension-1000/run.md)使用新的预检与日志目录。历史原表试验按其当时的物理身份保存。

### 低随机化对照试训（2026-11-28）

2027 任务的预检和训练均提供显式 `--low-randomization`。该试验把体重和重心扰动、髋 PD 和出力倍率、标称偏置、回弹、复位速度及观测噪声的随机幅度缩至原来的 20%。动作延迟固定 10 ms，轮地摩擦 0.8 和传感器延迟 2 ms 沿用。其余默认配方以及原助力表保留，不能用旧随机化的预检批准这一配方。检查点记录训练时的随机化设置。

[低随机化预检、训练和 TensorBoard 命令](../artifacts/2027_wheelleg/20261128-flat-low-randomization-1000/run.md)。

### 保存的悬挂保持组合参数

验证集的数据划分、逐步命令、结果判读和新增实机记录方法见[负载、摩擦和阻尼验证集怎么做](2027-wheelleg-holding-validation.md)。

用户确认保存的回放参数位于 `resources/robots/2027_wheelleg/mjlab/calibrated_holding_profile.json`。文件同时包含左右各201点的平滑CAD髋轴等效被动负载、四髋摩擦 `[1,1,0.25,0.25]` N·m、阻尼 `[2,2,2,2]` N·m·s/rad，以及静摩擦约束响应。关节顺序为 `lf0,lf00,rf0,rf00`，数据来源和对应负载标定文件均记录SHA256。

该负载通过四髋 `qfrc_applied` 施加，保留MuJoCo重力，原滑杆气弹簧控制置0。整组参数对应固定水平机身的悬挂保持诊断，包含未分离的静态摩擦和反馈偏差。此文件为独立回放方案。训练使用原径向助力表与左髋收伸阻力资源。

额外验证集固定使用原20次试验的3.60～5.40秒，错开平滑负载表及阻力参数的拟合时间；它是同批试验的时间留出检查，不是新实机记录。按完整窗口逐帧核对模型膝限位，14/32/33cm冲突单列。其余17组腿长RMSE左0.154/右0.203mm、摆角0.516/0.645°、双髋矩1.040/1.439Nm；以仿真前固定的0.5mm/0.5°/每髋3Nm作诊断参考，腿长和矩17/17满足，摆角4/17满足，不能写成整体通过。验证期间没有重调参数。验证清单与指标位于 `artifacts/2027_wheelleg/20261127-holding-profile-validation/`。

```bash
# 新输出目录，生成冻结验证输入和数据清单。
PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python \
  -m scripts.agent.wheelleg_2027.validate_holding_profile prepare --output <新目录>

# 同时加载保存的负载表、摩擦、阻尼与摩擦约束响应，GPU自由闭环复验。
PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python \
  -m scripts.agent.wheelleg_2027.friction_hold simulate \
  --previous <新目录>/inputs \
  --profile resources/robots/2027_wheelleg/mjlab/calibrated_holding_profile.json \
  --friction-constraint firm --run-name replay --output <新目录>

PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python \
  -m scripts.agent.wheelleg_2027.validate_holding_profile report --output <新目录>
```


## 最新CAD车身同步记录

用户确认质量属性截图对应2027_wheelleg的最新完整车身。此次车身质量9.407 kg、重心[15.656,8.462,10.609] mm、重心处惯量采用kg·mm²乘10⁻⁶换成kg·m²。SolidWorks正张量交叉项取相反数写入URDF惯量矩阵；主惯量与截图Px/Py/Pz吻合。MJCF用主惯量及主轴四元数表达同一矩阵。

起始髋角重新按此车身重心计算，左前/左后/右前/右后约[-0.487548558,0.427590504,0.487548557,-0.427590505] rad，根高约0.261954 m。新20环境1000物理步的GPU预检及初始网络参数保存/恢复通过，0优化器更新。验证报告与截图位于artifacts/2027_wheelleg/20261126-cad-base-mass-verified/。

此前旧资产摘要对应的预检和检查点已属于旧物理版本，新训练使用当前资产重新预检产生的报告。
