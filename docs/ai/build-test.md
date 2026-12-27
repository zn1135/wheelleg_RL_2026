# 构建与验证

[仿真和验收](../commands/mjlab-playback.md)统一通过 `scripts/mjlab.sh`。用 `play --checkpoint` 加 `--output` 边看边评分，或用 `accept --checkpoint` 先评分。验收必须打开同参数的实时窗口让用户试用。已有记录用 `play --checkpoint <模型> --match-recording <目录>` 重开试用。原轨迹复看和复算分别用 `play --recording` 和 `accept --recording`，用户试用另行确认。起立单列，完整任务仍按[统一 GPU 标准](../interfaces/20261102-unified-gpu-acceptance.md)。

接口检查用 `PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.check_playback --smp-prior <配套先验> --output <新目录>`，只验证 BC、SMP、旧版 SuperMimic、Up 的构造、复位、指令和前向，不产生学习更新或行为通过结论。

已有窗口记录按[复核步骤](../commands/mjlab-playback.md#交付前复核)执行 `scripts.agent.motion.check_window`。检查读取录制的机器人质量、物理步长、延迟、指令和轨迹，并复算评分。若有配套报告和视频，核对模型、初态、逐样本结果、轨迹校验值、视频帧数与时长。历史版本的源码一致性仍由原检查单独验证。

6838的11Hz机身力矩短扰：`PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_walk.probe_roll_burst_6838 prepare/worker/report/render/verify --output <目录>`分步调用；prepare默认.25/.5/1N·m，可显式`--amplitudes 2 5 10`，后续读取plan。只有worker做GPU物理，逐1ms体轴力矩/积分后端口核验，撤后3秒真gyro/姿态/轮载/零速判据独立于共同尾窗评分；不训练、不访问硬件，不把外扰恢复当实机自激复现。原采集器物理回调默认None、零外载守卫保持。[结果与边界](../../artifacts/fudan_ppo_walk/20261125-roll-burst6838-02/README.md)。

实机落地/力矩余量分析使用 `PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_jump.analyze_real_landing_power --archive <完整阶段ZIP> --alignment <视频对齐result.json> --poses <已验证displayed-poses.npz> --output <新目录>`，核控制/反馈请求配对、恒矩部分窗口能量、轮底相对高差与落地支撑时序。高度换算仅使用视频较早离地边界前的同路径余量，质量为模型示例，上报扭矩未经独立标定；0动力学积分/0学习。[结果](../../artifacts/fudan_ppo_jump/20261125-real-landing-height-01/README.md)。

实拍与腿长对齐使用 `PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_jump align_video_tuck --video <已确认对应的两跳视频> --archive <完整阶段ZIP> --height-estimate <已有height.npz> --output <新目录>`，本入口采用当前这两跳的人工帧标记，按各跳独立偏移对齐。核最高点/着地压缩、收腿最短点在偏移±2帧时仍处视频明确腾空窗口，报告离地附近全幅与首次清楚离地后的剩余收腿量，0积分/0学习，导出实拍＋曲线视频并完整解码。[本次证据](../../artifacts/fudan_ppo_jump/20261125-video-log-tuck-01/README.md)。

6838慢升GPU对照：`PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_walk.compare_slow_height_6838 prepare/worker/report/render/verify --output <目录>`分步调用；仅worker积分，原/.5/1秒及重复/无降高控制×3初态，最高指令.30m。核实际Actor/五帧高度、77类初态、PD/摩擦、权重、尾窗统一评分和1倍速视频；原快升未复现强11Hz时不称候选治好实机。旧gyro采集器新增默认None的命令回调，默认路径不变。[本轮名义GPU结果](../../artifacts/fudan_ppo_walk/20261125-slow-height6838-01/README.md)。

6838原高腿长起振只读追踪：`PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.real2sim.trace_high_length_onset_6838 --output <新目录>`逐源核BIN/CSV、按H7时钟配对5会话及过去200ms增长统计，GPU重算冻结原6838；随后同入口加`--review`只读保存结果，核低/高位及目标/实际量的区别。两步均0物理/学习/硬件操作，不是新的闭环或行为验收；日志相位不当纯传输延迟。[本轮结果与复核口径](../../artifacts/real2sim/20261125-high-length-onset6838-04/README.md)。

IMU日志回放可在`render_real_log --archive <ZIP> --height-estimate <height.npz> --output <新目录>`后增加`--ground`，按触发前较低轮底对齐固定0.4m网格地面，仅作渲染。积分穿地保留并淡化地面提示，逐帧核对仅增加固定Z偏移及参考轮底为0；不以视觉地面增加碰撞或改写高度估算。[带地面回放与实拍边界](../../artifacts/fudan_ppo_jump/20261125-ground-replay-01/README.md)。

IMU高度估算使用 `PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_jump estimate_imu_height --archive <完整阶段ZIP> --output <新目录>`，沿现有H7大机投影去重力，按明确的起始零偏/零速度假设作双积分，输出初始化敏感性和原始漂移。`render_real_log --archive <同ZIP> --height-estimate <估算目录/height.npz> --output <新目录>`按输入SHA核对后添加估算竖直位移和参考线。静止/自由落体/恒加速数学检查及视频全帧解码通过；估算为IMU测点相对位移，安装偏移、末端漂移及真实轮底高度需外部参考验证。[结果与回放](../../artifacts/fudan_ppo_jump/20261125-imu-height-replay-01/README.md)。

完整阶段CSV压缩包回放使用 `PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_jump.render_real_log --archive <完整阶段试次ZIP> --output <新目录>`，识别编号式模型输入/H7反馈/H7控制字段，保留完整H7采样窗口，核四元数与欧拉角顺序、控制角映射和闭链腿长。反馈冻结支持四电机分别标注，机身位置固定；普通旧目录仍用`--recording`。本次修正旧pitch/roll导出标签的轴互换，横滚统一从四元数求值。[完整阶段视频与范围](../../artifacts/fudan_ppo_jump/20261125-full-trials-replay-02/README.md)。

实机Jump姿态回放使用 `PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_jump.render_real_log --recording <已解码080044目录> --output <新目录>`，读取三次实测姿态与关节角，复用现有闭链镜像求解器，核PD模型角及日志腿长对应，生成双视角正常/四分之一速度视频并全帧解码。机身平移缺测，显示位置固定；反馈冻结、推理记录缺口和模型限位外姿态均提示。只做运动学/渲染，0物理积分/0学习。[回放与验证](../../artifacts/fudan_ppo_jump/20261124-real-bin080044-01/replay-02/README.md)。

原始Jetson Jump BIN及对应CSV核对使用 `PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_jump.decode_real_jump_bin --binary <BIN> --model-csv <模型CSV> --pd-csv <PD_CSV> --sums <SHA256SUMS> --output <新目录>`，复用H7导出器的PD/姿态字段定义并核CRC，将CSV与BIN逐字段比对，再复用逐次Jump分析。附加时序分析使用 `scripts.agent fudan_ppo_jump diagnose_real022_timing --source-report <analysis/result.json> --output <新目录>`，定位停更先后并对照既有零速GPU准备姿态。全程离线，0物理积分/0学习。[080044日志结果](../../artifacts/fudan_ppo_jump/20261124-real-bin080044-01/README.md)。

实机Jump022日志离线分析使用 `PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_jump.analyze_real022 --archive <用户ZIP> --output <新目录>`，核原始BIN摘要/记录截尾、全部Jump输入动作与有效PD数值，按板端时间分8次触发并截取首次故障前的动作指标，输出逐次跟踪/力矩/腿长/IMU图。CSV采用包内导出，阶段和IMU参考阈值不作为独立离地/跳高证明；0仿真积分/0学习。[本次结果](../../artifacts/fudan_ppo_jump/20261123-real022-03/README.md)。

Jump5200机高命令对照使用 `PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_jump compare_command_height --output <新目录>`，在0/2m/s指令下分别比较0.22/0.26m；每组20个相同物理初态，WALK和Jump全过程采用对应高度，2秒切模、触轮后80ms交接。核初态与仅高度槽不同的历史、网络参数冻结、真实GPU子步与接触，输出首跳高度/落地指标及0.22m正常速度回放，0学习。[结果](../../artifacts/fudan_ppo_jump/20261123-height022-01/README.md)。

Jump5200 起跳做功诊断使用 `PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_jump.probe_takeoff_work collect --output <新目录>`，固定20初态、2m/s助跑2秒、触轮后80ms交接，采集普通、探针和普通重复三批GPU回放。随后同入口 `report --recording <采集目录> --output-name <新报告子目录>` 离线计算质心、逐轴正负功、实际路径40N·m上界及能量残差。采集检查覆盖实际力矩/控制输出、1/5/10ms时序、初态及积分前后连续性；普通GPU重复存在数值散布，逐位一致和历史容差另行报告。零学习，诊断范围为一次平地跳跃的做功和时序。[本次结果与复现命令](../../artifacts/fudan_ppo_jump/20261123-takeoff-work5200-01/README.md)。

完整 RMUC 赛场的四模型接口检查在仓库根目录运行，使用本机 GPU 核对当前帧、五帧历史、六路动作、延迟队列和实际电机力矩：

```bash
MUJOCO_GL=egl PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python \
  -m scripts.agent fudan_ppo_walk check_arena_four_policies --output artifacts/rmuc2027/<新实验>/interface
```

移除中央装置后的地图检查先分别启动一次默认赛场和显式上游 XML 生成编译缓存，再依次运行 `check_arena_power_rune source`、`edited`、`check`（模块同上目录，三次共用 `--output <新对照目录>`）。报告分别给出视觉及碰撞射线、装配区裸地高度、周边地面对照和同机位截图。使用同一目录运行 `check_arena_power_rune crossing`，由 WALK 6838 分别试驶两个补面，记录轮子实际承重时长及是否越过两侧孔沿。操作键、台阶出生点和回放方式见[赛场说明](../interfaces/20261115-rmuc2027-playground.md#rmuc比赛场地)。

固定速度 6200 停车故障：`scripts.agent.fudan_ppo_step.diagnose_stop_regression offline/gpu/native --output <新目录>`。离线按首次零指令对齐 5200/6200，GPU 独立干预仅轮、仅腿及整套停车动作，原生 T 切模核起步及再起步；零学习。固定 2 m/s 九例另交统一 GPU 入口评分。[诊断报告](../../artifacts/fudan_ppo_step/20261119-stop-regression6200-01/README.md)。

固定 2 m/s 起步专项：`scripts.agent.fudan_ppo_step.prepare_restart`核验固定速度版 5200 的学习状态，正式 `check --gpu` 检查等待、起步、停止和再起步门控。训练结束后 `review_restart --audit <本机审计> --output <新目录>` 使用同一 T 切模入口测原生起步和再起步时间，并用 GPU 逐例对照原 200 毫米登台停车工况。原生回放用于交互效果诊断。[命令及范围](../../artifacts/fudan_ppo_step/20261119-restart-v11-5200-to6200-01/README.md)。

跳跃任务使用 `scripts.agent.fudan_ppo_jump.check --video --output <新目录>` 做 20 环境零学习 GPU 预检，`scripts.agent.fudan_ppo_jump.check_replay --precheck <precheck.json> --output <新目录>` 用随机初始策略验证 40 例切换、真实碰撞和缺测。训练后另用专项采集和统一 accept 评估。[命令与判据](../mjlab-fudan-ppo-jump.md)

5200小转向续训：`scripts.agent.fudan_ppo_step.prepare_small_yaw`从完整4200显式派生并核全网络/双Adam/RNG/计数及地形分配保持；`check --gpu`核四档命令频率、只改专项偏航奖励和固定200mm复位，4096环境再做零更新容量验证。正式预算完成后`review_small_yaw`串行采集22转向、27上台及原47平地，对照4200原成功逐例核退化，不自动切换交互模型。[命令和证据](../../artifacts/fudan_ppo_step/20261118-v9-small-yaw4200-to5200-01/README.md)。

台阶4200噪声分组：`PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_step.diagnose_noise_channels run --output <新目录> --deadline <Unix秒>`复用原高位GPU采集器，8条件/3噪声序列/132世界，0学习；`report/render/verify`均离线，render可选`--case hold_h0.35 --channel joint_velocity`。核同批完整初态/随机数、真实PD/历史、跨批差异及视频；不作为实机11Hz或完整台阶验收。[本次结果](../../artifacts/fudan_ppo_step/20261118-noise-channel4200-01/README.md)。

台阶4200高位噪声诊断：`PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_step.diagnose_high_stance_noise run --output <新目录> --deadline <Unix秒>`冻结实际训练源码；无/台阶原幅/6838原幅噪声，共42条名义GPU高位保持/正对200mm登台，0学习。`report/render/verify --output <已有目录>`仅离线数学/渲染/核验，render可选`--case hold_h0.35`或`up200_v0.30`；停车窗口缺测不补分，不代表完整行为验收。[结果与限制](../../artifacts/fudan_ppo_step/20261118-high-stance-noise4200-01/README.md)。

7500噪声效果：`scripts.agent.fudan_ppo_walk.evaluate_gyrox7500 run/report/render/verify --output <目录>`冻结6838/7500、同批复制77类状态，主371世界覆盖干净47/重复组/两幅噪声，补120世界覆盖停车高位另两噪声序列；0学习、两批各30000GPU步。噪声当前/五帧历史由同随机数配对，verify另重算注入、核协议/同态cohort/模型与双Adam有限性/视频全解码帧率及SHA，统一accept输出原47配对。render只读取保存GPU姿态；不把频段幅值下降当真实11Hz复现，不把含噪0通过当全倒地。[丢4增3及局部收益](../../artifacts/fudan_ppo_walk/20261118-gyrox7500-effect-01/README.md)。

行走gyroX噪声续训：`PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_walk.resume_gyrox6838_to7500 prepare/run --output <本次目录>`显式6838→7500（新增662轮），执行6838封存ct_mjlab，唯一配方差异为gyroX噪声±.3→±.6rad/s。20环境预检另核同RNG下仅gyroX加倍、其余观测/Critic不变且恢复RNG/历史；4096环境48步/49152小批次反向禁止更新，正式恢复完整双Adam/RNG/计数，预算到点自动审计。初态不改，未授权追加；运行目录与训练/TB命令见[本次记录](../../artifacts/fudan_ppo_walk/20261118-gyrox-resume6838-7500-02/README.md)。

4200效果对照：`scripts.agent.fudan_ppo_step.evaluate_fixed200_turn_effect run --output <新目录> --deadline <秒>`固定3200/4200各22个高低站姿转向＋36个200mm/辅助平地GPU轨迹，禁用Adam；原47例另用`inspect_training flat`。`review_fixed200_turn_effect review --recording <目录>`核同初态、SHA、逐例得失并交统一入口，`video/media`生成并全帧核验1倍速视频。27例不冒充完整矩阵，47例不冒充987总体；主停车与1ms连续加载口径分列。[结果与范围](../../artifacts/fudan_ppo_step/20261118-v8-effect4200-01/README.md)。

固定200mm/转向v8续训：`scripts.agent.fudan_ppo_step.prepare_fixed200_turn --output <新目录>`核原3200源SHA，保留全部学习状态并记录配方/地形等级迁移。正式`check --gpu --num-envs 20 --steps 250 --deadline <秒> --output <新目录>`新增高站姿双向原地/行驶转向采样、教师作用范围和失败复位后固定200mm检查；`remote_training capacity --resume <派生PT> --num-envs 4096 --deadline <秒> --output <新目录>`也可在本机运行，执行48步真实采样/反向，在Adam边界截停，核双优化器/RNG/全网络继承。检查不代表行为通过。[本轮证据](../../artifacts/fudan_ppo_step/20261117-fixed200-turn-resume3200-4200-01/README.md)。

6838高位站姿/短时响应：`PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.real2sim.compare_high_length_response_6838 run --output <新目录>`用6实录时点、原/匹配姿态、回放/保持目标和17ms候选做36世界×.6秒GPU诊断；`run --support-probe`仅用一个稳定均值估算单个弹簧偏置候选，再做24世界对照，参数不写默认。`report`只离线处理保存数据/静态受力、0新积分。按腿长/关节/姿态超差截断有效前缀，不用倒地后或输入自带11Hz宣称闭环复现；0学习，不替代统一行为验收。[条件、均值改善与完整姿态失败](../../artifacts/real2sim/20261117-high-stance-response6838-01/README.md)。

台阶场原行走指令：`PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_step check_native_commands --output <新目录>`实际跑六个原生CLI子进程，核±3m/s、高yaw时vx清零、G等价spin10、台阶默认及上限的逐拍真实命令/模型/有限状态；另拒绝台阶模式启动spin。只验证指令送达，不宣称实际跟踪达到目标速度或完成登台；模式切换时的滑条范围/退出小陀螺由浏览器实操另核。[原指令恢复证据](../../artifacts/fudan_ppo_step/20261117-native-original-commands-01/README.md)。

台阶手动切模：`PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_step check_native_policy_switch --output <新目录>`核默认行走、22次切换的完整积分状态/PD/上一动作/FIFO/五帧历史逐值保持、两Actor路由输出一致、原行走高度恢复、异PD拒绝及600策略拍原生有限性。只做切换/数值检查，不代表完成登台；浏览器实际勾选/取消和原生窗口有限启动另留证据，未自动操作原生T键。[检查与模式说明](../../artifacts/fudan_ppo_step/20261117-native-policy-switch-01/README.md)。

原生多高度平台：`MUJOCO_GL=egl PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_step check_native_steps --output <新目录>`核训练平台尺寸/5mm沿前后剖面/出生高度、机器人参数保持、10区各2秒停走停/实际摩擦/限矩及截图；`scripts.agent fudan_ppo_walk check_arena_native_interface --terrain steps --checkpoint <PT> --output <新目录>`另核100组GPU同状态控制/观测，0GPU积分/学习。原生窗口和浏览器有限启动/退出另查，不把这些检查当完整登台或手动按键验收。[场景和检查证据](../../artifacts/fudan_ppo_step/20261117-native-steps-01/README.md)。

3200台阶效果：`fudan_ppo_step.evaluate_final3200.py run`显式冻结源码复用90/39例GPU回放/原始审计及原47例控制审计，禁止Adam；`review_final3200.py`离线核验并调用统一accept输出高速子集及平地附件，保留完整矩阵缺测、初态超差，完整解码视频。采集用新目录，不把名义子集当987随机或场地通过。[3200结果、脚本范围及证据](../../artifacts/fudan_ppo_step/20261117-v7-effect3200-01/README.md)。

远程训练收尾：`completion_shutdown.py selfcheck`检查活worker/错误预算或PT门禁、异常退出标识、归档逐文件SHA及解压往返、本地收据和离线回退；所有实际关机调用mock、0训练更新。`arm`仅用于用户明确授权的本轮3200预算，独立artifact脚本等待目标退出及GPU空闲，备份验证后平台关机；不写冻结源码，不测试性关闭活实例。本聊天heartbeat负责备份取回/原正式audit及取回确认。[已部署状态与取消入口](../../artifacts/fudan_ppo_step/20261117-auto-shutdown-01/README.md)。

台阶固定阶段回放：在对应训练冻结源码中执行`diagnose_reverse run/audit/render`，`scripts.agent fudan_ppo_step report_step_replay --recording <阶段目录> --output <新JSON>`核固定PT哈希、既有GPU审计、视频/轨迹哈希和全帧解码，汇总短暂双轮支撑/完整停车及末态。0学习，单摩擦/名义子集与3个辅助平地不替代完整台阶/原47例；本机回放不占用远程训练GPU。[1300阶段39例及四段完整视频](../../artifacts/fudan_ppo_step/20261117-v7-replay1300-01/README.md)。

台阶性能隔离检查：`profile_speed`在冻结源码中分段计时采样/物理/接触和完整PPO反向，`--whole-only`做无分段插桩对照，Adam始终禁止；`check_speed_optimization`核旧/新监视器同一真实GPU输入和回合记录，`check_speed_tensors`补阈值/复位/缺测等低内存同输入回放，`review_speed_optimization`重算源SHA、A/B和未切换证据。当前候选仅归档，生产源码已恢复，不能用本机局部微基准替代L40整轮提速。[本轮1.6%局部整体观察及不切换决定](../../artifacts/fudan_ppo_step/20261117-speed-optimization-01/README.md)。

左右腿单向摆动辨识：`scripts.agent.real2sim.identify_bilateral_swing --input <原CSV/BIN目录> --output <新种子目录>`校验Jetson分块/JRL2 CRC、CSV逐值一致、试次门控/序号/侧别/几何，1/3/5等权积分拟合、2/4留出；`fit_bilateral_swing_output --input <同目录> --seed <种子目录> --output <新候选目录>`只用1/3/5整段角度/速度拟合，有本机C编译器要求。`replay_bilateral_swing_reduced_gpu --input <同目录> --fit <候选目录> --output <新GPU目录>`用MuJoCo Warp做1/.5ms近恒腿长连续同输入预测，0后续实测状态注入；`report_bilateral_swing --input <同目录> --fit <候选目录> --replay <GPU目录> --output <新报告目录>`核冻结源SHA并反算运动方程，生成HTML/曲线/CSV。全部用`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m`执行；降阶模型/CPU拟合种子不替代完整并联腿或统一整机GPU验收。两种候选本次均失败，不写默认参数。[实测条件、失败指标和补采边界](../../artifacts/real2sim/20261117-bilateral-swing-id-01/delivery/report.html)。

远程台阶冻结运行：`remote_training pack/verify/capacity/start`显式打包当前代码/必要资源/源模型/参考并核SHA，复用匹配运行时；capacity只执行完整PPO缓存/首次反向并在Adam处拦截，0更新。`capacity/start --resume <PT>`核同配方完整网络/std/双Adam/RNG/课程/计数恢复，继承非空Adam动量和步数；反向探针允许原算法在Adam前调lr，其余参数组与动量/步数不变。start必须有同指纹20环境预检及目标环境数容量证明、明确新增轮数和新日志目录，借用原预算worker自动停止/审计，无远程Git修改。[L40上200轮／4096环境](../../artifacts/fudan_ppo_step/20261116-v7-remote200-01/README.md)、[本次新增3000轮到总3200的恢复与启动证据](../../artifacts/fudan_ppo_step/20261117-v7-resume200-to3200-01/README.md)。

台阶v7搭沿探索：正式`fudan_ppo_step.check`按新配方分发到`check_contact_exploration`，核160帧弱参考、接触许可与无接触停车、旧评分兼容、仅平地Actor模仿及继承六路std；20环境2500GPU步/48步PPO缓存、真实反向和平地回调在Adam边界拦截，0更新、教师RNG与模型保存加载一致。预检不代表学会上台阶或平地不退化，未开训。[当前配方与最终预检](../../artifacts/fudan_ppo_step/20261116-contact-exploration-v7-01/README.md)。

传统台阶支撑假设：`replay_traditional_tracks trigger`只读核检测来源；`run --window active --support-sweep`测5条原限位内实录的15个棱边/台面初态，追加`--observe-contacts`为20个接触失败后延长观察，失败标记与原无撑沿评分保留。棱边10个中8个出现短暂双轮台面支撑，但全部机身接触失败；下层5个仍0，抬高/已在台面初态无完整登台资格。audit保留这一计分边界，未训练。[结果、源码归档与正常1倍视频](../../artifacts/fudan_ppo_step/20261116-traditional-support-hypotheses-01/README.md)。

传统200mm台阶实录回放：`scripts.agent.fudan_ppo_step.replay_traditional_tracks prepare/run/audit/render/plot`只读核四髋映射/闭链，使用原1/5/10ms与限矩执行实测角/轮速及力矩请求前馈两种GPU跟踪；未知触发位移须显式列假设。已执行80台阶＋10平地对照，0登台，15ms FIFO/PD/限矩/零外载审计通过不代表动作通过；CPU只做几何和渲染。脚本拒绝覆盖产物，run必须给墙钟截止秒。[结果、原始数据、早停视频与缺测支撑条件](../../artifacts/fudan_ppo_step/20261116-traditional-replay-02/README.md)。

10°停车估速诊断：`diagnose_ten_degree_parking run --output <新目录>`冻结6838和训练源码，三高度×两速度，在零指令边界把积分/求解热启动/闭链状态、PD、双FIFO及历史复制到原估速对照/xyz真值/vx真值分支；6组444状态数组逐值核对，原估速对照量化数值分歧。24世界11000GPU步、0更新，仅判复制后第1～3秒停车，不能把状态复制轨迹当作整条通行验收；report仅离线核验/作图。[仅vx未解决、xyz减峰增下滑及原始数据](../../artifacts/fudan_ppo_walk/20261116-ten-degree-parking-truth6838-05/README.md)。

坡5～20°／μ.8效果：`inspect_slope5to20_mu08 run --output <新目录>`冻结5838/6838各自训练快照，共270条GPU轨迹；同新四坡/摩擦条件，机器人与地形两侧显式.8、实际接触抽样，平地47/18高速/6速度/64地形，3246初态数组逐值配对。report/plot/render仅离线评分/作图/正常速度回放，平地和额外场景另用统一accept输出同初态基线报告；0学习。不同μ的历史总数不直接混比，原成功丢失仍判退化。[6838混合收益及高速/停车/腿摆退化](../../artifacts/fudan_ppo_walk/20261116-slope5to20-mu08-6838-effect-01/README.md)。

坡5～20°／固定.8续训：`resume_slope5to20_mu08_1000 prepare/run --output <新目录>`核最新完整5838与源实现，仅改两项配方；20环境运行检查、4096真实48步PPO缓冲/小批次反向（0更新）后新增1000轮到6838，初始化全学习状态逐值恢复，预算结束自动审计。复用分区容量检查的更新计数改为读取源检查点，原5000行为不变。固定日志目录拒绝重复运行，失败不自动重试。[本次预算、实际检查与训练/TB命令](../../artifacts/fudan_ppo_walk/20261116-scan-slope5to20-mu08-resume5838-6838-01/README.md)。

斜坡摩擦单因素：`compare_slope_friction run --output <新目录>`复用冻结5700逐1ms记录，各独立进程运行32路线，机器人/地形滑动系数统一.5/.8/1.2，实际GPU接触系数抽样核对；739项非摩擦初态逐值配对、96份原始记录有限及实际力矩/ctrl核验，0更新。`report`仅离线复算；机身材料也随摩擦变化，不能把高摩擦擦坡退化单独归因车轮。[结果、曲线、CSV与复现](../../artifacts/fudan_ppo_walk/20261116-slope-friction-compare5700-01/README.md)。

斜坡驱动记录：`record_slope_drive run --source <触地放行5700目录> --output <新目录>`在冻结训练源码下追加只读车轮接触点/法向/力探针，每1ms记录真实ctrl/actuator力矩、PD目标/轮速、编码器输出与真实速度；全32路线/11000批量GPU步、0更新。`report`仅复算已有NPZ，核771初始数组、实际力矩路径和CPU接触运动学（无CPU积分），输出7000行重点CSV/曲线；不把网络动作当电机力矩。[快速20°打滑/估速偏高、收尾审计修复与原始数据](../../artifacts/fudan_ppo_walk/20261116-slope-drive-record5700-01/README.md)。

斜坡允许触地：`scripts.agent fudan_ppo_walk check_slope_contact_allowed --source <旧5700采集目录> --output <新目录>`核原19例真实触地不再单独终止上下坡、崎岖接触和倾倒仍拒绝，再用冻结5700采64条GPU路线。新协议`regional-route-diagnostic-slope-contact-allowed-v2`同时取消斜坡提前触地截断和最终接触否决，真实力记录/运动/停车/承重保留，不改47平地标准；1542初始数组/网络不变与有限性检查通过，0更新。不同规则数量不当作学习改善。[本次结果和命令](../../artifacts/fudan_ppo_walk/20261116-slope-contact-allowed-01/README.md)。

扫描阶段失败离线定位：`scripts.agent fudan_ppo_walk analyze_critic_scan_failures --recording <5700同轮数采集目录> --output <新目录>`逐SHA读取既有GPU记录，区分机身接触/角度倾倒/未到目标/停车，核真实训练快照collision占位和零奖励事件；CPU仅在保存姿态做接触几何回放，0新增积分/网络/学习，不改原判据。[19触地非19翻倒、训练碰撞反馈缺口及机制图](../../artifacts/fudan_ppo_walk/20261116-critic-scan5700-failure-analysis-01/README.md)。

Critic扫描同轮数效果：`inspect_critic_scan_stage run --iteration 5700 --output <新目录>`分别执行两组已校验训练快照，禁止Adam更新，核实际网络不变；每组47平地/18高速/6速度/64地形，统一`mjlab.sh accept`评分。`report_critic_scan_stage recipe/host/plot/render/details`复核同源初始学习状态/仅扫描配置变化、外部中断可恢复PT、生成正常速度视频和证据索引；主机重启后的32例补采仅用`height-sweep --recovery --arm scan`新目录，不覆盖部分产物。形状、单seed阶段及到目标率不替代完整验收。[5700结果及训练中断](../../artifacts/fudan_ppo_walk/20261116-critic-scan5700-effect-01/RESULTS.md)。

Critic真实地形：`resume_critic_scan1000 prepare/run --output <本次新目录>`显式5000→6000；底层`check_region_terrain --recipe <扫描有效配置JSON> --viewer viser --output <新目录>`调用`check_critic_scan.check`，真实77点GPU射线与独立几何复算、旋转/平移、Actor及其他Critic槽逐值不变、缺测零奖励结束和预检/迁移拒绝检查；再做4096实际PPO容量/反向0更新与完整恢复审计。默认关闭扫描保留旧配方，新语义写入PT；形状不变不表示输入兼容。旧5000→8000任务已按本次要求中止，产物保留。[本次启动、证据与TB命令](../../artifacts/fudan_ppo_walk/20261116-critic-scan-resume5000-6000-01/README.md)；[语义](../interfaces/20261116-fudan-critic-terrain-scan.md)。

分区阶段效果：`inspect_regions_stage audit/nominal/extras/terrain/height-sweep/plot/render/finalize --iteration 7600 --output <新目录>`冻结完整阶段并执行校验后的训练源码。47平地／18高速沿原统一标准；新增64地形路线/模型预声明速度0.5／1m/s和停车窗口，5000／候选同初态配对，坡道补三高度，崎岖单列到目标与完整运动＋停车。失败世界后段不计轨迹／成功，正常1倍回放停帧明示。0学习、原训练预算不变。[7600结果与限制](../../artifacts/fudan_ppo_walk/20261116-regions7600-effect-01/RESULTS.md)。

分区5000→8000：`resume_regions3000 prepare/run --output <新目录>`固定新增3000轮，继承5000全学习状态，启用10～20°金字塔／崎岖，并将vx课程最高值改3m/s。先按本次有效配置做20环境可视GPU预检，再4096环境真实48步PPO缓存／49152条小批次反向显存检查（0更新）；正式到8000停止，初始化／结束分别审计。缓冲64接触／256约束不改物理，溢出必须停机。[本次预算、训练与TensorBoard命令](../../artifacts/fudan_ppo_walk/20261116-regions-resume5000-8000-01/README.md)。

平地3m/s能力：`scripts.agent fudan_ppo_walk check_speed3 --output <新目录>`执行5000哈希验证的冻结训练源码，GPU采集±2.5／±3m/s×三高度12例；`--report-only`只复算已有轨迹。2～7秒均值与误差、yaw／俯仰／摔倒按原标准记录；严格初态配对失败单列，不能悄悄放宽成相同初态。[六个±3速度均达标、完整5/6及配对边界](../../artifacts/fudan_ppo_walk/20261116-model5000-speed3-01/README.md)。

分区金字塔／小崎岖：`scripts.agent.fudan_ppo_walk.check_region_terrain --recipe <有效训练配置JSON> --viewer viser --output <新目录>`执行真实碰撞表面坡角／出生净空、20环境局部地面高度／接触摩擦／局部复位／缺测越界终止及容量检查，0网络与学习更新；输出地形图和GPU预检，不能代替策略通行或原47回归。[命令与证据](../interfaces/20261116-fudan-regional-terrain.md)。

yaw5000最终检查：`inspect_high_yaw_stage ... --iteration 5000 --output <新目录>`先核完整预算/模型与final一致，再采47标称及18高速，复用旧基线；`attitude`同时保存1ms四元数/角速度用于去偏航投影诊断，原评分不变。最终平地45/47、停车6/6、高速14/18（±10为2/6）；1ms分解不能替代原正式判据。[最终报告与视频](../../artifacts/fudan_ppo_walk/20261116-high-yaw5000-effect-01/RESULTS.md)。

yaw阶段效果：`inspect_high_yaw_stage audit/nominal/high-yaw/report --iteration 4400 --output <新目录>`冻结训练中已保存完整阶段，执行训练源码快照；47标称复用3000/4000基线，另三模型各18例±3/5/10rad/s纯转向，统一`accept`同初态配对。当前4400高速18/18、平地33/47（4000为8/18、40/47），不改原5000预算；视频只从GPU轨迹按正常速度渲染。[阶段结果与限制](../../artifacts/fudan_ppo_walk/20261116-high-yaw4400-effect-01/RESULTS.md)。

20mm参考动作：`scripts.agent.fudan_ppo_step.keyframe_probe plan/run/audit/render`分别做静态闭链目标表、冻结3000＋脚本引导GPU有限执行、逐1ms真实力矩/接触/限位/射线与哈希复算、保存状态离线侧视录像。默认最长8s/≤48环境、0优化器更新，阶段输入含真值，不是盲策略或统一任务通过；t=0后不强设活跃根状态，不改XML/PD/限矩。[首轮未通过结果和复查命令](../../artifacts/fudan_ppo_step/20261116-20mm-keyframe-probe-01/README.md)。

yaw±10续训：`resume_high_yaw1000 prepare --source-iteration 4000 --output <新目录>`冻结源4000配方，仅扩大yaw范围并启用`|yaw|>2⇒vx=0`；`run`用同配方20环境GPU预检后，4096环境新增1000轮到5000，逐张量恢复学习状态并自动预算审计。源码快照校验与运行后工作区漂移分开记录，不把训练完成等同行为改善。[本次来源/预算/训练和TB6025命令](../../artifacts/fudan_ppo_walk/20261116-high-yaw10-resume4000-5000-01/README.md)。

单级平台v6低随机化：现有`check --gpu --num-envs 20`增加真实GPU质量/COM/增益/零位/电机/摩擦范围检查，直接执行速度奖励验证慢行改善得分，真实复位路径核速度课程不合格不升/合格加速/封顶，以及台阶失败和最高级回练不退0mm；0优化器更新。`benchmark --num-envs 4096 --ppo-memory-check --all-levels`验证实际PPO缓存/小批次显存和几何/接触容量；吞吐只代表采样。旧预检不能放行新配方。[本次预检、预算与命令](../../artifacts/fudan_ppo_step/20261115-clearlab-low-random-200-01/README.md)。

高速原地转指令：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_walk check_high_yaw_commands --output artifacts/fudan_ppo_walk/<新实验>/command-check.json`以CPU/CUDA实际重采样核±10覆盖及`|yaw|>2⇒vx=0`、严格边界/局部选择、静止停车/Actor命令、旧±2命令及RNG、台阶±.5不变。0真实物理/网络/学习，不表示10rad/s运动验收。[定义与证据](../interfaces/20261115-fudan-high-yaw10.md)。

单级平台`fudan_ppo_step`：`scripts.agent.fudan_ppo_step.check`提供静态迁移/几何/接触逻辑及20环境GPU有限检查，v3另核正反向出生/命令、高度范围及通行课程；`benchmark`只采样、禁止Adam更新；`evaluate`生成v3正反向540项台阶矩阵及每1ms接触证据，统一`accept --task fudan_ppo_step`离线评分。台阶通过不代替平地回归，缺平地回归时完整任务仍不通过。当前检查与全部命令见[台阶任务](../mjlab-fudan-ppo-step.md)。

台阶有限训练由`scripts.agent.fudan_ppo_step.launch_training start`核对当前20环境预检、独立日志目录和明确轮数，冻结启动器后后台运行；真实环境启动核对PD/随机化/双延迟，达到轮数后自动审计初始化、双Adam次数、训练日志和源码快照，异常不自动重启。v3.1预检另覆盖场边真实地面射线和512步随机动作；`diagnose_rays`保留128环境随机动作漏检复现/修复回归，0更新。训练预算审计不表示登台通过。[500轮预算与恢复命令](../../artifacts/fudan_ppo_step/20261115-fudan-upstairs-500-02/README.md)。

台阶4096：默认4096，`benchmark --ppo-memory-check`额外分配真实PPO存储并检查49152条小批次反向显存，0优化更新；每物理步采集约束/接触峰值和溢出。`launch_training resize/repair-rays`只按显式迁移保存学习状态，不覆盖原PT。v3.3预检注入单条缺测射线，验证单世界失败、零奖励、无超时bootstrap、复位恢复；离线评分必须拒绝`terrain_valid=false`。冻结模型复查未复现第二次具体触发姿态，保留未核实结论。[当前4096预算、失败保留和命令](../../artifacts/fudan_ppo_step/20261115-upstairs-4096-ray-04/README.md)。

本机倒车台阶诊断：`scripts.agent.fudan_ppo_step.diagnose_reverse geometry/stance/run/audit/render`分别进行静态闭链/碰撞、着地站姿、有限GPU采集、原始轨迹复算与离线录像，0学习；固定76例不能替代正式矩阵。原始运行脚本按哈希封存，逐1ms实体ctrl核限幅，在线停车与逐物理步双轮支撑口径分别记录。[结果与边界](../../artifacts/fudan_ppo_step/20261115-reverse-diagnostic-01/README.md)。

全幅随机化4000效果：`inspect_randomization_4000 audit/run/report/stress/compare/videos --output <新目录>`分别核原982轮预算及继承弃用采样、执行已校验训练快照、采集47标称/两模型各27摩擦外扰例、核1128项初态及正常速度对照视频。统一`accept`使用对应3000基线；当前47→40丢7例判退化，外扰2/27→2/27。原工作区源码门禁失败与快照复核通过分开记录，不跳过源校验或覆写旧成绩。[结果、视频及范围](../../artifacts/fudan_ppo_walk/20261115-random4000-effect-01/RESULTS.md)。

3018中断恢复：`resume_pd200_remaining prepare/run --output <新目录>`只补原预算982轮到4000。prepare核下一轮采样中断位置、两Adam均60360、18条完整奖励及训练物理源码无漂移，保留184320条弃用采样的原计数；复用同配方GPU预检，初始化逐张量恢复。结束分别审计完整更新转移与含弃用采样的累计计数，不能把partial_update=false当作完整采样边界。[来源、预算和命令](../../artifacts/fudan_ppo_walk/20261115-pd200-resume3018-4000-01/README.md)。

3000基线全幅随机化续训：`resume_pd200_random_from3000 prepare/run --output <新目录>`固定新增1000轮到4000，恢复源半幅参数/噪声至全幅，直接轮地摩擦0.4～1.2、持续机身各轴±3N/矩0、7秒/0.3m/s短推扰开。新增`check_ground_friction --output <新目录>/friction-check`核历史映射/端点/实际GPU接触；`run`前检查该报告及本次20环境真实参数预检，初始化逐张量恢复，结束自动预算审计。均以`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_walk.<模块>`运行；预检不代表行为验收。[配方与命令](../../artifacts/fudan_ppo_walk/20261115-pd200-full-random-force3-push-resume3000-4000-01/README.md)。

扩大延迟续训：`resume_pd200_delay_from1000 prepare --action-delay-ms 10 20 --sensor-delay-ms 10 20 --output <新目录>`冻结源1000有效配置，仅改两个延迟范围，`run`按2000新增轮到总3000。使用新范围20环境真实参数预检，保存初始检查点时逐张量核模型/双Adam/RNG与源相同，4096实际范围再次核对；旧中断final不作恢复源。[本次记录](../../artifacts/fudan_ppo_walk/20261114-pd200-delay-resume1000-3000-01/README.md)。

阶段效果查看：`inspect_pd200_training run/report/render --checkpoint <已完整保存的model_N.pt> --experiment <原训练协调目录> --output <新目录>`支持训练中冻结阶段；核轮数/转移/双Adam与源一致，按PT自带动作/传感延迟回放，奖励曲线截到该阶段，不误称3000完成。GPU与原训练可并行，原配方和预算不改。[半幅1000阶段结果](../../artifacts/fudan_ppo_walk/20261114-pd200-half-random-height1-scratch3000-01/interim-1000-01/RESULTS.md)。

该入口也支持续训阶段PT：核`resume_from`与原恢复审计/源SHA一致，reward步数从源轮数+1开始；第2000轮已实际跑通run/统一accept/report/render，47标称全过但仍摆腿，三视频全量解码。渲染位移标签为`XY from start`，含停车前行驶，不能视为停车漂移。[扩大延迟2000阶段结果](../../artifacts/fudan_ppo_walk/20261114-pd200-delay-resume1000-3000-01/interim-2000-01/RESULTS.md)。

PD200半幅从零3000：`train_pd200_half_random_3000 prepare/run --output <本次新目录>`恢复最早3000的17奖励（高度1/.001）、保留20/1和200Hz，按用户确认的半幅范围/噪声及固定10/2ms队列、零外载运行。预检新增`--training-parameters`保留真实训练启动随机参数，不由旧固定验收夹具覆盖；与`--training-resets`组合检查实际复位，参数/初态另存。20环境时序/零外载及4096实际范围与零初始化通过；到3000停止审计，不代表行为通过。[本次记录](../../artifacts/fudan_ppo_walk/20261114-pd200-half-random-height1-scratch3000-01/README.md)。

1ms评分适配：`scripts.agent fudan_ppo_walk check_sample_period_scoring --output <新JSON>`11项核对1/2ms完整记录、19/20ms双轮失载、20/21ms启动接触、奇数毫秒速度峰值及坏时间网格；原`check_scoring_v2`71项保持通过，0积分/0学习。统一accept按记录实际采样周期计算，持续时间门槛不变；不能把1ms原记录降采样后漏掉短时失败。[PD200效果检查](../../artifacts/fudan_ppo_walk/20261113-pd200-p20d1-delay10to20-scratch3000-01/effect-20261114-01/RESULTS.md)。

PD200从零3000：`scripts.agent.fudan_ppo_walk.train_pd200_scratch3000 prepare/run --output <本次新目录>`按本次授权设置腿20/1、双延迟10～20ms、零外力；1ms积分/5ms PD/10ms策略。`check_pd_decimation --output <新JSON>`核默认路径与原控制逐值一致、保持节奏及弹簧更新；20环境实际GPU预检核2000积分/400PD/1600保持和零外载。新时序预检、模型、报告及评估时间轴一致，训练达到3000即停并审计。[本次记录](../../artifacts/fudan_ppo_walk/20261113-pd200-p20d1-delay10to20-scratch3000-01/README.md)。

PD日志目标回放：`scripts.agent.real2sim.replay_usb_pd_targets prepare/run/render --output <新目录>`；prepare静态解闭链/初态假设，run以500Hz日志目标走MuJoCo Warp GPU原PD/弹簧/机械轮，逐步核实际ctrl公式，render从保存状态生成目标/实测/仿真视频与曲线。缺机身位置/速度/接触时必须标估算，不作为完整实机轨迹或物理参数验收。[命令和结果](../../artifacts/real2sim/model3000-usb-pd500-20261113-01/mujoco-target-replay-01/README.md)。

新高度奖励从零1500：[统一启动器](../../scripts/agent/README.md#历史行走训练与续训)的 `height-wide` 历史实验，仅在用户本次预算内执行；准备阶段核对与旧无外力配置仅高度权重/指数分母不同，预检与4096实际控制再次核scale5/sigma0.01、零外载及机械轮参数，达到1500即停。结束审计读取预算对应的全部奖励步数，并核对初始/最终/训练报告的height_reward一致。[预算和命令](../../artifacts/fudan_ppo_walk/20261113-mechanical-heightwide-scratch1500-01/README.md)。

高度奖励作用范围加宽后，`scripts.agent fudan_ppo_walk check_height_reward --output <新JSON>`当前17项：默认scale5/sigma0.01、实际奖励公式、峰值0.05、其他16项/输入保持、窄范围兼容和同权重旧sigma预检拒绝；0物理/前向/更新。[检查及限制](../../artifacts/fudan_ppo_walk/20261113-height-reward-x5-sigma001-01/README.md)。

高度奖励×5：`scripts.agent fudan_ppo_walk check_height_reward --output <新JSON>`执行实际reward聚合/输入/保存/CLI的13项合成检查，0积分/前向/更新；权重5须得到高度峰值0.05，其他16项精确不变，旧高度预检拒绝，新预检放行，旧PT缺元数据按1/.001。[记录](../interfaces/20261113-fudan-height-reward-x5.md)。

关闭外力从零1500：[统一启动器](../../scripts/agent/README.md#历史行走训练与续训)的 `no-external` 历史实验，仅在用户本次授权预算内运行；先核对与上一轮配方仅3个外力字段不同，20环境预检直接观察真实GPU积分前外力/力矩最大值0和推扰触发关闭，再以4096环境训练0→1500即停。训练完成自动审计零初始化、30000次双Adam、1500个奖励日志点及源快照；不代表行为通过。[配置/预算/命令](../../artifacts/fudan_ppo_walk/20261113-mechanical-noexternal-scratch1500-01/README.md)。

复旦机械轮候选：`scripts.agent fudan_ppo_walk check_mechanical_wheels --output <新目录>`验证单位增益、无速度曲线/0.45、实际GPU力矩、仅轮物理改变、复位及20环境500积分拍有限性；旧`check_wheel_motor_response`显式legacy_curve核历史路径。`real2sim.replay_mechanical_wheels --profile mechanical/legacy_curve`固定17679对应PD录30秒零指令；`diagnose_parking_posture --wheel-model mechanical --wheel-motor-gain 1`走正式新模型，统一accept评分。`report_mechanical_replacement`核共用初态与有意不同的轮物理，不能把物理不同当作同cohort策略比较。`check_mechanical_wheel_pulses`只作历史单转子CPU诊断，实际整机验收仍GPU。[结果/限制](../../artifacts/real2sim/wheel-mechanical-replacement-20261112-01/README.md)。

训练中阶段检查：`scripts.agent.fudan_ppo_walk.evaluate_output_gain --experiment <续训目录> --baseline-evaluation <父模型评估目录> --checkpoint <已完整保存的PT> --output <新目录>`冻结并核对checkpoint轮数/双优化器/有限权重、当前运行源码与训练快照，在原训练继续时采集新21例GPU，复用与父模型校验值相同的基线，以统一入口及逐数组初态配对核摆腿/停车/30秒偏航，0诊断更新。不能把阶段PT当作3000轮最终结果；原样本失效仍记退化。[16549阶段结果](../../artifacts/fudan_ppo_walk/20261112-output045-resume14679-3000-01/interim-16549-01/RESULTS.md)。

同奖励3000轮续训：[统一启动器](../../scripts/agent/README.md#历史行走训练与续训)的 `output-gain` 历史实验，逐项核对父14679有效配置及144运行Python，实际PD/惯量/gain预检，固定新增3000轮；结束后审计并自动调用`evaluate_output_gain`，沿用前后各21例GPU配对并额外保存零指令30秒偏航/末5秒位移。不改奖励，不以训练完成等同稳定。[本次预算与命令](../../artifacts/fudan_ppo_walk/20261112-output045-resume14679-3000-01/README.md)。

限矩后gain0.45候选续训：[统一启动器](../../scripts/agent/README.md#历史行走训练与续训)的 `output-gain` 历史实验，固定14179+500轮，恢复/实际PD/armature/输出增益及预算审计；已有目录不可重复运行。`evaluate_output_gain --experiment <本次目录>`在训练审计通过后执行两模型各18停车+3零指令GPU对照、统一评分、初态配对及视频，0评估更新。`diagnose_parking_posture`显式支持`--wheel-p`和`--wheel-motor-gain`，历史默认0.1/1保持。当前结果摆腿下降但自转增加，不能只按小摆幅通过。[命令和验证范围](../../artifacts/fudan_ppo_walk/20261112-output045-resume14179-500-01/RESULTS.md)。

轮端响应分离：`scripts.agent.fudan_ppo_walk.check_wheel_motor_response --output <新目录>`17项实际GPU写回/饱和区别/队列/一阶响应/局部复位检查通过，0积分/前向/更新；另48条独立GPU停车轨迹完整有限，500Hz公式核验误差≤4.77e-7、scene实际ctrl误差0。旧check_wheel_gain读取ctrl早于scene提交，其旧ctrl一致证据不足，已由新检查重新验证。诊断不等于实机标定或行为通过。[范围](../interfaces/20261112-fudan-wheel-motor-response.md)。

轮端45%检查：`scripts.agent.fudan_ppo_walk.check_wheel_gain --output <新目录>`在20GPU环境×35正反/饱和组合比较新轮P.045与旧P.1/强度.45的实际PD、夹限及执行器控制，核腿矩不变和局部复位，0积分/前向/更新；再用实际训练20环境预检。非单测或行为验收。[采用范围](../interfaces/20261111-fudan-wheel045-training.md)。

两倍腿惯量默认接入：`scripts.agent.shared.check_leg_armature_default --before-xml <封存旧XML> --output <新目录>`检查仅四字段变化、原生/训练编译和20环境GPU真实值、新夹具惯量及500次有限积分；0前向/更新，不是运动验收。历史参数探针`armature_x2`固定相对0.015795，防重复翻倍。11700新默认18例完整，无外力3/9、外扰0/9，仍非行为通过。[约定与证据](../interfaces/20261111-default-leg-armature-x2.md)。

P60/D2恢复：`check_randomization_ranges --output <新目录>`增加标称／随机化后的实际PD与配置逐值匹配，两项合并原检查共35项GPU启动检查通过，P约51～69／D约1.70～2.30；0积分／前向／更新。新训练复位预检另行通过3510积分／34次回合结束，二者不能代替行为验收。[本次记录](../../artifacts/fudan_ppo_walk/20261111-p60d2-retrain2000-01/README.md)。

训练实际复位预检：`precheck --viewer viser --history-version v2 --training-resets --deadline <截止秒> --output <新目录>`显式按倒地／超时复位，报告记录auto_reset及回合结束次数；省略开关仍为历史不复位模式。非有限检查在复位前执行，不能靠重置吞掉NaN。14000→15000本次20环境3510积分／38次回合结束有限，原不复位版本第16环境NaN保留，不能称该失败已物理根治。[记录](../../artifacts/fudan_ppo_walk/20261111-roll-pitch-resume14000-to15000-01/README.md)。

姿态分项专项：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_walk check_posture_reward --checkpoint <旧PT> --output <新JSON>`34项通过，覆盖CPU/CUDA前倾0～+5°弱罚、后倾完整强度、越界连续、真实奖励17项/输入不变、学习状态保存恢复和CLI预检；旧8000选用方案27项及14000只读审计复核通过。均0物理步/网络前向/优化更新，未验证学习效果。历史源码全量门禁仍有既有漂移，不能称全量检查通过。[语义与结果](../interfaces/20261111-fudan-roll-pitch-soft-band.md)。

2026-11-11最终提交前复核：默认回退17、六轴外载24、随机化33、倒地处理5、延迟入口31、通用队列125项通过；显式历史拟合对照和39项GPU运行时检查通过，0新优化更新/硬件操作。11000恢复训练及审计完成，尚无行为验收。[汇总](../diagnostics/20261111-fudan-wide-wrench-11000.md)。

2026-11-11提交前检查：`check_formal_leg_load`及`check_fitted_load_runtime`改为显式启用历史拟合，保持当前默认关闭，避免旧检查误依赖已撤销默认。11000恢复训练完成并通过轮数/状态/源码审计；未作行为验收。[完成摘要](../diagnostics/20261111-fudan-wide-wrench-11000.md)。

倒地回合处理：`scripts.agent fudan_ppo_walk check_fall_termination --output <新JSON>`5项通过，核同角度阈值、失败而非超时、选择性重置和NaN仍抛错；`diagnose_randomized_nonfinite --checkpoint <PT> --fall-confirmation-ticks 0 --policy-steps 2000 --output <新目录>`真实4096世界20.01秒0优化更新未NaN，非原PPO逐位复现或行为验收。当前采用该结束时机，不采纳CG/细步失败候选。[语义与证据](../interfaces/20261110-fudan-fallen-episode-termination.md)。

回合六轴外载：`check_episode_wrench --output <新目录>`24项通过，含CPU/CUDA、坐标转换、持续/脉冲叠加、case顺序与夹具、实际20环境GPU60次积分和局部复位；0策略前向/更新，不称抗扰行为通过。31/125项既有检查通过。[接口与证据](../interfaces/20261110-fudan-episode-wrench.md)。

进一步扩大随机化：`check_randomization_ranges`读取实际20环境GPU质量/惯量、COM、接触、零位、Actor噪声及合成推扰，共33项通过；`check_sim2sim_delays`31项、`check_disturbances`125项通过。均0积分/更新，非行为验收。[下一次启动配置与证据](../interfaces/20261110-fudan-full-randomization-next.md)。

下一阶段随机化检查：`check_randomization_ranges --output <新目录>`读取实际20环境GPU初始化的PD倍率、3～7拍动作延迟及不变项，12项通过；不推进物理、不替代新阶段预检。`check_sim2sim_delays`当前按训练6～14ms/传感2ms与仿真10/4ms核对，31项通过；通用队列另核12/14ms边界。[设置与证据](../interfaces/20261110-fudan-wider-randomization-next.md)。

2026-11-10动作延迟10ms：`scripts.agent fudan_ppo_walk check_sim2sim_delays --output <新JSON>`当前期望训练动作5拍/传感1拍、GPU仿真动作5拍/传感2拍；31项通过。`check_disturbances --output <新JSON>`补齐保存夹具物理元数据后121项CPU/CUDA检查通过；均0物理积分/训练更新，不当作行为验证。[设置与证据](../interfaces/20261110-fudan-action-delay10ms.md)。

2026-11-10默认物理已回退。当前检查：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent real2sim check_leg_load_rollback --output <新目录>`，核20环境名义/训练配置GPU实际摩擦、阻尼、逐步额外施力为零、原气弹簧公式及原生Playback构造；不代表完整行为验收。下文11-09正式默认检查属于当时采用版本。[回退记录](../interfaces/20261110-leg-load-rollback.md)。

非线性气弹簧诊断：`replay_length_response_gpu`的候选JSON可设`spring_curve_compression_m/force_n`和`remove_baseline_right_load`，或显式`curve_with_joint_correction`只换弹性；仅私有模型放宽执行器范围，不改正式参数。`report_length_response_fit`另复算曲线实际施力、去除的关节负载及首帧初载。此次软件通过但响应未改善，不作采纳。[有限搜索、图和限制](../../artifacts/length-response-fit/20261110-nonlinear-axial-result-01/README.md)。

复旦拟合负载GPU运行检查：`scripts.agent fudan_ppo_walk check_fitted_load_runtime --output <新目录>`关闭随机化核对名义值，再检查真实训练配置；逐2ms积分拍核对完整JSON保守负载、`qfrc_applied`记忆力、单次施力、原气弹簧、全体/局部复位和其他环境状态。共39项，零策略更新，不代表运动验收。

拟合物理轮数预算审计：`scripts.agent fudan_ppo_walk audit_fitted_run --run <新训练日志目录> --experiment <含budget.json的本次目录> --output <新JSON>`支持从零和续训，核对初始状态/来源、完整轮数/转移/两Adam计数、训练快照与检查点物理身份、源码未变和16项TensorBoard奖励日志；续训另运行`audit_resume_run --experiment <本次目录> --output <新JSON>`逐值核对源模型/两优化器/RNG及恢复计数。不推进物理或执行网络前向。[从零2000轮记录](../../artifacts/fudan_ppo_walk/20261110-fitted-scratch-2000-01/README.md)、[9000→11000续训记录](../../artifacts/fudan_ppo_walk/20261110-fitted-resume9000-to11000-01/README.md)。

GPU视频校验：`scripts.agent fudan_ppo_walk check_gpu_videos --index <video-gpu/index.json> --recording <GPU目录> --checkpoint <冻结PT> --acceptance <acceptance.json> --output <新JSON>`核对完整名义矩阵覆盖、逐章轨迹/模型/视频SHA、解码帧数与50fps正常速度；有随机失败则须保留对应视频。只读已有轨迹/解码视频，不新增物理或策略更新，不替代用户观看验收。

双腿历史候选显式启用检查：`scripts.agent.real2sim.check_formal_leg_load --output <新JSON>`检查内部明确设置`fitted_leg_load=True`，不依赖或改变当前默认回退；对照旧实际施力、NumPy/Torch CPU/CUDA、原生作用与复位及20环境训练配置GPU短步；新随机化须围绕拟合基线。局部复位检查及默认/legacy两组20例GPU已保存，默认0/20、legacy20/20，仅采用不代表行为通过。[本轮检查/来源](../../artifacts/length-response-fit/20261109-formal-integration-01/README.md)。

8000局部负载接入：`scripts.agent real2sim check_length_fit_policy --recording <含baseline与candidate-both的根目录>`离线核同初态、关节/滑杆索引、左侧镜像、实际摩擦/阻尼数组、未改限矩/惯量和逐策略拍状态。运行自身`response-verification.json`另核所有物理步的预滑移状态和施力；本次通过但20例统一技术19→0，不能把接入正确当行为通过。[命令和来源](../../artifacts/length-response-fit/20261109-fudan8000-right-load-01/README.md)。

只读录制工程选择：`real2sim_huananhu --port <设备> --h7-project H7_ros --record <新目录>`读取ROS工程配置；`H7`对应主工程，省略时仍默认H7。`check_real2sim_huananhu.check_sessions`增加两工程CLI选路、元数据路径/SHA与冲突/历史回放参数检查；`check_viewer_timing`核最终报告工程/配置身份，使用真实C打包的合成流和PTY验证，无硬件访问。[本次定向检查](../../artifacts/length-response-fit/20261109-recorder-project-check/focused-check-04.json)通过。时序检查改为完整预算时钟≥0.15秒，并允许首个串口read的一个20ms周期，不改变运行时采样；整套检查另在原`check_v2_sessions`的v2版本断言失败（当前实际打包为v3），不能称整套通过。

右腿长度响应复现：`prepare_length_response_fit`封存原始配对并编译归档控制器重建；`replay_length_response_gpu --inputs <封存目录> --parameters <候选JSON> --seconds <时长> --save-traces --output <新目录>`运行同请求矩/同目标两分支GPU自由积分；`report_length_response_fit --inputs <封存目录> --run <结果>`复核归档C、MIT编码、施力、闭链和实际模型坐标，显式分开软件通过与响应对齐。摩擦记忆候选另保存每0.2ms的状态/施力审计，不能用逆力拟合或到位终点替代两分支动态检查。[当前证据与边界](../../artifacts/length-response-fit/README.md)。`scripts.agent real2sim audit_length_held_commands --session <原始会话> --paired <配对目录> --output <新目录>`核全部1kHz分发是否保持上次500Hz请求；`scripts.agent real2sim check_seal_coordinate_gpu --inputs <封存目录> --model <带right_seal_span的诊断XML> --output <新目录>`以相同轴向静载核滑杆/安装点两种摩擦表示的漂移和虚功，属于GPU合成检查，不是真机标定验收。

只改腿长预检：`precheck_right_leg_pose --profile length-only --observation <姿态JSON> --prepared-length-mm 255 --prepared-hold --output <新目录>`使用实际C、锁定源姿态腿角、三负载GPU；`scripts.agent real2sim report_right_leg_pose --run <目录>`新增目标角恒定及实际全窗/移动段偏移复算。`check_joint_capture_wire`识别bit4新profile；`report_right_pose_tracking`/只读页面/监看按profile选择固定入场角或旧30°，旧数据仍按其原定义，不混算。仅模型预检不是真机验收。[本次证据](../../artifacts/pace-joint-capture/20261109-right-length-release-01/README.md)。

单右腿慢速定位：`scripts.agent real2sim prepare_single_leg_pose_load --output <新目录>`从冻结模型导出目标姿态负载表（0积分）；`precheck_right_leg_pose --observation <只读状态JSON> --prepared-length-mm 255 --prepared-hold --output <新目录>`将实际C放入三假设负载Warp GPU，必须从准备档保持矩接管；不加`--prepared-hold`是零矩启动压力场景，不能混称实际慢速准备。`scripts.agent real2sim report_right_leg_pose --run <目录>`从保存状态逐拍重算C请求/目标、守卫及独立几何，0新增积分；`check_joint_capture_wire`检查当前bit3身份，旧small-high导出拒绝该profile。宿主C检查需配置有效CC，均在训练仓执行，不在H7目录新增Python工具。[候选、失败边界和未烧录状态](../../artifacts/pace-joint-capture/20261109-right-pose-release-03/README.md)。

固定机身腿长/腿角控制：`scripts.agent.real2sim.control_leg_pose_gpu --length-mm 190 --angle-deg 30 --parameters <冻结局部参数JSON> --reference <原GPU模型目录> --output <新目录>`按H7几何逆解、关节PID+目标姿态静态补偿，Warp GPU自由积分；`scripts.agent real2sim check_leg_pose_control --run <目录>`核源/参数身份、PID积分/负载、实际轮轴坐标几何及末段误差、膝限位；`scripts.agent real2sim view_leg_pose_control --run <目录> --port 8779`只读三维回放。0策略训练/硬件访问；同模型控制到位不能替代真机拟合验证，不是行走平衡验收。[190mm/30°结果](../../artifacts/pace-joint-capture/20261109-leg-pose-control-190mm-30deg-02/README.md)。

新small-high数据导出/验证：`prepare_pace_capture --session <新会话> --output <新配对>`只收profile bit2的stage2运行样本，stage3只作完成证据，核新鲜/有效/零轮矩/PD/序号/CRC/队列及CAN提交；`check_small_high_capture --output <新JSON>`跑合成完整120秒与旧profile/缺配对拒绝。`replay_pace_capture_gpu --segment small-high --parameters <冻结JSON>`独立四段2ms PD/0.2ms GPU回放；`report_pace_capture_replay`核原始输入/初态/模拟施力，`scripts.agent real2sim report_small_high_validation --run <结果> --paired <配对> --frozen-fit <原拟合目录> --output <新目录>`核参数身份、姿态差异、原始角RMSE及频带振幅/相位。不能把数值检查通过当动态对齐，也不能将右腿姿态改变混作纯频率检验。[本次数据与边界](../../artifacts/pace-joint-capture/20261109-small-high-validation-01/README.md)。

PACE气弹簧重拟合：`refit_pace_gas_spring --session <会话> --paired <输入> --static-summary <静置summary.json> --output <新目录>`逐帧姿态/重力/惯性分离，只拟合气弹簧曲线与非负阻力，静置摩擦用区间；`replay_pace_capture_gpu --parameters <parameters.json>`支持gas_spring_linear_with_joint_resistance，诊断副本显式放宽弹簧允许值并回放已录重力方向。`report_pace_capture_replay`核力公式；`scripts.agent real2sim report_gas_gravity_refit --fit <目录> --baseline <名义回放> --local-fit <局部补偿回放> --output <新检查目录>`核重力向量/原生允许值/无额外关节补偿力与同输入指标。不能把旧重力已计入的结果写成“补了遗漏重力”，也不能把联合估计当独立厂家曲线标定。[本次结论](../../artifacts/pace-joint-capture/20261109-gas-gravity-refit-02/README.md)。

PACE低频拟合：`scripts.agent real2sim fit_pace_precheck_load --reference <名义回放> --paired <配对输入> --output <新目录>`只用5.5～14.5秒拟合局部负载和阻力，15.5～24.5秒留出。`replay_pace_capture_gpu`增加`--parameters <parameters.json>`，只改诊断副本的对称位置负载、原生非负摩擦/阻尼。`report_pace_capture_replay`另核实际附加载荷；`scripts.agent real2sim report_pace_lowfreq_fit --baseline <名义> --fitted <候选回放> --fit <拟合目录> --output <新目录>`核同输入、原生阻力/参数公式/留出掩码并输出未减偏差的留出角误差。逆负载拟合不能替代自由GPU回放；局部低频通过不能代替高频/新姿态。[本轮候选及结果](../../artifacts/pace-joint-capture/20261108-lowfreq-load-fit-01/README.md)。

PACE实录预检回放：`replay_pace_capture_gpu --session <已封存会话> --paired <first-sweep-audit目录> --output <新目录>`逐条核原始前缀与配对输入，四个独立30秒预检段用原目标/实测初态、同PD作Warp GPU回放；`scripts.agent real2sim report_pace_capture_replay --run <结果> --paired <配对目录> --output <新检查目录>`独立核目标/实测/初态/模拟PD及闭链，0新增物理步。当前入口只支持四个完整预检段，不支持未完成的正式/验证组，不是参数拟合。[本次实录结果](../../artifacts/pace-joint-capture/20261108-real-precheck-gpu-02/README.md)。

PACE采集准备：`precheck_pace_capture --output artifacts/pace-joint-capture/<新目录>`作三起点/三负载/四轴三阶段GPU筛查，`--continuous`为265mm三负载360秒不中断序列；`scripts.agent real2sim report_pace_precheck --run <结果> --output <新核验>`核目标/PD与边界报告，0新积分。实际C入口`check_joint_chirp`、`check_joint_capture`、`check_joint_capture_wire`分别核目标全过程、PD/接管/75几何姿态/实际任务包装、目标状态打包及缺帧拒绝；均用`--output <新JSON>`。同时跑旧`check_h7_leg_test_mode`、`check_h7_leg_capture`、`check_h7_validation_capture`和指定H7_RL_ros的`check_real2sim_huananhu --build-only`。有宿主C编译器才可声称C检查通过；无CC环境不能只用NumPy代替。实际串口吞吐/时序及动力须另验。[本轮状态](../../artifacts/pace-joint-capture/README.md)。

旧关节动态数据审计：`scripts.agent real2sim audit_joint_recording_data --output <新目录>`核原会话/CSV身份，分别检查1kHz控制与最多500Hz位置记录、所用窗事件序号/门控/反馈龄、拟合归档力矩和实测状态逐点一致，并统计力矩输入秩、速度导数及请求/反馈差。完整文件有缺口不自动等同选段缺口，反之也不把选段通过写成全会话完整；独立初速量化观察/尚未执行的零初速对照见[审计报告](../../artifacts/real2sim/h7-original-dynamic-data-audit-20261105-04/README.md)。0新物理步，不能据输入覆盖秩1断言已有轨迹必然拟合不了。

放开气弹簧规格的动态拟合：`scripts.agent.real2sim.fit_free_spring_joint_response --output <新目录>`只按旧original/wide同请求矩四角位置误差选完整候选，保留旧96池最佳原值，12×2配置允许负斜率和广范围推力/阻尼，slow/fast固定回归；数值600N夹限非厂家上限。核验继续用`scripts.agent real2sim report_static_constrained_joint_refit --experiment <完整自由参数结果> --output <新目录>`，不要求静态包络存在。更自由的`fit_empirical_joint_load --output <新目录>`用q/v/位移方向记忆的64状态基/腿、8配置逆负载种子及GPU自由回放；`scripts.agent real2sim audit_empirical_joint_load --experiment <该结果> --output <新JSON>`逐0.2ms复核经验施力、原请求矩和源身份。经验载荷允许供能，不据逆负载拟合或低反馈角误差宣称响应通过；禁止用于训练或真机而不经另行采纳/验证。[本轮有限搜索及负结果](../../artifacts/real2sim/h7-free-spring-joint-response-20261105-01/README.md)。

静态约束旧关节动态拟合：`scripts.agent.real2sim.refit_joint_from_static_sweep --static-fit <分方向静态report.json> --output <新目录> --population 16 --generations 2`冻结新静态两方向中线/半差，复用旧original/wide选优和slow/fast回归；只迁移已采用的闭链/限位响应，旧数据/报告不改。`scripts.agent real2sim probe_static_load_allocation --previous <该完整结果目录> --output <新目录>`对静态允许的压力偏置与滑杆/关节阻力分摊作18种有限假设。`scripts.agent real2sim report_static_constrained_joint_refit --experiment <完整结果> --output <新目录>`复核每个0.2ms提交力/阻力容量和输入矩、1ms逐轴指标及销点闭合，单候选/批量组合差单列；不得用静态0.51Nm误差冒充动态角度通过，不把参数更新称策略训练。[首阶段负结果与范围](../../artifacts/real2sim/h7-static-constrained-joint-refit-20261105-02/README.md)。

逐档静置报告：`scripts.agent real2sim analyze_static_point_collection --collections <采点目录...> --output <新目录>`核点NPZ哈希、模型/配置身份，按实际侧点筛选并按原始帧去重，输出同姿态重力/弹簧力臂报告。`scripts.agent real2sim fit_static_sweep_directions --fit <fit_static_spring_unbounded的report.json> --output <新目录>`排除未知初始方向，对单线、分方向两线、左右分方向四线做同轮交错留出；不能当独立重复或动态验证。`scripts.agent real2sim audit_static_sweep_capture --run <带usb/points/static-loads的本轮根目录> --output <新JSON>`复查所有有效静置窗口及闭链/势能导数/虚功，记录原始SHA；不声明全运动流无缺口或实测轴矩。[新轮58侧点结果](../../artifacts/real2sim/h7-static-calibration-restart-20261105-01/README.md)。

2026-11-05后续采样经用户改为“保留10mm拨轮，按真实腿长拟合”：`collect_static_leg_grid --actual-length --session <新步进USB会话> --output <新目录>`按每个稳定目标档保存左右实际长度，不再要求落在整数10mm网格；默认固定网格模式保留用于历史复现。`view_leg_capture_status --session <同会话> --viewer-port 8778 --point-status <采点目录/status.json>`显示当前目标两侧均已记录才允许提示换档。新增非网格长度接受检查后共11项候选过滤通过，现场5秒500帧两侧保存与页面提示核对成功。拨轮10mm目标变化不等同实长10mm；移动/停留不足5秒不作为合格点。

10mm静态采点：`collect_static_leg_grid --selfcheck-frames <冻结static-frames.npz> --output <新检查.json>`核候选5秒/10mm±2mm网格、连续序号、模式/故障/反馈龄/静置过滤；`--session <运行中USB记录> --output <新目录>`只观察后续数据，左右各自180～320mm按10mm记录，不接管USB、不发控制。拨轮单次10mm固件另用`check_h7_leg_test_mode`核实际C准备/步进/按住不重发/100ms回中/50mm/s平滑和保护，并运行`check_h7_validation_capture`、`check_h7_leg_capture`及两机build-only。类型4 bit7的新步进实录不得套旧连续速率反馈回放。[候选与范围](../interfaces/20261105-h7-leg-step10mm.md)。

静态弹簧无上限假设：`mjlab_training/.venv/bin/python -m scripts.agent real2sim fit_static_spring_unbounded --reports <冻结静置report.json> <另一份report.json> --output <新目录>`仅复用已验证同姿态重力/弹簧力臂，比较150N封顶、逐腿逐姿态不封顶、共享恒力及共享正斜率线性曲线；解析解与lstsq及投影正交残差核对，0物理积分。拟合/评分使用相同数据，不能当独立验证或直接改训练；只解释所测压缩区间。[放开150N后的结果](../../artifacts/real2sim/h7-static-spring-unbounded-20261105-01/README.md)。

当前静置受力：`mjlab_training/.venv/bin/python -m scripts.agent real2sim analyze_current_static_load --session <运行中USB记录> --output <新目录>`冻结最后32MiB完整行，筛≥1秒连续/新鲜/回中/姿态与力矩稳定片段，以现有模型虚功求重力/气弹簧折算力矩，再计算电机贡献的等效轴向力。0积分，不以其代替GPU动力学验收；外部接触状态须由操作者说明，单姿态不能唯一辨识摩擦/弹簧或校准轴矩。[新静置样本与独立导数核对](../../artifacts/real2sim/h7-current-static-load-20261105-01/README.md)。

摆腿/腿长诊断：`mjlab_training/.venv/bin/python -m scripts.agent.real2sim.analyze_tilt_length --session <USB记录目录> --output <新目录>`冻结正在录制流的完整行前缀并保存字节数/哈希，只读配对的新鲜关节角与板端腿长/腿角，比较前后角差、二维交点重算及固定角差的共同转动。0物理积分；记录有缺口时只报告已观察跨度，不宣称完整运动验收。真实中心距仍需独立测量，非零请求/策略6不能作为纯失能手摆。[本次结果](../../artifacts/real2sim/h7-tilt-length-20261105-01/README.md)。

多姿态静置组合负载：`scripts.agent real2sim analyze_leg_stationary_load --output <新目录>`只读3次既有架空记录，从100Hz镜像筛策略6/出力有效/拨轮回中/新鲜且≥.9s、位置跨度≤.003rad、报告速度≤.03rad/s的静置，沿闭链虚功核重力与弹簧力臂并给出假设静态支撑容量下的推力区间，0积分。近限位点不做条件曲线估计，零请求长腿初态单列对照；不能将条件最小残差解当实测气弹簧/摩擦或用静置辨识阻尼惯量。实际18段、180项区间/LP核对与假设边界见[静置负载分析](../../artifacts/real2sim/h7-stationary-load-20261105-01/README.md)。

共享闭链接入：`scripts.agent.real2sim.check_training_loop_integration --output <已准备before.json/before-source.xml/before-model.xml的新目录>`检查当前训练注册线/原生加载器、20,214标定姿态及前后各20环境3秒真实GPU接触；`--policy-only`另做冻结8000+2°、20例同初态GPU回归，之后用`mjlab.sh accept`评分。`scripts.agent real2sim audit_training_policy_geometry --experiment <运行目录> --output <新目录>`对保存策略姿态逐10ms复算闭链与限位，0积分，不漏报与2ms接触测试不同的精度范围。本次接触测试通过/20例策略无退化，但策略采样闭链峰值.10644mm略高.1mm；更硬候选.12086mm且一例策略退化，已拒绝。正式987尚未跑，不把20例诊断称完整验收；命令/已选版本/冻结来源见[接入记录](../../artifacts/shared_validation/closed-chain-training-integration-20261104-01/README.md)。

多轨迹响应联合拟合：`scripts.agent.real2sim.refine_leg_response_joint`为原生静/动阻力13维/侧，`refine_leg_response_elastic`为带预滑动15维/侧，均显式给`--references`、配对`--rc-inputs`、`--seed-parameters`及有限代数/种群。仅固定机身无接触可分侧选优，组合后必须重新单候选GPU复核。`scripts.agent real2sim select_leg_response_candidate --report-pairs <JSON> --output <新目录>`核相同实录/模型/输入长度，按两轨迹全窗双分支均权评分，0积分；`report_leg_response_joint --experiment <根目录> --runs <单候选GPU目录...> --output <新目录>`复算逐轴指标、原始输入/RC哈希、步前控制/弹簧、初载/闭链/耗散和受保护来源。最终保存用`fit_leg_response_gpu --sample-stride 1 --friction-law elastic`，1ms积分只在开始注入实测状态。位形衰减摩擦/单调分段负载仅为诊断候选，Dahl目标容量不等于实际阻力。当前正式核验一致、四轨迹响应门槛全未通过，不写共享训练。[完整参数和命令](../../artifacts/real2sim/h7-joint-response-fit-20261104-02/README.md)。

四关节响应重拟合核验：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent real2sim report_leg_response_refit --experiment artifacts/real2sim/h7-joint-response-refit-20261104-01 --output <新目录>`复算固定候选在宽幅/慢/快/原轨迹的逐轴误差，检查实录初态/插值、共享源与1366固件哈希、诊断推力公式和实际执行器夹限；0积分。`fit_leg_response_gpu`参数JSON可显式给`spring_reference_force_n`、`spring_stiffness_n_m`、`spring_force_limit_n`双侧数组，表示5mm压缩参考力+压缩增力，仅改变诊断副本并放宽其弹簧执行器允许范围。默认共享公式不变；厂家150N不等于150N最大力，实际曲线仍待核实。本次核验一致、响应验收失败，不写回训练。[结果与复现](../../artifacts/real2sim/h7-joint-response-refit-20261104-01/README.md)。

新版保护实录复查：`scripts.agent real2sim report_h7_boundary_return --session <完成会话> --decoded <正式解码> --start-board-s <投入后起点> --end-board-s <主动退出前终点> --output <新目录>`检查同id状态/请求配对、选段序号连续、bit6/许可/故障、反馈龄、轮零矩和40Nm，并按既有几何反算边界外轴向请求及初态返回/正常跨界返回。两端10ms仅用于完整配对和序号核对；未观察到正常跨界就明确未验证，不以初态恢复替代。只用请求推算力，不是独立轴力/轴矩；0物理积分。已录265.15秒无锁止，正常跨界因未发生仍缺测。[证据与复查命令](../../artifacts/real2sim/h7-leg-soft-boundary-20261104-01/README.md)。

腿长边界返回保护：`check_h7_leg_test_mode`覆盖实录330.1345mm跨界保留收回、两端抑制反方向力（含D项）、连续目标限幅/40Nm及原失能/故障/准备/初态流程；`check_h7_leg_capture`使用生产头文件并核类型4flags bit6。回放/批量反馈按bit6选择新边界返回或旧锁止，不给旧实录套新算法。`scripts.agent real2sim check_h7_boundary_replay --before <原GPU回放> --after <新代码重放> --output <新JSON>`核源/初态/实录输入/模型相同，直接请求逐位一致，自反馈输出按GPU数值容差比较，逐拍弹簧公式复算，不把输出当输入要求逐位相等。本次旧8秒新GPU16,000环境步、0拟合/NN/更新；不替代新保护的带动力验证。[构建、烧录、断动力检查及边界](../../artifacts/real2sim/h7-leg-soft-boundary-20261104-01/README.md)。

独立往返响应验证：`scripts.agent.real2sim.validate_leg_response_gpu --session <新USB会话> --decoded <正式解码目录> --frozen-candidate artifacts/real2sim/h7-response-validation-20261104-01 --window-start-board-s <静止起点板时> --duration-s <连续毫秒整数时长> --output <新目录>`。核候选/源哈希、会话晚于冻结且不同于拟合实录、两方向各≥1.5倍速度差、反馈龄<5ms、序号/输入覆盖，再做GPU同力矩/同目标双分支连续回放，反向不重置状态。固定门槛为各关节RMSE<3°、峰值<5°、末端<1°、闭链<.1mm；不足1°活动的轴另列弱激励，不认定全行程响应标定。`scripts.agent real2sim check_leg_response_validation --output <新JSON>`用原实录核8秒兼容/23秒前缀/截断拒绝与新速度协议；0物理积分。固件当前v3专项`scripts.agent real2sim check_h7_validation_capture --output <新JSON>`检查实际C打包与USB忙时/失败提交，不替代板端或动力验收。通用检查现有v2混合会话断言不兼容v3，不写成整套通过。[当前采集状态与完整命令](../../artifacts/real2sim/h7-response-validation-20261104-01/README.md)。

响应拟合候选：`scripts.agent.real2sim.fit_leg_response_gpu --reference <已校验stiff回放> --parameters <有限参数JSON列表> --fit-until-s 8 --feedback-validation --rc-inputs <已校验RC缓存> --output <新目录>`按候选并行GPU自由回放；仅初态注入，后续实测只评分。`--friction-law elastic`用于含正stiffness_nm_rad的预滑动候选，刚度0维仍原生摩擦；初载仅由静止初态和静态虚功投影确定，禁止自由机身或运动初态。armature_kg_m2须每批相同并重建全部模型常量。`replay_leg_test_gpu`加`--constraint-check stiff --response-parameters <候选JSON>`做1kHz双分支独立复查，支持阻力/预滑动/等效惯量，源XML/固件不改，reuse必须匹配完整参数。`extend_leg_response_inputs`冻结连续23秒同轨迹输入；`report_leg_response_alignment`复核输入/初态/允许模型差异、峰值/末端/额外保持、推力与预滑动状态/离散耗散，导出仅固定机身候选，0新积分。详见[完整命令及候选边界](../../artifacts/real2sim/h7-response-align-20261104-01/README.md)。

实测限位GPU回放：`scripts.agent.real2sim.replay_leg_test_gpu --session <原实录> --decoded <正式解码> --spring-model linear-damped --output <新目录>`按原快照做旧限位；加`--calibrated-model resources/robots/chuanliantui_new_1/mjlab/chuanliantui.xml`显式选择新限位，仅允许lf1/rf1 range改变，保留原数据哈希校验，原XML从model-versions冻结归档加载。`linear-damped`复用当前训练线性弹簧和50阻尼，旧`linear`仅弹性，默认constant为历史条件，命令须显式选定。GPU逐拍保存两膝实际约束反力；`scripts.agent real2sim compare_calibrated_leg_replays --before <旧目录> --after <新目录> --output <新目录>`核对仅限位改变、相同初态/输入/网格，逐拍复核共享弹簧力，输出四电机角误差和限位反力。比较0积分。[本次结果/复现与数值变形限制](../../artifacts/real2sim/h7-calibrated-limits-gpu-20261104-01/README.md)。

USB限位汇总与应用后静态检查：`scripts.agent real2sim calibrate_h7_joint_ranges --session <会话> --endpoint-reports <lf收/伸/收/伸、rf收/伸/收/伸八个目录> --reference-raw <已验证同映射8路原始字节> --output <新目录>`读取原会话XML快照，核对当前模型只允许膝范围变化，将全部有效姿态/参考向外取整0.01rad，交付候选、不写源文件。`scripts.agent real2sim check_h7_joint_limit_calibration --calibration <汇总目录> --firmware-source-manifest <已烧录来源清单> --output <新JSON>`要求源XML匹配候选，核对全部姿态、8端点重新解算、历史参考和固件来源。0物理积分；端点报告在仅两膝范围变化后可复算，其他几何或配置变化拒绝。[最终实测与完整命令](../../artifacts/real2sim/h7-joint-limits-20261104-01/calibration-final/README.md)。

八路USB端点报告：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent.real2sim.report_h7_joint_endpoint --session <USB标定会话> --mark-index <从1开始> --model-side lf或rf --output <新目录>`。`--model-side`仅按用户已确认的机器人自身侧别填写。检查标记前1.1秒≥90个完整主机解码样本、索引连续、位置跨度≤0.003rad及源XML/配置哈希，输出原始子集、位置/反馈矩统计、闭链角与髋轮投影距离；不将观察极值写入XML，不执行积分。侧别和机械到位需要现场确认，主机连续性不证明CAN序号/源年龄。[首端点和侧别说明](../../artifacts/real2sim/h7-joint-limits-20261104-01/short-endpoint-01/README.md)。

八通道USB真机姿态/限位观察：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent.real2sim.view_h7_joint_limits --port /dev/serial/by-id/<H7> --output <新目录> --viewer-port 8778`，先让VOFA断开串口。页面固定机身，仅映射四电机及静态求解闭链；勾选“记录活动范围”，选择端点并保持≥1秒后记录，每个收/伸端重复到达两次。导出的观察极值不是已标定机械限位，须人工核对实物与画面及端点覆盖；原8路无在线/接收年龄/序号/CRC，必须先验证反馈随手动摆腿更新。`--check-only --output <新检查目录>`验证8路分片/损坏重同步/非有限拒绝与原映射闭链，0硬件访问、0积分。[检查与当前运行证据](../../artifacts/real2sim/h7-joint-limits-20261104-01/live-initial-check.json)。

当前训练/正式sim2sim气弹簧一致性：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent fudan_ppo_walk check_spring_curve --output <新目录>`检查0～150N线性弹性项、90mm行程、10mm零位压缩量与保留的50N·s/m阻尼；覆盖NumPy、Torch CPU/CUDA、真实动作方法和原生模型执行器写入，但输入为合成状态，0积分/网络前向/优化器更新，不能作行为验收。[本次结果](../../artifacts/real2sim/side-training-linear-spring-20261104-01/README.md)。

腿部静态负载：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent.real2sim.check_leg_static_load --session <实录目录> --decoded <正式解码目录> --output <新目录>`自动取拨轮动作前8秒/后10秒的静止段，核对序号/门控/新鲜度/位置跨度，沿闭链可动方向投影重力和150N弹簧负载，并用势能、轴向长度导数及约束虚功复核。只做静态计算，0积分/网络前向/更新；等效弹簧力不等于已辨识物理参数。[实际结果与公式](../../artifacts/real2sim/h7-leg-capture-20261104/static-load-check-02/README.md)。

腿部闭链诊断在上述GPU入口附加`--constraint-check solver`或`--constraint-check stiff`：前者只收紧求解条件，后者在相同求解条件下另减小六个闭链连接的柔度，仅作用诊断副本；输出逐拍求解迭代数及连接点/弹簧端残差。`scripts.agent real2sim compare_leg_loop_replays --baseline <基线报告目录> --candidate <求解诊断目录> <柔度诊断目录> --output <新目录>`核对同初态/输入及XML允许差异，并生成比较报告，0新物理步。[本次执行结果与步数](../../artifacts/real2sim/h7-leg-capture-20261104/loop-constraint-comparison-01/README.md)。

腿部实录GPU限位诊断：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent.real2sim.replay_leg_test_gpu --session <实录目录> --decoded <正式解码目录> --output <新目录>`默认保留源限位；`--extend-knee-limits`仅在固定机身诊断副本把左膝上限0.12→0.15、右膝下限−0.12→−0.15rad，`--disable-knee-limits`则临时关闭两膝限位，两者互斥。均不改源XML/固件；新范围不是实测物理标定，`--reuse-replay`须匹配诊断选项及保存模型。[实际对照与步数](../../artifacts/real2sim/h7-leg-capture-20261104/knee-limit-comparison-01/README.md)。

H7遥控腿长只读记录：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent.real2sim.check_h7_leg_capture --output <新JSON>`检查合成流解码和缺配对拒绝；报告明确标注实际C助手是否得到主机运行检查。[采集准备与局限](../interfaces/20261103-leg-trajectory-capture-plan.md)。

H7_ros架空腿长专用模式：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent real2sim check_h7_leg_test_mode --output <新JSON>`，需要主机C编译器；实际遥控解码、求解和最终分发函数配替身验证准备流程、限矩、失联及出力门控，不代表整机调度或动力通过。

复旦延迟检查：`scripts.agent fudan_ppo_walk check_sim2sim_delays --output <新JSON>`检查独立sim2sim 4+4ms与训练2+2ms配置、实际PD/观测、复位和GPU入口；`check_disturbances`核队列CPU/CUDA边界。仅合成状态，不能当行为验收。[记录](../interfaces/20261103-fudan-measured-training-delays.md)。

复旦原并联模型零速诊断：`scripts.agent.fudan_ppo_walk.probe_reference_zero check --output <新目录>`仅核对原脚本观测/历史/动作和资产指纹；`run`须另获600秒授权，使用原默认ONNX和控制函数，Warp GPU物理，不与本仓串联策略混载。原场景在30cm平台上，窗口内用`scripts.agent fudan_ppo_walk report_reference_zero --recording <目录>`对已保存姿态核对支撑面、生成高度修正的派生记录，再用`scripts/mjlab.sh accept --task fudan_ppo_walk --recording <目录>/platform-relative --output <新评分目录>`统一评分。原世界坐标、原评分和视频保留；实际控制周期、证据及复现命令见[本次记录](../../artifacts/fudan_ppo_walk/fudan-original-parallel-zero-20261103/run/README.md)。

复旦显式v2保留续训：`check_preserve_v2 --checkpoint <原7000模型> --output <新JSON>`验证24项实际CPU/CUDA学习状态/RNG恢复、预检合同与采样拒绝、默认v3保留及真实循环7000→8000边界（采样/更新替代，0物理/NN/Adam）；`precheck --history-version v2 --viewer viser ...`才生成本次匹配的真实20环境预检。训练入口显式`--preserve-history-v2`，与`--migrate-history-v2`互斥。完成后`audit_resume_run`核对1000轮、v2→v2、源快照、16项日志与两Adam计数。[实际命令及授权](../../artifacts/fudan_ppo_walk/fudan-parking-resume7000-to8000-20261102/RUNNING.md)。

复旦停车诊断：`scripts.agent fudan_ppo_walk diagnose_parking --check-only`只检查替换倍率和作用行；动态入口须另获最多300秒预算，记录同初态原模型／停车前向真值／三轴真值三组，冻结权重。`report_parking --experiment <记录> --output <新报告目录>`仅离线CSV／绘图。`check_parking_commands --output <新JSON>`检查实际复位／步进中的10%保持＋10%停车采样、时间边界、关闭回退及保存恢复，物理／前向／更新0；[接口和命令](../interfaces/20261102-fudan-parking-commands.md)。

最终验收现统一为GPU、共用运动门槛及报告，见[统一GPU验收](../interfaces/20261102-unified-gpu-acceptance.md)。主线统一入口为`scripts/mjlab.sh accept --task <任务> --recording <GPU记录> --output <新目录>`；起立单列，旧CPU流程仅保留历史含义。

复旦当前最终验证仅GPU：[约定](../interfaces/20261102-fudan-gpu-validation.md)。`check_gpu_validation --migration artifacts/fudan_ppo_walk/fudan-gpu-only-validation-20261102 --output <新JSON>`检查默认GPU、拒绝CPU参数、几何预检及导出依赖，0物理/NN/更新。历史CPU只读报告不再提供动态入口。

复旦延迟／推扰开关：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_walk.check_disturbances --output <新JSON>`，覆盖实际PD前动作队列、传感槽位／Critic、局部复位、单拍推力、CPU/CUDA一致性、GPU夹具条件、checkpoint及预检条件核对；全部真实物理／网络前向／优化器更新为0。动态预检与行为另行验收，见[配置和时序](../interfaces/20261102-fudan-disturbance-switches.md)。

SuperMimic V13 r2已按实际更新数完成：从A700完整恢复后恰新增1500次actor Adam到A2200，无用户时长上限，不因摔倒或平衡丢失早停；精确封存A1200/A1700，训练结束后才串行评估。正式训练/完成审计、三次固定seed43/96例评估及pipeline均退出0；累计W9056/E/A/C各2200，新增W6000/E/A/C各1500、新399360/累计642048转移，学习循环4509.199秒/训练进程4522.847秒。A1200/A1700均存活0/96、平衡0/96，阶段128/384与112/384；A2200存活96/96、平衡仍0/96、384/384完整，数值异常均0。A2200前进vx −.493～−.492/MAE .992～.993m/s，后退vx −.684～−.683/MAE .183～.184m/s；停车水平mean .553～.589/peak .795～.850m/s、高度.303～.305m。末1秒每轮/总承重持续条件均96例失败，机身离地/姿态/角速度各0例失败；不能写成整段无接触。仅存活和部分跟踪恢复，平衡未恢复，不推断更多更新必然有效或无效。[r2实际命令、退出与结果](../../artifacts/supermimic/supermimic-v13-continuation-20261101-r2/README.md)。101生产源/算法/物理不改；固定入口及Recorder兼容副本恢复另存属于目录迁移维护，不作算法证据。

按任务选择正式入口；检查输出必须注明模型、配方和覆盖范围。旧实验的详细命令保留在[历史专项检查登记](script-check-reference.md)，脚本旧路径统一查[迁移表](../../scripts/agent/MIGRATION.md)。

## 环境与入口

- mjlab 使用 `scripts/mjlab.sh` 或 `mjlab_training/.venv/bin/python`。直接运行辅助模块前设置 `PYTHONPATH=mjlab_training/src`。
- Isaac 使用 `.env.local` 的 `WHEELLEGGED_PYTHON`；先导入 isaacgym 再导入 torch，不安装新依赖或混用 mjlab 环境，见[旧任务规则](isaac-legacy.md)。
- 仓库没有单元测试框架或 CI。下表是正式程序检查／行为测量入口，不统一称作单测。

统一入口见[命令对照表](../../scripts/agent/COMMANDS.md)。带 `scripts.agent` 的命令直接接在解释器的 `-m` 后，保留的 `任务.模块` 简写仍需加前缀 `scripts.agent.`。历史实验记录中的原入口与冻结源码配套。

| 范围 | 程序检查入口 | 行为验收与命令 |
|---|---|---|
| V13 v5非零延迟/随机化 | `supermimic.check_v13_v5_training_conditions --conditions delay_only或training`；`scripts.agent supermimic report_v13_v5_training_conditions` | 冻结双模型，真实PD FIFO和推力调度快照，0～10ms分桶、近零/虚响应及首回合失效记录；严格完整窗口复算、实际训练参数覆盖。0次更新，未覆盖活跃推力时必须注明 |
| V13 v5直接速度约束验证 | `scripts.agent supermimic check_v13_v5_direct_response`；`supermimic.score_v13_v5_repair_horizons` | 独立MuJoCo原生Jacobian核对真实LINK vx、终态积分/公开step等价、双精度数值梯度；固定数据/尺度比较10/80/240ms自由预测。检查0次更新，通过不代表控制恢复 |
| V13 v5真实轮响应与修正候选 | `supermimic.diagnose_v13_v5_response`；`supermimic.repair_v13_v5_response --check-only`；`supermimic.report_v13_v5_response_repair` | 同状态原生GPU正负轮动作10ms分支与预热/最终模型比较；真实配对监督、直接LINK速度响应、原回放约束、独立seed留出及冻结/梯度检查。实际修正须另获明确更新及时间预算，候选不自动部署；旧300次执行源码按SHA另存，不能用新版损失冒充旧结果 |
| V13 v5限额试训审计 | `scripts.agent supermimic audit_v13_v5_trial --run <本轮目录> --output <新JSON>`；`scripts.agent supermimic report_v13_v5_trial --experiment <本轮实验目录>` | 核对SM615初始化、4000世界预热隔离、实际策略300次上限、7项网络/优化器与课程/CPU RNG恢复、源码及96例初始/最终测量；CUDA RNG是否验证单列，不把恢复检查当行为通过 |
| V13动作与失败时序 | `scripts.agent supermimic audit_v13_action_failure_timing --output <新目录>` | 只读10模型各96例原始轨迹，哈希/首回合/100Hz去重核对，完整和统一时窗、左右轮/腿超限及失败前时序；不执行仿真，不据相关性确定阈值 |
| SuperMimic动作±3 | `scripts.agent supermimic check_supermimic_action_clamp --integration`；参数见[接口记录](../interfaces/20261101-supermimic-action-clamp.md) | 验证噪声后限幅、执行/回放/奖励/下一观测动作相等、想象梯度、非有限停止、ONNX及新旧保存恢复语义；零优化器更新，不代表行为改善 |
| SuperMimic想象状态夹紧 | `scripts.agent supermimic check_supermimic_imagination_clamp`；`scripts.agent supermimic check_supermimic_no_history --integration` | 检查本机XML限位、机体系速度边界、范围内恒等/超界梯度、非有限保留、仅想象调用及真实标签不变；零优化器更新，不代表行为改善 |
| SuperMimic稳定性配方核查 | `scripts.agent supermimic audit_supermimic_stability_controls` | 只读比较参考代码的状态夹紧、动作限幅和余弦调度；统计封存轨迹动作超界/关节限位和实际优化器学习率，不训练、不改配方 |
| SuperMimic单步终态 | `scripts.agent supermimic check_supermimic_control_endpoint`；`scripts.agent supermimic check_supermimic_no_history --integration` | 验证129→46、真实10ms终点监督/归一化、单端点路径、直接终态观测奖励、162维价值输入与有限反传；真实仿真5子步记录保持；零优化器更新 |
| SuperMimic航向无关输入 | `supermimic.check_supermimic_heading_inputs` | 对照参考47维特征、检查整体yaw/平移不变性、外力坐标、预测路径等变、四元数符号和梯度；同为129维的旧坐标合同也拒绝续训；零优化器更新 |
| SuperMimic无动作历史世界模型 | `scripts.agent supermimic check_supermimic_no_history`（可加`--integration`） | 验证129维输入、历史扰动/梯度独立、当前动作梯度、归一化、旧包拒绝/旧actor继承和新包往返；零优化器更新，不代表行为通过 |
| SuperMimic | `supermimic.check_chuanliantui_supermimic`、`supermimic.check_supermimic_alternating` | [配方与验证](../mjlab-chuanliantui-supermimic.md)；旧配方检查不能代替当前算法检查 |
| SuperMimic预测误差 | `supermimic.record_supermimic_physical_prediction`、`supermimic.score_supermimic_prediction_details` | 冻结策略采集24环境/seed55诊断，再离线测10/80/240ms运动、双腿几何、观测与奖励误差；参数零更新，不代替96例行为验收。历史对照输入由 `supermimic.score_supermimic_prediction` 生成 |
| SuperMimic预测进步对照 | `supermimic.compare_supermimic_prediction_progress` | A700/A1808/A2200在相同当前及历史窗口比较；整体误差统一用A2200归一化尺度，避免尺度变化造成虚假改善；零训练、零新仿真 |
| SuperMimic塌落诊断 | `supermimic.diagnose_v13_collapse`、`scripts.agent supermimic report_v13_collapse` | A4200/A5200估速器与控制网络交叉，`--parts-only`固定A5200估速、分别替换腿/轮动作；2秒、seed43/96例冻结诊断，同初态/物理逐项核对，不代替30秒行为验收 |
| SuperMimic轮动作方向诊断 | `supermimic.diagnose_v13_wheel_response`、`supermimic.report_v13_wheel_response` | A5200在0.2/0.4/0.6秒恢复原生GPU状态与PD历史，测左右轮两幅度正负扰动的10ms响应；以重复/原生基线误差筛选可判定样本，并核对自动微分方向；无训练，不代表完整240ms策略目标梯度 |
| SuperMimic左右轮输入核对 | `supermimic.check_v13_wheel_inputs` | 对已封存3×96状态检查141维输入的动作/历史/轮速槽、归一化、物理轴向及响应；CPU零训练，不把局部映射通过解释为全部训练分布或梯度正确 |
| SuperMimic错误响应机制 | `supermimic.diagnose_v13_wheel_response --history-only`、`supermimic.analyze_v13_response_mechanism` | 零延迟下固定物理状态/当前动作，仅改历史FIFO及模型上一拍动作；结合A4200/A5200同状态的速度/旋转贡献分解，保留噪声不明确样本，不等同完整策略损失归因 |
| SuperMimic历史数据分析 | `scripts.agent supermimic analyze_v13_history_data` | 只读原训练初始延迟分布、原源码与诊断录制；核对动作历史标签和相关性，明确缺少完整在线回放时不能追溯具体训练批次 |
| SuperMimic世界模型修正审计 | `supermimic.check_v13_world_repair --experiment <修正目录>` | 审计300次世界模型更新、冻结网络/归一化、训练数据哈希及独立验证门槛；审计通过不等于候选采纳或机器人行为恢复 |
| LQR／BC／SMP | `imitation.check_lqr_vmc`、`scripts.agent imitation check_bc`、`imitation.check_smp` | [teacher](../mjlab-lqr-vmc-teacher.md)、[BC](../mjlab-behavior-cloning.md)、[SMP](../mjlab-smp-prior.md) |
| 实采／CPU镜像 | `real2sim.check_real2sim_huananhu`，其他按 [real2sim目录](../../scripts/agent/real2sim/) | [实采命令](../commands/real2sim.md)、[sim2sim约定](sim2sim.md) |
| Isaac | [isaac目录](../../scripts/agent/isaac/)及原 `sim2sim/` 入口 | [训练→回放→sim2sim](../commands/isaac.md)；保留旧环境和接口限制 |

模型、参数和必需输入查表中任务文档；不要只凭模块名运行。`check` 有限数值检查、`--selfcheck` 形状检查和地面起立统计都不能单独代表行为通过。串联腿正式验收遵循[双轮平衡标准](../interfaces/chuanliantui-wheel-balance-acceptance-v2.md)，原成功样本任一失效即判退化。

2026-11-01确认[统一运动标准 v1](../interfaces/chuanliantui-motion-acceptance-v1.md)：前后速度平均绝对误差≤0.10 m/s、转向平均绝对误差≤0.10 rad/s、停车稳定阶段水平速度峰值≤0.05 m/s、稳定巡航及停车阶段俯仰绝对值峰值≤5°。起立暂不纳入本次统一。当前保留SuperMimic的共用运动判定；旧平地跟踪（对应旧训练线已清理）的0.30门槛不能代表新标准通过；刹停时限等完整协议仍待统一。

## 保留训练线的正式检查

```bash
export PYTHONPATH="$PWD/mjlab_training/src${PYTHONPATH:+:$PYTHONPATH}"
mjlab_training/.venv/bin/python -m scripts.agent.maintenance.check_retained_training
mjlab_training/.venv/bin/python -m scripts.agent.maintenance.check_script_layout
mjlab_training/.venv/bin/python -m scripts.agent.maintenance.check_script_merges
mjlab_training/.venv/bin/python -m scripts.agent.maintenance.check_script_entries
```

第一项检查五个旧task拒绝、普通PPO训练拒绝、⑥⑦⑧导入、共用环境源码／MuJoCo保护哈希、共用函数AST和实际删除清单。后续检查覆盖迁移表、内部导入、保存的SuperMimic预测／阶段指标、计数舍入与入口参数；均不训练、不推进物理，不证明行为通过。

统一运动复算：`python -m scripts.agent.motion.assess --measurement <SuperMimic测量目录> --output <新结果.json>`；算术检查用`--selfcheck`。原stand_v2专属审计入口随任务清理删除。完整范围见[保留线清理记录](../maintenance/20261101-retain-678-review.md)。

复旦PPO新增正式入口：`scripts.agent.fudan_ppo_walk.check`（静态几何/接口/梯度路由，0物理步/0优化器更新）、`check_scoring`（合成轨迹评分）、`precheck --viewer viser`（20环境可视物理预检）、`probe`（并行规模）、`evaluate [gpu]`、`score`、`render`。物理入口均计本轮3600秒，命令及门槛见[规格](../mjlab-fudan-ppo-walk.md)，程序检查通过不能代表行为通过。

复旦v2正式零物理入口：`scripts.agent fudan_ppo_walk check_reset_geometry`（含float32写回）与`check_reset_v2`（真实控制流/替代物理、计划热步1次但实际0）；`check_initialization`当时指向后者，当前默认检查已升history v3。动态20环境预检尚未运行，见[交付](../../artifacts/fudan_ppo_walk/fudan-reset-v2-20261101/README.md)。

复旦验收v2（独立于reset/history版本）：`fudan_ppo_walk.check_scoring_v2 --output <新JSON>`合成70项边界与拒绝检查；`score_v2 --recording <既有目录> --output <新JSON>`；`scripts.agent fudan_ppo_walk compare_scoring_v2 --before <6000录制> --after <7000录制> --height030 <可选另列录制> --protected-source-manifest <本次源SHA清单> --output <新目录>`。只读既有记录，无物理/策略前向/优化器更新，不代表新行为或实机验收；[独立协议](../interfaces/20261102-fudan-walk-acceptance-v2.md)。

复旦history v3正式零物理入口：`fudan_ppo_walk.check_history_v3 --output <新JSON>`（当前27项真实输入/复位/CLI控制流，替代后端，无NN前向）；`check_history_migration --checkpoint <7000模型> --baseline-source <修改前fudan_ppo_walk目录> --output <新JSON>`（CPU/CUDA模型/两Adam/学习率/RNG/计数，受限显式v2→v3迁入及拒绝检查，0更新/0前向）。当前`check_initialization`指向v3；历史`check_reset_v2`仍可验证旧语义。无物理夹具不批准真实预检或训练，详见[接口](../interfaces/20261102-fudan-history-rollback-v3.md)。

复旦原生sim2sim只读对照：`scripts.agent fudan_ppo_walk compare_native_replay --experiment <配对录制目录> --gpu-score <GPU-v2分数> --output <新JSON>`核对同15例/初态并列指标；`scripts.agent fudan_ppo_walk compare_native_video --experiment <配对目录> --output <新目录>`只处理已编码GPU/CPU视频帧，0物理/0NN/0网格渲染。`check_scoring_v2`增至71项，补不完整数值终止的标志保留检查，不改门槛。[本次实际两组15例及预算](../../artifacts/fudan_ppo_walk/fudan-sim2sim-7000-h030-20261102/README.md)。

复旦后退起步只读分析：`fudan_ppo_walk.diagnose_reverse_startup --experiment <既有原生配对目录> --output <新目录>`核对旧轨迹/源码哈希、倾斜与触地先后、姿态罚饱和及CPU/GPU forward/力记录相位；不导入策略或推进物理，不以时间先后代替唯一因果证明。[此次结果](../../artifacts/fudan_ppo_walk/fudan-sim2sim-7000-h030-20261102/reverse-startup-analysis-r3/README.md)。

复旦历史刷新时序诊断的动态入口`probe_refresh_timing`、`check_refresh_probe`、`audit_refresh_repeat`已随CPU后端撤销；原源码保存在[清理前快照](../../artifacts/fudan_ppo_walk/fudan-gpu-only-validation-20261102/before/)，只读`report_refresh_probe`与[原结果](../../artifacts/fudan_ppo_walk/fudan-refresh-timing-7000-20261102/README.md)保留。

复旦估速只读核查：`scripts.agent fudan_ppo_walk diagnose_estimator --experiment <既有refresh探针目录> --output <新目录>`检查7000归档的标签/倍率/真实storage随机批配对、初始速度可观测性、25维打包及125维v3重建；复用已保存预测，不执行模型前向或新物理。[证据](../../artifacts/fudan_ppo_walk/fudan-refresh-timing-7000-20261102/estimator-analysis-r2/README.md)。

复旦估速输入归因：`fudan_ppo_walk.attribute_estimator_inputs --check-only`做12项分组/替换/线性与交互归因合成检查，0物理/NN；`--budget <新窗口JSON> --output <新结果目录>`从原7000归档构造冻结encoder，仅对既有历史做同CPU复算和7组128子集离线替换，禁止复用过期窗口；`--report-only <已有实验根目录>`只读预测绘图，0新增NN。归因解释网络输出差，不能代替新物理闭环因果实验。[此次结果](../../artifacts/fudan_ppo_walk/fudan-estimator-input-cause-7000-20261102/README.md)。

复旦CPU/GPU分叉追溯：`fudan_ppo_walk.diagnose_engine_divergence --experiment <已有refresh探针目录> --output <新目录>`只读取5条状态/动作/实际力矩记录及7000封存弹簧公式，加载mjb仅取关节/选项元数据；核对初态、同GPU动作、早期转移与GPU重复性，0物理步/0NN/0更新。不以相位未对齐的接触力判断先触地，不代表完成同状态单步物理干预。[本次结果](../../artifacts/fudan_ppo_walk/fudan-engine-divergence-7000-20261102/README.md)。

复旦历史同状态单2ms动态入口`probe_single_step`已撤销，原源码见[清理前快照](../../artifacts/fudan_ppo_walk/fudan-gpu-only-validation-20261102/before/)；`report_single_step`仍可只读已有记录，0新增物理/NN。[历史结果](../../artifacts/fudan_ppo_walk/fudan-single-step-7000-20261102/report-final/README.md)保持，不作为当前CPU入口。

统一验收正式程序检查：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent.motion.check_acceptance --baseline artifacts/shared_validation/unified-gpu-acceptance-20261102 --output <新JSON>`，核对四项边界、CPU拒绝、丢样本/缺字段、任务适配及同初态退化否决，0物理/NN/更新。Isaac仅检查新增GPU守卫AST，未运行旧环境动态。旧评分v2检查仍单独保留。
复旦8000停车积分：`fudan_ppo_walk.check_parking_integral --output <新目录>/checks.json`做门控/20ms均值/限幅/局部复位/非有限/真实v2历史推进、135归档初态替代恢复、严格差值留证、步后反馈时序及失败报告的无物理检查；`run_parking_integral --output <同目录>`仅在当次授权内执行135条GPU三分支、统一评分和三份并排视频。默认关闭，不加功能CLI，不训练；单一600秒及360秒回放硬截止，具体反馈相位、固定窗口和边界见[独立协议](../interfaces/20261103-fudan-parking-integral.md)。

复旦结构整理正式入口：`PYTHONPATH=mjlab_training/src mjlab_training/.venv/bin/python -m scripts.agent.fudan_ppo_walk.check_structure_suite --output <新检查目录>`。外层禁止真实物理环境构造、积分及Adam更新；覆盖注册链路、配置消费者、迁移前后逐值比较、冻结8000模型、PPO梯度/顺序、两优化器恢复、v2/v3/预算/日志、积分r2及GPU入口。源迁移用明确哈希链核对，不能关闭来源校验；[说明与证据](../maintenance/20261103-fudan-structure-alignment.md)。
复旦当前选用8000-v2＋停车+2°：`scripts.agent fudan_ppo_walk check_selected_policy --output <新JSON>`核对47工况时序、与已执行探针逐值一致、默认/显式模型路由与哈希/积分条件拒绝，0物理/NN/更新。默认GPU评估省略`--checkpoint`才应用选用配方；[接口记录](../interfaces/20261103-fudan-selected-pitch2.md)。


## 2027 机器人移植检查

`PYTHONPATH=mjlab_training/src:. mjlab_training/.venv/bin/python -m scripts.agent.wheelleg_2027.check_migration --output <新JSON>` 核对53个环境文件迁移、函数体等价、旧导入身份和旧行走模型加载。

`PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.wheelleg_2027.check --output <新目录>` 用真实注册入口创建20个GPU环境，执行至少200策略步、检查闭链/气弹簧/有限状态和网络参数序列化，0优化器更新。`--viewer viser --steps 2000 --port 8097` 可视检查。参数和训练/TensorBoard命令见 [2027训练说明](../mjlab-2027-wheelleg.md)。
