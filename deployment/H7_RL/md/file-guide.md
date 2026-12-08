# H7_RL 旧车总览

本文为入口摘要，参数、布局和启用路径以当前源码及本次构建身份为准。旧试验详见[历史入口](sysid-change-map.md)，不要将旧“当前”段落当现行配置。

## 控制链与源码入口

- [freertos.c](../Core/Src/freertos.c)：创建任务与节拍。
- [task_comm.c](../imcalib/task/task_comm.c)：通信状态与反馈发布；[task_imu.c](../imcalib/task/task_imu.c)：IMU。
- [task_actuation.c](../imcalib/task/task_actuation.c)：执行拍快照、策略、候选计算和统一输出。
- [control_compute.c](../imcalib/task/control/control_compute.c)、[control_output.c](../imcalib/task/control/control_output.c)：控制计算和最终出力许可。
- [machine_config.c](../imcalib/config/machine_config.c)及[.h](../imcalib/config/machine_config.h)：机型参数/周期/开关。几何见[leg_solver.c](../imcalib/Algorithm/estimation/leg_solver.c)，LQR见Algorithm/lqr，RL见Algorithm/rl，自起等动作见Algorithm/process。
- [rc_command.c](../imcalib/task/service/rc_command.c)：拨杆唯一解码点；测试前查当前分支，不沿用另一车模式。

## Jetson和诊断

RL策略由Jetson推理，H7负责反馈/观测、动作校验、板端执行和最终许可。当前模型契约、观测维数、动作期限先查[jetson_protocol.h](../imcalib/common/inc/jetson_protocol.h)、[jetson_usb.c](../USB_DEVICE/App/jetson_usb.c)和本次模型元数据，旧RL35/39/其他模型说明仅历史。

Jetson工具在tools/jetson，部署入口在RL_Jetson_Nona；不要默认读模型日志或整套部署文档。JRL2实控日志与旧H7LAT/H7OUT专用采集不能混用。

VOFA入口[vofa_debug.c](../imcalib/task/service/vofa_debug.c)，布局版本/通道以当前启用赋值为准，旧文档曾记录5013。排查先核零基索引、单位和实际烧录版本；不把此车数据按新车6117解读。旧摆速SYSID模块已删除，当前[PACE2辨识](../imcalib/task/control/system_identification/pace2_suspended.c)为高频正式8段补采：四轴正扫1.5→5Hz、反扫5→1.5Hz，峰值均0.20rad；左中右上自动准备至0.255m，左杆前推逐段启动，P20/D1叠加腿长PD2200/25、2ms更新，每段30s。无额外20Nm门槛，四髋仍固定±40Nm；协议布局2026120606，实际幅值另行记录。本仓本次同步不重复烧录；已有板端及实录证据按来源版本记录，操作/交接见[PACE2接入说明](../../../docs/interfaces/20261208-oldcar-h7-jetson-deployment-sync.md#pace2辨识)。

## 构建与验证边界

EIDE入口[.eide/eide.yml](../.eide/eide.yml)，Keil入口[uvprojx](../MDK-ARM/CtrBoard-H7_ALL.uvprojx)，CubeMX入口[.ioc](../CtrBoard-H7_ALL.ioc)。工具链及链接地址查当前配置；独立构建用匹配参数，不能把历史HEX当本次结果。

本次从独立部署仓c673414同步旧车源码，代码与模型按来源核对；仅适配仓内规则及交接链接，不改控制实现，不追加烧录、训练或实车验收。来源实测和本次文件核对分别见[同步记录](../../../docs/interfaces/20261208-oldcar-h7-jetson-deployment-sync.md)。历史H7_RL_ros与独立Jetson快照保留，不能混用其固件身份或测试结果。

## 阅读预算

默认只读共享流程、公共规则和本文。遇到具体模块再读对应C/H及必要专题；历史按sysid-change-map入口检索。总览只维护当前职责/入口/未完成项，不追加逐次测试流水账。

## 两车通信与范围约定

旧车DM反馈离线门槛为200ms，DJI及CAN RX/TX看门狗仍为100ms；CAN恢复实现两车一致。全策略CAN恢复态均不因健康告警直接撤力，髋/轮电机总线确认DEAD保留CAN故障，共用判定位于control_fault.c。PACE2沿用200ms反馈过期口径，逐拍记录实际反馈龄；发送失败锁止并保留失败段。最大目标腿长0.33m仅为控制命令范围；几何解算、PACE2和导出不设置该实测腿长上限门控。可解且其他独立保护成立时，不因实际腿长大于0.33m否定几何或撤力；不使用未经实机确认的训练XML膝角范围作为PACE2启动或撤力门控，保留数学有效性、0.14m下界及其他独立保护。USB临时枚举/发送计数已移除。

DM驱动状态码8~E须连续100ms才确认为故障，正常帧立即清计时；待确认期间只沿用此前已确认使能，未使能电机不冒充使能。下档/离线条件不延长。新机日志valid_mask的bit8~23保留LF/LR/RF/RR各4位原始状态码，不改变低位有效/稳定标志。

四髋固定输出红线：所有策略/纯力矩驱动/CAN提交统一±40Nm，MACHINE_DM_OUTPUT_LIMIT_NM=40，dm_trq_clamp同源；禁止调大或调小这个上限，调PID/采集模式也不例外。MIT协议编码/反馈解码均为±40Nm，与电机内部配置相同。后续检查必须执行tools/check_dm_torque_limit.py，并核对最终日志/编码帧；历史50Nm记录仅作历史不可恢复。

2026-11-27作者确认：电机内部协议一直为±40Nm，此前软件±54Nm刻度错误；历史原始日志保留并另附刻度勘误，反馈矩/逆解力乘40/54才是协议一致值，请求矩需按当次实际编码复核。不得将历史错误刻度恢复。
