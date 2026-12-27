# 串联腿 SuperMimic 直连仿真接口

2026-12-27，Codex 训练侧记录。机器人 chuanliantui_new_1，任务 supermimic_walk6000，17.1 kg 串联闭链老车。用户与独立复查待确认，H7 负责人待确认。没有更新 H7、Jetson 控制程序或实车部署包。

训练仓 [wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026)，分支 26_wheelleg，工作区基线 c9cb50b04b075827454ffdf594a0dee98489992e。实跑使用未提交快照，认 [172 项输入哈希](../../artifacts/supermimic/20261227-jetson-course-01/verified-source/source.sha256)，清单摘要 14de2258ef06ba6e9661ce30b3fc57ab6e2213bd1ac2e1f637ec6bd159d3069e。部署仓版本和实机执行顺序未经本次复核。

## 从旧版到直连

| 项目 | [旧版](20261227-supermimic-course.md) | 新版 |
|---|---|---|
| 接口 | walk6000-supermimic-course-v1，推理低位补偿版另有 brake-v1 | walk6000-supermimic-course-direct-v2，训练和回放都保留入选版的低位制动 |
| 模型 | PyTorch 策略，全地形单网络 | PyTorch float32，结构、输入与输出顺序不变。完整存档含三网与 Adam，推理文件不含优化器，不交付 ONNX |
| 周期 | 积分、PD、策略分别为 1、5、10 ms | 周期不变。六路动作从请求到首次 PD 统一等待 5 ms。原轮动作队列为 15 ms，髋指令绕过该队列 |
| 力矩响应 | 前后髋等待 7.218 / 11.485 ms，时间常数 13.129 / 11.454 ms | 前后髋等待 1.36 / 1.48 ms，名义时间常数 9.28 / 12.21 ms，每次训练复位分别在 8.8～9.5 / 10.5～13 ms 内采样，同组左右共享。轮端 PD 后仍有 2.713 ms 分数延迟 |
| 传感器 | 统一回看 3 ms | 按 IMU、左前、左后、右前、右后、左轮、右轮排序，固定回放依次为 1、5、5、4、4、1、1 ms。训练按每拍完整组合抽样。记录中的 sensor_delay_ms 为七个分量，direct_can.sensor_delay_ms 是分配缓冲时用的最大回看长度 |
| 预测 | 当前动作只允许前髋影响当拍 | 直连六路均可影响本拍物理终态。髋关节位置和速度读取的是新出力之前的数据，仍屏蔽本拍动作 |
| 复位与终止 | 跨回合清动作、历史及接触计数，首次失败即截断 | 规则不变。更换时序后重建仿真和回放。终止帧参与学习，不跨到下一回合，禁止从失败帧开始想象 |

[历次观测与坐标约定](20261226-supermimic-walk6000-height-start.md)继续适用。25 维帧中 0～2 为机身角速度乘 0.25，3～5 为投影重力，6～8 为前速、绕机体竖轴偏航角速度和机高，缩放 2、0.25、5。9～12 为四髋相对默认角，13～18 为关节速度乘 0.05，19～24 为上次动作。控制器用前 19 项及自身记忆计算动作，内部历史五帧。直行沿机身前向，旧版镜像、默认角、速度回绕、指令整形和跳跃触发不变。无新增网络可见的地形或真值。

六轴顺序为左前髋、左后髋、左轮、右前髋、右后髋、右轮。腿动作限 ±6 乘 0.5 rad，轮限 ±15 乘 10 rad/s。髋 PD 20/1，轮 0.1/0，请求矩限制 40 / 3.9 N·m。机械底座仍由[辨识配置](../../mjlab_training/configs/chuanliantui_sysid.json)和原始 XML 安装。保留原弹簧、关节摩擦与电机保护。新增[直连观测](../../mjlab_training/src/ct_mjlab/supermimic_walk6000/direct_can.py)只适用于本次适配，训练噪声不加到指令、历史动作或评分真值。

## 核对与兼容

- [分组记录与传感器频数](../../artifacts/supermimic/20261227-oldcar-dr-evidence-01/methods.md)供仿真对照。力矩反馈包含回传影响，未经独立轴矩标定。
- [G4 逐毫秒检查](../../artifacts/supermimic/20261227-jetson-course-01/g4/direct.json)和 [4096 环境预检](../../artifacts/supermimic/20261227-jetson-course-01/g4/pre.json)核对六轴延时、复位隔离、观测和梯度。旧接口权重仍走原时序，不得将直连时间常数直接写到其他任务的模型配置。
- [模型与复测](../model-deliveries/20261227-supermimic-direct-can.md)。实机对齐、硬件停止保护、H7 核对和操作人确认均未完成。禁止把仿真成绩当作实车验收。
