# A-A v20 · Jetson 直连 v55 接入复核

**红灯。仅完成离线适配，未更新车辆、未执行带动力测试。** 2026-12-22，训练侧复核。Jetson、H7 负责人和现场验证均待确认。持续推杆自动判停尚未在仿真或实机验证，目标操作为松摇杆停车。附件 v55 的首次碰沿定时锁零与目标操作有差异。

## 版本与适用范围

- 训练仓 [zn1135/wheelleg_RL_2026](https://github.com/zn1135/wheelleg_RL_2026/commit/c7b8ccdc73897ad02e6595e2040dc4a65bc2a5c0)，26_wheelleg，c7b8ccdc73897ad02e6595e2040dc4a65bc2a5c0。模型包 4/4 通过，ONNX SHA-256 为 `213269b33d0c7c5041dcec2ba223b4a2269c30b3469b7e9cbd367580af40242c`。附件 model/ 五文件逐字节相同。保留已有本地差异，本次新增文件见下文，未提交。
- [交付记录](../model-deliveries/20261221-aa-v20-unified-d430-v1.md) · [轴序、单位、预处理与控制接口](20261221-aa-v20-unified-d430-v1.md) · [机器契约](../../exports/fudan_ppo_step_d430/20261221_aa_v20_unified_d430_v1/interface.json)。契约仍为 `aa-v20-unified-d430-physical25-state229-v1`，无模型、PD、限位或硬件改动。
- 旧串联腿车。附件 `Step_AA_v20_v55_3e5cd129_4runs.zip` 的 SHA-256 为 `80c3613dd723b4db76d1521fca6643e1c20307ba8a848b8984ff345bc4e93f02`。启动记录显示直连 v55，Step profile 3 指向 aa-v20.engine，配套 Walk 5400。部署分支据附件为 codex/jetson-direct、基于 e28239c 且有未提交差异。完整 SHA、仓库 URL、引擎内容和当前在用版本待核对。没有 Walk 4400 或 Down 800 实车切换证据。
- 当前仓库的 jetson_rl 是旧 JRL2 快照。新增 [C++17 适配头](../../deployment/jetson_direct/aa_v20_step.hpp) 面向 v55 的 exp02_live.hpp。尚未合入外部部署工程。附件缺少主调用点、PolicyInput 完整定义、引擎及异常处置全链路。

## 接入位置和未完成项

1. 在实际 Step 命令生成处先核对 `step_handoff.hpp`。快照在首次碰沿后继续推进 300 ms 再锁零，且 Step 内强制 yaw=0。不得用这个内部零速充当松杆。目标版本需让有效摇杆指令决定停车和恢复，保留原通信有效性、执行许可、超时和异常撤许可。若自动锁零还在，不能按本次方案放行。
2. 在策略线程原 Live 调用点用同一个 `direct::control::AaV20Step<Legacy,Vision>` 实例包住各档位，保留原 Legacy 路由。传入已核对的统一模型引擎。每拍由上层独立提供同一请求的链路有效位、有效停车意图及未缩放物理指令。失联、超时或输入异常必须走故障处理，禁止把异常转成零动作或沿用旧动作。下例仅展示参数绑定。

   ```cpp
   // 仅初始化一次，50 ms 沿用 v55，不延长原超时。
   direct::control::AaV20Step<Legacy, Vision> route(legacy, vision, 50000000);
   // 每 10 ms 调用，异常沿用原控制器撤许可路径。
   auto action = route.infer(input, {link_valid, valid_stop, cmd_vx, cmd_yaw},
                             read_frame, monotonic_clock_ns);
   ```
3. 在图外仅当 `valid_stop && abs(cmd_vx)<1e-4 && abs(cmd_yaw)<1e-4` 时遮挡最新帧副本，单位 m/s、rad/s。非停车等待用正常图，任一项达到阈值或仅转向均恢复最新有效帧。停车、相机保持拍持续回传完整 h_out。失联或帧过期时禁止调用或使用输出，故障后按原流程撤许可并退出重入。
4. 使用 FP32、opset 17、batch 1，obs[1,25] 裁剪 ±100，depth[1,1,27,48]，h_in/h_out[1,1,229]，action[1,6]。GRU 0:128、四帧旧观测 128:228、有效位 228。新回合和重进清零 229 维与上一动作，首拍由图内补齐五帧。禁止灌入 Walk 历史。平地、一级和 A-A 同一模型，禁止用来下台。下台只允许已核对的 Down 800。后台采流不中断，入档等待准备时间后采集的新帧。
5. D430 原生 848×480 Z16 @30 Hz，无遮板、激光功率 120、自动曝光。按实际比例转换米制 Z，左 7% 置零，最近邻像素中心缩采，0.25 至 2.50 m 闭区间按 (Z−0.25)/2.25 归一化，其余置零。实车配置、USB 3.2 连接速度和重连记录待确认。

## 离线数值与链路

|检查|结果|范围|
|---|---|---|
|256 组单步|动作 1.549721e-5，状态 8.940697e-7|本机 x86_64 ORT 1.26 CPU|
|256 步递推|动作 1.478195e-5，状态 1.907349e-6|同上，两组 NaN/Inf 均 0|
|C++17 适配和 v55 三个头文件|等待双零、停车、阈值相等、转向恢复、重入、断链、图过期、跳拍、非有限输出、返回旧路由均通过|模拟控制类型和引擎，仅验证软件分支|
|实际 ONNX 串接 C++ 调用链|256 拍逐拍核对深度、上一动作、完整状态和历史，通过|模拟时钟、命令和帧，使用真实 CPU ORT，未测板端时序|
|Jetson ORT / 实际 TensorRT 引擎对拍|待确认|附件不含板端输出和引擎|
|H7、Jetson 复查及带动力测试|待确认|本次无设备连接|

[离线对拍脚本](../../scripts/agent/fudan_ppo_step/check_aa_v20_ort.py) 仅需已有 NumPy 和 ONNX Runtime，无训练依赖。下列命令从仓库或离线包根目录执行，解释器须指向既有可用环境。JSON 须保留设备标识和执行后端。脚本验证 ORT CPU，不能替代实际上车的 TensorRT 引擎独立对拍。

```bash
pkg=exports/fudan_ppo_step_d430/20261221_aa_v20_unified_d430_v1
(cd "$pkg" && sha256sum -c SHA256SUMS) &&
mjlab_training/.venv/bin/python -B scripts/agent/fudan_ppo_step/check_aa_v20_ort.py "$pkg"
```

[适配检查](../../scripts/agent/fudan_ppo_step/check_aa_v20_step.cpp) 应搭配[冻结的 v55 测试头和对拍程序](../../scripts/agent/fudan_ppo_step/fixtures/aa_v20_v55/)。其中 `control_types.hpp` 只模拟缺失字段，不可覆盖车辆头文件。附件原始日志不随工具包分发。

2026-12-27 复核时，v55 要求拍号连续，跳过一拍的序号 15 应被拒绝。部署仓 `codex/jetson-direct` 基线 `5804223576363cd79cb7ee4820504983a4b5fc2a` 的 `exp02.hpp` 允许序号递增且不连续，不能用该版替代本测试的 v55 头文件。当前车端行为需部署侧另核。下列离线命令使用同一份 v1 模型，已核对 256 拍输入、动作和状态。

```bash
set -eu
fixture=scripts/agent/fudan_ppo_step/fixtures/aa_v20_v55
pkg=exports/fudan_ppo_step_d430/20261221_aa_v20_unified_d430_v1
out=$(mktemp -d)
for src in scripts/agent/fudan_ppo_step/check_aa_v20_step.cpp "$fixture/bridge.cpp"; do
    "${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -fno-fast-math -Ideployment/jetson_direct -I"$fixture/include" "$src" -o "$out/$(basename "$src" .cpp)"
done
"$out/check_aa_v20_step"
mjlab_training/.venv/bin/python -B "$fixture/bridge.py" "$pkg" "$out/bridge"
```

## 四段日志独立复算

按请求时间对齐返回，用 valid 和 accepted 同时为真筛选。频率按首末时间之差除以间隔数取倒数。最大返回时延按有效请求至结果收到统计。相机频率按帧到达时间计算。

|段|有效 / 返回|请求 Hz|最慢有效返回 ms|D430 Hz|最大间隔 ms|漏帧 / 遮挡前全零帧|
|---|---:|---:|---:|---:|---:|---:|
|1|615/615|100.0000|4.014|29.9931|33.98|0 / 3|
|2|174/185|99.9994|3.006|29.4465|66.70|1 / 0|
|3|872/872|100.0000|2.998|29.9929|34.18|0 / 12|
|4|182/182|100.0001|3.005|29.9923|33.48|0 / 0|

- 合计 1843/1854 次有效接受。第 2 段帧号 4376→4378，1740.00 ms 首次无效，1741.01 ms 撤许可，1842.01 ms 出现故障。首次无效推理开始时距上一帧到达 48.935 ms，缺真实采集时间与绑定帧号，不能证明超过 50 ms，也不能凭漏帧认定 USB 掉线。11 次连续无效与快照中的故障锁定相符。控制记录未见 RC 失效或所查 CAN/传输异常。不能认定全程稳定。
- 第 1、3 段分别在碰沿后约 300 ms 锁零。第 3 段锁零标志出现时 rc_ch1 仍为 653。第 4 段没有前进指令。缺台面接触、现场视频和干预标注，不能将四段当成四次上台，不能核定成功率。原始全零图与停车主动遮挡必须分开统计。
- 优先断动力记录每拍 request、实际绑定帧号、采集/到达/使用时间、命令有效位、原始杆量、遮挡标志和首个异常码。复现第 2 段，确认正常采流无意外撤许可，注入超时能撤许可且不误判停车。核对板端 256 组动作与状态最大绝对误差均小于 1e-4，无非有限数，实际策略、相机、USB 和人工松杆恢复经两侧复核后另行评审。
- 放行后保护绳顺序为平地推杆、松杆和恢复，正对 200 mm 一级，最后 A-A 双轮稳进内台后松杆。未放行时不执行。回退应成套恢复原模型、程序、路由与状态初始化。
