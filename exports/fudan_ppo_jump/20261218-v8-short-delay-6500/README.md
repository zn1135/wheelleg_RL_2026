# Jump v8 6500 · 老车 40 N·m 候选

仅供接 Walk 4400 的平地直跳保护绳对照首测准备。**未通过统一 GPU 验收，未上板，未放行。** 保留 Jump 5500 回退。转向、移动、越杆不在首测范围。见 [交付记录](MODEL-HANDOFF.md)。

## 接口

- `policy.onnx` 为 FP32、opset 17、固定批量 1。编码器读取 `obs_history[1,125]`，输出 3 维特征，与 `obs[1,25]` 拼接后由动作网络输出 `actions[1,6]`。图内不含历史维护、动作映射、PD 或切模。
- 当前帧及历史帧的前进速度、偏航角速度、高度分别按 Jump 的 [3, 0.25, 5] 和 Walk 的 [2, 0.25, 5] 缩放。若从 Walk 已编码帧转换，仅将速度项乘 1.5 一次。平地 Jump 对照高度 0.26 m 编为 1.30。五帧由旧到新，先截到 ±100，初始化重复同一帧，不在实机叠加仿真噪声。
- 两个 PT 的控制参数、时序和复位契约逐项一致。仿真积分、PD、策略周期分别为 1、5、10 ms。腿 PD 20/1，轮 PD 0.1/0，四髋限矩保持 ±40 N·m。纯延迟区间是训练随机化参数，不能在宿主额外插入延迟。有效轮支撑确认后 200 ms 切回 Walk 是对照协议，实际宿主时序待确认。
- [interface.json](interface.json) 记录模型身份、完整配方与两轮数值结果。参考 BIN 为小端 float32，输入每行 25 个当前值接 125 个历史值，输出每行 6 个动作，共 256 行。N11 单独校验，未打包实测原始数据。

## 本地复核

在包内执行 `sha256sum --strict -c SHA256SUMS`。独立复导出时从训练仓根目录运行以下命令，输出须为新目录。需要原始 N11 trial.npz 和配套 Walk 正式包。

```bash
export PYTHONPATH=mjlab_training/src:. PYTHONDONTWRITEBYTECODE=1
mjlab_training/.venv/bin/python exports/fudan_ppo_jump/20261218-v8-short-delay-6500/export_jump6500.py \
  logs/mjlab/fudan_ppo_jump/20261217_v8_short_delay_resume5500_to6500_l40/model_final.pt \
  logs/mjlab/fudan_ppo_walk/20261210_walk_lowh_wheeldr_resume4000_to5000_01/model_4400.pt \
  "${NEW_OUTPUT:?请指定新目录}"
```

## Jetson 离线复验（待确认）

由部署负责人在停用动力输出的空闲窗口执行。板端需已有支持 convert、vectors 和 --sha 的离线 jetson_rl、指定虚拟环境及足够空间。路径用绝对路径，不含空格。下列命令从包内运行，连接信息仅通过本机 SSH 别名指定。

```bash
bash stage-and-verify.sh "$SSH_ALIAS" "$NEW_STAGE" "$OFFLINE_CLI" "$BOARD_REPO"
```

脚本只新建独立目录，不打开串口或切换生产服务。核对板端 `export-check.json`、引擎哈希、256 组动作误差、P95 和最坏耗时。旧转换器可能沿用旧 PT 标签，验证器在核对模型、引擎、精度及加载契约后更新独立副本标签，原标签保留在回执。引擎须使用 FP32_no_TF32。切模、历史、超时、回退和控制周期另行联调，负责人确认前不进行带动力试验。
