# A0/DR100 3000轮 Jetson 行走部署

2026-12-05已部署，操作员完成约100.3秒普通RL测试。实际日志模型编号3000，所选测试段故障为0；现场主观效果未评分，不作为完整行为验收。

## 身份与来源

- 来源：训练仓`origin/26_wheelleg`提交`53c0bd5e1f77bc521023fe0f7f750e7798dae8f0`，`exports/fudan_ppo_walk/20261205_a0_dr100_model3000_v3`。
- PT SHA：`b96304ec2ee8e7f24cb85af3d75d42f3e021a9bc95c782f74cab75246b327bb6`。
- ONNX SHA：`5ec19942a4aaf8231ac62a0ab88abd9f44ad333a9c7f333969f643040a7ed2ea`。
- 实际源文件、引擎和二进制身份见[部署记录](deployment-manifest.json)，原始交付接口见[interface](model/interface.json)。

仅替换WALK模型和日志模型编号。候选源码由实机当时的`jump-dual-stage`复制，`deployment/`保留本次实际构建源码，区别于旁边`policy6838-stage`中尚未上线的本地修改。

## 验证

新设备上生成FP32无TF32引擎。256组参考向量最大误差约2.8610e-6，通过atol2e-5/rtol1e-5；核心协议/会话/热步/历史检查及伪串口22回包通过。证据在[verification](verification)。

H7没有因本次换模重新烧录。PD20/1、策略100Hz、PD200Hz、标定、髋±40N·m量程和最终门控保持；训练模拟延迟未人为加入硬件。Jump5200和原落地状态机原样保留，之前本地“首次>35N锁定落地”修改未随本轮上线。本轮未做Jump物理验收；原Jump引擎仍有设备型号兼容提示。

## 实机入口与回退

远端：`/home/imca/rl-ynzz_33/walk-a0dr100-3000-stage/`。
正式服务：`jetson-rl-external-4000.service`，历史服务名称不代表当前模型轮次。systemd新增覆盖文件`zz-walk-a0dr100-model3000.conf`，指向本目录的`run-model3000.sh`，实际二进制为`build/jetson_rl`。

新日志前缀`a0dr100-model3000-external`。继续检查时从当前进程`--log-dir`定位，按文件偏移增量读取。完整原始测试记录的板端区间为`1076244123～1176549130 us`，末个推理请求延至`1176550142 us`。

需要回退时先确认H7失能且请求力矩为0，再只移除本轮新增覆盖文件并重启同一服务；旧`jump-model.conf`和6838模型没有覆盖：

```bash
sudo rm -- /etc/systemd/system/jetson-rl-external-4000.service.d/zz-walk-a0dr100-model3000.conf
sudo systemctl daemon-reload
sudo systemctl restart jetson-rl-external-4000.service
```

不在投入RL时执行服务切换。本轮未专门重启整机验证冷启动；新覆盖文件为持久配置。
