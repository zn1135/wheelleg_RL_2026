# 旧车部署同步检查

来源为部署仓c673414，正式入口沿用deployment/H7_RL，复制的嵌套.git已移出代码目录，独立旧Jetson快照恢复保留。控制源码和模型保持来源字节，仅4份部署说明适配仓内入口；两份缺失文件为CMake对象缓存。

- [文件对应、白空格例外与模型—日志映射](source-copy-summary.json)
- [PACE2导出器6项检查](pace2-export-check.txt)
- [旧车40Nm静态链路检查](oldcar-dm40-check.txt) / [新车同项检查记录](newcar-dm40-check.txt)
- [部署同步与实测边界](../../../docs/interfaces/20261208-oldcar-h7-jetson-deployment-sync.md)
- [最新4000模型+原始日志入口](../../../deployment/H7_RL/rl_model_logs/25obs-6action-pd200-4000rounds-sysid-antishake10hz-20261208/README.md)

全量diff空白检查报告导入源码已有的行尾空格等，均属于与c673414字节一致的文件，未为消除告警格式化厂商或生成代码。CRLF按原字节保留并显式识别，新增手写说明未发现该类问题。未重新编译固件、烧录、训练或进行新的受载实机验收；原有数值/通信和实录证据按原版本记录。未追加SHA256扫描。
