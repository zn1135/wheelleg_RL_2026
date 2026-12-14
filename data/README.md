# 实测数据索引

## 串联腿关节测试 · 2026 年 9 月 19 日

| 测试 | 原始数据 | 通道说明 |
| --- | --- | --- |
| 髋关节 | [髋关节.csv](sysid/chuanliantui/vofa_20260919/original/髋关节.csv) | [32 通道说明](sysid/chuanliantui/vofa_20260919/original/hip-test-vofa.md) |
| 轮关节 | [轮关节.csv](sysid/chuanliantui/vofa_20260919/original/轮关节.csv) | [前 10 通道说明](sysid/chuanliantui/vofa_20260919/original/wheel-test-vofa.md) |

**复核历史结果请用包内脚本。** 日常脚本和包内脚本对左右关节的标注相反，归档前已有这一差异。例子见[输入文件对应关系与复现方法](sysid/chuanliantui/vofa_20260919/REPRODUCE.md)。对照实车前需核实采集当天的通道顺序。

[查看历史结果](sysid/chuanliantui/vofa_20260919/README.md) · [包内脚本](sysid/chuanliantui/vofa_20260919/tools/analyze_chuanliantui_vofa_sysid.py) · [日常分析脚本](../scripts/agent/real2sim/analyze_chuanliantui_vofa_sysid.py)

## 2027 轮腿机器人气弹簧标定 · 2026 年 11 月 26 日

20 次双腿同步试验，每次左右各一份 CSV。仓库不再保存原始 ZIP。若要复算，需另行提供原始交接包给[交接包分析脚本](../scripts/agent/wheelleg_2027/analyze_spring_handoff.py)，再用[原始日志分析](../scripts/agent/wheelleg_2027/spring_measurements.py)读取新报告。

[查看当时的统计结果](../artifacts/2027_wheelleg/20261126-real-parameter-load/summary.csv) · [训练使用的参数表](../resources/robots/2027_wheelleg/mjlab/gas_spring_lookup.json) · [接入说明](../docs/mjlab-2027-wheelleg.md)

参数表中的 `source_archive_sha256` 与交接包的校验值一致，可用它确认文件版本。

其他实机记录按实验查找，见 [Word 报告与实验资料](../docs/word/README.md)和[实验目录](../artifacts/README.md)。
