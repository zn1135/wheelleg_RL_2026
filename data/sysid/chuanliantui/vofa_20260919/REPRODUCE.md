# 系统辨识数据包

从仓库根目录归档的文件在 [original/](original/)。[日常分析脚本](../../../../scripts/agent/real2sim/analyze_chuanliantui_vofa_sysid.py)默认读取这里的中文文件名。[包内脚本](tools/analyze_chuanliantui_vofa_sysid.py)默认读取 [raw/](raw/) 中的英文副本。下表各行的两份文件内容逐字节一致。

| 交接原件 | 数据包副本 |
| --- | --- |
| [髋关节.csv](original/髋关节.csv) | [hip_vofa.csv](raw/hip_vofa.csv) |
| [轮关节.csv](original/轮关节.csv) | [wheel_vofa.csv](raw/wheel_vofa.csv) |
| [髋关节说明](original/hip-test-vofa.md) | [包内髋关节说明](docs/hip-test-vofa.md) |
| [轮关节说明](original/wheel-test-vofa.md) | [包内轮关节说明](docs/wheel-test-vofa.md) |

**同一组输入存在两种左右标注。** 包内脚本把轮电流通道 2、3 和轮速通道 6、7 按左、右解读，日常脚本按右、左解读。髋关节跟踪统计里，包内脚本将 `q_lf0` 标为左，日常脚本标为右。此差异在归档前已存在。复现这里的历史结果用包内脚本，不能直接混合两版按侧统计。

从仓库根目录复算，把 `<新目录>` 换成未使用的目录名。两个脚本都要显式传入 `--output-dir` 才能避免覆盖本目录的结果。

```bash
/home/zn/miniforge3/envs/wheellegged_py38/bin/python \
  data/sysid/chuanliantui/vofa_20260919/tools/analyze_chuanliantui_vofa_sysid.py \
  --hip-csv data/sysid/chuanliantui/vofa_20260919/raw/hip_vofa.csv \
  --wheel-csv data/sysid/chuanliantui/vofa_20260919/raw/wheel_vofa.csv \
  --output-dir 'artifacts/real2sim/<新目录>'
```

`hip_trajectory_replay.csv` 是闭链腿 real2sim 的参考、实测和下发力矩时间序列；MuJoCo 回放还需复刻固件控制律。该控制律说明文件未随本批资料提供，故不在本数据包内。
