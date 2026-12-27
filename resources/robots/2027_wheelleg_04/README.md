# 2027 轮腿与 04 固定云台组合模型

模型标识为 `2027_wheelleg_04`。本目录可独立加载几何和刚体参数。原任务 `2027_wheelleg_walk` 仍读取原模型。独立行走任务为 [2027_wheelleg_04_walk](../../../docs/mjlab-2027-wheelleg.md#04-固定云台独立行走任务)。下方装配检查不生成训练所需的预检报告。

- [MuJoCo 闭链模型](mjlab/wheelleg_2027_04.xml) 包含 2027 原有四条腿部约束、两条气弹簧约束、六个电机与两个内部滑杆执行器，保留原 IMU 和关节方向。
- [主 URDF](urdf/wheelleg_2027_04.urdf) 保留前后支链。[串联派生 URDF](urdf/wheelleg_2027_04_train.urdf) 固定后支链。两个 URDF 都不单列气弹簧筒杆。动力学检查使用 XML。
- `base_link → yaw → yaw-p` 沿用 04 导出零位。两个云台件随车身运动，保留各自的质量、重心、惯量和碰撞网格。两份 URDF 使用 fixed，XML 不给它们设置关节或电机。
- 04.zip 的 SHA-256 为 `efc63e021601e5314b2429cc2fcdfc59f3fa02e16a0379df4fb65407bb73bcab`。仅取车身和两个云台件。车身、俯仰件分别简化到 197568、197541 面，保持包围盒尺寸。偏航件保留原始 58458 面。其余 23 个网格来自 2027 原件。
- **质量属性暂用 04 导出值。** 车身 12.424408 kg，云台 3.236026 kg。原始日志报告车身零件未全部加载，车身三轴惯量明显偏低。需按同一装配范围复核材料、重心和重心处惯量，排除漏件和重复计重。没有使用网格体积推算质量。

## 运行与检查

在仓库根目录运行。复跑时使用新的输出目录。

```bash
mjlab_training/.venv/bin/python scripts/agent/real2sim/promote_model.py --robot 2027_wheelleg_04 --slot active_mjcf --assert-active resources/robots/2027_wheelleg_04/mjlab/wheelleg_2027_04.xml
PYTHONPATH=mjlab_training/src:. MUJOCO_GL=egl mjlab_training/.venv/bin/python -m scripts.agent.wheelleg_2027.check_04 --output artifacts/2027_wheelleg/04-fixed-check-02
```

[model_04.py](../../../mjlab_training/src/ct_mjlab/envs/2027_wheelleg/model_04.py) 的 `Wheelleg04Env` 调用原 2027 复位求解器、轮轴端直接力矩、实测气弹簧收伸查表和左髋阻力。表格与控制器仍从原 2027 目录读取。只在 MuJoCo 中打开 XML 可查看装配，未运行 Python 控制器时不会自动施加查表助力。XML 全零关节角也不同于闭链复位姿态。

[检查脚本](../../../scripts/agent/wheelleg_2027/check_04.py) 对比两套腿部几何、惯量、限位、约束、执行器和网格，验证固定云台、初始闭合误差和离地间隙，再以 20 个标称 GPU 环境运行 200 个零动作策略步。检查只覆盖加载、复位、有限状态和助力输出。未验收平衡或行走，未训练策略。

| 同一复位姿态 | 原 2027 | 组合 04 |
|---|---:|---:|
| XML 总质量 (kg) | 13.507921 | 19.761354 |
| 重心离地高度 (mm) | 248.33 | 301.60 |
| 轮轴离地高度 (mm) | 61.95 | 61.95 |

[接口记录](../../../docs/interfaces/20261226-wheelleg-04-fixed.md) · [仿真资产记录](../../../docs/model-deliveries/20261226-wheelleg-04-fixed.md)
