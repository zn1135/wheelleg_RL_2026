# PACE 论文流程与闭环拟合方法

原文已收录为[本地 PDF](papers/Bjelonic_PACE_2509.06342v2.pdf)，固定版本为 arXiv:2509.06342v2。

论文为 Filip Bjelonic、Fabian Tischhauser、Marco Hutter 的 *Towards bridging the gap: Systematic sim-to-real transfer for diverse legged robots*。本文按 arXiv v2 整理，核心是用真机关节轨迹校准仿真，再在校准后的仿真中训练运动策略。文末附本仓库 DM8009P 闭链腿的对应关系。[论文全文](https://arxiv.org/html/2509.06342v2)

## 1. 整体流程

```mermaid
flowchart TD
    A[准备机器人几何和质量模型] --> B[固定机身，腿部悬空]
    B --> C[真机 PD 跟踪扫频目标，记录编码器角度]
    C --> D[仿真重放同一目标，使用相同 PD 增益]
    D --> E[比较仿真角度与真机角度]
    E --> F[CMA-ES 联合搜索动力学参数]
    F --> D
    F --> G[冻结参数，换轨迹或 PD 增益验证]
    G --> H[在校准后的仿真中训练运动策略]
    H --> I[真机部署并验证行走表现]
```

其中 PD 是根据位置误差和速度反馈计算电机力矩的控制器。CMA-ES 是反复尝试多组参数、围绕低误差组合继续搜索的优化算法。[论文 §2](https://arxiv.org/html/2509.06342v2#S2)

## 2. 真机采集

固定机身，使腿部自由摆动。生成扫频位置目标，让关节由慢到快往复运动。机身固定和悬空条件可减少接触力、机身运动对辨识的干扰。

整机典型记录长 20～40 秒，日志与底层控制为 400 Hz。实际扫频范围按结构承受能力选择，论文给出的整机上限包括 ANYmal 约 2 Hz、TYTAN 约 8 Hz。单执行器台架另用 0.1～10 Hz、2.5 kHz 记录，复现时须按实验平台核对。[论文 §2.1、§3.1.1、§3.2.1](https://arxiv.org/html/2509.06342v2#S2.SS1)

| 数据 | 用途 |
|---|---|
| 时间和关节顺序 | 对齐采样、目标和仿真关节 |
| 每拍目标角度 | 重放时送给仿真控制器 |
| 编码器实际角度 | 初始化和计算轨迹误差 |
| PD 增益、限幅、控制周期、固件模式 | 在仿真中复现控制过程 |
| 速度滤波、基座姿态等配置 | 核对两边控制和受力条件 |

检查时先画目标角和反馈角。慢摆与快摆应形成可辨认的响应，关节顺序、单位、采样周期均需一致。记录中影响力矩的速度滤波，也应在回放中复现。[论文 §2.4](https://arxiv.org/html/2509.06342v2#S2.SS4)

## 3. 拟合时的控制器怎样工作

真机和仿真都运行 PD，接收同一条目标角度序列。两边分别使用各自的位置和速度反馈计算力矩。

```mermaid
flowchart LR
    R[同一条目标角度序列] --> P1[真机 PD]
    R --> P2[仿真 PD]
    P1 --> L1[真实腿]
    L1 --> Q1[编码器位置和速度]
    Q1 --> P1
    P2 --> L2[仿真腿]
    L2 --> Q2[仿真位置和速度]
    Q2 --> P2
    Q1 --> E[角度轨迹评分]
    Q2 --> E
```

简化控制公式为

$$
\tau=\operatorname{clip}\left(K_p(q_{\mathrm{target}}-q)-K_d\dot q,\;-\tau_{\max},\;\tau_{\max}\right).
$$

拟合期间固定 PD 增益。仿真收到目标后自行运动，误差由模型响应产生。论文指出，同时任意缩放惯量、阻尼和 PD 增益可能保持相同轨迹，因此固定控制器有助于确定参数。[论文 §2.2](https://arxiv.org/html/2509.06342v2#S2.SS2)

## 4. 搜索哪些参数

| 参数 | 大白话解释 | 主要观察现象 |
|---|---|---|
| 每关节附加惯量 | 改变关节转速有多费力 | 加减速响应、频率变化后的摆幅和相位 |
| 每关节黏性阻尼 | 随转速增大的阻力 | 摆幅衰减、响应时序 |
| 每关节库仑摩擦 | 转动时随方向改变符号的阻力 | 低速、换向和小幅运动 |
| 每关节角度偏置 | 编码器坐标与有效关节坐标的偏差 | 持续的角度差 |
| 全局延迟 | 控制链路整体晚了多久 | 随频率变化的相位滞后 |

论文整机采用每关节四项加一个全局延迟，12 关节共 49 项。拟合值属于等效模型参数，会吸收固件补偿与部分建模误差。力矩、转速饱和按已知限制实现。关节柔性、连杆弹性等被列为后续工作。[论文 §2.2、§5–6](https://arxiv.org/html/2509.06342v2#S2.SS2)

## 5. 怎样给候选参数评分

1. 每个并行仿真设置一组候选参数，初始化姿态并清空控制缓存。
2. 逐拍送入记录的目标角度，仿真 PD 使用自身反馈计算力矩。
3. 把仿真角度转换到记录的编码器坐标，逐拍比较真实角度。
4. 对全部采样点累加角度平方误差，CMA-ES 据此更新下一批候选。

论文的评分可写成

$$
L(p)=\frac{1}{T}\sum_{k=1}^{T}\sum_{j=1}^{n}
\left(q^{\mathrm{sim,encoder}}_{k,j}(p)-q^{\mathrm{real}}_{k,j}\right)^2.
$$

这个分数同时受角度偏置、摆幅和时序影响。选出候选后，还应画原始轨迹、分频段摆幅比和相位差，检查误差具体来自哪里。[论文公式 3–4](https://arxiv.org/html/2509.06342v2#S2.SS2)

## 6. 冻结参数后验证

TYTAN 使用 P/D=60/2 的记录拟合，再用 145/5 的记录验证。MINIMAL 还采用新的随机阶跃目标，检查同一组参数能否解释另一种动作。判断时看原始轨迹的摆幅、峰值时刻及保持位置是否同时接近真机。[论文图 15](https://arxiv.org/html/2509.06342v2#A0.F15) · [论文图 20](https://arxiv.org/html/2509.06342v2#A0.F20)

验证后，将辨识参数带入运动策略训练环境。论文再通过真机行走、速度跟踪和其他动态动作检验迁移效果。[论文 §2.3、§4.2](https://arxiv.org/html/2509.06342v2#S2.SS3)

## 7. 公开代码怎么读

下面链接固定在核对过的提交 `7ad0f45db5ed01103543ddc25a812fef61a998ab`。

| 文件 | 阅读重点 |
|---|---|
| `scripts/pace/fit.py` | 加载 `time`、`des_dof_pos`、`dof_pos`，核对关节顺序，逐拍送目标并评分 |
| `optim/cma_es.py` | `update_simulator()` 写入候选参数，`tell()` 累加误差，`evolve()` 更新搜索分布 |
| `utils/pace_actuator.py` | 角度偏置如何进入 PD、指令延迟和力矩延迟怎样实现 |
| `scripts/pace/plot_trajectory.py` | 检查拟合后的轨迹和参数 |

`tell()` 使用的是 `sim_dof_pos - real_dof_pos - bias`，与执行器采用的偏置符号保持一致。当前 ANYmal 示例支持 61 参数，将静摩擦和动摩擦分开估计，也保留论文 49 参数模式；当前默认使用指令延迟。复现时记录版本和延迟模式。[拟合入口](https://github.com/leggedrobotics/pace-sim2real/blob/7ad0f45db5ed01103543ddc25a812fef61a998ab/scripts/pace/fit.py) · [优化器](https://github.com/leggedrobotics/pace-sim2real/blob/7ad0f45db5ed01103543ddc25a812fef61a998ab/source/pace_sim2real/pace_sim2real/optim/cma_es.py) · [执行器](https://github.com/leggedrobotics/pace-sim2real/blob/7ad0f45db5ed01103543ddc25a812fef61a998ab/source/pace_sim2real/pace_sim2real/utils/pace_actuator.py) · [ANYmal 示例说明](https://pace.filipbjelonic.com/examples/anymal/)

## 8. 对应本仓库 DM8009P 闭链腿

这里是项目适配建议。先完成左右气弹簧力—长度标定和安装几何核对，再用同目标、同 PD 的完整闭链模型识别关节响应。

1. 同步记录四个真实主动轴的目标角、反馈角、反馈角速度、PD 参数、最终请求力矩和驱动器反馈力矩，并保留板端时间及反馈年龄。电机编号按本次机器映射核对。
2. MuJoCo 保留五连杆、气弹簧和固定基座，从实测初态开始，用自身反馈闭环回放目标。
3. 联合拟合关节响应参数，观察四轴角误差以及左右腿长、腿倾角，检查闭链耦合造成的影响。
4. 冻结候选，用相近初始姿态下的另一段幅频记录验证，再扩展到不同姿态。

采集字段见 [PACE 关节采集接口](interfaces/20261108-pace-joint-capture.md)。仓库另有 [纯力矩回放约定](ai/chuanliantui-wheel-joint-sysid-handoff.md)，该入口用已发送力矩驱动，执行时须按所选入口核对输入和控制方式。

真机原始数据与处理脚本由作者发布在 ETH 数据仓库。[PACE 数据集说明](https://filipbjelonic.com/publication/pace_dataset) · [ETH 数据入口](https://doi.org/10.3929/ethz-c-000783505)
