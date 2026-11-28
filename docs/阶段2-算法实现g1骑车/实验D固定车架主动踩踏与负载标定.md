# 实验D固定车架主动踩踏与负载标定

最新结果：GPU台架冒烟通过，附加阻尼0.1首轮1M训练未形成有效踩踏。训练对比、CPU保持姿态对照与后续建议见[台架1M结果与规划引导](实验D固定台架1M结果与规划引导.md)。已接入[采样规划教师原型](实验D采样规划教师与数据采集.md)，GPU闭环待验证。

日期：2026-11-22。D的新主线为：固定车架主动踩踏 → 有侧倾支撑的零速起步 → 撤侧倾支撑 → 撤辅助奖励。原D v1/v2移动支撑实验、配置及结果均保留。

## 台架实现与物理边界

独立配置：`configs/rl/bicycle_d_stationary_trainer_ppo.json`。

- 在已验证的椭圆接触模型上加载原GPU无连接参考，严格校验其指纹后，单独构建台架模型。原参考资产不变。
- 保留车架自由根关节，通过世界—车架weld约束固定车架。MuJoCo的约束有有限柔度，不能称为数学上零位移；CPU 1秒测试要求位移小于0.2 mm。
- 仅取消两轮与地面的接触：移除对应显式接触对，并排除world与轮体的自动接触。保留车座、车把、踏板等人车接触，机器人骨盆和手脚没有连接约束。
- 曲柄、两踏板平台、轮轴、转向仍能转动，原单向粘性飞轮保留。没有曲柄/车轮主动助力；阶段1也不施加额外侧倾支撑力矩，车架约束承担支撑。
- 仅在`crank_spin`添加被动阻尼，`tau=-b*omega`，功率`-b*omega²<=0`。左右`pedal_spin`轴承阻尼不改。配置记录的是**附加**阻尼，基础曲柄阻尼0.01仍在。
- 初始车架使用接受参考的固定姿态，不随机yaw/roll；整车、机器人和所有转动关节零初速。35维全身动作和207维观测不变，未增加阶段标志，也未冻结上肢。

当前默认附加阻尼0.1 N·m·s/rad是轻负载探索起点，**不是已标定的真实骑行阻力**。建议候选0.1、0.3、0.6、1.0，先做短试验；0可以作为无附加负载对照。通过`train_rider --trainer-damping VALUE`指定，实际值写入新运行的配置。

阶段1保持课程时钟0，不自动撤台架。车速主奖励关闭，存活奖励仍为0。正转权重2、正向脚踏功率权重2；接触/抓握/区域权重6/4/2不变。其系数改为`0.25+0.75*clip(crank_speed/reference,0,1)`，静止时允许学习接触，正转后解锁全额接触奖励。理想静止接触奖励率3、目标转速接触奖励率12；不会再要求固定车架达到2 m/s。静止依然可能形成局部最优，因此验收必须看净圈数、转速、脚踏正功与接触时序，不能只看回报或20秒存活。

## 为什么测接触力矩和耗散功率两个量

新GPU探针在控制步末读取实际Warp接触力，不用原生CPU重新解算GPU接触力。每帧保存前后轮法向力、轴心总接触力矩、滚动接触力矩、轮轴被动功率、飞轮被动功率。轮轴总力矩包含`r×F+M`，其中牵引和加速的作用不能全部当作耗散。

负载分析选择首回合中时间>=0.5秒、速度>=0.25 m/s、|加速度|<=0.5 m/s²、|roll|<0.15 rad、|转向|<0.1 rad、两轮均有>1 N载荷、轮缘速度与车速差<0.2 m/s、曲柄电机功率为0的样本；D记录还排除非零侧倾支撑力矩。按0.5 m/s速度区间输出p10/p50/p90。无合格样本时输出count=0，不能据此给出阻尼。

分析包括滚动转矩在轮轴自转自由度上的功率、轮轴被动功率和实际飞轮耗散，不能视为全部接触耗散：没有包含切向打滑、法向碰撞损失、人形关节损失和完整子步能量账本。大转向、倾倒和明显打滑均被过滤。采样是控制步末端，不能用冲击峰值直接定负载。

### 当前已有证据

| 来源 | 速度区间 | 样本数 | 耗散功率p50 | 固定目标转速下的等效阻尼p10/p50/p90 |
| --- | --- | --- | --- | --- |
| 已有GPU椭圆5ms接触载荷滑行台架，仅滚动功率 | 1.75–2.25 m/s | 10 | 12.49 W | 0.977 / 1.000 / 1.029 N·m·s/rad |
| 新完整人车原生CPU保持关节目标滑行，滚动+轴承+飞轮功率 | 1.75–2.25 m/s | 41 | 12.92 W | 0.989 / 1.022 / 1.049 N·m·s/rad |
| 新完整人车GPU保持关节目标滑行，滚动+轴承+飞轮功率 | 1.75–2.25 m/s | 4949 | 13.07 W | 0.979 / 1.027 / 1.060 N·m·s/rad |

GPU来源为`output/phase2/c_coasting_solver_candidates_gpu/results.json`中的`elliptic_wheel_friction_5ms`。简化载荷台架不是完整人车策略骑行数据。CPU来源为`output/phase2/d_road_load_native_hold`，保持原始关节目标，从2 m/s滑行，无曲柄电机和侧倾支撑；它也不是学会骑行的策略。完整人车GPU诊断已完成，原始记录为`output/phase2/d_road_load_gpu_hold`；它同样是无平衡控制的滑行诊断，不是策略训练。

对应分析：`output/phase2/d_trainer_load_from_gpu_coast/results.json`、`output/phase2/d_trainer_load_from_native_road/results.json`、`output/phase2/d_trainer_load_from_gpu_road/results.json`。

### 2026-11-22：完整人车GPU测量复核

128个首回合全部记录完成，约1.94～1.96秒侧倒，平均1.954秒；没有物理失败报告，保存的首回合状态及载荷均为有限数，曲柄辅助系数和电机功率始终为0。控制器为`hold`、没有学习和侧倾支撑，因此0%的20秒存活率不用于判断D踩踏训练成败。当前尚无固定台架训练运行。

从12636个有效首回合帧中筛出4965个载荷样本；4949个落在1.75～2.25 m/s分箱，实际覆盖约1.750～1.952 m/s、0.50～1.48秒，其余16个略低于1.75 m/s。128个环境都贡献了样本，但初始工况接近，帧与帧也相关，不能把4949解释为独立试验次数或把分位数解释为置信区间。

| 近2 m/s合格样本指标 | p10 | p50 | p90 |
| --- | --- | --- | --- |
| 滚动+轮轴轴承+实际飞轮损耗（W） | 12.06 | 13.07 | 13.57 |
| 无滑差名义曲柄阻力矩（N·m） | 3.63 | 3.80 | 3.93 |
| 在名义目标3.7037 rad/s下的道路等效阻尼（N·m·s/rad） | 0.979 | 1.027 | 1.060 |
| 考虑当前粘性飞轮的稳态所需曲柄转速估计（rad/s） | 5.13 | 5.32 | 5.44 |
| 上述稳态工况的负载等效阻尼估计（N·m·s/rad） | 0.698 | 0.714 | 0.731 |

损耗分项中位数：滚动12.13 W、轮轴轴承0.93 W、实际飞轮0 W。飞轮为0是当前滑行时单向传动脱开；带载主动驱动时的飞轮滑差损耗约7.24 W为解析估计，未在本轮直接测到。上表最后两行也均为基于测量外部载荷的稳态模型估计，不是机器人已经踩出的转速或实测曲柄力矩。

GPU损耗中位数比CPU的12.92 W高约1.10%，两者分位范围接近，支持当前道路滚阻的量级。已用现有原始轨迹重新执行分析，结果与保存报告完全一致，记录时源码指纹也与当前源码一致。

下一步保持默认附加阻尼0.1作为轻负载起点，先完成GPU台架冒烟、1M短训练及冻结回放；确认连续正转、脚向曲柄正功和手脚接触后，再增至0.3、0.6，必要时比较0.8与1.0。稳态模型约0.7的结果支持0.6～0.8作为后续近道路负载的候选范围，不能视为已经标定好的附加阻尼：台架自身仍有轴承与传动损失。本轮没有覆盖从零起步、明显加速和主动踏板受力，不能仅凭这些滑行样本确定启动负载或宣布可迁移到道路。


### 等效换算的限制：飞轮存在滑差

初步等效采用轮半径0.27、名义传动比2：从车速得到无滑差等效曲柄角速度，用`tau_equiv=P_loss/omega_equiv`，再在目标曲柄速度3.7037 rad/s下得到`b_equiv=tau_equiv/3.7037`。这给出约1.0的负载量级，不能直接当成最终要增加的阻尼：台架已有轴承/传动损失仍存在。

当前传动并非刚性2:1：飞轮后轮力矩为`min(0.5*max(2*omega_crank-omega_rear,0),6)`。有负载时必须有滑差才能传递力矩。因此“2 m/s恰好对应曲柄3.7037 rad/s”只适用于无滑差的名义换算，不能作为真实带载转速要求。

工具还输出稳态粘性飞轮估计：先由外部道路损失（滚动+轮轴轴承，不重复加入飞轮损失）计算后轮需求力矩，再计算需要的曲柄转速和飞轮滑差耗散。约13.7 W道路损失、2 m/s工况下，忽略曲柄轴承和惯性，所需曲柄转速约5.56 rad/s、飞轮另耗约6.86 W，负载力矩在该转速下的等效阻尼约0.67。此估计使用当前G=2、k=0.5、后轮力矩上限6，超过上限的工况不给出可实现估计。

所以0.1→0.3→0.6→1.0用于覆盖轻负载到较高负载的试验范围；即使已有GPU滑行测量，也不应把1.0硬设成最终真实附加阻尼。当前正转奖励在参考转速后饱和，并不处罚更快转动；阶段2应允许带载转速高于名义3.7037。

## GPU运行顺序

完整人车道路载荷测量已完成，以下两条命令保留用于复现，重跑须更换输出目录。这个诊断故意有2 m/s初速，用于测滑行阻力，**不改变D训练零速重置**；机器人保持接受参考的关节目标，没有相位跟随和曲柄辅助。CPU预检表明只能获得较短的直立窗口，因此记录128个首回合并过滤倾倒样本，不将保持姿态当作成功策略。

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.probe_rider_gpu \
  --controller hold --config configs/diagnostics/bicycle_road_load_probe.json \
  --num-envs 128 --steps 150 --first-episodes-only --record-all-envs \
  --output output/phase2/d_road_load_gpu_hold

uv run --locked --extra training python -I -m bicycle_sim.cli.audit_pedaling_load \
  --recording output/phase2/d_road_load_gpu_hold \
  --output output/phase2/d_trainer_load_from_gpu_road
```

旧GPU记录缺少轮地wrench时分析会明确拒绝，不会伪造接触力。对旧结构台架数据，可单独复算初步范围：

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.audit_pedaling_load \
  --coasting-report output/phase2/c_coasting_solver_candidates_gpu/results.json \
  --output output/phase2/d_trainer_load_from_gpu_coast_repeat
```

接下来台架先做GPU冒烟，再做短训练。输出目录均必须新建；首轮保留轻负载0.1，达到踩踏验收后再比较较高负载。

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.train_rider \
  --algorithm ppo --config configs/rl/bicycle_d_stationary_trainer_ppo.json \
  --trainer-damping 0.1 --smoke --num-envs 4 \
  --output runs/d_stationary_trainer_b010_smoke

uv run --locked --extra training python -I -m bicycle_sim.cli.train_rider \
  --algorithm ppo --config configs/rl/bicycle_d_stationary_trainer_ppo.json \
  --trainer-damping 0.1 --transitions 1048576 \
  --output runs/d_stationary_trainer_b010_seed42_1m

uv run --locked --extra training python -I -m bicycle_sim.cli.probe_rider_gpu \
  --controller policy --source-run runs/d_stationary_trainer_b010_seed42_1m \
  --num-envs 16 --steps 1100 --first-episodes-only --record-all-envs \
  --output output/phase2/d_stationary_trainer_b010_1m_eval
```

台架探针默认保持台架时钟0，回放标识固定台架及实际附加阻尼。验收应看接近目标的持续正转、20秒净转数、反转/停顿时间、脚向曲柄的功率、每只脚的落脚与受力时序、双手区域与抓握。双脚不需要每个时刻同时承受大力，不能把同时受力比例当唯一标准。该阶段车速合格率与自由骑行成功率为0是预期现象，不是失败或成功判据。

## 进入阶段2

只有完成台架踩踏验收后，才显式释放台架。使用同一个全身策略和优化器，重新创建原始道路模型（取消车架weld，恢复轮地接触并移除台架附加阻尼），从零速回合继续训练。课程时钟重置并固定0，保留完整侧倾支撑，恢复原v2速度奖励及移动场景接触奖励系数。

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.train_rider \
  --algorithm ppo --config configs/rl/bicycle_d_stationary_trainer_ppo.json \
  --resume runs/d_stationary_trainer_b010_seed42_1m/final.pt \
  --release-trainer --transitions 1048576 \
  --output runs/d_road_zero_start_from_stand_seed42_1m
```

`--release-trainer`只接受完成训练的台架final.pt，不接受冒烟检查点，不能误用在普通道路运行；普通续训不会悄悄释放台架。阶段2继续保持时钟0，直到起步验收；之后使用原课程时钟参数逐步撤侧倾支撑和辅助奖励。后续道路续训应使用`bicycle_d_zero_start_contact_ppo.json`并显式保持时钟0，避免已有交互数提前推进课程。

固定台架到道路存在物理分布变化，保留相同网络/观测不保证性能不变。目前没有额外实现六自由度支撑逐项渐退的中间课程，若直接释放后明显退化，应再补这个过渡。当前实现已提供可独立验收的阶段1和明确的阶段2入口，不自动宣布迁移成功。

## 验证状态

CPU原生台架1秒检查：无轮地接触，车架位移<0.2 mm，曲柄驱动力为0，无求解器警告。正负转速测试确认附加阻尼仅耗能，踏板平台自身轴承参数不变。原GPU参考仍按原指纹验证。

测试覆盖约束仅连接车架、维度保持、阻尼被动性、静止接触信号、关闭台架速度奖励、接触wrench符号和力臂、负载分布及飞轮滑差换算、使用实际保存力而非CPU重算、台架续训及显式释放。完整测试180通过、8项CUDA测试跳过，Ruff通过。新增完整人车GPU载荷测量、台架GPU冒烟、学习效果和阶段2迁移尚待用户GPU验证。
