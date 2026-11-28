# 实验D：从现有DP接入DPPO

2026-11-24：DPPO训练、预检、独立评估和权重导出已接通；用户已完成GPU冒烟、零更新预检及首轮118.27万交互训练。第200迭代六起点均完成20秒、平均净8.493圈，best/final参数相同；单独0°补测20秒净8.486圈。代理环境CUDA仍不可见，以下GPU结果来自用户保存的实际记录。多种子稳健性尚待确认。

## 官方依据与适配范围

已下载[官方仓库](https://github.com/irom-princeton/dppo)到`third_party/dppo`，固定提交`cc7234ad7ff39a8f32de3af903606723a16f0648`。参考`diffusion_vpg.py`的去噪链采样/概率、`diffusion_ppo.py`的PPO目标以及`train_ppo_diffusion_agent.py`的actor/critic训练。保留MIT许可，未安装官方环境、Hydra等依赖，也未替换本项目虚拟环境。

实现采用官方DPPO核心方法，适配本项目已经训练的U-Net、归一化和检查点格式。单元测试直接执行固定哈希的官方PPO loss快照，与本地目标作数值对照。参考快照及许可说明见`tests/reference/README.md`。

| 项目 | 当前设置 |
| --- | --- |
| IL来源 | `output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1/final.pt` |
| 观测／动作 | 207维，历史2帧／35维全身绝对动作 |
| 动作块 | 预测64步／1.28秒，通常执行前4步／0.08秒 |
| 扩散 | 保留100步训练日程及原20步DDIM推理时间点 |
| 可训练去噪步骤 | 最后5步；前15步继续使用冻结IL网络 |
| 探索 | 最后5步随机DDIM，eta=0.1，归一化去噪标准差下限0.04 |
| actor／critic | actor完整复制IL，学习率1e−5；critic新建，学习率1e−3 |
| 更新约束 | PPO裁剪0.001、去噪折扣0.9、冻结IL参考的条件高斯KL系数0.01 |
| critic预热 | 前2个采集迭代只更新critic；此时采样已经包含探索噪声 |
| 环境 | 固定车架，六个名义起点从零速开始，曲柄电机辅助为0 |
| 做功 | 不统计接触做功，也不用于奖励、代价或验收 |

0.04是内部归一化动作轨迹的去噪标准差，不是关节角0.04 rad，也不是原始35维动作统一添加0.04噪声。归一化和动作映射全部从原IL权重复制并固定。该配置是首版保守起点，实际探索能否维持踩踏需要零更新GPU预检。

与官方默认实现的主要适配：保留原来的20步时间点；冻结前15步并保持确定性采样；探索与似然使用同一方差；不截断高斯噪声，也不把物理限幅后的动作当作去噪链样本计算概率。保留官方对执行前缀的平均log-probability PPO目标，未采用其逐元素[-5,2]概率截断。新增冻结IL网络的条件KL约束，属于策略优化正则项，不是环境做功奖励。

这些约束不能保证永不进入OOD状态，也不能保证RL优于IL。只有确定性零更新动作映射可以在同输入、同潜变量下直接检验；探索模式从一开始就可能产生不同轨迹。

## 采集和回合边界

训练默认24个并行环境，每迭代64次动作块决策、4轮PPO更新、minibatch128，共200个迭代。没有提前终止时，最多1,228,800条物理控制步交互；提前截断后以日志中的实际`transitions`为准。

沿用原六相位零速初始化和接触约束。训练也在脚踏/抓握约束失效时终止，使用现有失败惩罚6，避免在已掉脚状态继续执行旧动作块；无新增运动学参考、IK恢复或专家在线规划。IK仅用于既有六起点的初始化。

训练中任一环境在块内结束时，该批动作块立即结束，仅重置已结束环境。其余环境丢弃未执行的后缀后重新规划；log-probability、奖励累计和折扣均按实际执行前缀计算。观测历史每个物理控制步更新，重置只清理对应环境历史。gamma=0.999按控制步计，lambda=0.95按块决策计；超时bootstrap使用重置前的末状态，真正终止不bootstrap。

独立评估另开6个环境。评估为每个环境维护自己的动作队列，一个环境结束不会改变其他环境的4步采样时钟；完成环境的后续回合不混入首回合统计。GPU物理仍可能不确定，批量评估不承诺与旧单环境运行逐帧相同。

## 本地运行

先运行GPU冒烟，验证实际动力学、两种采样模式、一次critic预热和一次actor更新，不用于判断踩踏质量：

```bash
.venv/bin/python -m bicycle_sim.cli.train_pedaling_dppo \
  --run output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1 \
  --checkpoint final.pt --device cuda:0 \
  --smoke \
  --output runs/d_pedaling_dppo_v1_seed42_smoke
```

然后做完整零更新预检，六起点各最多20秒，分别运行确定性与探索采样。整个预检不更新actor或critic：

```bash
.venv/bin/python -m bicycle_sim.cli.train_pedaling_dppo \
  --run output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1 \
  --checkpoint final.pt --device cuda:0 \
  --preflight-only \
  --output output/phase2/d_pedaling_dppo_v1_seed42_preflight
```

正式训练命令：

```bash
.venv/bin/python -m bicycle_sim.cli.train_pedaling_dppo \
  --run output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1 \
  --checkpoint final.pt --device cuda:0 \
  --output runs/d_pedaling_dppo_v1_seed42
```

默认配置为`configs/rl/d_pedaling_dppo.json`，可用`--config`选择独立配方，或用`--num-envs`、`--iterations`、`--rollout-chunks`覆盖规模。正式训练也会先做两种零更新基线。`--dry-run`在CPU检查导入与任务配方，不创建输出；`--cpu-diagnostic`是明确标记的两迭代原生CPU接口诊断。正常GPU入口不会自动回退CPU。

现有cuDNN库路径修复和CUDA卷积前后向检查已接入新CLI；不需要重装依赖。

## 输出和判断

- `run.json`：官方提交、源权重SHA、实现源码SHA、配置和初始化一致性检查。现有权重检查的确定性动作最大差为0，归一化逐值相同。
- `evaluation/iteration0000_ddim`与`iteration0000_exploration`：零更新的两种实际闭环；分别保存报告、scene和首回合姿态。
- `history.jsonl`：逐迭代的实际交互量、actor是否更新、actor/critic优化次数、PPO近似KL、冻结参考KL、clip比例、执行前缀长度及完成回合统计。预热期表现变化不代表actor参数已经改变。
- `checkpoint_XXXX.pt`：每10迭代保存。每10迭代和结束时做独立六起点评估。
- `best.pt`：按完整20秒合格数、首次两圈合格数、平均净圈数的顺序选择，包含初始IL候选；可能仍是iteration0。
- `final.pt`：最后的actor、冻结参考、归一化和critic；不是EMA权重。`optimizer_final.pt`单独保存优化器，尚无精确续训入口。
- `interrupted.pt`及失败报告：训练异常时保留当前权重，不宣称是精确环境续跑状态。

评估使用`startup_contact_only_v3`：保留净圈数、正转、接触/抓握及零电机要求，不设功门槛。先比较零更新确定性与探索结果，再看更新后的独立评估。损失下降、训练回报上升或PPO KL很小都不能单独证明骑得更好。

既有单回合评估和多种子验证已识别DPPO权重。例如：

```bash
.venv/bin/python -m bicycle_sim.cli.evaluate_pedaling_il \
  --run runs/d_pedaling_dppo_v1_seed42 --checkpoint best.pt \
  --phase-deg 0 --sampling-seed 42 --steps 1000 --device cuda:0 \
  --output output/phase2/d_pedaling_dppo_best_phase000
```

加`--dppo-exploration`可只评估探索采样，不更新。批量训练评估的`cohort_trajectory.npz`支持现有渲染入口的`--env-id 0..5`选择六起点回合；视频使用实际保存姿态。

## 当前验证边界

本节以下是接入时的CPU检查记录；后续真实GPU结果见下一节。

已检查固定哈希官方PPO损失数值对照、同潜变量零更新动作一致性、采样/概率方差一致、冻结参考不变、critic单独预热、actor实际更新、末状态bootstrap、跨回合历史/动作后缀隔离、独立评估动作队列、导出加载和CPU显式诊断。现有实际DP权重的原生CPU短流程以及旧评估入口加载DPPO也已通过。GPU采样与动力学组合仍待本地冒烟，不报告RL性能提升。

最终相关回归289项通过、7项CUDA测试跳过，Ruff检查通过。现有权重CPU短流程完成16条控制步交互、2次critic更新和1次actor更新；已核对冻结参考逐值不变、actor参数实际改变、原DP源文件SHA仍为`7eddd333cfe1633fc170c8e3e5bc05fa32208fff112142016fcfed096db76e47`。这些数字仅是流程诊断，不是骑行成绩。

## 首轮实际GPU结果（2026-11-24）

运行`runs/d_pedaling_dppo_v1_seed42`正常完成200迭代、1,182,720次交互、47,520次actor优化和48,000次critic优化，文件时间约91.5分钟（包含评估）。`best.pt`与`final.pt`均为第200迭代，模型张量逐值相同。冻结参考保持原始IL不变，actor的74组张量发生变化；分析当时核对的实现哈希一致，后续阶段2接入会继续修改源码。

| 同种子六起点评估 | 完整20秒合格 | 平均净圈数 |
| --- | --- | --- |
| 独立预检的零更新IL，确定性DDIM | 6/6 | 7.583 |
| 正式训练开始前的零更新IL，确定性DDIM | 4/6 | 6.830 |
| DPPO第200迭代，确定性DDIM | 6/6 | 8.493 |

两份零更新初始权重张量相同，但闭环结果不同，说明单次固定种子评估存在明显运行间波动，不能把4/6到6/6直接作为稳定成功率提升。最终均值比独立6/6 IL预检高约12%，是本轮观测，不是统计显著性结论。best的选择也使用了这组六相位/固定种子，仍需独立多种子验证。

最终6条净转8.132～8.888圈，正转95.9%～97.7%，每脚正确承载88.9%～92.2%，双手对握100%，最大脚位置偏差3.15 cm；初始速度、曲柄辅助及电机转矩均为0。保存轨迹不含做功/功率字段。另一次独立0°单环境评估20秒净8.486圈，5.08秒达到两圈，接触与抓握通过。

训练中间评估仍在4/6～6/6之间波动。零更新探索预检只3/6通过，正式训练的零更新探索基线为4/6；这些发生在actor更新前，不能称为参数退化。最近50迭代已结束的318个探索训练回合中，20秒存活率78.6%；它混合了变化中的策略，且存活不等于完整验收，不能当作最终冻结探索策略的成功率。前2个critic预热迭代还不足以观察完整20秒回合，不能拿其短失败回合比例与后期比较。

分析脚本、汇总JSON和训练图位于`runs/d_pedaling_dppo_v1_seed42/analysis/`，只读原始GPU记录，未重仿真、改权重或重算做功。下一步优先对best进行六相位×三个采样种子验证：

```bash
.venv/bin/python -m bicycle_sim.cli.validate_pedaling_diffusion \
  --run runs/d_pedaling_dppo_v1_seed42 --checkpoint best.pt \
  --sampling-seeds 42 43 44 --device cuda:0 \
  --output output/phase2/d_pedaling_dppo_v1_seed42_best_validation
```

## 释放车架进入有侧向支撑的道路起步（2026-11-24）

按用户选择直接进入阶段2，源为上述台架DPPO的`best.pt`。入口新增`--release-trainer`：迁移冻结IL基础网络、已训练的末5步actor、归一化与20步采样日程；重新初始化critic和两个优化器。不是从原IL重新开始，也不是继承台架critic的精确续训。新阶段的迭代和交互计数从0开始，源权重路径及SHA写入元数据。

物理变更是移除车架焊接、恢复两轮与地面接触，并去掉台架额外的0.1 N·m·s/rad曲柄阻尼；道路模型原有0.01曲柄阻尼、0.00405 m轮地滚阻和被动飞轮保留，不叠加台架负载。六个初始相位不变，机器人、车架、车轮、曲柄和踏板的全部速度均重置为0。没有起步推力或电机辅助，也没有运动学锁定车架。

侧向支撑沿用横滚PD：Kp=600 N·m/rad，Kd=80 N·m·s/rad，上限120 N·m，只施加沿车身水平前向轴的世界力矩；无平移外力、偏航控制或轮/曲柄驱动。它属于外部平衡辅助，不能称为自由骑行。本轮`d_curriculum_fixed_transitions=0`，支撑及辅助奖励强度始终为1，先学会真实负载下起步，不在这一轮自动撤支撑。此后撤辅助仍需另设训练轮次。

统一207维观测/35维绝对动作及限速不变，无阶段输入。仍预测64步、执行4步（0.08秒）后重采样；末5个去噪步骤参与训练。道路车速奖励自动启用：目标2 m/s，速度权重4；正转权重2、脚接触6、抓握4、手部区域2沿用，并按车辆速度和正转进展门控。无存活时长奖励、接触功统计或功率奖励。曲柄奖励参考3.704 rad/s为饱和进度尺度，不是转速上限；飞轮有滑差，实际2 m/s所需踏频由道路动力学决定。

独立配置`configs/rl/d_pedaling_dppo_supported_road.json`默认24环境、200迭代、每轮64次动作块、4个优化epoch。actor LR从1e-5减至5e-6，critic LR为1e-3，先5轮仅训练critic；其余探索噪声、PPO裁剪及原IL参考KL系数保持上一轮。最大约122.88万控制步交互，因失败提前结束动作块，实际量可能更少。

先做短GPU冒烟：

```bash
.venv/bin/python -m bicycle_sim.cli.train_pedaling_dppo \
  --run runs/d_pedaling_dppo_v1_seed42 --checkpoint best.pt \
  --release-trainer --device cuda:0 --smoke \
  --output runs/d_pedaling_dppo_supported_road_v1_seed42_smoke
```

正式训练直接从原台架best迁移，冒烟权重不参与：

```bash
.venv/bin/python -m bicycle_sim.cli.train_pedaling_dppo \
  --run runs/d_pedaling_dppo_v1_seed42 --checkpoint best.pt \
  --release-trainer --device cuda:0 \
  --output runs/d_pedaling_dppo_supported_road_v1_seed42
```

`--release-trainer`自动选择道路配置，可显式用`--config`指定。正式训练开始前依次记录六相位、完整20秒预算的确定性和探索零更新基线，再预热critic、更新actor。道路初始表现可能与台架不同；任务动力学与观测数值已改变，不代表更新前网络参数退化。`--preflight-only`可单独记录这两个基线；`--dry-run`只检查初始化和配置。

道路协议为`supported_road_zero_speed_v1`，包含原接触/正转/零电机门槛，另要求完整20秒、4秒起步宽限期后至少90%时间位于1.5～2.5 m/s，且最后5秒至少90%时间达标。`whole_horizon_passed`及`supported_riding_success`据此判断，`d_free_riding_success`保持false。best依次比较完整道路合格数、按完整20秒预算归一化的目标速度得分、平均有符号前进距离；提前失败后未执行部分计0，原地站立不能拿到道路成功。

`history.jsonl`的回合数据新增平均/最终前向速度、前进距离、宽限期后与末段速度达标比例。评估保存`roll_support_torque_Nm`、实际速度及六环境轨迹，不保存接触做功。独立多种子道路检验使用新入口：

```bash
.venv/bin/python -m bicycle_sim.cli.validate_pedaling_dppo \
  --run runs/d_pedaling_dppo_supported_road_v1_seed42 --checkpoint best.pt \
  --sampling-seeds 42 43 44 --device cuda:0 \
  --output output/phase2/d_pedaling_dppo_supported_road_v1_seed42_validation
```

每个种子并行评估六相位。输出`seed42/`等子目录，可按原保存姿态渲染：

```bash
MUJOCO_GL=egl .venv/bin/python -m bicycle_sim.cli.render_rider_probe \
  output/phase2/d_pedaling_dppo_supported_road_v1_seed42_validation/seed42 \
  --env-id 0 --frame-stride 2 \
  --output output/phase2/d_pedaling_dppo_supported_road_v1_seed42_render
```

本次相关回归215项通过、6项CUDA跳过，Ruff通过。真实best迁移的CPU同输入/潜变量动作最大差为0、归一化逐值一致；原生CPU短诊断完成16条交互、2次critic更新和1次actor更新，冻结基础网络未变、actor已改变，源best SHA仍为`9234153dffc7ceba30814eef2e23db3dbfccd92ee850452994e96d20a5c12678`。CPU诊断只验证接口和更新流程；当前代理CUDA不可见，尚无道路阶段GPU结果。

## 首轮道路GPU结果（2026-11-24）

`runs/d_pedaling_dppo_supported_road_v1_seed42`正常完成200迭代、1,167,456次交互、46,800次actor优化和48,000次critic优化，文件时间约96分钟。best是iteration10，final是iteration200。源台架权重哈希及初始两个去噪网络逐值匹配，冻结基础网络未变，最终actor的74组张量发生变化；实现哈希也一致。道路scene无焊接等式约束、曲柄基础阻尼0.01，初始全速度0、曲柄电机和辅助0。没有重仿真或计算接触功。

| 同一采样种子的六相位验证 | 道路合格 | 存活20秒 | 平均净圈数（至停止） | 平均前进距离 |
| --- | --- | --- | --- | --- |
| 零更新确定性道路基线 | 0/6 | 1/6 | 0.828 | 0.952 m |
| best，第10迭代 | 0/6 | 4/6 | 0.482 | 1.182 m |
| final，第200迭代 | 0/6 | 4/6 | 0.229 | 0.947 m |

所有保存的评估均无道路合格回合、无首次两圈合格回合。训练已结束的1692个探索回合也无速度合格；最近50迭代完成回合平均速度0.0704 m/s，存活20秒比例72.0%，但这不是冻结最终策略的成功率。最终60°/120°/180°/240°四条长回合均速0.062～0.075 m/s、净0.441/0.267/0.105/−0.066圈；0°在0.96秒、300°在2.10秒因脚位置接触约束结束，最大左脚偏差分别8.02 cm和6.35 cm。长回合双手对握100%，正确脚载荷约85%～95%；它们没有持续踩踏，但也不是主要因侧倾或抓握失败。

共同卡点：最终四条20秒轨迹最后5秒都在曲柄约180°～228°区间内往复，末相位集中216°～219°；best的长回合则集中在约237°～264°。最终240°轨迹按50 Hz保存姿态差分累计正向约1.33圈、反向约1.40圈，净−0.066圈，整个区间未转完一圈，回报却为+10.69。原奖励将曲柄速度截到[0,1]作为正转进度，反转不抵消对应奖励，接触正奖励也乘此正向门控，因此往复动作可以拿到正回报。由保存的控制步末接触量按原公式重算，该回合正向辅助奖励合计约10.93，车速奖励即使忽略倾斜折扣也不超过0.0368。这里是奖励数值审计，不涉及做功/功率。

因此有两件事要分开：台架能力在零更新道路环境里就未能形成持续踩踏，说明工况迁移存在缺口；此后RL又逐渐偏向奖励可获利的局部往复。不能把前者称为尚未更新时参数退化，也不能把后者归因于导入失败。道路负载是迁移缺口的重要嫌疑，但释放约束、恢复轮地接触和观测分布同时改变，当前数据不能单独确定各自因果占比。最终动作落在示范范围边界的比例不高，也没有KL提前停止，不支持优先盲目扩大动作边界或训练预算。

建议下一步先修正运动目标：阶段2采用有符号净曲柄进展，避免正反往复刷分；低速前进给足稠密信号，接触继续作为约束和姿态代价。再用台架best做少量零更新负载梯度对照，确定能持续转动的道路起始负载后逐级恢复真实阻力，保持零速起步与零电机。不建议直接在同配方上延长训练，也尚无证据要求更换DPPO架构。本轮只做分析和保存姿态渲染，未改训练代码或权重。

只读分析脚本、汇总和图位于`runs/d_pedaling_dppo_supported_road_v1_seed42/analysis/`。代表回放位于`output/phase2/d_pedaling_dppo_supported_road_best_phase060_render/`和`output/phase2/d_pedaling_dppo_supported_road_final_phase240_render/`，对应已保存的真实GPU姿态，不是CPU重新控制。

## 核对台架至道路的负载变化（2026-11-24）

比较台架iteration200与道路iteration0的已保存scene和GPU轨迹，两者动作网络相同。确认没有额外叠加台架阻尼：曲柄轴阻尼从0.11降至0.01 N·m·s/rad；关节限位、执行器增益/力矩范围、机器人及车体质量/惯量、两轮及踏板轴阻尼、armature、关节摩擦均未改变。总质量均43.394 kg。变化是车架焊接1→0、轮地显式接触对0→2，轮地滚阻重新参与动力学。两处接触对均为滚阻系数0.00405 m，约Crr=0.015，无额外车轮电机或刹车项。侧向支撑为纯横滚力矩。

被动飞轮参数两阶段完全相同：齿比G=2、黏性系数k=0.5、后轮侧转矩上限6 N·m。其反向作用在曲柄上的力矩幅值为：

`T_freewheel = 2 × clip[0.5 × (2ω_crank − ω_rear), 0, 6]`。

台架后轮悬空，较易转到接近驱动端速度，且可在曲柄减速时靠惯性空转，飞轮经常脱开。道路后轮必须带动43.4 kg整车，零速起步还需克服滚阻，后轮转速远低于台架，使飞轮滑差和对曲柄的反扭矩增大。精确零速瞬间两阶段的飞轮力矩均为0，差别在开始驱动后形成，不是重置时施加非零制动力。

按50 Hz保存的实际GPU关节速度和上述固定本构式重建，仅统计首回合、t≥0.5 s、正转，比较相同曲柄转速区间的样本中位数：

| 曲柄转速区间 rad/s | 台架：飞轮反扭矩＋曲柄轴阻尼 N·m | 道路零更新 N·m | 台架/道路样本数 |
| --- | --- | --- | --- |
| 0.5～1.5 | 0.125 | 1.367 | 622 / 944 |
| 1.5～2.5 | 0.229 | 3.321 | 1739 / 286 |
| 2.5～3.5 | 0.326 | 5.192 | 2067 / 91 |
| 3.5～4.5 | 0.482 | 7.285 | 954 / 39 |

这些是同转速区间的轨迹统计，不是严格相同完整状态配对，也不是直接记录的子步转矩；仅涵盖已知飞轮和曲柄轴阻尼，不包含脚踏接触、踏板轴、机器人重力和其他约束等全部曲柄负载。没有重建接触力、积分做功或运行CPU动力学。

近直行、轮胎无滑动、滚阻达到限值的量级估计：43.4 kg下轮地滚阻等效前向阻力约6.39 N，折算曲柄约3.45 N·m（暂不计轴承）。台架稳态若把后轮轴承折算到曲柄，总等效阻尼约0.149 N·m·s/rad，在3.7 rad/s时约0.55 N·m。因此此前台架0.1附加阻尼一直是轻负载训练，未匹配道路。

同一近似下，考虑前后轮轴承与黏性飞轮滑差，2 m/s稳态需要曲柄约5.58 rad/s、约3.80 N·m；3.704 rad/s仅对应约1.03 m/s稳态。这是理论量级，实际取决于轮地接触和车身运动，不能当GPU目标速度测量。当前3.704只是正转辅助奖励饱和参考，不限制输出踏频；但奖励较早饱和，不能视为物理上对应2 m/s的踏频目标。

核对结论：真实道路负载恢复带来了显著的传动反扭矩变化，未发现阻尼叠加、质量增大或执行器被改弱。仅降低滚阻也不会去掉整车加速惯性，课程需同时考虑起步瞬态。可以先安排少量负载梯度对照，并修正已确认的往复奖励漏洞；当前未改任何训练参数。分析脚本`analysis/audit_load_change.py`、`load_change_summary.json`和`load_change.png`与本轮记录同目录保存。
