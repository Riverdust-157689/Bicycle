# 实验D：从台架best进入被动负载课程

2026-11-24接入。沿用`runs/d_pedaling_dppo_v1_seed42/best.pt`，不使用已学成往复摆动的道路final，不重新大规模采集或训练IL。一个35维actor、207维观测，64步预测/4步执行及原20步去噪日程保持；归一化和冻结IL基础网络不变，仍只微调末5步。无阶段输入，每档物理参数固定，不在一个回合里突然增加负载。

## 新奖励v3

旧配置与历史结果继续使用v2。课程显式启用`d_reward_version=3`：

- 曲柄每净前进一圈奖励4；每反转一圈额外扣4。使用实际控制步两端的连续曲柄角位移，不截断为正速度，也不做速度饱和。
- 脚接触、双手抓握、手部区域保持硬终止条件；原正奖励替换为缺失惩罚，尺度为原6/4/2权重的0.05倍。原姿态、跟踪和动作代价保留，正确接触本身不赚取独立存活回报。
- 道路前进奖励采用以2 m/s为顶点的有符号三角形分数，权重4，0速得0，0.1 m/s约得0.2/s，超速后递减；台架上仍关闭车辆速度奖励。
- 失败惩罚改为24，超过完整回合的有界接触/姿态代价上限，避免单纯通过提前失败逃避这些代价。反转及倒退运动惩罚另算。
- 曲柄进展、反转与接触代价属于辅助项，后续撤辅助时仍可统一退到0。本轮侧向支撑和辅助强度固定1，不自动撤除。
- 不计算接触做功，不使用功率奖励，不改变电机辅助为0的约束。

不再使用3.704 rad/s作为正转奖励饱和点；策略需通过实际车速奖励学习足够踏频。一个前进后退回到同相位的周期，其净进展奖励抵消，并额外支付反转代价。

已用上一轮真实GPU轨迹做离线反事实奖励审计：最终60°/120°/180°/240°四条20秒往复轨迹，新奖励上界分别约−1.30/−2.54/−3.37/−4.83。240°例旧回报为+10.69。审计省略了只会减小回报的倾斜折扣、横向/偏航与不可恢复的目标跟踪代价，因此是上界；不是新策略的仿真结果，也未制造IL动作标签。脚本及JSON位于旧道路run的`analysis/audit_motion_reward_v3.py`和`motion_reward_v3_audit.json`。

## 负载与顺序

配置为`configs/rl/d_pedaling_load_curriculum.json`。先用原台架best，在道路滚阻比例0、0.25、1三个档位各做一次六相位、12秒确定性零更新测试，其他参数保持真实人车质量、原被动传动、全零初速度和完整横滚支撑。每个探针有至少4/6起点满足接触协议、净2圈、正转时间占比≥80%、反向累计≤0.25圈，才作为可训练起点。取最高通过的档位，之后只向更高负载推进。

道路正式档位为0、0.1、0.25、0.5、0.75、1，对应实际滚阻长度系数`0.00405 × 比例`。0档删除condim=6的显式滚阻对，仍保留普通轮地接触及滑动摩擦；正比例档保留原滚阻接触形式并缩放两个滚动方向系数。质量、惯量、飞轮、关节执行器保持不变。零滚阻仍要加速整车，不等价于台架空转。

若道路探针全部未通过，则自动采用台架后备课程：比例0、0.05、0.1、0.25、0.5、0.75、1，再进入道路0档逐步增加滚阻。台架通过原被动飞轮传递负载，仅在后轮关节增加：

| 参数 | 比例λ下的数值 | 用途 |
| --- | --- | --- |
| 后轮armature | `0.001 + 3.19724474608 λ` kg·m² | 平动惯性及前轮旋转惯性的近似折算 |
| 后轮轴阻尼 | `0.01 + 0.01 λ` N·m·s/rad | 近似计入前轮轴承 |
| 后轮frictionloss | `1.72407466161 λ` N·m | 近直行轮地滚阻的被动近似 |
| 曲柄轴总阻尼 | `0.11 − 0.10 λ` N·m·s/rad | 逐步撤掉原台架额外轻负载，避免重复叠加 |

新增惯性、阻尼和摩擦均为被动项，未加入前进力或驱动电机。它是起步负载的近似课程，不是完整道路动力学；台架之后仍必须通过真实释放车架的道路档位。0档台架与原台架模型一致，1档道路与原完整道路模型一致。

模型变化只在原GPU名义参考校验之后施加，原姿态、手脚准备区和动作映射不变。修改负载不会绕过对原参考的校验，额外模型变更也会进入实际模型指纹。

## 每档训练与升档

每档沿用上一档通过的actor和原冻结基础网络；critic与优化器重新建立，先5轮只训练critic。每档24环境、每轮64个动作块、actor LR5e-6，最多40轮，每10轮评估并保存权重。与原道路配方相比，主要新增负载和奖励变化，探索方差与PPO约束保持不变。

升档需要采样种子42和43分别至少5/6首回合通过：

1. 完整20秒且接触、抓握、零电机协议通过，净前进至少2圈。
2. 正转时间占比≥80%，累计反转≤0.25圈。
3. 道路档还需实际前进≥1 m。
4. 最终完整道路1档额外要求原2 m/s速度验收：4秒宽限后至少90%时间处于1.5～2.5 m/s，末5秒也至少90%达标。

初始actor已通过两个种子时直接升档，不建立训练环境或更新参数。其余档位只在实际通过后升档，不依据训练时长。种子控制网络采样，不会使GPU物理确定；这两个种子的验证也不等于独立大样本成功率。

每档`best.pt`用于保存当前课程目标下较好的候选；`passed.pt`是精确通过双种子门槛的权重，升档使用后者。中间档位允许尚未达到2 m/s，但不计为道路最终成功。整个课程完成也仍有侧向支撑，`free_riding_success=false`。

每档预算上限约24.58万控制步交互，失败提前结束动作块时会更少。40轮未通过时在当前档停止，`curriculum.json.status=stage_budget_exhausted`，不会继续消耗后续档位的预算。可以查看结果后增加该档预算；不保证当前40轮足够。

## GPU命令

先做短冒烟，检查新模型和奖励能够训练：

```bash
.venv/bin/python -m bicycle_sim.cli.run_pedaling_load_curriculum \
  --run runs/d_pedaling_dppo_v1_seed42 --checkpoint best.pt \
  --device cuda:0 --smoke \
  --output runs/d_pedaling_load_curriculum_v1_seed42_smoke
```

正式流程会自动执行探针、选档、训练和双种子升档检查：

```bash
.venv/bin/python -m bicycle_sim.cli.run_pedaling_load_curriculum \
  --run runs/d_pedaling_dppo_v1_seed42 --checkpoint best.pt \
  --device cuda:0 \
  --output runs/d_pedaling_load_curriculum_v1_seed42
```

只想先完成负载探针，可加`--probe-only`。探针只有12秒，其`qualified_full_horizon_count`会为0，这是完整20秒验收的结果；选档应看父目录`curriculum.json.probes[].feasibility`，不是把所有短探针当成失败。

已有探针或在某档耗尽预算后，复用同一个目录继续：

```bash
.venv/bin/python -m bicycle_sim.cli.run_pedaling_load_curriculum \
  --run runs/d_pedaling_dppo_v1_seed42 --checkpoint best.pt \
  --device cuda:0 --resume --stage-iterations 80 \
  --output runs/d_pedaling_load_curriculum_v1_seed42
```

会复用原探针和已经通过的档位；当前档从其best actor开新尝试，critic/优化器重新建立，并非精确优化器或物理状态续训。源权重、源元数据、课程配置、训练配置及种子绑定到该课程目录，改变时需新建目录。冒烟/CPU诊断目录不能续为正式实验。

`--dry-run`打印实际子命令与计划，不需要GPU、不创建输出。`--cpu-diagnostic`仅运行原生CPU两轮接口诊断，不进入课程或宣称升档。

## 输出与当前验证

- `curriculum.json`：探针可行数、计划档位、当前位置、各尝试来源及状态；中途预算停止看这个文件。
- `probes/roadXXXX_attemptXXX/`：各比例的12秒零更新结果及六环境轨迹。
- `stages/stageXX_*_attemptXXX/`：独立run元数据、history、best/final、评估和`curriculum_gate.json`双种子检查。
- 全部完成后父目录导出最终`best.pt`/`final.pt`及对应run、scene，可用`validate_pedaling_dppo`继续独立验证。此前不会在父目录生成一个误称为最终模型的权重。

相关回归232项通过、7项CUDA测试跳过，Ruff通过。验证覆盖旧v2行为、往复奖励抵消、低速梯度、负载参数及端点一致性、普通轮地接触、双种子确认后导出、零更新直接升档、预算停止/同档继续和源文件变更拒绝。实际台架best的原生CPU新奖励/零滚阻短流程完成16条交互、2次critic更新、1次actor更新；冻结基础网络不变、actor已改变、初速度和电机均0，保存轨迹无功率/做功字段。同输入/潜变量的迁移动作差仍为0。

接入时代理不可见CUDA，尚无课程GPU结果，也未重新采集示范；后续首轮课程及单相位调整见下节。新奖励在旧轨迹上的离线审计只验证这个已知刷分案例被排除，不保证新策略不会找到其他局部解。

## 固定单一起始相位的分支（2026-11-24）

六相位是此前选择的覆盖性检查，不是必须同时优化的任务，也不能保证所有起始相位泛化。即使从0°连续踩过整圈，经过180°时往往已有速度和惯性，其状态并不等于从180°静止起步。因此当前先把任务收缩为一个明确起点，之后再扩展零速起步角度与初态扰动。

现支持`--phases 0`：24个训练环境的每次重置都固定为0°，不会在后续回合轮换至60°等初态；其余35维动作、207维观测、奖励和负载课程保持。还可以显式选择其他角度或若干角度；未指定时继承源配置，历史源配置没有相位字段时保持原六相位行为。

单相位评估使用3个同初态并行回合，各有独立的DDIM初始噪声流；两个验证基种子共6个不同采样流。每次评估要求3/3通过完整20秒等原门槛，再用另一组采样确认，检查的是这个起点的稳定性，不证明其他起点泛化。输出的`initial_phases_deg`及`generalization_to_other_start_phases_established=false`明确记录验证范围。单相位`score`前两项上限是3，不再是6。

当前六相位课程`runs/d_pedaling_load_curriculum_v1_seed42`已经在50%台架负载耗尽40轮预算。此前0/5/10/25%均零更新直接通过；50%第30轮权重曾在0°实现20秒、净4.973圈、反转0.192圈，完整协议通过。它只是一次已观察到的成功，可作为单相位新分支的候选初始权重，不能保证新评估一定复现。

从该权重和同一50%台架负载建立新分支，可跳过旧探针及早期负载档位：

```bash
.venv/bin/python -m bicycle_sim.cli.run_pedaling_load_curriculum \
  --run runs/d_pedaling_load_curriculum_v1_seed42/stages/stage04_trainer0500_attempt001 \
  --checkpoint checkpoint_0030.pt \
  --phases 0 --start-kind trainer --start-scale 0.5 \
  --device cuda:0 \
  --output runs/d_pedaling_load_curriculum_phase000_v1_seed42
```

分支从50%→75%→100%台架负载，再进入道路0→10%→25%→50%→75%→100%滚阻，每档仍有预算和真实表现门槛。`--start-kind`/`--start-scale`只选择课程起点，不宣称之前档位已经在新单相位协议下全部复测通过。实际初态依然是名义0°、所有速度归零，不继承视频中的中途状态或动量；critic/优化器重新建立。

先做冒烟可给上述命令加`--smoke`，使用另一输出目录。继续该分支时在同一命令加`--resume`；若省略相位和显式起始负载选项，会从该目录记录恢复它们。已有六相位目录不允许改为0°后原地续跑，需要上述新目录。

独立检验默认继承单相位范围：

```bash
.venv/bin/python -m bicycle_sim.cli.validate_pedaling_dppo \
  --run runs/d_pedaling_load_curriculum_phase000_v1_seed42 \
  --checkpoint best.pt --sampling-seeds 42 43 44 --device cuda:0 \
  --output output/phase2/d_pedaling_load_curriculum_phase000_validation
```

如需另做跨起点测试，可显式传`--phases 0 60 120 180 240 300`，仅作为额外诊断，当前单相位课程不再用其结果阻止升档。

本次相关回归264项通过、8项CUDA测试跳过，覆盖单相位重复重置、非整数相位、独立采样流、按回合数调整门槛、旧六相位默认行为和更改协议时拒绝复用目录。实际第30轮权重的0°/50%台架CPU短流程完成16交互、2次critic更新及1次actor更新，同输入迁移动作误差0；GPU单相位结果尚待本地运行。

## 单相位首轮结果及从原始IL重新初始化（2026-11-24）

`runs/d_pedaling_load_curriculum_phase000_v1_seed42`在50%台架负载完成40轮、223,968次控制交互、8400次actor优化和9600次critic优化，未升档。best在第40轮。三回合评估的平均净圈数依次为0轮0.850、10轮0.363、20轮0.130、30轮1.524、40轮2.026，后期有回升，但没有稳定通过。

最终三个回合分别为6.42秒/1.205圈、20秒/4.709圈、7.32秒/0.166圈。中间回合接触/抓握协议合格，累计反转0.351圈，超过课程0.25圈限制，因此是完整接触协议1/3、升档合格0/3。这两个指标应区分，不能说最终完全没有有效推进，也不能把一个成功样本当作稳健策略。

按用户要求，接入从原始DP IL的`output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1/final.pt`直接重新初始化。SHA256为`7eddd333cfe1633fc170c8e3e5bc05fa32208fff112142016fcfed096db76e47`。actor和冻结参考都取该IL，critic和优化器全新；不承接上述RL分支的actor。后续通过档位时继续沿用当前actor，不是每档重新回到IL。

为了单独比较初始化来源，保持0°起始、50%台架负载、v3奖励、24环境/40轮、critic预热5轮及其他DPPO参数相同；已逐项核对两种来源生成的目标环境配置，差异为空。新分支使用新目录：

```bash
.venv/bin/python -m bicycle_sim.cli.run_pedaling_load_curriculum \
  --run output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1 \
  --checkpoint final.pt \
  --phases 0 --start-kind trainer --start-scale 0.5 \
  --device cuda:0 \
  --output runs/d_pedaling_load_curriculum_phase000_from_il_v1_seed42
```

课程入口现在同时支持DP IL与DPPO来源。新目录`curriculum.json`应记录`initial_actor_origin=direct_diffusion_IL`及原IL哈希，首档`run.json`的`actor_transfer=false`表示从IL新建DPPO，而非继承RL actor；初始化一致性检查应为0。首轮更新前会先记录IL在相同负载下的实际表现，不预设它一定优于RL来源。

本轮相关测试68项通过、4项CUDA跳过；原始真实IL权重的0°/50%台架CPU短流程完成16次交互、2次critic更新、1次actor更新。初始actor和冻结参考逐值等于IL、归一化相同、确定性动作差0、初始critic输出偏置0。GPU新分支尚待本地运行。旧分支的只读结果汇总位于其`analysis/il_restart_review.json`，未改历史权重或轨迹，未计算接触做功。
