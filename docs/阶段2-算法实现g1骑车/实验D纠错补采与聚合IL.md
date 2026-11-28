# 实验D：失误前接管、纠错补采与聚合IL

2026-11-23。已实现采集/训练入口，本机原生CPU流程与测试通过；**GPU纠正采集及新学生闭环尚未运行**。固定台架，保留原接触约束、负载、零曲柄电机及207观测/35动作定义，不接入自由骑行。

## 本轮目的与状态选择

旧6000步`final.pt`在GPU回合2.86秒完成首圈，3秒后推进退化、往复振荡，最终14.68秒右脚几何超限。优先在2.4、2.6、2.7秒接管，每支继续3秒。4000步`best.pt`可另从2.2秒附近补采。不是等掉脚后再强行恢复，也不是直接按相位抄原教师动作。

原轨迹只有qpos/qvel及末端完整快照，不能只拿早期qpos/qvel冒充完整恢复。GPU旧轨迹在2.4秒重放时腿目标误差为0，但qpos最大误差0.121302、qvel最大误差0.452959，超过门槛；模型指纹和主要求解器选项一致，尚未定位GPU计算中具体的偏差来源。**当前优先在actor实际闭环运行中直接捕获完整快照**，补采入口从对应快照恢复；旧数据无快照时才尝试严格动作重放，超差仍停止。保存的完整状态包含`mjSTATE_INTEGRATION`、控制器目标/历史动作、时钟、统计缓存和连续接触丢失计时器。保存状态带模型/配置摘要及后端标记。GPU回放默认要求qpos最大偏差≤0.02、目标偏差≤1e-5 rad；同时报告qvel/观测误差。超限停止，避免静默改用已偏离的接管状态。

同一快照分叉：先运行actor作为诊断对照，恢复后再交给采样规划教师。恢复检查积分状态完全相等、观测最大误差≤2e-5。GPU另做克隆/候选重复滚动一致性检查；失败保存诊断并停止。接管后的规划启动时钟保持原回合时间，不重新进入零速启动ramp。

## 动作、接触和数据契约

学生仍为同一个全身actor，双腿和上肢均输出全量动作，腿目标保留2.5 rad/s速率限制。规划器内部保留变化量参数化搜索；每次真正步进前映射成当前目标对应的绝对位置动作。采集的标签和`previous action`观测都是**实际执行的绝对动作**，接管第一帧的历史不清零。旧rate-position教师入口保持兼容。

每个实际2 ms物理子步继续检查匹配的脚底与对应踏板上表面、法向和面内范围，积累真实求解器接触力。新增诊断：左右正确接触世界系平均力向量、左右曲柄平均力矩；同时保存腿关节位置及边界执行器力矩。停转时仍可观察力矩，不用做功除以接近零的转速估计。接触功仍是“正确接触力矩×曲柄中点角速度”的代理量，不是完整踏板自由度机械功。

短纠正片段单独使用`accepted_correction`，不冒充原有≥5秒完整示范。自动接收要求：

- GPU物理、请求步数全部完成；无物理/接触终止、无超时、曲柄电机为0。
- 时长≥2秒、净转≥1圈、正转边界比例≥80%、结束转速≥1 rad/s。
- 两脚正确接触总净功为正；左右各自正确踏面承载比例≥80%。
- 两手各自子步对握比例≥95%，同时位于指定抓握区域的边界比例≥95%。
- 原有路径接触约束仍有效：双脚同时连续失载≤0.04秒、每脚≤0.30秒、每手失握≤0.15秒、最大脚几何误差≤6 cm。

若原教师设置更严，采用更严门槛。允许某条短分支单腿净功为负，避免强迫每腿在所有局部窗口都正功。以上筛选不能替代新学生的20秒闭环验证。

actor失败动作只存诊断，不作为BC标签。学生访问的接管状态由规划器重新求动作，再采其连续纠正轨迹；不是将整条失败轨迹当正示范。原生CPU分支明确标为诊断，训练器拒收。训练加载时再检查后端、模型配置、克隆检查、接触/电机、目标速率、完整动作历史和接收指标。

## 第一步：GPU小批接管

在项目根目录、已有虚拟环境中执行。先重新运行6000步actor，在真实经过接管点时保存完整快照。新运行可能与旧轨迹略有不同；这次纠正以新运行实际访问的状态为准，不宣称精确还原了旧轨迹。

```bash
.venv/bin/python -I -m bicycle_sim.cli.evaluate_pedaling_il \
  --run output/phase2/d_pedaling_il_absolute_20s_seed42 \
  --checkpoint final.pt --controller actor \
  --backend gpu --device cuda:0 --steps 1000 \
  --snapshot-times 2.4 2.6 2.7 \
  --output output/phase2/d_pedaling_il_6k_gpu_with_snapshots_v2
```

`boundary_snapshots.json`记录实际保存/未到达的安全锚点及快照、轨迹、输入和权重哈希。若新运行提前失败，不会伪造缺失快照。采集入口优先读取此清单，恢复后核对控制时钟、qpos/qvel、腿目标、历史动作和观测与该次来源帧一致；不再走reset动作重放。

然后先跑一个接管点，检验这类学生状态是否仍处于教师可纠正范围：

```bash
.venv/bin/python -I -m bicycle_sim.cli.collect_pedaling_corrections \
  --source-rollout output/phase2/d_pedaling_il_6k_gpu_with_snapshots_v2 \
  --anchor-times 2.4 \
  --steps 150 \
  --candidates 64 --horizon-steps 64 --iterations 2 --execute-steps 4 \
  --backend gpu --device cuda:0 \
  --output output/phase2/d_pedaling_corrections_6k_anchor24_seed42_v3
```

控制周期20 ms，64步前瞻1.28秒；每轮最多64候选×2次CEM迭代，每候选完整模拟前瞻。执行4步/0.08秒后再规划，名义重规划12.5 Hz。3秒分支约38次规划；候选在GPU批环境内并行，不是64个串行完整回合。接管处困难可能导致全部候选不可行，这时保留诊断并结束该分支，不自动放宽约束。

先查看根`results.json`中`accepted_branches`和分支teacher的`failed_gates`、净转角、末速度，再对照actor及`plans.json`。单支通过后可继续：

```bash
.venv/bin/python -I -m bicycle_sim.cli.collect_pedaling_corrections \
  --source-rollout output/phase2/d_pedaling_il_6k_gpu_with_snapshots_v2 \
  --anchor-times 2.6 2.7 \
  --steps 150 \
  --candidates 64 --horizon-steps 64 --iterations 2 --execute-steps 4 \
  --backend gpu --device cuda:0 \
  --output output/phase2/d_pedaling_corrections_6k_anchor26_27_seed42
```

输出目录必须新建，避免覆盖旧数据。若一个接管点就失败，先调查其候选可行性与动作/力矩，再决定提早接管或调整搜索；不要直接启动大量采集。

需要4000步对照时，先对`output/phase2/d_pedaling_il_absolute_20s_100k_seed42`的`best.pt`重新运行评估，使用`--snapshot-times 2.2`保存完整锚点，再把该新评估目录作为source，接管时间设为2.2，使用另一输出目录。

## 文件与视频

根目录保存`run.json`、`results.json`、`replay_check.json`、`scene.xml`。每个`anchor_XXXX/`含`clone_check.json`及`actor/`、`teacher/`；XXXX为原回合控制步数，例如2.4秒对应`anchor_0120`。

每支保存`start_state.npz`、`stopped_state.npz`、`trajectory.npz`、`transitions.npz`、`plans.json`、`results.json`和渲染元数据/场景。拒收分支仍保留文件。渲染示例：

```bash
MUJOCO_GL=egl .venv/bin/python -I -m bicycle_sim.cli.render_rider_probe \
  output/phase2/d_pedaling_corrections_6k_anchor24_seed42_v3/anchor_0120/teacher \
  --frame-stride 1 --slow-motion 4 \
  --output output/phase2/d_pedaling_corrections_6k_anchor24_seed42_v3_render
```

`actor/`可用同样命令渲染；这只回放已保存姿态。

## 第二步：原示范＋合格纠正数据训练

前两次采集完成后，可混合训练；不合格分支自动排除。没有任何合格分支则明确报错，不静默退回原始IL。

```bash
.venv/bin/python -I -m bicycle_sim.cli.train_pedaling_il \
  --source-run output/phase2/d_pedaling_cem_v3r1_20s_seed42 \
  --validation-run output/phase2/d_pedaling_cem_v3r1_h64_seed42 \
  --correction-run output/phase2/d_pedaling_corrections_6k_anchor24_seed42_v3 \
  --correction-run output/phase2/d_pedaling_corrections_6k_anchor26_27_seed42 \
  --correction-fraction 0.5 \
  --updates 20000 --batch-size 256 --log-every 250 \
  --device cuda:0 \
  --output output/phase2/d_pedaling_il_absolute_corrected_v1_seed42
```

从头训练同一结构actor，35维联合拟合，腿组权重4、其余组各1。每批约一半原教师、一半合格纠正数据，防止只有少数纠正帧被淹没。输入归一化仅用训练数据，按同样混合比例计算统计，导出时折叠到首层；运行时仍直接使用原207观测。

若至少有两支合格纠正分支，最后一整支留作纠正验证，其他进入梯度；只有一支时全部用于训练，明确记录没有纠正留出。相邻接管点共享原轨迹，分支留出仍不等于独立回合泛化验证。原独立5秒教师始终只验证。`best.pt`按两类验证group loss等权均值选取；无纠正留出则仍按原教师验证。保存原教师`dataset_absolute.npz`供教师对照重放，实际混合训练标签另存`training_labels.npz`，并记录每支来源/哈希/帧数。

训练日志分别提供`original_validation_loss`与`correction_validation_loss`及各动作组误差；`results.json`记录选权规则。离线损失下降不代表闭环通过。

## 第三步：新学生闭环

```bash
.venv/bin/python -I -m bicycle_sim.cli.evaluate_pedaling_il \
  --run output/phase2/d_pedaling_il_absolute_corrected_v1_seed42 \
  --checkpoint best.pt --controller actor \
  --backend gpu --device cuda:0 --steps 1000 \
  --output output/phase2/d_pedaling_il_absolute_corrected_v1_seed42_gpu_best
```

`final.pt`另用新目录再测。检查20秒是否持续完成多圈，首次减速/反转和接触偏离是否后移；不能只看坚持时长或累计正功。若又出现新失误，用新轨迹重复接管补采，而不是将失败动作直接加入标签。

## 本机验证范围

原生CPU的4候选×4步小前瞻流程已完成回放、同快照两分支、2次规划、每支4步执行及保存。恢复积分状态/观测误差均为0；原生重复下一步动作得到完全相同积分状态与接触功。原始20秒示范另做20更新IL冒烟，权重导出正常。新增测试覆盖状态恢复、全量动作/历史、停转力矩、筛选、GPU来源过滤、整支留出、均衡采样、混合训练与导出。

本机没有可见CUDA，因此没有宣布GPU接管、纠正数据质量或新学生闭环成功。CPU诊断输出位于`output/phase2/d_corrections_native_pipeline_verified`；不会作为训练示范。

整套回归结果：256 passed、9 skipped（76.42秒）；随后涉及快照标志/训练日志的相关复测通过，新增接触力几何顺序测试后纠错测试共10项通过。原生分支的5帧渲染冒烟完成，CPU标签正确，产物在`output/phase2/d_corrections_native_pipeline_verified_render/`。

2026-11-23重放偏差修复验证：相关测试78 passed、1 skipped；CPU实际actor快照0.04/0.08秒两个锚点读取、哈希绑定、无重放恢复、actor/MPC接管均完成，状态及观测恢复误差0。产物为`output/phase2/d_corrections_snapshot_source_native_v2`、`output/phase2/d_corrections_snapshot_pipeline_native_v2`。GPU新路径仍待用户运行验证。

### Warp状态数组类型修复

GPU恢复已捕获快照时，`wp.from_numpy`未指定dtype，会把二维NumPy float32数组推断成一维向量数组，导致`set_state`拒收。已显式指定`dtype=wp.float32`，保持`(1, state_size)`二维标量数组；快照文件格式和数值不变。原v2评估已保存120/130/135步安全边界，无需重新评估；只需新输出目录重试采集。新增测试在CPU设备上直接运行真实MuJoCo-Warp get_state/set_state内核，验证两次set_state参数类型/形状和恢复误差为0；这是接口测试，不代表GPU规划已成功。

## 首轮GPU同状态接管结果：推进改善，分支尚未接收

运行`d_pedaling_corrections_6k_anchor24_seed42_v3`完成。2.4秒完整快照恢复积分状态/观测误差均为0；GPU克隆检查通过，初始观测误差5.96e-8，重复滚动最大相位差4.77e-7 rad，最大代价差3.34e-6。

| 指标（接管后3秒） | actor对照 | MPC教师 |
| --- | ---: | ---: |
| 净曲柄圈数 | 0.060668 | 1.015034 |
| 正转边界比例 | 44% | 100% |
| 结束转速rad/s | -1.104687 | 0.333171 |
| 左/右正确踏面承载比例 | 99.13% / 98.80% | 89.13% / 96.73% |
| 左/右正确接触净功代理量J | 3.0585 / -0.6443 | 2.3242 / -0.4099 |
| 双手各自子步对握比例 | 100% | 100% |

MPC仅`finishes_moving`未过（需≥1 rad/s），`accepted_branches=0`，当前不得作为合格纠正数据加入IL。两支均无物理/接触失败及曲柄电机介入。actor接触良好仍基本原地振荡，再次说明接触率和累计功不能替代推进指标。

MPC接管相位从352.53°到717.94°，确实越过了起始近整圈状态；最终又在接近下一整圈位置减速。最后低于1 rad/s仅持续已观测的0.04秒（5.38秒0.892、5.40秒0.333），此前该分支也曾在3.32～3.34秒短暂低于1后恢复。因此不能仅凭3秒截断就认定教师已经持续卡住，也不能宣称成功恢复稳定踩踏。

38次重规划耗时320.1秒，36次选中结构化候选、1次残差、1次暖启动；抽查后期仍有35～50个候选可行，无“全部候选拒绝后保持”的停止原因。被实际执行前缀的预测/实测最大相位误差0.00343 rad，95分位4.10e-5 rad；这支持短前缀预测可用，不证明尚未执行的整个1.28秒前瞻正确。最后规划预测未来1.28秒推进3.842 rad，但截断后并未执行完，不能当作真实恢复。

建议下一轮保持动作定义、目标权重、接触和接收门槛不变，在同一2.4秒快照运行6秒（`--steps 300`）并用新输出目录`d_pedaling_corrections_6k_anchor24_seed42_6s`，先验证能否继续跨越多圈、低速是否持续。若6秒仍在整圈附近停滞，再针对该新状态调查接触力矩、关节力矩和可行候选；暂不批量扩展锚点或降低末速度门槛。按本轮耗时估计约10～11分钟，实际随候选计算变化。

分析仅加载保存文件，未重新仿真/训练或修改控制。产物：`output/phase2/d_pedaling_corrections_6k_anchor24_seed42_v3_analysis/{analyze.py,summary.json,comparison.png}`。

## 6秒GPU接管通过：首支合格纠正数据

`d_pedaling_corrections_6k_anchor24_seed42_6s`完成，从相同2.4秒完整快照分别运行actor/MPC各6秒。恢复积分状态/观测误差均0；`accepted_branches=1`，MPC的`failed_gates=[]`，已有300条合格纠正转移。实际调用`load_correction_branches`重新校验后通过，数据SHA256为`84811ab6bcf1370ef44699d2d587103817189e0932c01333dbb911ea3ceeb2b7`。

| 接管后6秒指标 | actor | MPC |
| --- | ---: | ---: |
| 净圈数 | 0.090648 | 2.101791 |
| 正转比例 | 45% | 100% |
| 结束转速rad/s | -0.137082 | 2.183952 |
| 左/右正确踏面承载 | 99.03% / 98.10% | 91.63% / 96.43% |
| 左/右正确接触净功代理量J | 7.1310 / 1.4246 | 5.9191 / -3.8050 |
| 双手各自子步对握 | 100% | 100% |

MPC于原回合5.34秒完成接管后净第一圈，8.20秒完成净第二圈；后3秒仍推进1.079圈，没有演变成actor那样原地振荡。边界转速最低0.738 rad/s，低于1的边界占1%，最长连续低速边界段0.02秒（不是对子步全过程的低速统计）。最大脚误差左2.79/右2.19 cm，最长连续每脚失载左0.052/右0.010秒，双脚同时失载最长0.004秒；曲柄电机始终0。

右腿6秒正确接触净功仍为负，说明恢复推进不等于左右均衡；这一短片段按既定纠正门槛接收，可用于学习脱离学生失误状态，不能宣称每腿均主动贡献或最终骑行策略已学会。后续仍需更长示范及逐圈施力复核。

本次是从相同快照重新采样规划，不是从前次3秒末状态接续。两次前3秒qpos最大差0.4222；在5.4秒，旧3秒运行转速0.333，新6秒运行为1.761。不能声称本次证明了旧3秒末低速状态必然可恢复。75次重规划耗时736.5秒（12.27分钟），实际执行前缀预测/实测最大相位误差0.00584 rad，95分位0.000259 rad；未执行的整段前瞻不计作验证。

建议现在做首轮混合IL，原示范1000条＋纠正300条；默认各半采样。只有一支合格纠正，它会全部进入训练，没有独立纠正留出，因此best仍由原5秒教师验证选择。必须同时测best/final闭环，不能仅凭原教师验证误差断言纠正有效。

```bash
.venv/bin/python -I -m bicycle_sim.cli.train_pedaling_il \
  --source-run output/phase2/d_pedaling_cem_v3r1_20s_seed42 \
  --validation-run output/phase2/d_pedaling_cem_v3r1_h64_seed42 \
  --correction-run output/phase2/d_pedaling_corrections_6k_anchor24_seed42_6s \
  --correction-fraction 0.5 \
  --updates 20000 --batch-size 256 --log-every 250 \
  --device cuda:0 \
  --output output/phase2/d_pedaling_il_absolute_corrected_6s_v1_seed42
```

随后用`evaluate_pedaling_il`分别评估该新run的`best.pt`和`final.pt`，均请求1000步，使用不同新输出目录；建议均加`--snapshot-times 2.4 2.6 2.7`便于后续接管。训练及新学生GPU闭环尚未运行。只有先前旧3秒纠正未过，不应把它也作为正标签混入本轮。

本次分析仅加载保存数据、重验数据契约并生成图，没有修改控制、优化代价或门槛。产物在`output/phase2/d_pedaling_corrections_6k_anchor24_seed42_6s_analysis/{analyze.py,summary.json,comparison.png}`。

## 首轮纠正数据混合IL训练完成，GPU闭环待测

`d_pedaling_il_absolute_corrected_6s_v1_seed42`在CUDA上完成20000更新，耗时25.13秒。原1000＋纠正300条训练、原独立5秒250条验证，纠正采样比例50%，单支纠正全部进入训练、没有独立纠正验证。best在4500更新，验证group loss 9.75165e-5；final在20000更新，验证group loss 1.86388e-4，为best的1.911倍。训练腿目标RMSE从best的0.003001下降到final的0.002248 rad，验证却从0.011697上升到0.014930 rad，出现训练/验证分化。

用导出权重在相同已保存输入上另做分来源推理，得到腿目标RMSE（rad）：

| 权重 | 原1000条训练 | 纠正300条训练 | 原250条验证 |
| --- | ---: | ---: | ---: |
| 旧6000步final | 0.002662 | 0.016430 | 0.014386 |
| 新4500步best | 0.003093 | 0.002674 | 0.011697 |
| 新20000步final | 0.002355 | 0.001849 | 0.014930 |

纠正状态上的动作拟合明显改善，但300条本身用于训练，不能当作独立恢复能力验证。新best改善了原教师验证误差，final更贴合纠正训练但原教师验证更差；需两者都测GPU闭环。原验证中“保持当前腿目标”的基线RMSE为0.010620 rad，仍略低于新best；离线逐帧目标误差不能代替实际推进/接触验收。归一化折叠导出最大动作误差均<1e-6，未发现权重导出异常。

已准备双权重评估脚本（每个请求1000步/20秒、实际失败时停止，同时捕获安全的2.4/2.6/2.7秒完整边界）：

```bash
bash output/phase2/d_pedaling_il_absolute_corrected_6s_v1_seed42_analysis/evaluate_gpu.sh
```

输出分别为`d_pedaling_il_absolute_corrected_6s_v1_seed42_gpu_best`和`..._gpu_final`，需要新目录。脚本未在本机执行（CUDA不可见）。分来源推理分析与训练曲线产物位于`output/phase2/d_pedaling_il_absolute_corrected_6s_v1_seed42_analysis/{analyze.py,summary.json,training_comparison.png}`；本次仅做离线推理和分析，没有重训或修改控制。

## 混合IL双权重GPU闭环失败：失误提前到原接管点之前

用户完成`d_pedaling_il_absolute_corrected_6s_v1_seed42_gpu_best/final`。两者均请求1000步，但分别只执行112/75步。此轮没有证明纠错成功。

| 指标 | best（4500更新） | final（20000更新） |
| --- | ---: | ---: |
| 实际时长 | 2.24 s | 1.50 s |
| 结束净圈数 | 0.396960 | 0.098116 |
| 最大净圈数及时间 | 0.536532 @ 1.94 s | 0.141794 @ 0.76 s |
| 首次边界转速低于-0.1 rad/s（排除前0.15 s） | 1.96 s | 0.68 s |
| 停止时左/右脚位置误差 | 6.236 / 1.178 cm | 7.015 / 2.516 cm |
| 左/右正确踏面承载比例 | 97.05% / 98.75% | 92.93% / 91.60% |
| 左/右正确接触净功代理量 | 1.860 / -6.937 J | 2.434 / 2.550 J |
| 双手区域及子步对握 | 均100% | 均100% |

停止原因均为脚几何位置误差超过6 cm，而非累计失载、抓握或物理终止：best最大连续单脚失载仅0.004/0.006 s、双脚同时失载0；final为0.040/0.044 s、双脚同时0.026 s，均未越过各自0.30/0.04 s门槛。承载比例高不代表脚仍在正确几何区域。曲柄电机均0；没有出现物理异常或非有限输出。

final的左右净功为正也不能当作正确驱动证据：它已多次反转，反向施力且反向运动同样可产生正的力矩×角位移。best右脚负功主要在反转后迅速累积；没有子步力向量/能量全项的情况下，不能据此断言右脚阻力是最初反转的唯一原因。分析脚本按控制边界转速分组的功只是粗分，不能冒充子步方向分解。

本次已有快照的旧6000步来源`d_pedaling_il_6k_gpu_with_snapshots_v2`跑满20秒、净0.720圈、正转40.7%，接触通过但主要振荡；它是本轮纠正真正的来源，和历史旧6000步14.68秒运行不是同一条轨迹。该来源首次明显反转2.58秒。新权重均未到2.4秒，因此请求2.4/2.6/2.7秒的快照全部缺失。不能从新轨迹的qpos/qvel重建未保存的完整失误前状态。

离线核对发现：旧/新训练run的environment配置完全相同；CPU用导出权重重新推理各自GPU保存输入，最大动作误差均<7.2e-7，支持实际加载的是预期权重。新策略从第一个输入就与旧权重不同，单腿关节目标最大差best 0.01192、final 0.01385 rad。对旧学生前2.4秒的相同输入，经过真实绝对目标映射与2.5 rad/s限速后的新旧腿目标RMSE为0.00720/0.00926 rad，最大差0.02961/0.03568 rad。

但不能简单解释成“原数据被忘掉”：在原教师前2.4秒输入上，对教师下一步执行目标的RMSE为旧0.002665、新best 0.003062、新final 0.002523 rad。final原教师拟合更好，闭环反而更差，说明逐帧拟合不足以衡量偏离示范后的纠错。当前训练入口每次随机初始化整个actor，原/纠正50%采样；它不是从旧6000步继续微调，单支连续300条纠正也没有覆盖新策略所有较早偏差。这是当前明确的覆盖缺口；具体主导的接触/动力学机制仍未被同状态闭环对照隔离，每个新权重仅有一次GPU运行。

下一步先做低成本的**同完整状态、三权重接管**：保留来源快照哈希校验，在同一份2.4秒快照上分别运行旧6000、新best、新final各6秒，不做MPC采样、不把学生动作当标签。可选`--repeats 2`观察同一设备上的重复差异。诊断脚本如下（默认新目录，已有则拒绝覆盖）：

```bash
.venv/bin/python -I \
  output/phase2/d_pedaling_il_absolute_corrected_6s_v1_seed42_analysis/evaluate_snapshot_actors.py \
  --repeats 2
```

输出`output/phase2/d_pedaling_il_absolute_corrected_6s_v1_snapshot_actors/results.json`及各权重各次`actor/trajectory.npz`。`accepted_correction=false`和`actor_is_diagnostic_only`是刻意标记，实际比较推进、正转比例、末速和接触，不能将诊断分支计入专家数据。本机仅完成脚本导入/参数检查及既有状态恢复回归，CUDA不可见，未执行这些GPU接管。

若直接接管通过而reset失败，优先保留旧策略初始化，用较小更新和原状态动作约束减少起步漂移，并补采更早的新学生状态；若直接接管仍失败，先增加接管附近多状态、多相位的专家标签覆盖。微调与约束只能减少漂移，不能保证起步行为逐步完全不变，仍需reset和完整快照接管两种闭环验收。目前训练入口尚未提供checkpoint初始化/动作约束选项，本段为后续方案，不是声称已实现。保持同一207观测、35输出全身actor，不增加任务标志，也不冻结上肢或腿部。

分析产物：`output/phase2/d_pedaling_il_absolute_corrected_6s_v1_seed42_analysis/{analyze_closed_loop.py,closed_loop_summary.json,closed_loop_comparison.png,evaluate_snapshot_actors.py}`。本轮没有修改奖励、接触门槛、动作定义或网络训练逻辑。

## 同完整快照三权重接管已完成：final有局部改善，尚未稳定恢复

`d_pedaling_il_absolute_corrected_6s_v1_snapshot_actors`完成各权重两次、各请求6秒接管。所有分支的起始qpos/qvel与来源第120步逐位相同，积分状态及观测恢复误差均0。它们从回合2.4秒开始，视频中的时间仍保留原回合时间。

**之前纠正数据也从2.4秒完整状态出发，没有将转速清零。**原MPC教师及本次六个actor分支的初始曲柄转速均为1.0533868074 rad/s（10.0591 rpm），曲柄角352.52728度；原始qvel全部保留，初始qvel向量范数8.84422。恢复包含MuJoCo积分状态、控制器目标/上一动作和接触监测历史。车架固定不代表曲柄及腿关节静止。因此，这些运行验证的是已有动量下接管，不是相同姿态零转速起动/停滞恢复。

| 权重/重复 | 接管执行时长 | 净圈数 | 正转比例 | 末速rad/s | 接触约束 |
| --- | ---: | ---: | ---: | ---: | --- |
| 旧6000 / 00 | 6.00 s | 0.00946 | 46.0% | 0.1524 | 通过 |
| 旧6000 / 01 | 6.00 s | 0.08677 | 52.3% | 1.2376 | 通过 |
| 新best / 00 | 1.84 s | 0.44719 | 83.7% | -0.2717 | 左脚6.271 cm超限 |
| 新best / 01 | 1.84 s | 0.43726 | 83.7% | 1.8622 | 左脚6.561 cm超限 |
| 新final / 00 | 6.00 s | 1.09990 | 77.3% | 1.1497 | 通过 |
| 新final / 01 | 6.00 s | 1.17669 | 81.3% | -0.5430 | 通过 |
| 原MPC教师参照 | 6.00 s | 2.10179 | 100% | 2.1840 | 通过 |

新final相对旧权重在该接管状态上已有明显推进改善，尚未达到短分支全部性能门槛：00正转比例不足80%，01末速不足1 rad/s且已反转。两次同状态恢复后仍产生一定轨迹差异，不能视为逐位确定的GPU闭环。全部actor都额外带`actor_is_diagnostic_only`，不得被当成合格专家标签。接管状态本身用于纠正训练，不是独立恢复留出集；仍不能宣称通用恢复已学会。新final从reset运行1.5秒失败的结论保持成立，说明起步行为保持与接管稳健性都需改善。

已渲染原始保存GPU姿态的侧视/正视视频，2倍慢放、每2控制帧取一帧，没有重新运行动力学。视频目录：`output/phase2/d_pedaling_il_absolute_corrected_6s_v1_snapshot_actors_render/`，包括`new_final_20000_repeat00`、`new_final_20000_repeat01`、`new_best_4500_repeat00`、`old_6000_repeat00`和`mpc_teacher_reference`各自的`replay.mp4`。同目录`analysis.json`记录全部起始状态核对与统计，`takeover_comparison.png`比较两次重复和原教师的圈数、转速与脚几何误差。

## 数据配方与覆盖审计：一个纠正分支占半批，低速/反转覆盖不足

对实际保存的`run.json`、`training_labels.npz`以及采样/损失代码进行离线审计，未训练新网络或运行新物理实验。结果位于`output/phase2/d_pedaling_il_absolute_corrected_6s_v1_seed42_data_audit/{analyze.py,summary.json,recipe_and_coverage.png}`。

当前训练配方为原20秒1000条＋单接管点6秒300条，256批大小中原/纠正各128条、有放回抽取；纠正按存量仅23.08%，按训练抽取却占50%，每条纠正的预期抽取频率为原数据的3.333倍。20000更新中每条原数据预期抽2560次、纠正8533次，不能把问题简单归于原样本训练次数不足。只有一个纠正接管起点，连续300条并不是300次独立恢复。原5秒250条作为验证，纠正无整支留出；失败actor动作和新接管诊断未被作为正标签混入。

观测第99维为动作前曲柄转速/15。原/纠正数据中转速<=1 rad/s分别30/3条，按当前配方合计只有2%训练抽取；<=0.2 rad/s分别2/0条，合计0.1%；所有1300条都没有负曲柄转速。原示范最初0.5秒25条在整体训练中仅占1.25%，最初2.4秒120条占6%。这并不证明频率低必然导致失败，但明确缺少多种初始偏差和停滞/反转状态的专家监督；重复同一轨迹不会补齐这些邻域。

相位×速度覆盖更能说明问题：新best首次明显反转在203.73度，该180–210度相位箱内有109条专家输入、但<=1 rad/s的为0；新final首次明显反转在61.68度，60–90度箱内有128条专家输入、<=1 rad/s同样为0。两者都已进入没有相应低速示范的状态区域。这个事实说明后续恢复覆盖缺口，尚不能隔离最初减速由哪一关节/接触误差主导。

全身同一actor随机初始化，学习率3e-4，20000更新。损失为`(4*MSE_leg+MSE_arm+MSE_hand+MSE_waist)/7`，各组先取通道均值，左右腿显式权重相同。它是归一化动作MSE，不是等弧度关节MSE：相同rad误差时踝roll相对髋yaw惩罚约111倍，相对膝约32倍。这个隐含加权值得单独核查，但关节对接触的敏感度不同，不能直接断言等rad才正确，也未证实它是本次失败主因。纠正教师的右腿6秒净接触功为-3.805 J，表明该分支本身也没有示范双腿均衡施力；左右采样权重相同不等于专家行为均衡。

还发现一个指标口径问题：训练日志`training_loss`和总体RMSE是1300条全量行平均，原/纠正权重76.92/23.08；实际优化却50/50。新best日志loss7.98836e-6，而实际混合分布的总体loss7.68250e-6；final分别4.08162e-6/3.75264e-6。这不是梯度实现错误，但应该在后续训练中同时记录分来源指标及实际采样配方加权指标，避免将日志误解为正在优化的分布。best只由原5秒验证MSE选择，无法评价新策略起步或接管：本次best接管更差，final恢复较好便是实际反例。

后续建议：先以约20–25%纠正作为当前50%的小对照，起步与同快照接管均验收；单纯降比例不保证有效。新增专家数据优先来自学生实际访问的较早偏差、多相位低速及真实停滞/反转接管状态，而非只延长正常正转轨迹。按独立起点/分支分配采样质量与留出，避免一条长分支支配；起步/正常/恢复可作离线抽样分类，不向策略增加任务标记。保留旧6000初始化、小更新与原状态动作约束是后续减少行为漂移的候选，尚未在当前训练入口实现或验证，不能作为已成功方案。

## 25%纠正采样对照已准备，等待本地GPU运行

按用户决定先只用现有数据检验纠正权重。新run为`d_pedaling_il_absolute_corrected_6s_fraction25_seed42`：仍为同一原1000条、纠正300条、验证250条；每批256条改成原192/纠正64，纠正比例25%，单条纠正的抽取频率约为原样本1.111倍。保持seed42、20000更新、学习率3e-4、batch256、随机初始化、原验证选best、全身动作损失和环境设置。没有提前调整专家采集方案。

为避免同时改变输入分布预处理，本次**输入归一化继续使用原50%配方的统计**。训练CLI新增`--normalization-correction-fraction`，未指定时保持旧行为（跟随`--correction-fraction`）；本次显式指定0.5，单独将采样改为0.25。新增`input_normalization.npz`保存实际mean/scale以便核对。这个对照检验固定预处理条件下采样比变化，不是“25%采样且重算25%归一化”的另一套配方，也未转为旧权重微调。

可在项目根目录一条命令执行：

```bash
bash output/phase2/d_pedaling_il_absolute_corrected_6s_fraction25_seed42_analysis/run_experiment.sh
```

依次完成：

1. 核对当前训练输入/标签与50%参考逐位一致，原/纠正/验证文件哈希一致；检测CUDA，未见GPU则明确停止。
2. CUDA训练20000更新，输出新best/final，不覆盖50%产物。
3. best/final各两次从reset请求20秒GPU闭环；在0.4/0.6/0.8/1.0/1.2/1.6/2.0/2.4/2.6/2.7秒捕获安全完整边界，便于后续定位较早偏差。
4. 从旧来源同一2.4秒完整快照，对旧6000、新best、新final各两次接管6秒；保留真实1.05339 rad/s初速，无MPC采样或新专家采集。新权重使用best/final通用标签，不假定best仍在4500更新。
5. 生成同目录`comparison.json`与`comparison.md`，汇总原50%和新25%闭环，同时核查新实际归一化与固定50%配方相符。

只训练的等价命令：

```bash
.venv/bin/python -I -m bicycle_sim.cli.train_pedaling_il \
  --source-run output/phase2/d_pedaling_cem_v3r1_20s_seed42 \
  --validation-run output/phase2/d_pedaling_cem_v3r1_h64_seed42 \
  --correction-run output/phase2/d_pedaling_corrections_6k_anchor24_seed42_6s \
  --correction-fraction 0.25 --normalization-correction-fraction 0.5 \
  --updates 20000 --batch-size 256 --learning-rate 0.0003 \
  --seed 42 --threads 4 --log-every 250 --device cuda:0 \
  --output output/phase2/d_pedaling_il_absolute_corrected_6s_fraction25_seed42
```

判定以reset持续正向进度、接触安全，以及相同快照接管的推进/正转/末速为准，不能只比较原教师验证MSE。50%参考目前每权重只有一次reset，25%安排两次；快照两方均各两次，单训练种子且GPU存在重复差异，不能把小差别作为稳定统计结论。现有单支纠正没有独立留出，2.4秒仍是训练接管点。

本机CUDA不可见；正式25%训练和GPU闭环尚未执行。本地完成真实1300条的2更新CPU冒烟，25%抽样/50%归一化组合可训练、保存并导出，mean/scale与参考统计逐位一致，导出动作最大误差5.96e-8。该冒烟仅验证代码链路，不作为新实验性能结果。全部正式命令均指向新的GPU输出目录。

## 25%纠正采样GPU对照完成：起步推进改善，旧接管点恢复退步

用户执行完整流程。`check_and_compare.py`再次核对通过：两组训练标签逐位一致、原/纠正/验证哈希一致，25%仍使用50%输入归一化统计，其余训练设置一致。新run完成CUDA 20000更新，耗时28.42秒；best在3500更新，验证loss8.75823e-5；导出最大动作误差best9.24e-7/final8.34e-7。没有引入新示范或改变损失、环境、验收门槛。

| 从reset运行 | 时长s | 净圈数 | 正转比例 | 停止时脚误差 | 结果 |
| --- | ---: | ---: | ---: | --- | --- |
| 50% final原参考 | 1.50 | 0.0981 | 68.0% | 左7.015 cm | 左脚几何超限 |
| 25% final / 00 | 6.80 | 3.1467 | 98.82% | 右6.109 cm | 右脚几何超限 |
| 25% final / 01 | 5.72 | 2.2722 | 98.95% | 左6.190 cm | 左脚几何超限，正确踏面净功也不合格 |
| 25% best / 00 | 1.62 | 0.2651 | 88.89% | 左6.037 cm | 左脚几何超限 |
| 25% best / 01 | 6.74 | 0.8782 | 67.06% | 右6.023 cm | 主要后段停滞，右脚几何超限 |

25% final两次都实际完成数圈，不能仅解释为存活时间延长；但均未执行完请求的20秒，全部仍不合格。00正确踏面净功代理量左右11.242/1.948 J；01为4.484/-5.824 J、合计-1.340 J，说明第二次的正确施力质量仍不稳。该指标不是完整能量收支，不据此断言转动唯一由惯性或其他接触驱动。所有reset双手区域/对握100%，曲柄电机0，物理错误为空。最大失载时间仍未越过0.30秒单脚或0.04秒双脚门槛；停止触发的是6 cm脚位置约束，不能称作已经摔倒或手部抓握失败。

相同旧2.4秒完整快照接管的final对照：

| 配方/重复 | 接管时长s | 净圈数 | 正转比例 | 接触 |
| --- | ---: | ---: | ---: | --- |
| 50% / 00 | 6.00 | 1.0999 | 77.33% | 通过 |
| 50% / 01 | 6.00 | 1.1767 | 81.33% | 通过 |
| 25% / 00 | 1.02 | 0.2357 | 74.51% | 左脚6.672 cm超限 |
| 25% / 01 | 2.62 | 0.5746 | 94.66% | 右脚6.689 cm超限 |

接管观测/积分状态恢复误差均0，保留原1.05339 rad/s曲柄初速。25% best接管两次净圈数分别-0.0357/-0.0550，也都几何超限。重新运行的旧6000对照6秒仅净0.0629/-0.0569圈，仍主要振荡。本轮表明降低单支纠正权重在当前种子下改善了final起步，同时削弱该训练接管点恢复；不是25%已全面胜出，也不能将其定为最优配方。原50% reset每权重只有一次，25%有两次，GPU轨迹不逐位可复现，样本不足以给出统计稳定性结论。

在相同已保存输入上对两组final做CPU离线推理：原教师前2.4秒腿目标RMSE从50%的0.002525变为25%的0.002433 rad；纠正300条从0.001849升到0.002528，纠正接管首1秒从0.001707升到0.002826 rad。拟合变化与两类闭环取舍方向一致，但这些都是训练输入，不是独立验证，也不能直接证明某一关节是首个失误来源。best的原教师验证MSE更优仍未对应更优闭环，不适合单独选后续采集用策略。

后续数据配方建议以25% final为新失误来源、保留50% final及旧接管数据，不继续只靠一个全局比例调节。优先补独立起步邻域、多相位低速，以及25% final新轨迹足部误差增长前的MPC纠正；按独立接管点分层抽样并留出完整分支，避免一条300帧纠正支配全部恢复样本。25% final的脚误差在4–6秒段明显增大，当前完整快照最晚2.7秒；若要精确接管晚段，需要重新实际运行源策略、密集保存当次安全完整边界，不能从旧qpos/qvel重建。该建议尚未执行新专家采集或重训。

产物在`d_pedaling_il_absolute_corrected_6s_fraction25_seed42_analysis/`：`comparison.json/md`为流程对照表；`analyze_results.py`、`result_analysis.json`为来源拟合及停止诊断；`closed_loop_comparison.png`为reset/接管进度与脚误差图。本轮仅核对、离线推理和绘图，未运行新GPU实验。
