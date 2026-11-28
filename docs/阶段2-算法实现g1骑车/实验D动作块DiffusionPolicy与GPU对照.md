# 实验D：动作块Diffusion Policy与GPU对照

2026-11-24，全量混合MLP离线误差改善，但新best/final的六起点GPU闭环均0/6通过。final部分推进改善，180°曾转满两圈，但正确踏面净功未过门槛；保留它作MLP基线。用户同意继续做动作块DP IL，再依据基础策略实际表现考虑DPPO。

本次已实现DP IL、权重导出及同六起点GPU评估。用户已完成r1训练及12回合GPU闭环，DP有5/6完整20秒持续运动并保持接触。新增60°功率诊断证实：补计踏板自转后，固定车架近似下正确踏面接触净功+13.27 J，旧曲柄代理为-11.86 J；该新回合前两圈也通过原门槛。整段旧验收未改，完整能量账仍未闭合；原示范/权重不修改。

## 60°GPU功率核验：正确踏面净输入为正（2026-11-24）

来源`output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1_power_audit_phase060`，与前次同一final权重，SHA256为`7eddd333cfe1633fc170c8e3e5bc05fa32208fff112142016fcfed096db76e47`。没有训练更新，仍是固定台架、零初速、曲柄电机/辅助均0。

| 项目 | 左脚/J | 右脚/J | 合计/J |
| --- | ---: | ---: | ---: |
| 旧曲柄单坐标功代理 | -14.668 | 2.812 | -11.857 |
| 原先未计入的踏板相对转动项 | 18.472 | 6.650 | 25.122 |
| 两项合计：固定车架近似正确踏面接触功 | **3.804** | **9.462** | **13.266** |
| 踏板轴轨道力矩功（另一分解口径） | 5.572 | 10.395 | 15.968 |

20秒净转7.795圈，正转96.7%，正确踏面承载左93.35%/右92.10%，双手对握100%，脚最大误差2.57/2.88 cm。末5秒仍净转1.973圈，接触约束整段通过。5.40秒达到2.005圈，**首次两圈按原门槛也通过**，原曲柄代理此时合计+2.754 J。20秒原整段startup_protocol仍仅失败net_correct_work，这是仍使用旧代理的既有判定，没有重写为通过。

本回合实测支持了漏计项的影响：不能把旧代理为负解释成“脚没有向踏板机构输入能量”。每控制区间两项之和与诊断接触功最大差5.96e-8 J，累计浮点差约1e-5 J以内。结果基于真实GPU子步积分，不是CPU重算接触力或人为翻转符号。

限制仍保留：正确踏面固定基座近似输入13.266 J，曲柄阻尼损耗估计16.457 J，相差3.191 J；其他接触、基座/weld功、储能变化、传动等尚未完整核计。两项不能独立闭合整个系统能量收支，不能声称已排除所有其他驱动力或旧六相位整批都已重新合格。当前新诊断只覆盖这一条60°回合。

整段双脚均为正净输入，但后期左脚仍有负功：15～20秒左-0.532/右+2.052 J。可作为后续RL改善协调的方向，不要求基础IL先达到每腿每圈都完美。该策略已值得保留；接下来的重点是更新评价与RL功率口径，再做0°和其他采样种子检查。

代码调查还发现，现有D v2的RL foot_power奖励仍接收`RiderGpuEnv.pedal_torque * crank_speed`这一类曲柄单坐标代理，站架配置权重为2。当前DP只做IL，没有使用该奖励，所以这个发现不要求重新训练本轮DP；但在接DPPO前应同步修正/核验评价与RL奖励的口径，不能只改报表。当前尚未更改验收或奖励配置，也未实施DPPO。

只读分析脚本、分段数据和功率曲线在本诊断目录analysis/。此前首轮60°与本轮的首次两圈验收不同，权重未变；不能把不同GPU轨迹的差异说成模型经过训练后改善。五起点持续运动仍来自前一次六相位单种子对照，稳定成功率尚需独立复测。

## r1 GPU闭环：5/6持续踩踏运动，正确输入功待审计

输出`output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1_comparison`。同六起点，全部初始广义速度0，采样种子42，每点单次；这是当前自实现DP的结果，不代表官方DP配置复现。

| 策略 | 完整20秒 | 终止净圈中位数 | 两圈且除功外门槛通过 | 原完整验收 |
| --- | ---: | ---: | ---: | ---: |
| 混合MLP final | 1/6 | 0.964 | 0/6 | 0/6 |
| DP final | 5/6 | 7.431 | 5/6 | 0/6 |

| 初相位 | DP时长/s | DP净圈 | 首次两圈/s | DP整段正确踏面曲柄功代理合计/J |
| --- | ---: | ---: | ---: | ---: |
| 0° | 1.92 | 0.696 | 未达到 | -6.468 |
| 60° | 20 | 7.689 | 5.34 | -22.865 |
| 120° | 20 | 7.080 | 7.48 | -5.073 |
| 180° | 20 | 7.174 | 5.86 | -22.855 |
| 240° | 20 | 8.421 | 4.70 | -25.261 |
| 300° | 20 | 8.125 | 4.70 | -14.544 |

DP五条完整回合正转比例94.9%～98.7%，双手对握100%，正确踏面承载各约92%～94%，脚最大位置误差≤3.09 cm，原接触门槛全程通过。末5秒仍净推进1.763～1.944圈，持续推进明显，不是运行满20秒但原地停转。唯一早停是0°在1.92秒右脚位置误差6.43 cm。MLP的60°虽然20秒接触通过，整段仅0.269圈、末5秒约0.050圈；其他起点多因脚偏离或失载停止。

五个DP完整回合在首次两圈及整个20秒的唯一失败门槛均为net_correct_work。初速0、电机转矩0、曲柄assistance0均由GPU记录核对；仍不据这些字段把驱动力来源审计视为完成，也不把完整合格率改成5/6。

复核12份模型指纹、物理配置和权重哈希一致；DP每4步采样、块前缀逐值对应真实执行记录、历史逐值对应最近2步观测。12个首/末块用保存的初始噪声做CPU重算，最大动作差2.61e-3，明确记录跨设备数值差异，未声称逐值一致。此前单看动作拟合RMSE低估了DP的闭环运动能力，应保留此基础策略而非立即丢弃。每起点仅一次，仍需其他种子复核稳定性。

只读分析、summary.json和comparison.png位于比较目录analysis。已渲染保存的GPU姿态，不重算动力学：`analysis/video_dp_phase060/replay.mp4`为20秒持续运动，`analysis/video_dp_phase000/replay.mp4`为0°失效；ffprobe检查通过。渲染显式选择Mesa EGL软件后端，仅用于展示已有轨迹。

### 净功指标为何需要重新核查

现有指标为每个正确踏面接触关于曲柄轴的力矩乘曲柄速度积分，仅包含广义功`Q_crank*qdot_crank`。本车踏板另有自由转动关节，脚对这个子机构的完整接触功率还包含`Q_pedal*qdot_pedal`，以及非严格固定车架的基座运动项。接触力/点Jacobian的定义参考[MuJoCo API](https://mujoco.readthedocs.io/en/3.3.3/APIreference/APIfunctions.html)。

在当前平行轴、condim=3模型中，`tau_orbit = ((pedal_bearing-crank_axis_point)×F)·axis`，`Q_pedal = Q_crank-tau_orbit`。固定车架近似下的正确踏面接触功为两项广义功之和，不能只按曲柄那一项的正负判断实际输入功。已用解析反例验证：踏板轴在曲柄前方2 cm、接触点在曲柄后方2 cm、向下100 N，曲柄速度1 rad/s、踏板相对速度-1 rad/s时，旧曲柄代理为-2 W，但踏板机构实际接触输入为+2 W。

这证明原代理不等同完整机械输入功，**尚未证明遗漏项足以解释本次GPU全部负值**。现有录像没有保存正确踏面逐子步的完整力/力臂信息，不能从边界帧重算出遗漏项。真实GPU踏板相对转动显著，值得优先测量；车架weld虽位置位移很小，也不能凭位置小就认定约束功严格为0。

新增可选`--audit-pedal-power`，在实际物理子步累加原曲柄功、踏板自转功、固定基座近似接触功、踏板轴轨道力矩功和独立曲柄阻尼损耗；同时记录基座速度。只计算原正确踏面接触，未涵盖其他接触/基座weld功，不是完整全系统能量审计。**原接触与功验收门槛保持不变，不重写本次结果或示范标签。**

新增解析功率、不同踏板转速、接触点速度恒等式及原生CPU子步累计测试；相关75项回归通过。CPU3控制步CLI检查证明诊断字段可保存，不作为GPU物理结论。下一步用当前权重，仅补跑60°一个20秒GPU功率诊断：

```bash
.venv/bin/python -m bicycle_sim.cli.evaluate_pedaling_il \
  --run output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1 \
  --checkpoint final.pt --device cuda:0 \
  --phase-deg 60 --sampling-seed 42 --steps 1000 \
  --audit-pedal-power \
  --output output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1_power_audit_phase060
```

这是新的GPU回合，非现有轨迹的精确回放。先验证施力口径，再做0°和多种子检查，之后再决定DPPO接入；当前不需重新训练、重采MPC或立刻替换DP实现。

## r1正式GPU训练结果（2026-11-24）

输出`output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1`，20000更新完成，耗时214.41秒。保存20个周期权重，40次验证；CUDA实际前向/反向预检成功，10个cuDNN子库均来自.venv，首跑串库问题已通过GPU训练验证解决。

best在20000更新，执行前缀组MSE为5.39901e-4。逐张量核对best与final完全相同，因此本轮无需把它们当两个不同策略评估。

| 更新 | GPU固定验证块执行前缀腿RMSE / rad | 全验证去噪损失 |
| --- | ---: | ---: |
| 3000 | 0.15627 | 0.07118 |
| 6000 | 0.05081 | 0.07370 |
| 10000 | 0.03361 | 0.10109 |
| 15000 | 0.02836 | 0.13119 |
| 20000 | 0.02686 | 0.14863 |

固定验证块的保持当前目标基线腿RMSE为0.01004 rad，当前生成动作误差仍更大。去噪验证损失在4000更新达到最低0.06778后变差，而生成前缀误差继续下降，两种指标不能混为一谈。按预先声明的生成前缀误差选best，最终选中20000是预期行为；不能按去噪损失的最小值直接推断闭环最好。

六个训练冷启动的首步腿目标RMSE，按0/60/120/180/240/300°分别为0.02321/0.01076/0.07031/0.02664/0.02956/0.03685 rad，全部高于各自保持目标的首步基线。冷启动仍是明显拟合薄弱点，尤其120°。这些是训练诊断，不是六起点GPU闭环结果。

只读CPU探针在相同64个验证锚点上比较首步：混合MLP final腿RMSE0.006053 rad，DP采用3组独立CPU初始噪声得到0.02884～0.03075 rad。此处仅比较同一批状态的当前动作；没有向DP提供未来观测，也没有把MLP单步和DP4步的误差直接混比。CPU与CUDA随机数流不同，探针不是GPU验证噪声的逐值重现。相同CPU初始噪声把DDIM20步改100步，执行前缀腿RMSE0.02782→0.02814，无改善，暂不支持仅增加采样步数即可解决。动作范围裁剪的理论执行MSE下界1.48e-6，远低于实际约5.4e-4，裁剪不足以单独解释主要误差。

重新核对归一化：观测均值CPU/GPU差≤2.38e-7、尺度差≤5.96e-8，动作中心/半范围与训练行统计完全一致。未发现保存/加载或归一化统计混用证据。分析脚本、JSON和学习曲线位于r1/analysis；没有改数据或权重，也没有推进仿真。

当前自实现DP的离线动作拟合尚弱于MLP，不能据此否定DP算法本身。先记录现有权重的GPU闭环，不直接接DPPO或只凭噪声损失继续扩训练；若效果差，优先对齐官方核心实现与接口，再评估后续方向。

本轮只测DP final与混合MLP final，同六起点，共12回合：

```bash
.venv/bin/python -m bicycle_sim.cli.compare_pedaling_startup_il \
  --run output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1 \
  --checkpoints final.pt \
  --baseline output/phase2/d_pedaling_il_all_experts_val_v1_seed42 \
  --baseline-label mixed_mlp_final \
  --sampling-seed 42 \
  --device cuda:0 \
  --output output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1_comparison
```

## 模型与控制时序

参考[Diffusion Policy原论文与项目](https://diffusion-policy.cs.columbia.edu/)，采用条件去噪生成动作块、滚动执行短前缀。本仓库以现有PyTorch独立实现时间条件1D U-Net、cosine前向噪声表和DDIM反向采样，不增加diffusers依赖；并非复现原论文全部超参数或结果。

| 设置 | 首版默认值 |
| --- | --- |
| 环境观测 | 原207维，环境定义不变 |
| 网络观测历史 | 最近2步，当前步在最后，共2×207 |
| 动作 | 每步35维全身绝对目标，手臂/手指/腿/腰一起生成 |
| 预测动作块 | a[t]到a[t+63]，64步，共1.28秒 |
| 执行前缀 | 前4步，共0.08秒，再用最新观测采样 |
| 环境控制频率 | 50 Hz；物理步长和控制降采样沿用原配置 |
| 动作块采样频率 | 默认12.5 Hz，每4个环境控制步一次 |
| 扩散训练 | 100个时间步，cosine噪声表，预测epsilon |
| 推理 | 20步DDIM，eta=0；每块从带种子的高斯流取初值 |
| 去噪器 | 时间卷积U-Net、FiLM条件、通道64/128/256，181.3万参数 |
| 归一化 | 观测用训练均值/总体标准差，下限0.05；动作用训练极值中点/半范围，半范围下限0.05 |
| 物理限幅 | 输出仍限[-1,1]，腿目标仍按原2.5 rad/s限速 |

固定初始噪声后，DDIM反向过程不再注入额外噪声；不对多个动作块取平均。GPU物理仍不保证确定性。首版不拆上/下肢，不添加残差控制、规划/IK接管或时序动作融合。

动作标签按训练范围映射到[-1,1]，DDIM的x0也裁到该范围，以避免低信噪比反向步放大残差；近常量通道放宽至至少0.1总宽。生成后还原35维原绝对动作并裁到物理[-1,1]。这保留原动作含义，但IL采样范围由专家范围限定；未来RL若要扩大该支持范围，需要作为独立改动核验。

启动时不足2步历史，重复当前首帧；之后历史在**每个环境控制步**更新，包括执行旧块的步。严格对齐`obs[t-To+1:t+1] → actions[t:t+Tp]`，没有一个控制步的偏移。后续DPPO应保留这一完整时序和归一化约定。

## 数据与连续窗口

使用已封存的`output/phase2/d_pedaling_all_experts_v1`，加载再次核对包/scene/原始源文件哈希。保留整轨迹划分：4435条训练、561条验证，六条新相位全部训练。训练和验证不共享轨迹/窗口；旧验证仍来自相关初态族，不代表广泛泛化。

当前4996条数据的源步号全部连续，可以从该包直接构建序列。构建器同时检查episode_id和source_step，跨轨迹或步号缺口即切段，不跨缺口拼接。未来若去重造成缺口，应回到原始连续源构建窗口。

每个锚点必须有完整未来64步标签。仅观测历史在段首重复首帧，不补未来动作，不把末尾伪造成驻留。默认训练3616个窗口、验证435个窗口（两段各187/248）；每个训练锚点等概率，六个新冷启动窗口全部保留。窗口高度重叠，不是3616条独立示范。各段最后63个位置不能作锚点，但仍可作为前面窗口的未来标签；实际来源比例记录在dataset_split.json。没有额外相位/纠正配额、物理扰动或新示范。

## 训练、验证与保存

AdamW lr1e-4、weight decay1e-6、batch128、梯度裁剪1。500更新warmup，然后cosine衰减到初始lr的10%。监督为标准化动作的噪声预测；腿组权重4，手臂/手指/腰各1，组损失除7，对64步平均。它与MLP的直接动作回归目标不同。

EMA参数用于导出与验证，上限衰减0.999，早期按更新数快速跟随。每1000更新保存checkpoint_N.pt，每500更新比较best.pt，结束另存final.pt。pt包括EMA去噪器、归一化、扩散设置和更新数，不含优化器、调度器或续训状态。

每500更新执行：

1. 在全部435个验证窗口上，用固定时间步/固定噪声计算去噪损失。它不能与MLP动作MSE直接比较。
2. 固定选择64个验证窗口，含两段首个窗口并均匀覆盖剩余位置，以固定初始噪声执行20步DDIM。按前4步的原始动作单位组MSE比较best。选点/噪声不随更新变化，不用闭环结果选best。
3. 单独记录六个训练冷启动窗口生成的首步误差。这是训练诊断，不是留出验证，不参与best选择。

可用`--validation-samples 435`覆盖全部验证窗口，增加验证开销。best依然不保证闭环最好，必须同时测best/final。每100更新打印训练进度、耗时及粗略剩余估计。保存run.json、dataset_split.json、行标签、窗口索引、training_history.json、results.json和scene，供审计。

## GPU命令

训练，输出必须用新目录：

```bash
.venv/bin/python -m bicycle_sim.cli.train_pedaling_diffusion \
  --dataset output/phase2/d_pedaling_all_experts_v1 \
  --output output/phase2/d_pedaling_dp_chunks64_v1_seed42 \
  --device cuda:0 \
  --updates 20000 \
  --batch-size 128 \
  --prediction-horizon 64 \
  --execution-horizon 4 \
  --save-every 1000 \
  --eval-every 500
```

CUDA不可见会明确报错，不回退CPU。显存不足可另开新目录用batch64。不把DP权重交给skrl普通高斯actor加载。

训练后同六个零速起点，对比**混合MLP final**与DP best/final，共18回合：

```bash
.venv/bin/python -m bicycle_sim.cli.compare_pedaling_startup_il \
  --run output/phase2/d_pedaling_dp_chunks64_v1_seed42 \
  --checkpoints best.pt final.pt \
  --baseline output/phase2/d_pedaling_il_all_experts_val_v1_seed42 \
  --baseline-label mixed_mlp_final \
  --sampling-seed 42 \
  --device cuda:0 \
  --output output/phase2/d_pedaling_dp_chunks64_v1_seed42_comparison
```

固定一个种子仅便于首轮排查，不是稳定成功率统计。有改善后再换新输出目录，以sampling-seed43/44复测。如要检查4步前缀的开环误差，可在比较命令加`--execution-horizon 1`，用新目录；每控制步重采样，推理开销约增加4倍，物理配置与动作定义不变。

单回合诊断仍用原入口：

```bash
.venv/bin/python -m bicycle_sim.cli.evaluate_pedaling_il \
  --run output/phase2/d_pedaling_dp_chunks64_v1_seed42 \
  --checkpoint final.pt --device cuda:0 \
  --phase-deg 0 --sampling-seed 42 --steps 1000 \
  --output output/phase2/d_pedaling_dp_chunks64_v1_seed42_final_phase000
```

评估自动识别DP格式，沿用原固定台架、零电机、正确踏面接触/做功、两圈及首个失效停止的判据。继续保存trajectory.npz、policy_inputs.npz和stopped_state.npz；新增sampled_chunks.npz，记录采样控制步、完整历史、动作块和初始噪声。结果同时记录实际采样次数、推理耗时和生效时域。

## 验证与后续

相关65项CPU回归通过：跨轨迹/步号缺口隔离、首步填充、完整未来、DDIM解析检查、固定噪声、动作限幅、逐步历史/前缀对齐、训练专用归一化、EMA导出加载、best误差重算、保存间隔和CUDA不回退。

真实4435/561行、默认64步/181.3万参数模型的3更新CPU流程通过；随后原生CPU5控制步诊断完成。两次采样恰在控制步0/4，执行输出恰为首块0～3及下一块第0步；第二次采样历史恰为第3/4步观测。临时权重仅验证接口，无预训练质量，CPU回合不计GPU骑行验证。正式GPU训练待用户本地执行。

DPPO尚未实现。后续需按去噪过程的策略概率和环境动作块建立RL训练；参考[DPPO官方实现与说明](https://github.com/irom-princeton/dppo)。当前先验证DP IL是否改善基础策略，不预先承诺探索或纠错能力。

## 首次GPU启动：cuDNN库混用修复（2026-11-24）

用户首次GPU启动在第一个Conv1d前向报`CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`，尚未执行优化更新。虚拟环境为PyTorch2.15.0+cu132，pip cuDNN9.26完整；但LD_LIBRARY_PATH包含`~/.local/lib/python3.10/site-packages/nvidia/cudnn/lib`。只读诊断复现：按soname加载运行时编译引擎会命中旧Python3.10库，并因`libcudnn_graph.so.9`符号缺失失败；按虚拟环境完整路径加载可成功。不是没有安装cuDNN。

新增`bicycle_sim.cuda_libraries`：发现当前解释器site-packages下NVIDIA及torch库目录，只对本次进程优先这些目录；若需调整，则exec一次，让新进程在导入torch前获得正确动态库路径。未修改shell配置或全局库、未禁用cuDNN，也未改DP模型或采样配置。库路径优先级的用途可参考[NVIDIA动态库运行说明](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.6.0/installation/build-run-cudnn.html)。

DP训练、既有IL评估和六相位比较的CLI均自动接入。DP训练另在创建输出目录前执行：按soname加载全部pip cuDNN子库，检查真实已加载路径，并对实际去噪器完成CUDA前向和反向。该检查不做优化更新，并恢复随机数状态；成功诊断写入run.json。仅CPU检查不会声称GPU卷积通过。

可以单独查看当前环境的库加载结果：

```bash
.venv/bin/python -m bicycle_sim.cuda_libraries
```

本代理已验证10个cuDNN子库均从.venv加载，相关71回归通过；真实数据CPU短训练已用于核验启动路径。CUDA仍不可见，实际GPU卷积前后向待用户本地验证。

第一次失败目录`d_pedaling_dp_chunks64_v1_seed42`只留下数据/配置，无权重和训练历史，保留供调查。重试用新目录，无需重装依赖：

```bash
.venv/bin/python -m bicycle_sim.cli.train_pedaling_diffusion \
  --dataset output/phase2/d_pedaling_all_experts_v1 \
  --output output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1 \
  --device cuda:0 \
  --updates 20000
```

重试成功后，对比命令的`--run`与`--output`也应改为r1目录；原MLP基线目录不变。

## 后续口径修订与验证入口（2026-11-24）

评估默认已改为正确踏面接触点功，RL环境也接通同一周期积分；旧曲柄项和旧判定同时输出。上述历史诊断与结果保留，复现旧判据须显式加`--power-definition legacy-crank`。保留r1/final.pt，新增六起点×三个采样种子验证入口，0°优先；命令、指标字段及新RL配置见[接触点功率口径与多种子验证](实验D接触点功率口径与多种子验证.md)。相关215项回归通过、4项CUDA测试跳过，真实权重任务表已检查；新GPU验证待本地执行，DPPO尚未实现。


### 2026-11-24：按用户要求停用接触做功统计与奖励

当前D RL/MPC已删除接触功率奖励/代价，默认不计算或输出接触做功；评估及起步/恢复/纠正示教筛选删除合计和每腿做功门槛。正转、转速、净圈数、正确接触、抓握和零电机要求保留。旧权重、历史数据及物理模型不改，旧参数只为元数据兼容保留且无效。此前接触点功率版本属于历史方案；当前协议为startup_contact_only_v3。说明与复测入口见[停用接触做功统计与奖励](实验D停用接触做功统计与奖励.md)。


### 2026-11-24：参考官方仓库接入DPPO

官方仓库已下载并固定cc7234ad7ff39a8f32de3af903606723a16f0648；核心去噪PPO已适配现有DP U-Net和归一化。保留64步预测/4步执行/原20步采样，仅末5步参与微调；提供critic预热、冻结IL参考约束、六相位零速训练、零更新确定性/探索预检、独立并行评估与best/final导出。停止接触做功统计及奖励的要求继续生效。官方loss数值对照、现有权重确定性动作导入误差0及原生CPU更新/加载流程通过；GPU及实际训练效果尚待本地验证。此前“DPPO尚未实现”的段落属于历史记录。完整命令和实现差异见[从DP接入DPPO](实验D从DP接入DPPO.md)。
