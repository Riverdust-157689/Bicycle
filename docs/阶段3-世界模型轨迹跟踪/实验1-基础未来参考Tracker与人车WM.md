# 阶段3实验1：基础未来参考 Tracker 与人车联合 WM

本实验从轨迹跟踪出发：actor 输入当前人车状态、控制器记忆和未来 n 帧参考，每个控制步输出一次 35 维动作。WM 学习真实交互中的人车联合状态转移；冻结 WM 参数后，actor 通过多步想象中的解析跟踪奖励获得梯度。critic 拟合想象的 λ-return，并为有限想象窗口提供末端价值。

参考了本机 `/home/firedust/robotarm_research/subprojects/square_mimic/square_mimic/models.py`、`trainer.py` 的基础 future-reference 分支。代码在本项目独立适配，不依赖运行那个子项目。不使用该子项目 V10 的未来目标预测 actor，不输出或学习修改参考序列。未引入其后续速度、goal与历史实验；基础分支已有的回报自适应 reset 也尚未移植，目前使用均匀参考帧与零速起点混合采样，不宣称逐行复现。

## 首版范围

先使用已有合格 20 秒示范 `output/phase2/d_pedaling_cem_v3r1_20s_seed42` 的第0回合，沿用同一固定车架、被动传动和负载配置。阶段3首版不是上一轮 DPPO 负载课程的续训，也不同时释放车架、切换负载或要求未见起始相位泛化。先检验这个基础 tracker 能否跟住一条参考。

可通过导出入口选择其他合格的 direct/rate-position 示范。当前导出器接收完整 `demonstrations.npz` 或 `transitions.npz`，需要原207维观测、逐步 qpos/qvel 和执行腿部目标。不能把不连续的IL标签表、只有视频的轨迹或不足边界信息的任意 NPZ 当作参考。

原始腿部 rate-position 示范只用于导出物理参考。新 actor 使用 absolute-position 请求，保留相同限速：上肢为额定姿态附近的绝对偏置、手指为绝对闭合请求、下肢为关节范围内的绝对目标、腰部为额定姿态附近的绝对偏置。重复同一个动作会趋近并保持目标，不积累位移。actor不在示范动作上添加残差。

## 状态和模型

| 内容 | 首版定义 |
| --- | --- |
| 联合状态 x | 63维 qpos + 61维 qvel + 70维控制器记忆，共194维 |
| 骑手 | 骨盆自由根、43个机器人关节及其速度；所有手指保留 |
| 自行车 | 车架自由根、转向、前后轮、曲柄、两个独立踏板的角度与速度 |
| 控制器记忆 | 手臂偏置14、手指闭合6、腿部目标12、腰部偏置3、上一请求动作35 |
| actor 当前状态 | 自由根旋转6D、轮/踏板周期特征、保留曲柄累计角度、速度和控制器记忆，204维 |
| actor 参考 | 每个未来帧的绝对物理目标、相对当前物理状态的误差、有效帧mask；n=25时6725维 |
| 参考时间 | 每执行一个动作，索引增加1；超过末尾的目标重复终点，mask为0 |
| actor / critic | 独立MLP；actor不接显式时钟，critic额外接收有限参考的时间比例 |
| WM | 三层512宽MLP，预测所有自由度的位置切空间增量和速度增量 |
| 旋转 | 自由根用SO(3)增量更新，重新归一化四元数；不直接回归不受约束的四元数 |
| 控制器更新 | 解析复现真实环境的目标限速、闭合范围、上一动作；不由WM任意预测 |
| 骨架关键点 | 从模型的关节、body变换进行可微FK，不另外预测一套可能不一致的关键点 |

WM 含速度积分基线 `q_next = integrate(q, v*dt + learned_delta)`，速度学习残差；没有拟合的线性动力学或外部推进器。WM 输入当前状态、动作和解析得到的本步控制目标。模型损失对自行车位置、骑手位置、自行车速度、骑手速度四组等权，避免自行车自由度较少而被忽略。

参考包绑定物理模型指纹（包含固定车架 equality）、控制参数、源数据及参考文件哈希。运行时重新构建模型，参数不符则报错。`scene.mjb` 保存实际编译模型，视频使用记录姿态，不重新运行动力学。

## 跟踪奖励

所有项均与当前转移终点的参考帧 `tau+1` 比较。未来n帧只用于策略条件，不把奖励错误地对齐到 `tau+n`。

| 项目 | 权重 | 主要误差尺度 |
| --- | --- | --- |
| 机器人关节位置 | 0.15 | 0.25 rad |
| 机器人关节速度 | 0.05 | 3 rad/s |
| 全身14个body关键点位置 | 0.25 | 0.05 m |
| 骨盆方向 | 0.10 | 0.20 rad |
| 自行车车架位置和方向 | 0.15 | 0.05 m / 0.15 rad |
| 自行车车架线速度和角速度 | 0.10 | 1 m/s / 2 rad/s |
| 转向、车轮、曲柄、踏板角度 | 0.15 | 转向0.12 rad，其他0.35 rad |
| 上述自行车关节速度 | 0.05 | 3 rad/s |

各组为 `exp(-mean(normalized_error²))`，加权得到 `[0,1]` 的 tracking。奖励为 `dt*(tracking - 0.01*mean((action-previous_action)²))`，真实/预测物理失败另扣1。曲柄比较累计角度，差整圈不能视为跟踪正确；车轮和踏板方向按周期比较。

原D环境奖励返回值不用于本实验的训练。足底/接触做功统计和奖励均关闭。真实仿真仍逐物理子步检查手指对握、正确踏板接触面、离踏/失握时间和足部偏离，接触约束失败会结束回合。几何跟踪分高不等于已经证明接触力正确。

## 训练配方

配置：`configs/tracking/tracker_wm_v1.json`。

- 24个GPU并行环境，控制50Hz。actor每步重新决策并执行一步，无动作块。
- actor、WM、critic从头初始化。actor末层偏置为第0帧的常数保持请求，避免从全范围关节中点开始；没有BC预热，不载入旧IL/DPPO权重。
- 训练 reset：80%概率在第0至N-1帧均匀采样，20%概率指定第0帧零速开始；恢复对应qpos/qvel和控制器记忆，不加速度、相位或姿态扰动。中途参考状态本来有速度，只有第0帧要求全零速度。没有时间bin、回报优先级或困难段重采样。
- 中间帧reset是冷求解器状态初始化：不步进、不额外稳定，warmstart清零。它不宣称复原了原GPU示范的全部接触求解器状态。
- 只有真实策略交互进入replay。每个 WM 小批次做8步开环递推监督；窗口不跨回合、不跨重置、不跨环形缓存覆盖边界。动作仅为真实WM转移输入，不作为actor标签。
- 有完整8步窗口后开始交替更新，不设WM误差门槛。每个可训练vector step平均0.4次联合更新；每次为10个WM小批次、1次actor想象更新、5轮×4批critic拟合。独立预热为0。
- WM batch128；actor batch64；想象H=32，即0.64秒。未来参考n=25，即0.5秒；n与H独立。
- actor目标为窗口内折扣奖励之和加末端critic价值，整体除以H；gamma=0.99、lambda=0.95。更新actor时冻结WM和critic参数，但保留对输入状态/动作的梯度。
- 真参考终点和预测物理失败不bootstrap；想象窗口截断才bootstrap。失败后的样本停止推进，不能跨终点学习虚构的奖励。
- 默认墙钟预算1小时，包含初始化、采集、更新、周期保存和周期评估。已开始的联合更新完整结束后检查预算，最终保存和最终评估在循环后执行，因此实际墙钟可能超过预算。

### 窗口与采样口径（2026-11-24调整）

初始H=64沿用了先前MPC超过1秒前瞻的考虑，并没有WM误差或学习效果验证支持。MPC使用仿真器前推，WM使用学习到的动力学，多步误差和梯度可靠性需要另外验证。本轮缩到H=32，减小递推误差累积与计算开销；窗口外由critic提供末端价值。WM监督窗口仍为8步（0.16秒），不能把32步想象误认为32步真实监督。

原n=10在50Hz下只有0.2秒，短于Square基础设置的10帧/20Hz=0.5秒；因此改为n=25。参考是连续稠密的tau+1至tau+25帧，不随机抽帧、不按bin取代表帧。每个真实步和想象步均重算相对当前状态的未来参考，所以n不必大于等于H。旧参考包不依赖n和H，无需重新导出；修改n会改变网络输入维度，使用新训练目录。

采样分三处：真实环境重置采用上述80%均匀帧+20%起点混合；WM从真实replay中均匀、有放回地抽合法连续8步窗口；actor从replay中均匀、有放回地抽真实状态及其参考索引作为想象起点。后两者按缓存条目均匀，而非按参考时间或相位均匀。真实探索是在每个35维动作分量加标准差0.05的独立高斯噪声，再裁剪到[-1,1]。

作为对照，Square的`reset_sampling.py`按每1秒一个时间bin划分参考；本轨迹20秒若采用该规则会有20个bin，每个50帧。其概率为50%均匀bin、40%偏向低归一化回报bin、10%困难度历史记忆，选中bin后再均匀抽帧，回合结束后更新回报EMA。当前Bicycle并未接入该机制，不能把它描述成当前训练配方；即便后续引入，也只改变真实环境的reset，不等于对replay做优先采样。

真实手脚接触丢失计时器不属于首版WM预测状态；想象中使用的是几何跟踪和车架/骨盆失败判据，真实接触终止更严格。应对照 `imagined_tracking` 与真实零速整段评估，警惕模型误差被actor利用。首版不因WM loss低就宣称真实策略合格。

## 命令

本次已经导出以下参考包，无需重复导出。需要重新生成时使用一个新目录：

```bash
.venv/bin/python -m bicycle_sim.cli.prepare_tracker_reference \
  --source output/phase2/d_pedaling_cem_v3r1_20s_seed42 \
  --episode 0 \
  --output output/phase3/tracker_reference_20s_v1
```

正式GPU训练：

```bash
.venv/bin/python -m bicycle_sim.cli.train_tracker_wm \
  --reference output/phase3/tracker_reference_20s_v1 \
  --config configs/tracking/tracker_wm_v1.json \
  --future-frames 25 --imagination-horizon 32 \
  --device cuda:0 --seed 42 \
  --budget-seconds 3600 \
  --output runs/stage3_tracker_wm_h32_n25_seed42
```

短GPU联调去掉显式的 `--imagination-horizon 32`，增加 `--smoke` 并改用新输出目录。这会使用小网络、H=4和24个vector step，只检验GPU调用链；不是默认H=32的学习结果。显式CLI参数优先于配置及联调默认值。

显式CPU联调只用于接口回归：

```bash
.venv/bin/python -m bicycle_sim.cli.train_tracker_wm \
  --reference output/phase3/tracker_reference_20s_v1 \
  --cpu-diagnostic \
  --output /tmp/bicycle_tracker_wm_cpu_check
```

训练不自动回退CPU。CPU联调的评估只执行8步，不能视为完成20秒参考。

独立评估及可选视频：

```bash
MUJOCO_GL=egl .venv/bin/python -m bicycle_sim.cli.evaluate_tracker_wm \
  --run runs/stage3_tracker_wm_h32_n25_seed42 --checkpoint best.pt \
  --device cuda:0 \
  --output output/phase3/tracker_wm_h32_n25_seed42_best_eval \
  --video
```

## 文件与指标

- `initial.pt`、每1000个vector step的 `checkpoint_*.pt`、`final.pt`；每1000步进行真实整段评估，另保存 `best.pt`。1个vector step = 24个真实控制转移，不等于1次optimizer更新。
- `best.pt`首先比较 `coverage_adjusted_tracking`，相同时再比较是否走完参考和平均tracking。`coverage_adjusted_tracking = sum(已执行步tracking)/参考总步数`；未执行的剩余部分计0，避免早期失败但短段均分高的权重获选。
- `reference_completed`只表示从第0帧连续走到参考终点且没有触发物理/接触失败。仍需结合tracking各组、曲柄圈数和视频判断是否跟上，不能当成自由骑行成功。
- `collected_tracking`：本次训练采集步的均值；训练可能从中途reset，不能替代从零起步的连续评估。
- `wm_bike_position/velocity` 与 `wm_rider_position/velocity`：归一化多步状态误差，越小越好，不是米或弧度。
- `tracking_rmse`：自行车位置/方向/线速度、转向、曲柄累计角度/速度和机器人关节误差，带实际单位；不能只看加权平均分。
- `imagined_tracking`：WM想象中的分数；与真实评估差距过大需要调查模型误差。
- `completed_episodes`：训练结束回合数，包含失败和中途参考片段到达终点；不是成功率。
- `evaluation/*/trajectory.npz` 保存真实人车状态、目标qpos、动作和各组跟踪曲线；没有contact work/power字段。
- 本文初版权重仅保存actor、WM、critic和计数；新增续训入口兼容这些旧权重，新权重增加优化器等状态，最新/最终checkpoint还保存replay。恢复时开启新仿真回合，详见[续训与道路配置](续训与道路配置.md)。

## 验证范围

已完成可微FK对照MuJoCo、SO(3)积分对照、控制器限速对照、全部自行车关节奖励敏感性、回放窗口隔离、32/64步actor梯度、权重保存加载与CPU端到端测试。GPU学习效果需要在本地运行；CPU短联调不证明已经学会踩踏。

CPU联调后附加的整段检查中，24步短联调权重可以保持20秒但曲柄净转接近0，平均tracking约0.677，曲柄累计角度RMSE约26.9 rad。这只是未训练好权重的接口检查，说明“走到参考终点”与“跟住参考”必须分开。WM在原地状态上的一步预测误差小，也不能证明已学会有效动作的动态响应。正式GPU实验应同时查看覆盖跟踪分、各组分数、曲柄误差和执行视频。
