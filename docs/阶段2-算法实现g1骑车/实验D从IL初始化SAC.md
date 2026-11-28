# 实验D：从已有IL基础策略开始SAC

本轮把IL定位为有效动作的初始化，不要求它先具备完美的恢复、吸引域或双腿均衡。新专家采集保持暂停；先使用已有25%混合IL的`final.pt`接入在线SAC，直接检验奖励与交互能否改进持续踩踏和接触纠偏。

来源：`output/phase2/d_pedaling_il_absolute_corrected_6s_fraction25_seed42/final.pt`。该权重此前两次GPU起步净推进3.147/2.272圈，6.80/5.72秒脚位置超限，适合作为有推进能力、仍有明显可改进空间的基础。它不是SAC完整checkpoint，不能直接用旧`--resume`加载。来源SHA256为`7de372b18db129a5f996554dacfb9d358cc8c24891962049c24800c9b67581de`。

## 迁移方式

新增`train_rider --initialize-il`，只载入IL的全身actor网络参数，critic、target critic、优化器和回放池由SAC重新初始化。不导入旧示范回报或伪造Q标签，不对暂停的新数据子集继续训练IL。

网络仍为207输入、35输出、256×256 ELU，手臂/手指/下肢/腰部共同训练；环境动作仍为绝对目标，下肢2.5 rad/s限速，没有冻结子策略、任务标志或电机辅助。IL观测归一化已折叠进首层，SAC不再额外改变输入预处理。

原IL均值直接表示动作，旧SAC对网络输出再做tanh，直接复制权重会改变均值。本轮SAC保留网络的动作空间均值，再通过atanh进入高斯潜空间，采样后用tanh回到有界动作；概率计算保留tanh雅可比。确定性动作只在边界内收1e-6，其余与IL相同。配置中的`sac_position_mean=true`会被GPU评估器一致恢复，不能用旧的纯`tanh(net)`评估路径。

这是分布参数化适配，不是围绕IL运行第二套残差策略。全部网络参数继续可训练；但网络输出越过[-1,1]时，均值钳制会使该状态相应通道的梯度饱和，这是当前方案的明确限制，需结合RL表现判断是否后续改用蒸馏到潜空间等方式。

初始化时验证来源类型、207/35维度、环境/奖励/动作兼容性，并在实际保存的1300条来源输入上检查确定性动作映射误差。输出`initialization.json`与完整SAC格式的`initialized.pt`，可用于学习前后的对照。

## 第一轮设置

配置：`configs/rl/bicycle_d_stationary_trainer_il_sac.json`。

- 固定车架、零速起步、无轮地接触、被动附加阻尼0.1 N·m·s/rad，曲柄辅助0。
- 原IL来源的物理、动作、起点和奖励配置保持一致；不在这次同时重设计奖励。
- D的SAC入口只对固定台架、固定课程时钟0开放，避免变化奖励混入旧回放。路上课程的SAC接入不在这次范围内。
- 在线初始采样来自IL初始化的SAC，关闭均匀随机暖场；32768次真实交互转移后开始更新。
- actor学习率1e-5，critic/优化器基础学习率3e-4，梯度范数上限1。
- 初始log_std=-6（潜空间标准差约0.00248），下限-8，降低初始化时全身同时大幅探索的影响。
- 首轮使用固定熵系数0.001，自动熵调整关闭。它是保守的起始超参，不是验证过的最佳探索设置。
- batch256、回放262144条、每个向量步一次梯度更新、折扣0.999。critic没有IL预训练，也没有额外的critic-only训练阶段。

## 执行

先做GPU短冒烟，4环境、32个向量步；只验证权重初始化、物理与SAC更新链路，不作为性能结果：

```bash
.venv/bin/python -I -m bicycle_sim.cli.train_rider \
  --algorithm sac \
  --config configs/rl/bicycle_d_stationary_trainer_il_sac.json \
  --initialize-il output/phase2/d_pedaling_il_absolute_corrected_6s_fraction25_seed42/final.pt \
  --smoke --num-envs 4 \
  --output output/phase2/d_pedaling_il25_sac_gpu_smoke
```

检查`initialization.json`中映射误差应<=2e-6，`completion.json`应无物理失败且发生参数更新。GPU冒烟通过后，在新目录跑首轮约1M交互：

```bash
.venv/bin/python -I -m bicycle_sim.cli.train_rider \
  --algorithm sac \
  --config configs/rl/bicycle_d_stationary_trainer_il_sac.json \
  --initialize-il output/phase2/d_pedaling_il_absolute_corrected_6s_fraction25_seed42/final.pt \
  --transitions 1048576 --num-envs 128 \
  --output output/phase2/d_pedaling_il25_sac_1m_seed42
```

不要把smoke的checkpoint当正式续训基础；正式命令再次从同一IL权重初始化。评价重点是净正转圈数、脚踏几何/正确接触、手部区域、正确接触做功和动作/熵变化，而非只看20秒存活或回报。SAC训练的环境仍允许软接触误差惩罚；它不是采集器的6 cm硬停验收循环，训练时长不能与旧IL停止时间直接等同。

可在首轮结束后记录最终策略的首回合GPU轨迹：

```bash
.venv/bin/python -I -m bicycle_sim.cli.probe_rider_gpu \
  --source-run output/phase2/d_pedaling_il25_sac_1m_seed42 \
  --checkpoint output/phase2/d_pedaling_il25_sac_1m_seed42/final.pt \
  --controller policy --num-envs 4 --steps 1000 \
  --first-episodes-only --record-all-envs --record-only \
  --output output/phase2/d_pedaling_il25_sac_1m_seed42_gpu_final
```

同样的命令可将checkpoint换成`initialized.pt`、输出换成新目录，进行学习前后对照。固定台架不按道路速度成功率判断；应从保存轨迹另外核查真实踩踏与接触。

## 已验证与待验证

真实25% final在CPU上的初始化均值映射最大误差1.01328e-6。测试覆盖边界动作、完整SAC概率有限、初始不走均匀随机动作、critic参数不被IL覆盖、CPU真实优化器更新、物理/动作不匹配拒绝和旧SAC默认tanh行为不变。尚未运行新GPU冒烟、在线SAC或学习前后闭环对照，不能宣称SAC已改善骑行。

相关回归最终66通过、3项因缺少CUDA跳过；训练CLI参数检查通过。本机仍不可见CUDA，未启动新GPU训练。
