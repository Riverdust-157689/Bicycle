# 冻结 IL 的分组探索噪声测试

目的：检验保护下肢踩踏、手指抓握，同时允许手臂和腰部探索，是否改善带噪 rollout。
本实验不更新 Actor/Critic，不添加 IL 约束损失，不启动课程，也不改变动作定义。

固定使用 `runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il/best.pt`。
预测 64 步、执行 16 步，控制周期 0.02s；0°、零速、正常道路负载、100% 侧倾平衡支撑、无曲柄电机。
评估使用每个环境独立的动作队列，不经过训练采集器的 `done.any()` 截断路径。

## 噪声设计

在最后五次随机去噪转移中，把完整标准差（含原有下限）乘以各动作组的尺度。
不更改 eta、转移均值公式、初始 latent 的标准高斯、IL 归一化或网络权重。
采样、log probability 和现有 anchor KL 共用同一个标准差实现。
各组尺度必须为正；零标准差不适用于当前高斯似然。
新增设置默认为 1，旧配置和旧 checkpoint 仍使用原来的统一噪声。

原设置下最后五次转移的标准差均被下限抬到 0.04，因此本实验的值如下。
这些是待测起点，单位是网络归一化动作空间的标准差，并非物理安全界限。

|方案|手臂|手指|下肢|腰部|
|---|---:|---:|---:|---:|
|ddim|无额外噪声|无额外噪声|无额外噪声|无额外噪声|
|isotropic|0.04|0.04|0.04|0.04|
|uniform_small|0.001|0.001|0.001|0.001|
|grouped|0.01|0.001|0.001|0.005|
|grouped_contact_div5（可选）|0.01|0.0002|0.0002|0.005|
|grouped_contact_div10（可选）|0.01|0.0001|0.0001|0.005|
|grouped_arm_full（可选）|0.04|0.001|0.001|0.005|

`uniform_small` 与 `grouped` 的腿、手指噪声相同，区别是手臂和腰部的探索空间。
若两者都优于 isotropic，只能说明减噪有帮助；还需比较两者才能判断增加上身探索的代价。
冻结 rollout 只评估探索兼容性，不能证明上身将能学会平衡。
较小的下肢直接噪声也不保证其输出保持不变：U-Net 通道耦合及物理状态变化仍会影响下肢。

## GPU 运行

```bash
.venv/bin/python -m bicycle_sim.cli.benchmark_road_grouped_noise \
  --device cuda:0 \
  --output runs/d_road_A_grouped_noise_v1_seed42
```

默认四种方案，每种三个固定采样流，独立进程重复三次，共 36 个首回合。
这是相同采样流的重复，不是 36 个独立随机种子，也不证明其他起始相位的泛化。
测试按重复轮次交错运行四种方案；每回合最多 20s。
如果只想先检查一轮，增加 `--repeats 1` 并使用新输出目录。
可用 `--profiles` 选择方案；`grouped_arm_full` 不在默认测试中。

只进一步降低抓握和下肢噪声、保持手臂与腰部原值的对照：

```bash
.venv/bin/python -m bicycle_sim.cli.benchmark_road_grouped_noise \
  --device cuda:0 --execution-horizon 16 --repeats 3 \
  --profiles grouped grouped_contact_div5 grouped_contact_div10 \
  --output runs/d_road_A_grouped_contact_noise_v2_seed42
```

三组各 9 个首回合，共 27 个。原分组方案在本轮重新运行作为对照，旧结果保留。
只改抓握和下肢的直接噪声尺度；它们受上身噪声经网络与物理耦合产生的间接影响仍然存在。

中断后用完全相同命令增加 `--resume`。已完成任务复用；未完成任务保留为 interrupted 目录后重跑。
恢复时核对源权重、配置及实现哈希，发生变化应换输出目录。
`--prepare-only` 只生成计划和各组配置，可在无 GPU 时使用；之后实际执行同目录须增加 `--resume`。

## 阅读结果

`comparison.md` 是对照表；`comparison.json` 包含完整评估和按动作组的首块诊断。
每个任务保留 `evaluation/iteration0000_{ddim|exploration}` 下的轨迹、场景、首块预测和评估结果。

- 首先比较安全完成前两圈的比例、持续时间和接触失败，不能只看存活。
- 再比较 20s 曲柄净正转至少 8 圈及既有接触、车速门槛。没有新增最后 5s 曲柄圈数要求。
- 首块相邻动作 RMS、相对 DDIM 的差异均为环境关节目标限速之前的指令，不等于真实关节抖动。
- 首块比较同时记录初始 latent 是否相同、观测最大误差；GPU 物理不是确定性的。
- 不统计或奖励接触做功；本轮不作平衡辅助裁撤。

运行前已验证采样/似然一致、确定性输出保持、checkpoint 兼容和零更新调度。
CPU 采样检查不构成 GPU 物理 rollout 的效果结论。
