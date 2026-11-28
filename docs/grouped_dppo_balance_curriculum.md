# 原分组噪声的平衡课程 DPPO

从已测试的 IL `runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il/best.pt` 直接初始化。
使用 `configs/rl/d_pedaling_balance_grouped_curriculum.json`，其训练配置为
`configs/rl/d_pedaling_dppo_supported_road_grouped.json`。

修复版所有新启动的训练、评估进程统一使用严格 IEEE FP32（矩阵乘法和卷积）。
原分组噪声及 clip_ratio=0.001 保持不变。此前已运行的旧 Python 进程不受新进程设置影响。
诊断工具仍保留 default/ieee 对照功能。

启动时检验采集批量 1 和训练环境批量（最多24）到训练 minibatch 的零更新概率一致性，
开启 autograd 前向但不更新权重。结果写入 `probability_preflight.json` 和 `run.json`。
每轮第一个 minibatch 在优化器执行前再次检查实际 rollout 数据。
概率比超出 clipping 区间或最大绝对 log-ratio 超过 `min(1e-4, clip_ratio/10)` 时停止并报错，
不在不一致的数据上继续更新。

## 实验设置

- 全身单一 Actor，207 维观测、35 维动作，保持既有绝对动作定义及归一化。
- 观测历史 2 帧、预测 64 步、训练和评估均执行 16 步（0.32s），20 步 DDIM 的最后 5 步用于微调。
- 各次重置均为 0°、零速。不是从 IL 参考轨迹中途初始化。
- 正常道路负载始终为 1，自行车可以前进；无固定车架、无曲柄电机。
- 只逐级撤除侧倾平衡支撑：100%、75%、50%、25%、10%、0%。
- 各级沿用原分组：手臂标准差 0.01、抓握 0.001、下肢 0.001、腰部 0.005。
  这些是当前去噪时刻下的实际标准差；实现为完整标准差下限 0.04 之后分别乘
  0.25、0.025、0.025、0.125。课程不改变这些尺度。
- Actor 全身参数均参与更新，下肢没有被冻结；沿用既有冻结 IL 参考的 KL 约束，系数 0.01。
- 不统计或奖励接触做功，不额外添加模仿奖励。

## 采集和更新

24 个并行环境，每批每环境运行 64×16=1024 个控制步，合计 24576 个环境转移。
动作队列按环境独立执行，某个环境失败只重置该环境。
回合提前结束会产生短动作片段；每批采样结束时尚未执行完的片段也会记录实际长度并 bootstrap。
批次边界后重新采样，避免把更新前的旧动作继续执行到下一批。
每个环境的变长决策序列独立计算 GAE，补齐位置不参与 Actor/Critic 更新。

每级每次尝试最多 200 次迭代；前 5 次只用在线 rollout 更新 Critic，之后更新全身 Actor。
没有在 IL 示教数据上进行 Critic 热身。
Actor 学习率 5e-6、Critic 学习率 1e-3，每批 4 个 epoch，batch size 128。
每 10 次迭代保存 checkpoint、进行 DDIM 闭环评估。

日志中的 `mean_execution_prefix` 只统计有效片段；另有：

- `requested_execution_steps`：16。
- `full_execution_chunks`：完整执行 16 步的片段数。
- `episode_end_short_prefixes`：回合结束而不足 16 步的片段数。
- `rollout_boundary_short_prefixes`：采样批次边界产生的短片段数。
- `actual_control_transitions`：本批实际执行的环境转移数。
- `pre_update_clip_fraction`：本轮首次更新前的 clipping，正常应为0。
- `pre_update_max_abs_log_ratio`：首次更新前重算的最大绝对 log-ratio。
- `pre_update_ratio_mean`：首次更新前概率比均值，应接近1。
- `pre_update_probe_samples`：上述实际数据检查的样本数；这不是全批次检查。

终端中的本批回合圈数以 `net_crank_turns_bins` 显示：`<2圈`、`2～<5圈`、`5～<8圈`、`≥8圈`。
左端包含、右端不包含；第一档也包含净反转。`≥8圈` 只表示圈数达标，不代表接触和车速同时合格。
`history.jsonl` 仍保留完整的 `episodes` 和原始 `actual_net_crank_turns` 数组。

## 晋级和继续运行

各级 DDIM 评估均要求完整 20s、曲柄净正转至少 8 圈，以及既有接触、正转、反转和车速门槛。
起步前4s宽限之后，[1.5,2.5]m/s 内的时间占比放宽为至少85%；最后5s仍要求至少90%。
在线统计、独立评估和终端要求文字读取各自阈值。阈值不改变奖励或物理模型。
不添加最后 5s 曲柄圈数要求，保留既有末段车速要求。
种子 S 下的三个采样流全部通过后，再以 S+1 的三个采样流确认，确认通过才晋级。
若进入某级时的 Actor 已通过两次评估，可直接进入下一级。
下一阶段继承通过验收的 Actor；Critic 和优化器按既有转阶段流程重新初始化。

```bash
.venv/bin/python -m bicycle_sim.cli.run_pedaling_load_curriculum \
  --run runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il \
  --checkpoint best.pt \
  --config configs/rl/d_pedaling_balance_grouped_curriculum.json \
  --device cuda:0 --seed 42 --phases 0 \
  --start-kind road --start-scale 1 \
  --output runs/d_road_A_dppo_grouped_balance_fp32_v1_seed42
```

达到某级预算但未通过时停在该级，不自动裁撤辅助。再次运行同一命令加 `--resume`，
会继承该级保存的最佳 Actor 开始新的尝试，并重新初始化 Critic/优化器；这不是精确恢复优化器状态。
课程状态在 `curriculum.json`，各级训练记录在 `stages/.../history.jsonl`，评估明细在各级 `evaluation/`。
精度协议也绑定到课程记录，旧精度实验不能用修复版 `--resume` 混入新协议；
本轮使用新目录从原始 IL 开始，不从已退化的旧训练权重继续。

无 GPU 时可加 `--dry-run` 查看课程计划，不创建正式训练目录。
CPU 集成检查只验证初始化、采集与更新路径，不代表 GPU 训练效果。
