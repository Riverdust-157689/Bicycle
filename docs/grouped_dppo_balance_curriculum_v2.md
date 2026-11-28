# 有辅助阶段按进展晋级，最后无辅助阶段严格验收

配置：`configs/rl/d_pedaling_balance_grouped_curriculum_v2.json`。
从原始 IL 重新开始，不继承已中断训练的第20/30轮权重。
当前实验全部11次评测、33条轨迹的重判见
`output/phase2/d_road_A_promotion_v2_review/review.md`。

| 项目 | 平衡辅助100%、75%、50%、25%、10% | 最后0%辅助 |
|---|---|---|
| 完成时长 | 20s | 20s |
| 曲柄净正转 | 至少7圈 | 至少8圈 |
| 起步前4s宽限后的速度占比 | 继续记录，作为观察项 | 至少85% |
| 最后5s速度达标比例 | 至少50% | 至少90% |
| 速度达标范围 | [1.5,2.5]m/s | [1.5,2.5]m/s |
| 每个采样组要求 | 3/3条全部通过 | 3/3条全部通过 |
| 执行方式 | 原两组三条合并并行评测，要求6/6通过 | 同左 |

每条通过的回合仍要求原有接触、抓握、正转、反转限制、零曲柄电机及无提前终止。
接触误差6cm和单双脚失载等训练/评测终止条件没有改变。
前期和最终均要求所有六条轨迹通过，不允许失败样本。
不新增最后5s曲柄圈数门槛。

这些阈值使第20轮已保存两组评测均通过；其独立重复评测也满足。
第0轮确认组、第30轮确认组、第60轮主组仍不通过。
第10轮主组仅2/3，不通过；第40轮缺另组历史结果，不能追认已晋级。

日志逐环境显示当前课程的圈数和末段车速要求。起步后速度占比在早期标为
“观察项，不影响晋级”。`results.json` 同时保留严格的 `evaluation_criteria`
及 `whole_horizon_passed`，并新增 `promotion_criteria`、`stage_promotion`。
终端分别显示“本级晋级”和“最终严格标准诊断”，不会把早期晋级宣称为无辅助成功。
best.pt 优先按本级合格回合数，再按全预算目标速度得分、平均净转排序。
passed.pt 始终对应同一 Actor 实际通过合并的六条采样流的权重。

道路负载固定为正常值1；支撑按原六级撤除。分组噪声、执行16步、奖励、优化器参数、
严格IEEE FP32均未调整。各级继承Actor，Critic/优化器按原逻辑重新初始化，前5轮只更新Critic。
每级先做初始评估，已达标可直接晋级；否则最多训练200轮，每10轮评估。

```bash
.venv/bin/python -m bicycle_sim.cli.run_pedaling_load_curriculum \
  --run runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il \
  --checkpoint best.pt \
  --config configs/rl/d_pedaling_balance_grouped_curriculum_v2.json \
  --device cuda:0 --seed 42 --phases 0 \
  --start-kind road --start-scale 1 \
  --output runs/d_road_A_dppo_balance_progress_v2_seed42
```

不添加 `--resume`，使用全新输出目录。`--dry-run` 可检查完整课程计划而不创建训练目录。
本次改变晋级时机，没有声称已解决加噪探索下的恢复能力问题。

原3+3顺序评测只是在首组失败时省略第二组，没有额外统计优势。现在一次并行六条，采样种子为42、100045、200048、43、100046、200049；均从0°、零速起步。GPU批量变化可能改变具体接触轨迹，不能保证与原两批逐帧一致。
