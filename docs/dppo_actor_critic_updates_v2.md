# 0辅助DPPO：Actor KL早停与Critic完整更新

更新协议：`actor_kl_stop_critic_continue_v2`，写入新训练的 `run.json`。
从原始IL重新初始化；保持固定0平衡辅助、正常道路负载、无曲柄电机、无课程。
接触截止、奖励、分组噪声、clip=0.001、预测64/执行16步均保持。

## 更新流程

沿用的官方DPPO实现把Actor/Critic放在共同的minibatch循环，KL超限时整体退出。
此前把这称作独有的实现错误不准确；本次是为避免当前任务Critic被压缩到1～2次更新而作的调整。
参考：[DPPO固定提交实现](https://github.com/irom-princeton/dppo/blob/cc7234ad7ff39a8f32de3af903606723a16f0648/agent/finetune/train_ppo_diffusion_agent.py#L308-L383)、
[PPO分别更新Actor和Critic的实现](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py#L257-L292)。

- Actor在KL超限后停止本轮剩余更新，后续epoch也不重新启用。
- Critic继续执行全部原计划minibatch和epoch。保留原有去噪步重复采样频率，不另加IL数据热身。
- 零更新概率检查在任何优化器执行前进行；失败仍直接报错，不先更新Critic。
- 每轮第一次Actor更新后，对同一批观测、相同去噪时刻、相同已保存动作重新评分。
  不重新采样、不推进环境、不消耗随机数。只计算实际执行前缀，忽略未执行预测后缀。
- 首步更新后的KL若超限，立即停止剩余Actor更新；已经执行的那一步不会撤销。
  后续正常Actor更新保留下一minibatch更新前的KL检查，不宣称硬KL边界。
- 所有触发早停的概率检查都计入概率日志，Actor早停不再截断Critic。

## 日志含义

- `critic_optimizer_steps` 对比 `planned_critic_optimizer_steps`，正常应相等。
- `kl_stop`：未早停为null；否则包含实际KL、clipping、epoch/minibatch和触发来源。
  `before_actor_step`为下一次更新前检查，`after_first_actor_step`为首步更新后检查。
- `first_actor_step`：每轮第一次更新前后，同一批数据的变化；Critic热身时为null。
  包含近似KL、clipping、概率比、最大绝对log-ratio、每坐标解析Gaussian KL及四组均值变化。
- `*_mean_shift_std_rms`：归一化latent中去噪Gaussian转移均值的变化，除以该转移实际采样标准差后的RMS。
  它不是最终执行动作的均值变化，也不是关节角度或米。
- `gaussian_kl_per_coordinate` 是old Gaussian到new Gaussian的KL按前缀、动作坐标取均值。
  它与现有平均log-probability概率比得到的 `approx_kl` 不同，不应拿两者直接共用阈值。
- `approx_kl`、`clip_fraction`、`ratio_mean`平均覆盖实际执行的Actor概率检查，包含首步后的额外检查及触发早停的检查。
  Critic继续更新期间不追加零概率指标。`max_checked_*`补充最大检查值。
- `policy_loss`、`anchor_kl`平均覆盖实际应用的Actor更新；`value_loss`覆盖全部Critic更新。

## 单步幅度检查与新配方

真实IL权重、0辅助Native CPU、相同种子，两轮短诊断（第一轮仅Critic，第二轮更新Actor）：

| Actor学习率 | 首步近似KL | 每坐标Gaussian KL | 下肢均值变化/噪声标准差RMS |
|---|---:|---:|---:|
| 5e-6 | 0.1838 | 0.6048 | 1.4593 |
| 1e-6 | 0.000782 | 0.02421 | 0.2923 |
| 5e-7 | 0.000124 | 0.00605 | 0.1461 |

诊断输出：`output/phase2/d_road_A_dppo_update_v2_cpu_probe_v1/comparison.json`。
这不是GPU训练效果结论，短诊断的批量和热身长度也不同于正式训练。
新配方 `configs/rl/d_pedaling_dppo_unassisted_update_v2.json` 仅将Actor学习率从5e-6降为1e-6，
其余超参数保持。clipping仍可能较高，不能只靠比例判断是否学好。

```bash
.venv/bin/python -m bicycle_sim.cli.train_pedaling_dppo \
  --run runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il \
  --checkpoint best.pt \
  --config configs/rl/d_pedaling_dppo_unassisted_update_v2.json \
  --load-kind road --load-scale 1 --balance-support-scale 0 \
  --motion-reward --phases 0 \
  --combined-evaluation --skip-exploration-preflight \
  --device cuda:0 --seed 42 \
  --output runs/d_road_A_dppo_unassisted_update_v2_seed42
```

使用新输出目录，不接续旧优化器。已运行的旧Python进程不会自动采用这些修改。
