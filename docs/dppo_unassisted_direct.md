# 原始IL初始化，直接训练无平衡辅助DPPO

本文件记录初版入口。当前推荐使用
[Actor/Critic更新v2](dppo_actor_critic_updates_v2.md)，其中Actor学习率为1e-6，Critic不受Actor KL早停截断。

直接使用 `train_pedaling_dppo`，不经过课程管理器，不添加 `--curriculum-gate` 或晋级配置。
从原始IL Actor重新初始化，Critic及优化器重新初始化。

```bash
.venv/bin/python -m bicycle_sim.cli.train_pedaling_dppo \
  --run runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il \
  --checkpoint best.pt \
  --config configs/rl/d_pedaling_dppo_supported_road_grouped.json \
  --load-kind road --load-scale 1 \
  --balance-support-scale 0 \
  --motion-reward --phases 0 \
  --combined-evaluation --skip-exploration-preflight \
  --device cuda:0 --seed 42 \
  --output runs/d_road_A_dppo_unassisted_direct_v1_seed42
```

物理设置为释放车架、正常道路负载、0°零速起步、零平衡支撑及零曲柄电机辅助。
平衡支撑始终固定为0，不会随训练时钟重新出现。
分组噪声、奖励（包括接触相关项）、接触超限终止、预测64/执行16步和更新参数沿用当前方案。
默认200轮，每10轮保存并评测；前5轮只更新Critic。
没有晋级门槛，评测不通过也不会因此中断训练，best.pt按严格道路评测评分选择。
每次评测并行六条，保留原来两组三条的采样种子。

`--combined-evaluation` 现在也允许用于无课程的道路训练。
CPU的初始化、配置和零支撑力矩检查记录在
`output/phase2/d_road_A_unassisted_direct_preflight/`，不代表已完成GPU训练。
