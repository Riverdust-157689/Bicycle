# 倾角反馈查表双臂 + 下肢 IL

这是一个无需在线规划的控制器原型，不是已经通过无辅助骑行验收的策略。在线每步只做倾角反馈和线性查表；Diffusion Policy 按原有动作块执行。没有 MPC 候选、未来状态仿真或在线 IK。

## 设置

默认使用 `runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il/best.pt`。

- 下肢、腰部三轴及六维抓握全部保留 IL 输出，仅替换前 14 维双臂动作。
- IL 预测 64 步，每 16 步 / 0.32 秒重新推理，DDIM 推理仍为 20 步。
- 双臂每 1 步 / 0.02 秒更新，反馈沿用旧控制器：`steer_ref = clip(-3*roll - 0.7*body_roll_rate, -0.35, 0.35)`。
- 查表动作是相对当前控制器名义姿态的绝对偏置，保留原有 ±0.5 rad 动作范围和 4 rad/s 关节目标限速。没有累积下肢动作。
- 每步 IL 观测历史使用实际执行的组合动作，上肢被替换这一事实不会从历史里隐藏。
- 保留正常道路阻力、1:2 单向超越传动。车架自由，平衡支撑与曲柄辅助均为 0；每步检查无外部施加力/力矩和曲柄电机力矩。

配置在 `configs/control/d_lookup_balance_il.json`。没有修改先前 MPC 采集配置。

## 查表校准

旧 `diagnose_rider.arm_references()` 的表来自早期带理想手部连接的模型，与当前无焊接的自然抓握初始姿态不同，不能直接复制旧关节表。

新入口在当前真实模型的初始姿态上离线生成 41 个转向点，使用有界非线性最小二乘求解，再保存为 `arm_table.npz`。**默认与旧简易控制器一样，只拟合掌心参考点位置**，通过小幅姿态正则选择关节解；不把旧模型的车架固定、座椅焊接、手部理想连接带入实际仿真。

表中同时记录位置及朝向误差，但默认朝向没有进入目标函数。大转向处可能出现明显朝向偏差；“位置拟合通过”并不证明真实抓握可靠。静态表也不补偿骑行时躯干姿态变化，这需要由实际闭环试验检验。

## 运行 GPU 成对对照

```bash
.venv/bin/python -m bicycle_sim.cli.evaluate_lookup_balance_il \
  --device cuda:0 \
  --sampling-seeds 42 43 44 \
  --seconds 20 \
  --output output/phase2/d_lookup_balance_il_gpu_v1
```

依次执行每个种子的 `il`（完整 IL）和 `lookup`（只替换双臂）两条轨迹，共 6 次。每次均为同一个单世界、0°、零速冷启动，使用相同 IL 随机种子。GPU 接触动力学本身不确定，因此相同种子不代表逐帧重现；这也不是用旧的六世界记录替代新对照。

只测组合控制器可加 `--controllers lookup`，但首次建议保留默认成对对照。

默认记录接触故障并继续运行，直到物理摔倒/碰地/骑手分离终止或达到 20 秒，从而观察是否有恢复机会。发生过硬接触失败的轨迹仍不通过最终接触验收。可选 `--terminate-on-contact-failure` 恢复严格接触截止。脚的 6 cm 标定参考误差仍是诊断量，不作为本入口提前终止条件。

仅离线建表：

```bash
.venv/bin/python -m bicycle_sim.cli.evaluate_lookup_balance_il \
  --prepare-only --output output/phase2/d_lookup_balance_table_local
```

显式 CPU 诊断：

```bash
.venv/bin/python -m bicycle_sim.cli.evaluate_lookup_balance_il \
  --backend native --sampling-seeds 42 43 44 --seconds 20 \
  --output output/phase2/d_lookup_balance_il_native_local
```

CPU 结果不会标成 GPU 合格示教。本入口不训练网络、不自动混入 IL 数据。

## 1 m/s 初速对照

沿用同一权重、查表、反馈增益和 IL 64/16 设置，只改变一次性初态：

```bash
.venv/bin/python -m bicycle_sim.cli.evaluate_lookup_balance_il \
  --device cuda:0 --initial-speed-mps 1.0 \
  --controllers il lookup --sampling-seeds 42 43 44 \
  --seconds 20 \
  --output output/phase2/d_lookup_balance_il_gpu_1mps_v1
```

车架和骑手两个自由根共同获得沿车身水平前方的 1 m/s 平移速度；两轮按实际 0.27 m 半径初始化为约 3.704 rad/s。**曲柄、踏板相对转动和机器人关节初速仍为 0**，单向自由轮允许后轮超越静止曲柄。这是一段滑行初态，之后没有电机维速、持续推力或速度重写。道路阻力、真实接触及零平衡辅助都保持原样。

实际速度只在试验冷启动时覆盖。共享 D 训练配置仍遵守零速复位约束；`run.json` 顶层的 `initial_speed_mps`、`initial_state_override`，以及每条结果的 `initial_forward_speed_mps` 记录本次真实初态。`environment` 保留基础模型/训练复位配置，不能用其中的默认零速字段替代实际初态记录。首帧 `trajectory.npz` 的 qvel/speed 及第一组 IL 观测也保存了真实给定速度。

结果标为 `task_variant: moving_start`，不能作为零速起步成功。最终仍报告实际转圈数、反转和接触，避免仅凭给定初始动能维持一段时间就算学会踩踏。省略 `--initial-speed-mps` 时仍为原来的 0 m/s 实验。

CPU 诊断记录在 `output/phase2/d_lookup_balance_il_native_1mps_v1/`：完整 IL 三个种子执行约 2.02–2.12 秒、净转 0.543–0.561 圈；查表组约 2.58–3.12 秒、净转 −0.071 至 0.015 圈，最终都物理终止。这是 CPU 初步观察，GPU 效果需用上述命令验证。

## 如何判断实时性

`results.json` 的 `latency` 将控制计算与物理仿真、接触诊断、文件记录分开。控制计算计时包含观测构造、同步 IL 推理以及查表反馈；CUDA 上显式同步后计时。每条轨迹先预热三次计算，再重置 IL 历史与私有随机发生器，预热不推进物理环境。

重点看：

| 字段 | 含义 |
|---|---|
| `between_il_update_ticks` | 消耗已有动作块时，每步反馈和查表的耗时 |
| `il_update_ticks` | 重新运行 DP 的那一帧总控制耗时 |
| `control_deadline_misses` | 超过 20 ms 控制周期的帧数 |
| `all_measured_ticks_within_period` | 实测是否每一帧都低于控制周期 |
| `amortized_control_compute_fraction` | 总控制计算时间 / 对应仿真时间；小于 1 不保证每一帧都准时 |

IL 虽然每 320 ms 更新一次，但当前是**同步推理**，更新帧也需要检查 20 ms 截止；不能拿 320 ms 更新周期来掩盖 50 Hz 反馈被阻塞。若 GPU 上更新帧仍超时，需要后续单独处理推理加速或带时间对齐的异步执行。

本入口不按墙钟睡眠，也未模拟计算超时产生的物理执行延迟；它测的是计算预算和逐步仿真控制效果。未包含真实硬件通信/调度，因此不提供硬实时保证。

## 输出

- 根目录 `comparison.json`：所有已完成的试验与验收、时延。
- `il_seed42/`、`lookup_seed42/` 等子目录：`results.json`、`trajectory.npz`、`transitions.npz`、`policy_inputs.npz`。
- `policy_inputs.npz` 保存每次 IL 更新的真实观测历史、初始噪声和完整 64 步预测，便于核对分组前后的下肢输出。
- 转向参考在完整 IL 对照中记为 NaN，表示它没有执行转向反馈；单独的 PD 诊断值不冒充实际控制目标。
- 模型文件在根目录保存一次，子目录优先使用硬链接；可用现有 `render_rider_probe` 渲染子目录中的实际轨迹。

最终验收沿用 20 秒、至少 8 圈、速度和接触条件；没有要求最后 5 秒必须转 2 圈，也没有脚部做功统计/奖励。控制器没有规划克隆，因此不伪造克隆验证结果。

## CPU 首轮结果（非 GPU 验证）

最终记录：`output/phase2/d_lookup_balance_il_native_v4/`。同一单世界、0° 零速、相同 IL 噪声种子，腰部和抓握始终沿用 IL。接触故障后继续观察，最终均为物理终止。

| 种子 | 完整 IL：时长 / 净转 | 查表双臂：时长 / 净转 |
|---|---|---|
| 42 | 2.18 s / 0.012 圈 | 2.42 s / 0.133 圈 |
| 43 | 2.18 s / 0.042 圈 | 2.40 s / 0.103 圈 |
| 44 | 2.18 s / 0.037 圈 | 2.28 s / 0.158 圈 |

非 IL 更新帧约 0.28–0.29 ms；查表组 IL 更新帧平均约 25–26 ms，超过 20 ms。因此当前同步 CPU 版本没有做到每帧满足 50 Hz。计算负载已大幅低于采样 MPC，但还没有得到稳定无辅助骑行能力。不能据此判定 GPU 的时延或闭环效果，需要运行上面的 GPU 对照。
