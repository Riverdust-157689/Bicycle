# 双臂柔顺小实验

目的：检验查表转向时的刚性双臂控制是否加重身体抬起、前摆和脚部失载。这个实验只改变双臂伺服参数，不训练 IL，不改动作定义，不加入车把转向电机或虚拟手部连接。

当前双臂 14 个位置执行器的 kp 都为 500 N·m/rad。肩、肘及腕 roll 原关节力矩上限为 25 N·m，腕 pitch/yaw 为 5 N·m。原有上限是在关节级别夹紧，原始 actuator_force 可能超过它；新诊断按单执行器、单位传动比和关节上限计算实际施加力矩。

三组均使用同一 best.pt、64 步预测 / 16 步执行、每步倾角反馈查表。腰部、下肢及手指保持 IL；实际组合动作仍进入 IL 观测历史。各组参数为：

| 组 | 肩肘 kp | 手腕三轴 kp | 肩肘力矩上限 | 手腕三轴力矩上限 |
|---|---:|---:|---:|---:|
| original | 500 | 500 | 25 Nm | roll 25，pitch/yaw 5 Nm |
| wrist_soft | 500 | 50 | 25 Nm | 2 Nm |
| arm_soft | 150 | 50 | 12 Nm | 2 Nm |

kp 单位为 N·m/rad。阻尼按原值乘 sqrt(kp_new/kp_old) 降低，作为保留原近似阻尼比的初始选择，并非已经调优的接触控制增益。原关节限位和目标限速仍有效；肩肘参数在 wrist_soft 中保持原样。手指、腰部、腿部的执行器参数完全不变。

初态沿用原来接受的姿态，没有在新增益下重新稳定初始化。记录明确标记这一点；刚度变化会改变相同初始误差产生的预载，因此也需要检查起步瞬态。

默认沿用上一轮 1 m/s 初速、0° 曲柄、正常道路负载、**零平衡辅助**。车架和骑手仅冷启动时获得一致平移速度，车轮按半径初始化转速；曲柄初速 0，之后没有维速推力。默认每组测试 42、43、44 三个 IL 采样流，共 9 次单世界实测，达到 20 秒或发生物理终止时结束。接触故障只记录，允许继续观察恢复。

```bash
.venv/bin/python -m bicycle_sim.cli.benchmark_arm_compliance \
  --device cuda:0 --sampling-seeds 42 43 44 \
  --initial-speed-mps 1.0 --seconds 20 \
  --output output/phase2/d_arm_compliance_gpu_v1
```

仅首个种子的更小检查可用 `--sampling-seeds 42`。显式 CPU 诊断加 `--backend native`，绝不算作 GPU 实测。配置文件在 configs/control/d_wrist_soft_servo.json 和 d_arm_soft_servo.json；也可以单独给 evaluate_lookup_balance_il 传 --arm-servo-config。

每个 profile 子目录有 comparison.json；每条 lookup_seedXX 保存可渲染轨迹、真实 IL 输入和动作。模型原始参考先按原校验加载，再显式修改双臂执行器，记录原模型和执行模型的指纹，并在构建 Warp Simulation 之前应用修改，避免只改 CPU 模型而 GPU 未生效。未传配置的其他训练和采集入口继续使用原参数。

新增的实际接触诊断每个 2 ms 子步取一次已求解的接触力：

- hand_mean_force_on_hand_world_N / frame_N：每只手受到两个抓握表面的**有符号合力**。frame 三轴为车架前、侧、上；反号是手对车把的作用力。
- hand_mean_moment_about_wrist_world_Nm：上述接触关于腕 yaw 刚体原点的力矩，包含力臂和接触力矩；不包含手部重力或惯性，不能冒充完整腕部六维传感器。
- hand_peak_net_force_N / moment：子步峰值。
- hand_mean_summed_normal_N：接触法向载荷之和，用来和合力区分。手指相向挤压力可以很大而合力接近 0，不能把法向总和直接当成拉扯身体的力。
- arm_peak_applied_joint_torque_Nm：14 个双臂关节实际施加力矩峰值，考虑原关节夹紧。
- pelvis_torso_displacement_in_frame_m：骨盆、躯干相对车架初始位置的位移，关注前后摆、抬升。
- pelvis_torso_relative_yaw_pitch_roll_change_rad：骨盆、躯干相对车架的 yaw/pitch/roll 变化，剔除整车整体转向。

results.json 提供全段、前 1 秒、第一次接触故障之前三种范围的统计，防止摔倒瞬间的冲击主导结论；不同组“故障前”持续时间可能不同，配对比较优先使用相同时间范围。

这个版本是**低刚度、限关节力矩的位置伺服**。它不是笛卡尔力控制，2 Nm 腕部限幅也不等于手部 2 N。重力、姿态、碰撞和指部夹持都会影响实际接触力；只有实测合力、身体偏移与接触情况改善才算有帮助。若限力矩后转向明显更慢或实际合力仍高，下一步应评估依据实际躯干更新手部目标、以及末端导纳/阻抗控制，而非盲目继续减小关节增益。

关节/执行器限力的区别可核对 [MuJoCo 官方说明](https://mujoco.readthedocs.io/en/stable/modeling.html#force-limits)。本实验未恢复脚部做功统计或奖励。

## CPU 小样本

`output/phase2/d_arm_compliance_native_v2/`：仅 seed42，最多 4 秒，明确是 CPU 诊断，不作为 GPU 验证。

| 组 | 物理终止时间 | 曲柄净转 | 首次接触故障 | 前1秒每手步均合力的P95 |
|---|---:|---:|---:|---|
| original | 3.06 s | -0.071 圈 | 1.30 s | 62.8 / 43.9 N |
| wrist_soft | 2.90 s | -0.054 圈 | 1.28 s | 58.7 / 43.6 N |
| arm_soft | 2.64 s | -0.019 圈 | 1.28 s | 55.7 / 40.0 N |

这组增益与限力矩没有解决踩踏失效，单纯关节软化不是已验证的修复。全段合力峰值会包含失稳后的冲击，不宜拿它单独判定早期是否改善。下一步更有针对性的控制方法是依据实际躯干更新手部目标，以及末端力反馈导纳；手腕旋转柔顺本身无法提供完整的前后、上下平移柔顺。
