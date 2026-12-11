# 旧模型：腿部 BC／SAC 与双臂 BC 分层骑行

本分支整理旧物理模型上的分层骑行实验。默认组合为**基础踩踏 BC＋腿部 BC 蒸馏策略＋双臂平衡 BC**。在平地、2 m/s 初速、小幅初始侧倾的评估中，自由车架、零侧撑、零曲柄助力，8 个初态均运行满 30 秒。

分支名为 `experiment/old-model-leg-bc-sac-arm-bc`，概括腿部 BC→SAC→BC 蒸馏与双臂平衡 BC 的训练路线。默认演示使用腿部 BC 蒸馏组合，另提供腿部 SAC 微调选项；零支撑指上述演示条件，严格脚踏接触未通过。新模型的相位参考＋双臂残差 BC 候选单独放在 `experiment/new-model-phase-reference-arm-bc` 分支。

本分支冻结旧模型成果；群消息与交付方式见 [SHARING.md](SHARING.md)。过期计划和单轮记录已合并到 [历史原文 ZIP](reports/old_model_release_20261203/historical_records.zip)。

代码固定在旧物理版本 `9c9140f` 上，便于对应已有策略与视频。新版物理模型训练在主工作区另行开展。

## 先看成果

| 内容 | 文件 |
| --- | --- |
| 正常行进对照视频 | [normal_comparison.mp4](demos/zero_support_riding/media/normal_comparison.mp4) |
| 阻力后失败对照视频 | [brake_failure_comparison.mp4](demos/zero_support_riding/media/brake_failure_comparison.mp4) |
| 可独立运行的完整 Demo | [demos/zero_support_riding/](demos/zero_support_riding/) |
| 正式策略与归一化、关节顺序 | [policies/](demos/zero_support_riding/policies/) |
| 32 回合轨迹、统计及未通过项 | [recordings/](demos/zero_support_riding/recordings/)、[acceptance.json](demos/zero_support_riding/recordings/acceptance.json) |
| 过程、数据来源和使用说明 | [骑行成果梳理与 Demo 使用说明](docs/阶段2-算法实现g1骑车/骑行成果梳理与Demo使用说明.md) |
| 本次发布检查 | [reports/old_model_publication_20261201/](reports/old_model_publication_20261201/) |

视频为记录轨迹的 1 倍速展示。要验证策略每步读取自身状态的表现，请运行下面的 `policy` 模式。

## 已有环境中运行

使用已有且依赖齐全的 Linux／WSL Python 环境。版本见 [dependency_versions.json](demos/zero_support_riding/dependency_versions.json)，Python 3.12；实时仿真需要 CUDA 和 MuJoCo Warp，图形窗口需要可用显示环境。以下 `python` 指该环境的解释器。

```bash
# CPU 播放已保存的姿态轨迹
python -B -I demos/zero_support_riding/run.py --mode trajectory --duration 30
# GPU 实时闭环：策略每 0.02 秒读状态、输出动作，物理步长 0.002 秒
python -B -I demos/zero_support_riding/run.py --mode policy --duration 30
# 检查完整 Demo 的文件哈希及四组 CPU 回放；报告路径需要使用新名字
python -B -I scripts/validate_riding_archive.py --report tmp/my_release_check.json
```

可下载本分支的源码 ZIP，或克隆本分支后运行。也可单独发送完整 `demos/zero_support_riding/` 目录；目录包含资产、冻结运行代码、策略和轨迹，第三方依赖使用接收方已有环境。单个 `.pt` 缺少观测计算、动作映射和模型资产。

## 结果与适用范围

同批初态、每组 8 回合、每回合最长 30 秒：

| 指标 | 默认 BC 蒸馏 | SAC 微调试验版 |
| --- | ---: | ---: |
| 正常行进运行满时限 | 8/8 | 8/8 |
| 平均末速度 | 1.832 m/s | 2.119 m/s |
| 历史脚踏净功率指标 | 2.60 W | 7.13 W |
| 上半身正机械功率 | 5.57 W | 7.03 W |
| 短时阻力下运行满时限 | 8/8 | 6/8 |
| 严格双脚接触通过 | 0/8 | 0/8 |

依据：[任务验收](demos/zero_support_riding/recordings/acceptance.json)。SAC 微调的整体验收未通过，默认保留 BC 蒸馏版本。功率为机械量；脚踏历史指标采用当时的曲柄接口口径，完整能量收支尚未闭合。阻力实现的严格耗散检查也未通过，具体条件见主记录。

模型从 2 m/s 骑行状态开始，跳过零速起步与加速。旧轮地设置的有效滚阻偏弱，传动为旧版粘性单向实现；结果仅覆盖这版物理条件。机器人关节位置伺服电机正常工作，曲柄助力为零。腰部、手指保持预设目标，双臂通过一个协同动作维持平衡。当前没有实机验证或全身各关节独立学习的结论。

## 训练思路

先核对关节和接触，再用固定车架脚本轨迹训练基础踩踏 BC。随后在自由车架、临时侧撑下用 SAC 学习小幅腿部修正与节奏；通过几何标定和动态测试寻找双臂的有效协同方向，用反馈控制生成标签并训练双臂 BC。两者组合后评估撤撑骑行，再将腿部 SAC 的动作蒸馏到受限观测网络，最后开展小规模 SAC 微调对照。

数据全部来自仿真控制器和仿真策略，没有使用真实骑行示范。小训练误差只说明拟合参考动作；是否可骑行通过闭环评估单独判断。

## 开发说明

Demo 使用自身的 `runtime/` 冻结代码；开发训练代码在 `src/bicycle_sim/`。旧训练脚本保留原始数据路径和参数，部分训练需要本地完整 `output/phase2/` 归档；本分支提供演示与评估数据，未上传全部经验池及历史原始示范。复现演示可直接使用上述命令。

| 开发目的 | 入口 |
| --- | --- |
| 规划示范、基础腿部 BC | `scripts/fixed_frame_pedaling_baseline.py`、`scripts/train_leg_bc.py` |
| 腿部残差 SAC | `scripts/train_pedaling.py`、`src/bicycle_sim/rl/pedaling_env.py` |
| 双臂协同辨识与 BC | `scripts/build_steering_synergy.py`、`scripts/train_upper_steering_bc.py` |
| 腿部观测收紧、蒸馏与微调 | `scripts/leg_student_experiment.py`、`scripts/train_leg_student.py`、`scripts/train_observable_pedaling.py` |
| 闭环评估、接触和能量审计 | `scripts/review_observable_pedaling.py`、`src/bicycle_sim/rl/contact_review.py`、`src/bicycle_sim/rl/energy_audit.py` |
| 演示与文件校验 | `scripts/bicycle_demo.py`、`scripts/render_riding_progress.py`、`scripts/validate_riding_archive.py` |

`leg_student`、`student`、`leg_sac` 等旧文件名和命令参数保留为兼容接口；标准策略名称和对应关系见主记录。上游资产许可证随各资产目录保留。
