# 旧模型骑行成果、训练过程与 Demo 使用说明

整理日期：2026-12-03；实验结果保持原统计。本分支发布旧模型的代码、策略、视频和紧凑评估数据，物理源码基准为 `9c9140f`。本文是本分支的主要过程记录。

## 当前结论与结果

默认控制为**基础踩踏 BC＋190 维腿部 BC 蒸馏策略＋双臂平衡 BC／EMA20**。平地、2 m/s 初速、小幅初始侧倾、自由车架、零侧撑、零曲柄电机条件下，同批 8 个初态均闭环运行满 30 秒。

| 每组 8 回合、最长 30 秒 | 默认 BC 蒸馏 | SAC 微调试验版 |
| --- | ---: | ---: |
| 正常行进运行满时限 | 8/8 | 8/8 |
| 平均末速度 | 1.832 m/s | 2.119 m/s |
| 历史脚踏平均净功率 | 2.60 W | 7.13 W |
| 上半身平均正机械功率 | 5.57 W | 7.03 W |
| 历史动力与供能综合达标 | 4/8 | 8/8 |
| 短时阻力下运行满时限 | 8/8 | 6/8 |
| 严格双脚踏板接触通过 | 0/8 | 0/8 |

依据：[acceptance.json](../../demos/zero_support_riding/recordings/acceptance.json)、[independent_validation.json](../../demos/zero_support_riding/recordings/independent_validation.json)。整体任务验收 `overall_passed=false`：试验版阻力后恢复退化，严格脚接触与严格阻力耗散未通过。统计属于本次实验后的描述性复核，未预注册选择协议。

W 是每秒机械做功，J 是累计能量；上半身正机械功率只累计正向输出。历史脚踏指标沿用曲柄接口的统计口径，尚无完整机械能收支闭合，也无电池耗电结论。严格脚接触要求双脚各有至少 80% 物理子步达到受力门槛，独立于存活指标。

## 从零开始怎样走到当前方案

| 阶段 | 做法和目的 | 实际结果 |
| --- | --- | --- |
| 核对物理接口 | 检查关节与执行器顺序、脚踏／手把／车座接触及传动 | 明确控制目标如何产生力，避免依赖隐藏固定连接 |
| 早期全身 SAC | 直接探索 35 维动作，约 1678 万条样本 | 未形成持续踩踏，最终 128 回合均未运行满时限，转向分模块训练 |
| 固定车架采集示范 | 用脚本规划脚踏运动，先记录 3 秒、151 帧实际状态与同拍控制目标 | 得到可审计的第一份仿真示范 |
| 基础腿部 BC | 先拟合示范，再加入期望相位与状态扰动 | 早期训练误差很小，闭环失败；改进后固定车架踩踏 60 秒、35.009 圈 |
| 自由车架腿部 SAC | 冻结基础 BC，学习 12 个角度修正和 1 个节奏量；训练早期临时侧撑隔离平衡问题 | 改善驱动力；撤撑会倒，继续处理上半身平衡 |
| 双臂协同控制 | 几何计算与动态脉冲测试辨识协同方向；将标定反馈动作作为 BC 标签 | 双臂学习一个协同强度，与腿部组合后实现限定条件下撤撑行进 |
| 观测收紧与滤波 | 用原 227 维 SAC 的动作训练 190 维 BC 蒸馏策略；双臂输入使用 EMA20 | 得到当前默认策略；独立复测中上半身正功率约降 21% |
| 小规模 SAC 微调 | 从 190 维模型初始化，冻结归一化与隐藏层，仅更新输出层和探索标准差，采集 32768 条样本 | 正常动力增强，阻力下 2 回合停踏后侧倾，保留为试验版 |

BC 是用给定状态和参考动作训练网络；SAC 是在仿真中尝试动作、根据奖励更新策略。拟合误差只检查模仿程度，闭环检查策略读取自身动作造成的新状态后能否持续控制。

## BC 数据来自哪里

所有训练标签来自 MuJoCo 仿真。基础 BC 使用脚本规划的关节目标；改进版包含一条 20 秒、1001 帧示范，并对状态加扰动作为数据增强。扰动样本沿用原目标，不能据此认定参考控制具备对应的恢复能力。

腿部蒸馏数据由已训练的 SAC 参考策略闭环生成，共 32 个 30 秒回合、48000 帧，按整回合划分 24 个训练回合和 8 个验证回合。双臂 BC 使用约 28000 个仿真采样状态与 20000 个合成扰动状态，标签来自经过协同辨识的反馈控制，反馈参数为 P30／D2 并限幅。当前没有使用真实人类或真实机器人的示范数据。

## 运行时各模块做什么

| 模块 | 正式文件 | 输入与输出 |
| --- | --- | --- |
| 基础踩踏 BC | [leg_bc/](../../demos/zero_support_riding/policies/leg_bc/) | 29 维：12 腿角、12 速度、曲柄相位 sin/cos、转速、指令相位 sin/cos；输出 12 个目标角 |
| 默认腿部 BC 蒸馏 | [leg_student/](../../demos/zero_support_riding/policies/leg_student/) | 190→128→128→13；12 个受限修正及 1 个节奏量 |
| SAC 微调试验版 | [leg_observable_sac/](../../demos/zero_support_riding/policies/leg_observable_sac/) | 同样 190 维接口，替换默认修正网络 |
| 原 SAC 参考策略 | [leg_sac/](../../demos/zero_support_riding/policies/leg_sac/) | 227 维参考策略，保留权重和环境构建依赖 |
| 双臂平衡 BC | [upper_bc/upper_policy.pt](../../demos/zero_support_riding/policies/upper_bc/upper_policy.pt) | 14 维接口中有效控制依赖侧倾和侧倾速度，EMA20 后输出 1 个协同强度，映射到固定上半身方向 |

190 维由 99 维传感器代理特征和 91 维控制内部量组成。前者包括 IMU 重力方向／角速度、43 个关节位置和速度、转向、曲柄和轮速；后者包括相位、历史动作等。actor 去除了接触真值、相对骨盆位姿和车体线速度。观测顺序、归一化与关节顺序随各目录的 `preprocessing.json` 保存。

网络输出由机器人关节位置伺服执行。双臂按每拍当前状态实时推理，无额外解析平衡反馈或残差网络；上半身 17 维协同方向中腰部三维为零，手指保持预设。车架、骨盆、手和脚没有理想焊接支撑，曲柄助力和直接转向电机为零；内部传动属于机械模型。可微分世界模型尚未接入。

兼容名 `leg_student`／`--controller student` 对应 BC 蒸馏；`--controller leg_sac` 对应 190 维 SAC 微调，目录 `policies/leg_sac/` 则保存原 227 维参考策略。

## 视频、轨迹和验收文件

| 成果 | 路径 |
| --- | --- |
| 正常行进并排视频 | [normal_comparison.mp4](../../demos/zero_support_riding/media/normal_comparison.mp4) |
| 阻力后失败并排视频 | [brake_failure_comparison.mp4](../../demos/zero_support_riding/media/brake_failure_comparison.mp4) |
| 对照曲线与失败分析 | [recordings/](../../demos/zero_support_riding/recordings/) |
| 完整 Demo | [zero_support_riding/](../../demos/zero_support_riding/) |
| 本次分支发布检查 | [old_model_publication_20261201/](../../reports/old_model_publication_20261201/) |

视频左侧为 BC 蒸馏，右侧为 SAC 微调；30 秒、25 fps、1 倍速。网格固定在世界坐标，间隔 1 m。视频读取保存的 GPU 姿态，无重新积分或插值；失败回合在 27.90 秒终止，余下画面冻结并显示终止。视频样本的默认脚踏功率约 1.569 W，低于历史 2 W 门槛；整批表现以上表为准。

## 组内如何复现

在已有依赖的 Linux／WSL 环境中，从仓库根目录运行：

```bash
python -B -I demos/zero_support_riding/run.py --mode trajectory --duration 30
python -B -I demos/zero_support_riding/run.py --mode policy --duration 30
python -B -I demos/zero_support_riding/run.py --mode policy --controller leg_sac --duration 30
python -B -I demos/zero_support_riding/run.py --mode trajectory --controller leg_sac --challenge brake --sample 1
python -B -I scripts/validate_riding_archive.py --report tmp/my_release_check.json
```

`trajectory` 在 CPU 播放已记录姿态；`policy` 需可见 CUDA，重新运行策略与物理。控制周期 0.02 秒，物理步长 0.002 秒。`sample` 可选 0～7；空格暂停，`--speed` 调整显示速度；`--headless --report 新路径` 保存无窗口运行结果。只看视频可直接播放 MP4。

将完整 `demos/zero_support_riding/` 目录交给接收方，或下载本分支 ZIP 后运行。Python 和第三方依赖由接收方提供，版本见包内 `dependency_versions.json`。全部策略、模型、冻结代码和紧凑轨迹已附带，运行不依赖原仓库临时文件。完整历史示范、优化器、经验池和续训状态保留在本地 `output/phase2/`，本分支未打包全部训练归档。

## 旧模型适用条件和未通过项

旧轮胎名义滚阻参数存在，有效阻力在旧接触设置下偏弱；旧传动使用粘性单向实现。上半身也会向系统输入机械能。2 m/s 初态跳过起步与加速，平地小扰动结果尚未覆盖零速、坡道、大扰动和实机。严格脚接触要求未通过。

短时阻力在 5～7 秒施加，控制子步过零时出现最大累计约 0.109 mJ 微小正功，严格耗散检查未通过。SAC 微调有两个回合分别在 26.80／27.90 秒侧倾终止，恢复能力退化。该试验用作边界与失败证据。

新版物理模型的零速训练在主工作区独立维护；本分支固定旧模型代码和结果。

## 发布与分享

分支为 `experiment/hierarchical-riding-demo`，旧物理基准为 `9c9140f`。本地目录整理至 `releases/old_model/`。群消息、分享文件和验证命令统一见 [SHARING.md](../../SHARING.md)。

本轮仅整理目录、说明和分享材料，没有新增训练。过期计划及单轮记录的原文已校验后合并到 [historical_records.zip](../../reports/old_model_release_20261203/historical_records.zip)，对应原路径与 SHA-256 见 [historical_records.json](../../reports/old_model_release_20261203/historical_records.json)。保留策略、归一化、关节顺序、模型资产、许可证、全部紧凑评估轨迹、成功与失败视频及开发代码。

原发布验收包含 174 个 Demo 文件哈希、四组 CPU 轨迹回放、54 项控制接口测试和默认策略 30 秒 GPU 实时闭环。本轮重新核对文件与 CPU 回放，报告单列在 [release_validation.json](../../reports/old_model_release_20261203/release_validation.json)，该复核没有新增 GPU 骑行结论。
