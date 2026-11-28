# 实验D：零速起步与全身踩踏课程

当前D主线已改为[固定车架主动踩踏与负载标定](实验D固定车架主动踩踏与负载标定.md)，再进入带侧倾支撑的零速起步。本文保留原移动支撑方案及奖励定义，用于复现已有运行。2026-11-23起，新学生实验改用绝对位置目标，见[绝对动作IL训练与检验](实验D绝对动作IL训练与检验.md)；本文的增量动作定义仅用于复现历史课程。

更新：2026-11-22。GPU冒烟与首轮8,388,608次交互训练已完成。最近1000个训练回合存活率94.7%，速度合格率0，尚未形成有效踩踏；完整支撑下冻结评测也未形成有效踩踏，当前不推进撤支撑。详见[首轮8M结果](实验D零速起步PPO8M结果.md)。C的接触求解调查与GPU全身初始化已完成；它们验证物理设置与初始接触，不代表D已学会骑行。

当前推荐使用独立的**v2接触/抓握区域奖励配置**，见[奖励调整与运行命令](实验D接触与抓握奖励调整.md)。本文下方保留v1设置和复现命令；v2尚待GPU冒烟与训练，不能把v1存活成绩当作v2结果。

## 目标与接口

D从静止学习起步、持续主动踩踏和自由骑行。使用同一个策略网络，所有阶段都执行全部35维动作（手臂14、手指6、腿12、腰3），观测固定207维；不冻结上肢，不拼接独立下肢策略，不增加阶段编号、课程进度或支撑强度输入。历史曲柄辅助观测位置保留为常数0，避免接口变化。

配置：`configs/rl/bicycle_d_zero_start_ppo.json`，研究标识为`"experiment": "D"`。旧C配置继续使用原兼容标识B。共用的人车构建器同时接受B/D，但D有独立约束检查。

每次重置的人车平移、转动、轮速、曲柄、脚踏铰链及机器人关节速度全部为0。`crank_speed_rad_s=3.7037`只作为踩踏奖励的参考速度；新增`initial_crank_speed_rad_s=0`单独控制初始曲柄速度。初始相位沿用已验收参考，约0.19075 rad，踏板接近前后水平，具有下压驱动力臂。本版尚未随机化起始曲柄相位。

腿部为`rate_position`：`target += clip(action,-1,1) * 2.5 rad/s * dt`，目标限制在完整关节范围内。目标从已验收骑姿开始，动作0保持当前目标；每回合重置。它不运行相位参考、IK跟踪或参考速度前馈。腿部目标仍通过原12维归一化目标观测提供给策略，实际关节与脚踏姿态也保持可见。该方式仍需策略根据误差纠正目标，不能保证脚丢失后自动重新踏上。

## 继承的物理与GPU初始化

- 解析椭球轮胎、轮地6维接触pair、b=0.00405 m、滑动摩擦0.8。
- 全局elliptic摩擦锥、impratio1；仅轮地pair的solreffriction为0.005 1。
- 法向接触参数及2 ms物理步长保持原值，控制周期20 ms。
- 无座位/手把equality，无后轮电机、转向执行器；曲柄辅助严格为0。机器人的关节电机由策略控制。
- 复用`assets/references/g1_bicycle_no_weld_rolling_elliptic.json`；D的奖励、控制映射和支撑力矩不改变人车模型指纹，无需重复生成相同接触物理的初始化。

实际GPU初始化：`output/phase2/whole_body_rolling_elliptic_init_gpu/results.json`。backend为mjlab/MuJoCo-Warp，passed=true，支撑与双手接触比例均1.0，最大穿透0.712965 mm。初始化准备时曾固定车架并临时保持曲柄位置；D训练中不保留这些准备约束或曲柄保持。

## 课程与奖励

课程按累计实际交互数平滑变化，两个端点之间使用smoothstep。默认计划如下，属于待训练验证的起始计划，进度不会根据成功率自动推进：

| 累计交互 | 侧倾支撑比例 | 辅助奖励比例 |
| --- | --- | --- |
| 0～8,388,608 | 1 | 1 |
| 8,388,608～25,165,824 | 平滑1→0 | 1 |
| 25,165,824～33,554,432 | 0 | 平滑1→0 |
| 33,554,432以后 | 0 | 0 |

第一轮只训练8,388,608次交互，在完整支撑阶段结束。先检查有无连续向前转动、双脚参与及正脚踏做功，再续训撤支撑。若仍未形成有效踩踏，可在同一策略上保持初期课程继续训练，不能把课程时钟前进当作能力已经提高。

支撑只给bike_frame施加绕水平前向轴的外部侧倾力矩，kp=600 N·m/rad、kd=80 N·m·s/rad、上限120 N·m；不施加平移力，不控制曲柄、车轮或车把。它是明确的平衡辅助，可能做正功，也可能通过耦合影响整车，不能将早期阶段叫作无辅助骑行。记录其力矩、子步采样的有符号功率和正功率估计；比例为0时写入的力矩严格为0。

主目标始终是平衡、2 m/s目标前向速度和方向稳定：直立程度调制速度分数，低速连续扣分，并惩罚侧向速度和偏航角速度。方向稳定没有新增未观测的世界航向目标。辅助项是双脚接触、手指接触、正向曲柄速度、正向脚踏功率和动作幅值/变化正则；课程末段所有辅助项权重都精确降为0，不保留接触、轨迹、踩踏或动作平滑奖励。曲柄速度项只给正向转动提供早期信号，不定义外部踩踏时钟。

停住时即使获得接触奖励，总奖励率仍为负。D摔倒惩罚为30，避免20秒静止负回报使早摔反而更划算。最终主要任务仍要求速度，不能靠支撑站住拿到成功。

训练默认PPO：课程改变时不复用SAC历史回放中的旧奖励。D显式使用discount_factor=0.999，C已完成SAC实验仍为0.99；这不是对C结果的重写。支撑撤去会改变状态分布，不保证原动作或性能保持不变；采用相同接口和缓慢变化减少额外切换因素，仍须逐步验收。

## 指标与成功定义

前4秒为起步宽限期。`episode_mean_forward_speed_mps`仍统计全回合；`episode_speed_in_band_fraction`对宽限期后控制步统计，最后5秒另统计速度比例。20秒不倒且这两项分别至少90%处于1.5～2.5 m/s，才为速度合格。宽限期不改变终止、奖励或时间限制。

`d_free_riding_success`还要求**整回合支撑比例与辅助奖励比例均为0**；训练日志报告`d_free_riding_20s_rate`。完整支撑阶段该值应为0。普通`survival_20s_rate`和`speed_qualified_20s_rate`仅作诊断，不能把有支撑的速度合格率当作自由骑行成功。

同时检查：`both_feet_contact_fraction`、`crank_speed_mean_rad_s`、`d_net_crank_turns`、`foot_to_crank_power_mean_W`、`external_crank_power_mean_W`（应为0）、`d_support_positive_power_W`和`d_auxiliary_reward_rate`。净圈数、接触及功率是踩踏证据，不属于末段奖励。平均速度/净圈数也不能单独证明规律踩踏，需要看曲柄转速、两脚轨迹和接触时序的回放。

## 用户GPU运行顺序

先做短冒烟，检查学习更新、零速重置、接口，以及临时切到最终课程后支撑/辅助奖励均为0。使用4个环境，不是训练结果：

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.train_rider \
  --algorithm ppo --config configs/rl/bicycle_d_zero_start_ppo.json \
  --smoke --num-envs 4 --output runs/d_zero_start_ppo_smoke
```

通过后运行第一轮完整支撑训练：

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.train_rider \
  --algorithm ppo --config configs/rl/bicycle_d_zero_start_ppo.json \
  --transitions 8388608 --output runs/d_zero_start_ppo_seed42_8m
```

冻结策略检查当前完整支撑下是否学到有效踩踏。显式指定课程时钟0；这个结果不计为自由骑行成功：

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.probe_rider_gpu \
  --controller policy --source-run runs/d_zero_start_ppo_seed42_8m \
  --curriculum-fixed-transitions 0 --num-envs 128 --steps 1100 \
  --first-episodes-only --record-all-envs \
  --output output/phase2/d_zero_start_8m_supported_eval
```

只有冻结评测确认已经学到有效踩踏后，才使用同一个策略及优化器状态推进撤支撑；首轮8M训练日志尚不满足该条件。以下为后续推进命令，课程时钟自动继承上一轮completion.json：

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.train_rider \
  --algorithm ppo --config configs/rl/bicycle_d_zero_start_ppo.json \
  --resume runs/d_zero_start_ppo_seed42_8m/final.pt \
  --transitions 8388608 --output runs/d_zero_start_ppo_seed42_16m
```

若需继续学习完整支撑下的踩踏，给续训命令添加`--curriculum-fixed-transitions 0`。释放保持时，默认按累计交互推进；可用`--curriculum-start-transitions 8388608`明确从撤支撑起点继续，避免保持训练期间累计的交互数使课程跳得过快。续训会重新初始化环境回合，不恢复上一次物理状态、随机数流或未结束rollout；只接受完成的非冒烟D运行的final.pt，不能将C检查点直接作为D续训。

正式自由骑行评测默认固定在支撑/辅助奖励完全为0的最终课程，仍从零速度开始：

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.probe_rider_gpu \
  --controller policy --source-run runs/d_zero_start_ppo_seed42_8m \
  --num-envs 128 --steps 1100 --first-episodes-only --record-all-envs \
  --output output/phase2/d_zero_start_8m_free_eval
```

早期策略在这个评测中失败是有效诊断。`train_rider --evaluate`同样默认最终课程；只有显式指定`--curriculum-fixed-transitions`才进行带支撑诊断，元数据会记录实际设置。所有输出目录必须新建，避免覆盖旧实验。

## 本地检查与当前边界

原生CPU零动作预检结果在`output/phase2/d_zero_start_setup_cpu/results.json`：3秒曲柄电机力矩0，最大车架倾角0.000979 rad、最大水平速度0.021715 m/s，无求解器警告。短时微移包含接触落定，不可把该检查宣传为机器人已经能够起步或自由骑行。

回归覆盖课程边界/固定进度、零速与零辅助约束、目标保持/全范围可达、支撑方向和撤去、末段仅保留主目标、起步宽限期、部分重置隔离、207维观测不含阶段切换、续训时钟和评估默认最终课程。新增GPU集成测试在当前设备不可见时跳过，用户GPU冒烟已完成；当前完整训练结果见首轮8M报告，冻结策略评测仍待运行。

本轮完整回归：146项通过，6项CUDA相关测试因设备不可见跳过；Ruff及差异空白检查通过。用户已完成D GPU冒烟及首轮8M训练；学习效果未通过踩踏验收，冻结策略评测仍待运行。
