# 实验D接触点功率口径与多种子验证

**历史方案，已停用。** 用户随后要求取消接触做功统计和奖励，当前行为见[停用接触做功统计与奖励](实验D停用接触做功统计与奖励.md)。下文保留当时调查及旧协议说明，不适用于当前默认入口。

2026-11-24：修正后续评估及RL的接触输入功定义，保留当前DP权重和所有历史结果。代码、CPU流程与测试已检查；新口径的GPU多种子结果待本地运行。DPPO尚未实现。

## 功率定义

旧指标累计正确鞋底接触力对曲柄轴的力矩乘曲柄角速度，漏掉自由踏板自转对应的功。60°GPU诊断已测得旧曲柄项合计−11.857 J、踏板自转项+25.122 J，固定基座近似正确踏面输入+13.266 J；该历史诊断说明需要更换口径，不能直接据此重判旧六起点结果。

新定义标识为`correct_surface_contact_point_v1`，在每个2 ms物理子步计算：

```text
P_contact = Σ F_on_pedal · v_pedal_at_contact
v_point = v_base + ω_base × (p − p_base)
        + ω_crank × (p − p_crank)
        + ω_pedal_relative × (p − p_pedal)
W_interval = Σ_substeps P_contact × physics_dt
```

只累计同侧鞋底与实际踏板上表面的有效接触，过滤踏板背面、边缘之外、错侧脚、其他身体碰撞及无效接触槽。接触力方向统一为作用在踏板上的力；速度使用子步前后广义速度中点和当前运动学位置计算。当前模型的曲柄轴与踏板轴平行，鞋底/踏面接触为`condim=3`，无需额外接触力偶项。公式已与旋转、平移自由车架的MuJoCo点雅可比速度核对。

这是正确踏面接触输入功，仍不是完整的人车能量收支。其他身体接触、车架约束、传动和储能变化未全部审计；运动中的车架也可能把能量传回脚。正输入不能单独代替接触、运动和无助力验收。当前工作仍是固定车架阶段。

## 评估与奖励

`evaluate_pedaling_il`和`compare_pedaling_startup_il`默认使用`--power-definition contact-point`。需要复现旧口径时显式传`--power-definition legacy-crank`。未重写历史结果、示教、采集筛选或MPC目标。

新`results.json`同时保存：

| 字段 | 含义 |
| --- | --- |
| `power_definition` / `qualification_protocol` | 当前功率版本及`startup_contact_point_v2`验收版本 |
| `startup_protocol` | 全回合判定，净功使用新接触点定义 |
| `first_two_turns` | 首次达到两净圈之前的判定；未到两圈时为null |
| `each_correct_contact_input_work_J` / `net_correct_contact_input_work_J` | 新口径每脚及合计净功 |
| `legacy_qualification` | 同一条新轨迹按旧曲柄功口径的判定，包含全段和首次两圈 |
| `pedal_power_audit` | 曲柄、自转、固定基座近似、完整接触点功及基座运动贡献 |
| `reward_power_consistency_max_error_W` | GPU奖励输入与同周期测量平均功率的最大差，验证入口要求不超过1e−5 W |

轨迹增加`correct_contact_work_J`及正、负功字段。原`correct_foot_work_J`与`foot_to_crank_*`仍表示旧曲柄项，不能把这些旧字段当成新输入功。`startup_protocol.each_correct_foot_work_J`表示该协议选用的功，需结合`work_definition`读取。

仅替换净功的测量定义：合计净功仍须达到原门槛，正转、正确承载、手部区域/对握、物理安全、至少两圈、零电机等门槛保留；不增加每腿必须正功或左右均衡配额。首次两圈通过后若后来掉脚，全段仍失败，两种结果分别记录。

RL环境已接入相同子步测量，奖励调用的功率为**整个控制周期有符号接触净功÷控制周期时长**，随后沿用现有功率奖励的归一化和限幅。没有用仅正功的积分替代净功。未改动作、207维观测、奖励权重或物理参数；RL测量与评估共用内部监视器，避免重复积分。部分环境重置只清理被重置环境的统计。

后续RL环境基准配置：

`configs/rl/bicycle_d_stationary_trainer_absolute_contact_power_ppo.json`

相较旧绝对动作配置只增加顶层`d_contact_power_definition`。不含该字段的旧配置继续使用旧定义以保留复现；新配置的物理模型指纹与旧配置一致。配置文件中的PPO名称沿用现有环境入口，不代表已经实现DPPO，也不能把DP权重直接当作现有高斯PPO/SAC权重加载。当前DP属于IL，修改奖励不需要重新训练它。

## GPU验证命令

保持当前`r1/final.pt`，6个零速起点×3个DDIM初始噪声种子，共18回合；0°优先，每回合最多1000控制步/20秒。每次使用全新环境和策略历史，4步执行前缀不变。采样种子不保证GPU接触求解确定性。

```bash
.venv/bin/python -m bicycle_sim.cli.validate_pedaling_diffusion \
  --run output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1 \
  --checkpoint final.pt \
  --sampling-seeds 42 43 44 \
  --device cuda:0 \
  --output output/phase2/d_pedaling_dp_chunks64_v1_seed42_r1_contact_power_v2_validation
```

加`--dry-run`可只查看任务表，不需要GPU，也不创建输出目录。如需先仅测0°，加`--phases 0`并使用另一个全新输出目录。正式命令明确要求可见CUDA，不回退CPU。

入口逐回合检查权重哈希、功率版本、初相位、采样种子、执行前缀和奖励功率一致性。`validation.json`每回合更新，分别汇总首次两圈通过数、完整时长通过数及旧口径通过数；原始轨迹、动作块和停止状态在各`phaseXXX/seedYY`子目录。运行异常会保存已完成的结果及失败原因，保留部分产物。

验证重点是0°右脚失效是否稳定出现，以及其余起点能否在新口径下稳定完成。代理环境CUDA不可见，CPU短流程仅用于验证接口和公式，不能作为这18回合的成功率。获得这些结果后再决定DPPO接入及探索约束。

本次相关回归215项通过、4项CUDA测试跳过；真实权重18任务dry-run通过。相同60°初态/权重/采样种子的原生CPU新旧口径3步配对中，qpos、qvel和动作逐值相同，新报告保留的旧startup判定与旧模式完全一致。该短回合只验证测量及保存链路，不计GPU策略验收。
