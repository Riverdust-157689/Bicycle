# 实验C减速差异调查

日期：2026-11-22。

## 结论与证据边界

原滚阻参数确实启用，但旧的“刚性配重＋姿态导轨”台架高估了相同参数在独立接触载荷、自由车架结构下的实际减速。原生MuJoCo的完全无驱动对照，已经可以在没有机器人策略、没有踩踏、没有外部推进的情况下复现接近C的慢减速。因此，不能再把差异主要归因于机器人通过其他接触持续补能，也不能继续用旧台架的14.8秒停车时间作为自由人车工况的保证。

当前证据支持：接触结构和约束自由度改变了软接触摩擦求解的实际响应；滚阻系数b给出力矩尺度/上限，并不保证每个接触始终施加bN的阻力矩。观察到接触正则化R与实际滚阻力矩均发生显著变化，改变impratio的诊断对照进一步支持这一解释。

本轮完成原生CPU全长对照、Warp CPU短时对照及C保存GPU状态的运动学/能量复核。用户随后完成了GPU全长结构对照，结果支持结构性软接触响应的解释（见第6节）；但没有证明C的全部差异都来自这一机制。未修改训练配置、接触参数、初始化参考或检查点，未启动新训练。

## 1. 保存的C速度是否虚高

输入：`output/phase2/b_whole_body_rolling_speed_16m_eval/`。读取`cohort_trajectory.npz`中0和111号完整首回合，使用该评测保存的`scene.xml`。

只做运动学与能量重建，不调用`mj_step`，不使用CPU动力学重新生成轨迹。

| 项目 | 0号 | 111号 |
| --- | --- | --- |
| 原记录前向速度与姿态投影重建的最大误差 | 5.19e-7 m/s | 7.49e-7 m/s |
| 位移差分速度与相邻边界速度均值的误差中位数 | 0.0229 m/s | 0.0188 m/s |
| 整回合水平路径长 | 27.99 m | 29.43 m |
| 10秒原记录前向速度 | 1.6561 m/s | 1.5221 m/s |
| 10秒世界水平速度模长 | 1.6562 m/s | 1.5221 m/s |
| 10秒后轮轮缘速度 | 1.6575 m/s | 1.5222 m/s |
| 10秒前轮轮缘速度 | 1.6847 m/s | 1.5304 m/s |
| 记录的曲柄辅助功率绝对值最大值 | 0 W | 0 W |

保存数据支持车辆确实仍在前进，不是仅用轮速冒充车速，也不是前向坐标变换造成约1 m/s的虚高。20 ms边界速度与区间位移差分不能要求完全相等。

系统机械能并非全程被动：0号初始K+U约434.455 J、1秒约472.551 J；111号初始434.440 J、1秒473.569 J。初期还有更大的瞬态能量峰值。能量来自保存状态重建，不能据此把增量全部归于腿部电机，也不能判断有多少输入最终成为前进动能。旧记录缺少完整控制量、轮地GPU力矩和物理子步能量账本，无法还原精确的做功与数值误差分解。

## 2. 无驱动的结构对照

所有组保持总质量43.3942352 kg、轮胎几何、传动、轮地6维接触pair、b=0.00405 m、滑动摩擦0.8、初速2 m/s与2 ms步长。后轮/前轮初速对应纯滚动，曲柄初始静止，唯一的传动执行器是gain=0的被动自由轮。统计采样点的执行器功率最大值均0 W，无求解器警告。

| 组别 | 车架与载荷结构 | 10秒速度 | 20秒速度 |
| --- | --- | --- | --- |
| rigid_guided | 旧台架：刚性配重，车架只允许x/z平移 | 0.5103 m/s | 0.00486 m/s |
| contact_guided | 独立配重通过车座接触承载，车架仍只允许x/z平移 | 0.9627 m/s | 0.3987 m/s |
| contact_free | 独立接触配重，车架保留freejoint | **1.4399 m/s** | **0.9925 m/s** |

独立配重使用无阻尼的世界x/z滑动自由度，禁止侧移与旋转；转向在所有对照中锁定。它不是完整自由骑行：导轨可承受侧向力及力矩，但不提供前进/竖直方向做功。独立配重下表面经车座接触加载，不与车架刚性连接。该简化用来隔离载荷传递和自由度的影响，不用作骑行成功证明。

对照已足以否定“没有脚踏功就必然像旧台架一样在14.8秒停住”。C在10秒约1.52 m/s，与新被动对照约1.44 m/s接近，但不能把两个模型的差值直接解释为策略输出功率。

## 3. 为什么同一个b产生不同减速

原生对照1秒时的轮地接触统计：

| 组别 | 平均滚阻力矩模长/(bN) | 平均接触正则化R | 两轮滚阻瞬时功率之和 |
| --- | --- | --- | --- |
| rigid_guided | 0.981 | 0.00358 | -13.21 W |
| contact_guided | 0.823 | 0.01726 | -9.81 W |
| contact_free | **0.358** | **0.05698** | **-4.21 W** |

R是接触求解内部正则化项，不是轮胎真实材料阻力。上述比值是接触切平面内滚动阻力矩的模长指标；当前使用金字塔摩擦锥，不能把它视为每个方向独立的精确库仑系数辨识。

contact_free在1秒的两轮总法向载荷约425.697 N，接近mg；并非只是配重没有压到轮上。其滚阻没有接近名义bN力矩，实际耗散明显较小。改变结构后既有R改变，也有载荷分布、惯量和接触运动变化，所以不把单个R数值当作全部动力学解释。

保持contact_free的b不变，只做诊断性impratio对照：

| impratio | 10秒速度 | 20秒速度 |
| --- | --- | --- |
| 1（现有值） | 1.4399 m/s | 0.9925 m/s |
| 10 | 0.6063 m/s | 0.06086 m/s |
| 100 | 0.5139 m/s | 约1.2e-10 m/s |

impratio会影响摩擦相对法向接触的阻抗；在金字塔摩擦锥中二者又有耦合。这里的10/100用于验证求解响应，**不是推荐直接把全身训练impratio改为100**。全局调整还会影响手把、座位、鞋底和其他接触，必须重新检查稳定性、穿透与初始化。

相关模型语义参见[MuJoCo接触计算](https://mujoco.readthedocs.io/en/stable/computation/)、[求解器参数](https://mujoco.readthedocs.io/en/stable/modeling/#solver-parameters)及[impratio定义](https://mujoco.readthedocs.io/en/stable/XMLreference/#option)。本调查的数值判断来自项目内实际对照。

## 4. 复现与GPU验证

原生产物：`output/phase2/c_coasting_gap_audit_native/results.json`、`coasting_gap.png`和各组XML。

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.audit_coasting_gap \
  --backend native \
  --output output/phase2/c_coasting_gap_audit_native_repeat
```

本地GPU执行同样5组20秒对照，同时重新分析保存的C状态：

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.audit_coasting_gap \
  --backend warp --device cuda:0 \
  --output output/phase2/c_coasting_gap_audit_gpu
```

GPU路径通过实际Warp接触力API读取轮地力与滚阻力矩；不把原生求解器的R伪装成GPU数据。Warp CPU短时回归已验证新独立接触/自由车架对照的速度与原生一致。该短时结果不替代GPU完整20秒验证。

重点检查contact_free在同样参数下是否明显慢于旧台架、10秒速度是否接近原生约1.44 m/s，以及实际滚阻力矩比例是否明显偏小。出现溢出/非有限状态时停止，不能将不完整结果作为通过。

## 5. 后续处理与实验D

先完成GPU结构对照，再决定采用更合适的接触求解参数、接触局部设置或显式被动阻力模型。任何候选都需以独立接触载荷、实际自由度的减速和稳态驱动功率验收，不能继续只以刚性配重台架选择参数。暂不直接增大b。

D可以把目标进一步明确为从静止开始学习起步与持续骑行：初始车速、两轮角速度、曲柄角速度都为0，不用初始转动掩盖驱动困难。第一阶段从避免死点的曲柄角度、合理接触姿态出发；支撑下的起步不算无支撑起步成功。全身统一策略、统一观测/动作定义、最终主要任务奖励与撤去支撑的要求保持此前讨论。D尚未新增训练实现或启动训练。

## 验证记录

完整测试：116项通过、5项CUDA相关测试因设备不可见跳过；Ruff检查与Git差异空白检查通过。新增4项回归覆盖无驱动结构差异、接触阻抗诊断、保存状态重建不进行动力学积分，以及Warp CPU短轨迹/接触力导出的一致性。

## 6. 用户GPU结构对照已完成（2026-11-22）

输入：`output/phase2/c_coasting_gap_audit_gpu/results.json`。

| 组别 | GPU 10秒速度 | GPU 20秒速度 |
| --- | --- | --- |
| rigid_guided | 0.510285 m/s | 0.004860 m/s |
| contact_guided | 0.962654 m/s | 0.398727 m/s |
| contact_free | **1.439637 m/s** | **0.992146 m/s** |
| contact_free_impratio10 | 0.587146 m/s | 0.057656 m/s |
| contact_free_impratio100 | 0.512873 m/s | 约1.6e-7 m/s |

五组均无求解器警告、采样执行器功率最大值0 W。GPU的contact_free在1秒的实际滚阻力矩比例约0.361，两轮法向载荷约425.692 N，与原生的核心结论一致。高impratio组出现少量CPU/GPU轨迹差异，不能将所有组宣称为逐步完全一致。

### 更合适的新物理候选

优先验证以下组合，而非继续增大b或直接全局使用impratio=100：

- 摩擦锥改为elliptic。
- 全局impratio保持1。
- 两条轮地pair的b保持0.00405 m、滑动摩擦保持0.8。
- 只给这两条pair设置`solreffriction="0.005 1"`。
- 法向接触`solref="0.02 1"`、`solimp`和2 ms物理步长保持原值。

这里0.005是摩擦求解的时间参数，不是新增物理阻力系数。通过椭圆锥分离法向/摩擦求解，再调整轮地摩擦响应，避免通过全局高impratio同时硬化其他接触的摩擦。**摩擦锥本身仍是全局改变，会影响手/座位/脚踏接触，不能宣称其他接触行为完全不变。**

原生独立接触载荷/自由车架对照：

| 候选 | 10秒速度 | 20秒速度 |
| --- | --- | --- |
| 当前pyramidal、impratio=1 | 1.4399 | 0.9925 |
| 仅elliptic、impratio=1 | 0.7244 | 0.2303 |
| elliptic、轮地solreffriction=0.01 1 | 0.5246 | 0.0566 |
| **elliptic、轮地solreffriction=0.005 1** | **0.4819** | **0.00670** |

选中的5 ms候选在Warp CPU完整20秒验证为10秒0.481834 m/s、20秒0.006962 m/s、13.9秒低于0.1 m/s；无警告、无驱动。与原生的早期0.1～0.2秒垂直接触瞬态不逐点一致，差异约0.034 m/s，不能宣传短轨迹严格重合；5秒附近仍有约0.01 m/s的瞬态差异，10秒及20秒减速结果接近。前10秒的逐采样最大速度差约0.049 m/s，但速度积分的差约0.005 m；这仍只证明本台架的整体减速接近，不保证全身接触后端一致。新增回归按10秒末速及该段速度积分检验，同时保留旧pyramidal短轨迹的严格一致性检验。

原生1 ms步长收敛、静止、反向、离地与4 N·m诊断驱动均纳入检查。4 N·m只用于验证阻力可被克服，不加入训练，也不作为电机辅助。该阶段尚待GPU候选对照和全身接触初始化验收；后续GPU结果及独立配置接入见第7节。

候选结果：`output/phase2/c_coasting_solver_candidates_native/results.json`，Warp CPU补充结果为同目录`elliptic_5ms_warp_cpu.json`。

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.audit_coasting_gap \
  --suite solver --backend warp --device cuda:0 \
  --output output/phase2/c_coasting_solver_candidates_gpu
```

该入口显式将cone/impratio传给SimulationCfg，避免被默认值静默覆盖。后续若采纳候选，还需将设置正式接入人车模型构建器、初始化和训练环境，并生成新初始化，不可仅向配置添加尚未被读取的字段。

b/R约0.015仍是偏高阻力训练工况，未经实车辨识。候选的目的先是让名义滚阻在接近人车的结构下得到一致响应，不代表已经找到真实自行车参数。

候选补充验证：完整测试119项通过、5项CUDA相关测试跳过；Ruff和差异空白检查通过。新增验证覆盖法向参数保持、1 ms步长对照、静止/反向/离地、可克服负载，以及Warp CPU的10秒末速与速度积分。


## 7. GPU候选已通过，接入独立全身配置（2026-11-22）

用户实际GPU结果：`output/phase2/c_coasting_solver_candidates_gpu/results.json`。

| 候选 | GPU 10秒速度 | GPU 20秒速度 | 低于0.1 m/s时间 |
| --- | --- | --- | --- |
| pyramidal、impratio1 | 1.439637 | 0.992146 | 20秒内未达到 |
| pyramidal、impratio10 | 0.587146 | 0.057656 | 18.3秒 |
| elliptic、impratio1 | 0.734995 | 0.235486 | 20秒内未达到 |
| elliptic、轮地10 ms | 0.529896 | 0.058168 | 17.6秒 |
| **elliptic、轮地5 ms** | **0.481832** | **0.006963** | **13.9秒** |

五组均为无驱动、独立接触载荷与自由车架工况，求解器警告0、采样执行器功率最大值0 W。5 ms候选在10秒的实际滚阻力矩/名义上限比例约0.999824；GPU长期减速与Warp CPU结果接近。由此通过这一台架的GPU候选验收，不能把13.9秒停车时间直接当作机器人自由骑行的失效时间。

已新增独立配置：`configs/rl/bicycle_b_whole_body_direct_noassist_rolling_speed_elliptic_sac.json`。相对旧速度奖励配置只更改接触求解设置和新初始化路径：

```json
{
  "contact_solver": {"cone": "elliptic", "impratio": 1.0},
  "wheel_ground_solreffriction": [0.005, 1.0],
  "whole_body_reference_path": "assets/references/g1_bicycle_no_weld_rolling_elliptic.json"
}
```

轮地b=0.00405 m、滑动摩擦0.8、法向参数与2 ms步长保持原值。参数在模型编译前应用，初始化和训练的SimulationCfg同步读取模型cone/impratio，避免mjlab默认值覆盖。指纹包含cone和pair_solreffriction，补充非默认impratio的区分；旧参考在新物理下会被拒绝，旧配置仍能加载原已验收参考。

本地原生CPU全身初始化预检通过：座位/双脚支撑比例1.0、双手接触比例1.0、最大穿透0.5218 mm，腿部IK及周期参考拟合通过。结果在`output/phase2/whole_body_rolling_elliptic_init_cpu/results.json`，CPU姿态只保存为该目录的`cpu_candidate.json`，不作为已验收GPU参考。

下一步在用户GPU上运行全身接触初始化：

```bash
uv run --locked --extra training python -I -m bicycle_sim.cli.settle_whole_body \
  --config configs/rl/bicycle_b_whole_body_direct_noassist_rolling_speed_elliptic_sac.json \
  --device cuda:0 \
  --output output/phase2/whole_body_rolling_elliptic_init_gpu
```

通过后自动写入独立参考`assets/references/g1_bicycle_no_weld_rolling_elliptic.json`。验收继续使用现有座位/双脚支撑、双手接触、穿透、骨盆姿态与速度、IK和周期拟合阈值。初始化沿用固定车架/临时曲柄位置保持的姿态准备流程；训练中的曲柄辅助仍为0。全局elliptic会影响手、脚和座位的摩擦响应，因此此验收不能由滑行台架代替。

此文件仍是**C物理参数的独立验证配置**，初始速度仍为2 m/s，尚不是D零速课程。D后续从初始车速、轮速、曲柄速度全零开始，使用统一全身策略和相同观测/动作接口；不应直接用此配置启动D长训练。D课程此后已独立接入，详见[实验D零速起步课程](实验D零速起步课程.md)，尚待GPU冒烟与正式训练。

本轮接入验证：128项测试通过、5项CUDA测试因设备不可见跳过，Ruff与差异空白检查通过；未在本环境执行GPU全身初始化。


## 8. C调查收尾与D接入（2026-11-22）

GPU全身初始化已通过：`output/phase2/whole_body_rolling_elliptic_init_gpu/results.json`的backend为mjlab/MuJoCo-Warp、passed=true，支撑和双手接触比例1.0、最大穿透0.712965 mm。独立参考`assets/references/g1_bicycle_no_weld_rolling_elliptic.json`已生成，与独立候选模型指纹相符。

本次调查已完成原生/GPU结构对照、求解参数候选对照及全身接触初始化。结论是先采用elliptic、impratio1、轮地5 ms摩擦响应，不继续提高b；旧刚性导轨台架的停车时间不外推到自由人车。新参数是训练工况，仍不是实车参数辨识。旧C训练及检查点保留，不宣称修改参数后策略表现已改善。

D使用此接触物理与GPU参考，独立配置`bicycle_d_zero_start_ppo.json`，从全部速度为0开始，统一全身策略并逐渐撤去支撑/辅助奖励。实现与运行顺序见[实验D零速起步课程](实验D零速起步课程.md)。
