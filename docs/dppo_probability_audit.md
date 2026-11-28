# DPPO 零更新概率一致性诊断

本工具是独立进程，只读取固定 checkpoint 与已有观测，不修改训练代码、配置或源权重。
它不运行物理仿真、不计算任务成功率，不执行 backward 或 optimizer.step。
可在原训练继续时运行；两者会共享 GPU 计算资源。

```bash
.venv/bin/python -m bicycle_sim.cli.audit_dppo_probability \
  --device cuda:0 \
  --output output/phase2/d_road_A_dppo_probability_gpu_v1
```

默认读取 `runs/d_road_A_dppo_grouped_balance_v1_seed42/stages/stage00_road1000_attempt001/initial.pt`。
可通过 `--run`、`--checkpoint` 指定其他固定权重。推荐使用 initial.pt，避免训练正在覆盖 best.pt 时发生文件竞争。

观测来自该级初始化评估的 `first_decision.npz` 中真实 history，并加入保存的 8 条预检观测。
预检观测重复为历史输入，报告会区分这种输入与真实记录的 history。
这些输入不覆盖整个训练状态分布；若未复现异常，不代表真实训练批次已经通过一致性检查。

## 检查内容

使用实际采样函数生成去噪链，并临时记录每次采样使用的高斯均值和标准差。
然后固定所有观测、去噪前后的 latent 和去噪时刻，重算密度，不重新采样动作。
默认采集批量为 1、3、24，训练重算批量为 128。

- `sampler_vs_saved_logp`：实际采样时的高斯与保存旧概率时的重算是否一致。
- `same_batch_same_time`：相同批量、相同去噪时刻，重复前向。
- `same_size_mixed_time`：保持批量大小，混合去噪时刻。
- `large_batch_same_time`：改变批量大小，保持同一去噪时刻。
- `large_batch_mixed_time`：128 条混合去噪时刻，接近更新时的计算形状。
- `*_grad_enabled`：重算时开启训练实际使用的 autograd 前向，但不反向传播或更新。
  参数的 requires_grad 标记仅在本诊断进程内临时变化，结束后恢复；权重和 grad 不变。
- `collector_storage_replay`：经过真实 ChunkCollector 的保存、补齐和训练索引，再重算概率。
  只回放已有观测，使用人工回合边界触发不同长度的记录；不是自行车仿真。

检查分别在默认精度与严格 IEEE FP32 下执行。每种精度各自采样、保存旧概率并重算；
不把不同精度生成的样本直接作为新旧概率比较。设置仅作用于诊断进程，并在退出上下文时恢复。
CUDA 使用与训练相同的 Warp 所有、Torch 使用的 stream 上下文，不创建物理模型。

## 结果

输出 `results.md` 为总表，`results.json` 包含每个动作组的均值误差、以标准差为单位的均值误差、
标准差误差、log_prob 误差、概率比及多个 clipping 阈值下的比例。
`float64_density_clip_fraction_0_001` 只将高斯密度和归约计算改为 float64，网络前向仍是 float32，
用于区分网络输出误差与密度运算误差。
每组采样的完整输入与高斯参数保存在 `capture_*.npz`，方便后续检查，无需再跑仿真。

如果默认精度复现 clipping 而 IEEE 明显消失，优先检查精度路径；
若只有 grad-enabled 前向异常，检查训练与采集的前向路径差异；
若只有 storage replay 异常，优先检查实际保存及索引路径。
这些结果用于定位问题，不自动更改训练设置。

无 GPU 时必须显式加 `--cpu-diagnostic`，结果会明确标记 CPU，不能当作 GPU 核验。
诊断失败会保留已完成部分与错误信息。输出目录必须是新的。
