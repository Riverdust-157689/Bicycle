# 旧模型腿部 BC／SAC 与双臂 BC：分享与分支发布

本文件随旧模型发布版本冻结；日常训练进度在主工作区的主过程记录维护。

## 发到群里的文字

我把旧模型上的分层骑行方法整理好了：先用脚本规划数据训练基础踩踏 BC，再用 SAC 学习腿部修正与节奏；双臂通过动作协同辨识找到有效转向方向，用反馈控制生成仿真标签训练平衡 BC，最后组合评估。

默认演示采用基础踩踏 BC＋190 维腿部 BC 蒸馏策略＋双臂平衡 BC。在旧物理模型、平地、2 m/s 初速和小幅初始侧倾下，自由车架、零侧撑、零曲柄助力，8 个初态均运行满 30 秒。视频包含正常行进及阻力后的失败对照，配套权重、观测和关节顺序、模型资产、冻结代码及评估数据。

适用范围也写清了：旧模型有效滚阻偏弱，初态跳过零速加速，严格脚接触没有通过；SAC 微调试验版在阻力测试中有 2/8 回合侧倾终止。训练标签全部来自仿真，当前没有实机验证。新版物理下的零速踩踏在独立实验中继续推进。

## 应发送哪些文件

- 只看表现：`demos/zero_support_riding/media/normal_comparison.mp4` 与 `brake_failure_comparison.mp4`。
- 验证策略：完整 `demos/zero_support_riding/` 目录或由它打包的 ZIP。发送时保留整个目录结构。
- 阅读方法：[README.md](README.md) 和 [训练过程说明](docs/阶段2-算法实现g1骑车/骑行成果梳理与Demo使用说明.md)。

单个 `.pt` 需要配套观测计算、归一化、动作映射和模型资产；完整 Demo 已包含这些内容。接收方使用已有 Linux／WSL Python 环境，依赖版本见包内 `dependency_versions.json`。

## 接收方怎样运行

在解压出的 `zero_support_riding/` 目录运行：

```bash
# CPU 播放记录轨迹
python -B -I run.py --mode trajectory --duration 30
# CUDA 实时闭环：网络每一步读取自身当前状态
python -B -I run.py --mode policy --duration 30
# 查看腿部 SAC 微调试验版
python -B -I run.py --mode policy --controller leg_sac --duration 30
```

只看视频无需运行仿真。图形窗口需要可用显示环境；加 `--headless --report 新文件.json` 可以无窗口运行。实时闭环使用固定的已有权重，不进行训练。

## 本地分支与推送准备

当前代码分支为 `experiment/old-model-leg-bc-sac-arm-bc`，旧物理基准为 `9c9140f`。在主工作区中，发布目录是 `releases/old_model/`；它是独立 Git 工作树。新模型的曲柄相位参考＋双臂残差 BC 候选单独发布在 `experiment/new-model-phase-reference-arm-bc` 分支。

本轮只整理和本地提交，远端推送留待本人执行。先在发布目录确认：

```bash
git status --short
git branch --show-current
git remote -v
git log -2 --oneline
```

当前 `origin` 指向 Riverdust-157689/Bicycle。拥有该仓库写权限并完成本人账号认证后，可执行：

```bash
git push -u origin experiment/old-model-leg-bc-sac-arm-bc
```

使用自己的 Fork 时，将本人仓库配置为另一个远端，再推送同名分支。认证在本人终端完成；账户令牌不写入仓库或分享包。
