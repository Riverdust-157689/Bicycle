# 旧模型骑行 Demo（实验：2026-11-26；整理：2026-12-03）

默认策略是 190 维腿部BC 蒸馏策略＋冻结双臂 BC／EMA20；leg_sac 是动力增强试验版。
旧滚阻与传动物理设置、平地、初速 2 m/s、小侧倾扰动、零侧撑、零曲柄电机。正常组均 8/8 跑满 30 秒；阻力组BC 蒸馏策略 8/8、试验版 6/8。严格双脚接触尚未通过。

## 查看视频

media/normal_comparison.mp4 是同初态正常行进对照。media/brake_failure_comparison.mp4 保留停踏后侧倾的失败回合；终止后冻结最后一帧，并明确标注。
地板网格固定在世界坐标，间隔 1 m；视频为 1 倍速，画面标注速度、侧倾、曲柄圈数和机械做功。

## 用现有 Linux / WSL Python 运行

```bash
python -B -I run.py --mode trajectory --duration 30
python -B -I run.py --mode policy --duration 30
python -B -I run.py --controller leg_sac --mode policy --duration 30
python -B -I run.py --controller leg_sac --challenge brake --sample 1 --mode trajectory
```

trajectory 播放已记录姿态，CPU 即可；policy 读取实时状态运行冻结策略，需要可见 CUDA。
初态可选 sample 0..7，空格暂停，--speed 调节播放速度；--loop 只用于轨迹窗口。
--headless 不开窗口，--report 新路径保存运行结果。默认 policy 模式。
图形窗口需要现有可用显示环境，依赖版本见 dependency_versions.json。本包没有 Python 解释器或第三方依赖。

## 文件

policies/leg_student 和 policies/leg_observable_sac 是本轮两个 190 维策略，均保存权重及归一化、特征和关节顺序。
policies/leg_bc 是基础踩踏 BC；upper_bc 是双臂网络；原 leg_sac 是环境构建所需的历史 SAC 参考策略依赖，190 维策略接管腿部控制。
腰部、手指保持原目标，双臂学习一个协同强度。当前没有全身各关节自由学习，也没有实机验证。
recordings/ 保存全部 32 回合的紧凑轨迹、统计和验收；runtime/ 是冻结代码；assets/ 是资产及许可证。
模型与轨迹可脱离原仓库 tmp 目录使用。训练状态和完整传感器审计数据保留在原实验归档，本包只提供演示。
