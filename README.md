# 新模型：曲柄相位踩踏参考＋双臂残差 BC（有支撑）

2026-12-10 冻结的研究候选，物理基准为 `562d1df`，分支名为 `experiment/new-model-phase-reference-arm-bc`。本分支采用修订后的滚阻与传动，腿部使用实际曲柄相位参考，双臂使用协同姿态表＋BC 姿态残差；当前评估保留完整临时抗侧倾支撑。旧模型的腿部 BC／SAC＋双臂 BC 演示单独发布在 `experiment/old-model-leg-bc-sac-arm-bc` 分支。

| 成果 | 入口 |
| --- | --- |
| 双臂 BC／IK 的 30 秒并排视频 | [arm_bc_vs_ik_30s.mp4](demos/supported_road/media/arm_bc_vs_ik_30s.mp4) |
| 相位踩踏／保持腿部原位对照视频 | [phase_vs_coasting_30s.mp4](demos/supported_road/media/phase_vs_coasting_30s.mp4) |
| 当前双臂网络、归一化和关节顺序 | [policies/arm_bc/](demos/supported_road/policies/arm_bc/) |
| 腿部相位参数、双臂协同姿态表 | [policies/](demos/supported_road/policies/) |
| 评估摘要、原始结果和独立复算 | [reports/supported_road_20261210/](reports/supported_road_20261210/) |
| 最终 BC 拟合数据及优化器状态 | [training/](demos/supported_road/training/) |
| 发布文件校验及条件说明 | [manifest.json](demos/supported_road/manifest.json) |

## 当前结果与适用条件

双臂 BC 在 1.25 m/s 初速、完整临时抗侧倾支撑下，30 秒严格接触／踩踏验收通过 3/3。平均曲柄净转 11.20 圈、结束绝对航向偏差 0.68°、绝对横向偏移 0.36 m，末尾 5 秒速度约 1.22 m/s。2 m/s 目标速度未达到。换成 1.0 m/s 初速后，三次时长为 27.10／30／30 秒，严格接触验收 0/3；同批 IK 参考通过 3/3。

发布入口另做同一 1.25 m/s 条件的复测，BC 三次均跑满 30 秒，严格通过 2/3；同批 IK 为 3/3。第三次 BC 握把对向接触不足。原批次 3/3 与复测 2/3 分别报告，表明当前候选还有重复性限制。权重、控制与验收门槛保持原样，发布复测结果见报告目录的 `release_evaluation30/`。

腿部相位参考单独搭配原上半身目标时，有初速的 60 秒测试通过 3/3，初速 1.25 m/s，平均曲柄净转 30.71 圈、末段速度约 1.78 m/s，行驶路径明显弯曲。该基线与当前双臂 BC 组合分别统计。控制上身姿态后，踩踏动力也发生变化，当前组合的速度和做功较低。

自由车架、地面、滚阻和传动保留，物理／控制步长为 0.002／0.02 秒。曲柄电机设为 0，轮子和车把没有直接驱动电机；机器人关节位置伺服正常输出力矩。车与骑手仅在初始化获得一次前移速度。完整抗侧倾支撑力矩上限 120 Nm，只有侧倾支撑，没有附加推进力。腰部保持初始目标，手指保持预设闭合。

当前双臂策略使用仿真中的身体相对位姿。零速起步、初速泛化、撤撑平衡和实机传感接口均未通过。完整支撑下的低侧倾数值包含支撑作用，不能据此宣称学会自主平衡。半支撑的参考控制五组共通过 1/15，BC 尚未测试半支撑。

## 方法和训练过程

先在新版物理中用 MPC 生成满足接触约束的仿真示范，再训练腿部 BC。针对双腿的周期关系，从完整周期辨识两个主要协同分量，并学习残差；后续 BC 补采、SAC 微调和增量控制诊断均保留为研究过程。零速持续踩踏未达到原任务目标。

允许有初速后，采用从 MPC 示范拟合的实际曲柄相位参考：每步读取当前曲柄角，用 `[1, cosφ, sinφ, cos2φ, sin2φ]` 和 60 个系数生成 12 个腿目标。当前有效腿部控制没有在线 MPC，也没有叠加神经网络／SAC 修正。`controller.json` 中保留原训练数据路径作为来源说明，运行无需读取该路径。

双臂先标定一个 25 点转向协同姿态表，再用当前身体姿态 IK 修正握把目标。用合格 IK 仿真轨迹的 4500 帧训练、相关参考回合的 1500 帧验证。两层各 128 单元的 Tanh 网络使用 63 维实际状态，输出姿态残差并叠加协同姿态表，生成 14 个关节目标。输入包含双臂角度／速度、上一步目标、车把及期望转向、骑手相对车架位姿、腰部状态和曲柄相位／转速。外层航向反馈仍使用既定公式。

初版 BC 拟合误差很低，闭环仅运行 4～7 秒；再从网络自己到达的状态离线查询 IK，补采 718 帧、3966 帧。参考控制未参与这些 BC 源轨迹的实际控制。三版训练更新数为 6000／8000／10000，归一化、残差范围及数据配比随版本调整，分别从固定种子重新训练。闭环时长依次为 4.14／4.40／6.58 秒、21.02／29.80／28.56 秒、30／30／30 秒。最终相关验证目标平均误差为 0.944 mrad，约 0.054°；该误差与严格闭环验收分别报告。数据、训练预算等同步改变，未做等预算的单因素因果比较。

## 检查与运行

使用 Python 3.12 及现有依赖环境，版本见 [dependency_versions.json](demos/supported_road/dependency_versions.json)。此发布分支不附带 Python 环境。依赖声明为根目录 `pyproject.toml` 和 `uv.lock`。以下命令从仓库根目录执行；把 `python` 换成你自己的解释器路径。

```bash
# CPU：校验文件、重载权重、复算拟合误差并核对物理模型与关节顺序
python -B -I demos/supported_road/run.py check

# CUDA：BC 与 IK 每组各重复 3 次，实时读取各自当前状态
python -B -I demos/supported_road/run.py evaluate --seconds 30 --speed 1.25 --repeats 3 --output tmp/road_bc_repeat30

# CUDA／EGL：将上述记录渲染成并排视频；不重新积分
python -B -I demos/supported_road/run.py render --evaluation tmp/road_bc_repeat30 --output tmp/road_bc_repeat30_video

# 复测初速变化；与上面的输出分别保留
python -B -I demos/supported_road/run.py evaluate --seconds 30 --speed 1.0 --repeats 3 --output tmp/road_bc_speed1
```

现有视频可直接播放。此入口提供无窗口闭环评估和轨迹渲染，尚未包装新模型的实时交互窗口。输出目录已存在时会拒绝覆盖。

运行按配置从本分支祖先提交 `562d1df` 在本地导出固定源码，首次创建 `tmp/upstream_review_562d1df/source/` 和参考资产；该导出无需联网。保留 Git 历史的正常 `git clone` 可使用此功能。GitHub 的源码 ZIP 不包含祖先 Git 对象，需改用 `git clone` 后再运行。

## 代码、数据与复核范围

日常入口为 `demos/supported_road/run.py`；控制、训练、补采和渲染代码分别为 `scripts/evaluate_road_grip_tracking.py`、`train_road_arm_pose_bc.py`、`collect_road_arm_pose_corrections.py` 和 `render_road_arm_bc.py`。`scripts/` 另保留这几个入口所需的历史模块依赖。完整物理源码和资产来自本分支上游基准，原训练代码保留原动作语义。

本轮原工作区完成 47 项相关测试、60 条轨迹控制复算、33817 个活动 IK 步重算、97 条补采标签抽查。发布入口的额外 CPU／CUDA 冒烟结果单独记录，不增加原 30 秒成功次数。发布包包含最终拟合数据和训练状态；完整三版训练、补采源轨迹、所有失败记录与经验池保留在作者本地 `output/phase2/new_model/`，不全部纳入 Git。历史摘要中的绝对路径和哈希用于来源追溯，分享后的运行入口直接使用包内权重、模型资产和配置。

下一步先提高不同初速／身体姿态下的握把接触可靠性，并排查踏频降低，再训练减支撑的双臂平衡控制。
