# 旧模型发布验收（2026-12-01）

本目录记录发布入口的复核。正式任务结论以 Demo 的 `recordings/acceptance.json` 为准，其中整体任务验收未通过。

- [validation.json](validation.json)：本轮摘要、物理基准和策略／视频哈希。
- [cpu_validation.json](cpu_validation.json)：174 个文件的 manifest 检查，四组正常／阻力 CPU 轨迹回放通过。该检查播放已有姿态。
- [gpu_live_30s.json](gpu_live_30s.json)：默认策略、normal／sample 0、30 秒 GPU 实时闭环，1501 帧，未提前终止。入口仅输出时长与终止，不输出完整动力或警告计数。
- [interface_validation.json](interface_validation.json)：缺省相位参考与显式参考一致、策略重载、190 维特征与 12 关节顺序、22 个主说明链接及 37 个成果文件原始哈希。
- [staging_validation.json](staging_validation.json)：发布文件清单边界、最大文件大小及 Git 追踪覆盖核对。

在已有依赖的环境中，从仓库根目录复核：

```bash
python -B -I scripts/validate_riding_archive.py --report tmp/my_release_validation.json
python -B -I demos/zero_support_riding/run.py --mode policy --duration 30 --headless --report tmp/my_live_validation.json
python -m pytest -q tests/test_leg_student.py tests/test_observable_pedaling.py tests/test_pedaling_checkpoint.py tests/test_pedaling_task.py tests/test_steering_policy.py tests/test_upper_balance.py tests/test_upper_identification.py tests/test_upper_imu_filter.py tests/test_sensor_robustness.py tests/test_contact_review.py tests/test_energy_audit.py tests/test_riding_progress.py
```

测试需从本分支的 `src/` 导入开发包。当前已有虚拟环境以可编辑方式导入主工作树，因此本轮执行 pytest 时显式将本分支 `src/` 放到 `sys.path` 首位；54 项全部通过，4.06 秒。演示入口自身使用冻结运行代码，与安装的开发包分开。报告输出路径需使用新名字。

PyTorch JIT 弃用提示和 MuJoCo Warp MULTICCD 部分碰撞对仅支持单接触点的提示均单独记录；本轮入口没有导出求解器警告计数，未据此声称数值警告为零。本次单回合入口验收不代替原 32 回合的性能统计。
