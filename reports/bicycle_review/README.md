# Bicycle实验回顾

打开项目中的 `reports/bicycle_experiments.html`。这是单文件HTML，CSS、交互脚本、8张图和8段MP4均内嵌，移出项目后仍可离线阅读、播放。约17MB。没有CDN或在线字体依赖。

报告含13个实验主题、47项核心尝试；正文按问题和研究分支组织，末尾索引66份文档与324个实验/诊断根目录。指标比较保留台架/道路/支撑、初速、单次/重复、训练/评估及不同验收协议的边界。包含整理期间刚完成的0.75秒宽限v3结果及视频。

- `content.json`：正文、判断与来源路径。
- `build.py`：生成单文件报告，部分图表直接读取本地结果或保存轨迹。
- `manifest.json`：生成时间、媒体SHA256、原始来源、对照数值。
- `validation.json`：本地链接、锚点、图像解码、内嵌媒体校验、视频ffprobe和JS语法检查结果。
- `*.png`：从已有数据生成的独立对照图，方便另行使用。

重建（不启动GPU仿真或训练）：

```bash
.venv/bin/python reports/bicycle_review/build.py
.venv/bin/python reports/bicycle_review/validate.py
```

证据链接为相对项目路径，离开项目后需要原项目才能打开。正文和内嵌媒体不依赖这些链接。所有结论为生成时的静态快照，不会随训练目录自动更新。

已检查505处链接及24份内嵌图像/视频/封面资源，8段视频均可解析，JS语法通过。当前环境的Firefox snap/运行库不可启动，未完成真实浏览器的视觉与交互验收；这项限制也记录在validation.json中。
