"""Build a portable, offline HTML experiment review from local evidence."""

import base64
import datetime as dt
import hashlib
import html
import json
import mimetypes
import os
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "reports/bicycle_experiments.html"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bicycle_report_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CONTENT = json.loads((HERE / "content.json").read_text())
STAMP = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")
EMBEDDED = {}
REFERENCES = {}


def read(path):
    return json.loads((ROOT / path).read_text())


def esc(text):
    return html.escape(str(text), quote=True)


def link(path, label=None):
    source = ROOT / path
    if not source.exists():
        raise FileNotFoundError(path)
    if path not in REFERENCES:
        REFERENCES[path] = {
            "path": path,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None,
        }
    return f'<a href="../{quote(path, safe="/")}" target="_blank" rel="noopener">{esc(label or source.name)}</a>'


def data_uri(path):
    p = ROOT / path
    data = p.read_bytes()
    EMBEDDED[path] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    mime = mimetypes.guess_type(p)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def table(headings, rows, caption=""):
    return (
        '<div class="table-wrap"><table>'
        + (f'<caption>{esc(caption)}</caption>' if caption else "")
        + "<thead><tr>" + "".join(f"<th>{esc(x)}</th>" for x in headings) + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def figure(name, draw):
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    draw(fig, ax)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.15)
    path = HERE / f"{name}.png"
    fig.savefig(path, dpi=155, facecolor="#fbfaf7")
    plt.close(fig)
    return str(path.relative_to(ROOT))


plt.rcParams.update({"font.size": 11, "axes.facecolor": "#fbfaf7", "figure.facecolor": "#fbfaf7"})
teal, orange, slate = "#17685c", "#c66b35", "#77868d"


def horizon_plot(fig, ax):
    values = [0, 0, 0, 4, 6, 3]
    bars = ax.bar(["1", "2", "4", "8", "16", "32"], values, color=[slate] * 3 + [teal, teal, orange])
    ax.bar_label(bars, labels=[f"{v}/9" for v in values], padding=4)
    ax.set(ylim=(0, 9), xlabel="Executed prefix (steps); prediction fixed at 64", ylabel="Full 20 s / 8 turns / contact & speed passes")
    ax.set_title("Same IL weights, different execution horizons", loc="left", fontweight="bold")


def noise_plot(fig, ax):
    names = ["DDIM", "Uniform 0.04", "Uniform 0.001", "Grouped"]
    x = np.arange(4)
    b1 = ax.bar(x - 0.18, [9, 0, 9, 5], 0.36, label="Safe first 2 turns", color=teal)
    b2 = ax.bar(x + 0.18, [7, 0, 5, 0], 0.36, label="Full 20 s task", color=orange)
    ax.bar_label(b1, padding=3)
    ax.bar_label(b2, padding=3)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 11), ylabel="Passes / 9 repeated trials")
    ax.set_title("Frozen IL: noise changes rollout compatibility", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=9)


HORIZON_CHART = figure("execution_horizon", horizon_plot)
NOISE_CHART = figure("exploration_noise", noise_plot)

JOINT_NAMES = ["d_unassisted_joint_mpc_1mps_v1", "d_unassisted_joint_mpc_body_v2", "d_unassisted_joint_mpc_recovery075_v3"]
JOINT = [read(f"output/phase2/{name}/results.json") for name in JOINT_NAMES]
POSTURES = [read(f"output/phase2/{name}/review/posture/posture.json") for name in JOINT_NAMES]


def posture_plot(fig, ax):
    colors = [slate, teal, orange]
    for name, label, color in zip(JOINT_NAMES, ["v1 / no body target", "v2 / immediate + terminal", "v3 / 0.75 s grace"], colors):
        z = np.load(ROOT / f"output/phase2/{name}/trajectory.npz")
        if "pelvis_torso_lateral_lean_error_rad" in z:
            lean = np.degrees(z["pelvis_torso_lateral_lean_error_rad"][:, 1])
        else:
            # Use the same actual-model kinematic reconstruction as the review.
            from bicycle_sim.cli.analyze_joint_mpc_posture import analyze
            lean = np.degrees(analyze(ROOT / f"output/phase2/{name}")[2][:, 1])
        ax.plot(z["time_s"], lean, label=label, color=color, linewidth=1.8)
    for boundary in (-5, 5):
        ax.axhline(boundary, color="#b8b6b0", linestyle="--", linewidth=0.9)
    ax.set(xlabel="Recorded GPU trajectory time (s)", ylabel="Torso lateral lean error (deg)")
    ax.set_title("Bike-frame posture: recovery versus persistent drift", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")


POSTURE_CHART = figure("body_posture_comparison", posture_plot)


def ppo_plot(fig, ax):
    summary = read("output/phase2/d_zero_start_8m_training_analysis/summary.json")
    first = summary["first_1m"]["metrics"]
    last = summary["last_1m"]["metrics"]
    labels = ["Vehicle speed (m/s)", "Signed crank speed (rad/s)"]
    x = np.arange(2)
    a = [first["forward_speed_mean_mps"], first["crank_speed_mean_rad_s"]]
    b = [last["forward_speed_mean_mps"], last["crank_speed_mean_rad_s"]]
    ax.bar(x - 0.18, a, 0.36, label="First ~1M interactions", color=slate)
    ax.bar(x + 0.18, b, 0.36, label="Last ~1M interactions", color=teal)
    ax.axhline(0, color="#a3aea2", linewidth=0.8)
    ax.set(xticks=x, xticklabels=labels, ylim=(-0.25, 0.12))
    ax.set_title("Supported PPO: survival improved, pedaling did not", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)


PPO_CHART = figure("ppo_motion_only", ppo_plot)

MEDIA = {
    "geometry": ("image", "output/phase1/rounded_tire_adoption/three_views/rider_three_views.png", "早期几何与骑姿检查", "几何可达性与净空检查；不是动态承重或骑行成功证据。"),
    "c_failure": ("video", "output/phase2/b_whole_body_rolling_speed_16m_env111_render/replay.mp4", "C：最长回合仍不是主动踩踏", "GPU记录回放，约18.72秒；2倍慢放。双脚脱踏后，车辆仍可滑行较长时间。"),
    "coasting": ("image", "output/phase2/c_coasting_gap_audit_gpu/coasting_gap.png", "滚阻结构对照", "相同名义参数，不同接触载荷结构产生不同减速；GPU实测。"),
    "ppo_curve": ("image", PPO_CHART, "有支撑PPO：存活不等于踩踏", "根据训练日志摘要比较最初与最后约1M交互的前向速度和曲柄转速。此图不使用已停用的足底做功指标。"),
    "teacher": ("video", "output/phase2/d_pedaling_cem_v3r1_h64_seed42_render/replay.mp4", "固定车架的首批规划教师", "GPU台架5秒记录，净约1.764圈；正常速度。固定车架，不是自由骑行。"),
    "mlp_fail": ("video", "output/phase2/d_pedaling_il_absolute_20s_100k_seed42_gpu_best_render_slow4/replay.mp4", "MLP IL：离线拟合与闭环的差距", "100k训练运行的best检查点，GPU保存轨迹，4倍慢放。它不是100k final权重。"),
    "wm_curve": ("image", "runs/stage3_tracker_wm_h32_n25_seed42/analysis/tracking_comparison.png", "WM跟踪：均分与覆盖率要一起看", "来自已保存真实评估与离线模型诊断；低WM误差没有转化为完整参考跟踪。"),
    "road_il": ("video", "output/phase2/d_road_A_repeatability_review/final_seed200048/replay.mp4", "相同IL权重的一条较好回放", "GPU记录。这里的final与best参数相同，表现差异不能当作额外训练收益；原重复试验仅6/15通过前两圈。"),
    "horizon_chart": ("image", HORIZON_CHART, "执行步长影响很大，但并非越长越好", "前五组同一轮消融；32步为后续补测。每组是三个固定采样流各重复三次。各组均完整平衡支撑、零速、0°。"),
    "noise_chart": ("image", NOISE_CHART, "同权重零更新噪声对照", "本图仅使用同一轮分组噪声对照，未混入其他轮次。分组优于原0.04噪声，但未优于全身0.001小噪声。"),
    "rl_trend": ("image", "output/phase2/d_road_A_unassisted_failure_review/full_training_trend.png", "零辅助DPPO：完整200轮审查", "覆盖21次评测、126条首回合；不是仅观察早期失败。没有评估组通过。"),
    "lookup": ("video", "output/phase2/d_lookup_balance_il_gpu_1mps_v1_render/lookup_seed42/replay.mp4", "查表转向 + IL，1m/s初速", "GPU失败回放。一次性赋速，无后续维速推力；静态手臂表不能补偿真实躯干变化。播放倍率见画面。"),
    "joint_v1": ("video", "output/phase2/d_unassisted_joint_mpc_1mps_v1_render_realtime/replay.mp4", "零辅助联合MPC v1", "正常速度，1m/s初速，8秒；有持续踩踏，但后期身体漂移。"),
    "joint_v2": ("video", "output/phase2/d_unassisted_joint_mpc_body_v2_render_realtime/replay.mp4", "零辅助联合MPC v2：强回正", "正常速度，同为8秒；身体姿态改善，净圈数下降约15%。"),
    "joint_v3": ("video", "output/phase2/d_unassisted_joint_mpc_recovery075_v3_render_realtime/replay.mp4", "零辅助联合MPC v3：0.75秒宽限", "正常速度；首轮未达到预期取舍，仍出现持续身体偏斜。当前8秒验收不含身体回正门槛。"),
    "posture_chart": ("image", POSTURE_CHART, "v1 / v2 / v3：身体回正对照", "全部由保存的GPU姿态测量，参考为初态身体相对车架姿态。虚线±5°是v3免罚带，不是所有版本的硬安全界限。每版仅一条轨迹。")
}


def media_block(key):
    kind, path, title, caption = MEDIA[key]
    src = data_uri(path)
    if kind == "video":
        candidate = Path(path).with_name("preview.png")
        poster = f' poster="{data_uri(str(candidate))}"' if (ROOT / candidate).exists() else ""
        body = f'<video controls playsinline preload="none"{poster} aria-label="{esc(title)}"><source src="{src}" type="video/mp4">浏览器不支持视频播放。</video>'
    else:
        body = f'<button class="image-button" type="button" aria-label="放大：{esc(title)}"><img loading="lazy" src="{src}" alt="{esc(title)}"></button>'
    return f'<figure class="media"><h4>{esc(title)}</h4>{body}<figcaption>{esc(caption)}<span class="asset-path">{esc(path)}</span></figcaption></figure>'


def card_block(card, number):
    refs = " · ".join(link(p) for p in card["refs"])
    return f'''<article class="attempt"><div class="card-top"><span class="number">{number:02d}</span><span class="badge">{esc(card['status'])}</span></div>
    <h3>{esc(card['title'])}</h3><p class="goal">{esc(card['goal'])}</p><div class="result"><b>结果</b><p>{esc(card['result'])}</p></div>
    <details><summary>方案、判断与证据</summary><div class="detail-body"><p><b>做了什么</b> {esc(card['change'])}</p><p><b>得到什么判断</b> {esc(card['lesson'])}</p><p class="sources">{refs}</p></div></details></article>'''


EXTRA = {}
EXTRA["foundation"] = table(["实验/分支", "控制权限与目标", "需要区分的辅助"], [
    ["A · 纯车", "2维：曲柄与转向；目标速度/方向", "执行器直接驱动，尚无人形主动踩踏"],
    ["B · 上半身", "14/20维：双臂、后加抓握；腿参考驱动", "历史版本可能有座位/手部连接、曲柄驱动"],
    ["C · 全身", "35维统一actor，追求主动踩踏与平衡", "残差/直接动作、辅助与滚阻是内部工况变化"],
    ["D · 起步与踩踏", "从零速学起步，再撤支撑；后有1m/s移动起步对照", "固定台架 / 有支撑道路 / 零辅助道路必须分别报告"],
    ["阶段3 · Tracker + WM", "未来参考输入、全身单步actor、人车动力学", "首轮参考来自固定台架，非自由道路"],
])
EXTRA["execution"] = table(["执行步数", "时长/重预测频率", "安全前两圈", "完整20s/8圈/接触/速度", "净圈中位数"], [
    [1,"0.02s / 50Hz","0/9","0/9","0.019"], [2,"0.04s / 25Hz","0/9","0/9","0.235"],
    [4,"0.08s / 12.5Hz","6/9","0/9","2.128"], [8,"0.16s / 6.25Hz","8/9","4/9","8.746"],
    [16,"0.32s / 3.125Hz","9/9","6/9","9.082"], [32,"0.64s / 1.5625Hz","6/9","3/9","3.092"],
], "固定IL权重、预测始终64步。32步为独立补测，不能据此宣称统计显著性。")
joint_rows = []
for label, result, posture in zip(["v1 无身体项", "v2 强即时/末端回正", "v3 0.75秒宽限"], JOINT, POSTURES):
    joint_rows.append([
        label, f"{result['net_crank_turns']:.3f}",
        f"{posture['max_abs_lateral_lean_error_deg'][1]:.2f}°",
        f"{posture['tail_2s_rms_lateral_lean_error_deg'][1]:.2f}°",
        f"{posture['final_lateral_lean_error_deg'][1]:+.2f}°",
        f"{result['road']['mean_forward_speed_mps']:.3f}",
        f"{result['road']['final_forward_speed_mps']:.3f}",
    ])
EXTRA["joint"] = table(["配方", "净圈数", "躯干侧倾峰值", "末2s RMS", "末态偏差", "均速m/s", "末速m/s"], joint_rows,
    "相同名义起点：1m/s、0°、零辅助、8秒。GPU非确定且每版仅1条；不是长期或多种子结论。")

sections = []
number = 0
for section in CONTENT["sections"]:
    cards = []
    for card in section["cards"]:
        number += 1
        cards.append(card_block(card, number))
    media = "".join(media_block(key) for key in section.get("media", []))
    sections.append(f'''<section id="{section['id']}" class="experiment-section" data-category="{esc(section['category'])}">
      <div class="section-label">{esc(section['category'])}</div><h2>{esc(section['title'])}</h2><p class="intro">{esc(section['intro'])}</p>
      {EXTRA.get(section['id'], '')}<div class="card-grid">{''.join(cards)}</div><div class="media-grid">{media}</div></section>''')


def inventory():
    rows = []
    for base in ["output/phase1", "output/phase2", "output/phase3", "runs"]:
        directory = ROOT / base
        if not directory.exists():
            continue
        for run in sorted(p for p in directory.iterdir() if p.is_dir()):
            preferred = next((run / name for name in ["results.json", "completion.json", "summary.json", "comparison.md", "comparison.json", "manifest.json", "loop.json", "run.json"] if (run / name).is_file()), run)
            status = "资料/诊断；以原记录为准"
            if preferred.suffix == ".json":
                try:
                    value = json.loads(preferred.read_text())
                    if isinstance(value, dict):
                        if "qualified_demonstration" in value:
                            status = "该协议下合格" if value["qualified_demonstration"] else "该协议下未合格"
                        elif value.get("smoke_only"):
                            status = "接口联调"
                        elif value.get("finished") is True:
                            status = "运行完成，不等于任务成功"
                        elif value.get("status"):
                            status = str(value["status"])
                except (ValueError, OSError):
                    status = "文件需人工复核"
            rel = str(preferred.relative_to(ROOT))
            rows.append(f'<tr data-searchable><td>{esc(base)}</td><td>{link(rel, run.name)}</td><td>{esc(status)}</td></tr>')
    return rows


inventory_rows = inventory()
docs = []
for path in sorted((ROOT / "docs").rglob("*.md")):
    rel = str(path.relative_to(ROOT))
    title = next((line.lstrip("# ") for line in path.read_text().splitlines() if line.startswith("# ")), path.stem)
    docs.append(f'<li data-searchable>{link(rel, title)}<small>{esc(rel)}</small></li>')

categories = list(dict.fromkeys(s["category"] for s in CONTENT["sections"]))
nav = "".join(f'<a href="#{s["id"]}">{esc(s["title"])}</a>' for s in CONTENT["sections"])
filters = '<button class="chip active" data-filter="all" aria-pressed="true">全部</button>' + "".join(f'<button class="chip" data-filter="{esc(c)}" aria-pressed="false">{esc(c)}</button>' for c in categories)

joint_evidence = json.dumps({
    "versions": ["v1", "v2", "v3"],
    "turns": [r["net_crank_turns"] for r in JOINT],
    "lean_peak": [p["max_abs_lateral_lean_error_deg"][1] for p in POSTURES],
    "tail_rms": [p["tail_2s_rms_lateral_lean_error_deg"][1] for p in POSTURES],
    "mean_speed": [r["road"]["mean_forward_speed_mps"] for r in JOINT],
}, ensure_ascii=False)

CSS = '''
:root{--paper:#f4f1e9;--card:#fffefa;--ink:#203735;--muted:#64716b;--line:#dcded3;--green:#17685c;--orange:#b95e2c;--dark:#163a34}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:24px}body{margin:0;background:var(--paper);color:var(--ink);font-family:Inter,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-size:15px;line-height:1.8}a{color:var(--green);text-underline-offset:3px}button,input,select{font:inherit}button{cursor:pointer}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid var(--orange);outline-offset:4px}[hidden]{display:none!important}.layout{display:grid;grid-template-columns:250px minmax(0,1fr)}aside{position:sticky;top:0;height:100vh;overflow:auto;background:var(--dark);color:#f6f2de;padding:30px 23px}.brand{font-size:13px;font-weight:800;letter-spacing:3px}.side-title{font-size:23px;line-height:1.4;margin:15px 0 8px}.side-note{font-size:12px;color:#bdcfc5;margin:0 0 25px}nav a{display:block;text-decoration:none;color:#d2ded4;font-size:12px;padding:9px 8px;border-left:2px solid transparent;line-height:1.5}nav a:hover,nav a.current{border-left-color:#e9c47e;color:white;background:#ffffff0b}.aside-bottom{font-size:11px;color:#aec4b8;margin-top:24px}.aside-bottom a{color:#e6ce9d}.progress{height:3px;background:#e6ce9d;position:fixed;top:0;left:0;width:0;z-index:10}main{min-width:0;max-width:1320px;padding:54px 52px 80px}.kicker{text-transform:uppercase;letter-spacing:3px;font-size:11px;color:var(--green);font-weight:800}.hero h1{font-size:clamp(38px,4.3vw,64px);letter-spacing:-2px;line-height:1.17;font-weight:800;margin:20px 0}.hero h1 em{font-style:normal;color:var(--green)}.dek{max-width:790px;color:var(--muted);font-size:17px}.stamp{font-size:12px;color:var(--muted);margin:22px 0}.hero-meta{display:flex;flex-wrap:wrap;gap:8px}.pill{border:1px solid #bdcbc1;border-radius:999px;padding:3px 13px;font-size:12px}.snapshot{background:var(--dark);color:#fff8e7;padding:25px 28px;margin:32px 0 18px;border-radius:13px}.snapshot h2{font-size:23px;margin:0 0 12px}.snapshot p{color:#d4e0d8;margin:6px 0}.snapshot strong{color:#f3d3a0}.snapshot-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:23px}.metric b{display:block;font-size:32px;font-weight:700;line-height:1.2}.metric span{font-size:12px;color:#c5d7cd}.reading{background:#e8ece2;border-left:4px solid var(--green);padding:18px 22px;border-radius:0 9px 9px 0}.reading p{margin:6px 0}.reading b{color:var(--green)}.toolbar{margin:30px 0 15px;display:flex;flex-direction:column;gap:12px}.search-row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}input[type=search]{flex:1;min-width:200px;border:1px solid #b9c6bd;background:var(--card);border-radius:8px;padding:11px 14px;color:var(--ink)}.tools{display:flex;gap:8px;flex-wrap:wrap}.tools button,.chip{border:1px solid #c7cec1;border-radius:7px;background:var(--card);color:var(--ink);padding:7px 12px;font-size:12px}.chips{display:flex;gap:7px;flex-wrap:wrap}.chip.active{background:var(--green);color:white;border-color:var(--green)}#search-count{font-size:12px;color:var(--muted)}.roadmap{display:flex;flex-wrap:wrap;gap:8px;margin:25px 0 0}.roadmap span{padding:6px 12px;border:1px solid var(--line);font-size:12px;background:#fffefa;border-radius:5px}.roadmap i{font-style:normal;color:var(--orange);align-self:center}.experiment-section{border-top:1px solid #bfc9bc;padding-top:35px;margin-top:48px;scroll-margin-top:25px}.section-label{font-size:11px;font-weight:800;color:var(--orange);letter-spacing:2px}h2{font-size:28px;letter-spacing:-.5px;line-height:1.4;margin:8px 0 15px}.intro{color:var(--muted);font-size:15px;max-width:950px}.card-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:25px 0}.attempt{min-width:0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:22px;overflow-wrap:anywhere}.card-top{display:flex;align-items:center;justify-content:space-between;gap:10px}.number{font-size:13px;font-weight:800;color:#85958b}.badge{font-size:11px;color:var(--green);background:#e9efe6;border:1px solid #d4dfd0;border-radius:4px;padding:2px 8px;text-align:right}.attempt h3{font-size:19px;line-height:1.5;margin:12px 0}.goal{font-size:13px;color:var(--muted);margin:0 0 15px}.result{border-top:1px solid #e5e8dc;padding-top:12px}.result>b{font-size:11px;color:var(--orange);letter-spacing:2px}.result p{font-size:14px;margin:5px 0 14px}.attempt details{border-top:1px dashed #d5ddce;padding-top:9px}.attempt summary{color:var(--green);font-size:12px;cursor:pointer}.detail-body{font-size:13px;color:#4e6157}.detail-body p{margin:12px 0}.sources{font-size:11px}.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:9px;background:var(--card);margin:22px 0}table{width:100%;border-collapse:collapse;font-size:12px;text-align:left}th{background:#e9eee3;color:#33544b;white-space:nowrap}td,th{padding:11px 14px;border-bottom:1px solid #e4e7dc;vertical-align:top}tbody tr:last-child td{border-bottom:0}tbody tr:hover{background:#f0f3e9}caption{text-align:left;color:var(--muted);padding:12px 14px;font-size:12px}.media-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.media{margin:4px 0 18px;border:1px solid var(--line);border-radius:10px;background:#fffefa;overflow:hidden;min-width:0}.media h4{font-size:14px;margin:0;padding:14px 17px;border-bottom:1px solid var(--line)}video,.media img{display:block;width:100%;height:auto;background:#edf0e9}.image-button{border:0;background:transparent;padding:0;width:100%;cursor:zoom-in}.media figcaption{font-size:12px;color:var(--muted);padding:13px 17px}.asset-path{display:block;font:10px/1.6 monospace;overflow-wrap:anywhere;margin-top:7px;color:#8c968d}.media:only-child{grid-column:1/-1}.callout{padding:22px 26px;border:1px solid #d9bfa2;border-left:4px solid var(--orange);border-radius:7px;background:#fff5e8;margin:25px 0}.callout h3{margin:0 0 10px;font-size:19px}.callout p{margin:6px 0;font-size:14px}.glossary{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}.glossary div{border-top:1px solid var(--line);padding:14px 0}.glossary dt{font-size:14px;font-weight:700}.glossary dd{font-size:13px;color:var(--muted);margin:5px 0}.archive{margin-top:35px}.archive>summary{font-size:18px;font-weight:700;color:var(--green);cursor:pointer}.doc-list{columns:2;list-style:none;padding:0;column-gap:24px}.doc-list li{break-inside:avoid;font-size:12px;padding:9px 0;border-bottom:1px solid var(--line)}.doc-list small{display:block;font-size:10px;color:var(--muted);overflow-wrap:anywhere}.inventory td:nth-child(2){overflow-wrap:anywhere;font-family:monospace;font-size:11px}.closing{border-top:1px solid var(--line);padding-top:24px;font-size:12px;color:var(--muted);margin-top:45px}.mini-chart{background:var(--card);padding:23px;border:1px solid var(--line);border-radius:10px;margin:25px 0}.mini-chart label{font-size:13px}.mini-chart select{max-width:100%;padding:5px 9px;border:1px solid var(--line);border-radius:5px;background:white}.bar-row{display:grid;grid-template-columns:35px 1fr 90px;gap:12px;align-items:center;margin:11px 0;font-size:12px}.bar-track{height:15px;background:#e8ece2;border-radius:4px}.bar-value{height:100%;background:var(--green);border-radius:4px;min-width:2px}.bar-row:last-child .bar-value{background:var(--orange)}dialog{border:0;border-radius:10px;padding:12px;background:#fffefa;max-width:95vw;max-height:95vh}dialog::backdrop{background:#102c27cc}dialog img{max-width:90vw;max-height:83vh;display:block}dialog button{float:right;margin:0 0 8px;padding:4px 14px}.empty{padding:30px;background:#fffefa;border:1px solid var(--line);border-radius:8px}.backtop{position:fixed;right:22px;bottom:20px;background:var(--dark);color:white;border:0;border-radius:30px;padding:10px 16px;text-decoration:none;font-size:12px}
@media(min-width:1600px){main{padding-left:65px;padding-right:65px}}@media(max-width:1100px){.layout{grid-template-columns:210px minmax(0,1fr)}aside{padding:26px 17px}main{padding:35px 26px}.card-grid,.media-grid{grid-template-columns:1fr}h2{font-size:25px}.snapshot-grid{gap:12px}.metric b{font-size:26px}}@media(max-width:720px){.layout{display:block}aside{position:relative;height:auto;padding:20px}nav{display:none}.side-title{font-size:18px;margin:5px 0}.side-note,.aside-bottom{display:none}.brand{font-size:10px}main{padding:28px 18px}.hero h1{font-size:42px}.dek{font-size:15px}.snapshot{padding:20px}.snapshot-grid{grid-template-columns:1fr}.metric b{display:inline;font-size:25px;margin-right:10px}.glossary{grid-template-columns:1fr}.doc-list{columns:1}.experiment-section{margin-top:35px;padding-top:25px}.backtop{right:12px;bottom:12px}.bar-row{grid-template-columns:30px 1fr 70px}.media h4{font-size:13px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}@media print{body{background:white;font-size:10pt;line-height:1.6}.layout{display:block}aside,.toolbar,.backtop,.progress,.mini-chart,dialog{display:none!important}main{padding:0;max-width:none}.hero h1{font-size:32pt}.hero{page-break-after:always}.snapshot{background:#e8eee7;color:#183e32}.snapshot p,.metric span{color:#183e32}.card-grid{grid-template-columns:1fr 1fr;gap:10px}.attempt{padding:12px;break-inside:avoid}.attempt h3{font-size:13pt}.result p,.detail-body{font-size:9pt}.media-grid{grid-template-columns:1fr 1fr}.media{break-inside:avoid}.media video{max-height:200px}.media img{max-height:240px;object-fit:contain}.asset-path{display:none}h2{break-after:avoid;font-size:20pt}.experiment-section{margin-top:25px;padding-top:20px}.table-wrap{overflow:visible}th,td{font-size:8pt;padding:6px}a{color:#1c5148}.archive{display:none}.closing{margin-top:20px}.callout{background:#f8f4ed}.badge{font-size:8pt}.hero-meta{display:none}}
'''

JS = '''
const search=document.querySelector('#search'), chips=[...document.querySelectorAll('[data-filter]')];
let active='all';
function applyFilter(){const q=search.value.trim().toLocaleLowerCase();let shown=0;document.querySelectorAll('.experiment-section[data-category]').forEach(section=>{let n=0;section.querySelectorAll('.attempt').forEach(card=>{const keep=(active==='all'||section.dataset.category===active)&&(!q||card.textContent.toLocaleLowerCase().includes(q));card.hidden=!keep;if(keep){n++;shown++;}});section.hidden=n===0;section.querySelectorAll('.media-grid,.table-wrap').forEach(el=>el.hidden=Boolean(q));});document.querySelectorAll('[data-searchable]').forEach(el=>el.hidden=Boolean(q)&&!el.textContent.toLocaleLowerCase().includes(q));document.querySelector('#search-count').textContent=`当前显示 ${shown} / ${document.querySelectorAll('.attempt').length} 项关键尝试`;document.querySelector('#empty').hidden=shown>0;}
search.addEventListener('input',applyFilter);chips.forEach(button=>button.addEventListener('click',()=>{active=button.dataset.filter;chips.forEach(b=>{b.classList.toggle('active',b===button);b.setAttribute('aria-pressed',String(b===button));});applyFilter();}));
document.querySelector('#expand').addEventListener('click',()=>document.querySelectorAll('.attempt:not([hidden]) details').forEach(d=>d.open=true));document.querySelector('#collapse').addEventListener('click',()=>document.querySelectorAll('.attempt details').forEach(d=>d.open=false));document.querySelector('#reset').addEventListener('click',()=>{search.value='';chips[0].click();});document.querySelector('#print').addEventListener('click',()=>window.print());
let printState=[];window.addEventListener('beforeprint',()=>{printState=[...document.querySelectorAll('.attempt details')].map(d=>d.open);document.querySelectorAll('.attempt details').forEach(d=>d.open=true);});window.addEventListener('afterprint',()=>{document.querySelectorAll('.attempt details').forEach((d,i)=>d.open=printState[i]);});
const toc=[...document.querySelectorAll('nav a')];const observer=new IntersectionObserver(entries=>{entries.forEach(e=>{if(e.isIntersecting){toc.forEach(a=>a.classList.toggle('current',a.hash==='#'+e.target.id));}});},{rootMargin:'-5% 0px -70% 0px'});document.querySelectorAll('main section[id]').forEach(s=>observer.observe(s));
window.addEventListener('scroll',()=>{const height=document.documentElement.scrollHeight-innerHeight;document.querySelector('.progress').style.width=(height?100*scrollY/height:0)+'%';},{passive:true});
document.querySelectorAll('video').forEach(video=>video.addEventListener('play',()=>document.querySelectorAll('video').forEach(other=>{if(other!==video)other.pause();})));
const zoom=document.querySelector('#zoom');document.querySelectorAll('.image-button').forEach(button=>button.addEventListener('click',()=>{zoom.querySelector('img').src=button.querySelector('img').src;zoom.querySelector('img').alt=button.querySelector('img').alt;zoom.showModal();}));document.querySelector('#close-zoom').addEventListener('click',()=>zoom.close());zoom.addEventListener('click',e=>{if(e.target===zoom)zoom.close();});
const evidence=JSON.parse(document.querySelector('#joint-data').textContent);const units={turns:'圈',lean_peak:'°',tail_rms:'°',mean_speed:'m/s'};function updateBars(){const key=document.querySelector('#joint-metric').value, values=evidence[key], maximum=Math.max(...values)*1.08;document.querySelector('#joint-bars').innerHTML=values.map((v,i)=>`<div class="bar-row"><b>${evidence.versions[i]}</b><div class="bar-track"><div class="bar-value" style="width:${100*v/maximum}%"></div></div><span>${v.toFixed(key==='turns'||key==='mean_speed'?3:2)} ${units[key]}</span></div>`).join('');}document.querySelector('#joint-metric').addEventListener('change',updateBars);updateBars();applyFilter();
'''

page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>{esc(CONTENT['title'])} · Bicycle 实验回顾</title><style>{CSS}</style></head>
<body><div class="progress" aria-hidden="true"></div><div class="layout"><aside><div class="brand">BICYCLE / RESEARCH LOG</div><div class="side-title">从接触踩踏<br>到自主骑行</div><p class="side-note">按问题组织，保留失败与判断边界</p><nav aria-label="报告目录"><a href="#overview">总览与阅读口径</a>{nav}<a href="#lessons">14 · 我们真正知道了什么</a><a href="#archive">15 · 指标与原始记录</a></nav><div class="aside-bottom">{esc(STAMP)}<br>图片、视频均内嵌，可离线查看。<br><a href="#archive">{len(docs)} 份文档 · {len(inventory_rows)} 个目录入口</a></div></aside>
<main><header class="hero" id="overview"><div class="kicker">Experiment review / 2026.11</div><h1>从接触踩踏<br>到<em>自主骑行</em></h1><p class="dek">一份围绕关键问题的实验回顾：哪些方法有效、哪些尝试失败，以及每次调整依据的证据。覆盖物理模型、A/B/C/D、IL与纠正采集、DP/DPPO、Tracker世界模型和最近的零辅助联合规划。</p><p class="stamp">资料快照：{esc(STAMP)} · {len(CONTENT['sections'])} 个实验主题 · {number} 项关键尝试</p><div class="hero-meta"><span class="pill">统一全身35维动作</span><span class="pill">真实接触驱动</span><span class="pill">当前无曲柄电机辅助</span><span class="pill">单文件离线媒体</span></div>
<div class="snapshot"><h2>当前进展：已找到短段零辅助规划轨迹，尚未完成自主骑行</h2><p><strong>已取得：</strong>有侧倾支撑的20秒零速道路示教；可用但脆弱的动作块IL；1m/s初速下的8秒零辅助联合MPC样本。</p><p><strong>尚未解决：</strong>稳健零速起步、无辅助网络平衡、上肢与踩踏的耦合恢复、长时间骑行和多起点泛化。</p><div class="snapshot-grid"><div class="metric"><b>9.823 圈</b><span>20秒道路规划 · 有平衡支撑 · 零速起步</span></div><div class="metric"><b>3.061 圈</b><span>8秒零辅助规划 v1 · 1m/s初速</span></div><div class="metric"><b>0 / 126</b><span>直接零辅助DPPO的首回合评估合格数</span></div></div></div>
<div class="reading"><p><b>读报告时先看工况：</b>台架固定、道路侧倾支撑、零辅助自由车架是三个不同难度。给定1m/s初速也不同于零速起步。</p><p><b>再看“通过”的具体定义：</b>前两圈、8秒短段、20秒净8圈及车速接触，是不同协议。训练存活率、离线验证best、单次视频与独立闭环成功率也不同。</p><p><b>所有数字来自本地保存的实验记录。</b>CPU诊断明确标注；正文优先采用完成后的结果，旧文档中的“尚待运行”保留其历史语境。每个实验可展开查看方案与证据。</p></div>
<div class="roadmap" aria-label="研究主线"><span>物理与接触</span><i>→</i><span>直接RL</span><i>→</i><span>规划教师</span><i>→</i><span>IL / DP</span><i>→</i><span>DPPO与纠正循环</span><i>→</i><span>零辅助联合规划</span></div></header>
<div class="toolbar" aria-label="报告检索"><div class="search-row"><input id="search" type="search" placeholder="搜索尝试、问题或结论，例如：传动、0.75、六相位" aria-label="搜索实验"><div class="tools"><button id="expand">展开可见详情</button><button id="collapse">收起详情</button><button id="reset">重置筛选</button><button id="print">打印 / 存为PDF</button></div></div><div class="chips">{filters}</div><span id="search-count" role="status"></span></div><p id="empty" class="empty" hidden>没有匹配的核心尝试，可重置筛选或查看末尾原始记录索引。</p>
{''.join(sections)}
<div class="mini-chart"><label for="joint-metric">切换零辅助MPC对照指标：</label><select id="joint-metric"><option value="turns">曲柄净转圈数 · 越多越好</option><option value="lean_peak">躯干侧倾峰值 · 越小越好</option><option value="tail_rms">末2秒躯干侧倾RMS · 越小越好</option><option value="mean_speed">平均车速 · 目标约2m/s</option></select><div id="joint-bars" aria-live="polite"></div><p class="side-note" style="color:var(--muted);margin-bottom:0">三版各一条8秒轨迹；相同名义起点不等于确定性配对。切换指标可看到“身体回正”和“踩得快”之间的取舍。</p></div>
<section id="lessons" class="experiment-section"><div class="section-label">判断与下一步的边界</div><h2>14 · 我们真正知道了什么</h2><div class="callout"><h3>难点逐渐从“能不能转”转到“改变全身受力后还能不能恢复”</h3><p>规划教师已经证明若干工况下存在真实接触可行的踩踏动作。IL的问题不只是训练次数，RL的问题也不只是奖励权重：执行语义、噪声、数值精度、动力学迁移和身体姿态目标都影响结果。</p><p>零辅助v2证明身体回正目标能显著改变姿态，但会牺牲推进；v3的宽限机制首轮没有同时改善两者。当前需要验证恢复目标的有效性，不能仅因机制更合理就认为结果会更好。</p></div>
{table(['有直接证据支持','仍未被证明'],[['同一名义滚阻在不同载荷/约束结构下实际减速不同','滚阻参数已完成真实自行车辨识'],['动作块DP与合适执行长度能改善特定有支撑闭环','执行16步对所有工况和权重都最优'],['原0.04去噪噪声显著破坏当前IL；小噪声改善','分组探索已学会独立平衡'],['同策略不同批量的概率重算需要精度一致性','高clip只有探索过大这一种解释'],['零辅助联合MPC存在8秒移动起步可行样本','已经有零速20秒的无辅助网络骑行策略'],['即时/末端姿态代价能减少身体漂移','0.75秒宽限回正已经优于强回正']])}
<p class="intro">讨论过但尚未完整落地的路线包括：MIP替代策略、DPPO在原始IL数据上额外预热critic、冻结环境后人工/脚本恢复、末端导纳/阻抗控制、全幅多配方转向扰动和B×C多教师并行。它们保留为候选，不计为成功实验。</p></section>
<section id="archive" class="experiment-section"><div class="section-label">口径、排障与可追溯性</div><h2>15 · 指标、工程修复与原始记录</h2><dl class="glossary"><div><dt>曲柄净转圈数</dt><dd>连续曲柄角的末值减初值再除2π；往复会抵消。反转另记。它比“正转时间比例”更直接反映累计进展。</dd></div><div><dt>预测H / 执行E</dt><dd>DP的H是生成动作长度；MPC的H是候选动力学前瞻。E是实际采纳前缀，二者不能混用；底层控制周期20ms。</dd></div><div><dt>正确脚接触 / 手对握</dt><dd>使用求解后的接触力，匹配脚底与对应踏板上表面，检查法向及面内范围；手判断区域与对握。闭合命令本身不是接触证据。</dd></div><div><dt>6cm脚参考偏差</dt><dd>相对标定姿态的几何误差，既非单纯横向偏移，也非单纯竖直离踏高度。后期联合规划用软项，真实连续失载仍是硬失败。</dd></div><div><dt>completed_episodes / score / best</dt><dd>completed包含失败与截断，不是成功数；score排序随协议改变。best可能按训练拟合、验证误差或闭环评分选择，必须看对应run定义。</dd></div><div><dt>当前20秒道路验收</dt><dd>净正转≥8圈；起步前4秒宽限后速度处于[1.5,2.5]m/s的比例≥85%，末5秒≥90%，并满足接触与安全。没有新增末5秒必须2圈的要求。</dd></div></dl>
<details class="archive"><summary>工程排障：哪些问题修过，哪些结论不能混淆</summary><div class="detail-body"><p><b>模型与接口：</b>处理GPU/原生差异、初始化指纹、无骨盆/手部焊接、手指降维、绝对动作与限速标签，以及传动控制槽兼容。</p><p><b>状态与采集：</b>动作重放发散后转当场完整快照；修正Warp二维状态被推断为向量dtype、缺失transitions文件时的异常处理、JSON中NumPy布尔值序列化、候选接触/复制与重复性诊断的分离。</p><p><b>训练执行：</b>处理cuDNN子库加载与真实前反向预检；独立环境动作队列；采样和log-prob使用同一分组标准差；IEEE FP32密度重算；actor KL早停与critic更新拆分。</p><p><b>评估显示：</b>按环境列出通过/未满足项、实际圈数；训练圈数用0～2、2～5、5～8、8以上分布；速度门槛由90%调整到85%；前期晋级与最后严格把关分开。</p><p><b>不推断：</b>修复运行异常、单元测试通过、配置准备和CPU联调，都不等于机器人已完成GPU目标任务。已运行的旧进程不会自动采用代码修改。</p></div></details>
<details class="archive"><summary>文档索引 · {len(docs)} 份（可用顶部搜索筛选）</summary><ul class="doc-list">{''.join(docs)}</ul></details>
<details class="archive"><summary>实验与诊断目录索引 · {len(inventory_rows)} 个入口</summary><p class="intro">这是各实验根目录的入口清单，涵盖准备、失败、原生诊断、GPU结果和渲染。优先链接结果文件；“该协议下合格”只对应该目录自己的门槛，不能跨协议合并成功率。嵌套轮次和候选分支从各根目录的manifest、loop或comparison继续追溯。</p><div class="table-wrap inventory"><table><thead><tr><th>来源</th><th>目录 / 结果入口</th><th>文件层面的状态</th></tr></thead><tbody>{''.join(inventory_rows)}</tbody></table></div></details>
<div class="closing"><p>生成时间：{esc(STAMP)}。报告由本地文档、已保存GPU轨迹、训练/评估结果和当前配置整理；没有为本报告重新训练或启动GPU动力学。新增图表为已有数据的离线汇总，视频仅渲染已保存姿态。</p><p>图片与视频已内嵌，本HTML可单文件离线转移和播放。原始证据链接指向项目相对路径，离开项目目录后需要原项目才能打开；正文、内嵌媒体与指标不依赖这些链接。生成脚本与来源哈希保存在reports/bicycle_review/。</p></div></section>
</main></div><a href="#overview" class="backtop">返回顶部 ↑</a><dialog id="zoom" aria-label="图表放大"><button id="close-zoom">关闭 ×</button><img alt=""></dialog><script id="joint-data" type="application/json">{joint_evidence}</script><script>{JS}</script></body></html>'''

OUT.write_text(page)
manifest = {
    "generated": STAMP, "html": str(OUT.relative_to(ROOT)), "html_bytes": OUT.stat().st_size,
    "sections": len(CONTENT["sections"]), "attempts": number,
    "embedded_media": EMBEDDED, "references": list(REFERENCES.values()),
    "joint_comparison": json.loads(joint_evidence),
    "source_documents": len(docs), "indexed_directories": len(inventory_rows),
}
(HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({k: manifest[k] for k in ["html", "html_bytes", "sections", "attempts", "source_documents", "indexed_directories"]}, ensure_ascii=False))
