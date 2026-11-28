"""Explicit full-episode criteria and provisional first-episode progress reports."""

import math

import numpy as np

from bicycle_sim.control.pedaling_startup import qualify_startup

ROAD_MIN_NET_TURNS = 8.0


def crank_turn_bins(values):
    """Disjoint bins; the first includes reverse/negative net rotation."""
    counts = {"<2圈": 0, "2～<5圈": 0, "5～<8圈": 0, "≥8圈": 0}
    for value in values:
        if not math.isfinite(value):
            counts["非有限值"] = counts.get("非有限值", 0) + 1
        elif value < 2:
            counts["<2圈"] += 1
        elif value < 5:
            counts["2～<5圈"] += 1
        elif value < 8:
            counts["5～<8圈"] += 1
        else:
            counts["≥8圈"] += 1
    return counts


def training_console_row(row):
    """Keep detailed episode arrays on disk, print only their aggregate counts."""
    result = {"stage": "training", **{k: v for k, v in row.items() if k != "episodes"}}
    result["rollout_episode_summary"] = {
        k: v for k, v in row["rollout_episode_summary"].items() if k != "actual_net_crank_turns"
    }
    return result


def episode_report(
    rows,
    *,
    dt,
    max_steps,
    settings,
    backend,
    finished,
    road_metrics=None,
    objective=None,
    promotion_profile=None,
    minimum_net_turns=None,
):
    """Use frozen first-episode rows, never live metrics from a reset world."""
    p = qualify_startup(rows, settings, dt, backend)
    road = road_metrics is not None
    target = ROAD_MIN_NET_TURNS if road else 2.0
    if minimum_net_turns is not None:
        target = minimum_net_turns
    if promotion_profile is not None:
        from bicycle_sim.rl.pedaling_promotion import validate_promotion_profile

        promotion_profile = validate_promotion_profile(promotion_profile)
        if not road:
            raise ValueError("Stage promotion reports require road metrics")
        target = promotion_profile["min_net_crank_turns"]
    duration = len(rows) * dt
    full = len(rows) == max_steps and bool(rows) and not rows[-1]["terminated"]
    reverse = sum(max(0.0, r["crank_before_rad"] - r["crank_after_rad"]) for r in rows) / (
        2 * math.pi
    )
    criteria = {}

    def add(key, label, actual, requirement, met, pending=False, required=True):
        criteria[key] = {
            "label": label,
            "actual": actual,
            "requirement": requirement,
            "status": "observe"
            if not required
            else "pending"
            if pending
            else "met"
            if met
            else "not_met",
            "required": required,
        }

    add(
        "full_horizon",
        "完整回合",
        duration,
        f">= {max_steps * dt:g}s 且无提前终止",
        full,
        pending=not finished and len(rows) < max_steps,
    )
    add(
        "net_crank_turns",
        "曲柄净正转圈数",
        p["net_crank_turns"],
        f">= {target:g}圈",
        p["net_crank_turns"] >= target,
    )
    for key, label in [
        ("gpu_physics", "GPU物理实测"),
        ("physical_safety", "无物理终止"),
        ("contact_constraints", "无接触约束失败"),
        ("hand_regions", "双手始终在抓握区域"),
    ]:
        met = key not in p["failed_gates"]
        add(key, label, met, "必须满足", met)
    motor = max((abs(float(r["motor_torque_Nm"])) for r in rows), default=0.0)
    add("zero_motor", "最大曲柄电机力矩(Nm)", motor, "< 0.000001Nm", bool(rows) and motor < 1e-6)
    add(
        "hand_opposition",
        "每手对握时间比例",
        p["each_hand_opposed_fraction"],
        f"每手 >= {settings.min_demo_both_hands_opposed_fraction:.0%}",
        min(p["each_hand_opposed_fraction"]) >= settings.min_demo_both_hands_opposed_fraction,
    )
    add(
        "foot_load",
        "每脚有效加载时间比例",
        p["each_correct_foot_loaded_fraction"],
        f"每脚 >= {settings.min_demo_each_foot_loaded_fraction:.0%}",
        min(p["each_correct_foot_loaded_fraction"]) >= settings.min_demo_each_foot_loaded_fraction,
    )
    forward_min = (
        max(0.8, settings.min_demo_forward_fraction) if road else settings.min_demo_forward_fraction
    )
    add(
        "forward_fraction",
        "曲柄正转时间比例(角速度>0.2rad/s)",
        p["forward_rotation_fraction"],
        f">= {forward_min:.0%}",
        p["forward_rotation_fraction"] >= forward_min,
    )
    if road:
        add("reverse_turns", "累计反转圈数", reverse, "<= 0.25圈", reverse <= 0.25)
        add(
            "road_distance",
            "前进距离",
            road_metrics["forward_distance_m"],
            ">= 1m",
            road_metrics["forward_distance_m"] >= 1,
        )
        fraction = objective["success_fraction"]
        if promotion_profile is not None:
            fraction = promotion_profile["min_tail_speed_fraction"]
        after_grace_fraction = objective.get("success_fraction_after_grace", fraction)
        band = f"[{objective['minimum_mps']:g}, {objective['maximum_mps']:g}]m/s"
        add(
            "speed_after_grace",
            "起步宽限后车速达标比例",
            road_metrics["speed_in_band_fraction_after_grace"],
            f"前{objective.get('startup_grace_seconds', 0):g}s不计；{band}占比 >= {after_grace_fraction:.0%}",
            road_metrics["speed_in_band_fraction_after_grace"] >= after_grace_fraction,
            pending=not finished and duration <= objective.get("startup_grace_seconds", 0),
            required=promotion_profile is None or promotion_profile["require_full_speed"],
        )
        add(
            "tail_speed",
            "末段车速达标比例",
            road_metrics["tail_speed_in_band_fraction"],
            f"最后{objective['success_tail_seconds']:g}s内{band}占比 >= {fraction:.0%}",
            full and road_metrics["tail_speed_in_band_fraction"] >= fraction,
            pending=not finished,
        )
    return {
        "finished": bool(finished),
        "provisional": not finished,
        "passed": bool(
            finished and all(c["status"] == "met" for c in criteria.values() if c["required"])
        ),
        "promotion_profile": promotion_profile,
        "duration_s": duration,
        "required_duration_s": max_steps * dt,
        "net_crank_turns": p["net_crank_turns"],
        "required_net_crank_turns": target,
        "current_speed_mps": float(rows[-1]["forward_speed_mps"]) if rows else 0.0,
        "mean_speed_mps": float(np.mean([r["forward_speed_mps"] for r in rows])) if rows else 0.0,
        "max_foot_position_error_m": p["max_foot_position_error_m"],
        "max_each_unloaded_s": np.max([r["max_each_unloaded_s"] for r in rows], axis=0).tolist()
        if rows and all("max_each_unloaded_s" in r for r in rows)
        else None,
        "foot_error_limit_m": settings.max_foot_error_m,
        "each_unloaded_limit_s": settings.max_each_unloaded_s,
        "criteria": criteria,
        "met_conditions": [c["label"] for c in criteria.values() if c["status"] == "met"],
        "unmet_conditions": [c["label"] for c in criteria.values() if c["status"] == "not_met"],
        "pending_conditions": [c["label"] for c in criteria.values() if c["status"] == "pending"],
        "observation_conditions": [
            c["label"] for c in criteria.values() if c["status"] == "observe"
        ],
    }


def print_episode_report(report, env, seed, *, detailed=False):
    state = (
        "通过"
        if report["passed"]
        else "未通过"
        if report["finished"]
        else "进行中(当前值非最终验收)"
    )
    print(
        f"  环境{env} seed={seed} "
        + (
            f"[课程:{report['promotion_profile']['name']}] "
            if report.get("promotion_profile")
            else ""
        )
        + f"[{state}] "
        f"时间={report['duration_s']:.2f}/{report['required_duration_s']:g}s "
        f"曲柄净转={report['net_crank_turns']:.3f}/{report['required_net_crank_turns']:g}圈 "
        f"车速={report['current_speed_mps']:.2f}m/s 均速={report['mean_speed_mps']:.2f}m/s",
        flush=True,
    )
    error = report["max_foot_position_error_m"]
    if error is not None:
        limit_label = (
            "上限" if report.get("contact_termination_enabled", True) else "诊断阈值(不终止)"
        )
        unloaded = report["max_each_unloaded_s"]
        unloaded_text = (
            str([round(v, 3) for v in unloaded]) + "s" if unloaded is not None else "未记录"
        )
        print(
            f"    回合最大脚误差={[round(v * 100, 2) for v in error]}cm / {limit_label}{report['foot_error_limit_m'] * 100:g}cm；"
            f"各脚最大连续失载={unloaded_text} / {limit_label}{report['each_unloaded_limit_s']:g}s",
            flush=True,
        )
    if detailed:
        for c in report["criteria"].values():
            status = {
                "met": "满足",
                "not_met": "未满足",
                "pending": "待完成",
                "observe": "观察项，不影响晋级",
            }[c["status"]]
            value = c["actual"]
            if isinstance(value, bool):
                text = "是" if value else "否"
            elif isinstance(value, list):
                text = "/".join(f"{v:.1%}" for v in value)
            elif "比例" in c["label"]:
                text = f"{value:.1%}"
            elif "圈数" in c["label"]:
                text = f"{value:.6f}"
            elif "Nm" in c["label"]:
                text = f"{value:.6g}"
            else:
                text = f"{value:.3f}"
            print(f"    [{status}] {c['label']}: 实际={text}；要求={c['requirement']}", flush=True)
    else:
        print(
            "    当前满足(暂定)="
            + ("、".join(report["met_conditions"]) or "无")
            + "；当前未满足="
            + ("、".join(report["unmet_conditions"]) or "无")
            + "；待完成="
            + ("、".join(report["pending_conditions"]) or "无"),
            flush=True,
        )
        if report.get("observation_conditions"):
            print(
                "    仅观察、不影响本级晋级=" + "、".join(report["observation_conditions"]),
                flush=True,
            )
