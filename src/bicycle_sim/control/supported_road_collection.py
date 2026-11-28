"""Qualification for physically rolling, roll-supported startup demonstrations."""

import numpy as np

from bicycle_sim.cli.collect_pedaling_mpc import qualify_episode
from bicycle_sim.rl.pedaling_dppo_evaluation import road_startup_metrics

PROTOCOL = "d_supported_road_mpc_20s_crank_cadence_v2"


def qualify_road(rows, settings, cfg, dt, requested_steps, *, error=None, gpu=True):
    base = qualify_episode(rows, settings, dt)
    if not rows:
        base["failed_gates"] = ["requested_steps_complete", "road_forward_motion"]
    gates = list(base.get("failed_gates", []))
    if len(rows) != requested_steps:
        gates.append("requested_steps_complete")
    if error is not None:
        gates.append("no_collection_error")
    if not gpu:
        gates.append("gpu_physics")
    metrics = road_startup_metrics(rows, cfg, dt, requested_steps)
    tail_start = max(
        0, requested_steps - round(cfg["speed_objective"]["success_tail_seconds"] / dt)
    )
    tail = np.array([r["forward_speed_mps"] for r in rows[tail_start:]])
    mean_tail_speed = float(tail.mean()) if len(tail) else 0.0
    crank_tail = np.array([r["crank_speed_rad_s"] for r in rows[tail_start:]])
    mean_tail_crank = float(crank_tail.mean()) if len(crank_tail) else 0.0
    min_tail_crank = 0.5 * settings.target_crank_speed_rad_s
    if mean_tail_crank < min_tail_crank:
        gates.append("pedaling_cadence")
    displacement = (
        float(rows[-1]["frame_position_world_m"][0] - rows[0]["frame_position_before_m"][0])
        if rows
        else 0.0
    )
    # Judge pedaling by crank cadence; actual road translation remains required.
    min_distance = 0.25 * settings.target_vehicle_speed_mps * requested_steps * dt
    if displacement < min_distance:
        gates.append("road_forward_motion")
    return {
        **base,
        "qualified_demonstration": not gates,
        "failed_gates": sorted(set(gates)),
        "requested_steps_completed": len(rows) == requested_steps,
        "pedaling": {
            "target_crank_speed_rad_s": settings.target_crank_speed_rad_s,
            "mean_tail_crank_speed_rad_s": mean_tail_crank,
            "minimum_tail_crank_speed_rad_s": min_tail_crank,
            "tail_seconds": cfg["speed_objective"]["success_tail_seconds"],
        },
        "transmission": transmission_metrics(rows, cfg),
        "road": {
            **metrics,
            "world_forward_displacement_m": displacement,
            "mean_tail_speed_mps": mean_tail_speed,
            "minimum_displacement_m": min_distance,
            "tail_speed_is_acceptance_gate": False,
        },
        "error": error,
        "qualification_protocol": PROTOCOL,
        "balance_support_enabled": True,
        "frame_fixed": False,
        "free_riding_success": False,
        "contact_work_statistics": False,
        "contact_work_reward": False,
    }


def transmission_metrics(rows, cfg):
    """Kinematic diagnostics only. Wheel overrun is valid, not negative slip failure."""
    speeds = [r for r in rows if "rear_wheel_speed_rad_s" in r]
    if not speeds:
        return {"available": False}
    ratio = cfg.get("transmission", {}).get("rear_wheel_revolutions_per_crank_revolution", 2.0)
    slip = np.array([ratio * r["crank_speed_rad_s"] - r["rear_wheel_speed_rad_s"] for r in speeds])
    return {
        "available": True,
        "model": cfg.get("transmission", {}).get("model", "legacy"),
        "rear_revolutions_per_crank_revolution": ratio,
        "mean_positive_drive_slip_rad_s": float(np.maximum(slip, 0).mean()),
        "max_positive_drive_slip_rad_s": float(np.maximum(slip, 0).max()),
        "rear_overrun_fraction": float((slip < -0.01).mean()),
        "rear_speed_mean_rad_s": float(np.mean([r["rear_wheel_speed_rad_s"] for r in speeds])),
        "crank_speed_mean_rad_s": float(np.mean([r["crank_speed_rad_s"] for r in speeds])),
    }
