"""Acceptance gates for short, same-state MPC corrections (not full reset demos)."""

import math

import numpy as np


def qualify_correction(rows, settings, dt, requested_steps, *, backend, error=None):
    n = len(rows)
    turns = (rows[-1]["crank_after_rad"] - rows[0]["crank_before_rad"]) / (2 * math.pi) if n else 0
    loads = np.mean([r["correct_foot_loaded_fraction"] for r in rows], axis=0) if n else np.zeros(2)
    hands = (
        np.mean([r["hand_opposed_substep_fraction"] for r in rows], axis=0) if n else np.zeros(2)
    )
    forward = float(np.mean([r["crank_speed_rad_s"] > 0.2 for r in rows])) if n else 0
    gates = {
        "gpu_physics": backend == "gpu",
        "complete": n == requested_steps and error is None,
        "physical_safety": n > 0 and not any(r["terminated"] or r["truncated"] for r in rows),
        "contact_constraints": n > 0 and not any(r["contact_constraint_failure"] for r in rows),
        "zero_motor": n > 0 and max(abs(r["motor_torque_Nm"]) for r in rows) < 1e-6,
        "duration": n * dt >= 2.0 - 1e-6,
        "net_turn": turns >= 1.0,
        "forward_rotation": forward >= max(0.8, settings.min_demo_forward_fraction),
        "finishes_moving": n > 0 and rows[-1]["crank_speed_rad_s"] >= 1.0,
        "both_feet_loaded": bool(
            np.all(loads >= max(0.8, settings.min_demo_each_foot_loaded_fraction))
        ),
        "both_hands_opposed": bool(
            np.all(hands >= max(0.95, settings.min_demo_both_hands_opposed_fraction))
        ),
        "hand_regions": n > 0
        and float(np.mean([np.all(r["hand_region"] >= 1 - 1e-6) for r in rows]))
        >= max(0.95, settings.min_demo_hand_region_fraction),
    }
    return {
        "accepted_correction": all(gates.values()),
        "failed_gates": [k for k, v in gates.items() if not v],
        "executed_steps": n,
        "duration_s": n * dt,
        "net_crank_turns": float(turns),
        "work_is_acceptance_gate": False,
        "each_correct_foot_loaded_fraction": loads.tolist(),
        "each_hand_opposed_fraction": hands.tolist(),
        "forward_rotation_fraction": forward,
        "final_crank_speed_rad_s": rows[-1]["crank_speed_rad_s"] if n else None,
        "error": error,
        "native_result_is_gpu_validation": False,
    }
