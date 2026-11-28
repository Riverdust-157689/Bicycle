"""Contact recovery diagnostics; these thresholds are not curriculum criteria."""

import math

import numpy as np


def episode_termination_report(rows, dt):
    """Observed contact-cutoff/physical-failure ordering; never extrapolate a fall."""
    contact = next((i for i, r in enumerate(rows) if r["contact_constraint_failure"]), None)
    physical = next((i for i, r in enumerate(rows) if r.get("physical_terminated", False)), None)
    last = rows[-1] if rows else {}
    reasons = [
        name
        for name in ("tilt_failure", "ground_failure", "rider_failure")
        if last.get(name, False)
    ]
    if physical is not None:
        outcome = "physical_failure"
    elif last.get("terminated", False):
        outcome = "contact_cutoff"
    elif last.get("truncated", False):
        outcome = "time_limit"
    else:
        outcome = "observation_ended"
    return {
        "end_reason": outcome,
        "physical_failure_reasons": reasons,
        "physical_failure_reasons_recorded": last.get("physical_failure_reasons_recorded", False),
        "first_contact_failure_time_s": (contact + 1) * dt if contact is not None else None,
        "physical_failure_time_s": (physical + 1) * dt if physical is not None else None,
        "observed_seconds_after_contact_failure": (len(rows) - contact - 1) * dt
        if contact is not None
        else None,
        "roll_at_contact_failure_deg": math.degrees(rows[contact]["roll_rad"])
        if contact is not None and "roll_rad" in rows[contact]
        else None,
        "last_roll_deg": math.degrees(last["roll_rad"]) if "roll_rad" in last else None,
        "last_roll_rate_rad_s": last.get("roll_rate_rad_s"),
        "last_tilt_deg": math.degrees(last["tilt_rad"]) if "tilt_rad" in last else None,
    }


def contact_recovery_report(rows, settings, dt, *, hold_seconds=0.5, min_contact_fraction=0.5):
    """Require sustained contact restoration, then measure subsequent crank progress.

    The monitor's failure bit is latched for the entire episode. Recompute each
    interval's violations instead; clearing that bit would hide the original fault.
    Pose error is relative to the calibrated pedal surface, not an air gap.
    """
    hold_steps = max(1, math.ceil(hold_seconds / dt))
    events, active, healthy_steps = [], None, 0
    for index, row in enumerate(rows):
        reasons = []
        for name, exceeded in (
            ("foot_position", max(row["max_foot_position_error_m"]) > settings.max_foot_error_m),
            (
                "both_feet_unloaded",
                row["max_both_unloaded_s"] > settings.max_both_unloaded_s + 1e-7,
            ),
            (
                "one_foot_unloaded",
                max(row["max_each_unloaded_s"]) > settings.max_each_unloaded_s + 1e-7,
            ),
            (
                "hand_ungrasped",
                max(row["max_hand_ungrasped_s"]) > settings.max_hand_ungrasped_s + 1e-7,
            ),
        ):
            if exceeded:
                reasons.append(name)
        if reasons and active is None:
            active = {
                "first_violation_time_s": (index + 1) * dt,
                "violation_types": [],
                "recovered": False,
            }
            events.append(active)
        if active is None:
            continue
        for reason in reasons:
            if reason not in active["violation_types"]:
                active["violation_types"].append(reason)
        stable = (
            not reasons
            and not row["terminated"]
            and min(row["correct_foot_loaded_fraction"]) >= min_contact_fraction
            and min(row["hand_opposed_substep_fraction"]) >= min_contact_fraction
            and np.all(np.asarray(row["hand_region"]) >= 1 - 1e-6)
        )
        healthy_steps = healthy_steps + 1 if stable else 0
        if healthy_steps >= hold_steps:
            end = min(len(rows) - 1, index + max(1, round(1.0 / dt)))
            active.update(
                recovered=True,
                stable_contact_start_time_s=(index - hold_steps + 1) * dt,
                recovery_confirmed_time_s=(index + 1) * dt,
                seconds_until_confirmed=(index + 1) * dt - active["first_violation_time_s"],
                following_observed_seconds=(end - index) * dt,
                following_net_crank_turns=(rows[end]["crank_after_rad"] - row["crank_after_rad"])
                / (2 * math.pi),
                speed_at_confirmation_mps=row["forward_speed_mps"],
            )
            active, healthy_steps = None, 0
    recovered = sum(event["recovered"] for event in events)
    return {
        "diagnostic_only": True,
        "definition": {
            "pose_and_loss_limits": "original contact monitor limits",
            "both_feet_and_each_hand_min_fraction_per_control_step": min_contact_fraction,
            "hands_in_region": True,
            "required_continuous_contact_seconds": hold_steps * dt,
            "restored_contact_is_not_proof_of_sustained_pedaling": True,
        },
        "contact_violation_events": len(events),
        "recovered_events": recovered,
        "unrecovered_events": len(events) - recovered,
        "events": events,
    }
