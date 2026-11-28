"""Compare road MPC horizons by accepted data per wall time, with fixed physics."""

import math
from dataclasses import asdict, replace

PROTOCOL = "supported_road_mpc_horizon_sweep_crank_v2"


def variants(base, horizons, executions):
    """Change only the prediction and execution lengths, keeping CEM search fixed."""
    for name, values in (("horizons", horizons), ("executions", executions)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be nonempty and unique")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values):
            raise ValueError(f"{name} must contain positive integers")
    result = {}
    for horizon in horizons:
        for execute in executions:
            setting = replace(base, horizon_steps=horizon, execute_steps=execute)
            result[f"h{horizon:03d}_e{execute:03d}"] = setting
    return result


def startup_screen(result, *, minimum_turns, minimum_distance_m):
    """A diagnostic prefix can pass screening, but cannot become a demonstration.

    All contact/motor/safety gates stay intact. Full-duration turn/displacement
    and final-speed gates are evaluated only on the 20-second confirmations.
    """
    ignored = {"duration", "net_turns", "road_forward_motion", "pedaling_cadence"}
    gates = set(result.get("failed_gates", [])) - ignored
    if result.get("error") is not None:
        gates.add("no_collection_error")
    if not result.get("requested_steps_completed", False):
        gates.add("requested_steps_complete")
    if not result.get("contact_constraints_satisfied", False):
        gates.add("contact_constraints")
    if result.get("physical_failure", True):
        gates.add("physical_safety")
    if result.get("net_crank_turns", 0) < minimum_turns:
        gates.add("startup_crank_progress")
    if result.get("road", {}).get("world_forward_displacement_m", 0) < minimum_distance_m:
        gates.add("startup_road_progress")
    return {
        "screen_passed": not gates,
        "failed_screen_gates": sorted(gates),
        "screen_is_demonstration": False,
    }


def comparison(records, choices, *, screen_cases, confirmation_cases, dt, base):
    """Count failed attempts in cost, and only full qualified data in throughput."""
    report = []
    for key, settings in choices.items():
        rows = [r for r in records if r["variant"] == key]
        screens = [r for r in rows if r["stage"] == "screen"]
        full = [r for r in rows if r["stage"] == "confirmation"]
        passed = sum(bool(r.get("screen", {}).get("screen_passed")) for r in screens)
        accepted = [
            r
            for r in full
            if r["requested_seconds"] == 20.0
            and r["result"].get("qualified_demonstration", False)
            and r["result"].get("requested_steps_completed", False)
            and r["result"].get("error") is None
        ]
        wall = sum(r["measured_wall_seconds"] for r in rows)
        simulated = sum(r["result"].get("duration_s", 0) for r in rows)
        screen_wall = sum(r["measured_wall_seconds"] for r in screens)
        screen_sim = sum(r["result"].get("duration_s", 0) for r in screens)
        qualified_seconds = sum(r["result"]["duration_s"] for r in accepted)
        report.append(
            {
                "variant": key,
                "horizon_steps": settings.horizon_steps,
                "prediction_seconds": settings.horizon_steps * dt,
                "execute_steps": settings.execute_steps,
                "execution_seconds": settings.execute_steps * dt,
                "replan_hz": 1 / (settings.execute_steps * dt),
                "ideal_work_ratio_to_baseline": (settings.horizon_steps / settings.execute_steps)
                / (base.horizon_steps / base.execute_steps),
                "screen_cases": len(screens),
                "screen_passes": passed,
                "screen_complete": len(screens) == screen_cases,
                "screen_eligible": len(screens) == screen_cases and passed == screen_cases,
                "screen_wall_per_sim_second": screen_wall / screen_sim if screen_sim else None,
                "confirmation_cases": len(full),
                "qualified_20s_cases": len(accepted),
                "confirmation_complete": len(full) == confirmation_cases,
                "recommendation_eligible": len(full) == confirmation_cases
                and len(accepted) == confirmation_cases,
                "measured_wall_seconds": wall,
                "simulated_seconds": simulated,
                "wall_per_sim_second": wall / simulated if simulated else None,
                "qualified_seconds": qualified_seconds,
                "qualified_seconds_per_wall_hour": 3600 * qualified_seconds / wall if wall else 0,
                "full_case_failures": [
                    {
                        "phase_deg": r["phase_deg"],
                        "seed": r["seed"],
                        "failed_gates": r["result"].get("failed_gates", []),
                        "error": r["result"].get("error"),
                    }
                    for r in full
                    if r not in accepted
                ],
            }
        )
    return report


def select_finalists(report, count):
    """Only confirm settings that passed every requested startup screen."""
    eligible = [r for r in report if r["screen_eligible"]]
    eligible.sort(key=lambda r: (r["screen_wall_per_sim_second"], r["variant"]))
    return [r["variant"] for r in eligible[:count]]


def trial_order(choices):
    """Least ideal simulation work first; prefer longer foresight on a tie."""
    return sorted(
        choices,
        key=lambda k: (
            choices[k].horizon_steps / choices[k].execute_steps,
            -choices[k].horizon_steps,
        ),
    )


def sequential_search(choices, run_case, read_report, expired, phases, confirmations, seeds):
    """Finish or reject one setting before starting the next; stop at first success."""
    for key in trial_order(choices):
        for stage, starting_phases in (("screen", phases), ("confirmation", confirmations)):
            rejected = False
            for phase in starting_phases:
                for seed in seeds:
                    if expired():
                        return None
                    run_case(stage, key, phase, seed)
                    row = next(r for r in read_report() if r["variant"] == key)
                    rejected = (
                        row["screen_passes"] < row["screen_cases"]
                        if stage == "screen"
                        else row["qualified_20s_cases"] < row["confirmation_cases"]
                    )
                    if rejected:
                        break
                if rejected:
                    break
            if rejected:
                break
            row = next(r for r in read_report() if r["variant"] == key)
            if stage == "screen" and not row["screen_eligible"]:
                break
            if stage == "confirmation" and row["recommendation_eligible"]:
                return key
    return None


def recommendation(report, choices):
    eligible = [r for r in report if r["recommendation_eligible"]]
    eligible.sort(key=lambda r: (-r["qualified_seconds_per_wall_hour"], r["variant"]))
    if not eligible:
        return {
            "available": False,
            "reason": "No setting passed all requested full 20-second confirmations",
            "planner": None,
        }
    winner = eligible[0]
    return {
        "available": True,
        "variant": winner["variant"],
        "planner": asdict(choices[winner["variant"]]),
        "qualified_seconds_per_wall_hour": winner["qualified_seconds_per_wall_hour"],
        "scope": "Only the explicitly tested confirmation phases and seeds; not all-phase proof",
    }


def validate_protocol(args):
    for name in (
        "budget_seconds",
        "screen_case_budget_seconds",
        "confirmation_case_budget_seconds",
        "screen_seconds",
        "screen_min_turns",
        "screen_min_distance_m",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not 0 < args.screen_seconds < 20:
        raise ValueError("screen_seconds must be below 20; confirmations always request 20 seconds")
    if args.confirm_top < 1:
        raise ValueError("confirm_top must be positive")
    for name in ("phases_deg", "confirmation_phases_deg"):
        values = getattr(args, name)
        if (
            not values
            or len(set(values)) != len(values)
            or any(not math.isfinite(v) or not 0 <= v < 360 for v in values)
        ):
            raise ValueError(f"{name} must be unique finite angles in [0,360)")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError("seeds must be unique nonnegative integers")
