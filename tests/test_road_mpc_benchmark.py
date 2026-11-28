"""Fair horizon comparisons must preserve contact gates and reject cheap failures."""

import argparse
import contextlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.control.road_mpc_benchmark import (
    comparison,
    recommendation,
    select_finalists,
    sequential_search,
    startup_screen,
    trial_order,
    validate_protocol,
    variants,
)
from bicycle_sim.control.supported_road_collection import qualify_road

CFG = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
BASE = PedalingMpcSettings(
    **json.loads(Path("configs/planning/d_supported_road_cem.json").read_text())
)


def args_for(path, **updates):
    values = {
        "config": Path("configs/rl/bicycle_d_supported_road_mpc.json"),
        "planner_config": Path("configs/planning/d_supported_road_cem.json"),
        "output": path,
        "device": "cuda:0",
        "strategy": "grid",
        "horizons": [32, 64],
        "execute_steps": [4, 8],
        "phases_deg": [0.0],
        "confirmation_phases_deg": [0.0, 180.0],
        "seeds": [2026],
        "screen_seconds": 2.0,
        "screen_min_turns": 0.1,
        "screen_min_distance_m": 0.02,
        "confirm_top": 2,
        "budget_seconds": 7200.0,
        "screen_case_budget_seconds": 600.0,
        "confirmation_case_budget_seconds": 3600.0,
        "resume": False,
        "prepare_only": False,
    }
    return argparse.Namespace(**(values | updates))


def safe_rows(n):
    return [
        {
            "crank_before_rad": i * 0.074,
            "crank_after_rad": (i + 1) * 0.074,
            "crank_speed_rad_s": 3.7,
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "contact_constraint_failure": False,
            "hand_region": np.ones(2),
            "hand_opposition": np.ones(2, dtype=bool),
            "foot_normal_N": np.full(2, 100),
            "motor_torque_Nm": 0.0,
            "terminated": False,
            "truncated": i == 999,
            "forward_speed_mps": 2.0,
            "frame_position_before_m": np.array([i * 0.04, 0, 0]),
            "frame_position_world_m": np.array([(i + 1) * 0.04, 0, 0]),
        }
        for i in range(n)
    ]


def record(key, stage, result, wall):
    row = {
        "variant": key,
        "stage": stage,
        "result": result,
        "measured_wall_seconds": wall,
        "requested_seconds": 2.0 if stage == "screen" else 20.0,
        "phase_deg": 0,
        "seed": 2026,
    }
    if stage == "screen":
        row["screen"] = startup_screen(result, minimum_turns=0.1, minimum_distance_m=0.02)
    return row


def test_prefix_checks_contact_without_becoming_a_demonstration():
    rows = safe_rows(100)
    result = qualify_road(rows, BASE, CFG, 0.02, 100)
    assert not result["qualified_demonstration"]
    assert startup_screen(result, minimum_turns=0.1, minimum_distance_m=0.02)["screen_passed"]
    rows[20]["contact_constraint_failure"] = True
    result = qualify_road(rows, BASE, CFG, 0.02, 100)
    assert not startup_screen(result, minimum_turns=0.1, minimum_distance_m=0.02)["screen_passed"]
    rows[20]["contact_constraint_failure"] = False
    rows[0]["motor_torque_Nm"] = 0.5
    result = qualify_road(rows, BASE, CFG, 0.02, 100)
    assert (
        "zero_crank_motor"
        in startup_screen(result, minimum_turns=0.1, minimum_distance_m=0.02)["failed_screen_gates"]
    )


def test_stationary_or_incomplete_prefix_cannot_win_screen():
    result = qualify_road(safe_rows(100), BASE, CFG, 0.02, 100)
    result["net_crank_turns"] = 0
    result["road"]["world_forward_displacement_m"] = 0
    screen = startup_screen(result, minimum_turns=0.1, minimum_distance_m=0.02)
    assert {"startup_crank_progress", "startup_road_progress"} <= set(screen["failed_screen_gates"])
    result = qualify_road(safe_rows(20), BASE, CFG, 0.02, 100, error="timeout")
    assert not startup_screen(result, minimum_turns=0.1, minimum_distance_m=0.02)["screen_passed"]


def test_fast_failures_and_unconfirmed_prefixes_have_zero_qualified_throughput():
    choices = variants(BASE, [64], [4, 8, 12])
    screen = qualify_road(safe_rows(100), BASE, CFG, 0.02, 100)
    good = qualify_road(safe_rows(1000), BASE, CFG, 0.02, 1000)
    bad = qualify_road(safe_rows(10), BASE, CFG, 0.02, 1000, error="contact failure")
    records = [record(k, "screen", screen, 100) for k in choices]
    records += [
        record("h064_e004", "confirmation", good, 2000),
        record("h064_e008", "confirmation", bad, 1),
    ]
    report = comparison(records, choices, screen_cases=1, confirmation_cases=1, dt=0.02, base=BASE)
    winner = recommendation(report, choices)
    assert winner["variant"] == "h064_e004"
    assert winner["qualified_seconds_per_wall_hour"] == pytest.approx(3600 * 20 / 2100)
    assert report[1]["qualified_seconds_per_wall_hour"] == 0
    assert report[2]["qualified_seconds_per_wall_hour"] == 0
    assert recommendation(report, choices)["planner"]["execute_steps"] != 12
    # A second requested phase prevents exporting a partly tested winner.
    report = comparison(records, choices, screen_cases=1, confirmation_cases=2, dt=0.02, base=BASE)
    assert not recommendation(report, choices)["available"]


def test_variants_only_change_horizons_and_keep_all_formal_acceptance():
    for setting in variants(BASE, [32, 48, 64], [4, 8, 12]).values():
        expected = asdict(BASE) | {
            "horizon_steps": setting.horizon_steps,
            "execute_steps": setting.execute_steps,
        }
        assert asdict(setting) == expected
    with pytest.raises(ValueError):
        variants(BASE, [4], [8])
    with pytest.raises(ValueError):
        variants(BASE, [32, 32], [4])
    with pytest.raises(ValueError):
        validate_protocol(args_for(Path("unused"), screen_seconds=20))


def test_screen_selection_requires_every_requested_case_and_valid_motion():
    choices = variants(BASE, [64], [4, 8])
    screen = qualify_road(safe_rows(100), BASE, CFG, 0.02, 100)
    records = [
        record("h064_e004", "screen", screen, 200),
        record("h064_e008", "screen", screen, 100),
    ]
    report = comparison(records, choices, screen_cases=2, confirmation_cases=1, dt=0.02, base=BASE)
    assert select_finalists(report, 2) == []
    report = comparison(records, choices, screen_cases=1, confirmation_cases=1, dt=0.02, base=BASE)
    assert select_finalists(report, 1) == ["h064_e008"]


def test_sequential_order_prefers_maximum_saving_then_longer_foresight():
    choices = variants(BASE, [32, 48, 64], [4, 8, 12])
    assert trial_order(choices) == [
        "h032_e012",
        "h048_e012",
        "h032_e008",
        "h064_e012",
        "h048_e008",
        "h064_e008",
        "h032_e004",
        "h048_e004",
        "h064_e004",
    ]


def test_sequential_search_rejects_early_and_stops_at_first_full_success():
    choices = variants(BASE, [32, 48, 64], [4, 8, 12])
    records, called = [], []

    def run(stage, key, phase, seed):
        called.append((stage, key, phase))
        n = 100 if stage == "screen" else 1000
        result = qualify_road(safe_rows(n), BASE, CFG, 0.02, n)
        if key == "h032_e012" or (key == "h048_e012" and stage == "confirmation"):
            result["qualified_demonstration"] = False
            result["failed_gates"].append("contact_constraints")
            result["contact_constraints_satisfied"] = False
        records.append(record(key, stage, result, 10))

    def report():
        return comparison(
            records, choices, screen_cases=1, confirmation_cases=2, dt=0.02, base=BASE
        )

    selected = sequential_search(choices, run, report, lambda: False, [0], [0, 180], [2026])
    assert selected == "h032_e008"
    assert called == [
        ("screen", "h032_e012", 0),
        ("screen", "h048_e012", 0),
        ("confirmation", "h048_e012", 0),
        ("screen", "h032_e008", 0),
        ("confirmation", "h032_e008", 0),
        ("confirmation", "h032_e008", 180),
    ]
    assert recommendation(report(), choices)["variant"] == selected
    # An exhausted budget after a good prefix does not promote it to a winner.
    records.clear()
    called.clear()
    selected = sequential_search(choices, run, report, lambda: bool(records), [0], [0, 180], [2026])
    assert selected is None and len(called) == 1


def test_prepare_actual_road_geometry_keeps_full_episode_and_no_gpu_claim(tmp_path):
    from bicycle_sim.cli.benchmark_supported_road_mpc import run

    run(args_for(tmp_path / "prepare", prepare_only=True))
    prep = json.loads((tmp_path / "prepare/initialization_checks.json").read_text())
    assert not prep["gpu_validated"] and prep["production_episode_seconds"] == 20
    assert prep["control_dt_s"] == pytest.approx(0.02)
    assert prep["screen_cases"] == 4
    assert all(case["phase_deg"] in (0, 180) for case in prep["cases"])
    assert not (tmp_path / "prepare/recommended_planner.json").exists()


def test_no_silent_cpu_benchmark_fallback(tmp_path, monkeypatch):
    from bicycle_sim.cli import benchmark_supported_road_mpc as cli

    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="no CPU benchmark fallback"):
        cli.run(args_for(tmp_path))
    assert not (tmp_path / "run.json").exists()


def test_budgeted_sweep_pairs_seeds_reuses_worlds_and_confirms_real_duration(tmp_path, monkeypatch):
    from bicycle_sim.cli import benchmark_supported_road_mpc as cli
    from bicycle_sim.rl import cuda_context, rider_gpu_env, rider_model

    built = rider_model.build_rider_model(CFG)

    class Clock:
        now = 100.0

        def __call__(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(cli.time, "monotonic", clock)
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda_context, "shared_cuda_stream", lambda _: contextlib.nullcontext())
    from bicycle_sim.control import transmission_audit

    monkeypatch.setattr(transmission_audit, "require_gpu_transmission_audit", lambda *args: None)
    monkeypatch.setattr(rider_model, "build_rider_model", lambda cfg: built)
    monkeypatch.setattr(
        cli, "build_start", lambda built, phase: (built[1], built[2], {"phase_deg": phase})
    )
    worlds = []

    class Env:
        def __init__(self, cfg, device):
            self.cfg, self.m = cfg, built[0]
            worlds.append(self)

    monkeypatch.setattr(rider_gpu_env, "RiderGpuEnv", Env)
    monkeypatch.setattr(cli, "install_start", lambda *args: None)
    monkeypatch.setattr(
        cli.mujoco, "mj_saveModel", lambda model, path: Path(path).write_bytes(b"scene")
    )

    class Planner:
        def __init__(self, env, rollout, settings, **kwargs):
            self.settings = settings

        def check_clone_consistency(self):
            clock.now += 1

    monkeypatch.setattr(cli, "PedalingSamplingMpc", Planner)
    collected = []

    def collect(path, env, planner, q, ctrl, metadata, *, requested_steps, deadline, scene_path):
        assert env.cfg["episode_seconds"] == 20 and scene_path.exists()
        assert metadata["seed"] in (2026, 2027)
        collected.append(
            (
                metadata["stage"],
                metadata["variant"],
                metadata["phase_deg"],
                metadata["seed"],
                requested_steps,
            )
        )
        elapsed = planner.settings.horizon_steps / planner.settings.execute_steps
        clock.now += elapsed
        result = qualify_road(
            safe_rows(requested_steps), planner.settings, CFG, 0.02, requested_steps
        )
        result["wall_seconds"] = elapsed
        path.mkdir()
        cli.write_json(path / "results.json", result)
        return result

    monkeypatch.setattr(cli, "collect_attempt", collect)
    args = args_for(tmp_path / "run", seeds=[2026, 2027])
    cli.run(args)
    assert len(worlds) == 2
    assert len(collected) == 4 * 2 + 2 * 2 * 2
    assert all(n == (100 if stage == "screen" else 1000) for stage, _, _, _, n in collected)
    selected = json.loads((args.output / "recommendation.json").read_text())
    assert selected["available"] and selected["variant"] == "h032_e008"
    # A resumed completed suite keeps all results and performs no duplicate cases.
    count = len(collected)
    cli.run(args_for(args.output, seeds=[2026, 2027], resume=True))
    assert len(collected) == count
    # Exhausting the suite budget with only prefixes must not export a planner.
    limited = args_for(tmp_path / "limited", budget_seconds=10)
    cli.run(limited)
    manifest = json.loads((limited.output / "manifest.json").read_text())
    assert manifest["stop_reason"] == "budget_exhausted"
    assert 0 < len(manifest["cases"]) < 4
    assert not (limited.output / "recommended_planner.json").exists()
    count = len(collected)
    cli.run(args_for(limited.output, budget_seconds=10, resume=True))
    assert len(collected) == count
    # The sequential CLI confirms the cheapest setting immediately and stops.
    fast = args_for(tmp_path / "sequential", strategy="sequential", confirmation_phases_deg=[0.0])
    cli.run(fast)
    assert collected[count:] == [
        ("screen", "h032_e008", 0.0, 2026, 100),
        ("confirmation", "h032_e008", 0.0, 2026, 1000),
    ]
    manifest = json.loads((fast.output / "manifest.json").read_text())
    assert manifest["stop_reason"] == "qualified_found"
    count, world_count = len(collected), len(worlds)
    cli.run(
        args_for(fast.output, strategy="sequential", confirmation_phases_deg=[0.0], resume=True)
    )
    assert len(collected) == count and len(worlds) == world_count
