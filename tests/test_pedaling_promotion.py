"""Progress gates must advance usable supported riding without weakening the final gate."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bicycle_sim.cli.run_pedaling_load_curriculum import choose_stages, command, load_config
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.control.pedaling_startup import combined_evaluation_seeds
from bicycle_sim.rl.pedaling_dppo_evaluation import road_startup_metrics
from bicycle_sim.rl.pedaling_evaluation_report import episode_report, print_episode_report
from bicycle_sim.rl.pedaling_load_curriculum import curriculum_score, stage_gate
from bicycle_sim.rl.pedaling_promotion import validate_promotion_profile

CONFIG = Path("configs/rl/d_pedaling_balance_grouped_curriculum_v2.json")
PROFILES = json.loads(CONFIG.read_text())["promotion_profiles"]


def test_combined_cohort_preserves_all_original_six_sampling_streams():
    seeds = combined_evaluation_seeds({"d_start_phases_deg": [0]}, 42)
    assert seeds == [42, 100045, 200048, 43, 100046, 200049]
    assert len(seeds) == len(set(seeds)) == 6


def episode(*, turns=7.85, tail=0.65, speed=False, safe=True):
    return {
        "phase_deg": 0,
        "survived_horizon": safe,
        "whole_horizon_passed": speed,
        "backward_crank_turns": 0.01,
        "startup_protocol": {
            "qualified_demonstration": safe,
            "forward_rotation_fraction": 0.97,
            "net_crank_turns": turns,
        },
        "supported_road": {
            "tail_speed_in_band_fraction": tail,
            "forward_distance_m": 27.0,
        },
    }


def result(episodes):
    return {
        "task_stage": "supported_road_startup",
        "episodes": episodes,
        "mean_full_budget_target_speed_score": 0.6,
        "mean_net_crank_turns": sum(e["startup_protocol"]["net_crank_turns"] for e in episodes)
        / len(episodes),
    }


def test_supported_stage_requires_all_three_usable_rides_but_not_final_speed():
    r = result([episode(), episode(), episode()])
    gate = stage_gate(r, profile=PROFILES["supported"])
    assert gate["passed"] and gate["passed_count"] == gate["required_count"] == 3
    assert not stage_gate(r, profile=PROFILES["final"])["passed"]
    r["episodes"][-1]["survived_horizon"] = False
    assert not stage_gate(r, profile=PROFILES["supported"])["passed"]
    assert not stage_gate(
        result([episode(), episode(safe=False), episode(safe=False)]), profile=PROFILES["supported"]
    )["passed"]


@pytest.mark.parametrize(
    "turns,tail,passes", [(7.0, 0.5, True), (6.9999, 0.5, False), (7.0, 0.4999, False)]
)
def test_supported_exact_boundaries(turns, tail, passes):
    r = result([episode(turns=turns, tail=tail) for _ in range(3)])
    assert stage_gate(r, profile=PROFILES["supported"])["passed"] == passes


def test_final_requires_all_streams_eight_turns_and_original_full_speed():
    r = result([episode(turns=8, tail=0.9, speed=True) for _ in range(3)])
    assert stage_gate(r, profile=PROFILES["final"])["passed"]
    r["episodes"][-1]["whole_horizon_passed"] = False
    assert not stage_gate(r, profile=PROFILES["final"])["passed"]
    r["episodes"][-1]["whole_horizon_passed"] = True
    r["episodes"][-1]["startup_protocol"]["net_crank_turns"] = 7.9999
    assert not stage_gate(r, profile=PROFILES["final"])["passed"]


def test_supported_score_prefers_stage_success_count_before_speed_score():
    good = result([episode(), episode(), episode(safe=False)])
    bad = result([episode(), episode(safe=False), episode(safe=False)])
    bad["mean_full_budget_target_speed_score"] = 1
    assert curriculum_score(good, profile=PROFILES["supported"]) > curriculum_score(
        bad, profile=PROFILES["supported"]
    )


def test_each_positive_support_uses_progress_and_only_zero_support_uses_final():
    cfg = load_config(CONFIG)
    args = SimpleNamespace(
        device="cuda:0",
        seed=42,
        phases=[0],
        cpu_diagnostic=False,
        smoke=False,
        stage_iterations=200,
    )
    stages = choose_stages([], cfg)
    for stage in stages:
        final = stage["balance_support_scale"] == 0
        profile = stage["promotion_profile"]
        assert profile == PROFILES["final" if final else "supported"]
        cmd = command(args, cfg, Path("/tmp/source/best.pt"), Path("/tmp/new"), stage)
        assert json.loads(cmd[cmd.index("--stage-promotion") + 1]) == profile
        assert ("--stage-require-road-speed" in cmd) == final
        assert "--combined-evaluation" in cmd
        assert float(cmd[cmd.index("--load-scale") + 1]) == 1


@pytest.mark.parametrize(
    "key,value",
    [
        ("min_net_crank_turns", 7.99),
        ("min_tail_speed_fraction", 0.89),
        ("min_pass_fraction", 0.99),
        ("require_full_speed", False),
    ],
)
def test_final_profile_rejects_accidentally_relaxed_configuration(key, value):
    profile = PROFILES["final"] | {key: value}
    with pytest.raises(ValueError, match="strict"):
        validate_promotion_profile(profile)


def test_progress_console_and_gate_match_and_full_speed_remains_visible(capsys):
    import math

    rows = []
    # Slow startup, then last 5s in band for 65.6%; total 7.85 turns.
    for i in range(1000):
        rows.append(
            {
                "crank_before_rad": i * 7.85 * 2 * math.pi / 1000,
                "crank_after_rad": (i + 1) * 7.85 * 2 * math.pi / 1000,
                "crank_speed_rad_s": 2.5,
                "motor_torque_Nm": 0,
                "hand_region": [1.0, 1.0],
                "correct_foot_loaded_fraction": [1.0, 1.0],
                "hand_opposed_substep_fraction": [1.0, 1.0],
                "max_foot_position_error_m": [0.01, 0.01],
                "max_each_unloaded_s": [0.0, 0.0],
                "contact_constraint_failure": False,
                "terminated": False,
                "forward_speed_mps": 2.0 if i >= 836 else 1.4,
            }
        )
    cfg = {
        "speed_objective": {
            "target_mps": 2,
            "reward_sigma_mps": 0.75,
            "minimum_mps": 1.5,
            "maximum_mps": 2.5,
            "startup_grace_seconds": 4,
            "success_fraction": 0.9,
            "success_fraction_after_grace": 0.85,
            "success_tail_seconds": 5,
        }
    }
    metrics = road_startup_metrics(rows, cfg, 0.02, 1000)
    kwargs = {
        "dt": 0.02,
        "max_steps": 1000,
        "settings": PedalingMpcSettings(),
        "backend": "gpu",
        "finished": True,
        "road_metrics": metrics,
        "objective": cfg["speed_objective"],
    }
    strict = episode_report(rows, **kwargs)
    progress = episode_report(rows, **kwargs, promotion_profile=PROFILES["supported"])
    assert not strict["passed"] and progress["passed"]
    assert progress["required_net_crank_turns"] == 7.0
    assert progress["criteria"]["speed_after_grace"]["status"] == "observe"
    print_episode_report(progress, 0, 42, detailed=True)
    text = capsys.readouterr().out
    assert "观察项，不影响晋级" in text and ">= 50%" in text
    assert strict["criteria"]["tail_speed"]["requirement"].endswith(">= 90%")
