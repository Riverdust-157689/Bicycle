"""Formal eight-turn road gates, provisional progress and readable diagnostics."""

import math

import numpy as np
import pytest

from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.rl.pedaling_dppo_evaluation import road_startup_metrics
from bicycle_sim.rl.pedaling_evaluation_report import (
    crank_turn_bins,
    episode_report,
    print_episode_report,
    training_console_row,
)

OBJECTIVE = {
    "target_mps": 2.0,
    "minimum_mps": 1.5,
    "maximum_mps": 2.5,
    "reward_sigma_mps": 0.75,
    "startup_grace_seconds": 4.0,
    "success_tail_seconds": 5.0,
    "success_fraction": 0.9,
}


def rows(turns=8.0):
    # Last 5s only 0.5 turns, while staying forward; no tail-crank requirement.
    phase = np.r_[
        np.linspace(0, (turns - 0.5) * 2 * math.pi, 751),
        np.linspace((turns - 0.5) * 2 * math.pi, turns * 2 * math.pi, 251)[1:],
    ]
    return [
        {
            "crank_before_rad": float(phase[i]),
            "crank_after_rad": float(phase[i + 1]),
            "crank_speed_rad_s": float((phase[i + 1] - phase[i]) / 0.02),
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "max_foot_position_error_m": [0.01, 0.02],
            "motor_torque_Nm": 0.0,
            "hand_region": np.ones(2),
            "terminated": False,
            "contact_constraint_failure": False,
            "forward_speed_mps": 2.0,
        }
        for i in range(1000)
    ]


def report(data, finished=True):
    return episode_report(
        data,
        dt=0.02,
        max_steps=1000,
        settings=PedalingMpcSettings(),
        backend="gpu",
        finished=finished,
        road_metrics=road_startup_metrics(data, {"speed_objective": OBJECTIVE}, 0.02, 1000),
        objective=OBJECTIVE,
    )


def test_complete_20s_and_target_speed_are_insufficient_below_eight_net_turns():
    bad = report(rows(7.999))
    assert not bad["passed"]
    assert bad["criteria"]["net_crank_turns"]["status"] == "not_met"
    assert bad["criteria"]["tail_speed"]["status"] == "met"
    assert report(rows(8))["passed"]


def test_no_tail_crank_turn_requirement_is_added():
    data = rows()
    assert (data[-1]["crank_after_rad"] - data[750]["crank_before_rad"]) / (
        2 * math.pi
    ) == pytest.approx(0.5)
    good = report(data)
    assert good["passed"]
    assert "tail_speed" in good["criteria"]
    assert not any("tail" in k and "speed" not in k for k in good["criteria"])


def test_partial_progress_is_pending_and_contact_failure_explains_early_stop(capsys):
    partial = report(rows()[:100], finished=False)
    assert not partial["passed"] and partial["provisional"]
    assert partial["criteria"]["full_horizon"]["status"] == "pending"
    assert partial["criteria"]["tail_speed"]["status"] == "pending"
    print_episode_report(partial, 0, 42)
    text = capsys.readouterr().out
    assert "当前值非最终验收" in text and "曲柄净转=" in text and "/8圈" in text
    data = rows()[:200]
    data[-1].update(terminated=True, contact_constraint_failure=True)
    bad = report(data)
    assert bad["criteria"]["contact_constraints"]["status"] == "not_met"
    assert bad["criteria"]["full_horizon"]["status"] == "not_met"
    print_episode_report(bad, 0, 42, detailed=True)
    text = capsys.readouterr().out
    assert "[未满足]" in text and "实际=" in text and "要求=" in text


def test_training_console_bins_boundaries_and_keeps_episode_arrays_on_disk():
    values = [-0.1, 0, 1.999, 2, 4.999, 5, 7.999, 8, 9]
    bins = crank_turn_bins(values)
    assert bins == {"<2圈": 3, "2～<5圈": 2, "5～<8圈": 2, "≥8圈": 2}
    assert crank_turn_bins([]) == {"<2圈": 0, "2～<5圈": 0, "5～<8圈": 0, "≥8圈": 0}
    row = {
        "iteration": 1,
        "episodes": [{"net_crank_turns": v} for v in values],
        "rollout_episode_summary": {"actual_net_crank_turns": values, "net_crank_turns_bins": bins},
    }
    console = training_console_row(row)
    assert "actual_net_crank_turns" not in console["rollout_episode_summary"]
    assert "episodes" not in console
    assert console["rollout_episode_summary"]["net_crank_turns_bins"] == bins
    assert row["rollout_episode_summary"]["actual_net_crank_turns"] is values
    assert len(row["episodes"]) == len(values)


def test_post_startup_85_percent_is_independent_of_90_percent_tail(capsys):
    import torch

    from bicycle_sim.rl.riding_speed import EpisodeSpeedMetrics, road_speed_objective

    objective = road_speed_objective(OBJECTIVE) | {"low_speed_penalty_weight": 0.0}
    for bad_startup_steps, bad_tail_steps, expected in [
        (83, 0, True),
        (120, 0, True),
        (121, 0, False),
        (0, 26, False),
    ]:
        data = rows()
        online = EpisodeSpeedMetrics(1, 1000, 0.02, objective, "cpu")
        for i, row in enumerate(data, start=1):
            if 200 < i <= 200 + bad_startup_steps or i > 1000 - bad_tail_steps:
                row["forward_speed_mps"] = 1.4
            result = online.update(
                torch.tensor([row["forward_speed_mps"]]),
                torch.tensor([i]),
                torch.tensor([i == 1000]),
            )
        metrics = road_startup_metrics(data, {"speed_objective": objective}, 0.02, 1000)
        report = episode_report(
            data,
            dt=0.02,
            max_steps=1000,
            settings=PedalingMpcSettings(),
            backend="gpu",
            finished=True,
            road_metrics=metrics,
            objective=objective,
        )
        assert metrics["speed_qualified"] == expected
        assert result["speed_qualified_success"].item() == expected
        assert report["passed"] == expected
        assert "85%" in report["criteria"]["speed_after_grace"]["requirement"]
        assert "90%" in report["criteria"]["tail_speed"]["requirement"]
        if bad_startup_steps == 83:
            assert metrics["speed_in_band_fraction_after_grace"] == pytest.approx(0.89625)
            print_episode_report(report, 0, 42, detailed=True)
            assert "[满足] 起步宽限后车速达标比例: 实际=89.6%" in capsys.readouterr().out
