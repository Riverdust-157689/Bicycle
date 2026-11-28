"""Transient contact faults may recover; physical failure and original gates remain distinct."""

import math

import pytest
import torch

from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.rl.pedaling_dppo_rollout import contact_termination
from bicycle_sim.rl.pedaling_load_curriculum import stage_gate
from bicycle_sim.rl.pedaling_recovery import contact_recovery_report, episode_termination_report


@pytest.mark.parametrize("enabled", [True, False])
def test_contact_continuation_preserves_physical_failure_and_episode_timeout(enabled):
    reward = torch.full((4,), 3.0)
    physical = torch.tensor([False, True, False, False])
    timeout = torch.tensor([False, False, True, True])
    contact = torch.tensor([True, True, True, False])
    new_reward, terminated, truncated = contact_termination(
        reward, physical, timeout, contact, 24, enabled=enabled
    )
    torch.testing.assert_close(new_reward, torch.tensor([-21.0, 3, -21, 3]) if enabled else reward)
    assert terminated.tolist() == ([True, True, True, False] if enabled else physical.tolist())
    assert truncated.tolist() == ([False, False, False, True] if enabled else timeout.tolist())
    assert physical.tolist() == [False, True, False, False]


def row(index, **changes):
    return {
        "crank_after_rad": index * 0.1,
        "max_foot_position_error_m": [0.01, 0.01],
        "max_both_unloaded_s": 0.0,
        "max_each_unloaded_s": [0.0, 0.0],
        "max_hand_ungrasped_s": [0.0, 0.0],
        "correct_foot_loaded_fraction": [1.0, 1.0],
        "hand_opposed_substep_fraction": [1.0, 1.0],
        "hand_region": [1.0, 1.0],
        "forward_speed_mps": 2.0,
        "terminated": False,
        # Deliberately latched forever: this must NOT prevent recovery detection.
        "contact_constraint_failure": True,
        **changes,
    }


def report(rows):
    return contact_recovery_report(rows, PedalingMpcSettings(), 0.02)


def test_no_violation_is_not_counted_as_recovery():
    result = report([row(i) for i in range(30)])
    assert result["contact_violation_events"] == result["recovered_events"] == 0


def test_recovery_requires_half_second_despite_latched_failure_and_measures_pedaling():
    rows = [row(0, max_foot_position_error_m=[0.01, 0.061])]
    rows += [row(i) for i in range(1, 81)]
    assert report(rows[:25])["recovered_events"] == 0
    result = report(rows)
    assert result["recovered_events"] == result["contact_violation_events"] == 1
    event = result["events"][0]
    assert event["first_violation_time_s"] == pytest.approx(0.02)
    assert event["stable_contact_start_time_s"] == pytest.approx(0.02)
    assert event["recovery_confirmed_time_s"] == pytest.approx(0.52)
    assert event["following_observed_seconds"] == pytest.approx(1)
    assert event["following_net_crank_turns"] == pytest.approx(5 / (2 * math.pi))


@pytest.mark.parametrize(
    "interruption",
    [
        {"correct_foot_loaded_fraction": [1.0, 0.0]},
        {"hand_opposed_substep_fraction": [0.4, 1.0]},
        {"hand_region": [0.9, 1.0]},
        {"max_foot_position_error_m": [0.07, 0.0]},
    ],
)
def test_intermittent_contact_cannot_satisfy_continuous_recovery(interruption):
    rows = [row(0, max_foot_position_error_m=[0.07, 0.0])]
    rows += [row(i) for i in range(1, 40)]
    rows[20] = row(20, **interruption)
    result = report(rows)
    assert result["contact_violation_events"] == result["unrecovered_events"] == 1
    assert result["recovered_events"] == 0


def test_a_later_violation_creates_a_second_event_and_physical_failure_stays_unrecovered():
    rows = [row(i) for i in range(55)]
    rows[0] = row(0, max_foot_position_error_m=[0.07, 0])
    rows[30] = row(30, max_each_unloaded_s=[0.31, 0])
    rows[-1] = row(54, terminated=True)
    result = report(rows)
    assert result["contact_violation_events"] == 2
    assert result["recovered_events"] == result["unrecovered_events"] == 1


def test_contact_restoration_does_not_claim_pedaling_when_crank_is_stopped():
    rows = [row(i, crank_after_rad=0.0) for i in range(81)]
    rows[0]["max_foot_position_error_m"] = [0.07, 0]
    result = report(rows)
    assert result["recovered_events"] == 1
    assert result["events"][0]["following_net_crank_turns"] == 0
    assert result["definition"]["restored_contact_is_not_proof_of_sustained_pedaling"]


def test_diagnostic_rollouts_cannot_promote_curriculum():
    with pytest.raises(ValueError, match="diagnostics"):
        stage_gate({"diagnostic_only": True})


def test_contact_threshold_then_observed_physical_fall_are_separately_reported():
    rows = [row(i, roll_rad=0.1, roll_rate_rad_s=1.0, tilt_rad=0.1) for i in range(10)]
    for r in rows[:2]:
        r["contact_constraint_failure"] = False
    rows[-1].update(
        terminated=True,
        physical_terminated=True,
        tilt_failure=True,
        ground_failure=False,
        rider_failure=False,
        physical_failure_reasons_recorded=True,
    )
    report = episode_termination_report(rows, 0.02)
    assert report["first_contact_failure_time_s"] == pytest.approx(0.06)
    assert report["physical_failure_time_s"] == pytest.approx(0.20)
    assert report["observed_seconds_after_contact_failure"] == pytest.approx(0.14)
    assert report["physical_failure_reasons"] == ["tilt_failure"]
    assert report["end_reason"] == "physical_failure"


def test_original_contact_cutoff_is_not_reported_as_a_physical_fall():
    rows = [row(0, terminated=True, physical_terminated=False)]
    report = episode_termination_report(rows, 0.02)
    assert report["end_reason"] == "contact_cutoff"
    assert report["physical_failure_time_s"] is None
    assert report["observed_seconds_after_contact_failure"] == 0


def test_unobserved_future_is_not_assumed_to_be_a_fall():
    rows = [row(i, contact_constraint_failure=False) for i in range(10)]
    report = episode_termination_report(rows, 0.02)
    assert report["end_reason"] == "observation_ended"
    assert report["physical_failure_time_s"] is None
    rows[-1]["truncated"] = True
    assert episode_termination_report(rows, 0.02)["end_reason"] == "time_limit"
