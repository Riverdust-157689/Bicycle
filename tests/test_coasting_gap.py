"""Passive structure, actual friction response, and saved-state provenance."""

import json

import mujoco
import numpy as np
import pytest

from bicycle_sim.cli.audit_coasting import build_coast_bench, run_coast
from bicycle_sim.cli.audit_coasting_gap import (
    audit_recorded_state,
    configure_solver_candidate,
    run_structure_bench,
)

MASS = 43.3942352


def test_contact_structure_changes_coast_without_changing_mass_friction_or_driving():
    rigid = build_coast_bench(mass_kg=MASS, rolling_m=0.00405)
    contact = build_coast_bench(
        mass_kg=MASS, rolling_m=0.00405, guided=False, separate_ballast=True
    )
    assert rigid.body_mass.sum() == pytest.approx(contact.body_mass.sum())
    np.testing.assert_array_equal(rigid.pair_friction, contact.pair_friction)
    assert np.count_nonzero(contact.actuator_gainprm) == 0
    old = run_structure_bench(rigid, seconds=10)
    new = run_structure_bench(contact, seconds=10)
    assert old["speed_at_10s_mps"] < 0.6
    assert new["speed_at_10s_mps"] > 1.35
    assert old["maximum_sampled_passive_actuator_power_W"] <= 1e-9
    assert new["maximum_sampled_passive_actuator_power_W"] <= 1e-9
    at_one = next(s for s in new["samples"] if s["time_s"] == 1)
    old_one = next(s for s in old["samples"] if s["time_s"] == 1)
    assert at_one["wheel_normal_load_N"] == pytest.approx(MASS * 9.81, rel=0.02)
    assert at_one["rolling_capacity_ratio"] < 0.5
    assert old_one["rolling_capacity_ratio"] > 0.9
    assert at_one["constraint_R"] > old_one["constraint_R"] * 5
    assert old["solver_warnings"] == new["solver_warnings"] == 0


def test_diagnostic_impedance_changes_actual_drag_without_changing_nominal_friction():
    soft = build_coast_bench(mass_kg=MASS, rolling_m=0.00405, guided=False, separate_ballast=True)
    hard = build_coast_bench(mass_kg=MASS, rolling_m=0.00405, guided=False, separate_ballast=True)
    hard.opt.impratio = 10
    np.testing.assert_array_equal(soft.pair_friction, hard.pair_friction)
    softer = run_structure_bench(soft, seconds=10)
    harder = run_structure_bench(hard, seconds=10)
    assert softer["speed_at_10s_mps"] - harder["speed_at_10s_mps"] > 0.7
    assert harder["maximum_sampled_passive_actuator_power_W"] <= 1e-9


def test_saved_gpu_states_are_only_reconstructed_without_advancing_physics(tmp_path, monkeypatch):
    model = build_coast_bench(mass_kg=MASS, rolling_m=0.00405, guided=False)
    mujoco.mj_saveLastXML(str(tmp_path / "scene.xml"), model)
    (tmp_path / "run.json").write_text(json.dumps({"backend": "synthetic GPU state fixture"}))
    q = np.tile(model.qpos0, (3, 1))
    q[:, 0] = [0, 0.04, 0.08]
    v = np.zeros((3, model.nv))
    v[:, 0] = 2
    for side in ("rear", "front"):
        v[:, model.joint(f"{side}_wheel_spin").dofadr[0]] = 2 / 0.27
    np.savez(
        tmp_path / "cohort_trajectory.npz",
        qpos=q[:, None],
        qvel=v[:, None],
        time_s=np.array([0, 0.02, 0.04])[:, None],
        speed_mps=np.full((3, 1), 2.0),
        motor_power_W=np.zeros((3, 1)),
        valid_first_episode=np.ones((3, 1), dtype=bool),
    )

    def forbidden_step(*args, **kwargs):
        pytest.fail("Saved-state audit must never step native physics")

    monkeypatch.setattr(mujoco, "mj_step", forbidden_step)
    report = audit_recorded_state(tmp_path, 0)
    assert report["maximum_forward_speed_reconstruction_error_mps"] < 1e-10
    assert report["median_position_difference_speed_error_mps"] < 1e-10
    assert report["horizontal_path_length_m"] == pytest.approx(0.08)
    assert report["snapshots"]["10"] is None
    assert "no CPU stepping" in report["provenance"]


@pytest.mark.parametrize("cone,friction_time", [("pyramidal", None), ("elliptic", 0.005)])
def test_structural_contact_coast_matches_warp_cpu(monkeypatch, cone, friction_time):
    import warp as wp
    from mujoco_warp._src import collision_convex, collision_flex

    monkeypatch.setattr(wp.config, "kernel_cache_dir", "/tmp/bicycle-warp-cache")
    monkeypatch.setattr(collision_convex, "MJ_MAX_EPAHORIZON", 24)
    monkeypatch.setattr(collision_flex, "MJ_MAX_EPAHORIZON", 24)
    native_model = build_coast_bench(
        mass_kg=MASS, rolling_m=0.00405, guided=False, separate_ballast=True
    )
    warp_model = build_coast_bench(
        mass_kg=MASS, rolling_m=0.00405, guided=False, separate_ballast=True
    )
    for model in (native_model, warp_model):
        configure_solver_candidate(model, cone=cone, friction_time=friction_time)
    seconds = 10 if cone == "elliptic" else 0.2
    native = run_structure_bench(native_model, seconds=seconds)
    with wp.ScopedDevice("cpu"):
        warp = run_structure_bench(warp_model, seconds=seconds, backend="warp", device="cpu")
    if cone == "elliptic":
        # The stiff candidate has different initial vertical/contact transients
        # in native double vs Warp float32; compare the coast-down after settling.
        # Do not claim pointwise short-trajectory equivalence for this candidate.
        native_speed = np.array([s["speed_mps"] for s in native["samples"]])
        warp_speed = np.array([s["speed_mps"] for s in warp["samples"]])
        time = np.array([s["time_s"] for s in native["samples"]])
        # Verify physical coast-down: terminal speed and distance over 10 s,
        # rather than the phase of the transient vertical oscillations.
        assert abs(native_speed[-1] - warp_speed[-1]) < 0.003
        assert abs(np.trapezoid(native_speed - warp_speed, time)) < 0.05
        assert warp["speed_at_10s_mps"] < 0.55
    else:
        np.testing.assert_allclose(
            [s["speed_mps"] for s in native["samples"]],
            [s["speed_mps"] for s in warp["samples"]],
            atol=2e-5,
        )
    assert all(s["constraint_R"] is None for s in warp["samples"])
    assert warp["maximum_sampled_passive_actuator_power_W"] <= 1e-9


def test_elliptic_wheel_response_restores_drag_without_hardening_normal_contact():
    original = build_coast_bench(
        mass_kg=MASS, rolling_m=0.00405, guided=False, separate_ballast=True
    )
    candidate = build_coast_bench(
        mass_kg=MASS, rolling_m=0.00405, guided=False, separate_ballast=True
    )
    configure_solver_candidate(candidate, cone="elliptic", friction_time=0.005)
    assert candidate.opt.impratio == original.opt.impratio == 1
    np.testing.assert_array_equal(candidate.pair_friction, original.pair_friction)
    np.testing.assert_array_equal(candidate.pair_solref, original.pair_solref)
    np.testing.assert_array_equal(candidate.pair_solimp, original.pair_solimp)
    coarse = run_structure_bench(candidate)
    fine = build_coast_bench(
        mass_kg=MASS, rolling_m=0.00405, guided=False, separate_ballast=True, dt=0.001
    )
    configure_solver_candidate(fine, cone="elliptic", friction_time=0.005)
    refined = run_structure_bench(fine)
    assert coarse["speed_at_10s_mps"] < 0.55
    assert coarse["speed_at_20s_mps"] < 0.02
    assert abs(coarse["speed_at_10s_mps"] - refined["speed_at_10s_mps"]) < 0.02
    assert coarse["maximum_sampled_passive_actuator_power_W"] <= 1e-9
    assert coarse["solver_warnings"] == refined["solver_warnings"] == 0


def test_elliptic_candidate_is_passive_in_air_at_rest_and_drivable():
    def model(**kwargs):
        m = build_coast_bench(mass_kg=MASS, rolling_m=0.00405, **kwargs)
        configure_solver_candidate(m, cone="elliptic", friction_time=0.005)
        return m

    rest = run_coast(model(), speed=0, seconds=2)
    airborne = run_coast(model(airborne=True), seconds=2)
    reverse = run_coast(model(), speed=-2)
    driven = run_coast(model(), torque_nm=4)
    assert abs(rest["distance_m"]) < 1e-6
    assert airborne["samples"][-1]["speed_mps"] == pytest.approx(2, abs=1e-8)
    assert airborne["contact_work_J"] == 0
    assert abs(reverse["speed_at_20s_mps"]) < 0.05
    assert driven["speed_at_20s_mps"] > 2
    assert driven["maximum_clutch_power_W"] <= 1e-8
