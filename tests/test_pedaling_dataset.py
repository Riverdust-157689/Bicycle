"""Fresh initial states, recovery coverage and physical control contracts."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bicycle_sim.control.pedaling_dataset import (
    build_start,
    export_fresh,
    install_start,
    qualify_fresh,
    recovery_index,
    validate_suite,
)
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.rl.rider_model import build_rider_model


@pytest.fixture(scope="module")
def built():
    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())
    return cfg, build_rider_model(cfg)


@pytest.mark.parametrize("phase", [0, 45, 90, 135, 180, 225, 270, 315])
def test_multiphase_start_matches_foot_and_pedal_and_preserves_grasp(built, phase):
    cfg, model = built
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv

    q, ctrl, report = build_start(model, phase, 0.02)
    env = NativePedalingIlEnv(cfg, model)
    install_start(env, q, ctrl, "native")
    assert report["max_penetration_m"] < 0.0015
    assert float(env.v.abs().max()) == 0
    assert abs(float(env.q[0, env.crank_q]) - np.deg2rad(phase)) < 1e-6
    np.testing.assert_allclose(env.leg_target[0], q[model[3]["leg_q"]], atol=1e-7)
    assert env.observe().shape == (1, 207)
    assert torch.all(env.previous == 0)
    geom = env.contact_geometry.measure(
        env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
    )
    assert float(geom["foot_position_error_m"].max()) < 0.01
    assert torch.all(geom["hand_region"] >= 1 - 1e-6)


def rows(reverse_prefix=False):
    result = []
    phase = 0.0
    for i in range(250):
        speed = -0.2 if reverse_prefix and i < 10 else 2.0
        after = phase + speed * 0.02
        result.append(
            {
                "crank_before_rad": phase,
                "crank_after_rad": after,
                "crank_speed_rad_s": speed,
                "correct_foot_work_J": np.ones(2) * 0.01,
                "max_foot_position_error_m": np.zeros(2),
                "correct_foot_loaded_fraction": np.ones(2),
                "hand_opposed_substep_fraction": np.ones(2),
                "motor_torque_Nm": 0.0,
                "hand_region": np.ones(2),
                "terminated": False,
                "truncated": False,
                "contact_constraint_failure": False,
            }
        )
        phase = after
    return result


def test_reverse_prefix_is_allowed_but_requires_one_point_five_net_turns_after_recovery():
    r = rows(True)
    s = PedalingMpcSettings()
    assert recovery_index(r, 0.02) == 10
    assert qualify_fresh(r, s, 0.02, "gpu")["qualified_demonstration"]
    short = qualify_fresh(r[:200], s, 0.02, "gpu")
    assert "post_recovery_net_turns" in short["failed_gates"]
    assert not qualify_fresh(r, s, 0.02, "native")["qualified_demonstration"]
    r[2]["contact_constraint_failure"] = True
    assert "contact_constraints" in qualify_fresh(r, s, 0.02, "gpu")["failed_gates"]


def test_back_and_forth_motion_does_not_count_as_forward_turns():
    r = rows()
    for i, row in enumerate(r):
        row["crank_before_rad"] = 0.1 if i % 2 else 0.0
        row["crank_after_rad"] = 0.0 if i % 2 else 0.1
        row["crank_speed_rad_s"] = -5.0 if i % 2 else 5.0
    assert not qualify_fresh(r, PedalingMpcSettings(), 0.02, "gpu")["qualified_demonstration"]


def test_late_reverse_resets_recovery_and_retired_work_is_ignored():
    r = rows()
    r[150]["crank_speed_rad_s"] = -0.2
    assert recovery_index(r, 0.02) == 151
    assert not qualify_fresh(r, PedalingMpcSettings(), 0.02, "gpu")["qualified_demonstration"]
    r = rows()
    for row in r:
        row["correct_foot_work_J"] = np.array([0.1, -0.01])
    result = qualify_fresh(r, PedalingMpcSettings(), 0.02, "gpu")
    assert result["qualified_demonstration"]
    assert not result["work_is_acceptance_gate"]


def test_suite_validation_rejects_duplicate_roots_and_invalid_recipe():
    suite = json.loads(Path("configs/planning/d_pedaling_fresh_dataset.json").read_text())
    validate_suite(suite)
    for key, value in [
        ("phases_deg", [0, 360]),
        ("pitch_offsets_rad", [0, 0]),
        ("min_post_recovery_turns", 1.4),
        ("category_weights", {"startup": 1.0}),
    ]:
        bad = copy.deepcopy(suite)
        bad[key] = value
        with pytest.raises(ValueError):
            validate_suite(bad)


def test_family_leakage_is_rejected_before_exporting_files(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "fresh_dataset": True,
                "old_demonstrations_used": False,
                "branches": [{"split": s, "family": "same-root"} for s in ["train", "validation"]],
            }
        )
    )
    (tmp_path / "run.json").write_text(json.dumps({"environment": {}}))
    with pytest.raises(ValueError, match="family leaked"):
        export_fresh(tmp_path)
    assert not list(tmp_path.glob("*_labels.npz"))


def test_neighborhood_preparation_uses_physics_and_never_exports_perturbation_labels(
    built, tmp_path
):
    from types import SimpleNamespace

    from bicycle_sim.cli.collect_pedaling_dataset import prepare_recovery
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.control.pedaling_snapshot import capture_boundary

    cfg, model = built
    env = NativePedalingIlEnv(cfg, model)
    q, ctrl, _ = build_start(model, 45)
    install_start(env, q, ctrl, "native")
    monitor = PedalingContactMonitor(1, "cpu", PedalingMpcSettings())
    initial = capture_boundary(env, monitor, "native")
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "run.json").write_text(
        json.dumps({"environment": cfg, "backend": "native_cpu_il_rollout"})
    )
    _safe, after = prepare_recovery(
        tmp_path / "neighborhood_preparation",
        env,
        SimpleNamespace(execution_contacts=monitor),
        initial,
        "neighborhood",
        "native",
        0.1,
    )
    report = json.loads((tmp_path / "neighborhood_preparation/results.json").read_text())
    assert not report["is_expert_demonstration"]
    assert not report["external_wrench_used"] and not report["velocities_edited"]
    assert int(env.length[0]) > 0
    assert not (tmp_path / "neighborhood_preparation/transitions.npz").exists()
    assert float(env.sim.data.qfrc_applied.abs().max()) == 0
    assert after["integration_state"].shape == initial["integration_state"].shape


def test_export_has_explicit_category_mass_and_rejects_changed_labels(tmp_path):
    import hashlib
    from dataclasses import asdict

    suite = json.loads(Path("configs/planning/d_pedaling_fresh_dataset.json").read_text())
    manifest = {
        "fresh_dataset": True,
        "old_demonstrations_used": False,
        "branches": [],
        "category_weights": suite["category_weights"],
        "requested_categories": ["startup"] + suite["recovery_categories"],
        "leg_limits_rad": [[-1, 1]] * 12,
        "dt": 0.02,
        "min_turns": 1.5,
        "planner": asdict(PedalingMpcSettings()),
    }
    cfg = {"direct_leg_target_rate_rad_s": 2.5}
    (tmp_path / "run.json").write_text(
        json.dumps({"environment": cfg, "backend": "mjlab/MuJoCo-Warp"})
    )
    for i, (split, category) in enumerate(
        [("train", "startup"), ("train", "neighborhood"), ("validation", "startup")]
    ):
        folder = tmp_path / f"root{i}"
        folder.mkdir()
        r = rows()
        n = len(r)
        arrays = {k: np.array([v[k] for v in r]) for k in r[0]}
        arrays.update(
            observations=np.zeros((n, 207), np.float32),
            next_observations=np.zeros((n, 207), np.float32),
            actions=np.zeros((n, 35), np.float32),
            leg_target_before=np.zeros((n, 12), np.float32),
            leg_target_after=np.zeros((n, 12), np.float32),
            step=np.arange(n),
        )
        np.savez_compressed(folder / "transitions.npz", **arrays)
        (folder / "clone_check.json").write_text(json.dumps({"passed": True}))
        manifest["branches"].append(
            {
                "id": f"root{i}",
                "family": f"root{i}",
                "split": split,
                "category": category,
                "path": f"root{i}",
                "report": {"qualified_demonstration": True},
                "sha256": hashlib.sha256((folder / "transitions.npz").read_bytes()).hexdigest(),
            }
        )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    report = export_fresh(tmp_path)
    assert not report["ready_for_training"]  # low/reverse coverage was not supplied
    with np.load(tmp_path / "train_labels.npz") as a:
        assert a["observations"].shape == (500, 207)
        assert np.isclose(a["sampling_weight"][:250].sum(), 0.5 / 0.8)
        assert np.isclose(a["sampling_weight"][250:].sum(), 0.3 / 0.8)
    (tmp_path / "root0/transitions.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        export_fresh(tmp_path)


def test_paused_curation_keeps_root_split_and_excludes_unindexed_qualified_fragment(tmp_path):
    import hashlib
    from dataclasses import asdict

    from bicycle_sim.cli.curate_pedaling_dataset import curate
    from bicycle_sim.control.pedaling_snapshot import configuration_digest

    source = tmp_path / "source"
    source.mkdir()
    cfg = {"direct_leg_target_rate_rad_s": 2.5}
    manifest = {
        "fresh_dataset": True,
        "old_demonstrations_used": False,
        "finished": False,
        "branches": [],
        "dt": 0.02,
        "leg_limits_rad": [[-1, 1]] * 12,
        "min_turns": 1.5,
        "planner": asdict(PedalingMpcSettings()),
        "category_weights": {"startup": 1.0},
    }
    (source / "run.json").write_text(
        json.dumps({"environment": cfg, "backend": "mjlab/MuJoCo-Warp"})
    )
    r = rows()
    n = len(r)
    data = {k: np.array([v[k] for v in r]) for k in r[0]}
    obs = np.zeros((n, 207), np.float32)
    obs[:, 99] = 2 / 15
    data.update(
        observations=obs,
        next_observations=obs.copy(),
        actions=np.zeros((n, 35), np.float32),
        leg_target_before=np.zeros((n, 12), np.float32),
        leg_target_after=np.zeros((n, 12), np.float32),
        step=np.arange(n),
    )
    for i in range(3):
        branch = source / f"start{i:03d}" / "startup"
        branch.mkdir(parents=True)
        np.savez_compressed(branch / "transitions.npz", **data)
        (branch / "clone_check.json").write_text(json.dumps({"passed": True}))
        (branch / "results.json").write_text(
            json.dumps(qualify_fresh(r, PedalingMpcSettings(), 0.02, "gpu"))
        )
        for name, o in [("start_state", obs[0]), ("stopped_state", obs[-1])]:
            np.savez_compressed(
                branch / f"{name}.npz",
                backend=np.array("gpu"),
                configuration_digest=np.array(configuration_digest(cfg)),
                model_fingerprint=np.array("synthetic_contract_test"),
                integration_state=np.zeros(605, np.float32),
                observation=o[None],
                controller_leg_target=np.zeros((1, 12), np.float32),
                controller_previous=np.zeros((1, 35), np.float32),
            )
        np.savez_compressed(
            branch / "trajectory.npz", qpos=np.zeros((n + 1, 63)), action=np.zeros((n + 1, 35))
        )
        if i < 2:
            manifest["branches"].append(
                {
                    "id": f"start{i:03d}/startup",
                    "path": f"start{i:03d}/startup",
                    "family": f"start{i:03d}",
                    "category": "startup",
                    "split": "train" if i == 0 else "validation",
                    "report": qualify_fresh(r, PedalingMpcSettings(), 0.02, "gpu"),
                    "sha256": hashlib.sha256((branch / "transitions.npz").read_bytes()).hexdigest(),
                    "start_state_sha256": hashlib.sha256(
                        (branch / "start_state.npz").read_bytes()
                    ).hexdigest(),
                }
            )
    (source / "manifest.json").write_text(json.dumps(manifest))
    before = (source / "manifest.json").read_bytes()
    output = tmp_path / "curated"
    report = curate(source, output)
    assert report["inventory_counts"] == {"verified_expert": 2, "interrupted_unindexed": 1}
    assert len(report["verified_branches"]) == 2
    assert not report["ready_for_full_recipe_training"]
    with np.load(output / "train_labels.npz") as a:
        assert len(a["actions"]) == n
        np.testing.assert_allclose(a["sampling_weight"].sum(), 1.0)
    assert (source / "manifest.json").read_bytes() == before
