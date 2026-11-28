"""Pure-startup collection acceptance and fresh-only IL contracts."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.control.pedaling_startup import (
    PHASES_DEG,
    PROTOCOL,
    load_startup_dataset,
    qualify_startup,
)


def rows():
    # Exactly two net turns, despite negative work from the right foot.
    return [
        {
            "crank_before_rad": i * 4 * math.pi / 100,
            "crank_after_rad": (i + 1) * 4 * math.pi / 100,
            "crank_speed_rad_s": 2.0,
            "correct_foot_work_J": np.array([0.1, -0.05]),
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "max_foot_position_error_m": np.zeros(2),
            "hand_region": np.ones(2),
            "motor_torque_Nm": 0.0,
            "terminated": False,
            "contact_constraint_failure": False,
        }
        for i in range(100)
    ]


def test_two_turns_do_not_require_positive_work_from_each_leg_or_extra_recovery_turns():
    report = qualify_startup(rows(), PedalingMpcSettings(), 0.02, "gpu")
    assert report["target_reached"] and report["qualified_demonstration"]
    assert "each_correct_foot_work_J" not in report
    assert not report["work_is_acceptance_gate"]


def test_saved_numpy_transitions_produce_json_native_quality_reports():
    data = rows()
    saved = {key: np.asarray([r[key] for r in data]) for key in data[0]}
    restored = [{key: value[i] for key, value in saved.items()} for i in range(len(data))]
    report = qualify_startup(restored, PedalingMpcSettings(), 0.02, "gpu")
    result = json.loads(json.dumps(report, allow_nan=False))
    assert result["target_reached"] is True
    assert result["qualified_demonstration"] is True


@pytest.mark.parametrize(
    "problem", ["contact", "hand", "motor", "wrong_surface", "reverse", "native"]
)
def test_acceptance_retains_physics_and_contact_requirements(problem):
    data = rows()
    if problem == "contact":
        data[7]["contact_constraint_failure"] = True
    elif problem == "hand":
        data[7]["hand_region"] = np.zeros(2)
    elif problem == "motor":
        data[7]["motor_torque_Nm"] = 1.0
    elif problem == "wrong_surface":
        for r in data:
            r["correct_foot_loaded_fraction"] = np.zeros(2)
    elif problem == "reverse":
        for r in data:
            r["crank_speed_rad_s"] = -1.0
    report = qualify_startup(
        data, PedalingMpcSettings(), 0.02, "native" if problem == "native" else "gpu"
    )
    assert report["target_reached"]  # Stop anyway: do not spend more to chase gates.
    assert not report["qualified_demonstration"]


def test_oscillation_does_not_count_as_two_circles():
    data = rows()
    for i, r in enumerate(data):
        r["crank_before_rad"] = (i % 2) * 0.5
        r["crank_after_rad"] = (1 - i % 2) * 0.5
    report = qualify_startup(data, PedalingMpcSettings(), 0.02, "gpu")
    assert not report["target_reached"]
    assert "two_net_turns" in report["failed_gates"]


@pytest.mark.parametrize(
    "change",
    [
        {"augmentation": ["pose_jitter"]},
        {"old_demonstrations_used": True},
        {"backend": "native_cpu_il_rollout"},
        {"phases_deg": [0, 60]},
    ],
)
def test_loader_rejects_incomplete_or_augmented_sources(tmp_path, change):
    meta = {
        "protocol": PROTOCOL,
        "backend": "mjlab/MuJoCo-Warp",
        "augmentation": [],
        "old_demonstrations_used": False,
        "phases_deg": list(PHASES_DEG),
    }
    (tmp_path / "run.json").write_text(json.dumps(meta | change))
    (tmp_path / "manifest.json").write_text(json.dumps({"finished": True, "branches": []}))
    with pytest.raises(ValueError):
        load_startup_dataset(tmp_path)


def test_fresh_trainer_exports_an_existing_actor_checkpoint_on_cpu(tmp_path):
    from gymnasium.spaces import Box

    from bicycle_sim.cli.train_pedaling_startup_il import train
    from bicycle_sim.rl.skrl_agents import Policy

    source = tmp_path / "data"
    (source / "phase000").mkdir(parents=True)
    (source / "phase000" / "scene.xml").write_text("<mujoco/>")
    limits = np.tile([-1.0, 1.0], (12, 1))
    (source / "manifest.json").write_text(json.dumps({"leg_limits_rad": limits.tolist()}))
    rng = np.random.default_rng(42)
    arrays = {
        "observations": rng.normal(size=(18, 207)).astype(np.float32),
        "actions": rng.uniform(-0.5, 0.5, size=(18, 35)).astype(np.float32),
        "episode_id": np.repeat(np.arange(6), 3),
        "sampling_weight": np.full(18, 1 / 18),
    }
    output = tmp_path / "il"
    output.mkdir()
    args = SimpleNamespace(
        dataset=source,
        output=output,
        device="cpu",
        seed=42,
        threads=1,
        updates=3,
        batch_size=12,
        learning_rate=3e-4,
        log_every=3,
    )
    train(
        args, arrays, {"hidden_dims": [32, 32]}, {"phases": [{"phase_deg": p} for p in PHASES_DEG]}
    )
    policy = Policy(
        Box(-np.inf, np.inf, (207,), np.float32),
        Box(-1, 1, (35,), np.float32),
        "cpu",
        [32, 32],
        raw_gaussian=True,
    )
    policy.load_state_dict(torch.load(output / "final.pt", weights_only=True)["policy"])
    predicted = policy.compute({"states": torch.from_numpy(arrays["observations"])}, "policy")[0]
    assert predicted.shape == (18, 35) and torch.isfinite(predicted).all()
    result = json.loads((output / "results.json").read_text())
    assert result["validation_transitions"] == 0
    assert not result["closed_loop_evaluated"]
    assert result["folded_export_max_action_error"]["final.pt"] < 1e-5
    assert not (output / "best.pt").exists()


def test_six_complete_absolute_episode_files_load_and_keep_equal_phase_mass(tmp_path):
    """Synthetic transitions exercise file contracts, not expert physics quality."""
    import hashlib
    from pathlib import Path

    from bicycle_sim.cli.collect_pedaling_corrections import save_rows
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_dataset import build_start, install_start
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.control.pedaling_snapshot import capture_boundary, save_snapshot
    from bicycle_sim.rl.pedaling_il import observation_slices
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = json.loads(
        Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text()
    ) | {"num_envs": 1}
    built = build_rider_model(cfg)
    env = NativePedalingIlEnv(cfg, built)
    settings = PedalingMpcSettings()
    from dataclasses import asdict

    metadata = {
        "protocol": PROTOCOL,
        "backend": "mjlab/MuJoCo-Warp",
        "augmentation": [],
        "old_demonstrations_used": False,
        "phases_deg": list(PHASES_DEG),
        "environment": cfg,
        "planner": asdict(settings),
    }
    manifest = {
        "finished": True,
        "branches": [],
        "dt": env.dt,
        "leg_limits_rad": env.leg_limits.numpy().tolist(),
    }
    for phase in PHASES_DEG:
        path = tmp_path / f"phase{phase:03d}"
        path.mkdir()
        q, ctrl, _ = build_start(built, phase)
        install_start(env, q, ctrl, "native")
        monitor = PedalingContactMonitor(1, "cpu", settings)
        save_snapshot(path / "start_state.npz", capture_boundary(env, monitor, "native"))
        obs = env.observe()[0].numpy().copy()
        before = env.leg_target[0].numpy().copy()
        action = np.zeros(35, np.float32)
        action[20:32] = obs[observation_slices()["leg_target"]]
        next_obs = obs.copy()
        next_obs[observation_slices()["previous"]] = action
        row = rows()[0] | {
            "step": 0,
            "truncated": False,
            "observations": obs,
            "next_observations": next_obs,
            "actions": action,
            "leg_target_before": before,
            "leg_target_after": before,
            "crank_before_rad": math.radians(phase),
            "crank_after_rad": math.radians(phase) + 4 * math.pi + 0.001,
            "correct_foot_work_J": np.array([3.0, -1.0]),
        }
        save_rows(path / "transitions.npz", [row])
        (path / "clone_check.json").write_text(
            json.dumps(
                {"passed": True, "execution_unchanged": True, "repeated_rollouts_agree": True}
            )
        )
        manifest["branches"].append(
            {
                "phase_deg": phase,
                "path": path.name,
                "report": {"qualified_demonstration": True},
                "sha256": hashlib.sha256((path / "transitions.npz").read_bytes()).hexdigest(),
                "start_state_sha256": hashlib.sha256(
                    (path / "start_state.npz").read_bytes()
                ).hexdigest(),
            }
        )
    (tmp_path / "run.json").write_text(json.dumps(metadata))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    data, _, audit = load_startup_dataset(tmp_path)
    assert len(json.loads(json.dumps(audit, allow_nan=False))["phases"]) == 6
    assert data["actions"].shape == (6, 35)
    for i in range(6):
        assert data["sampling_weight"][data["episode_id"] == i].sum() == pytest.approx(1 / 6)
    assert len(audit["phases"]) == 6
    # An accepted physical trajectory can still have an unintended controller
    # history at its cold start. Keep it for audit, but do not train it as nominal.
    start = tmp_path / "phase060" / "start_state.npz"
    with np.load(start) as archive:
        snapshot = {k: archive[k] for k in archive.files}
    snapshot["controller_offset"][:] = 0.02
    np.savez_compressed(start, **snapshot)
    manifest["branches"][1]["start_state_sha256"] = hashlib.sha256(start.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="inherited non-nominal controller"):
        load_startup_dataset(tmp_path)
    manifest["finished"] = False
    manifest["branches"] = manifest["branches"][:2]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    _, _, partial = load_startup_dataset(tmp_path, completed_only=True)
    assert [p["phase_deg"] for p in partial["phases"]] == [0, 60]
    assert partial["phases"][0]["cold_controller"]["nominal"]
    assert not partial["phases"][1]["cold_controller"]["nominal"]
    with pytest.raises(ValueError, match="finished"):
        load_startup_dataset(tmp_path)
    # Changing a supposedly immutable source must prevent training.
    (tmp_path / "phase000" / "transitions.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_startup_dataset(tmp_path, completed_only=True)


def test_clone_failure_preserves_original_error_without_transition_file(tmp_path, monkeypatch):
    from pathlib import Path

    from bicycle_sim.cli import collect_pedaling_dataset as collector
    from bicycle_sim.cli.collect_pedaling_startups import record_branch
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.control.pedaling_snapshot import capture_boundary
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())
    env = NativePedalingIlEnv(cfg, build_rider_model(cfg))
    settings = PedalingMpcSettings()
    monitor = PedalingContactMonitor(1, "cpu", settings)
    message = "Repeated candidate rollouts disagree: phase_error=4.5438879e-05"

    def fail():
        raise RuntimeError(message)

    planner = SimpleNamespace(
        execution_contacts=monitor,
        settings=settings,
        check_clone_consistency=fail,
        last_clone_check={"passed": False, "failure_reason": "repeated_rollout_mismatch"},
    )
    # Exercise the actual GPU-check exception path on a native diagnostic env.
    monkeypatch.setattr(
        collector,
        "capture_boundary",
        lambda env, monitor, backend: capture_boundary(env, monitor, "native"),
    )
    path = tmp_path / "phase000"
    report, _ = collector.run_segment(
        path, env, planner, "gpu", 2, 2.0, {}, qualifier=qualify_startup, save_anchor=False
    )
    assert report["error"] == message
    assert report["error_stage"] == "clone_check"
    assert report["executed_steps"] == 0
    assert report["timing"]["clone_seconds"] > 0
    assert not report["qualified_demonstration"]
    assert not (path / "transitions.npz").exists()
    assert (path / "start_state.npz").is_file()
    manifest = {"finished": False, "branches": []}
    record_branch(tmp_path, manifest, 0, path, report)
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert saved["branches"][0]["sha256"] is None
    assert saved["branches"][0]["report"]["error"] == message
    assert saved["branches"][0]["start_state_sha256"] is not None


def test_ablation_stops_before_training_when_collection_fails(tmp_path, monkeypatch):
    from pathlib import Path

    from bicycle_sim.cli import run_pedaling_startup_ablation as runner

    baseline = tmp_path / "baseline"
    baseline.mkdir()
    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())
    (baseline / "run.json").write_text(json.dumps({"environment": cfg}))
    (baseline / "final.pt").write_bytes(b"unused fake checkpoint")
    monkeypatch.setattr(
        runner.sys,
        "argv",
        ["runner", "--output", str(tmp_path / "new"), "--baseline", str(baseline)],
    )
    calls = []

    def fail(args, **kwargs):
        calls.append(args)
        raise runner.subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(SystemExit, match="collect stage failed"):
        runner.main()
    assert len(calls) == 1
    assert "bicycle_sim.cli.collect_pedaling_startups" in calls[0]
    assert not (tmp_path / "new" / "il").exists()


def test_cold_start_clears_upper_body_controller_history():
    from pathlib import Path

    from bicycle_sim.control.pedaling_dataset import build_start, install_start
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())
    built = build_rider_model(cfg)
    used, fresh = NativePedalingIlEnv(cfg, built), NativePedalingIlEnv(cfg, built)
    used.offset.fill_(0.03)
    used.waist_offset.fill_(-0.02)
    used.closure.fill_(0.93)
    used.previous.fill_(0.1)
    used.length.fill_(100)
    q, ctrl, _ = build_start(built, 120)
    for env in (used, fresh):
        install_start(env, q, ctrl, "native")
    torch.testing.assert_close(used.observe(), fresh.observe(), atol=0, rtol=0)
    assert not used.offset.any() and not used.waist_offset.any()
    torch.testing.assert_close(used.closure, torch.full_like(used.closure, 0.9))


def test_resume_archives_inherited_targets_but_preserves_nominal_expert(tmp_path):
    from bicycle_sim.cli.collect_pedaling_startups import archive_failed_branch

    for phase in (0, 60):
        path = tmp_path / f"phase{phase:03d}"
        path.mkdir()
        (path / "transitions.npz").write_bytes(b"original expert data")
    manifest = {
        "finished": False,
        "branches": [
            {"phase_deg": p, "path": f"phase{p:03d}", "report": {"qualified_demonstration": True}}
            for p in (0, 60)
        ],
    }
    with pytest.raises(ValueError, match="completed"):
        archive_failed_branch(tmp_path, manifest, 0)
    assert (tmp_path / "phase000" / "transitions.npz").read_bytes() == b"original expert data"
    archive_failed_branch(tmp_path, manifest, 60, recollect_reason="inherited_controller_targets")
    assert [b["phase_deg"] for b in manifest["branches"]] == [0]
    archived = tmp_path / manifest["failed_attempts"][0]["path"]
    assert (archived / "transitions.npz").read_bytes() == b"original expert data"
    assert not (tmp_path / "phase060").exists()


def test_preflight_failure_stops_before_replacing_existing_attempt(tmp_path, monkeypatch):
    from bicycle_sim.cli import collect_pedaling_startups as collector

    original = tmp_path / "phase120"
    original.mkdir()
    (original / "results.json").write_bytes(b"original failed check")
    monkeypatch.setattr(collector, "install_start", lambda *args: None)

    def fail():
        raise RuntimeError("still nonrepeatable")

    planner = SimpleNamespace(
        execution_contacts=SimpleNamespace(reset=lambda: None),
        check_clone_consistency=fail,
        last_clone_check={"passed": False},
    )
    args = SimpleNamespace(output=tmp_path, backend="gpu")
    with pytest.raises(SystemExit, match="preflight failed before collection"):
        collector.preflight_starts(args, None, planner, [(120, None, None, {})])
    assert (original / "results.json").read_bytes() == b"original failed check"
    assert not (tmp_path / "failed_attempts").exists()
    root = json.loads((tmp_path / "results.json").read_text())
    assert not root["ready_for_il"] and root["error_stage"] == "clone_preflight"
