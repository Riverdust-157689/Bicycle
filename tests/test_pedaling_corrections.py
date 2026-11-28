"""Takeover history, physical state restoration and correction data boundaries."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
from bicycle_sim.control.pedaling_corrections import qualify_correction
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings, planning_execution_action
from bicycle_sim.control.pedaling_snapshot import (
    capture_boundary,
    integration_state,
    restore_boundary,
)
from bicycle_sim.rl.pedaling_corrections import (
    load_correction_branches,
    mixed_batch_indices,
    split_branches,
    validate_absolute_branch,
)
from bicycle_sim.rl.pedaling_il import observation_slices
from bicycle_sim.rl.whole_body import LEG


@pytest.fixture
def native():
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_ppo.json").read_text())
    cfg.update(leg_control_mode="direct_position", direct_leg_target_rate_rad_s=2.5)
    return NativePedalingIlEnv(cfg, build_rider_model(cfg))


def test_complete_snapshot_reproduces_next_action_and_loss_timers(native):
    env = native
    monitor = PedalingContactMonitor(1, "cpu", PedalingMpcSettings())
    monitor.include_force_vectors = True
    action = planning_execution_action(env, torch.full((1, 35), 0.05))
    env.step(action, substep_callback=monitor.sample_gpu)
    monitor.each_unloaded_s[:] = 0.012
    snapshot = capture_boundary(env, monitor, "native")
    monitor.begin_step()
    env.step(action, substep_callback=monitor.sample_gpu)
    first = integration_state(env, "native")
    first_work = monitor.work_J.clone()
    restore_boundary(env, monitor, snapshot, "native")
    torch.testing.assert_close(monitor.each_unloaded_s, torch.full((1, 2), 0.012))
    monitor.begin_step()
    env.step(action, substep_callback=monitor.sample_gpu)
    np.testing.assert_array_equal(integration_state(env, "native"), first)
    torch.testing.assert_close(monitor.work_J, first_work, rtol=0, atol=0)
    with pytest.raises(ValueError, match="configuration/backend"):
        restore_boundary(env, monitor, snapshot, "gpu")
    env.cfg["initial_speed_mps"] = 0.1
    with pytest.raises(ValueError, match="configuration/backend"):
        restore_boundary(env, monitor, snapshot, "native")


def test_rate_search_executes_absolute_targets_and_preserves_upper_body(native):
    env = native
    search = torch.full((1, 35), 0.2)
    before = env.leg_target.clone()
    action = planning_execution_action(env, search)
    expected = (before + 0.2 * 2.5 * env.dt).clamp(env.leg_limits[:, 0], env.leg_limits[:, 1])
    env.step(action)
    torch.testing.assert_close(env.leg_target, expected, atol=5e-7, rtol=0)
    torch.testing.assert_close(env.previous, action)
    torch.testing.assert_close(action[:, :20], search[:, :20])
    torch.testing.assert_close(action[:, 32:], search[:, 32:])
    env.step(action)
    torch.testing.assert_close(env.leg_target, expected, atol=5e-7, rtol=0)
    assert not torch.equal(action[:, LEG], search[:, LEG])


def test_torque_is_visible_when_crank_speed_and_work_are_zero():
    monitor = PedalingContactMonitor(1, "cpu", PedalingMpcSettings())
    monitor.record(
        loads=torch.ones(1, 2) * 10,
        torques=torch.tensor([[2.0, -1.0]]),
        speed=torch.zeros(1),
        foot_error_m=torch.zeros(1, 2),
        hand_opposed=torch.ones(1, 2, dtype=torch.bool),
        dt=0.02,
        forces=torch.tensor([[[0.0, 0.0, -10.0], [0.0, 0.0, -10.0]]]),
    )
    metrics = monitor.metrics()
    torch.testing.assert_close(
        metrics["correct_foot_mean_crank_torque_Nm"], torch.tensor([[2.0, -1.0]])
    )
    assert "correct_foot_work_J" not in metrics


def good_rows():
    n = 150
    return [
        {
            "crank_before_rad": i * 0.05,
            "crank_after_rad": (i + 1) * 0.05,
            "crank_speed_rad_s": 2.5,
            "motor_torque_Nm": 0.0,
            "terminated": False,
            "truncated": False,
            "contact_constraint_failure": False,
            "correct_foot_work_J": np.array([-0.01, 0.02]),
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "hand_region": np.ones(2),
        }
        for i in range(n)
    ]


def test_correction_requires_progress_and_contact_but_not_positive_work_each_leg():
    rows, settings = good_rows(), PedalingMpcSettings()
    assert qualify_correction(rows, settings, 0.02, 150, backend="gpu")["accepted_correction"]
    assert not qualify_correction(rows, settings, 0.02, 150, backend="native")[
        "accepted_correction"
    ]
    rows[-1]["crank_speed_rad_s"] = 0
    assert (
        "finishes_moving"
        in qualify_correction(rows, settings, 0.02, 150, backend="gpu")["failed_gates"]
    )
    rows[-1]["contact_constraint_failure"] = True
    assert (
        "contact_constraints"
        in qualify_correction(rows, settings, 0.02, 150, backend="gpu")["failed_gates"]
    )


@pytest.fixture
def branch():
    n = 3
    limits = np.array([[-2.0, 2.0]] * 12)
    before = np.arange(n)[:, None] * np.ones((1, 12)) * 0.02
    after = before + 0.02
    actions = np.zeros((n, 35))
    actions[:, 20:32] = after / 2
    obs, nxt = np.zeros((n, 207)), np.zeros((n, 207))
    sl = observation_slices()
    obs[:, sl["leg_target"]] = before / 2
    nxt[:, sl["leg_target"]] = after / 2
    obs[0, sl["previous"]] = 0.123  # takeover is not a reset
    nxt[:, sl["previous"]] = actions
    obs[1:] = nxt[:-1]
    data = {
        "observations": obs,
        "next_observations": nxt,
        "actions": actions,
        "leg_target_before": before,
        "leg_target_after": after,
        "step": np.arange(n),
        "motor_torque_Nm": np.zeros(n),
        "terminated": np.zeros(n, bool),
        "truncated": np.zeros(n, bool),
        "contact_constraint_failure": np.zeros(n, bool),
    }
    return data, limits


def test_absolute_branch_keeps_initial_previous_action_and_rejects_rate_labels(branch):
    data, limits = branch
    validated = validate_absolute_branch(data, limits, dt=0.02, rate=2.5)
    np.testing.assert_array_equal(validated["observations"][0], data["observations"][0])
    bad = copy.deepcopy(data)
    bad["actions"][:, 20:32] = 0.8
    with pytest.raises(ValueError, match="history differs"):
        validate_absolute_branch(bad, limits, dt=0.02, rate=2.5)
    data["contact_constraint_failure"][1] = True
    with pytest.raises(ValueError, match="Failed or assisted"):
        validate_absolute_branch(data, limits, dt=0.02, rate=2.5)


def test_native_or_actor_collection_cannot_be_used_as_training_labels(tmp_path):
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "backend": "native",
                "controller": "mpc_absolute_correction_collection",
            }
        )
    )
    (tmp_path / "results.json").write_text("{}")
    with pytest.raises(ValueError, match="validated GPU"):
        load_correction_branches([tmp_path], {})


@pytest.mark.parametrize("fraction, expected_correction", [(0.5, 128), (0.25, 64)])
def test_branch_holdout_and_source_balanced_sampling(fraction, expected_correction):
    branches = [object(), object(), object()]
    train, validation = split_branches(branches)
    assert train == branches[:2] and validation == branches[2:]
    ids = mixed_batch_indices(1000, 10, 256, "cpu", fraction=fraction)
    assert int((ids >= 1000).sum()) == expected_correction
    assert int(ids.max()) < 1010


def test_mixed_training_cli_holds_out_whole_correction_branch(branch, tmp_path, monkeypatch):
    import sys

    from bicycle_sim.cli import train_pedaling_il as cli

    data, limits = branch
    # Distinct branch markers make held-out leakage observable in exported datasets.
    first, heldout = copy.deepcopy(data), copy.deepcopy(data)
    first["observations"][:, 0] = 0.25
    heldout["observations"][:, 0] = 0.75
    cfg = {"hidden_dims": [16, 16]}
    source, validation = tmp_path / "source", tmp_path / "validation"
    source.mkdir()
    validation.mkdir()
    (source / "scene.xml").write_text("<mujoco/>")
    monkeypatch.setattr(
        cli,
        "load_demonstrations",
        lambda path: (copy.deepcopy(data), dict(cfg), None, {"leg_limits_rad": limits.tolist()}),
    )
    monkeypatch.setattr(
        cli,
        "load_correction_branches",
        lambda runs, config: ([first, heldout], [{"branch": "first"}, {"branch": "heldout"}]),
    )
    output = tmp_path / "mixed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_pedaling_il",
            "--source-run",
            str(source),
            "--validation-run",
            str(validation),
            "--correction-run",
            str(tmp_path / "corrections"),
            "--output",
            str(output),
            "--updates",
            "2",
            "--batch-size",
            "4",
            "--log-every",
            "1",
            "--device",
            "cpu",
        ],
    )
    cli.main()
    meta = json.loads((output / "run.json").read_text())
    assert meta["training_source_counts"] == {"original": 3, "correction": 3}
    assert meta["correction_sampling_fraction"] == 0.5
    with np.load(output / "training_labels.npz") as train:
        assert not np.any(train["observations"][:, 0] == 0.75)
    with np.load(output / "correction_validation_labels.npz") as val:
        assert np.all(val["observations"][:, 0] == 0.75)
    results = json.loads((output / "results.json").read_text())
    assert results["last"]["correction_validation_loss"] is not None
    assert max(results["folded_export_max_action_error"].values()) < 1e-5


def test_loader_accepts_only_teacher_arrays_and_rechecks_metrics(tmp_path):
    from dataclasses import asdict

    n, settings = 150, PedalingMpcSettings()
    directory = tmp_path / "anchor_0120" / "teacher"
    directory.mkdir(parents=True)
    cfg = {"direct_leg_target_rate_rad_s": 2.5}
    report = qualify_correction(good_rows(), settings, 0.02, n, backend="gpu") | {
        "controller": "mpc_absolute"
    }
    metadata = {
        "format_version": 1,
        "backend": "gpu",
        "controller": "mpc_absolute_correction_collection",
        "environment": cfg,
        "leg_limits_rad": [[-2.0, 2.0]] * 12,
        "control_dt_s": 0.02,
        "settings": asdict(settings),
        "requested_steps": n,
    }
    (tmp_path / "run.json").write_text(json.dumps(metadata))
    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "finished": True,
                "branches": [{"id": "anchor_0120", "anchor_time_s": 2.4, "teacher": report}],
            }
        )
    )
    (directory / "results.json").write_text(json.dumps(report))
    (directory.parent / "clone_check.json").write_text('{"passed": true}')
    data = {k: np.asarray([r[k] for r in good_rows()]) for k in good_rows()[0]}
    data.update(
        observations=np.zeros((n, 207), np.float32),
        next_observations=np.zeros((n, 207), np.float32),
        actions=np.zeros((n, 35), np.float32),
        leg_target_before=np.zeros((n, 12), np.float32),
        leg_target_after=np.zeros((n, 12), np.float32),
        step=np.arange(n),
    )
    data["observations"][0, observation_slices()["previous"]] = 0.123
    np.savez_compressed(directory / "transitions.npz", **data)
    branches, provenance = load_correction_branches([tmp_path], cfg)
    assert len(branches) == 1 and provenance[0]["transitions"] == n
    assert np.all(
        branches[0]["observations"][0, observation_slices()["previous"]] == np.float32(0.123)
    )
    data["crank_speed_rad_s"][-1] = 0
    np.savez_compressed(directory / "transitions.npz", **data)
    with pytest.raises(ValueError, match="acceptance recheck failed"):
        load_correction_branches([tmp_path], cfg)


def test_surface_force_vectors_use_force_on_pedal_for_both_geom_orders():
    from bicycle_sim.control.pedaling_contact import surface_contact_loads

    frame = torch.tensor(
        [
            [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ]
    )
    loads, torques, forces = surface_contact_loads(
        geom=torch.tensor([[0, 2], [2, 0]]),
        frame=frame,
        position=torch.tensor([[0.1, 0.0, 0.01]]).expand(2, -1),
        force=torch.tensor([[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).expand(2, -1),
        slots=torch.zeros(2, dtype=torch.long),
        valid=torch.ones(2, dtype=torch.bool),
        feet=torch.tensor([0, 1]),
        pedals=torch.tensor([2, 3]),
        pedal_rotation=torch.eye(3).expand(1, 2, 3, 3),
        pedal_position=torch.zeros(1, 2, 3),
        pedal_halfsize=torch.tensor([[0.2, 0.1, 0.01]]).expand(2, -1),
        crank_position=torch.zeros(1, 3),
        crank_axis=torch.tensor([[0.0, 1.0, 0.0]]),
        worlds=1,
        face_tolerance_m=0.002,
        edge_tolerance_m=0.002,
        include_force_vectors=True,
    )
    torch.testing.assert_close(loads, torch.tensor([[20.0, 0.0]]))
    torch.testing.assert_close(torques, torch.tensor([[2.0, 0.0]]))
    torch.testing.assert_close(forces, torch.tensor([[[0.0, 0.0, -20.0], [0.0, 0.0, 0.0]]]))


def test_recorded_boundary_is_bound_to_source_and_restores_without_replay(native, tmp_path):
    import hashlib

    from bicycle_sim.cli.evaluate_pedaling_il import frame
    from bicycle_sim.control.pedaling_snapshot import load_recorded_boundaries, save_snapshot

    env = native
    monitor = PedalingContactMonitor(1, "cpu", PedalingMpcSettings())
    frames, observations = [frame(env, monitor)], []
    entries = []
    for step in (1, 2):
        observations.append(env.observe()[0].numpy().copy())
        monitor.begin_step()
        action = planning_execution_action(env, torch.zeros(1, 35))
        env.step(action, substep_callback=monitor.sample_gpu)
        frames.append(frame(env, monitor))
        path = tmp_path / f"boundary_{step:04d}.npz"
        save_snapshot(path, capture_boundary(env, monitor, "native"))
        entries.append(
            {
                "step": step,
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    np.savez_compressed(
        tmp_path / "trajectory.npz", **{k: np.asarray([f[k] for f in frames]) for k in frames[0]}
    )
    np.savez_compressed(tmp_path / "policy_inputs.npz", observations=np.asarray(observations))
    checkpoint = tmp_path / "policy.pt"
    checkpoint.write_bytes(b"test checkpoint binding")
    manifest = {"version": 1, "backend": "native", "snapshots": entries}
    for key, path in (
        ("checkpoint_sha256", checkpoint),
        ("trajectory_sha256", tmp_path / "trajectory.npz"),
        ("policy_inputs_sha256", tmp_path / "policy_inputs.npz"),
    ):
        manifest[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "boundary_snapshots.json").write_text(json.dumps(manifest))
    snapshots, reports = load_recorded_boundaries(tmp_path, env, monitor, [1], "native", checkpoint)
    assert int(env.length[0]) == 1
    assert reports[0]["method"] == "recorded_full_boundary"
    assert reports[0]["integration_state_max_error"] == 0
    assert 1 in snapshots
    with pytest.raises(ValueError, match="No safe recorded boundary"):
        load_recorded_boundaries(tmp_path, env, monitor, [3], "native", checkpoint)
    checkpoint.write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        load_recorded_boundaries(tmp_path, env, monitor, [1], "native", checkpoint)


def test_warp_snapshot_restore_passes_a_scalar_2d_state_to_real_kernel(monkeypatch):
    """Exercise the GPU branch's actual Warp get/set API on the CPU device."""
    from types import SimpleNamespace

    import mujoco
    import mujoco_warp as mjwarp
    import warp as wp

    monkeypatch.setattr(wp.config, "kernel_cache_dir", "/tmp/bicycle-warp-cache")
    m = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/>"
        '<geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
    )
    d = mujoco.MjData(m)
    d.qpos[0] = 0.25
    mujoco.mj_forward(m, d)
    with wp.ScopedDevice("cpu"):
        wm, wd = mjwarp.put_model(m), mjwarp.put_data(m, d)
        env = SimpleNamespace(
            m=m,
            cfg={},
            device="cpu",
            num_envs=1,
            sim=SimpleNamespace(
                wp_model=wm,
                wp_data=wd,
                forward=lambda: None,
                data=SimpleNamespace(overflow=torch.zeros(1)),
            ),
        )
        env.observe = lambda: wp.to_torch(wd.qpos).clone()
        monitor = PedalingContactMonitor(1, "cpu", PedalingMpcSettings())
        snapshot = capture_boundary(env, monitor, "gpu")
        wp.to_torch(wd.qpos)[0, 0] = 4
        original_set = mjwarp.set_state
        calls = []

        def checked_set(model, data, state, signature):
            assert state.dtype == wp.float32
            assert state.shape == (1, len(snapshot["integration_state"]))
            calls.append(1)
            return original_set(model, data, state, signature)

        monkeypatch.setattr(mjwarp, "set_state", checked_set)
        report = restore_boundary(env, monitor, snapshot, "gpu")
        assert len(calls) == 2
        assert report["integration_state_max_error"] == 0
        assert report["observation_max_error"] == 0
        assert float(env.observe()[0, 0]) == 0.25
