"""Recovery acceptance, complete-state reuse and A-only temporal data contracts."""

import json
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.control.road_corrections import pack, qualify
from bicycle_sim.rl.diffusion_sampling import WindowSampler
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, build_windows
from bicycle_sim.rl.pedaling_mixed import PROTOCOL, digest, load_mixed_dataset


def rows(n=100):
    return [
        {
            "crank_before_rad": i * 0.02,
            "crank_after_rad": (i + 1) * 0.02,
            "crank_speed_rad_s": 1.0,
            "motor_torque_Nm": 0.0,
            "terminated": False,
            "truncated": False,
            "contact_constraint_failure": False,
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "hand_region": np.ones(2),
        }
        for i in range(n)
    ]


def test_short_recovery_accepts_progress_and_rejects_rocking_contact_failure_or_motor():
    good = rows()
    assert qualify(good, 0.02, 100)["accepted_correction"]
    rock = rows()
    for i, r in enumerate(rock):
        r["crank_before_rad"] = 0.1 * (i % 2)
        r["crank_after_rad"] = 0.1 * ((i + 1) % 2)
    assert not qualify(rock, 0.02, 100)["accepted_correction"]
    for field, value in [("contact_constraint_failure", True), ("motor_torque_Nm", 0.1)]:
        bad = rows()
        bad[20][field] = value
        assert not qualify(bad, 0.02, 100)["accepted_correction"]
    assert not qualify(good[:50], 0.02, 100)["accepted_correction"]


def test_packed_corrections_retain_history_and_use_20_percent_without_B_weighting(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    cfg = {"direct_leg_target_rate_rad_s": 2.5}
    arrays = {
        "observations": np.zeros((1000, 207), np.float32),
        "actions": np.zeros((1000, 35), np.float32),
        "episode_id": np.zeros(1000, dtype=int),
        "source_step": np.arange(1000),
        "sampling_weight": np.full(1000, 0.001),
    }
    np.savez_compressed(original / "labels.npz", **arrays)
    (original / "scene.xml").write_text("<mujoco/>")
    source = original / "source.npz"
    np.savez(source, x=[1])
    meta = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "transitions": 1000,
        "episodes": [
            {"episode_id": 0, "rows": 1000, "source_file": str(source), "sha256": digest(source)}
        ],
    }
    (original / "run.json").write_text(json.dumps(meta))
    (original / "manifest.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "dt": 0.02,
                "leg_limits_rad": [[-1, 1]] * 12,
                "labels_sha256": digest(original / "labels.npz"),
                "scene_sha256": digest(original / "scene.xml"),
            }
        )
    )
    root = tmp_path / "collection"
    root.mkdir()
    branch = root / "teacher"
    branch.mkdir()
    (root / "run.json").write_text(json.dumps({"environment": cfg, "backend": "gpu"}))
    (root / "manifest.json").write_text(
        json.dumps({"finished": True, "branches": [{"path": "teacher", "requested_steps": 100}]})
    )
    raw = {k: np.asarray([r[k] for r in rows()]) for k in rows()[0]}
    raw.update(
        observations=np.zeros((100, 207), np.float32),
        next_observations=np.zeros((100, 207), np.float32),
        actions=np.zeros((100, 35), np.float32),
        leg_target_before=np.zeros((100, 12), np.float32),
        leg_target_after=np.zeros((100, 12), np.float32),
        step=np.arange(100),
    )
    raw["observations"][0, 102:137] = 0.123
    np.savez_compressed(branch / "transitions.npz", **raw)
    (branch / "results.json").write_text(json.dumps(qualify(rows(), 0.02, 100)))
    (branch / "restore_check.json").write_text(json.dumps({"integration_state_max_error": 0}))
    (branch / "clone_check.json").write_text(
        json.dumps({"passed": True, "execution_unchanged": True, "repeated_rollouts_agree": True})
    )
    output = tmp_path / "packed"
    pack(root, original, output)
    data, _, audit = load_mixed_dataset(output)
    assert len(data["actions"]) == 1100 and len(audit["episodes"]) == 2
    assert np.allclose(data["observations"][1000, 102:137], 0.123)
    assert not data["valid_anchor"][1000]
    w = build_windows(data, DiffusionSettings())
    assert len(w["anchor_indices"]) == 937 + 36
    corr = w["episode_id"] != 0
    assert w["observation_indices"][corr][0].tolist() == [1000, 1001]
    assert w["action_indices"][corr][0, 0] == 1001
    sampler = WindowSampler(
        w, dt=0.02, device="cpu", seed=42, mode="correction-balanced", fraction=0.2
    )
    for _ in range(10):
        ids = sampler.sample(100).numpy()
        assert corr[ids].sum() == 20
    assert "acceleration_seconds" not in sampler.audit


def test_real_road_snapshot_preserves_nonzero_velocity_and_controller_history():
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_dataset import build_start, install_start
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.control.pedaling_snapshot import (
        capture_boundary,
        integration_state,
        restore_boundary,
    )
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
    built = build_rider_model(cfg)
    env = NativePedalingIlEnv(cfg, built)
    q, c, _ = build_start(built, 0)
    install_start(env, q, c, "native")
    mon = PedalingContactMonitor(1, "cpu", PedalingMpcSettings())
    action = torch.zeros(1, 35)
    action[:, 20:32] = (
        2 * (env.leg_target - env.leg_limits[:, 0]) / (env.leg_limits[:, 1] - env.leg_limits[:, 0])
        - 1
    )
    env.step(action, substep_callback=mon.sample_gpu)
    snap = capture_boundary(env, mon, "native")
    assert env.v.abs().max() > 0
    before = env.v.clone()
    targets = env.leg_target.clone()
    obs = env.observe().clone()
    env.step(action, substep_callback=mon.sample_gpu)
    restore_boundary(env, mon, snap, "native")
    torch.testing.assert_close(env.v, before)
    torch.testing.assert_close(env.leg_target, targets)
    torch.testing.assert_close(env.observe(), obs)
    np.testing.assert_array_equal(integration_state(env, "native"), snap["integration_state"])
