"""Long-run quality, zero-aid data contract and collect-to-train handoff."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bicycle_sim.cli.run_unassisted_joint_dp import plan, run
from bicycle_sim.control.joint_dp_dataset import prepare
from bicycle_sim.control.unassisted_joint_mpc import qualify_joint_expert
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, build_windows
from bicycle_sim.rl.pedaling_mixed import load_mixed_dataset


@pytest.fixture(scope="module")
def source():
    path = Path("output/phase2/d_unassisted_joint_mpc_body_v2").resolve()
    if not (path / "demonstrations.npz").is_file():
        pytest.skip("Optional saved GPU v2 dataset is not present")
    return path


def arguments(output, source):
    return SimpleNamespace(
        output=output,
        planner_config=Path("configs/planning/d_unassisted_joint_body_cem.json"),
        collected_source=source,
        motion_source=source,
        device="cuda:0",
        seed=2026,
        training_seed=42,
        episode_seconds=8,
        collection_budget_seconds=7200,
        updates=50000,
        execution_horizon=16,
    )


def test_40_seconds_needs_full_duration_and_ten_net_turns():
    # Synthetic scalar metrics test the qualification formula, not dynamics.
    # Use the real speed-objective schema while varying only scalar trajectory metrics.
    cfg = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
    rows = [
        {
            "crank_before_rad": i * 0.06,
            "crank_after_rad": (i + 1) * 0.06,
            "crank_speed_rad_s": 3,
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "hard_contact_failure": False,
            "hand_region": np.ones(2),
            "terminated": False,
            "truncated": i == 1999,
            "forward_speed_mps": 1.8,
            "motor_torque_Nm": 0,
        }
        for i in range(2000)
    ]
    report = qualify_joint_expert(rows, cfg, 0.02, 2000, gpu=True, clone_verified=True, error=None)
    assert report["qualified_demonstration"]
    assert report["minimum_net_crank_turns"] == 10
    json.dumps(report, allow_nan=False)  # NumPy metrics must not leak non-JSON booleans.
    incomplete = qualify_joint_expert(
        rows[:-1], cfg, 0.02, 2000, gpu=True, clone_verified=True, error=None
    )
    assert not incomplete["gates"]["complete_40_seconds"]
    rows[-1]["crank_after_rad"] = 9 * 2 * math.pi
    insufficient = qualify_joint_expert(
        rows, cfg, 0.02, 2000, gpu=True, clone_verified=True, error=None
    )
    assert not insufficient["gates"]["net_crank_turns_at_least_10"]
    windows = build_windows(
        {"episode_id": np.zeros(2000), "source_step": np.arange(2000)},
        DiffusionSettings(execution_horizon=16),
    )
    assert len(windows["anchor_indices"]) == 1937
    assert windows["action_indices"][-1, -1] == 1999


def test_actual_gpu_v2_data_pack_keeps_absolute_labels_and_moving_start(source, tmp_path):
    dataset = tmp_path / "dataset"
    prepare(source, dataset, requested_seconds=8)
    arrays, cfg, audit = load_mixed_dataset(dataset)
    raw = np.load(source / "demonstrations.npz")
    np.testing.assert_array_equal(arrays["actions"], raw["actions"])
    np.testing.assert_array_equal(arrays["observations"], raw["observations"])
    assert len(arrays["actions"]) == 400
    assert cfg["d_balance_support_scale"] == 0
    assert audit["task_initialization"]["initial_forward_speed_mps"] == 1
    assert audit["validation"].startswith("none;")
    assert not audit["old_demonstrations_used"]
    with pytest.raises(ValueError, match="complete qualified"):
        prepare(source, tmp_path / "wrong_duration", requested_seconds=40)


def test_pipeline_uses_v2_only_and_trains_after_verified_pack(source, tmp_path, monkeypatch):
    args = arguments(tmp_path / "run", source)
    recipe = plan(args)
    job = recipe["commands"]["train"]
    assert recipe["planner_config"]["balance"]["terminal_body_weight"] == 6
    assert job[job.index("--execution-horizon") + 1] == "16"
    assert job[job.index("--validation-mode") + 1] == "training-fit"
    assert job[job.index("--updates") + 1] == "50000"
    calls = []

    def train(command, check):
        calls.append(command)
        assert (args.output / "dataset/manifest.json").is_file()
        assert command == recipe["commands"]["train"] and check
        (args.output / "il").mkdir()
        (args.output / "il/results.json").write_text(
            json.dumps({"finished": True, "updates": args.updates})
        )
        for name in ("best.pt", "final.pt"):
            (args.output / "il" / name).touch()

    monkeypatch.setattr("bicycle_sim.cli.run_unassisted_joint_dp.subprocess.run", train)
    run(args, recipe)
    assert len(calls) == 1
    assert json.loads((args.output / "status.json").read_text())["stage"] == "finished"


def test_failed_collection_never_starts_training(source, tmp_path, monkeypatch):
    rejected = tmp_path / "rejected"
    rejected.mkdir()
    (rejected / "run.json").write_bytes((source / "run.json").read_bytes())
    result = json.loads((source / "results.json").read_text())
    result["qualified_demonstration"] = False
    (rejected / "results.json").write_text(json.dumps(result))
    args = arguments(tmp_path / "run", source)
    args.collected_source = rejected

    def unexpected(*a, **kw):
        raise AssertionError("Rejected collection must not start training")

    monkeypatch.setattr("bicycle_sim.cli.run_unassisted_joint_dp.subprocess.run", unexpected)
    with pytest.raises(ValueError, match="complete qualified"):
        run(args, plan(args))
    assert not (args.output / "il").exists()
    assert json.loads((args.output / "status.json").read_text())["stage"] == "pack"


def test_moving_start_evaluation_keeps_recorded_state_and_execution_prefix(source, tmp_path):
    from bicycle_sim.cli.evaluate_unassisted_joint_dp import inputs
    from bicycle_sim.rl.pedaling_diffusion import FAMILY

    dataset = tmp_path / "dataset"
    prepare(source, dataset, requested_seconds=8)
    arrays, cfg, audit = load_mixed_dataset(dataset)
    il = tmp_path / "il"
    il.mkdir()
    metadata = {
        "policy_family": FAMILY,
        "task_variant": "moving_start",
        "environment": cfg,
        "task_initialization": audit["task_initialization"],
        "diffusion": {"prediction_horizon": 64, "execution_horizon": 16},
    }
    (il / "run.json").write_text(json.dumps(metadata))
    # The planning check hashes but never deserializes weights or launches physics.
    (il / "best.pt").write_bytes(b"planning-only-checkpoint")
    args = SimpleNamespace(
        run=il,
        checkpoint="best.pt",
        episode_seconds=None,
        execution_horizon=None,
        sampling_seeds=[42, 43, 44],
    )
    _, actual_cfg, snapshot, _, _, plan = inputs(args)
    assert actual_cfg == cfg
    assert plan["steps"] == 400 and plan["execution_horizon"] == 16
    assert plan["initialization"]["initial_forward_speed_mps"] == 1
    np.testing.assert_array_equal(snapshot["observation"][0], arrays["observations"][0])
    assert not plan["physical_balance_support"]
    assert not plan["reference_foot_error_is_hard_gate"]
    args.execution_horizon = 4
    assert inputs(args)[-1]["execution_horizon"] == 4
    metadata["environment"]["seed"] += 1
    (il / "run.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="environment differs"):
        inputs(args)
