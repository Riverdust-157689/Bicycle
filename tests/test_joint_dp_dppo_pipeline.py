"""Moving-start parity, contact rules and owned-process wall-clock shutdown."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bicycle_sim.cli.run_joint_dp_dppo import DEFAULT_DATASET, plan, resume_state, run_stage
from bicycle_sim.cli.train_pedaling_dppo import environment_config
from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand
from bicycle_sim.rl.rider_model import build_rider_model


def saved_source():
    run = Path("output/phase2/d_unassisted_joint_v2_40s_dp_seed2026/il")
    if not (run / "run.json").is_file():
        pytest.skip("Optional saved moving-start IL is not available")
    return json.loads((run / "run.json").read_text())


def test_pipeline_trains_100k_then_uses_final_with_same_moving_start(tmp_path):
    saved_source()
    args = SimpleNamespace(
        dataset=DEFAULT_DATASET,
        dppo_config=Path("configs/rl/d_pedaling_dppo_unassisted_update_v2.json"),
        output=tmp_path / "run",
        device="cuda:0",
        il_updates=100000,
        rl_iterations=1000000,
        seed=42,
        budget_seconds=21600,
        shutdown_reserve_seconds=60,
    )
    recipe = plan(args)
    il, rl = recipe["commands"].values()
    assert il[il.index("--updates") + 1] == "100000"
    assert rl[rl.index("--checkpoint") + 1] == "final.pt"
    assert "--preserve-moving-start" in rl and "--load-kind" not in rl
    assert recipe["dppo_config"]["training"]["evaluation_steps"] == 2000
    assert recipe["budget_seconds"] == 21600


def test_moving_reset_matches_saved_input_and_reference_error_stays_soft():
    meta = saved_source()
    cfg = environment_config(meta, 1, preserve_moving_start=True, motion_reward=True)
    env = NativePedalingIlEnv(cfg, build_rider_model(cfg))
    stand = PedalingDppoStand(env, backend="native")
    for _ in range(2):
        observed = stand.reset(torch.tensor([0]))
        np.testing.assert_allclose(env.v[0], meta["task_initialization"]["qvel"], atol=1e-6)
        with np.load(meta["task_initialization"]["start_state_file"]) as snapshot:
            # Native and Warp contact solvers do not reproduce identical force
            # measurements. Compare every kinematic/controller feature instead.
            keep = np.ones(207, dtype=bool)
            keep[157:163] = False  # six measured finger forces
            keep[191:194] = False  # measured seat/two-foot forces
            np.testing.assert_allclose(
                observed[:, keep], snapshot["observation"][:, keep], atol=2e-5, rtol=0
            )
    assert env.m.neq == 0 and cfg["d_balance_support_scale"] == 0
    assert cfg["failure_penalty"] >= meta["environment"]["failure_penalty"]
    monitor = stand.monitor
    monitor.record(
        loads=torch.ones(1, 2) * 10,
        torques=torch.zeros(1, 2),
        speed=torch.ones(1),
        foot_error_m=torch.ones(1, 2) * 0.1,
        hand_opposed=torch.ones(1, 2, dtype=torch.bool),
        dt=0.002,
    )
    assert monitor.failed[0]  # The historical reference-only diagnostic is sticky.
    assert not stand.contact_metrics()["contact_constraint_failure"][0]
    monitor.record(
        loads=torch.zeros(1, 2),
        torques=torch.zeros(1, 2),
        speed=torch.ones(1),
        foot_error_m=torch.zeros(1, 2),
        hand_opposed=torch.ones(1, 2, dtype=torch.bool),
        dt=0.31,
    )
    assert stand.contact_metrics()["contact_constraint_failure"][0]


def test_deadline_allows_checkpoint_signal_then_reaps_owned_child(tmp_path):
    marker = tmp_path / "checkpoint_saved"
    code = (
        "from pathlib import Path\nimport time\n"
        "try:\n time.sleep(30)\n"
        f"except KeyboardInterrupt:\n Path({str(marker)!r}).write_text('saved')\n"
    )
    result = run_stage([sys.executable, "-c", code], time.monotonic() + 1.5, 0.7)
    assert result == "budget_exhausted" and marker.read_text() == "saved"


def test_deadline_forces_stop_when_child_ignores_checkpoint_signal():
    code = "import signal,time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(30)"
    started = time.monotonic()
    result = run_stage([sys.executable, "-c", code], started + 0.8, 0.3)
    assert result == "budget_exhausted" and time.monotonic() - started < 3


def stopped_pipeline(tmp_path):
    saved_source()
    args = SimpleNamespace(
        dataset=DEFAULT_DATASET,
        dppo_config=Path("configs/rl/d_pedaling_dppo_unassisted_update_v2.json"),
        output=tmp_path / "run",
        device="cuda:0",
        il_updates=100000,
        rl_iterations=1000000,
        seed=42,
        budget_seconds=21600,
        shutdown_reserve_seconds=60,
        resume=True,
    )
    recipe = plan(args)
    args.output.mkdir()
    (args.output / "pipeline.json").write_text(json.dumps(recipe))
    (args.output / "dppo_config.json").write_text(json.dumps(recipe["dppo_config"]))
    (args.output / "status.json").write_text(
        json.dumps(
            {
                "stage": "dppo",
                "status": "failed",
                "elapsed_seconds": 1104.0,
                "remaining_seconds": 20496.0,
            }
        )
    )
    (args.output / "il").mkdir()
    (args.output / "il/results.json").write_text(json.dumps({"finished": True, "updates": 100000}))
    (args.output / "il/final.pt").write_bytes(b"test completed IL; must remain unchanged")
    return args, recipe


def test_exact_pipeline_dppo_cli_accepts_moving_start_combined_evaluation(tmp_path, monkeypatch):
    from bicycle_sim.cli import train_pedaling_dppo as cli

    args, recipe = stopped_pipeline(tmp_path)
    calls = []

    def accepted(actual, policy, training):
        assert actual.preserve_moving_start and actual.combined_evaluation
        assert training.evaluation_steps == 2000
        assert actual.checkpoint == "final.pt"
        calls.append(actual)

    # Exercise argparse and every main() guard, not only run_ieee/environment_config.
    monkeypatch.setattr(sys, "argv", ["train", *recipe["commands"]["dppo"][3:], "--dry-run"])
    monkeypatch.setattr(cli, "run", accepted)
    cli.main()
    assert len(calls) == 1 and not (args.output / "dppo").exists()


def test_resume_launches_only_dppo_and_keeps_consumed_total_budget(tmp_path, monkeypatch):
    from bicycle_sim.cli import run_joint_dp_dppo as cli

    args, recipe = stopped_pipeline(tmp_path)
    calls = []

    def launched(command, deadline, reserve):
        assert command == recipe["commands"]["dppo"]
        assert 20490 < deadline - time.monotonic() <= 20496
        assert reserve == 60
        calls.append(command)
        return "finished"

    monkeypatch.setattr(sys, "argv", ["pipeline", "--output", str(args.output), "--resume"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cli, "run_stage", launched)
    cli.main()
    assert len(calls) == 1
    assert (args.output / "il/final.pt").read_bytes() == b"test completed IL; must remain unchanged"
    status = json.loads((args.output / "status.json").read_text())
    assert status["elapsed_seconds"] >= 1104
    assert status["remaining_seconds"] <= 20496
    event = json.loads((args.output / "resume_events.jsonl").read_text())
    assert event["budget_used_seconds"] == 1104


def test_resume_refuses_existing_dppo_or_changed_total_budget(tmp_path):
    args, recipe = stopped_pipeline(tmp_path)
    (args.output / "dppo").mkdir()
    with pytest.raises(ValueError, match="already has a run"):
        resume_state(args, recipe)
    with pytest.raises(ValueError, match="preserve"):
        resume_state(args, recipe | {"budget_seconds": 21601})
