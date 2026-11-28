"""Repeat diagnostics keep weights/noise scope fixed and resume without rerunning."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bicycle_sim.cli import repeat_road_il_evaluation as cli


def test_repeated_evaluation_uses_same_actor_and_seed_and_reuses_completed_trials(
    tmp_path, monkeypatch
):
    source = tmp_path / "actor"
    source.mkdir()
    (source / "best.pt").write_bytes(b"unchanged weights")
    args = SimpleNamespace(
        run=source,
        checkpoint="best.pt",
        output=tmp_path / "repeated",
        seed=42,
        device="cuda:0",
        repeats=3,
        resume=False,
        prepare_only=False,
    )
    calls = []

    def child(command, check):
        assert check
        calls.append(command)
        folder = Path(command[command.index("--output") + 1])
        evaluation = folder / "evaluation/iteration0000_ddim"
        evaluation.mkdir(parents=True)
        passed = [3, 1, 2][len(calls) - 1]
        episodes = [
            {
                "initial_noise_seed": seed,
                "first_two_turns": {"qualified_demonstration": i < passed},
                "startup_protocol": {
                    "duration_s": 10.0,
                    "net_crank_turns": 2.1 if i < passed else 1.0,
                },
            }
            for i, seed in enumerate([42, 100045, 200048])
        ]
        (evaluation / "results.json").write_text(json.dumps({"episodes": episodes}))
        np.savez(
            evaluation / "first_decision.npz",
            initial_noise=np.zeros((3, 64, 35)),
            observations=np.full((3, 207), float(len(calls) - 1)),
        )
        (folder / "completion.json").write_text(json.dumps({"finished": True}))

    monkeypatch.setattr(cli.subprocess, "run", child)
    cli.run(args)
    result = json.loads((args.output / "results.json").read_text())
    assert result["all_three_passed_trials"] == 1
    assert result["passed_episodes"] == 6 and result["total_episodes"] == 9
    assert result["actor_updates"] == result["critic_updates"] == 0
    assert all(c[c.index("--seed") + 1] == "42" for c in calls)
    assert all("--preflight-only" in c and "--skip-exploration-preflight" in c for c in calls)
    differences = result["trials"][2]["first_decision_vs_trial00"]
    assert differences["initial_noise"]["exactly_equal"]
    assert differences["observations"]["max_abs_error"] == 2.0
    args.resume = True
    cli.run(args)
    assert len(calls) == 3
    assert (source / "best.pt").read_bytes() == b"unchanged weights"
    (source / "best.pt").write_bytes(b"different weights")
    with pytest.raises(ValueError, match="weights changed"):
        cli.run(args)
