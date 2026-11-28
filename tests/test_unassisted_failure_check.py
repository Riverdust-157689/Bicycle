"""Frozen checkpoint diagnostics preserve the six streams and all physical terminations."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from bicycle_sim.cli import check_unassisted_failures as cli


@pytest.fixture
def source(tmp_path, monkeypatch):
    run = tmp_path / "source"
    run.mkdir()
    for name in ["initial.pt", "best.pt", "final.pt"]:
        (run / name).write_bytes(name.encode())
    (run / "run.json").write_text(
        json.dumps(
            {
                "environment": {
                    "d_balance_support_scale": 0,
                    "crank_assistance_override": 0,
                    "d_load": {"kind": "road", "scale": 1},
                }
            }
        )
    )
    output = tmp_path / "check"
    monkeypatch.setattr(sys, "argv", ["check", "--run", str(run), "--output", str(output)])
    return run, output


def test_dry_run_has_initial_best_final_checkpoints_no_training_or_extra_noise(
    source, monkeypatch, capsys
):
    _, output = source
    monkeypatch.setattr(sys, "argv", sys.argv + ["--dry-run"])
    cli.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["actor_updates"] == plan["critic_updates"] == 0
    assert plan["physical_termination_enabled"]
    assert not output.exists()
    assert [j["checkpoint"] for j in plan["jobs"]] == ["initial.pt", "best.pt", "final.pt"]
    for job in plan["jobs"]:
        cmd = job["command"]
        assert "--continue-after-contact-failure" in cmd
        assert "--combined-evaluation" in cmd
        assert "--exploration" not in cmd


def test_requires_cuda_without_creating_fake_cpu_results(source, monkeypatch):
    _, output = source
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        cli.main()
    assert not output.exists()


def test_orchestration_reports_observed_continuation_and_preserves_checkpoint_hash(
    source, monkeypatch
):
    run, output = source
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    commands = []

    def execute(command, *, check):
        commands.append(command)
        p = Path(command[command.index("--output") + 1])
        p.mkdir()
        name = command[command.index("--checkpoint") + 1]
        (p / "run.json").write_text(
            json.dumps(
                {
                    "checkpoint_sha256": hashlib.sha256((run / name).read_bytes()).hexdigest(),
                }
            )
        )
        episodes = [
            {
                "initial_noise_seed": seed,
                "startup_protocol": {"duration_s": 2.2, "net_crank_turns": 0.2},
                "survived_horizon": False,
                "termination_diagnostic": {"end_reason": "physical_failure"},
                "recovery_diagnostic": {"recovered_events": 0},
            }
            for seed in [42, 100045, 200048, 43, 100046, 200049]
        ]
        (p / "validation.json").write_text(
            json.dumps(
                {
                    "finished": True,
                    "trials": [{"result": {"episodes": episodes}}],
                }
            )
        )

    monkeypatch.setattr(cli.subprocess, "run", execute)
    cli.main()
    result = json.loads((output / "comparison.json").read_text())
    assert result["finished"] and len(commands) == 3
    assert len(result["comparisons"]) == 3
    assert all(len(x["episodes"]) == 6 for x in result["comparisons"])
    assert not (output / "failure.json").exists()
