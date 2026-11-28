"""Validation scheduling and fail-closed provenance, with no simulated GPU trials."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from bicycle_sim.cli import validate_pedaling_diffusion as cli
from bicycle_sim.rl.contact_power import CONTACT_ONLY_PROTOCOL, POWER_DISABLED
from bicycle_sim.rl.pedaling_diffusion import FAMILY, DiffusionSettings, PedalingDiffusion


def test_schedule_prioritizes_zero_phase_and_does_not_repeat_cases():
    assert cli.validation_cases([60, 0], [43, 42]) == [(0, 43), (0, 42), (60, 43), (60, 42)]
    assert len(cli.validation_cases([0, 60, 120, 180, 240, 300], [42, 43, 44])) == 18
    for phases, seeds in [([0, 0], [42]), ([0], [42, 42]), ([], [42]), ([10], [42]), ([0], [-1])]:
        with pytest.raises(ValueError):
            cli.validation_cases(phases, seeds)


@pytest.fixture
def run_dir(tmp_path):
    source = tmp_path / "policy"
    source.mkdir()
    settings = DiffusionSettings(channels=8, embedding_dim=16)
    model = PedalingDiffusion(settings)
    torch.save(
        {"policy_family": FAMILY, "settings": asdict(settings), "policy": model.state_dict()},
        source / "final.pt",
    )
    (source / "run.json").write_text(
        json.dumps({"policy_family": FAMILY, "diffusion": asdict(settings)})
    )
    return source


def test_dry_run_lists_corrected_cases_without_cuda_or_output(
    run_dir, tmp_path, monkeypatch, capsys
):
    output = tmp_path / "validation"
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys, "argv", ["validate", "--run", str(run_dir), "--output", str(output), "--dry-run"]
    )
    cli.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["total_trials"] == 18 and plan["power_definition"] == POWER_DISABLED
    assert [c["phase_deg"] for c in plan["cases"][:3]] == [0, 0, 0]
    for c in plan["cases"]:
        assert c["command"][c["command"].index("--power-definition") + 1] == "disabled"
    assert not output.exists()


def test_real_validation_never_silently_uses_cpu(run_dir, tmp_path, monkeypatch):
    output = tmp_path / "validation"
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["validate", "--run", str(run_dir), "--output", str(output)])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2 and not output.exists()


def test_wrong_worker_power_definition_is_recorded_as_failure(run_dir, tmp_path, monkeypatch):
    output = tmp_path / "validation"
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate",
            "--run",
            str(run_dir),
            "--output",
            str(output),
            "--phases",
            "0",
            "--sampling-seeds",
            "42",
        ],
    )

    def worker(args, check):
        assert check
        path = output / "phase000/seed42"
        path.mkdir(parents=True)
        (path / "results.json").write_text(json.dumps({"power_definition": "wrong"}))
        (path / "run.json").write_text(json.dumps({"power_definition": "wrong"}))

    monkeypatch.setattr(cli.subprocess, "run", worker)
    with pytest.raises(ValueError, match="retired contact work"):
        cli.main()
    saved = json.loads((output / "validation.json").read_text())
    assert not saved["finished"] and saved["completed_trials"] == 0 and saved["failure"]


def test_summary_keeps_prefix_success_distinct_from_whole_horizon():
    rows = [
        {
            "phase_deg": 0,
            "net_crank_turns": turns,
            "first_two_turns_passed": prefix,
            "whole_horizon_passed": whole,
            "legacy_first_two_turns_passed": False,
        }
        for turns, prefix, whole in [(3.0, True, False), (7.0, True, True), (0.3, False, False)]
    ]
    report = cli.summarize(rows)["0"]
    assert report["trials"] == 3 and report["first_two_turns_passed"] == 2
    assert report["whole_horizon_passed"] == 1 and "legacy_first_two_turns_passed" not in report
    assert report["minimum_net_turns"] == 0.3


def test_runner_saves_contact_only_counts_without_work_statistics(run_dir, tmp_path, monkeypatch):
    output = tmp_path / "validation"
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate",
            "--run",
            str(run_dir),
            "--output",
            str(output),
            "--phases",
            "0",
            "--sampling-seeds",
            "42",
            "43",
        ],
    )

    def worker(args, check):
        target = Path(args[args.index("--output") + 1])
        seed = int(args[args.index("--sampling-seed") + 1])
        target.mkdir(parents=True)
        whole = {
            "qualified_demonstration": True,
            "duration_s": 20.0,
            "net_crank_turns": 7.0,
            "failed_gates": [],
        }
        first = {"qualified_demonstration": True, "duration_s": 5.0}
        result = {
            "power_definition": POWER_DISABLED,
            "qualification_protocol": CONTACT_ONLY_PROTOCOL,
            "contact_work_statistics": False,
            "contact_work_reward": False,
            "startup_protocol": whole,
            "first_two_turns": first,
            "requested_steps_completed": True,
            "executed_steps": 1000,
            "stop_reason": "requested_steps_complete",
            "diffusion_sampling": {
                "sampling_seed": seed,
                "execution_horizon": 4,
                "sampling_seconds": 1.0,
            },
        }
        (target / "results.json").write_text(json.dumps(result))
        (target / "run.json").write_text(
            json.dumps(
                {
                    "power_definition": POWER_DISABLED,
                    "qualification_protocol": CONTACT_ONLY_PROTOCOL,
                    "contact_work_statistics": False,
                    "contact_work_reward": False,
                    "checkpoint": str(run_dir / "final.pt"),
                    "initialization": {"phase_deg": 0},
                }
            )
        )

    monkeypatch.setattr(cli.subprocess, "run", worker)
    cli.main()
    report = json.loads((output / "validation.json").read_text())
    assert report["finished"] and report["completed_trials"] == 2
    assert report["by_phase"]["0"]["whole_horizon_passed"] == 2
    assert "legacy_first_two_turns_passed" not in report["by_phase"]["0"]
