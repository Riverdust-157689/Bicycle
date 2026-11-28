"""Loop gates must reject rocking, retain best actors and stop bounded work."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bicycle_sim.control.il_recovery_loop import (
    ContactDegradation,
    anchor_for_event,
    improves,
    stalled,
    success,
)


def result(turns, passed=0):
    return {
        "episodes": [
            {
                "startup_protocol": {"net_crank_turns": t},
                "first_two_turns": {"qualified_demonstration": i < passed},
            }
            for i, t in enumerate(turns)
        ]
    }


def test_success_uses_three_safe_two_turn_episodes_not_survival_or_distance():
    assert not success(result([0.02, 0.01, 0.1]))
    assert not success(result([5, 5, 5], 2))
    assert success(result([2.1, 2.2, 2.3], 3))
    assert improves([2, 0.5, 0], [1, 2, 1])
    assert not improves([1, 1.01, 0.01], [1, 1, 0])
    assert not improves([0, 2, 2], [1, 0.1, 0])


def test_anchor_is_recent_safe_pre_failure_state_and_stall_is_not_a_cycle():
    assert anchor_for_event({10: None, 20: None, 30: None, 35: None}, 40, 0.02) == 30
    assert anchor_for_event({10: None}, 100, 0.02) is None
    assert stalled([0.01] * (201), 0.02)
    assert not stalled([i * 0.01 for i in range(201)], 0.02)


@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("success", "success"),
        ("stagnant", "stagnation"),
        ("timeout", "budget_exhausted"),
        ("inheritance", "success"),
        ("continuation", "success"),
    ],
)
def test_orchestrator_stops_and_preserves_champion(tmp_path, monkeypatch, scenario, expected):
    from bicycle_sim.cli import run_road_il_recovery_loop as cli

    source = tmp_path / "source"
    source.mkdir()
    (source / "best.pt").write_bytes(b"original")
    cfg = {"pedaling_planning_mode": "supported_road"}
    (source / "run.json").write_text(
        json.dumps({"training": {"window_sampling": "uniform"}, "environment": cfg})
    )
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "labels.npz").write_bytes(b"labels")
    monkeypatch.setattr(
        cli, "load_mixed_dataset", lambda p: ({}, cfg, {"episodes": [{"episode_id": 0}]})
    )

    def accumulate(datasets, path):
        path.mkdir()
        (path / "manifest.json").write_text("{}")

    monkeypatch.setattr(cli, "accumulate", accumulate)
    killed = []
    monkeypatch.setattr(cli.os, "killpg", lambda pid, sig: killed.append(sig))
    args = SimpleNamespace(
        run=source,
        checkpoint="best.pt",
        dataset=dataset,
        output=tmp_path / "loop",
        budget_seconds=9 if scenario == "timeout" else 3600,
        updates=100000,
        patience=2,
        max_rounds=5,
        seed=42,
        device="cuda:0",
        resume=False,
        prepare_only=False,
    )
    if scenario == "inheritance":
        args.update_schedule = cli.UPDATE_SCHEDULE
        args.patience = 3
    if scenario == "continuation":
        args.continue_from = tmp_path / "previous.json"
        args.continue_from.write_text(
            json.dumps(
                {
                    "plan": {"version": 2},
                    "status": "no_usable_corrections",
                    "used_seconds": 2687.5,
                    "rounds": [{"done": True, "evaluations": [{"success": False}]}] * 6,
                    "datasets": [str(dataset)],
                    "best": {"run": str(source), "checkpoint": "best.pt", "score": [1, 0.5, 0.5]},
                }
            )
        )
        args.update_schedule = cli.UPDATE_SCHEDULE
        args.early_recovery = True
        args.max_rounds = 10
    if scenario == "timeout":
        clock = {"t": 0}

        def now():
            clock["t"] += 0.5
            return clock["t"]

        monkeypatch.setattr(cli.time, "monotonic", now)
    commands = []

    class Process:
        pid = 99999
        returncode = 0

        def __init__(self, cmd, **kw):
            commands.append(cmd)
            self.timeout = scenario == "timeout"
            if self.timeout:
                return
            folder = Path(cmd[cmd.index("--output") + 1])
            folder.mkdir(parents=True)
            module = cmd[2]
            if module.endswith("train_pedaling_dppo"):
                r = (
                    result([2.1, 2.1, 2.1], 3)
                    if scenario in ("success", "continuation") and "round001" in str(folder)
                    else result([2.1, 0.5, 0.5], 1)
                )
                if scenario == "stagnant" and "round000" not in str(folder):
                    r = result([2.1, 0.2, 0.2], 1)
                if scenario == "inheritance":
                    round_index = int(folder.parent.name.removeprefix("round"))
                    r = [
                        result([2.1, 0.5, 0.5], 1),
                        result([0.2] * 3),
                        result([2.1, 2.1, 0.5], 2),
                        result([2.1] * 3, 3),
                    ][round_index]
                target = folder / "evaluation/iteration0000_ddim"
                target.mkdir(parents=True)
                (target / "results.json").write_text(json.dumps(r))
                (folder / "completion.json").write_text(json.dumps({"finished": True}))
            elif module.endswith("collect_road_a_corrections"):
                (folder / "dataset").mkdir()
                (folder / "dataset/manifest.json").write_text("{}")
                (folder / "manifest.json").write_text(
                    json.dumps(
                        {
                            "finished": True,
                            "error": None,
                            "branches": [{"report": {"accepted_correction": True}}],
                        }
                    )
                )
            else:
                (folder / "best.pt").write_bytes(b"new")
                (folder / "final.pt").write_bytes(b"new-final")
                (folder / "run.json").write_text((source / "run.json").read_text())
                (folder / "results.json").write_text(json.dumps({"finished": True}))

        def poll(self):
            return None if self.timeout else 0

        def wait(self, timeout=None):
            return 130

    monkeypatch.setattr(cli.subprocess, "Popen", Process)
    cli.run(args)
    state = json.loads((args.output / "loop.json").read_text())
    assert state["status"] == expected
    if scenario == "stagnant":
        assert (args.output / "best.pt").read_bytes() == b"original"
        assert state["stale_rounds"] == 2
    if scenario == "timeout":
        assert killed
    else:
        # Resuming a terminal loop runs no more children and keeps its budget.
        before = len(commands)
        args.resume = True
        cli.run(args)
        assert len(commands) == before
    if scenario == "inheritance":
        training = [c for c in commands if c[2].endswith("train_pedaling_diffusion")]
        assert [c[c.index("--updates") + 1] for c in training] == [
            "50000",
            "30000",
            "20000",
            "15000",
        ]
        assert "--initialize-from" not in training[0]
        parents = [Path(c[c.index("--initialize-from") + 1]) for c in training[1:]]
        assert [p.parent.parent.name for p in parents] == ["round000", "round000", "round002"]
        assert all(c[c.index("--window-sampling") + 1] == "correction-floor" for c in training)
        assert all("--deduplicate-windows" in c for c in training)
        assert state["rounds"][1]["improved"] is False
    if scenario == "continuation":
        training = [c for c in commands if c[2].endswith("train_pedaling_diffusion")]
        assert len(training) == 1
        assert training[0][training[0].index("--updates") + 1] == "5000"
        assert training[0][training[0].index("--initialize-from") + 1] == str(source / "best.pt")
        assert 2687.5 <= state["used_seconds"] < 2700
        collecting = [c for c in commands if c[2].endswith("collect_road_a_corrections")]
        assert all("--early-recovery" in c for c in collecting)
        assert state["plan"]["update_offset"] == 5


def test_degradation_debounces_brief_unloading_and_resets_on_recovery():
    detector = ContactDegradation(0.02)
    good = {"max_foot_position_error_m": [0.01, 0.02], "correct_foot_loaded_fraction": [1, 1]}
    bad = dict(good, correct_foot_loaded_fraction=[0, 1])
    for _ in range(9):
        assert not detector.update(bad)
    assert not detector.update(good)
    for _ in range(9):
        assert not detector.update(bad)
    assert detector.update(bad)
    assert not detector.update(good)
    drift = dict(good, max_foot_position_error_m=[0.031, 0.01])
    for _ in range(9):
        assert not detector.update(drift)
    assert detector.update(drift)


@pytest.mark.parametrize("event,last_safe", [(336, 275), (250, 95), (544, 355)])
def test_longer_window_recovers_previous_missed_safe_boundaries(event, last_safe):
    candidates = {last_safe: None}
    assert anchor_for_event(candidates, event, 0.02) is None
    assert anchor_for_event(candidates, event, 0.02, lookback_seconds=4) == last_safe
    assert anchor_for_event({event - 5: None}, event, 0.02, lookback_seconds=4) is None
    assert anchor_for_event({event - 201: None}, event, 0.02, lookback_seconds=4) is None
