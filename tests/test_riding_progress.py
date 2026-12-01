"""Playback boundaries must preserve task termination and requested duration."""

import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "progress_player", Path(__file__).resolve().parents[1] / "scripts/riding_progress_player.py"
)
player = importlib.util.module_from_spec(spec)
spec.loader.exec_module(player)


def recording(tmp_path, completed):
    folder = tmp_path / "recordings"
    folder.mkdir()
    (folder / "evaluation.json").write_text(
        json.dumps({"episodes": [{"completed": completed, "seconds": 0.04}]})
    )
    initial = {k: np.zeros((1, 2)) for k in ("qpos", "qvel", "ctrl")}
    np.savez_compressed(folder / "initial_states.npz", **initial)
    arrays = {k: np.arange(6).reshape(3, 1, 2) for k in initial}
    np.savez_compressed(folder / "states.npz", time_s=np.array([0.02, 0.04, 0.06]), **arrays)
    return tmp_path


def test_failure_stops_at_termination_with_last_frame(tmp_path):
    frames = list(player.recorded(recording(tmp_path, False), 0, 30))
    assert [f["time_s"] for f in frames] == [0, 0.02, 0.04]
    assert [f["done"] for f in frames] == [False, False, True]
    np.testing.assert_array_equal(frames[-1]["qpos"], [2, 3])


def test_short_playback_does_not_claim_a_later_failure(tmp_path):
    frames = list(player.recorded(recording(tmp_path, False), 0, 0.02))
    assert frames[-1]["time_s"] == 0.02 and not frames[-1]["done"]


def test_completed_recording_ends_without_failure(tmp_path):
    frames = list(player.recorded(recording(tmp_path, True), 0, 30))
    assert frames[-1]["time_s"] == 0.04 and not frames[-1]["done"]
