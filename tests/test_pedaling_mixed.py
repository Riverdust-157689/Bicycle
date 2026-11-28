"""Expert mixing keeps action contracts, provenance and empirical row weights."""

import json
import sys

import numpy as np
import pytest

from bicycle_sim.rl.pedaling_mixed import (
    PROTOCOL,
    deduplicate_episodes,
    digest,
    load_mixed_dataset,
    split_mixed_validation,
)


def episode(values, action=0.0, label="source"):
    x = np.zeros((len(values), 207), dtype=np.float32)
    x[:, 0] = values
    return {
        "observations": x,
        "actions": np.full((len(values), 35), action, dtype=np.float32),
        "kind": "fixture",
        "label": label,
    }


def test_exact_cross_episode_duplicates_are_removed_without_dropping_within_episode_dwell():
    arrays, records = deduplicate_episodes([episode([0, 0], label="a"), episode([0, 1], label="b")])
    assert len(arrays["actions"]) == 3
    assert records[0]["rows"] == 2 and records[0]["duplicate_rows"] == 0
    assert records[1]["rows"] == 1 and records[1]["duplicate_rows"] == 1
    np.testing.assert_array_equal(arrays["episode_id"], [0, 0, 1])
    np.testing.assert_array_equal(arrays["source_step"], [0, 1, 1])
    np.testing.assert_allclose(arrays["sampling_weight"], 1 / 3)


def test_same_observation_with_different_expert_action_is_not_a_duplicate():
    arrays, _ = deduplicate_episodes([episode([0], action=0), episode([0], action=0.1)])
    assert len(arrays["actions"]) == 2


@pytest.mark.parametrize("problem", ["nan", "range", "shape"])
def test_invalid_labels_cannot_enter_the_mixture(problem):
    data = episode([0, 1])
    if problem == "nan":
        data["observations"][0, 0] = np.nan
    elif problem == "range":
        data["actions"][0, 0] = 2
    else:
        data["actions"] = data["actions"][:, :34]
    with pytest.raises(ValueError):
        deduplicate_episodes([data])


@pytest.fixture
def packed(tmp_path):
    arrays, records = deduplicate_episodes([episode([0, 1]), episode([2], label="other")])
    raw = tmp_path / "raw.npz"
    np.savez_compressed(raw, observations=arrays["observations"], actions=arrays["actions"])
    for record in records:
        record.update(source_file=str(raw), sha256=digest(raw))
    np.savez_compressed(tmp_path / "labels.npz", **arrays)
    (tmp_path / "scene.xml").write_text("<mujoco/>")
    meta = {"protocol": PROTOCOL, "environment": {}, "transitions": 3, "episodes": records}
    manifest = {
        "protocol": PROTOCOL,
        "labels_sha256": digest(tmp_path / "labels.npz"),
        "scene_sha256": digest(tmp_path / "scene.xml"),
    }
    (tmp_path / "run.json").write_text(json.dumps(meta))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_packed_data_loader_checks_sources_and_preserves_uniform_weights(packed):
    arrays, _, audit = load_mixed_dataset(packed)
    assert len(arrays["actions"]) == 3
    assert len(audit["episodes"]) == 2
    assert arrays["sampling_weight"].sum() == pytest.approx(1)
    (packed / "raw.npz").write_bytes(b"changed raw source")
    with pytest.raises(ValueError, match="Raw expert source changed"):
        load_mixed_dataset(packed)


def test_packed_data_cannot_be_modified_after_preparation(packed):
    (packed / "labels.npz").write_bytes(b"changed labels")
    with pytest.raises(ValueError, match="checksum"):
        load_mixed_dataset(packed)


def test_explicit_gpu_training_never_falls_back_to_cpu(tmp_path, monkeypatch):
    from bicycle_sim.cli import train_pedaling_mixed_il as cli

    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    output = tmp_path / "gpu_run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--dataset",
            str(tmp_path / "unused"),
            "--output",
            str(output),
            "--device",
            "cuda:0",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert not output.exists()


def test_validation_holds_out_whole_episodes_without_mutating_packed_audit(packed):
    arrays, _, audit = load_mixed_dataset(packed)
    original = json.dumps(audit, sort_keys=True)
    train, val, train_audit, split = split_mixed_validation(arrays, audit, [1])
    np.testing.assert_array_equal(train["episode_id"], [0, 0])
    np.testing.assert_array_equal(val["episode_id"], [1])
    assert train["sampling_weight"].sum() == pytest.approx(1)
    assert val["sampling_weight"].sum() == pytest.approx(1)
    assert split["training_transitions"] == 2
    assert split["validation_transitions"] == 1
    assert train_audit["episodes"][0]["sampling_fraction"] == 1
    assert json.dumps(audit, sort_keys=True) == original
    all_train, no_val, _, _ = split_mixed_validation(arrays, audit, [])
    assert no_val is None and len(all_train["actions"]) == 3


@pytest.mark.parametrize("ids", [[99], [1, 1], [0, 1]])
def test_invalid_validation_split_is_rejected(packed, ids):
    arrays, _, audit = load_mixed_dataset(packed)
    with pytest.raises(ValueError):
        split_mixed_validation(arrays, audit, ids)


def test_default_split_uses_historical_whole_validation_episodes(packed):
    arrays, _, audit = load_mixed_dataset(packed)
    for e in audit["episodes"]:
        e["source_run"] = str(packed)
    audit["episodes"][1]["original_split"] = "validation"
    train, val, _, split = split_mixed_validation(arrays, audit)
    assert len(train["actions"]) == 2 and len(val["actions"]) == 1
    assert split["validation_episode_ids"] == [1]


def test_periodic_policy_weights_and_best_use_held_out_loss_and_train_only_statistics(tmp_path):
    from types import SimpleNamespace

    import torch
    from gymnasium.spaces import Box

    from bicycle_sim.cli.train_pedaling_startup_il import train
    from bicycle_sim.rl.pedaling_il import group_loss
    from bicycle_sim.rl.skrl_agents import Policy

    source = tmp_path / "data"
    source.mkdir()
    (source / "scene.xml").write_text("<mujoco/>")
    (source / "manifest.json").write_text(json.dumps({"leg_limits_rad": [[-1, 1]] * 12}))
    rng = np.random.default_rng(42)
    arrays = {
        "observations": rng.normal(size=(12, 207)).astype(np.float32),
        "actions": rng.uniform(-0.5, 0.5, size=(12, 35)).astype(np.float32),
        "sampling_weight": np.full(12, 1 / 12),
        "episode_id": np.zeros(12, dtype=int),
    }
    validation = {
        "observations": rng.normal(3, 1, size=(4, 207)).astype(np.float32),
        "actions": rng.uniform(-0.5, 0.5, size=(4, 35)).astype(np.float32),
    }
    output = tmp_path / "il"
    output.mkdir()
    args = SimpleNamespace(
        dataset=source,
        output=output,
        device="cpu",
        seed=42,
        threads=1,
        updates=2000,
        batch_size=4,
        learning_rate=3e-4,
        log_every=750,
        save_every=1000,
        eval_every=500,
    )
    train(args, arrays, {"hidden_dims": [8, 8]}, {}, validation=validation)
    history = json.loads((output / "training_history.json").read_text())
    evaluated = [r for r in history if r["validation_evaluated"]]
    assert [r["update"] for r in evaluated] == [500, 1000, 1500, 2000]
    best = min(evaluated, key=lambda r: r["validation_loss"])
    result = json.loads((output / "results.json").read_text())
    assert result["best_validation_update"] == best["update"]
    assert result["best_validation_loss"] == best["validation_loss"]
    assert result["validation_transitions"] == 4
    assert set(result["checkpoints"]) == {
        "checkpoint_1000.pt",
        "checkpoint_2000.pt",
        "best.pt",
        "final.pt",
    }
    checkpoint = torch.load(output / "best.pt", weights_only=True)
    assert set(checkpoint) == {"policy"}
    policy = Policy(
        Box(-np.inf, np.inf, (207,), np.float32),
        Box(-1, 1, (35,), np.float32),
        "cpu",
        [8, 8],
        raw_gaussian=True,
    )
    policy.load_state_dict(checkpoint["policy"])
    with torch.no_grad():
        vp = policy.net(torch.from_numpy(validation["observations"]))
        actual_loss = float(group_loss(vp, torch.from_numpy(validation["actions"])))
    assert actual_loss == pytest.approx(best["validation_loss"], rel=1e-5, abs=1e-7)
    with np.load(output / "input_normalization.npz") as saved:
        np.testing.assert_allclose(saved["mean"], arrays["observations"].mean(0), atol=2e-7)
    final = torch.load(output / "final.pt", weights_only=True)["policy"]
    periodic = torch.load(output / "checkpoint_2000.pt", weights_only=True)["policy"]
    assert all(torch.equal(final[k], periodic[k]) for k in final)
