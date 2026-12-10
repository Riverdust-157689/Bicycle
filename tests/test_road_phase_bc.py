"""Chunk labels must stay in their source episode and use the deployment command clock."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PATH = Path(__file__).resolve().parents[1] / "scripts/train_road_phase_bc.py"
spec = importlib.util.spec_from_file_location("road_phase_bc", PATH)
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)


def source(n, shift=0):
    before = np.zeros((n, 12), dtype=np.float32)
    before[:] = shift + np.arange(n)[:, None] * 0.01
    return {
        "actions": np.zeros((n, 35)),
        "step": np.arange(n),
        "qpos_before": np.zeros((n, 13)),
        "qvel_before": np.zeros((n, 13)),
        "leg_target_before": before,
        "leg_target_after": before + 0.01,
    }


def model():
    return SimpleNamespace(joint=lambda name: SimpleNamespace(qposadr=[12], dofadr=[12]))


MAPS = {"leg_q": np.arange(12), "leg_v": np.arange(12)}


def test_clock_integrates_startup_rate_and_is_continuous():
    t = np.array([0.0, 1.5, 3.0, 4.0])
    angle = 3.7 * np.array([0, 0.375, 1.5, 2.5])
    expected = np.c_[np.sin(angle), np.cos(angle), [0, 0.5, 1, 1], t / 20]
    np.testing.assert_allclose(bc.context(t), expected, atol=1e-6)
    assert np.max(np.abs(bc.context([3.0 - 1e-6]) - bc.context([3.0 + 1e-6]))) < 1e-5


def test_chunks_never_cross_independent_correction_branches():
    runs = [(source(5), 0, {}), (source(4, 2), 35, {})]
    x, y, times, lineage = bc.make_windows(runs, MAPS, model(), 3, True)
    assert x.shape == (5, 43) and y.shape == (5, 3, 12)
    np.testing.assert_allclose(
        y, np.broadcast_to(np.array([0.01, 0.02, 0.03])[None, :, None], y.shape), atol=2e-7
    )
    np.testing.assert_allclose(times, [0, 0.02, 0.04, 0.70, 0.72])
    np.testing.assert_allclose(x[:, 39:], bc.context(times), atol=1e-7)
    assert [p["windows"] for p in lineage] == [3, 2]


def test_future_states_do_not_leak_into_current_policy_inputs():
    raw = source(5)
    first = bc.make_windows([(raw, 0, {})], MAPS, model(), 3, False)
    raw["qpos_before"][1:] = 9
    second = bc.make_windows([(raw, 0, {})], MAPS, model(), 3, False)
    np.testing.assert_array_equal(first[0][0], second[0][0])
    np.testing.assert_array_equal(first[1], second[1])


def test_serialized_network_retains_all_future_joint_targets(tmp_path):
    torch.manual_seed(2026)
    net = bc.make_network(43, 12)
    x = torch.randn(2, 43)
    torch.save(net.state_dict(), tmp_path / "model.pt")
    restored = bc.make_network(43, 12)
    restored.load_state_dict(torch.load(tmp_path / "model.pt", weights_only=True))
    torch.testing.assert_close(net(x), restored(x), atol=0, rtol=0)
    assert restored(x).reshape(2, 12, 12).shape == (2, 12, 12)


def test_runtime_features_match_training_features_at_correction_time():
    raw = source(1)
    raw["qpos_before"][0] = np.linspace(-0.2, 0.5, 13)
    raw["qvel_before"][0] = np.linspace(-1, 2, 13)
    raw["leg_target_before"][0] = 0.3
    env = SimpleNamespace(
        q=torch.tensor(raw["qpos_before"], dtype=torch.float32),
        v=torch.tensor(raw["qvel_before"], dtype=torch.float32),
        leg_target=torch.tensor(raw["leg_target_before"]),
        maps=MAPS,
        crank_q=12,
        spins=[12],
        length=torch.tensor([35]),
        dt=0.02,
    )
    expected, _, _, _ = bc.make_windows([(raw, 35, {})], MAPS, model(), 1, True)
    actual = bc.actor_input(
        env, {"phase_context": True, "command_cadence_rad_s": 3.7, "command_ramp_s": 3.0}
    )
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-7)


def parent_checkpoint(folder):
    torch.manual_seed(123)
    net = bc.make_network(39, 1)
    torch.save(net.state_dict(), folder / "model.pt")
    meta = {
        "physics_fingerprint": "fixed_physics",
        "environment": {"seed": 2026},
        "phase_context": False,
        "horizon": 1,
        "joint_names": bc.LEG_NAMES,
        "feature_order": bc.feature_names(False),
        "target_representation": "each future executed target minus current previous target",
        "crank_convention": "absolute crank_spin hinge angle; no initial-angle subtraction",
        "input_mean": np.linspace(-1, 1, 39).tolist(),
        "input_scale": [0.2] * 39,
        "output_mean_rad": [[0.001] * 12],
        "output_scale_rad": [[0.01] * 12],
    }
    (folder / "preprocessing.json").write_text(json.dumps(meta))
    return net, meta


def test_restored_parent_preserves_physical_targets_and_all_normalizers(tmp_path):
    net, meta = parent_checkpoint(tmp_path)
    restored = bc.make_network(39, 1)
    returned = bc.restore_initial(
        tmp_path,
        restored,
        fingerprint="fixed_physics",
        phase_context=False,
        horizon=1,
        environment={"seed": 2026},
    )
    assert returned == meta
    raw = torch.linspace(-0.5, 0.5, 39)[None]
    normal = (raw - torch.tensor(meta["input_mean"])) / torch.tensor(meta["input_scale"])

    def decoded(policy):
        return policy(normal) * torch.tensor(meta["output_scale_rad"]) + torch.tensor(
            meta["output_mean_rad"]
        )

    torch.testing.assert_close(decoded(net), decoded(restored), atol=0, rtol=0)


@pytest.mark.parametrize("wrong", ["physics", "feature_order"])
def test_warmstart_rejects_changed_physics_or_feature_meaning(tmp_path, wrong):
    _, meta = parent_checkpoint(tmp_path)
    if wrong == "feature_order":
        meta["feature_order"][0:2] = meta["feature_order"][1::-1]
        (tmp_path / "preprocessing.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="semantics differ"):
        bc.restore_initial(
            tmp_path,
            bc.make_network(39, 1),
            fingerprint="wrong" if wrong == "physics" else "fixed_physics",
            phase_context=False,
            horizon=1,
            environment={"seed": 2026},
        )


def test_output_only_update_preserves_hidden_layers(tmp_path):
    net, _ = parent_checkpoint(tmp_path)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    params = bc.update_parameters(net, "output")
    optimizer = torch.optim.Adam(params, lr=1e-4)
    net(torch.randn(8, 39)).square().mean().backward()
    optimizer.step()
    for k, v in net.state_dict().items():
        if not k.startswith("4."):
            torch.testing.assert_close(v, before[k], atol=0, rtol=0)
    assert any(
        not torch.equal(v, before[k]) for k, v in net.state_dict().items() if k.startswith("4.")
    )
