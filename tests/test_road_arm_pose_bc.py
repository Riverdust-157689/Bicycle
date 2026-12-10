"""Pose features discard global translation/yaw; zero residual preserves steering coordination."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_road_arm_pose_bc import ArmPoseActor, features, load_arm_pose


def metadata():
    return {
        "format": "road_arm_pose_table_residual_bc_v1",
        "input_dim": 63,
        "maps": {
            "pelvis_q": 7,
            "arm_q": list(range(14, 28)),
            "arm_v": list(range(12, 26)),
            "steer_q": 28,
            "steer_v": 26,
            "crank_q": 29,
            "crank_v": 27,
            "waist_q": [30, 31, 32],
            "waist_v": [28, 29, 30],
        },
        "arm_nominal_rad": [0.0] * 14,
        "input_mean": [0.0] * 63,
        "input_scale": [1.0] * 63,
        "residual_cap": [0.1] * 14,
        "table_angles": [-0.12, 0, 0.12],
        "table_actions": [[-0.2] * 14, [0.0] * 14, [0.2] * 14],
    }


def test_features_are_invariant_to_common_world_translation_and_yaw():
    meta = metadata()
    q = torch.zeros(1, 33)
    q[:, 3] = 1
    q[:, 10] = 1
    q[:, :3] = torch.tensor([2.0, 3.0, 0.4])
    q[:, 7:10] = torch.tensor([0.2, 0.1, 0.7])
    v = torch.zeros(1, 31)
    previous = torch.zeros(1, 14)
    ref = torch.tensor([0.02])
    expected = features(q, v, previous, ref, meta)
    angle = torch.tensor(1.2)
    c, s = angle.cos(), angle.sin()
    R = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    changed = q.clone()
    shift = torch.tensor([5.0, -4.0, 2.0])
    for start in [0, 7]:
        changed[:, start : start + 3] = q[:, start : start + 3] @ R.T + shift
        changed[:, start + 3 : start + 7] = torch.tensor(
            [(angle / 2).cos(), 0, 0, (angle / 2).sin()]
        )
    actual = features(changed, v, previous, ref, meta)
    assert actual.shape == (1, 63)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


def test_zero_initial_residual_is_exact_static_coordination_table():
    actor = ArmPoseActor(metadata())
    ref = torch.tensor([-0.12, -0.04, 0, 0.09, 0.12])
    raw = torch.randn(5, 63)
    torch.testing.assert_close(actor(raw, ref), actor.baseline(ref), atol=0, rtol=0)


def test_saved_pose_actor_and_metadata_reload_exactly(tmp_path):
    meta = metadata()
    actor = ArmPoseActor(meta)
    torch.nn.init.normal_(actor.net[-1].weight, std=0.01)
    (tmp_path / "preprocessing.json").write_text(json.dumps(meta))
    torch.save(actor.state_dict(), tmp_path / "model.pt")
    reloaded, _ = load_arm_pose(tmp_path)
    raw = torch.randn(4, 63)
    ref = torch.tensor([-0.08, -0.01, 0.03, 0.1])
    torch.testing.assert_close(actor(raw, ref), reloaded(raw, ref), rtol=0, atol=0)
