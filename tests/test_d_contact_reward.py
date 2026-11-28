"""Contact shaping must prefer actual pedaling and reject cross-side hand placement."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.cli.analyze_rider_feet import audit_feet
from bicycle_sim.rl.d_contact_reward import (
    DIAGNOSTIC_KEYS,
    ContactGeometry,
    negative_rate_bound,
    surface_frames,
)
from bicycle_sim.rl.d_curriculum import riding_reward, validate_d_config
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

CFG = json.loads(Path("configs/rl/bicycle_d_zero_start_contact_ppo.json").read_text())


@pytest.fixture(scope="module")
def model_setup():
    m, q, ctrl, maps = build_rider_model(CFG)
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = q, ctrl
    mujoco.mj_forward(m, d)
    data = SimpleNamespace(
        **{
            name: torch.tensor(getattr(d, name).copy()).float()[None]
            for name in ("xpos", "xmat", "geom_xpos")
        }
    )
    geometry = ContactGeometry(m, q, CFG["d_contact_reward"], "cpu")
    target = torch.tensor(ctrl[maps["leg_act"]]).float()[None]
    actual = torch.tensor(q[maps["leg_q"]]).float()[None]
    limits = torch.tensor(m.actuator_ctrlrange[maps["leg_act"]]).float()
    return m, q, geometry, data, target, actual, limits


def measure(setup, data=None):
    _, _, geometry, original, target, actual, limits = setup
    return geometry.measure(original if data is None else data, target, actual, limits)


def ideal_state(n=1):
    return {
        "foot_pose": torch.ones(n, 2),
        "hand_pose": torch.ones(n, 2),
        "hand_region": torch.ones(n, 2),
        "tracking_cost": torch.zeros(n),
        "limit_cost": torch.zeros(n),
        "limit_fraction": torch.zeros(n),
    }


def reward(*, speed=2.0, crank=3.7037037037, power=30.0, state=None, aux=1, fingers=None):
    terms = {}
    result = riding_reward(
        torch.eye(3)[None],
        torch.tensor([[speed, 0.0, 0.0]]),
        torch.zeros(1, 3),
        torch.zeros(1, 35),
        torch.zeros(1, 35),
        torch.ones(1, 2) * 10,
        torch.ones(1, 6) * 10 if fingers is None else fingers,
        torch.tensor([crank]),
        torch.tensor([power]),
        aux,
        CFG,
        contact_state=ideal_state() if state is None else state,
        terms=terms,
    )
    return result, terms


def test_config_preserves_physics_and_prioritizes_contact_over_other_positive_terms(model_setup):
    validate_d_config(CFG)
    m = model_setup[0]
    ref = json.loads(Path(CFG["whole_body_reference_path"]).read_text())
    assert model_fingerprint(m) == ref["model_fingerprint"]
    assert m.neq == 0
    s = CFG["d_contact_reward"]
    contact = sum(
        s[k] for k in ("foot_contact_weight", "grasp_contact_weight", "hand_region_weight")
    )
    other = sum(s[k] for k in ("speed_weight", "crank_speed_weight"))
    assert contact / (contact + other) == pytest.approx(2 / 3)
    assert CFG["failure_penalty"] == 6
    assert negative_rate_bound(s) == pytest.approx(0.25)
    assert CFG["failure_penalty"] > CFG["episode_seconds"] * negative_rate_bound(s)


@pytest.mark.parametrize(
    "change",
    [
        {"failure_penalty": 4},
        {"d_reward_version": 3},
        {"speed_objective": dict(CFG["speed_objective"], low_speed_penalty_weight=1)},
        {"d_contact_reward": dict(CFG["d_contact_reward"], hand_region_halfwidth_m=[0.1])},
        {"d_contact_reward": dict(CFG["d_contact_reward"], grasp_position_scale_m=0)},
        {"d_contact_reward": dict(CFG["d_contact_reward"], speed_weight=20)},
    ],
)
def test_invalid_scales_and_suicide_incentive_are_rejected(change):
    with pytest.raises(ValueError):
        validate_d_config(dict(CFG, **change))


def test_accepted_reference_is_inside_each_own_hand_region(model_setup):
    state = measure(model_setup)
    torch.testing.assert_close(state["foot_pose"], torch.ones(1, 2))
    torch.testing.assert_close(state["hand_pose"], torch.ones(1, 2))
    torch.testing.assert_close(state["hand_region"], torch.ones(1, 2))


def test_wrong_side_and_outside_grasp_lose_credit_even_with_large_forces(model_setup):
    _, _, geometry, original, *_ = model_setup
    data = copy.deepcopy(original)
    displacement = data.geom_xpos[:, geometry.grips[1]] - data.geom_xpos[:, geometry.grips[0]]
    data.xpos[:, geometry.wrists[0]] += displacement
    state = measure(model_setup, data)
    assert state["hand_region"][0, 0] == 0
    assert state["hand_region"][0, 1] == 1
    result, terms = reward(state=state, fingers=torch.full((1, 6), 1e5))
    assert terms["d_grasp_contact_reward_rate"] == 0
    assert terms["d_hand_region_reward_rate"] == 0
    assert result[0] < reward()[0][0]
    assert terms["d_both_hands_in_region"] == 0


def test_geometry_follows_rigid_motion_instead_of_initial_world_location(model_setup):
    _, _, _, original, *_ = model_setup
    data = copy.deepcopy(original)
    angle = 0.8
    R = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    ).float()
    shift = torch.tensor([2.0, -3.0, 1.0])
    data.xpos = data.xpos @ R.T + shift
    data.geom_xpos = data.geom_xpos @ R.T + shift
    data.xmat = (R @ data.xmat.reshape(1, -1, 3, 3)).reshape_as(data.xmat)
    moved, original_state = measure(model_setup, data), measure(model_setup)
    for key in ("foot_pose", "hand_pose", "hand_region"):
        torch.testing.assert_close(moved[key], original_state[key], atol=2e-6, rtol=1e-5)


def test_upward_pedal_face_does_not_invert_shoe_target_when_pedal_flips():
    identity = torch.eye(3).reshape(1, 1, 3, 3)
    flipped = identity @ torch.diag(torch.tensor([1.0, -1, -1]))
    up = torch.tensor([[0.0, 0, 1]])
    torch.testing.assert_close(surface_frames(flipped, up), surface_frames(identity, up))
    assert torch.linalg.det(surface_frames(flipped, up)) == 1


def test_stationary_contact_has_no_alive_or_contact_income_but_pedaling_does():
    stationary, terms = reward(speed=0, crank=0, power=0)
    assert stationary[0] == 0
    assert terms["d_speed_reward_rate"] == 0
    assert terms["d_foot_contact_reward_rate"] == 0
    assert terms["d_grasp_contact_reward_rate"] == 0
    assert terms["d_hand_region_reward_rate"] == 0
    moving, terms = reward()
    assert moving[0] == pytest.approx(18)
    assert sum(
        terms[k]
        for k in (
            "d_foot_contact_reward_rate",
            "d_grasp_contact_reward_rate",
            "d_hand_region_reward_rate",
        )
    ) == pytest.approx(12)
    assert moving[0] > reward(speed=4)[0][0]
    bad = ideal_state()
    bad["foot_pose"].zero_()
    bad["hand_pose"].zero_()
    bad["hand_region"].zero_()
    assert reward(speed=0, crank=0, power=0, state=bad)[0][0] < 0


def test_touching_one_finger_per_hand_is_not_opposed_grasp():
    fingers = torch.tensor([[0.0, 10, 0, 0, 10, 0]])
    assert reward(fingers=fingers)[1]["d_grasp_contact_reward_rate"] == 0
    fingers = torch.tensor([[10.0, 10, 0, 10, 0, 10]])
    assert reward(fingers=fingers)[1]["d_grasp_contact_reward_rate"] == 4


def test_reverse_rotation_cannot_collect_positive_power_or_contact_income():
    result, terms = reward(speed=0, crank=-3.7, power=1000)
    assert result[0] == 0
    assert "d_foot_power_reward_rate" not in terms
    assert terms["d_crank_reward_rate"] == 0


def test_final_curriculum_removes_all_contact_and_regularization_rewards():
    final, terms = reward(aux=0)
    changed = ideal_state()
    changed["foot_pose"].zero_()
    changed["hand_pose"].zero_()
    changed["hand_region"].zero_()
    other, other_terms = reward(aux=0, crank=-100, power=1000, state=changed)
    torch.testing.assert_close(other[0], final[0])
    assert final[3] == 0 and other[3] == 0
    assert set(terms) == set(DIAGNOSTIC_KEYS)
    for key in DIAGNOSTIC_KEYS:
        if key.endswith("_rate") and key != "d_speed_reward_rate":
            assert terms[key] == 0 and other_terms[key] == 0


def test_worst_bounded_penalties_do_not_make_early_failure_cheaper():
    state = ideal_state()
    for key in ("foot_pose", "hand_pose", "hand_region"):
        state[key].zero_()
    state["tracking_cost"].fill_(1)
    state["limit_cost"].fill_(1)
    result = riding_reward(
        torch.eye(3)[None],
        torch.tensor([[-100.0, 100, 0]]),
        torch.tensor([[0.0, 0, 100]]),
        torch.ones(1, 35),
        -torch.ones(1, 35),
        torch.zeros(1, 2),
        torch.zeros(1, 6),
        torch.tensor([-100.0]),
        torch.zeros(1),
        1,
        CFG,
        contact_state=state,
    )
    assert result[0] == pytest.approx(-0.25)
    assert result[0] * 20 > -CFG["failure_penalty"]


def test_foot_render_audit_uses_explicit_threshold_without_relabeling_legacy(model_setup):
    m, q, *_ = model_setup
    track = {
        "time_s": np.array([0.0, 1.0]),
        "qpos": np.stack([q, q]),
        "support_normal_force_N": np.array([[100, 0.75, 2], [100, 0.75, 2]]),
    }
    old, _ = audit_feet(m, track)
    current, _ = audit_feet(m, track, loaded_threshold_N=1)
    assert old["left"]["loaded_contact_fraction"] == 1
    assert current["left"]["loaded_contact_fraction"] == 0
    assert current["right"]["loaded_contact_fraction"] == 1
    assert current["loaded_contact_threshold_N"] == 1


def test_resume_cannot_silently_override_new_reward_with_old_saved_config(
    tmp_path, monkeypatch, capsys
):
    import sys

    import bicycle_sim.cli.train_rider as cli

    source = tmp_path / "old_reward_run"
    source.mkdir()
    old = json.loads(Path("configs/rl/bicycle_d_zero_start_ppo.json").read_text())
    (source / "run.json").write_text(json.dumps({"algorithm": "ppo", "environment": old}))
    (source / "final.pt").touch()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_rider",
            "--algorithm",
            "ppo",
            "--config",
            "configs/rl/bicycle_d_zero_start_contact_ppo.json",
            "--resume",
            str(source / "final.pt"),
            "--output",
            str(tmp_path / "new"),
        ],
    )
    with pytest.raises(SystemExit):
        cli.main()
    assert "Resume keeps the saved reward configuration" in capsys.readouterr().err


def test_hand_regions_follow_steering_without_moving_bike_or_feet(model_setup):
    _, _, geometry, original, *_ = model_setup
    data = copy.deepcopy(original)
    angle = 0.3
    R = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    ).float()
    center = data.geom_xpos[:, geometry.grips].mean(1, keepdim=True)
    data.geom_xpos[:, geometry.grips] = (data.geom_xpos[:, geometry.grips] - center) @ R.T + center
    data.xpos[:, geometry.wrists] = (data.xpos[:, geometry.wrists] - center) @ R.T + center
    for body in set(geometry.geom_bodies["grips"] + geometry.wrists):
        data.xmat[:, body] = (R @ data.xmat[:, body].reshape(1, 3, 3)).reshape(1, 9)
    state = measure(model_setup, data)
    torch.testing.assert_close(state["hand_pose"], torch.ones(1, 2))
    torch.testing.assert_close(state["hand_region"], torch.ones(1, 2))
    torch.testing.assert_close(state["foot_pose"], measure(model_setup)["foot_pose"])


def test_foot_approach_has_a_dense_signal_even_without_contact_load(model_setup):
    _, _, geometry, original, *_ = model_setup
    qualities = []
    for distance in (0.01, 0.05, 0.15):
        data = copy.deepcopy(original)
        data.geom_xpos[:, geometry.feet[0], 2] += distance
        qualities.append(float(measure(model_setup, data)["foot_pose"][0, 0]))
    assert 1 > qualities[0] > qualities[1] > qualities[2] > 0


def test_contact_bonus_bootstraps_launch_and_increases_toward_target_speed():
    _, launch = reward(speed=0)
    _, cruising = reward(speed=2)
    assert launch["d_contact_drive_gate"] == pytest.approx(0.25)
    assert cruising["d_contact_drive_gate"] == pytest.approx(1)
    for key in (
        "d_foot_contact_reward_rate",
        "d_grasp_contact_reward_rate",
        "d_hand_region_reward_rate",
    ):
        assert launch[key] == pytest.approx(cruising[key] * 0.25)
