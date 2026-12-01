"""Audit actual SAC updates, neural-only actions, observation timing and physical controls."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl import steering_policy
from bicycle_sim.rl.steering_policy import FEATURES, load_deployment


def read(path):
    return json.loads(path.read_text())


def rotation(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    R = np.empty((*q.shape[:-1], 3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def check_evaluation(folder, policy):
    run, report = read(folder / "run.json"), read(folder / "evaluation.json")
    assert report["completed"] and report["steps"] == report["expected_steps"]
    pairs = run["pairs"]
    controls = run["controls"]
    model = mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
    assert model.neq == 0 and model.joint("bike_root").type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert not (model.actuator_trnid[:, 0] == model.joint("steer").id).any()
    motor = model.actuator("crank_drive").id
    arm = np.array([model.actuator(n).id for n in run["joint_names"][:14]])
    waist = np.array([model.actuator(n).id for n in run["joint_names"][14:]])
    hands = np.array([i for i in range(model.nu) if "hand" in model.actuator(i).name])
    steerq = int(model.joint("steer").qposadr[0])
    steerv = int(model.joint("steer").dofadr[0])
    crankq = int(model.joint("crank_spin").qposadr[0])
    crankv = int(model.joint("crank_spin").dofadr[0])
    with np.load(folder / "initial_states.npz") as f:
        initial = {k: f[k].copy() for k in f.files}
    for value in initial.values():
        a = value.reshape(len(controls), pairs, -1)
        np.testing.assert_array_equal(a, np.broadcast_to(a[0], a.shape))
    with np.load(folder / "states.npz") as f:
        data = {k: f[k].copy() for k in f.files}
    for k, v in data.items():
        assert np.isfinite(v).all(), k
    active = data["active"]
    np.testing.assert_allclose(data["time_s"], np.arange(1, len(active) + 1) * 0.02, atol=1e-8)
    np.testing.assert_array_equal(data["support_torque_Nm"], 0)
    np.testing.assert_array_equal(data["ctrl"][:, :, motor], 0)
    np.testing.assert_allclose(
        data["ctrl"][:, :, hands],
        np.broadcast_to(initial["ctrl"][:, hands], data["ctrl"][:, :, hands].shape),
        atol=1e-6,
        rtol=0,
    )
    np.testing.assert_allclose(
        data["ctrl"][:, :, waist],
        np.broadcast_to(initial["ctrl"][:, waist], data["ctrl"][:, :, waist].shape),
        atol=1e-6,
        rtol=0,
    )
    assert np.max(np.abs(data["ctrl"][:, :, arm] - initial["ctrl"][:, arm])) <= 0.120002
    mask = active[1:] & active[:-1]
    assert (
        np.max(np.where(mask[:, :, None], np.abs(np.diff(data["ctrl"][:, :, arm], axis=0)), 0))
        <= 0.080002
    )
    vector = np.array(run["steering_vector_normalized"])
    np.testing.assert_allclose(data["upper_action"], data["action"] * 0.8 * vector, atol=1e-7)
    np.testing.assert_allclose(
        data["full_action"][:, :, :14], data["upper_action"][:, :, :14] * 0.3, atol=1e-7
    )
    np.testing.assert_array_equal(data["full_action"][:, :, 14:20], 0)
    np.testing.assert_array_equal(data["full_action"][:, :, 32:35], 0)
    q = np.concatenate([initial["qpos"][None], data["qpos"][:-1]], 0).astype(float)
    v = np.concatenate([initial["qvel"][None], data["qvel"][:-1]], 0).astype(float)
    R = rotation(q[:, :, 3:7])
    R0 = rotation(initial["qpos"][:, 3:7])
    body = np.einsum("...ji,...j->...i", R, v[:, :, :3])
    cross = R[:, :, 0, 0] * R0[:, 1, 0] - R[:, :, 1, 0] * R0[:, 0, 0]
    dot = R[:, :, 0, 0] * R0[:, 0, 0] + R[:, :, 1, 0] * R0[:, 1, 0]
    error = np.arctan2(cross, dot)
    left = np.stack([-R0[:, 1, 0], R0[:, 0, 0]], -1)
    left /= np.linalg.norm(left, axis=-1, keepdims=True)
    lateral = ((q[:, :, :2] - initial["qpos"][:, :2]) * left).sum(-1)
    phase = q[:, :, crankq] - initial["qpos"][:, crankq]
    previous = np.concatenate([np.zeros_like(data["action"][:1]), data["action"][:-1]], 0)[:, :, 0]
    expected = np.stack(
        [
            np.arctan2(R[:, :, 2, 1], R[:, :, 2, 2]) / 0.1,
            v[:, :, 3],
            q[:, :, steerq] / 0.35,
            v[:, :, steerv] / 3,
            body[:, :, 0] / 4,
            body[:, :, 1] / 2,
            v[:, :, 5] / 2,
            np.sin(error),
            np.cos(error),
            lateral / 5,
            np.sin(phase),
            np.cos(phase),
            v[:, :, crankv] / 8,
            previous,
        ],
        -1,
    )
    obs_error = np.max(np.abs(data["observation"][active] - expected[active]), axis=0)
    np.testing.assert_allclose(data["observation"][active], expected[active], atol=5e-5, rtol=1e-5)
    errors = {}
    for j, control in enumerate(controls):
        ids = slice(j * pairs, (j + 1) * pairs)
        obs = torch.tensor(
            data["observation"][:, ids].reshape(-1, len(FEATURES)), dtype=torch.float32
        )
        with torch.no_grad():
            if control == "sac_nn":
                predicted = policy.net(obs).tanh()
            elif control == "bc_nn":
                predicted = policy.net.base(obs[:, :2]).tanh()
            elif control == "teacher_pd":
                predicted = (-(30 * obs[:, 0] * 0.1 + 2 * obs[:, 1]) / 0.8).clamp(-1, 1)[:, None]
            else:
                predicted = torch.zeros(len(obs), 1)
        err = float(
            np.max(
                np.abs(
                    predicted.numpy().reshape(data["action"][:, ids].shape) - data["action"][:, ids]
                )
            )
        )
        assert err < 5e-6, (control, err)
        errors[control] = err
    for group in report["groups"]:
        rows = group["episodes_detail"]
        assert group["completed"] == sum(r["completed"] for r in rows)
        for row in rows:
            i = row["world"]
            live = np.flatnonzero(active[:, i])
            last = live[-1]
            np.testing.assert_array_equal(live, np.arange(len(live)))
            np.testing.assert_allclose(row["seconds"], len(live) * 0.02)
            assert row["analytic_feedback_used"] == (group["control"] == "teacher_pd")
            for key in ("foot_work_J", "rear_work_J", "speed_mps", "crank_turns"):
                np.testing.assert_allclose(row[key], data[key][last, i], atol=1e-5)
            np.testing.assert_allclose(
                row["mean_abs_heading_error_rad"],
                np.abs(data["heading_error_rad"][live, i]).mean(),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                row["max_abs_lateral_m"], np.abs(data["lateral_m"][live, i]).max(), atol=1e-6
            )
            np.testing.assert_allclose(
                row["foot_contact_fraction"], data["foot_contact_fraction"][last, i], atol=1e-6
            )
    checked = {
        "passed": True,
        "paired_initial_states_equal": True,
        "zero_support": True,
        "zero_crank_motor": True,
        "no_equality_constraints": True,
        "no_steering_motor": True,
        "fingers_and_waist_fixed": True,
        "feature_max_error": obs_error.tolist(),
        "neural_action_cpu_gpu_max_error": errors,
        "first_episode_metrics_recomputed": True,
    }
    (folder / "validation.json").write_text(json.dumps(checked, indent=2) + "\n")
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    folder = p.parse_args().directory
    run, result = read(folder / "run.json"), read(folder / "results.json")
    assert result["completed"] and result["residual_parameters_changed"]
    assert read(folder / "frozen_weights_check.json")["passed"]
    for source, digest in run["source_sha256"].items():
        snapshot = folder / "sources" / Path(source).name
        actual = snapshot if snapshot.exists() else Path(source)
        assert hashlib.sha256(actual.read_bytes()).hexdigest() == digest, str(actual)

    # The teacher is forbidden for all neural inference in this process.
    def forbidden(*args, **kwargs):
        raise AssertionError("Analytic teacher called by neural policy")

    steering_policy.balance_teacher = forbidden
    policy, saved = load_deployment(folder / "upper_policy.pt")
    assert not saved["uses_analytic_balance_feedback"]
    selected = Path(read(folder / "selection.json")["selected"])
    agent = torch.load(selected / "agent.pt", map_location="cpu", weights_only=False)
    for k, v in policy.state_dict().items():
        torch.testing.assert_close(v, agent["policy"][k], atol=0, rtol=0)
    step = int(next(iter(agent["policy_optimizer"]["state"].values()))["step"])
    assert step > 0
    original = torch.load(saved["task"]["bc_checkpoint"], map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    assert all(torch.equal(v, original[k]) for k, v in policy.net.base.state_dict().items())
    holdout = check_evaluation(folder / "holdout", policy)
    report = read(folder / "holdout/evaluation.json")
    protocol_path = folder / "acceptance_protocol.json"
    protocol = (
        read(protocol_path)
        if protocol_path.exists()
        else {
            "heading_criteria": {
                "mean_absolute_heading_error_rad": 0.05,
                "maximum_absolute_lateral_displacement_m": 1.0,
            }
        }
    )
    gates = []
    for group in report["groups"]:
        heading = [
            r["completed"]
            and r["mean_abs_heading_error_rad"]
            <= protocol["heading_criteria"]["mean_absolute_heading_error_rad"]
            and r["max_abs_lateral_m"]
            <= protocol["heading_criteria"]["maximum_absolute_lateral_displacement_m"]
            for r in group["episodes_detail"]
        ]
        gates.append(
            {
                "control": group["control"],
                "completed": group["completed"],
                "balance_power_passed": group["balance_power_passed"],
                "heading_passed": sum(heading),
                "all_conditions_passed": sum(
                    h and r["balance_power_passed"]
                    for h, r in zip(heading, group["episodes_detail"], strict=True)
                ),
                "strict_foot_contact_passed": group["strict_foot_contact_passed"],
            }
        )
    validation = {
        "passed": True,
        "selected_policy_optimizer_updates": step,
        "neural_policy_independent_of_analytic_teacher": True,
        "bc_base_frozen": True,
        "holdout": holdout,
        "performance_gates": gates,
        "scope": "1D learned steering coordination over 14 arm joints, frozen learned legs, waist/fingers nominal",
    }
    (folder / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
