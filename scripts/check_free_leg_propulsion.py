"""Independently check frozen BC actions, roll-only assistance and freewheel work."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, default=REPO / "tmp/free_leg_propulsion")
    args = parser.parse_args()
    root = args.recording.resolve()
    report = json.loads((root / "summary.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(root / "scene.xml"))
    base = model.joint("bike_root")
    bq, bv = int(base.qposadr[0]), int(base.dofadr[0])
    if base.type[0] != mujoco.mjtJoint.mjJNT_FREE or model.neq:
        raise ValueError("Expected free frame, no equalities")
    model.geom("ground")
    training = runpy.run_path(str(REPO / "scripts/train_leg_bc.py"))
    torch.set_num_threads(1)
    model_dir = REPO / "tmp/leg_bc_sustained/phase_noise_bc"
    prep = json.loads((model_dir / "preprocessing.json").read_text())
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    policy = training["make_model"](checkpoint["hidden_dim"], input_dim=checkpoint["input_dim"])
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    aids = [model.actuator(n).id for n in prep["leg_joint_names"]]
    qids = [model.joint(n).qposadr[0] for n in prep["leg_joint_names"]]
    vids = [model.joint(n).dofadr[0] for n in prep["leg_joint_names"]]
    rest = [a for a in range(model.nu) if a not in aids]
    crank, rear = model.joint("crank_spin"), model.joint("rear_wheel_spin")
    checks, extra, initial = {}, {}, {}
    for mode in ("bc", "hold"):
        result = json.loads((root / f"{mode}_results.json").read_text())
        rows = result["physics_samples"]
        with np.load(root / f"{mode}_trajectory.npz") as saved:
            track = {key: saved[key] for key in saved.files}
        if len(rows) != round(report["conditions"]["seconds"] / model.opt.timestep) + 1:
            raise ValueError("Physics sample count")
        if not result["summary"]["completed"] or not all(
            np.isfinite(v).all() for v in track.values()
        ):
            raise ValueError("Incomplete or nonfinite rollout")
        initial[mode] = {key: track[key][0].copy() for key in ("qpos", "qvel", "ctrl")}
        np.testing.assert_array_equal(
            track["ctrl"][:, rest], np.repeat(track["ctrl"][0:1, rest], len(rows), axis=0)
        )
        if np.any(track["roll_support_xfrc"][:, :3] != 0):
            raise ValueError("Roll support must not apply forces")
        if np.any(track["ctrl"][:, model.actuator("crank_drive").id] != 0):
            raise ValueError("Crank motor control")
        angle = np.array([r["crank_rad"] for r in rows])
        np.testing.assert_array_equal(
            angle, track["qpos"][:, crank.qposadr[0]] - track["qpos"][0, crank.qposadr[0]]
        )
        time = track["time_s"]
        phase = prep["phase_command"]["cadence_rad_s"] * np.where(
            time < 1, 0.5 * time**2, time - 0.5
        )
        raw = np.column_stack(
            (
                track["qpos"][:, qids],
                track["qvel"][:, vids],
                np.sin(angle),
                np.cos(angle),
                track["qvel"][:, crank.dofadr[0]],
                np.sin(phase),
                np.cos(phase),
            )
        )
        np.testing.assert_array_equal(raw, [r["controller_input_raw"] for r in rows])
        norm = (raw - np.array(prep["input_mean"])) / np.array(prep["input_scale"])
        np.testing.assert_array_equal(norm, [r["controller_input_normalized"] for r in rows])
        actions = track["ctrl"][:, aids]
        if mode == "bc":
            with torch.inference_mode():
                predicted = policy(torch.tensor(norm[::10], dtype=torch.float32)).numpy()
            np.testing.assert_allclose(actions[::10], predicted, rtol=0, atol=1e-6)
            held = actions[(np.arange(len(rows)) // 10) * 10]
            np.testing.assert_array_equal(actions, held)
        else:
            np.testing.assert_array_equal(actions, np.repeat(actions[0:1], len(rows), axis=0))
        matrices = np.empty((len(rows), 3, 3))
        for i in range(len(rows)):
            mujoco.mju_quat2Mat(matrices[i].reshape(-1), track["qpos"][i, bq + 3 : bq + 7])
        phi = np.arctan2(matrices[:, 2, 1], matrices[:, 2, 2])
        cond = report["conditions"]
        tau = np.clip(
            -cond["support_kp_Nm_per_rad"] * phi
            - cond["support_kd_Nm_s_per_rad"] * track["qvel"][:, bv + 3],
            -cond["support_limit_Nm"],
            cond["support_limit_Nm"],
        )
        np.testing.assert_allclose(
            tau, [r["roll_support_torque_Nm"] for r in rows], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            track["roll_support_xfrc"][:, 3:], tau[:, None] * matrices[:, :, 0], rtol=0, atol=1e-10
        )
        rear_torque = np.array([r["freewheel_rear_torque_Nm"] for r in rows])
        rear_speed = track["qvel"][:, rear.dofadr[0]]
        freewheel_power = -rear_torque * (2 * track["qvel"][:, crank.dofadr[0]] - rear_speed)
        if freewheel_power.max() > 1e-12:
            raise ValueError("Freewheel creates energy")
        delta = np.diff(angle)
        per5 = []
        for end in range(5, round(report["conditions"]["seconds"]) + 1, 5):
            row = rows[int(np.argmin(abs(time - end)))]
            per5.append(
                {
                    key: row[key]
                    for key in (
                        "time_s",
                        "forward_displacement_m",
                        "forward_speed_mps",
                        "crank_rad",
                    )
                }
            )
        extra[mode] = {
            "crank_positive_rotation_turns": float(np.maximum(delta, 0).sum() / (2 * np.pi)),
            "crank_negative_rotation_turns": float(np.minimum(delta, 0).sum() / (2 * np.pi)),
            "rear_wheel_net_turns": float(
                (track["qpos"][-1, rear.qposadr[0]] - track["qpos"][0, rear.qposadr[0]])
                / (2 * np.pi)
            ),
            "rear_freewheel_drive_work_J": float(
                np.sum(rear_torque * rear_speed) * model.opt.timestep
            ),
            "freewheel_net_work_J": float(freewheel_power.sum() * model.opt.timestep),
            "every_five_seconds": per5,
        }
        checks[mode + "_state_controls_roll_support_and_freewheel_checked"] = True
    for key in initial["bc"]:
        np.testing.assert_array_equal(initial["bc"][key], initial["hold"][key])
    for name, digest in report["model_sha256"].items():
        if hashlib.sha256((model_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen model changed: {name}")
    output = {
        "passed": True,
        "checks": checks,
        "model_free_joint_and_ground_retained": True,
        "no_equalities": True,
        "no_support_applied_forces": True,
        "same_initial_state_and_target": True,
        "frozen_model_unchanged": True,
        "additional_diagnostics": extra,
    }
    (root / "validation.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
