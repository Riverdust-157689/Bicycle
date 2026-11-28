"""Measure recorded rider posture using kinematics only; no dynamics replay."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.control.body_posture import (
    body_posture,
    summarize_body_posture,
    summarize_posture_recovery,
)


def analyze(source):
    model = mujoco.MjModel.from_binary_path(str(source / "scene.mjb"))
    data = mujoco.MjData(model)
    frame = model.body("bike_frame").id
    bodies = [model.body(name).id for name in ("pelvis", "torso_link")]
    with np.load(source / "trajectory.npz") as saved:
        trajectory = {k: saved[k].copy() for k in saved.files}
    lean, lateral, yaw, com = [], [], [], []
    for qpos in trajectory["qpos"]:
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        rotation = data.xmat[frame].reshape(3, 3)
        body_rotation = data.xmat[bodies].reshape(2, 3, 3)
        angle, position = body_posture(
            torch.tensor(rotation[None]),
            torch.tensor(body_rotation[None]),
            torch.tensor(data.xpos[bodies][None]),
            torch.tensor(data.xpos[frame][None]),
        )
        lean.append(angle[0].numpy())
        lateral.append(position[0].numpy())
        relative = rotation.T @ body_rotation
        yaw.append(np.arctan2(relative[:, 1, 0], relative[:, 0, 0]))
        com.append((rotation.T @ (data.subtree_com[bodies[0]] - data.xpos[frame]))[1])
    lean = np.unwrap(lean, axis=0)
    lean -= lean[0].copy()
    lateral = np.array(lateral)
    lateral -= lateral[0].copy()
    yaw = np.unwrap(yaw, axis=0)
    yaw -= yaw[0].copy()
    com = np.array(com) - com[0]
    time = trajectory["time_s"]
    dt = float(np.median(np.diff(time)))
    rows = [
        {
            "pelvis_torso_lateral_lean_error_rad": a,
            "pelvis_torso_lateral_displacement_m": p,
            "pelvis_torso_relative_yaw_error_rad": y,
        }
        for a, p, y in zip(lean[1:], lateral[1:], yaw[1:], strict=True)
    ]
    if "body_recovery_age_s" in trajectory:
        for i, row in enumerate(rows, 1):
            row.update(
                {
                    key: values[i]
                    for key, values in trajectory.items()
                    if key.startswith("body_recovery_")
                }
            )
    report = summarize_body_posture(rows, dt)
    report.update(
        body_recovery_diagnostics=summarize_posture_recovery(rows),
        source=str(source.resolve()),
        method="kinematics of saved GPU qpos only; no resimulation",
        max_abs_frame_roll_deg=float(np.degrees(abs(trajectory["roll_rad"])).max()),
        max_abs_relative_yaw_change_deg=np.degrees(abs(yaw).max(0)).tolist(),
        max_abs_rider_com_lateral_displacement_m=float(abs(com).max()),
        final_rider_com_lateral_displacement_m=float(com[-1]),
        windows=[],
    )
    for start in np.arange(0, time[-1], 2):
        indices = (time > start) & (time <= start + 2)
        report["windows"].append(
            {
                "seconds": [float(start), float(min(start + 2, time[-1]))],
                "rms_lateral_lean_error_deg": np.degrees(
                    np.sqrt((lean[indices] ** 2).mean(0))
                ).tolist(),
                "max_abs_lateral_lean_error_deg": np.degrees(abs(lean[indices]).max(0)).tolist(),
            }
        )
    return report, trajectory, lean, lateral, yaw, com


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.source / "review" / "posture"
    output.mkdir(parents=True, exist_ok=True)
    report, trajectory, lean, lateral, yaw, com = analyze(args.source)
    (output / "posture.json").write_text(json.dumps(report, indent=2) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = trajectory["time_s"]
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
    axes[0].plot(time, np.degrees(trajectory["roll_rad"]), label="Bike roll")
    for i, name in enumerate(("Pelvis", "Torso")):
        axes[0].plot(time, np.degrees(lean[:, i]), label=f"{name} lateral lean error")
        axes[1].plot(time, 100 * lateral[:, i], label=f"{name} lateral displacement")
        axes[2].plot(time, np.degrees(yaw[:, i]), label=f"{name} relative yaw change")
    axes[1].plot(time, 100 * com, label="Rider COM lateral displacement")
    if "hand_mean_force_on_hand_frame_N" in trajectory:
        for i, side in enumerate(("Left", "Right")):
            force = np.linalg.norm(trajectory["hand_mean_force_on_hand_frame_N"][:, i], axis=-1)
            axes[3].plot(time, force, label=f"{side} hand step-mean net force", alpha=0.8)
    for axis, label in zip(axes, ("Lean (deg)", "Lateral (cm)", "Yaw (deg)", "Force (N)")):
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.legend(loc="best", fontsize=8)
    for limit in (-5, 5):
        axes[0].axhline(limit, color="gray", linestyle="--", linewidth=0.8)
    axes[-1].set_xlabel("Recorded simulation time (s)")
    fig.suptitle("Zero-aid joint MPC: rider posture relative to initial bike-frame posture")
    fig.savefig(output / "posture.png", dpi=160)
    plt.close(fig)
    print(json.dumps({"output": str(output), **report}, indent=2))


if __name__ == "__main__":
    main()
