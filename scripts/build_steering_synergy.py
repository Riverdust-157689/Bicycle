"""Summarize measured pulse gains and propose arm-only coordinated steering vectors."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.control.steering_synergy import differential_steering_direction
from bicycle_sim.rl.upper_identification import steering_basis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    args.output.mkdir(parents=True)
    gains, roll_gains, noise = [], [], []
    for directory in args.directories:
        run = json.loads((directory / "run.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        if not summary["completed"] or not all(r["response_valid"] for r in summary["responses"]):
            raise ValueError("Calibration did not cover all response windows")
        rows = summary["responses"]
        gains.append(
            [
                (
                    rows[2 + 2 * j]["steer_rad_response_mean"]
                    - rows[3 + 2 * j]["steer_rad_response_mean"]
                )
                / (2 * run["amplitude"])
                for j in range(17)
            ]
        )
        roll_gains.append(
            [
                (
                    rows[2 + 2 * j]["roll_rate_response_mean"]
                    - rows[3 + 2 * j]["roll_rate_response_mean"]
                )
                / (2 * run["amplitude"])
                for j in range(17)
            ]
        )
        noise.append(rows[1]["steer_rad_response_rms"])
    gains = np.asarray(gains)
    first = args.directories[0]
    run = json.loads((first / "run.json").read_text())
    measured = gains.mean(axis=0)
    measured[14:] = 0
    measured /= np.max(np.abs(measured))
    strict = {}
    try:
        vector, keep = steering_basis(gains, max(noise), run["amplitude"])
        strict = {"passed": True, "vector": vector.tolist(), "retained": keep.tolist()}
    except ValueError as exc:
        strict = {"passed": False, "reason": str(exc)}
    model = mujoco.MjModel.from_xml_path(str(first / "model.xml"))
    arms = [model.joint(name).id for name in run["joint_names"][:14]]
    arm_dofs = model.jnt_dofadr[arms]
    sites = [model.site(f"{s}_grasp_reference").id for s in ("left", "right")]
    with np.load(first / "initial_states.npz") as state:
        q0 = state["qpos"][0]
        vector, fit = differential_steering_direction(
            model,
            q0,
            arm_dofs,
            sites,
            model.body("steering").id,
            int(model.joint("steer").dofadr[0]),
            np.full(14, 0.15),
        )
        second, _ = differential_steering_direction(
            model,
            state["qpos"][1],
            arm_dofs,
            sites,
            model.body("steering").id,
            int(model.joint("steer").dofadr[0]),
            np.full(14, 0.15),
        )
        np.testing.assert_allclose(vector, second, atol=2e-6)
    jac = np.r_[vector, np.zeros(3)]
    report = {
        "directories": [str(p) for p in args.directories],
        "joint_names": run["joint_names"],
        "steering_gain_rad_per_normalized_command_by_phase": gains.tolist(),
        "roll_rate_gain_by_phase": roll_gains,
        "zero_command_steering_rms_rad": noise,
        "strict_individual_signal_check": strict,
        "kinematic_fit": fit,
        "mean_measured_gain_dot_kinematic_vector": float(gains.mean(axis=0) @ jac),
    }
    (args.output / "response_analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, v, method in [
        ("kinematic", jac, "local hand/bar position and orientation Jacobian"),
        (
            "measured",
            measured,
            "mean observed arm gains; candidate only, below strict per-channel noise threshold",
        ),
    ]:
        result = {
            "method": method,
            "steering_vector_normalized": v.tolist(),
            "joint_names": run["joint_names"],
            "validated_in_rollout": False,
            "predicted_response_gain_rad": float(gains.mean(axis=0) @ v),
        }
        (args.output / f"{name}_basis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
