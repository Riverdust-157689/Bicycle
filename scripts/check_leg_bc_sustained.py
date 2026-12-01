"""Verify sustained fixed-bench pedaling and frozen-network control from recorded states."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollout", type=Path, default=REPO / "tmp/leg_bc_sustained/phase_noise_rollout_60s"
    )
    parser.add_argument(
        "--model-dir", type=Path, default=REPO / "tmp/leg_bc_sustained/phase_noise_bc"
    )
    args = parser.parse_args()
    directory, model_dir = args.rollout.resolve(), args.model_dir.resolve()
    summary = json.loads((directory / "summary.json").read_text())
    recording = json.loads((directory / "bc_results.json").read_text())
    prep = json.loads((model_dir / "preprocessing.json").read_text())
    training_run = json.loads((model_dir / "run.json").read_text())
    training = runpy.run_path(str(REPO / "scripts/train_leg_bc.py"))
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    policy = training["make_model"](checkpoint["hidden_dim"], input_dim=checkpoint["input_dim"])
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    torch.set_num_threads(1)
    model = mujoco.MjModel.from_xml_path(str(directory / "fixed_bench.xml"))
    names = checkpoint["leg_joint_names"]
    require(names == prep["leg_joint_names"] == recording["leg_joint_names"], "Joint order")
    qids = [model.joint(n).qposadr[0] for n in names]
    vids = [model.joint(n).dofadr[0] for n in names]
    aids = [model.actuator(n).id for n in names]
    rest = [a for a in range(model.nu) if a not in aids]
    track = np.load(directory / "bc_trajectory.npz")
    rows = recording["physics_samples"]
    t = track["time_s"]
    dt = summary["conditions"]["physics_timestep_s"]
    duration = summary["conditions"]["seconds"]
    require(duration >= 20 and summary["bc"]["completed"], "Incomplete sustained rollout")
    require(len(rows) == round(duration / dt) + 1, "Missing physics records")
    require(dt == 0.002 and summary["conditions"]["control_interval_s"] == 0.02, "Timing changed")
    require(all(np.isfinite(track[k]).all() for k in track.files), "Nonfinite states")
    np.testing.assert_allclose(t, np.arange(len(t)) * dt, rtol=0, atol=1e-9)
    crank = np.array([r["crank_rad"] for r in rows])
    cv = model.joint("crank_spin").dofadr[0]
    cq = model.joint("crank_spin").qposadr[0]
    np.testing.assert_array_equal(crank, track["qpos"][:, cq] - track["qpos"][0, cq])
    cadence = prep["phase_command"]["cadence_rad_s"]
    phase = cadence * np.where(t < 1, 0.5 * t**2, t - 0.5)
    sensed = np.column_stack(
        (
            track["qpos"][:, qids],
            track["qvel"][:, vids],
            np.sin(crank),
            np.cos(crank),
            track["qvel"][:, cv],
        )
    )
    raw = np.column_stack((sensed, np.sin(phase), np.cos(phase)))
    np.testing.assert_array_equal(raw, np.array([r["controller_input_raw"] for r in rows]))
    norm = (raw - np.array(prep["input_mean"])) / np.array(prep["input_scale"])
    np.testing.assert_array_equal(norm, np.array([r["controller_input_normalized"] for r in rows]))
    actions = np.array([r["leg_target_rad"] for r in rows])
    with torch.inference_mode():
        predictions = policy(torch.tensor(norm[::10], dtype=torch.float32)).numpy()
    np.testing.assert_allclose(actions[::10], predictions, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(track["ctrl"][:, aids], actions)
    np.testing.assert_array_equal(
        track["ctrl"][:, rest], np.repeat(track["ctrl"][0:1, rest], len(t), axis=0)
    )
    for i, row in enumerate(rows):
        require(row["control_updated"] == (i % 10 == 0), "Control update boundary")
        np.testing.assert_array_equal(actions[i], actions[i - i % 10])
    require(model.neq == 0, "Unexpected equalities")
    require(summary["bc"]["max_motor_torque_Nm"] == 0, "Motor assistance")
    require(not any(summary["bc"]["mujoco_warning_counts"]), "MuJoCo warnings")
    turns = crank / (2 * np.pi)
    window_steps = round(2 / dt)
    start = round(1 / dt)
    rolling_turns = turns[start + window_steps :] - turns[start:-window_steps]
    min_two_second_turns = float(rolling_turns.min())
    torque = np.array([r["foot_to_crank_torque_Nm"] for r in rows])
    power = torque * track["qvel"][:, cv]
    late = t >= duration - 10 - 1e-9
    late_work = float(np.sum(power[late]) * dt)
    checks = {
        "current_state_phase_normalization_and_model_outputs_verified": True,
        "controls_held_ten_steps_and_nonleg_controls_constant": True,
        "zero_motor_torque_no_equalities_and_no_warnings": True,
        "every_two_second_window_after_startup_advances_over_half_turn": min_two_second_turns > 0.5,
        "positive_total_foot_work": summary["bc"]["foot_to_crank_net_work_J"] > 0,
        "positive_foot_work_in_final_ten_seconds": late_work > 0,
        "both_foot_contact_fractions_after_1s_over_80_percent": min(
            summary["bc"]["foot_contact_fraction_after_1s"]
        )
        > 0.8,
        "max_pelvis_displacement_below_50mm": summary["bc"]["max_pelvis_displacement_m"] < 0.05,
        "max_support_penetration_below_10mm": summary["bc"]["max_support_penetration_m"] < 0.01,
    }
    for filename, digest in summary["source_model_sha256"].items():
        require(
            hashlib.sha256((model_dir / filename).read_bytes()).hexdigest() == digest,
            f"Frozen-model file changed: {filename}",
        )
    archive = REPO / "output/phase2/fixed_frame_pedaling_cycle_3s_20261121"
    for filename, digest in summary["source_archive_sha256"].items():
        require(
            hashlib.sha256((archive / filename).read_bytes()).hexdigest() == digest,
            f"Archive file changed: {filename}",
        )
    report = {
        "passed": all(checks.values()),
        "scope": "fixed frame, one initial state, fixed commanded cadence; no free riding or disturbance claim",
        "duration_s": duration,
        "training_frames": training_run["sample_count"],
        "training_source": training_run["data"],
        "checks": checks,
        "min_net_turns_in_any_two_seconds_after_startup": min_two_second_turns,
        "final_ten_seconds_foot_net_work_J": late_work,
        "max_online_vs_batched_model_output_difference_rad": float(
            np.max(abs(actions[::10] - predictions))
        ),
        "bc_summary": summary["bc"],
        "teacher_summary": summary["teacher"],
    }
    (directory / "sustained_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    require(report["passed"], "Sustained pedaling criteria failed")


if __name__ == "__main__":
    main()
