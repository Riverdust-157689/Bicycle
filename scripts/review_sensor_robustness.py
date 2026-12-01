"""Reconstruct sensor delivery and all frozen policy outputs on CPU; summarize task gates."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from bicycle_sim.rl.energy_audit import actuator_groups
from bicycle_sim.rl.leg_student import load_student, write_json
from bicycle_sim.rl.sensor_robustness import SensorStream
from bicycle_sim.rl.steering_policy import load_deployment
from bicycle_sim.rl.upper_imu_filter import UpperImuFilter, filter_spec


def read(path):
    return json.loads(Path(path).read_text())


def check_close(a, b, tolerance=2e-6):
    error = float(abs(np.asarray(a) - np.asarray(b)).max())
    assert error <= tolerance, (error, tolerance)
    return error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    folder = args.folder.resolve()
    run, result = read(folder / "run.json"), read(folder / "results.json")
    assert result["completed_without_exception"] and result["interruption"] is None
    assert result["sources_unchanged"]
    assert result["delivered_joint_force_reconstruction_max_error"] < 1e-4
    assert max(result["same_state_ideal_interface_max_errors"].values()) < 1e-6
    for name, digest in run["source_sha256"].items():
        snapshot = folder / "sources" / Path(name).name
        file = (
            snapshot if Path(name).suffix in (".py", ".json") and snapshot.exists() else Path(name)
        )
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, str(file)
    torch.set_num_threads(1)
    with np.load(folder / "states.npz") as f:
        a = {k: f[k].copy() for k in f.files}
    with np.load(folder / "sensors.npz") as f:
        sensors = {k: f[k].copy() for k in f.files}
    for k, v in {**a, **sensors}.items():
        assert np.isfinite(v).all(), k
    pairs = run["pairs"]
    with np.load(folder / "initial_states.npz") as f:
        for k in f.files:
            for i in range(len(run["profiles"])):
                np.testing.assert_array_equal(f[k][:pairs], f[k][i * pairs : (i + 1) * pairs])
    stream = SensorStream(
        run["profiles"],
        pairs,
        seed=run["noise_seed"],
        shared_noise=run.get("shared_noise_across_profiles", False),
    )
    if "consumer_routes" in run:
        for i, profile in enumerate(run["profiles"]):
            for consumer in ("leg", "upper"):
                assert (
                    bool(stream.routes[consumer][i * pairs])
                    == run["consumer_routes"][profile][consumer]
                )
    acquisition_error = delivery_error = 0.0
    assert len(sensors["true"]) == len(a["time_s"]) + 1
    for i, true in enumerate(sensors["true"]):
        stream.push(torch.tensor(true))
        acquisition_error = max(
            acquisition_error, check_close(stream.acquired.numpy(), sensors["acquired"][i])
        )
        delivery_error = max(
            delivery_error, check_close(stream.current.numpy(), sensors["delivered"][i])
        )
        np.testing.assert_array_equal(stream.source_step.numpy(), sensors["source_step"][i])
    route = run.get(
        "consumer_routes",
        {
            p: {"leg": p not in ("ideal", "legacy"), "upper": p not in ("ideal", "legacy")}
            for p in run["profiles"]
        },
    )
    leg_route = np.array([route[p]["leg"] for p in run["profiles"] for _ in range(pairs)])
    upper_route = np.array([route[p]["upper"] for p in run["profiles"] for _ in range(pairs)])
    leg_packets = np.where(leg_route[None, :, None], sensors["delivered"], sensors["true"])
    upper_packets = np.where(upper_route[None, :, None], sensors["delivered"], sensors["true"])
    s = leg_packets[:-1]
    x = a["ideal_observation"].copy()
    x[:, :, :3] = s[:, :, :3]
    x[:, :, 3:6] = s[:, :, 3:6] / 10
    x[:, :, 6:49] = s[:, :, 6:49] - np.array(run["robot_q0"], dtype=np.float32)
    x[:, :, 49:92] = s[:, :, 49:92] / 10
    x[:, :, 92] = s[:, :, 92]
    x[:, :, 93] = s[:, :, 93] / 10
    x[:, :, 94], x[:, :, 95] = np.cos(s[:, :, 94]), np.sin(s[:, :, 94])
    x[:, :, 96:99] = s[:, :, 95:98] / 15
    cfg = run["leg_task"]
    relative = s[:, :, 94] - run["origin_crank"]
    x[:, :, 172] = (a["phase_before"] - relative) / cfg["max_phase_lead_rad"]
    feature_error = check_close(x, a["student_observation"])
    # All internal fields retain current controller state; only sensor-dependent phase error changes.
    internal = [i for i in range(99, 190) if i != 172]
    np.testing.assert_array_equal(
        a["student_observation"][:, :, internal], a["ideal_observation"][:, :, internal]
    )
    robot_leg = run["robot_leg_indices"]
    raw = np.concatenate(
        (
            s[:, :, 6:49][:, :, robot_leg],
            s[:, :, 49:92][:, :, robot_leg],
            np.sin(relative)[:, :, None],
            np.cos(relative)[:, :, None],
            s[:, :, 95:96],
            np.sin(a["phase_before"])[:, :, None],
            np.cos(a["phase_before"])[:, :, None],
        ),
        -1,
    )
    base_input_error = check_close(raw, a["base_raw"])
    upper_input = np.zeros_like(a["upper_input"])
    upper_input[:, :, 0] = np.arctan2(-upper_packets[:-1, :, 1], -upper_packets[:-1, :, 2]) / 0.1
    upper_input[:, :, 1] = upper_packets[:-1, :, 3]
    if "upper_input_raw" in a:
        check_close(upper_input[:, :, :2], a["upper_input_raw"][:, :, :2])
        for profile, spec in run["upper_imu_filters"].items():
            assert spec == filter_spec(profile, run["control_timestep_s"])
        imu_filter = UpperImuFilter(run["profiles"], pairs, dt=run["control_timestep_s"])
        upper_input = np.stack(
            [imu_filter.apply(torch.tensor(raw)).numpy() for raw in a["upper_input_raw"]]
        )
    upper_input_error = check_close(upper_input[:, :, :2], a["upper_input"][:, :, :2], 5e-6)
    phase_expected = np.maximum(
        np.minimum(
            a["phase_before"] + a["cadence"] * 0.02,
            leg_packets[1:, :, 94] - run["origin_crank"] + cfg["max_phase_lead_rad"],
        ),
        leg_packets[1:, :, 94] - run["origin_crank"] - cfg["max_phase_lag_rad"],
    )
    phase_error = check_close(phase_expected, a["phase_after"], 2e-5)
    student, saved = load_student(Path(run["student_checkpoint"]))
    assert saved["feature_order"] == run["feature_order"]
    upper, _ = load_deployment(Path(run["upper_checkpoint"]), "cpu")
    assert upper.net.scale == 0
    base_path = next(
        Path(k)
        for k in run["source_sha256"]
        if Path(k).name == "model.pt" and Path(k).parent.name == "leg_bc"
    )
    base_saved = torch.load(base_path, map_location="cpu", weights_only=True)
    prep = read(base_path.parent / "preprocessing.json")
    h = base_saved["hidden_dim"]
    base = nn.Sequential(
        nn.Linear(29, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 12)
    ).eval()
    base.load_state_dict(base_saved["model_state_dict"])
    with torch.no_grad():
        predicted = student.actions(torch.tensor(a["student_observation"])).numpy()
        upper_predicted = (
            upper.net(torch.tensor(a["upper_input"]).reshape(-1, 14))
            .tanh()
            .numpy()
            .reshape(a["upper_action"].shape)
        )
        normalized = (
            torch.tensor(a["base_raw"]) - torch.tensor(prep["input_mean"])
        ) / torch.tensor(prep["input_scale"])
        base_predicted = base(normalized).numpy()
        ideal_upper_input = np.zeros_like(a["upper_input"])
        clean = a["ideal_observation"]
        ideal_upper_input[:, :, 0] = np.arctan2(-clean[:, :, 1], -clean[:, :, 2]) / 0.1
        ideal_upper_input[:, :, 1] = clean[:, :, 3] * 10
        ideal_upper_action = (
            upper.net(torch.tensor(ideal_upper_input).reshape(-1, 14))
            .tanh()
            .numpy()
            .reshape(a["upper_action"].shape)
        )
    student_error = check_close(predicted, a["action"], 5e-6)
    upper_error = check_close(upper_predicted, a["upper_action"], 5e-6)
    base_error = check_close(base_predicted, a["base_targets"], 5e-6)
    limits = np.array(run["leg_limits_rad"])
    targets = np.clip(
        a["base_targets"] + cfg["residual_scale_rad"] * a["action"][:, :, :12],
        limits[:, 0],
        limits[:, 1],
    )
    check_close(targets, a["leg_targets"])
    model = mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
    groups = actuator_groups(model)
    assert [model.actuator(i).name for i in groups["legs"]] == saved["joint_names"]
    assert model.neq == 0 and model.opt.timestep == 0.002
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert np.any(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    check_close(a["ctrl"][:, :, groups["legs"]], a["leg_targets"])
    np.testing.assert_array_equal(a["ctrl"][:, :, groups["crank_motor"]], 0)
    check_close(a["time_s"], np.arange(len(a["time_s"])) * 0.02, 1e-9)
    upper_ids = groups["arms"] + groups["waist"] + groups["fingers"]
    rows = []
    for world in range(a["active"].shape[1]):
        last = int(np.flatnonzero(a["active"][:, world])[-1])
        end = result["endings"].get(str(world))
        duration = (last + 1) * 0.02
        speed = a["speed_mps"][: last + 1, world]
        r = {
            "world": world,
            "sample": world % pairs,
            "profile": run["profiles"][world // pairs],
            "completed": end is None and abs(duration - run["seconds"]) < 1e-6,
            "seconds": duration,
            "ending": end,
            "end_speed_mps": float(speed[-1]),
            "max_abs_roll_deg": float(np.degrees(abs(a["roll_rad"][: last + 1, world]).max())),
            "foot_work_J": float(a["foot_work_J"][last, world]),
            "rear_work_J": float(a["rear_work_J"][last, world]),
            "crank_turns": float(a["crank_turns"][last, world]),
            "both_hands_fraction": float(a["both_hands"][: last + 1, world].mean()),
            "speed_band_fraction": float(((speed >= 1.5) & (speed <= 2.5)).mean()),
            "foot_contact_fraction": a["foot_contact_fraction"][last, world].tolist(),
            "upper_positive_power_W": float(
                a["actuator_positive_work"][last, world, upper_ids].sum() / duration
            ),
            "upper_net_power_W": float(a["actuator_work"][last, world, upper_ids].sum() / duration),
            "upper_action_sensor_mae": float(
                abs(
                    a["upper_action"][: last + 1, world] - ideal_upper_action[: last + 1, world]
                ).mean()
            ),
            "mean_abs_heading_deg": float(
                np.degrees(abs(a["heading_error_rad"][: last + 1, world]).mean())
            ),
        }
        r["foot_power_W"], r["rear_power_W"] = (
            r["foot_work_J"] / duration,
            r["rear_work_J"] / duration,
        )
        width = round(run["gates"].get("stall_window_seconds", 2) / 0.02)
        turns = a["crank_turns"][: last + 1, world]
        stalled = turns[width:] - turns[:-width] < run["gates"].get("stall_min_forward_turns", 0.1)
        longest = streak = 0
        for value in stalled:
            streak = streak + 1 if value else 0
            longest = max(longest, streak)
        r["stall_detected"] = bool(stalled.any())
        r["longest_low_crank_progress_s"] = float((width + longest - 1) * 0.02) if longest else 0.0
        r["upper_action_step_mae"] = (
            float(abs(np.diff(a["upper_action"][: last + 1, world, 0])).mean()) if last else 0.0
        )
        r["drive_gate_passed"] = bool(
            r["completed"]
            and min(r["foot_power_W"], r["rear_power_W"]) >= 2
            and r["max_abs_roll_deg"] <= np.degrees(0.15)
            and r["both_hands_fraction"] >= 0.8
            and r["speed_band_fraction"] >= 0.9
        )
        r["strict_foot_contact_passed"] = bool(
            r["completed"] and min(r["foot_contact_fraction"]) >= 0.8
        )
        ref = r if world < pairs else rows[world % pairs]
        r["upper_supply_gate_passed"] = bool(
            r["completed"]
            and ref["completed"]
            and r["upper_positive_power_W"] <= 2 * ref["upper_positive_power_W"]
            and r["upper_net_power_W"] <= ref["upper_net_power_W"] + 2
        )
        r["combined_gate_passed"] = r["drive_gate_passed"] and r["upper_supply_gate_passed"]
        r["stall_free_drive_gate_passed"] = r["combined_gate_passed"] and not r["stall_detected"]
        rows.append(r)
    summary = []
    for profile in run["profiles"]:
        rs = [r for r in rows if r["profile"] == profile]
        summary.append(
            {
                "profile": profile,
                "episodes": pairs,
                **{
                    k: sum(r[k] for r in rs)
                    for k in (
                        "completed",
                        "drive_gate_passed",
                        "strict_foot_contact_passed",
                        "upper_supply_gate_passed",
                        "combined_gate_passed",
                        "stall_detected",
                        "stall_free_drive_gate_passed",
                    )
                },
                **{
                    "mean_" + k: float(np.mean([r[k] for r in rs]))
                    for k in (
                        "seconds",
                        "end_speed_mps",
                        "foot_power_W",
                        "rear_power_W",
                        "upper_positive_power_W",
                        "upper_net_power_W",
                        "upper_action_sensor_mae",
                        "upper_action_step_mae",
                        "mean_abs_heading_deg",
                    )
                },
                "max_abs_roll_deg": max(r["max_abs_roll_deg"] for r in rs),
            }
        )
    validation = {
        "data_checks_passed": True,
        "paired_initial_states_identical": True,
        "sources_and_weights_hashes_match": True,
        "noise_acquisition_max_error": acquisition_error,
        "delayed_delivery_max_error": delivery_error,
        "source_timestamps_reconstructed": True,
        "consumer_routing_reconstructed": True,
        "causal_upper_imu_filter_reconstructed": "upper_input_raw" in a,
        "noise_shared_across_profiles": run.get("shared_noise_across_profiles", False),
        "same_state_ideal_interface_max_errors": result["same_state_ideal_interface_max_errors"],
        "student_input_reconstruction_max_error": feature_error,
        "base_input_reconstruction_max_error": base_input_error,
        "upper_input_reconstruction_max_error": upper_input_error,
        "phase_reconstruction_max_error": phase_error,
        "student_cpu_gpu_action_max_error": student_error,
        "upper_cpu_gpu_action_max_error": upper_error,
        "base_bc_cpu_gpu_target_max_error": base_error,
        "internal_controller_state_not_delayed": True,
        "zero_crank_motor_no_equality": True,
        "scope": run["scope"],
    }
    write_json(folder / "validation.json", validation)
    write_json(folder / "episodes.json", rows)
    write_json(folder / "summary.json", summary)
    write_json(
        folder / "acceptance.json",
        {
            "data_checks_passed": True,
            "groups": summary,
            "all_profile_episodes_completed": all(r["completed"] for r in rows),
            "all_profile_combined_gates_passed": all(r["combined_gate_passed"] for r in rows),
            "model_changed": False,
            "hardware_validation": False,
        },
    )
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    os.environ.setdefault("MPLCONFIGDIR", str(folder / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for i, profile in enumerate(run["profiles"]):
        world = i * pairs
        last = int(np.flatnonzero(a["active"][:, world])[-1]) + 1
        t = a["time_s"][:last] + 0.02
        for ax, value in zip(
            axs.flat,
            (
                a["speed_mps"][:last, world],
                np.degrees(a["roll_rad"][:last, world]),
                a["foot_work_J"][:last, world],
                a["actuator_positive_work"][:last, world][:, upper_ids].sum(-1),
            ),
            strict=True,
        ):
            ax.plot(t, value, label=profile)
    for ax, title, unit in zip(
        axs.flat,
        ("Forward speed", "Bike roll", "Foot-to-crank net work", "Upper-body positive work"),
        ("m/s", "deg", "J", "J"),
        strict=True,
    ):
        ax.set(title=title, xlabel="Time (s)", ylabel=unit)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Paired sample 0 | frozen student + base BC + upper BC | free frame, zero support/motor"
    )
    fig.savefig(folder / "robustness_comparison.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"validation": validation, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
