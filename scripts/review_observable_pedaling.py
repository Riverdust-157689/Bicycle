"""Independently reconstruct observable-leg rollout interfaces and summarize task gates on CPU."""

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bicycle_sim.rl.leg_student import load_student, write_json
from bicycle_sim.rl.sensor_robustness import upper_bc_input
from bicycle_sim.rl.skrl_agents import deterministic_actions
from bicycle_sim.rl.steering_policy import load_deployment
from bicycle_sim.rl.upper_imu_filter import UpperImuFilter


def max_error(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


@torch.no_grad()
def review(path):
    torch.set_num_threads(1)
    run = json.loads((path / "run.json").read_text())
    report = json.loads((path / "evaluation.json").read_text())
    runtime = json.loads((path / "validation.json").read_text())
    data = np.load(path / "states.npz")
    start = np.load(path / "initial_states.npz")
    pairs = run["pairs"]
    frames, worlds = data["active"].shape
    groups = run["groups"]
    initial, before = load_student(Path(run["initial"]))
    candidate, after = load_student(Path(run["candidate"]))
    upper, _ = load_deployment(Path(run["task"]["upper_checkpoint"]))
    checks = {
        "finite_arrays": all(np.isfinite(data[k]).all() for k in data.files),
        "time_grid": bool(np.allclose(data["time_s"], np.arange(1, frames + 1) * 0.02)),
        "four_groups_same_initial_state": all(
            np.array_equal(start[k][g * pairs : (g + 1) * pairs], start[k][:pairs])
            for k in start.files
            for g in range(1, 4)
        ),
        "feature_and_joint_order": before["feature_order"] == after["feature_order"]
        and before["joint_names"] == after["joint_names"],
        "normalizer_and_hidden_layers_frozen": all(
            torch.equal(v, candidate.state_dict()[k])
            for k, v in initial.state_dict().items()
            if not k.startswith("net.4.")
        ),
        "source_files_match_hashes": all(
            hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
            for p, h in run["source_sha256"].items()
        ),
        "runtime_force_checks_passed": bool(
            runtime["zero_support_and_crank_motor"]
            and runtime["delivered_joint_force_max_error"] < 1e-4
        ),
    }
    errors = {}
    for g, group in enumerate(groups):
        sl = slice(g * pairs, (g + 1) * pairs)
        model = candidate if group.startswith("sac") else initial
        obs = torch.tensor(data["observation"][:, sl].reshape(-1, 190))
        predicted = model.actions(obs).numpy().reshape(frames, pairs, 13)
        errors["actions_" + group] = max_error(predicted, data["action"][:, sl])
    packet = data["sensor_packet"]
    prefix = np.concatenate(
        (
            packet[..., :3],
            packet[..., 3:6] / 10,
            packet[..., 6:49] - np.array(run["robot_q0"], dtype=np.float32),
            packet[..., 49:92] / 10,
            packet[..., 92:93],
            packet[..., 93:94] / 10,
            np.cos(packet[..., 94:95]),
            np.sin(packet[..., 94:95]),
            packet[..., 95:98] / 15,
        ),
        axis=-1,
    )
    errors["sensor_prefix_99"] = max_error(prefix, data["observation"][..., :99])
    observer = UpperImuFilter(["noise_ema20"] * 4, pairs)
    reconstructed = np.stack(
        [observer.apply(upper_bc_input(torch.tensor(packet[t]))).numpy() for t in range(frames)]
    )
    errors["upper_filter"] = max_error(reconstructed, data["upper_input"])
    upper_action = (
        deterministic_actions(upper, torch.tensor(reconstructed.reshape(-1, 14)), "sac")
        .numpy()
        .reshape(frames, worlds, 1)
    )
    errors["upper_actions"] = max_error(upper_action, data["upper_action"])
    limits = np.array(run["leg_limits_rad"], dtype=np.float32)
    targets = np.clip(
        data["base_targets"] + data["action"][..., :12] * run["residual_scale_rad"],
        limits[:, 0],
        limits[:, 1],
    )
    errors["residual_leg_targets"] = max_error(targets, data["leg_targets"])
    xml = ET.parse(path / "model.xml").getroot()
    actuators = list(xml.find("actuator"))
    leg_ids = [
        next(i for i, a in enumerate(actuators) if a.get("joint") == name)
        for name in before["joint_names"]
    ]
    errors["leg_actuator_order_and_targets"] = max_error(data["ctrl"][..., leg_ids], targets)
    crank_ids = [i for i, a in enumerate(actuators) if "crank" in a.get("joint", "")]
    checks["crank_control_zero"] = bool(
        crank_ids and np.max(np.abs(data["ctrl"][..., crank_ids])) == 0
    )
    eq = xml.find("equality")
    checks["no_equality_constraints"] = eq is None or len(eq) == 0
    checks["free_frame"] = bool(xml.findall(".//freejoint")) or bool(
        xml.findall(".//joint[@type='free']")
    )
    checks["ground_present"] = bool(xml.findall(".//geom[@type='plane']"))
    checks["normal_group_load_work_zero"] = bool(
        np.max(np.abs(data["load_work_J"][:, : 2 * pairs])) == 0
    )
    load_positive = float(data["load_positive_work_J"].max())
    load_protocol = {
        "strict_no_positive_substep_work": load_positive == 0,
        "max_positive_substep_work_J": load_positive,
        "loaded_worlds_net_work_nonpositive": bool(
            np.max(data["load_work_J"][:, 2 * pairs :]) <= 0
        ),
        "method": "torque opposes pre-substep velocity; midpoint work may be positive across a zero crossing",
    }
    prep = json.loads((Path(run["candidate"]).parent / "preprocessing.json").read_text())
    checks["preprocessing_feature_order"] = prep["feature_order"] == after["feature_order"]
    checks["cpu_reconstruction_errors_below_1e_minus5"] = all(e < 1e-5 for e in errors.values())

    rows = report["episodes"]
    for r in rows:
        reference = rows[r["sample"] + (2 * pairs if r["group"].endswith("load") else 0)]
        r["paired_upper_supply_gate"] = bool(
            r["upper_positive_power_W"] <= 2 * reference["upper_positive_power_W"]
            and r["upper_net_power_W"] <= reference["upper_net_power_W"] + 2
        )
        r["combined_gate"] = bool(r["drive_gate"] and r["paired_upper_supply_gate"])
    summary = []
    for group in groups:
        rs = [r for r in rows if r["group"] == group]
        summary.append(
            {
                "group": group,
                "episodes": len(rs),
                **{
                    k: sum(r[k] for r in rs)
                    for k in (
                        "completed",
                        "drive_gate",
                        "combined_gate",
                        "strict_contact",
                        "stall_detected",
                    )
                },
                **{
                    "mean_" + k: float(np.mean([r[k] for r in rs]))
                    for k in (
                        "seconds",
                        "foot_power_W",
                        "rear_power_W",
                        "upper_positive_power_W",
                        "upper_net_power_W",
                        "end_speed_mps",
                        "max_roll_deg",
                        "load_work_J",
                    )
                },
                "mean_left_contact": float(np.mean([r["foot_contact_fraction"][0] for r in rs])),
                "mean_right_contact": float(np.mean([r["foot_contact_fraction"][1] for r in rs])),
                "post_load_sustained_rotation": sum(
                    r["post_load_sustained_rotation_s"] is not None for r in rs
                )
                if group.endswith("load")
                else None,
            }
        )
    failures = []
    for r in rows:
        if r["completed"]:
            continue
        i = r["world"]
        n = int(np.flatnonzero(data["active"][:, i])[-1]) + 1
        turns = data["crank_turns"][:n, i]
        slow = np.flatnonzero(turns[100:] - turns[:-100] < 0.1)
        failures.append(
            {
                "group": r["group"],
                "sample": r["sample"],
                "ending": r["ending"],
                "first_low_progress_window_end_s": float(data["time_s"][slow[0] + 100])
                if len(slow)
                else None,
                "end_speed_mps": r["end_speed_mps"],
                "foot_power_W": r["foot_power_W"],
                "max_roll_deg": r["max_roll_deg"],
                "last_5s_foot_power_W": float(
                    (data["foot_work_J"][n - 1, i] - data["foot_work_J"][max(0, n - 251), i])
                    / (min(n - 1, 250) * 0.02)
                ),
                "left_right_contact": r["foot_contact_fraction"],
            }
        )
    write_json(
        path / "failure_analysis.json",
        {
            "failures": failures,
            "load_protocol": load_protocol,
            "interpretation": "low progress, speed and tilt are recorded chronology; root contact cause needs further analysis",
        },
    )
    decision = {
        "data_checks_passed": all(checks.values()),
        "checks": checks,
        "load_protocol": load_protocol,
        "max_absolute_reconstruction_errors": errors,
        "paired_upper_supply_gate": "positive <= 2x paired initial; net <= paired initial + 2W",
        "groups": summary,
        "episodes": rows,
        "formal_demo_promoted": False,
        "scope": "30s paired own-state simulation; sustained rotation after brake release alone does not prove stall recovery",
        "review_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(path / "independent_validation.json", decision)
    initial_normal, sac_normal, initial_load, sac_load = summary
    criteria = {
        "data_checks_passed": decision["data_checks_passed"],
        "normal_all_complete": sac_normal["completed"] == pairs,
        "normal_combined_gate_not_reduced": sac_normal["combined_gate"]
        >= initial_normal["combined_gate"],
        "normal_mean_foot_power_increased": sac_normal["mean_foot_power_W"]
        > initial_normal["mean_foot_power_W"],
        "load_completion_not_reduced": sac_load["completed"] >= initial_load["completed"],
        "load_stall_count_not_increased": sac_load["stall_detected"]
        <= initial_load["stall_detected"],
        "strict_bilateral_contact_all_passed": sac_normal["strict_contact"] == pairs
        and sac_load["strict_contact"] == pairs,
        "strict_load_passivity_passed": load_protocol["strict_no_positive_substep_work"],
    }
    write_json(
        path / "acceptance.json",
        {
            "criteria": criteria,
            "overall_passed": all(criteria.values()),
            "decision": "retain pilot evidence; formal demo unchanged; resolve failed criteria before promotion",
            "criteria_role": "post-run descriptive review, not a preregistered model-selection protocol",
            "groups": summary,
            "formal_demo_promoted": False,
            "stall_recovery_validated": False,
            "hardware_validation": False,
        },
    )
    with (path / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    curves = (
        ("speed_mps", "Forward speed (m/s)"),
        ("crank_turns", "Cumulative crank turns"),
        ("foot_work_J", "Foot net work (J)"),
        ("actuator_positive_work", "Upper positive work (J)"),
    )
    for ax, (key, label) in zip(axs.flat, curves, strict=True):
        for g, group in enumerate(groups):
            i = g * pairs
            alive = data["active"][:, i]
            values = data[key][:, i]
            if key == "actuator_positive_work":
                values = values[:, run["upper_actuator_ids"]].sum(-1)
            ax.plot(data["time_s"][alive], values[alive], label=group)
        ax.axvspan(5, 7, color="grey", alpha=0.15, label="Brake in load groups")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axs[0, 0].legend(fontsize=8)
    axs[1, 0].set_xlabel("Time (s)")
    axs[1, 1].set_xlabel("Time (s)")
    fig.suptitle("Observable-leg SAC: paired sample 0, frozen upper BC + EMA20")
    fig.tight_layout()
    fig.savefig(path / "observable_sac_comparison.png", dpi=160)
    plt.close(fig)
    if failures:
        sample = failures[0]["sample"]
        fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for ax, key, label in zip(
            axs.flat,
            ("crank_turns", "speed_mps", "foot_work_J", "roll_rad"),
            ("Cumulative crank turns", "Forward speed (m/s)", "Foot net work (J)", "Roll (rad)"),
            strict=True,
        ):
            for g in (2, 3):
                i = g * pairs + sample
                alive = data["active"][:, i]
                ax.plot(data["time_s"][alive], data[key][alive, i], label=groups[g])
            ax.axvspan(5, 7, color="grey", alpha=0.15)
            ax.set_ylabel(label)
            ax.grid(alpha=0.25)
        axs[0, 0].legend()
        axs[1, 0].set_xlabel("Time (s)")
        axs[1, 1].set_xlabel("Time (s)")
        fig.suptitle(f"Load challenge: failed paired sample {sample}, stop at termination")
        fig.tight_layout()
        fig.savefig(path / "load_failure_comparison.png", dpi=160)
        plt.close(fig)
    print(
        json.dumps(
            {
                "data_checks_passed": decision["data_checks_passed"],
                "errors": errors,
                "groups": summary,
            },
            indent=2,
        )
    )
    if not decision["data_checks_passed"]:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    review(args.evaluation.resolve())


if __name__ == "__main__":
    main()
