"""CPU verification and figures for observable-leg distillation and paired closed-loop tests."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.energy_audit import actuator_groups
from bicycle_sim.rl.leg_student import load_student, write_json
from bicycle_sim.rl.skrl_agents import mlp
from bicycle_sim.rl.steering_policy import load_deployment


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def teacher_network(run):
    path = next(Path(k) for k in run["source_sha256"] if Path(k).name == "agent.pt")
    state = torch.load(path, map_location="cpu", weights_only=False)["policy"]
    model = mlp(227, 13, [128, 128])
    model.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("net.")})
    return model.eval()


def check_sources(folder, run):
    for name, digest in run["source_sha256"].items():
        snapshot = folder / "sources" / Path(name).name
        actual = (
            snapshot if Path(name).suffix in (".py", ".json") and snapshot.exists() else Path(name)
        )
        assert sha(actual) == digest, str(actual)


def train_review(dataset, model_path, student, saved):
    run = read(dataset / "run.json")
    check_sources(dataset, run)
    metrics = read(model_path.parent / "metrics.json")
    assert sha(dataset / "demonstrations.npz") == saved["dataset_sha256"]
    assert set(run["train_episode_ids"]).isdisjoint(run["validation_episode_ids"])
    with np.load(dataset / "demonstrations.npz") as f:
        x = f["student_observation"].copy()
        full = f["teacher_observation"].copy()
        active = f["active"].copy()
        actions = f["action"].copy()
        base = f["base_targets"].copy()
        targets = f["leg_targets"].copy()
    np.testing.assert_allclose(x, full[:, :, run["teacher_kept_indices"]], atol=1e-6, rtol=0)
    contract = read(dataset / "observation_contract.json")
    removed = [
        r["index"]
        for r in contract["leg_sac"]["features"]
        if r["hardware_or_estimator_decision_required"]
    ]
    assert len(removed) == 37 and set(removed).isdisjoint(run["teacher_kept_indices"])
    teacher = teacher_network(run)
    with torch.no_grad():
        reconstructed = teacher(torch.tensor(full[active])).tanh().numpy()
    teacher_error = float(abs(reconstructed - actions[active]).max())
    assert teacher_error < 5e-6
    limits = np.array(run["leg_limits_rad"])
    np.testing.assert_allclose(
        np.clip(
            base + run["leg_task"]["residual_scale_rad"] * actions[:, :, :12],
            limits[:, 0],
            limits[:, 1],
        ),
        targets,
        atol=1e-6,
        rtol=0,
    )
    train_ids = run["train_episode_ids"]
    selected = torch.tensor(x[:, train_ids][active[:, train_ids]])
    torch.testing.assert_close(student.mean, selected.mean(0), atol=1e-7, rtol=0)
    torch.testing.assert_close(
        student.scale, selected.std(0, correction=0).clamp_min(0.05), atol=1e-7, rtol=0
    )
    prep = read(model_path.parent / "preprocessing.json")
    assert prep["feature_order"] == saved["feature_order"] == run["feature_order"]
    assert prep["joint_names"] == saved["joint_names"] == run["joint_names"]
    np.testing.assert_array_equal(np.asarray(prep["input_mean"], np.float32), student.mean.numpy())
    np.testing.assert_array_equal(
        np.asarray(prep["input_scale"], np.float32), student.scale.numpy()
    )
    reproduced = {}
    with torch.no_grad():
        for name, ids in (("train", train_ids), ("validation", run["validation_episode_ids"])):
            mask = active[:, ids]
            pred = student.actions(torch.tensor(x[:, ids][mask])).numpy()
            predicted = np.clip(
                base[:, ids][mask] + run["leg_task"]["residual_scale_rad"] * pred[:, :12],
                limits[:, 0],
                limits[:, 1],
            )
            mae = float(abs(predicted - targets[:, ids][mask]).mean())
            reproduced[name] = mae
            assert abs(mae - metrics["after"][name]["target_mae_rad"]) < 1e-8
    validation = {
        "passed": True,
        "dataset_sha256": sha(dataset / "demonstrations.npz"),
        "model_sha256": sha(model_path),
        "whole_episode_split_disjoint": True,
        "normalizer_uses_training_episodes_only": True,
        "preprocessing_and_joint_order_match_checkpoint": True,
        "teacher_action_cpu_gpu_max_error": teacher_error,
        "observable_columns_equal_source": True,
        "all_37_excluded_columns_absent": True,
        "target_mapping_and_units_checked": True,
        "recomputed_target_mae_rad": reproduced,
        "scope": "offline demonstration-state imitation only",
    }
    write_json(model_path.parent / "training_validation.json", validation)
    return validation


def evaluation_review(folder, model_path, student, saved):
    run = read(folder / "run.json")
    report = read(folder / "results.json")
    check_sources(folder, run)
    assert report["completed_without_exception"] and report["interruption"] is None
    assert Path(run["student_checkpoint"]) == model_path
    assert (
        run["feature_order"] == saved["feature_order"]
        and report["student_observation_max_error"] < 1e-6
    )
    assert report["delivered_joint_force_reconstruction_max_error"] < 1e-4
    pairs = run["pairs"]
    with np.load(folder / "initial_states.npz") as f:
        initial = {k: f[k].copy() for k in f.files}
        for value in initial.values():
            np.testing.assert_array_equal(value[:pairs], value[pairs:])
    with np.load(folder / "states.npz") as f:
        arrays = {k: f[k].copy() for k in f.files}
    for key, value in arrays.items():
        assert np.isfinite(value).all(), key
    np.testing.assert_allclose(
        arrays["time_s"],
        np.arange(len(arrays["time_s"])) * run["control_timestep_s"],
        atol=1e-9,
        rtol=0,
    )
    np.testing.assert_allclose(
        arrays["student_observation"],
        arrays["teacher_observation"][:, :, run["teacher_kept_indices"]],
        atol=1e-6,
        rtol=0,
    )
    teacher = teacher_network(run)
    with torch.no_grad():
        sp = student.actions(torch.tensor(arrays["student_observation"][:, pairs:])).numpy()
        tp = teacher(torch.tensor(arrays["teacher_observation"][:, :pairs])).tanh().numpy()
    student_error = float(abs(sp - arrays["action"][:, pairs:]).max())
    teacher_error = float(abs(tp - arrays["action"][:, :pairs]).max())
    assert max(student_error, teacher_error) < 5e-6
    model = mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
    groups = actuator_groups(model)
    assert [model.actuator(a).name for a in groups["legs"]] == saved["joint_names"]
    assert model.neq == 0 and model.opt.timestep == 0.002
    np.testing.assert_array_equal(arrays["ctrl"][:, :, groups["crank_motor"]], 0)
    limits = np.array(run["leg_limits_rad"])
    np.testing.assert_allclose(
        np.clip(
            arrays["base_targets"] + 0.05 * arrays["action"][:, :, :12], limits[:, 0], limits[:, 1]
        ),
        arrays["leg_targets"],
        atol=1e-6,
        rtol=0,
    )
    np.testing.assert_allclose(
        arrays["ctrl"][:, :, groups["legs"]], arrays["leg_targets"], atol=2e-6, rtol=0
    )
    upper, _ = load_deployment(Path(run["upper_checkpoint"]), "cpu")
    full = arrays["teacher_observation"]
    upper_inputs = np.zeros((*full.shape[:2], 14), dtype=np.float32)
    upper_inputs[:, :, 0] = np.arctan2(-full[:, :, 1], -full[:, :, 2]) / 0.1
    upper_inputs[:, :, 1] = full[:, :, 6] * 10
    with torch.no_grad():
        up = upper.net(torch.tensor(upper_inputs).reshape(-1, 14)).tanh().numpy()
        up = up.reshape(arrays["upper_command"].shape)
    upper_error = float(abs(up - arrays["upper_command"]).max())
    assert upper_error < 5e-6
    rows = report["episodes"]
    for r in rows:
        i = r["world"]
        last = int(np.flatnonzero(arrays["active"][:, i])[-1])
        duration = (last + 1) * 0.02
        assert abs(duration - r["seconds"]) < 1e-8
        for name, key in (("foot_work_J", "foot_work_J"), ("rear_work_J", "rear_work_J")):
            assert abs(float(arrays[key][last, i]) - r[name]) < 1e-6
        roll_deg = float(np.degrees(abs(arrays["roll_rad"][: last + 1, i]).max()))
        hands = float(arrays["both_hands"][: last + 1, i].mean())
        speed = arrays["speed_mps"][: last + 1, i]
        speed_fraction = float(((speed >= 1.5) & (speed <= 2.5)).mean())
        drive_gate = bool(
            r["completed"]
            and min(r["foot_work_J"], r["rear_work_J"]) >= 2 * duration
            and roll_deg <= np.degrees(0.15)
            and hands >= 0.8
            and speed_fraction >= 0.9
        )
        assert drive_gate == r["drive_gate_passed"]
        for name, ids in groups.items():
            assert (
                abs(float(arrays["actuator_work"][last, i, ids].sum()) - r["actuator_work_J"][name])
                < 1e-8
            )
        if i >= pairs:
            paired = rows[i - pairs]
            gate = bool(
                r["completed"]
                and paired["completed"]
                and r["upper_positive_power_W"] <= 2 * paired["upper_positive_power_W"]
                and r["upper_net_power_W"] <= paired["upper_net_power_W"] + 2
            )
            assert gate == r["upper_supply_gate_passed"]
    validation = {
        "passed": True,
        "paired_initial_states_identical": True,
        "source_snapshots_and_weights_hashes_match": True,
        "student_action_cpu_gpu_max_error": student_error,
        "teacher_action_cpu_gpu_max_error": teacher_error,
        "upper_bc_action_cpu_gpu_max_error": upper_error,
        "all_37_columns_excluded_from_student": True,
        "teacher_controls_only_reference_worlds": True,
        "leg_target_mapping_and_actuator_order_checked": True,
        "saved_joint_limit_mechanical_work_grouping_recomputed": True,
        "drive_gate_recomputed_from_trajectory": True,
        "upper_supply_gate_recomputed": True,
        "zero_crank_motor_no_equalities": True,
        "mode": "closed-loop, own current state at each control step",
        "performance_gates": report["groups"],
    }
    write_json(folder / "independent_validation.json", validation)
    summary = []
    for group in report["groups"]:
        rs = [r for r in rows if r["control"] == group["control"]]
        summary.append(
            {
                **group,
                "max_abs_roll_deg": max(r["max_abs_roll_deg"] for r in rs),
                "mean_foot_net_power_W": float(
                    np.mean([r["foot_work_J"] / r["seconds"] for r in rs])
                ),
                "mean_rear_power_W": float(np.mean([r["rear_work_J"] / r["seconds"] for r in rs])),
                "mean_upper_positive_power_W": float(
                    np.mean([r["upper_positive_power_W"] for r in rs])
                ),
                "mean_upper_net_power_W": float(np.mean([r["upper_net_power_W"] for r in rs])),
                "mean_left_contact_fraction": float(
                    np.mean([r["foot_contact_fraction"][0] for r in rs])
                ),
                "mean_right_contact_fraction": float(
                    np.mean([r["foot_contact_fraction"][1] for r in rs])
                ),
                "heading_gate_passed": int(
                    sum(
                        r["completed"]
                        and np.radians(r["mean_abs_heading_deg"]) <= 0.05
                        and float(abs(arrays["lateral_m"][:, r["world"]]).max()) <= 1
                        for r in rs
                    )
                ),
            }
        )
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    student_rows = rows[pairs:]
    write_json(
        folder / "acceptance.json",
        {
            "data_and_interface_checks_passed": True,
            "all_student_episodes_completed": all(r["completed"] for r in student_rows),
            "all_student_drive_gates_passed": all(r["drive_gate_passed"] for r in student_rows),
            "all_student_upper_supply_gates_passed": all(
                r["upper_supply_gate_passed"] for r in student_rows
            ),
            "all_student_strict_foot_contact_gates_passed": all(
                r["strict_foot_contact_passed"] for r in student_rows
            ),
            "student_failed_observable_drive_samples": [
                r["sample"] for r in student_rows if not r["observable_drive_gate_passed"]
            ],
            "summary": summary,
            "scope": "ideal sensor proxies; no hardware, noise, delay, or calibration validation",
            "formal_demo_replaced": False,
        },
    )
    return arrays, validation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--evaluation", type=Path)
    args = p.parse_args()
    args.model = args.model.resolve()
    torch.set_num_threads(1)
    student, saved = load_student(args.model)
    dataset = Path(saved["dataset"])
    if args.evaluation:
        train = read(args.model.parent / "training_validation.json")
        assert train["passed"] and train["model_sha256"] == sha(args.model)
        assert train["dataset_sha256"] == sha(dataset / "demonstrations.npz")
        folder = args.evaluation.resolve()
        arrays, validation = evaluation_review(folder, args.model, student, saved)
    else:
        folder = args.model.parent
        validation = train_review(dataset, args.model, student, saved)
        arrays = None
    os.environ.setdefault("MPLCONFIGDIR", str(folder / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if arrays is None:
        history = [
            json.loads(line) for line in (folder / "training.jsonl").read_text().splitlines()
        ]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        axs[0].plot(
            [r["updates"] for r in history], [r["validation"]["target_mae_rad"] for r in history]
        )
        axs[0].set(ylabel="Held-out demo target MAE (rad)")
        axs[1].plot(
            [r["updates"] for r in history], [r["validation"]["cadence_mae_rad_s"] for r in history]
        )
        axs[1].set(ylabel="Held-out demo cadence MAE (rad/s)")
        for ax in axs:
            ax.set(xlabel="Optimizer updates")
            ax.grid(alpha=0.3)
        fig.suptitle("Observable-leg student: imitation errors on held-out demonstration episodes")
        fig.savefig(folder / "training_curve.png", dpi=150)
        plt.close(fig)
    else:
        run = read(folder / "run.json")
        pairs = run["pairs"]
        groups = actuator_groups(mujoco.MjModel.from_xml_path(str(folder / "model.xml")))
        fig, axs = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
        for i, label in ((0, "227D teacher"), (pairs, "190D student")):
            last = int(np.flatnonzero(arrays["active"][:, i])[-1]) + 1
            t = arrays["time_after_s"][:last]
            axs[0, 0].plot(t, arrays["speed_mps"][:last, i], label=label)
            axs[0, 1].plot(t, arrays["foot_work_J"][:last, i], label=label)
            axs[1, 0].plot(
                t,
                arrays["actuator_positive_work"][:last, i][
                    :, groups["arms"] + groups["waist"] + groups["fingers"]
                ].sum(-1),
                label=label,
            )
            axs[1, 1].plot(t, np.degrees(arrays["roll_rad"][:last, i]), label=label)
        for ax, title, unit in zip(
            axs.flat,
            (
                "Forward speed",
                "Foot-to-crank net work",
                "Upper-body positive mechanical work",
                "Bike roll",
            ),
            ("m/s", "J", "J", "deg"),
            strict=True,
        ):
            ax.set(title=title, xlabel="Time (s)", ylabel=unit)
            ax.legend()
            ax.grid(alpha=0.3)
        fig.suptitle("Paired sample 0 | free frame, support=0, crank motor=0 | frozen upper BC")
        fig.savefig(folder / "student_comparison.png", dpi=150)
        plt.close(fig)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
