"""Compare validated frozen-policy IMU filters; keep selection and fresh holdout separate."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from bicycle_sim.rl.leg_student import write_json
from bicycle_sim.rl.steering_policy import FEATURES
from bicycle_sim.rl.upper_imu_filter import filter_spec


def read(path):
    return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--role", choices=["development", "holdout"], default="development")
    args = p.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()) and not (out / "comparison.json").exists():
        p.error("Use a new output or the same previously validated comparison")
    rows, runs, signatures, profiles = [], [], [], None
    model_hash = None
    seen = set()
    for path in args.folders:
        folder = path.resolve()
        run, validation = read(folder / "run.json"), read(folder / "validation.json")
        assert (
            validation["data_checks_passed"] and validation["causal_upper_imu_filter_reconstructed"]
        )
        assert run["shared_noise_across_profiles"] and run["seconds"] == 30
        assert (run["seed"], run["noise_seed"]) not in seen
        seen.add((run["seed"], run["noise_seed"]))
        profiles = run["profiles"] if profiles is None else profiles
        assert profiles == run["profiles"]
        digest = run["source_sha256"][run["student_checkpoint"]]
        assert hashlib.sha256(Path(run["student_checkpoint"]).read_bytes()).hexdigest() == digest
        model_hash = digest if model_hash is None else model_hash
        assert model_hash == digest
        signatures.append(
            tuple(
                {k: v for k, v in run[name].items() if k != "seed"} for name in ("task", "leg_task")
            )
            + (run["noise_standard_deviation"], run["gates"])
        )
        assert signatures[-1] == signatures[0]
        runs.append(
            {
                "folder": str(folder),
                "seed": run["seed"],
                "noise_seed": run["noise_seed"],
                "pairs": run["pairs"],
            }
        )
        rows.extend(
            dict(r, seed=run["seed"], noise_seed=run["noise_seed"])
            for r in read(folder / "episodes.json")
        )
    summary = []
    for profile in profiles:
        rs = [r for r in rows if r["profile"] == profile]
        summary.append(
            {
                "profile": profile,
                "episodes": len(rs),
                **{
                    key: sum(r[key] for r in rs)
                    for key in (
                        "completed",
                        "combined_gate_passed",
                        "stall_detected",
                        "stall_free_drive_gate_passed",
                        "strict_foot_contact_passed",
                    )
                },
                **{
                    "mean_" + key: float(np.mean([r[key] for r in rs]))
                    for key in (
                        "seconds",
                        "foot_power_W",
                        "rear_power_W",
                        "upper_positive_power_W",
                        "upper_net_power_W",
                        "upper_action_step_mae",
                        "end_speed_mps",
                    )
                },
                "max_abs_roll_deg": max(r["max_abs_roll_deg"] for r in rs),
            }
        )
    groups = {r["profile"]: r for r in summary}
    decisions, paired = [], []
    for profile in profiles:
        if "_ema" not in profile:
            continue
        base = profile.rsplit("_ema", 1)[0]
        assert base in groups
        cand, ref = groups[profile], groups[base]
        pairs = []
        for row in [r for r in rows if r["profile"] == profile]:
            original = next(
                r
                for r in rows
                if r["seed"] == row["seed"]
                and r["noise_seed"] == row["noise_seed"]
                and r["sample"] == row["sample"]
                and r["profile"] == base
            )
            pair = {
                "profile": profile,
                "reference": base,
                "seed": row["seed"],
                "noise_seed": row["noise_seed"],
                "sample": row["sample"],
                "both_completed": row["completed"] and original["completed"],
                "filter_upper_positive_W": row["upper_positive_power_W"],
                "raw_upper_positive_W": original["upper_positive_power_W"],
                "foot_power_delta_W": row["foot_power_W"] - original["foot_power_W"],
            }
            paired.append(pair)
            if pair["both_completed"]:
                pairs.append(pair)
        ratio = (
            float(
                np.mean([r["filter_upper_positive_W"] for r in pairs])
                / np.mean([r["raw_upper_positive_W"] for r in pairs])
            )
            if pairs
            else None
        )
        checks = {
            "all_filter_episodes_complete": cand["completed"] == cand["episodes"],
            "drive_gate_count_not_reduced": cand["combined_gate_passed"]
            >= ref["combined_gate_passed"],
            "stall_count_not_increased": cand["stall_detected"] <= ref["stall_detected"],
            "all_rolls_within_existing_gate": cand["max_abs_roll_deg"] <= np.degrees(0.15),
            "enough_full_pairs": len(pairs) >= 0.75 * cand["episodes"],
            "upper_positive_power_reduction_at_least_15pct": ratio is not None and ratio <= 0.85,
        }
        checks = {key: bool(value) for key, value in checks.items()}
        decisions.append(
            {
                "profile": profile,
                "reference": base,
                "completed_pairs": len(pairs),
                "paired_upper_positive_power_ratio": ratio,
                "paired_mean_foot_power_delta_W": float(
                    np.mean([r["foot_power_delta_W"] for r in pairs])
                )
                if pairs
                else None,
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
    selected = None
    if args.role == "development":
        selected = next(
            (
                p
                for p in ("noise_ema20", "noise_ema40")
                if any(d["profile"] == p and d["passed"] for d in decisions)
            ),
            None,
        )
    report = {
        "role": args.role,
        "runs": runs,
        "summary": summary,
        "filter_acceptance": decisions,
        "selected_profile": selected,
        "student_sha256": model_hash,
        "failed_episodes": [r for r in rows if not r["completed"]],
        "selection_rule": "Prefer EMA20 if eligible, otherwise EMA40; require full survival, no fewer combined drive passes, no more stalls, roll<=.15rad and >=15% paired upper-positive-power reduction with >=75% full pairs; holdout does not select another filter",
    }
    if (out / "comparison.json").exists():
        previous = read(out / "comparison.json")
        assert (
            previous["runs"] == runs
            and previous["summary"] == summary
            and previous["role"] == args.role
        )
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "comparison.json", report)
    for name, data in (("summary.csv", summary), ("paired_effects.csv", paired)):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    write_json(
        out / "validation.json",
        {
            "data_checks_passed": True,
            "model_tasks_noise_and_gates_match": True,
            "role": args.role,
            "episodes_per_condition": len(rows) // len(profiles),
            "all_completed": all(r["completed"] for r in rows),
            "all_task_gates_passed": all(r["combined_gate_passed"] for r in rows),
            "hardware_validation": False,
            "weights_changed": False,
        },
    )
    if selected:
        write_json(
            out / "observer_config.json",
            {
                "format": "bicycle_upper_imu_ema_v1",
                "status": "development_selection",
                "profile": selected,
                "filter": filter_spec(selected),
                "student_sha256": model_hash,
                "leg_student_checkpoint": run["student_checkpoint"],
                "upper_checkpoint": run["upper_checkpoint"],
                "upper_sha256": hashlib.sha256(
                    Path(run["upper_checkpoint"]).read_bytes()
                ).hexdigest(),
                "input_feature_order": FEATURES,
                "filtered_feature_indices": [0, 1],
                "control_timestep_s": run["control_timestep_s"],
                "applies_to": "upper BC only; leg observations remain unfiltered",
                "network_weights_changed": False,
            },
        )
    shutil.copyfile(__file__, out / "compare_imu_filters.py")
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    labels = [
        p.replace("upper_noise", "Upper IMU")
        .replace("noise", "Both")
        .replace("_delay20", "/20ms delivery")
        .replace("_ema", "\nEMA ")
        .replace("ideal", "Ideal")
        for p in profiles
    ]
    for ax, key, title in zip(
        axs,
        ("foot_power_W", "upper_positive_power_W"),
        ("Foot-to-crank net power", "Upper-body positive mechanical power"),
        strict=True,
    ):
        for i, profile in enumerate(profiles):
            rs = [r for r in rows if r["profile"] == profile]
            v = [r[key] for r in rs]
            ax.scatter(np.full(len(v), i) + np.linspace(-0.06, 0.06, len(v)), v, s=18, alpha=0.7)
            ax.scatter(i, float(np.mean(v)), color="black", marker="D", s=45, zorder=3)
            failed = [r[key] for r in rs if not r["completed"]]
            if failed:
                ax.scatter(np.full(len(failed), i), failed, color="red", marker="x", s=90, zorder=4)
        ax.set(title=title, ylabel="W", xticks=range(len(profiles)), xticklabels=labels)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    axs[0].axhline(2, color="red", linestyle="--", linewidth=1)
    fig.suptitle(
        f"{args.role}: {len(rows) // len(profiles)} paired initials | frozen networks | red x: early termination\nPowers use recorded durations; black diamonds: means"
    )
    fig.savefig(out / "imu_filter_comparison.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
