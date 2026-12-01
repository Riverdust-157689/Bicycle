"""Combine validated paired leg/upper observation-noise ablations across fixed seeds."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from bicycle_sim.rl.leg_student import write_json

PROFILES = ["ideal", "leg_noise", "upper_noise", "noise"]
POWER_KEYS = ["foot_power_W", "rear_power_W", "upper_positive_power_W", "upper_net_power_W"]
GATE_KEYS = [
    "completed",
    "drive_gate_passed",
    "upper_supply_gate_passed",
    "combined_gate_passed",
    "strict_foot_contact_passed",
]


def read(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output = args.output.resolve()
    if args.output.exists() and not (args.output / "comparison.json").is_file():
        p.error("Use a new output folder or the same previously validated comparison")
    runs, rows = [], []
    seen = set()
    model_hash = None
    signatures = []
    for path in args.folders:
        folder = path.resolve()
        run = read(folder / "run.json")
        validation = read(folder / "validation.json")
        result = read(folder / "results.json")
        assert validation["data_checks_passed"] and result["completed_without_exception"]
        assert result["interruption"] is None and result["sources_unchanged"]
        assert run["profiles"] == PROFILES and run["shared_noise_across_profiles"]
        assert all(spec["delay_steps"] == 0 for spec in run["profile_specs"].values())
        assert run["consumer_routes"] == {
            "ideal": {"leg": False, "upper": False},
            "leg_noise": {"leg": True, "upper": False},
            "upper_noise": {"leg": False, "upper": True},
            "noise": {"leg": True, "upper": True},
        }
        key = (run["seed"], run["noise_seed"])
        assert key not in seen
        seen.add(key)
        digest = run["source_sha256"][run["student_checkpoint"]]
        assert hashlib.sha256(Path(run["student_checkpoint"]).read_bytes()).hexdigest() == digest
        model_hash = digest if model_hash is None else model_hash
        assert model_hash == digest and run["seconds"] == 30
        # Hold everything except reset seeds constant; use source snapshots already checked by the reviewer.
        task = {k: v for k, v in run["task"].items() if k not in ("seed",)}
        leg_task = {k: v for k, v in run["leg_task"].items() if k not in ("seed",)}
        signatures.append((task, leg_task, run["noise_standard_deviation"], run["gates"]))
        assert signatures[-1] == signatures[0]
        runs.append(
            {
                "folder": str(folder),
                "seed": run["seed"],
                "noise_seed": run["noise_seed"],
                "pairs": run["pairs"],
            }
        )
        episodes = read(folder / "episodes.json")
        assert len(episodes) == run["pairs"] * 4
        for e in episodes:
            rows.append(dict(e, seed=run["seed"], noise_seed=run["noise_seed"]))
    summary, paired, effects = [], [], []
    for profile in PROFILES:
        rs = [r for r in rows if r["profile"] == profile]
        summary.append(
            {
                "profile": profile,
                "episodes": len(rs),
                **{k: sum(r[k] for r in rs) for k in GATE_KEYS},
                **{
                    "mean_" + k: float(np.mean([r[k] for r in rs]))
                    for k in POWER_KEYS + ["end_speed_mps", "seconds", "upper_action_sensor_mae"]
                },
                "max_abs_roll_deg": max(r["max_abs_roll_deg"] for r in rs),
            }
        )
    for meta in runs:
        for sample in range(meta["pairs"]):
            r = {
                p: next(
                    e
                    for e in rows
                    if e["seed"] == meta["seed"]
                    and e["noise_seed"] == meta["noise_seed"]
                    and e["sample"] == sample
                    and e["profile"] == p
                )
                for p in PROFILES
            }
            for profile in PROFILES[1:]:
                paired.append(
                    {
                        "seed": meta["seed"],
                        "noise_seed": meta["noise_seed"],
                        "sample": sample,
                        "profile": profile,
                        "both_completed": r["ideal"]["completed"] and r[profile]["completed"],
                        **{"delta_" + k: r[profile][k] - r["ideal"][k] for k in POWER_KEYS},
                    }
                )
    for profile in PROFILES[1:]:
        rs = [r for r in paired if r["profile"] == profile]
        for key in POWER_KEYS:
            values = np.array([r["delta_" + key] for r in rs if r["both_completed"]])
            effects.append(
                {
                    "profile": profile,
                    "metric": key,
                    "paired_completed_episodes": len(values),
                    "mean_delta_W": float(values.mean()) if len(values) else None,
                    "minimum_delta_W": float(values.min()) if len(values) else None,
                    "maximum_delta_W": float(values.max()) if len(values) else None,
                    "increased_episodes": int((values > 0).sum()),
                    "decreased_episodes": int((values < 0).sum()),
                }
            )
    if args.output.exists():
        previous = read(args.output / "comparison.json")
        assert previous["runs"] == runs and previous["summary"] == summary
        assert previous["student_sha256"] == model_hash
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "comparison.json",
        {
            "runs": runs,
            "summary": summary,
            "paired_effects": effects,
            "student_sha256": model_hash,
            "failed_episodes": [r for r in rows if not r["completed"]],
            "scope": "Frozen policies; matched initial conditions and shared acquisition noise; descriptive effects within tested simulation conditions",
        },
    )
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "paired_deltas.csv", paired)
    write_csv(args.output / "effects.csv", effects)
    failure_diagnostics = []
    for row in [r for r in rows if not r["completed"]]:
        meta = next(
            m for m in runs if m["seed"] == row["seed"] and m["noise_seed"] == row["noise_seed"]
        )
        with np.load(Path(meta["folder"]) / "states.npz") as f:
            times = f["time_s"] + 0.02
            world = row["world"]
            last = int(np.flatnonzero(f["active"][:, world])[-1])
            start = max(0, last - 500)
            duration = float(times[last] - times[start])
            samples = []
            for at in [5.0, 10.0, 15.0, 20.0, 25.0, row["seconds"]]:
                if at > row["seconds"]:
                    continue
                index = int(np.argmin(abs(times - at)))
                samples.append(
                    {
                        "time_s": float(times[index]),
                        "crank_turns": float(f["crank_turns"][index, world]),
                        "foot_work_J": float(f["foot_work_J"][index, world]),
                        "speed_mps": float(f["speed_mps"][index, world]),
                    }
                )
            failure_diagnostics.append(
                {
                    "seed": row["seed"],
                    "noise_seed": row["noise_seed"],
                    "world": world,
                    "sample": row["sample"],
                    "profile": row["profile"],
                    "ending": row["ending"],
                    "samples": samples,
                    "last_window_seconds": duration,
                    "last_window_crank_net_turns": float(
                        f["crank_turns"][last, world] - f["crank_turns"][start, world]
                    ),
                    "last_window_foot_net_power_W": float(
                        (f["foot_work_J"][last, world] - f["foot_work_J"][start, world]) / duration
                    )
                    if duration
                    else None,
                }
            )
    write_json(args.output / "failure_analysis.json", failure_diagnostics)
    write_json(
        args.output / "validation.json",
        {
            "input_data_checks_passed": True,
            "matched_model_tasks_noise_and_gates": True,
            "shared_noise_required": True,
            "runs": len(runs),
            "episodes_per_profile": len(rows) // 4,
            "all_completed": all(r["completed"] for r in rows),
            "all_combined_gates_passed": all(r["combined_gate_passed"] for r in rows),
            "weights_changed": False,
            "hardware_validation": False,
        },
    )
    shutil.copyfile(__file__, args.output / "compare_sensor_ablation.py")
    os.environ.setdefault("MPLCONFIGDIR", str(args.output / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    colors = ["#2878b5", "#e07b25", "#29944a", "#ad44a1"]
    for ax, key, title in zip(
        axs,
        ("foot_power_W", "upper_positive_power_W"),
        ("Foot-to-crank net power", "Upper-body positive mechanical power"),
        strict=True,
    ):
        for meta in runs:
            for sample in range(meta["pairs"]):
                vals = [
                    next(
                        r[key]
                        for r in rows
                        if r["seed"] == meta["seed"]
                        and r["noise_seed"] == meta["noise_seed"]
                        and r["sample"] == sample
                        and r["profile"] == profile
                    )
                    for profile in PROFILES
                ]
                ax.plot(range(4), vals, color="0.75", linewidth=0.6, zorder=0)
        for i, profile in enumerate(PROFILES):
            vals = [r[key] for r in rows if r["profile"] == profile]
            ax.scatter(
                np.full(len(vals), i) + np.linspace(-0.07, 0.07, len(vals)),
                vals,
                color=colors[i],
                s=22,
                alpha=0.8,
            )
            ax.scatter(i, float(np.mean(vals)), marker="D", color="black", s=55, zorder=3)
            failed = [r[key] for r in rows if r["profile"] == profile and not r["completed"]]
            if failed:
                ax.scatter(
                    np.full(len(failed), i),
                    failed,
                    marker="x",
                    color="red",
                    s=90,
                    zorder=4,
                    label="Early termination; power until termination",
                )
        ax.set(
            title=title,
            ylabel="W",
            xticks=range(4),
            xticklabels=["Ideal", "Leg sensors", "Upper IMU", "Both"],
        )
        ax.grid(axis="y", alpha=0.25)
        if any(not r["completed"] for r in rows):
            ax.legend(fontsize=7)
    axs[0].axhline(2, color="red", linestyle="--", linewidth=1, label="2 W foot-power gate")
    axs[0].legend(fontsize=8)
    fig.suptitle(
        f"{len(rows) // 4} paired initials across {len(runs)} seed sets | dots: episodes, diamonds: means\nFrozen policies | powers use each episode's recorded duration"
    )
    fig.savefig(args.output / "noise_ablation.png", dpi=160)
    plt.close(fig)
    print(json.dumps({"summary": summary, "effects": effects}, indent=2))


if __name__ == "__main__":
    main()
