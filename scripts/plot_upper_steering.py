"""Show neural arm control against matched PD and cloned-network baselines."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", type=Path, nargs="+")
    for root in p.parse_args().directories:
        folder = root / "holdout"
        run = json.loads((folder / "run.json").read_text())
        result = json.loads((folder / "evaluation.json").read_text())
        labels = {
            "hold": "Arms held",
            "teacher_pd": "Analytic PD",
            "bc_nn": "Cloned neural balance",
            "sac_nn": "Neural balance + SAC",
        }
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
        with np.load(folder / "states.npz") as s:
            t = s["time_s"]
            for j, name in enumerate(run["controls"]):
                ids = slice(j * run["pairs"], (j + 1) * run["pairs"])
                active = s["active"][:, ids]
                for ax, key, factor, absolute in [
                    (axes[0, 0], "roll_rad", 180 / np.pi, True),
                    (axes[0, 2], "heading_error_rad", 180 / np.pi, True),
                    (axes[1, 0], "lateral_m", 1, True),
                    (axes[1, 1], "speed_mps", 1, False),
                    (axes[1, 2], "foot_work_J", 1, False),
                ]:
                    values = s[key][:, ids] * factor
                    if absolute:
                        values = np.abs(values)
                    ax.plot(t, np.ma.masked_array(values, ~active).mean(1), label=labels[name])
                group = next(g for g in result["groups"] if g["control"] == name)
                alive = np.zeros(len(t))
                for row in group["episodes_detail"]:
                    alive += (
                        t <= row["seconds"] + 1e-8
                        if row["completed"]
                        else t < row["seconds"] - 1e-8
                    )
                axes[0, 1].step(t, alive, label=labels[name])
        for ax, title, unit in zip(
            axes.flat,
            [
                "Absolute roll (active)",
                "Surviving first episodes",
                "Absolute heading error (active)",
                "Absolute lateral drift (active)",
                "Forward speed (active)",
                "Foot signed net work (active)",
            ],
            ["degrees", "episodes", "degrees", "m", "m/s", "J"],
            strict=True,
        ):
            ax.set(title=title, xlabel="Time (s)", ylabel=unit)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7)
        axes[0, 1].set_ylim(-0.5, run["pairs"] + 0.5)
        fig.suptitle(
            f"Zero support | no crank motor | frozen learned legs | {run['pairs']} paired starts | seed {run['seed']}"
        )
        fig.savefig(folder / "upper_policy_comparison.png", dpi=160)
        plt.close(fig)
        summary = []
        for g in result["groups"]:
            summary.append(
                {
                    "control": g["control"],
                    "completed": g["completed"],
                    "mean_seconds": g["mean_seconds"],
                    "balance_power_passed": g["balance_power_passed"],
                    "max_roll_deg": float(
                        np.degrees(max(r["max_abs_roll_rad"] for r in g["episodes_detail"]))
                    ),
                    "heading_mae_deg": float(np.degrees(g["mean_mean_abs_heading_error_rad"])),
                    "mean_max_lateral_m": g["mean_max_abs_lateral_m"],
                    "path_m": g["mean_horizontal_path_m"],
                    "end_speed_mps": g["mean_speed_mps"],
                    "foot_work_J": g["mean_foot_work_J"],
                    "tail_foot_power_W": g["mean_tail_foot_power_W"],
                    "strict_foot_contact_passed": g["strict_foot_contact_passed"],
                }
            )
        (root / "headline_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(root, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
