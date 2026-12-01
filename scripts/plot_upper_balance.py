"""Upper-hold versus learned arms/waist: survival, roll, speed and steering."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for folder in sorted((args.directory / "final_eval").iterdir()):
        settings = json.loads((folder / "run.json").read_text())
        report = json.loads((folder / "evaluation.json").read_text())
        pairs = settings["pairs"]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        with np.load(folder / "states.npz") as states:
            t = states["time_s"]
            for name, ids, control in [
                ("Upper targets held", slice(0, pairs), "upper_hold"),
                ("Learned upper control", slice(pairs, 2 * pairs), "upper_sac"),
            ]:
                alive = states["active"][:, ids]
                for ax, key, factor in [
                    (axes[0, 0], "roll_rad", 180 / np.pi),
                    (axes[1, 0], "speed_mps", 1),
                    (axes[1, 1], "steer_rad", 180 / np.pi),
                ]:
                    values = states[key][:, ids] * factor
                    if key == "roll_rad":
                        values = np.abs(values)
                    ax.plot(t, np.ma.masked_array(values, ~alive).mean(axis=1), label=name)
                cohort = next(g for g in report["groups"] if g["control"] == control)[
                    "episodes_detail"
                ]
                survival = np.zeros(len(t), dtype=int)
                for row in cohort:
                    end = round(row["seconds"], 2)
                    survival += (t <= end + 1e-8) if row["completed"] else (t < end - 1e-8)
                axes[0, 1].step(t, survival, label=name)
        for ax, title, ylabel in zip(
            axes.flat,
            [
                "Mean absolute roll (active first episodes)",
                "Surviving first episodes",
                "Mean forward speed (active)",
                "Mean steering angle (active)",
            ],
            ["degrees", "episodes", "m/s", "degrees"],
            strict=True,
        ):
            ax.set(title=title, xlabel="Time (s)", ylabel=ylabel)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        axes[0, 1].set_ylim(-0.5, pairs + 0.5)
        fig.suptitle(
            f"Frozen legs | support {settings['support_strength']:g} | crank motor OFF | {pairs} paired starts"
        )
        fig.savefig(folder / "balance_comparison.png", dpi=160)
        plt.close(fig)
        print(folder / "balance_comparison.png")


if __name__ == "__main__":
    main()
