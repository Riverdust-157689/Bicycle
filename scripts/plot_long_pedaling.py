"""Compare first-episode long-horizon speed, work, roll and contact projections."""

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
    run = json.loads((args.directory / "run.json").read_text())
    summary = json.loads((args.directory / "summary.json").read_text())
    n = run["pairs"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    with np.load(args.directory / "states.npz") as states:
        t = states["time_s"]
        for name, ids, color in [
            ("BC", slice(0, n), "tab:blue"),
            ("BC + SAC", slice(n, 2 * n), "tab:orange"),
        ]:
            active = states["active"][:, ids]
            for ax, key in [
                (axes[0, 0], "speed_mps"),
                (axes[0, 1], "crank_turns"),
                (axes[0, 2], "foot_work_J"),
            ]:
                values = np.ma.masked_array(states[key][:, ids], ~active)
                ax.plot(t, values.mean(axis=1), color=color, label=name)
            values = np.ma.masked_array(np.abs(states["roll_rad"][:, ids]) * 180 / np.pi, ~active)
            axes[1, 0].plot(t, values.mean(axis=1), color=color, label=name)
            values = np.ma.masked_array(states["gap_max_m"][:, ids].max(axis=-1) * 1000, ~active)
            axes[1, 1].plot(t, values.max(axis=1), color=color, label=name)
            control = "bc" if name == "BC" else "sac"
            cohort = next(g for g in summary["groups"] if g["control"] == control)[
                "episodes_detail"
            ]
            survival = np.zeros(len(t), dtype=int)
            for row in cohort:
                end = round(row["seconds"], 2)
                survival += (t <= end + 1e-8) if row["completed"] else (t < end - 1e-8)
            axes[1, 2].step(t, survival, color=color, label=name)
    axes[0, 0].axhspan(1.5, 2.5, color="green", alpha=0.07)
    axes[1, 1].axhline(5, color="grey", ls="--", alpha=0.6)
    titles = [
        "Mean speed (active first episodes)",
        "Mean net crank turns",
        "Mean foot net work",
        "Mean absolute roll",
        "Max top-plane gap: 500 Hz interval peak",
        "Surviving first episodes",
    ]
    labels = ["m/s", "turns", "J", "degrees", "mm (plane projection)", "episodes"]
    for ax, title, label in zip(axes.flat, titles, labels, strict=True):
        ax.set(title=title, ylabel=label, xlabel="Time (s)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[1, 2].set_ylim(-0.5, n + 0.5)
    fig.suptitle(
        f"Free bicycle | support strength {run['task']['support_strength']:g} | crank motor OFF | {n} paired starts"
    )
    path = args.directory / "long_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
