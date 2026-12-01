"""Plot paired first-episode traces from the free-bike pedaling pilot."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("tmp/pedaling_sac_pilot"))
    parser.add_argument("--baseline", type=Path, default=Path("tmp/pedaling_bc_baseline_v2"))
    parser.add_argument("--trained-label", default="BC + SAC, 8192 transitions")
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for directory, label, color, force_ax in [
        (args.baseline, "BC, zero residual", "tab:blue", axes[1, 0]),
        (args.pilot, args.trained_label, "tab:orange", axes[1, 1]),
    ]:
        trace = json.loads((directory / "trajectory_env0.json").read_text())
        t = np.array([row["time_s"] for row in trace])
        axes[0, 0].plot(t, [row["speed_mps"] for row in trace], label=label, color=color)
        axes[0, 1].plot(t, [row["crank_net_turns"] for row in trace], label=label, color=color)
        force = np.array([row["foot_normal_force_N"] for row in trace])
        force_ax.plot(t, force[:, 0], label="Left")
        force_ax.plot(t, force[:, 1], label="Right", alpha=0.8)
        force_ax.set(title=label, ylabel="Pedal normal force (N)")
    force_max = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(0, force_max)
    axes[0, 0].axhspan(1.5, 2.5, color="green", alpha=0.08, label="Speed band")
    axes[0, 0].set(ylabel="Forward speed (m/s)", title="Speed decay from a 2 m/s start")
    axes[0, 1].set(ylabel="Net crank turns", title="Continuous crank progress")
    for ax in axes.flat:
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Free bicycle | roll support ON | crank motor OFF | evaluation env 0")
    fig.savefig(args.pilot / "comparison.png", dpi=160)
    plt.close(fig)
    print(args.pilot / "comparison.png")


if __name__ == "__main__":
    main()
