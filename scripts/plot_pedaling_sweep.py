"""Plot confirmation means and variability across the paired initial conditions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("tmp/pedaling_control_confirmation"))
    args = parser.parse_args()
    groups = json.loads((args.directory / "summary.json").read_text())["groups"]
    leads = [g["phase_lead_rad"] for g in groups]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, key, label, threshold in [
        (axes[0, 0], "foot_work_J", "Foot net work (J)", 20),
        (axes[0, 1], "rear_work_J", "Freewheel work on rear wheel (J)", 20),
        (axes[1, 0], "end_speed_mps", "End forward speed (m/s)", 1.5),
    ]:
        values = [[r[key] for r in g["episodes_detail"]] for g in groups]
        ax.errorbar(
            leads, np.mean(values, axis=1), yerr=np.std(values, axis=1), marker="o", capsize=4
        )
        ax.axhline(
            threshold, color="tab:red", linestyle="--", alpha=0.6, label="Screening threshold"
        )
        if key == "end_speed_mps":
            ax.axhline(2, color="grey", linestyle=":", label="Initial / target speed")
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    ax = axes[1, 1]
    for side, label in enumerate(["Left", "Right"]):
        values = [[r["contact_fraction"][side] * 100 for r in g["episodes_detail"]] for g in groups]
        ax.errorbar(
            leads,
            np.mean(values, axis=1),
            yerr=np.std(values, axis=1),
            marker="o",
            capsize=4,
            label=label,
        )
    ax.axhline(80, color="tab:red", linestyle="--", alpha=0.6, label="Contact threshold")
    ax.set_ylabel("Pedal contact fraction (%)")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel("Maximum command phase lead (rad)")
        ax.set_xticks(leads)
        ax.grid(alpha=0.2)
    fig.suptitle(
        "Free bicycle, frozen BC | 16 paired new starts | 10 s\nRoll support ON, crank motor OFF | mean +/- population SD"
    )
    path = args.directory / "phase_tradeoff.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
