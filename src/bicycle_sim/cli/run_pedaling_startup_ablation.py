"""Run the six-phase collection, new IL fit and matched old/new evaluation."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from bicycle_sim.rl.pedaling_corrections import physical_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=("all", "collect", "train", "evaluate"), default="all")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue collection while preserving validated complete phases",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        default=Path("output/phase2/d_pedaling_il_absolute_corrected_6s_fraction25_seed42"),
    )
    args = p.parse_args()
    if args.stage == "all" and args.output.exists() and not args.resume:
        p.error("Use a new directory for --stage all; use --stage train/evaluate after collection")
    if args.resume and args.stage not in ("all", "collect"):
        p.error(
            "--resume applies to --stage all/collect; training/evaluation use new output directories"
        )
    if args.resume and not (args.output / "data" / "manifest.json").is_file():
        p.error("--resume requires an existing collection manifest")
    if args.resume and args.stage == "all" and (args.output / "il").exists():
        p.error(
            "IL directory already exists; continue collection with --stage collect, or run evaluation separately"
        )
    if args.stage in ("all", "evaluate") and not (args.baseline / "final.pt").is_file():
        p.error("Baseline final.pt must exist for a matched comparison")
    if args.stage == "all":
        cfg = json.loads(
            Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text()
        )
        baseline_cfg = json.loads((args.baseline / "run.json").read_text())["environment"]
        if physical_config(cfg) != physical_config(baseline_cfg):
            p.error("Baseline physical/control configuration differs; resolve before collection")
    for stage, module, extra in [
        (
            "collect",
            "collect_pedaling_startups",
            ["--output", str(args.output / "data"), *(["--resume"] if args.resume else [])],
        ),
        (
            "train",
            "train_pedaling_startup_il",
            [
                "--dataset",
                str(args.output / "data"),
                "--output",
                str(args.output / "il"),
                "--updates",
                "20000",
            ],
        ),
        (
            "evaluate",
            "compare_pedaling_startup_il",
            [
                "--run",
                str(args.output / "il"),
                "--baseline",
                str(args.baseline),
                "--output",
                str(args.output / "comparison"),
            ],
        ),
    ]:
        if args.stage in ("all", stage):
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "bicycle_sim.cli." + module,
                        "--device",
                        args.device,
                        *extra,
                    ],
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                raise SystemExit(
                    f"{stage} stage failed (exit {exc.returncode}); remaining stages were not run"
                ) from None


if __name__ == "__main__":
    main()
