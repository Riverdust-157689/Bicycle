"""Paired original / soft-wrist / soft-arm lookup+IL rollouts, without training."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

from bicycle_sim.cli.collect_balanced_road_mpc import DEFAULT_IL
from bicycle_sim.cli.collect_supported_road_mpc import write_json

PROFILES = {
    "original": None,
    "wrist_soft": "configs/control/d_wrist_soft_servo.json",
    "arm_soft": "configs/control/d_arm_soft_servo.json",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_IL)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--backend", choices=("gpu", "native"), default="gpu")
    p.add_argument("--sampling-seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--profiles", choices=tuple(PROFILES), nargs="+", default=list(PROFILES))
    p.add_argument("--initial-speed-mps", type=float, default=1.0)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output directory")
    if (
        not math.isfinite(args.initial_speed_mps)
        or args.initial_speed_mps < 0
        or not math.isfinite(args.seconds)
        or args.seconds <= 0
        or len(set(args.sampling_seeds)) != len(args.sampling_seeds)
        or min(args.sampling_seeds) < 0
        or len(set(args.profiles)) != len(args.profiles)
    ):
        p.error("Need finite speed >=0, positive seconds, distinct nonnegative seeds/profiles")
    if args.backend == "gpu" and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        p.error("Requires visible CUDA; --backend native is an explicitly labelled CPU diagnostic")
    args.output.mkdir(parents=True)
    write_json(
        args.output / "run.json",
        {
            "experiment": "arm_joint_compliance_ablation_v1",
            "profiles": args.profiles,
            "sampling_seeds": args.sampling_seeds,
            "initial_speed_mps": args.initial_speed_mps,
            "seconds": args.seconds,
            "backend": args.backend,
            "controller": "same roll-feedback lookup + IL hands/legs/waist",
            "physical_balance_support": False,
            "normal_road_load": True,
            "crank_motor_assistance": 0,
            "cartesian_force_limit_guaranteed": False,
            "no_training_or_dataset_export": True,
        },
    )
    trials = []
    for profile in args.profiles:
        output = args.output / profile
        command = [
            sys.executable,
            "-m",
            "bicycle_sim.cli.evaluate_lookup_balance_il",
            "--run",
            str(args.run),
            "--checkpoint",
            args.checkpoint,
            "--device",
            args.device,
            "--backend",
            args.backend,
            "--controllers",
            "lookup",
            "--sampling-seeds",
            *map(str, args.sampling_seeds),
            "--initial-speed-mps",
            str(args.initial_speed_mps),
            "--seconds",
            str(args.seconds),
            "--output",
            str(output),
        ]
        if PROFILES[profile] is not None:
            command.extend(["--arm-servo-config", PROFILES[profile]])
        print(
            json.dumps({"stage": "profile_started", "profile": profile, "command": command}),
            flush=True,
        )
        completed = subprocess.run(command, check=False)
        if (output / "comparison.json").is_file():
            comparison = json.loads((output / "comparison.json").read_text())
            trials.extend({"profile": profile, **trial} for trial in comparison["trials"])
        write_json(
            args.output / "comparison.json",
            {
                "finished": len(trials) == len(args.profiles) * len(args.sampling_seeds),
                "trials": trials,
            },
        )
        if completed.returncode:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
