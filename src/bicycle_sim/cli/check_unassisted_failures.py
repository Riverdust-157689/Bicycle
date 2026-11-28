"""Freeze initial/learned actors and observe what follows the original contact cutoff."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", default=["initial.pt", "best.pt", "final.pt"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.seed < 0 or len(set(args.checkpoints)) != len(args.checkpoints):
        parser.error("Use a new output directory, distinct checkpoints and nonnegative seed")
    metadata = json.loads((args.run / "run.json").read_text())
    cfg = metadata["environment"]
    if (
        cfg.get("d_balance_support_scale") != 0
        or cfg.get("crank_assistance_override") != 0
        or cfg.get("d_stationary_trainer")
        or cfg.get("d_load") != {"kind": "road", "scale": 1}
    ):
        parser.error("Expected released-frame zero-assistance normal-road training")
    jobs = []
    for name in args.checkpoints:
        path = args.run / name
        if Path(name).name != name or path.suffix != ".pt" or not path.is_file():
            parser.error("Checkpoints must be existing .pt filenames inside --run")
        output = args.output / path.stem
        jobs.append(
            {
                "checkpoint": name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "output": str(output),
                "command": [
                    sys.executable,
                    "-m",
                    "bicycle_sim.cli.validate_pedaling_dppo",
                    "--run",
                    str(args.run),
                    "--checkpoint",
                    name,
                    "--sampling-seeds",
                    str(args.seed),
                    "--phases",
                    "0",
                    "--steps",
                    "1000",
                    "--combined-evaluation",
                    "--continue-after-contact-failure",
                    "--device",
                    args.device,
                    "--output",
                    str(output),
                ],
            }
        )
    plan = {
        "frozen_actors": True,
        "actor_updates": 0,
        "critic_updates": 0,
        "balance_support_scale": 0,
        "sampling_mode": "ddim",
        "contact_termination_enabled": False,
        "physical_termination_enabled": True,
        "six_streams_per_checkpoint": True,
        "jobs": jobs,
    }
    if args.dry_run:
        print(json.dumps(plan | {"creates_output": False}, indent=2))
        return
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        parser.error("GPU diagnostic requires visible CUDA; no CPU simulation fallback")
    args.output.mkdir(parents=True)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    comparisons = []
    try:
        for job in jobs:
            print(
                json.dumps({"stage": "frozen_actor_check", "checkpoint": job["checkpoint"]}),
                flush=True,
            )
            subprocess.run(job["command"], check=True)
            validation = json.loads((Path(job["output"]) / "validation.json").read_text())
            actual_meta = json.loads((Path(job["output"]) / "run.json").read_text())
            if actual_meta["checkpoint_sha256"] != job["sha256"]:
                raise RuntimeError("Checkpoint changed during frozen-policy diagnostic")
            if not validation.get("finished") or len(validation["trials"]) != 1:
                raise RuntimeError("Incomplete frozen-policy validation")
            result = validation["trials"][0]["result"]
            if len(result["episodes"]) != 6:
                raise RuntimeError("Expected all six original sampling streams")
            episodes = [
                {
                    "seed": e["initial_noise_seed"],
                    "duration_s": e["startup_protocol"]["duration_s"],
                    "net_crank_turns": e["startup_protocol"]["net_crank_turns"],
                    "survived_20s": e["survived_horizon"],
                    "termination": e["termination_diagnostic"],
                    "contact_recovery": e["recovery_diagnostic"],
                }
                for e in result["episodes"]
            ]
            comparisons.append({"checkpoint": job["checkpoint"], "episodes": episodes})
            (args.output / "comparison.json").write_text(
                json.dumps(
                    {
                        "finished": len(comparisons) == len(jobs),
                        "actor_updates": 0,
                        "critic_updates": 0,
                        "comparisons": comparisons,
                    },
                    indent=2,
                )
                + "\n"
            )
    except Exception as exc:
        (args.output / "failure.json").write_text(json.dumps({"error": repr(exc)}, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
