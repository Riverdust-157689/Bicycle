"""Repeat one unchanged IL actor and noise cohort in independent GPU processes."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.cli.run_road_il_recovery_loop import write
from bicycle_sim.control.il_recovery_loop import score, success
from bicycle_sim.rl.pedaling_mixed import digest


def command(args, folder):
    return [
        sys.executable,
        "-m",
        "bicycle_sim.cli.train_pedaling_dppo",
        "--run",
        str(args.run),
        "--checkpoint",
        args.checkpoint,
        "--output",
        str(folder),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--num-envs",
        "3",
        "--phases",
        "0",
        "--load-kind",
        "road",
        "--load-scale",
        "1",
        "--balance-support-scale",
        "1",
        "--motion-reward",
        "--preflight-only",
        "--skip-exploration-preflight",
        "--evaluation-steps",
        "1000",
    ]


def compare_decisions(reference, current):
    with np.load(reference) as a, np.load(current) as b:
        return {
            k: {
                "exactly_equal": bool(np.array_equal(a[k], b[k])),
                "max_abs_error": float(
                    np.max(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)))
                ),
            }
            for k in a.files
        }


def run(args):
    checkpoint = args.run / args.checkpoint
    plan = {
        "source": str(checkpoint.resolve()),
        "sha256": digest(checkpoint),
        "repeats": args.repeats,
        "seed": args.seed,
        "device": args.device,
        "actor_updates": 0,
        "critic_updates": 0,
        "scope": "same phase 0 zero-speed start, same three noise streams in every process",
        "configuration": "full road load, full roll support, no crank motor",
        "commands": [command(args, args.output / f"trial{i:02d}") for i in range(args.repeats)],
    }
    path = args.output / "plan.json"
    if args.resume:
        if json.loads(path.read_text()) != plan:
            raise ValueError("Prepared plan or source weights changed; use a new output")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write(path, plan)
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return
    trials = []
    for i, cmd in enumerate(plan["commands"]):
        folder = args.output / f"trial{i:02d}"
        completion = folder / "completion.json"
        evaluation = folder / "evaluation/iteration0000_ddim"
        finished = completion.exists() and json.loads(completion.read_text()).get("finished")
        if not finished or not (evaluation / "results.json").exists():
            if folder.exists():
                folder.rename(folder.with_name(folder.name + "_interrupted_" + str(time.time_ns())))
            if digest(checkpoint) != plan["sha256"]:
                raise ValueError("Source checkpoint changed during validation")
            subprocess.run(cmd, check=True)
        if digest(checkpoint) != plan["sha256"]:
            raise ValueError("Source checkpoint changed during validation")
        result = json.loads((evaluation / "results.json").read_text())
        trial = {
            "trial": i,
            "score": score(result),
            "passed": success(result),
            "episodes": [
                {
                    "seed": e["initial_noise_seed"],
                    "two_turns": e["first_two_turns"],
                    "duration_s": e["startup_protocol"]["duration_s"],
                    "net_turns": e["startup_protocol"]["net_crank_turns"],
                }
                for e in result["episodes"]
            ],
            "first_decision": str(evaluation / "first_decision.npz"),
        }
        reference = args.output / "trial00/evaluation/iteration0000_ddim/first_decision.npz"
        if reference.exists() and (evaluation / "first_decision.npz").exists():
            trial["first_decision_vs_trial00"] = compare_decisions(
                reference, evaluation / "first_decision.npz"
            )
        trials.append(trial)
        write(
            args.output / "results.json",
            {
                "finished": len(trials) == args.repeats,
                "source_sha256": plan["sha256"],
                "actor_updates": 0,
                "critic_updates": 0,
                "all_three_passed_trials": sum(t["passed"] for t in trials),
                "passed_episodes": sum(t["score"][0] for t in trials),
                "total_episodes": 3 * len(trials),
                "trials": trials,
                "interpretation": "same noise streams repeated; not new-seed or new-phase generalization",
            },
        )
        print(
            json.dumps({"trial": i, "score": trial["score"], "passed": trial["passed"]}), flush=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il"),
    )
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0 or Path(args.checkpoint).name != args.checkpoint:
        parser.error("Use positive repeat count, nonnegative seed and a checkpoint filename")
    if args.output.exists() != args.resume:
        parser.error("Use a new output or --resume")
    if not args.prepare_only and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        parser.error("Requires visible CUDA; no CPU fallback")
    run(args)


if __name__ == "__main__":
    main()
