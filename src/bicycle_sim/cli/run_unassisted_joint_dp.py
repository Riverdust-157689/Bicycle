"""V2 zero-aid joint MPC collection -> verified new-only dataset -> DP BC."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

from bicycle_sim.cli.collect_unassisted_joint_mpc import DEFAULT_SOURCE
from bicycle_sim.control.joint_dp_dataset import prepare
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.control.unassisted_joint_mpc import JointBalanceSettings
from bicycle_sim.rl.pedaling_mixed import digest, load_mixed_dataset


def plan(args):
    recipe = json.loads(args.planner_config.read_text())
    PedalingMpcSettings(**recipe["planner"])
    JointBalanceSettings(**recipe["balance"])
    source = args.collected_source or args.output / "collection"
    collect = [
        sys.executable,
        "-m",
        "bicycle_sim.cli.collect_unassisted_joint_mpc",
        "--source",
        str(args.motion_source),
        "--planner-config",
        str(args.planner_config),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--initial-speed-mps",
        "1.0",
        "--episode-seconds",
        str(args.episode_seconds),
        "--budget-seconds",
        str(args.collection_budget_seconds),
        "--output",
        str(source),
    ]
    train = [
        sys.executable,
        "-m",
        "bicycle_sim.cli.train_pedaling_diffusion",
        "--dataset",
        str(args.output / "dataset"),
        "--output",
        str(args.output / "il"),
        "--device",
        args.device,
        "--seed",
        str(args.training_seed),
        "--updates",
        str(args.updates),
        "--validation-mode",
        "training-fit",
        "--window-sampling",
        "uniform",
        "--action-normalization",
        "physical",
        "--save-every",
        "1000",
        "--eval-every",
        "500",
        "--observation-horizon",
        "2",
        "--prediction-horizon",
        "64",
        "--execution-horizon",
        str(args.execution_horizon),
    ]
    return {
        "protocol": "unassisted_joint_collection_then_dp_v1",
        "collected_source": str(source.resolve()),
        "motion_source": str(args.motion_source.resolve()),
        "motion_source_sha256": digest(args.motion_source / "demonstrations.npz"),
        "planner_config": recipe,
        "episode_seconds": args.episode_seconds,
        "minimum_net_crank_turns": 2 * args.episode_seconds / 8,
        "initial_speed_mps": 1.0,
        "physical_balance_support": False,
        "collection_budget_seconds": args.collection_budget_seconds,
        "collection_seed": args.seed,
        "training_seed": args.training_seed,
        "il_updates": args.updates,
        "dp_horizons": [2, 64, args.execution_horizon],
        "old_demonstrations_used_as_labels": False,
        "augmentation": [],
        "validation": "training-fit only; no independent held-out episode",
        "automatic_rl": False,
        "commands": {"collect": None if args.collected_source else collect, "train": train},
    }


def run(args, recipe):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "pipeline.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != recipe:
        raise ValueError("Pipeline recipe changed; use a new output directory")
    plan_path.write_text(json.dumps(recipe, indent=2) + "\n")
    source = Path(recipe["collected_source"])
    status, stage = {}, "collect"

    def update(**fields):
        status.update(stage=stage, **fields)
        (root / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        print(json.dumps(status), flush=True)

    try:
        if not (source / "results.json").exists():
            if args.collected_source or source.exists():
                raise ValueError("Collection incomplete; use a new output or a completed source")
            update()
            subprocess.run(recipe["commands"]["collect"], check=True)
        stage = "pack"
        update()
        dataset = root / "dataset"
        if not dataset.exists():
            prepare(source, dataset, requested_seconds=args.episode_seconds)
        arrays, _, audit = load_mixed_dataset(dataset)
        if (
            len(audit["episodes"]) != 1
            or Path(audit["episodes"][0]["source_run"]) != source
            or audit["source_results_sha256"] != digest(source / "results.json")
            or audit["source_run_sha256"] != digest(source / "run.json")
            or audit["teacher_requalification"]["requested_duration_s"] != args.episode_seconds
        ):
            raise ValueError("Packed source/qualification differs from this pipeline")
        stage = "train"
        update(transitions=len(arrays["actions"]), training_windows=len(arrays["actions"]) - 63)
        il = root / "il"
        if not (il / "results.json").exists():
            if il.exists() and any(il.iterdir()):
                # Retain partial IL, then start a fresh optimizer; no hidden optimizer resume.
                il.rename(root / f"il_incomplete_{time.time_ns()}")
            subprocess.run(recipe["commands"]["train"], check=True)
        trained = json.loads((il / "results.json").read_text())
        if (
            not trained.get("finished")
            or trained.get("updates") != args.updates
            or not all((il / name).is_file() for name in ("best.pt", "final.pt"))
        ):
            raise ValueError("DP training did not produce complete matching checkpoints")
        stage = "finished"
        update(checkpoint=str(il / "best.pt"), closed_loop_evaluated=False)
    except Exception as exc:
        update(error=f"{type(exc).__name__}: {exc}")
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--planner-config",
        type=Path,
        default=Path("configs/planning/d_unassisted_joint_body_cem.json"),
    )
    p.add_argument("--motion-source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--collected-source", type=Path)
    p.add_argument("--episode-seconds", type=float, default=40.0)
    p.add_argument("--collection-budget-seconds", type=float, default=7200.0)
    p.add_argument("--updates", type=int, default=50000)
    p.add_argument("--execution-horizon", type=int, choices=(4, 8, 16, 32), default=16)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--training-seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--resume", action="store_true", help="Reuse completed stages; partial IL restarts fresh"
    )
    args = p.parse_args()
    if (
        not math.isfinite(args.episode_seconds)
        or args.episode_seconds < 8
        or not math.isfinite(args.collection_budget_seconds)
        or args.collection_budget_seconds <= 0
        or args.updates < 1
        or min(args.seed, args.training_seed) < 0
        or abs(round(args.episode_seconds / 0.02) * 0.02 - args.episode_seconds) > 1e-6
    ):
        p.error("Need valid duration on a 20ms boundary, positive budgets and nonnegative seeds")
    if args.output.exists() and not args.resume and not args.dry_run:
        p.error("Use a new output or --resume")
    recipe = plan(args)
    if args.dry_run:
        print(json.dumps(recipe, indent=2))
        return
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        p.error("Requires visible CUDA; no implicit CPU fallback")
    run(args, recipe)


if __name__ == "__main__":
    main()
