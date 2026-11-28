"""One qualified 20s road teacher -> DP BC -> fixed-phase balance-withdrawal DPPO."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from bicycle_sim.control.road_dp_dataset import prepare
from bicycle_sim.rl.pedaling_mixed import load_mixed_dataset

DEFAULT_SOURCE = Path(
    "output/phase2/d_road_h32_e12_constraint_v1_seed2026_r2/confirmation_h032_e012_phase0.0_seed2026"
)


def commands(args):
    base = [sys.executable, "-m"]
    il = args.output / "il"
    return [
        base
        + [
            "bicycle_sim.cli.train_pedaling_diffusion",
            "--dataset",
            str(args.output / "dataset"),
            "--output",
            str(il),
            "--device",
            args.device,
            "--seed",
            str(args.seed),
            "--updates",
            str(args.updates),
            "--validation-mode",
            "training-fit",
            "--save-every",
            "1000",
            "--eval-every",
            "500",
            "--observation-horizon",
            "2",
            "--prediction-horizon",
            "64",
            "--execution-horizon",
            "4",
        ],
        base
        + [
            "bicycle_sim.cli.train_pedaling_dppo",
            "--run",
            str(il),
            "--checkpoint",
            "best.pt",
            "--output",
            str(args.output / "il_road_evaluation"),
            "--device",
            args.device,
            "--seed",
            str(args.seed),
            "--phases",
            "0",
            "--load-kind",
            "road",
            "--load-scale",
            "1",
            "--motion-reward",
            "--preflight-only",
            "--skip-exploration-preflight",
            "--evaluation-steps",
            "1000",
            "--num-envs",
            "3",
        ],
        base
        + [
            "bicycle_sim.cli.run_pedaling_load_curriculum",
            "--run",
            str(il),
            "--checkpoint",
            "best.pt",
            "--output",
            str(args.output / "curriculum"),
            "--device",
            args.device,
            "--seed",
            str(args.seed),
            "--phases",
            "0",
            "--config",
            "configs/rl/d_pedaling_balance_curriculum.json",
            "--start-kind",
            "road",
            "--start-scale",
            "1",
            "--stage-iterations",
            str(args.stage_iterations),
        ],
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--updates", type=int, default=20000)
    p.add_argument("--stage-iterations", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip finished stages; resume curriculum, not partial IL",
    )
    args = p.parse_args()
    if min(args.updates, args.stage_iterations) < 1 or args.seed < 0:
        p.error("Use positive budgets and nonnegative seed")
    if args.output.exists() and not args.resume:
        p.error("Use a new output or --resume")
    if not args.prepare_only and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        p.error("Training requires visible CUDA; no CPU fallback")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.output / "dataset"
    if not dataset.exists():
        prepare(args.source, dataset)
    arrays, cfg, audit = load_mixed_dataset(dataset)
    if (
        len(audit["episodes"]) != 1
        or Path(audit["episodes"][0]["source_run"]) != args.source.resolve()
    ):
        raise ValueError("Dataset source differs")
    if cfg.get("d_start_phases_deg") != [0.0]:
        raise ValueError("This experiment is explicitly phase-zero startup")
    jobs = commands(args)
    plan = {
        "source": str(args.source.resolve()),
        "transitions": len(arrays["actions"]),
        "augmentation": [],
        "old_data_used": False,
        "validation": "training-fit only; no independent held-out trajectory",
        "physics": cfg,
        "dp_horizons": [2, 64, 4],
        "phases_deg": [0],
        "road_load_scale": 1.0,
        "balance_support_scales": [1.0, 0.75, 0.5, 0.25, 0.1, 0.0],
        "stage_iterations": args.stage_iterations,
        "il_updates": args.updates,
        "seed": args.seed,
        "commands": jobs,
    }
    plan_file = args.output / "pipeline.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        previous = json.loads(plan_file.read_text())
        if "load_scales" not in previous or (args.output / "curriculum").exists():
            raise ValueError("Pipeline parameters changed; use a new output")
        plan_file.with_name("pipeline_load_recipe_superseded.json").write_text(
            json.dumps(previous, indent=2) + "\n"
        )
    plan_file.write_text(json.dumps(plan, indent=2) + "\n")
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "stage": "prepared",
                    "transitions": len(arrays["actions"]),
                    "training_windows": len(arrays["actions"]) - 63,
                    "gpu_validated": False,
                    "plan": str(plan_file),
                },
                indent=2,
            )
        )
        return
    # Completed IL is reused; partial IL is never silently treated as trained.
    if not (args.output / "il/results.json").exists():
        subprocess.run(jobs[0], check=True)
    if not (args.output / "il_road_evaluation/completion.json").exists():
        subprocess.run(jobs[1], check=True)
    curriculum = jobs[2]
    if (args.output / "curriculum/curriculum.json").exists():
        curriculum = curriculum + ["--resume"]
    subprocess.run(curriculum, check=True)


if __name__ == "__main__":
    main()
