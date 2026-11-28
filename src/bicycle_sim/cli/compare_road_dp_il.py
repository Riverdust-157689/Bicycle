"""Controlled IL A/B comparison on one road teacher; never starts RL updates."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from bicycle_sim.rl.diffusion_sampling import WindowSampler
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, build_windows
from bicycle_sim.rl.pedaling_mixed import digest, load_mixed_dataset


def jobs(args, variant):
    output = args.output / variant
    mode = "uniform" if variant == "A_uniform" else "acceleration-balanced"
    train = [
        sys.executable,
        "-m",
        "bicycle_sim.cli.train_pedaling_diffusion",
        "--dataset",
        str(args.dataset),
        "--output",
        str(output),
        "--device",
        args.device,
        "--updates",
        str(args.updates),
        "--seed",
        str(args.seed),
        "--validation-mode",
        "training-fit",
        "--window-sampling",
        mode,
        "--acceleration-seconds",
        "6",
        "--acceleration-fraction",
        "0.5",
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
    ]
    evaluations = []
    for checkpoint in ("best.pt", "final.pt"):
        evaluations.append(
            [
                sys.executable,
                "-m",
                "bicycle_sim.cli.train_pedaling_dppo",
                "--run",
                str(output),
                "--checkpoint",
                checkpoint,
                "--output",
                str(args.output / (variant + "_eval_" + checkpoint[:-3])),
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
                "--balance-support-scale",
                "1",
                "--motion-reward",
                "--preflight-only",
                "--skip-exploration-preflight",
                "--evaluation-steps",
                "1000",
                "--num-envs",
                "3",
            ]
        )
    return train, evaluations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("runs/d_road20s_dp_dppo_v1_seed42/dataset"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--updates", type=int, default=100000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--resume", action="store_true", help="Skip completed jobs; no partial IL optimizer resume"
    )
    args = p.parse_args()
    if args.updates < 1 or args.seed < 0:
        p.error("Positive update count and nonnegative seed required")
    if args.output.exists() and not args.resume:
        p.error("Use a fresh output or --resume")
    if not args.prepare_only and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        p.error("Actual training requires visible CUDA; no CPU fallback")
    arrays, cfg, audit = load_mixed_dataset(args.dataset)
    if (
        len(audit["episodes"]) != 1
        or len(arrays["actions"]) != 1000
        or cfg.get("d_start_phases_deg") != [0.0]
        or cfg.get("transmission", {}).get("model") != "one_way_constraint_freewheel"
    ):
        raise ValueError("Requires the prepared single 20s phase-zero revised-transmission dataset")
    windows = build_windows(arrays, DiffusionSettings())
    dt = json.loads((args.dataset / "manifest.json").read_text())["dt"]
    variants = {}
    for name, mode in [("A_uniform", "uniform"), ("B_acceleration50", "acceleration-balanced")]:
        train, evaluations = jobs(args, name)
        sampler = WindowSampler(windows, dt=dt, device="cpu", seed=args.seed + 20001, mode=mode)
        variants[name] = {"sampler": sampler.audit, "train": train, "evaluations": evaluations}
    plan = {
        "dataset_sha256": digest(args.dataset / "labels.npz"),
        "updates_per_variant": args.updates,
        "seed": args.seed,
        "fresh_initialization_each_variant": True,
        "rl_updates": False,
        "normalization_loss_architecture_unchanged": True,
        "validation": "training-fit diagnostics, same fixed windows/noise for A and B",
        "window_definition": "anchor t < 6s; complete 64-step future may cross 6s",
        "evaluation": "best and final, phase zero, 3 DDIM streams; full road load and full roll support",
        "variants": variants,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "comparison_plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Comparison parameters changed; use a new output")
    path.write_text(json.dumps(plan, indent=2) + "\n")
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "stage": "prepared",
                    "windows": len(windows["anchor_indices"]),
                    "sampling": {k: v["sampler"] for k, v in variants.items()},
                    "plan": str(path),
                },
                indent=2,
            )
        )
        return
    for name, job in variants.items():
        if not (args.output / name / "results.json").exists():
            subprocess.run(job["train"], check=True)
        for cmd in job["evaluations"]:
            folder = Path(cmd[cmd.index("--output") + 1])
            if not (folder / "completion.json").exists():
                subprocess.run(cmd, check=True)
    summary = {}
    for name in variants:
        summary[name] = {}
        for checkpoint in ("best", "final"):
            folder = args.output / (name + "_eval_" + checkpoint)
            result = json.loads((folder / "evaluation/iteration0000_ddim/results.json").read_text())
            summary[name][checkpoint] = {
                "qualified_full_horizon_count": result["qualified_full_horizon_count"],
                "mean_net_crank_turns": result["mean_net_crank_turns"],
                "episodes": [
                    {
                        "duration_s": e["startup_protocol"]["duration_s"],
                        "net_crank_turns": e["startup_protocol"]["net_crank_turns"],
                        "backward_crank_turns": e["backward_crank_turns"],
                        "distance_m": e["supported_road"]["forward_distance_m"],
                        "failed_gates": e["startup_protocol"]["failed_gates"],
                    }
                    for e in result["episodes"]
                ],
            }
    (args.output / "comparison_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
