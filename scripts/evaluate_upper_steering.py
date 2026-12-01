"""Independently evaluate a neural upper steering policy against its cloned and PD baselines."""

import argparse
import json
from pathlib import Path

import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.steering_evaluation import evaluate_steering
from bicycle_sim.rl.steering_policy import SteeringPolicy, load_deployment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/rl/upper_steering_residual_sac.json")
    )
    p.add_argument("--model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--seed", type=int, default=10042)
    args = p.parse_args()
    if args.output.exists() or not 1 <= args.pairs <= 32 or args.seconds < 1:
        p.error("Use a new output, <=32 pairs, seconds>=1")
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        p.error("Host CUDA is required")
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        if args.model:
            policy, saved = load_deployment(args.model, "cuda:0")
            cfg = saved["task"]
        else:
            cfg = json.loads(args.config.read_text())
            base = torch.load(cfg["bc_checkpoint"], map_location="cpu", weights_only=True)
            policy = SteeringPolicy("cuda:0", cfg, base["model_state_dict"]).eval()
        evaluate_steering(
            cfg,
            policy,
            args.output,
            seconds=args.seconds,
            pairs=args.pairs,
            seed=args.seed,
            controls=("hold", "teacher_pd", "bc_nn", "sac_nn")
            if args.model
            else ("hold", "teacher_pd", "bc_nn"),
        )


if __name__ == "__main__":
    main()
