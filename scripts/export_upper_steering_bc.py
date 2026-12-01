"""Export a self-describing BC upper-body neural controller with SAC correction disabled."""

import argparse
import json
from pathlib import Path

import torch

from bicycle_sim.rl.steering_policy import SteeringPolicy, save_deployment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/rl/upper_steering_heading_sac.json")
    )
    p.add_argument("--output", type=Path, default=Path("tmp/upper_bc_export/upper_policy.pt"))
    p.add_argument("--evaluation", default="output/phase2/riding_models_20261123/upper_sac_heading/holdout")
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new model path")
    cfg = json.loads(args.config.read_text())
    cfg["residual_raw_scale"] = 0.0
    torch.manual_seed(cfg["seed"])
    base = torch.load(cfg["bc_checkpoint"], map_location="cpu", weights_only=True)
    policy = SteeringPolicy("cpu", cfg, base["model_state_dict"]).eval()
    basis = json.loads(Path(cfg["steering_basis"]).read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_deployment(
        args.output, policy, cfg, basis["joint_names"], basis["steering_vector_normalized"]
    )
    saved = torch.load(args.output, map_location="cpu", weights_only=False)
    saved.update(
        training_stage="bc_balance_only",
        sac_parameter_updates=0,
        supervised_steps=6000,
        evaluation_directory=args.evaluation,
        description="Supervised neural balance controller; no analytic feedback at inference; SAC correction disabled",
    )
    torch.save(saved, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
