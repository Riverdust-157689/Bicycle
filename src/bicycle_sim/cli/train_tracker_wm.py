"""Train stage-three basic future-reference tracker with a rider+bicycle WM."""

import argparse
import json
from pathlib import Path

from bicycle_sim.tracking.checkpoint import read_checkpoint
from bicycle_sim.tracking.trainer import train, validate_settings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument(
        "--resume",
        type=Path,
        help="Checkpoint file; inherit its settings/reference unless overridden; use a new output directory",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--future-frames", type=int)
    p.add_argument("--imagination-horizon", type=int)
    p.add_argument("--num-envs", type=int)
    p.add_argument("--budget-seconds", type=float)
    p.add_argument("--max-vector-steps", type=int)
    p.add_argument(
        "--smoke", action="store_true", help="Short GPU integration, not a learning result"
    )
    p.add_argument(
        "--cpu-diagnostic", action="store_true", help="Explicit one-world CPU integration only"
    )
    args = p.parse_args()
    if args.config is not None:
        cfg = json.loads(args.config.read_text())
    elif args.resume is not None:
        cfg = read_checkpoint(args.resume)["settings"].copy()
    else:
        cfg = json.loads(Path("configs/tracking/tracker_wm_v2_unassisted.json").read_text())
    if args.reference is None:
        if args.resume is None:
            p.error("--reference is required for a new training run")
        args.reference = args.resume.parent / "reference"
    if args.smoke or args.cpu_diagnostic:
        cfg.update(
            actor_width=32,
            model_width=64,
            num_envs=1 if args.cpu_diagnostic else 6,
            max_vector_steps=24,
            model_window=2,
            imagination_horizon=4,
            wm_batch=4,
            actor_batch=4,
            wm_updates=1,
            critic_epochs=1,
            critic_minibatches=1,
            replay_capacity=256,
            budget_seconds=120,
            log_interval=4,
            save_interval=12,
            evaluation_interval=12,
            start_zero_fraction=1.0,
        )
    for name in (
        "future_frames",
        "imagination_horizon",
        "num_envs",
        "budget_seconds",
        "max_vector_steps",
    ):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    validate_settings(cfg)
    train(
        args.reference,
        args.output,
        cfg,
        device="cpu" if args.cpu_diagnostic else args.device,
        seed=args.seed,
        cpu_diagnostic=args.cpu_diagnostic,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
