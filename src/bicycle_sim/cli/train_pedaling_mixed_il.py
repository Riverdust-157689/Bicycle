"""Train the unchanged whole-body absolute MLP on all packed compatible experts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.cli.train_pedaling_startup_il import train
from bicycle_sim.rl.pedaling_mixed import PROTOCOL, load_mixed_dataset, split_mixed_validation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--updates", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=500)
    split_options = p.add_mutually_exclusive_group()
    split_options.add_argument("--no-validation", action="store_true")
    split_options.add_argument("--validation-episode-ids", type=int, nargs="+")
    args = p.parse_args()
    if (
        min(
            args.updates,
            args.batch_size,
            args.threads,
            args.log_every,
            args.save_every,
            args.eval_every,
        )
        < 1
        or not np.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        p.error("Counts and learning rate must be positive and finite")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("GPU training requires visible CUDA; no CPU fallback is used")
    if args.device != "cpu" and not args.device.startswith("cuda"):
        p.error("Use an explicit cuda device, or cpu for an offline diagnostic")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        p.error("Use a new or empty output directory")
    arrays, cfg, audit = load_mixed_dataset(args.dataset)
    arrays, validation, audit, split = split_mixed_validation(
        arrays, audit, [] if args.no_validation else args.validation_episode_ids
    )
    json.dumps(audit, allow_nan=False)
    recipe = {
        "protocol": PROTOCOL,
        "old_demonstrations_used": True,
        "phase_sampling": "uniform over deduplicated transitions; no source/phase quota",
        "input_normalization": "uniform mixed training statistics folded into first layer",
        "validation_kind": split["kind"],
        "dataset_split": split,
        "checkpoint_selection": (
            "best.pt by minimum held-out group_loss; periodic weights and final.pt also saved"
            if validation is not None
            else "periodic weights and final.pt; no best.pt"
        ),
        "fit_history_key": "training_fit_by_source",
        "augmentation": [],
        "backend": "offline_" + args.device,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "dataset_split.json").write_text(json.dumps(split, indent=2) + "\n")
    print(json.dumps(split), flush=True)
    train(args, arrays, cfg, audit, recipe=recipe, validation=validation)


if __name__ == "__main__":
    main()
