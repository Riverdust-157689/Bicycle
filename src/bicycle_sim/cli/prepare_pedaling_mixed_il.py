"""Prepare all currently verified compatible D expert data without training."""

import argparse
import json
from pathlib import Path

from bicycle_sim.rl.pedaling_mixed import prepare_mixed_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, default=Path("output/phase2"))
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json"),
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = prepare_mixed_dataset(
        args.source_root, args.output, json.loads(args.config.read_text())
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "episode_count",
                    "transitions",
                    "source_counts",
                    "rows_before_dedup",
                    "duplicates_removed",
                    "sampling",
                    "validation",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
