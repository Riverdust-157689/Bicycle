"""Export a finite, joint rider/bicycle state reference for stage-three tracking."""

import argparse
from pathlib import Path

from bicycle_sim.tracking.reference import prepare_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--unassisted-road",
        action="store_true",
        help="Release frame, restore full road contact/load, disable support and crank motor; keep original goal states",
    )
    args = p.parse_args()
    meta = prepare_reference(
        args.source, args.output, episode=args.episode, unassisted_road=args.unassisted_road
    )
    print(
        f"Reference: {meta['transitions']} transitions, {meta['duration_s']:.2f}s; "
        f"state={meta['schema']['nq']} qpos + {meta['schema']['nv']} qvel + 70 controller; "
        f"no action supervision. Saved to {args.output}",
        flush=True,
    )
    print(f"Environment: {meta['environment_mode']}", flush=True)
    if meta["reference_motion_warning"]:
        print(f"Reference limitation: {meta['reference_motion_warning']}", flush=True)


if __name__ == "__main__":
    main()
