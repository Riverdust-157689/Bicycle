"""Evaluate a tracker continuously from reference frame zero in real physics."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from bicycle_sim.tracking.env import TrackingEnv
from bicycle_sim.tracking.reference import write_json
from bicycle_sim.tracking.trainer import evaluate, load_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cpu-diagnostic", action="store_true")
    p.add_argument(
        "--video", action="store_true", help="Render saved real poses; requires EGL and ffmpeg"
    )
    args = p.parse_args()
    device = "cpu" if args.cpu_diagnostic else args.device
    if not args.cpu_diagnostic and (not device.startswith("cuda") or not torch.cuda.is_available()):
        raise RuntimeError("CUDA is required; no automatic CPU fallback")
    actor, model, ref, manifest, meta = load_run(args.run, args.checkpoint, device)
    env = TrackingEnv(ref, manifest, 1, device, cpu_diagnostic=args.cpu_diagnostic)
    result = evaluate(env, actor, model, ref, meta["settings"], args.output)
    write_json(
        args.output / "run.json",
        {
            "source_run": str(args.run.resolve()),
            "checkpoint": args.checkpoint,
            "cpu_diagnostic": args.cpu_diagnostic,
            "actual_physics_backend": "native_cpu" if args.cpu_diagnostic else "mujoco_warp",
        },
    )
    shutil.copyfile(args.run / "scene.mjb", args.output / "scene.mjb")
    if args.video:
        from bicycle_sim.tracking.video import render_video

        render_video(args.output)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
