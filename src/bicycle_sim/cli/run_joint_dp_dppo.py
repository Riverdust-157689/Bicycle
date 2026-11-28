"""Train 100k-update moving-start IL, then zero-aid DPPO within one wall-clock budget."""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

from bicycle_sim.control.balance_mpc import validate_environment
from bicycle_sim.rl.pedaling_mixed import digest, load_mixed_dataset

DEFAULT_DATASET = Path("output/phase2/d_unassisted_joint_v2_40s_dp_seed2026/dataset")


def plan(args):
    arrays, cfg, audit = load_mixed_dataset(args.dataset)
    validate_environment(cfg)
    if (
        audit.get("task_variant") != "moving_start"
        or audit.get("episode_count") != 1
        or audit.get("old_demonstrations_used") is not False
    ):
        raise ValueError("Use the verified new-only moving-start joint-MPC dataset")
    initial = audit["task_initialization"]
    if digest(Path(initial["start_state_file"])) != initial["start_state_sha256"]:
        raise ValueError("Recorded moving-start state changed")
    recipe = json.loads(args.dppo_config.read_text())
    recipe["training"].update(
        iterations=args.rl_iterations, evaluation_steps=round(cfg["episode_seconds"] / 0.02)
    )
    il = args.output / "il"
    train = [
        sys.executable,
        "-m",
        "bicycle_sim.cli.train_pedaling_diffusion",
        "--dataset",
        str(args.dataset),
        "--output",
        str(il),
        "--device",
        args.device,
        "--updates",
        str(args.il_updates),
        "--seed",
        str(args.seed),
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
        "16",
    ]
    rl = [
        sys.executable,
        "-m",
        "bicycle_sim.cli.train_pedaling_dppo",
        "--run",
        str(il),
        "--checkpoint",
        "final.pt",
        "--config",
        str(args.output / "dppo_config.json"),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--preserve-moving-start",
        "--motion-reward",
        "--combined-evaluation",
        "--skip-exploration-preflight",
        "--output",
        str(args.output / "dppo"),
    ]
    return {
        "protocol": "joint_moving_start_il_then_dppo_wall_budget_v1",
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": digest(args.dataset / "labels.npz"),
        "transitions": len(arrays["actions"]),
        "il_updates": args.il_updates,
        "il_initialization": "fresh",
        "rl_initialization": "IL final.pt after all requested updates",
        "budget_seconds": args.budget_seconds,
        "budget_scope": "combined setup + IL + DPPO including evaluations; rendering excluded",
        "checkpoint_shutdown_reserve_seconds": args.shutdown_reserve_seconds,
        "initial_forward_speed_mps": initial["initial_forward_speed_mps"],
        "initial_crank_speed_rad_s": initial["initial_crank_speed_rad_s"],
        "episode_seconds": cfg["episode_seconds"],
        "physical_balance_support": False,
        "road_load_scale": 1,
        "curriculum": False,
        "dp_horizons": [2, 64, 16],
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "rl_reward": "existing D v3 net crank progress + speed + contact deficit; failure penalty >= source",
        "rl_failure_penalty": max(cfg["failure_penalty"], 24 * max(1, cfg["episode_seconds"] / 20)),
        "dppo_config": recipe,
        "commands": {"il": train, "dppo": rl},
    }


def run_stage(command, deadline, reserve):
    """Signal only this owned subprocess group; hard-stop before starting another stage."""
    child = subprocess.Popen(command, start_new_session=True)
    stopping = False
    try:
        while child.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
                return "budget_exhausted"
            if remaining <= reserve and not stopping:
                stopping = True
                print(
                    json.dumps(
                        {"stage": "budget_checkpoint_shutdown", "remaining_seconds": remaining}
                    ),
                    flush=True,
                )
                os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=min(1.0, remaining))
            except subprocess.TimeoutExpired:
                pass
        if stopping:
            return "budget_exhausted"
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
        return "finished"
    except BaseException:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
        raise


def resume_state(args, recipe):
    """Reuse only a completed IL whose DPPO process has not created its run yet."""
    if not getattr(args, "resume", False):
        return 0.0, None
    saved_plan = json.loads((args.output / "pipeline.json").read_text())
    previous = json.loads((args.output / "status.json").read_text())
    if saved_plan != recipe:
        raise ValueError(
            "Resume must preserve the saved dataset, commands, configuration and total budget"
        )
    if previous.get("status") not in {"failed", "interrupted", "budget_exhausted"}:
        raise ValueError("Resume requires a stopped pipeline, not a running or completed one")
    il = args.output / "il"
    result = json.loads((il / "results.json").read_text())
    if (
        not result.get("finished")
        or result.get("updates") != args.il_updates
        or not (il / "final.pt").is_file()
    ):
        raise ValueError(
            "Resume requires the completed requested IL and final.pt; no IL retraining"
        )
    if (args.output / "dppo").exists():
        raise ValueError(
            "DPPO already has a run directory; this flag does not resume its actor or optimizers"
        )
    if json.loads((args.output / "dppo_config.json").read_text()) != recipe["dppo_config"]:
        raise ValueError("Saved DPPO configuration changed")
    consumed = previous.get("elapsed_seconds")
    if not isinstance(consumed, (int, float)) or not math.isfinite(consumed) or consumed < 0:
        raise ValueError("Invalid recorded elapsed training time")
    return consumed, previous


def main():
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument(
        "--dppo-config",
        type=Path,
        default=Path("configs/rl/d_pedaling_dppo_unassisted_update_v2.json"),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--il-updates", type=int, default=100000)
    p.add_argument("--rl-iterations", type=int, default=1000000)
    p.add_argument("--budget-seconds", type=float, default=21600)
    p.add_argument("--shutdown-reserve-seconds", type=float, default=60)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed IL after a pre-launch DPPO failure; retain the consumed wall budget",
    )
    args = p.parse_args()
    if (
        (args.output.exists() and not args.resume)
        or (args.resume and not args.output.is_dir())
        or args.seed < 0
        or min(args.il_updates, args.rl_iterations) < 1
        or not math.isfinite(args.budget_seconds)
        or not math.isfinite(args.shutdown_reserve_seconds)
        or not 0 < args.shutdown_reserve_seconds < args.budget_seconds
    ):
        p.error(
            "Use a new output, positive training counts and a budget longer than shutdown reserve"
        )
    recipe = plan(args)
    consumed, previous_status = resume_state(args, recipe)
    if args.dry_run:
        print(
            json.dumps(
                recipe
                | {
                    "resume": args.resume,
                    "skip_completed_il": args.resume,
                    "previous_elapsed_seconds": consumed,
                    "remaining_seconds": max(0, args.budget_seconds - consumed),
                },
                indent=2,
            )
        )
        return
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        p.error("Requires visible CUDA; no CPU fallback")
    deadline = started + args.budget_seconds - consumed
    if args.resume:
        with (args.output / "resume_events.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "previous_status": previous_status,
                        "skipped_stage": "il",
                        "il_checkpoint": str(args.output / "il/final.pt"),
                        "il_checkpoint_sha256": digest(args.output / "il/final.pt"),
                        "budget_used_seconds": consumed,
                    }
                )
                + "\n"
            )
    else:
        args.output.mkdir(parents=True)
        (args.output / "pipeline.json").write_text(json.dumps(recipe, indent=2) + "\n")
        (args.output / "dppo_config.json").write_text(
            json.dumps(recipe["dppo_config"], indent=2) + "\n"
        )

    def status(stage, state, **extra):
        result = {
            "stage": stage,
            "status": state,
            "elapsed_seconds": consumed + time.monotonic() - started,
            "remaining_seconds": max(0, deadline - time.monotonic()),
            **extra,
        }
        (args.output / "status.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)

    stage = "il"
    try:
        for stage, command in recipe["commands"].items():
            if args.resume and stage == "il":
                print(
                    json.dumps(
                        {"stage": "il", "status": "reused_completed", "updates": args.il_updates}
                    ),
                    flush=True,
                )
                continue
            if deadline - time.monotonic() <= args.shutdown_reserve_seconds:
                status(stage, "budget_exhausted")
                return
            status(stage, "running")
            outcome = run_stage(command, deadline, args.shutdown_reserve_seconds)
            status(stage, outcome)
            if outcome != "finished":
                return
            if stage == "il":
                trained = json.loads((args.output / "il/results.json").read_text())
                if not trained.get("finished") or trained["updates"] != args.il_updates:
                    raise ValueError("IL did not finish the requested updates; DPPO must not start")
        status("finished", "finished")
    except BaseException as exc:
        status(
            stage,
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=repr(exc),
        )
        raise


if __name__ == "__main__":
    main()
