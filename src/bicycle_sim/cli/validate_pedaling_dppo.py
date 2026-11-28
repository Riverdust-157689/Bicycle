"""Independent DPPO validation over the saved or explicitly selected startup phases."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from bicycle_sim.rl.contact_power import POWER_DISABLED
from bicycle_sim.rl.d_curriculum import validate_d_config
from bicycle_sim.rl.dppo_precision import PRECISION_PROTOCOL, precision_mode, precision_settings
from bicycle_sim.rl.pedaling_dppo import FAMILY, load_dppo
from bicycle_sim.rl.pedaling_dppo_evaluation import evaluate_policy, evaluation_score
from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand
from bicycle_sim.rl.riding_speed import road_speed_objective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--sampling-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--exploration", action="store_true")
    parser.add_argument(
        "--combined-evaluation",
        action="store_true",
        help="Run the original two seed groups together as six parallel worlds",
    )
    parser.add_argument(
        "--continue-after-contact-failure",
        action="store_true",
        help="Diagnostic only: keep running after contact faults; physical failures still terminate",
    )
    parser.add_argument(
        "--phases", type=float, nargs="+", help="Override the saved initial-phase scope"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or Path(args.checkpoint).name != args.checkpoint:
        parser.error("Use a new output directory and a checkpoint filename within --run")
    if (
        args.steps < 1
        or not args.sampling_seeds
        or min(args.sampling_seeds) < 0
        or len(set(args.sampling_seeds)) != len(args.sampling_seeds)
    ):
        parser.error("Use positive steps and distinct nonnegative seeds")
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        parser.error("Validation requires visible CUDA; no CPU fallback")
    metadata = json.loads((args.run / "run.json").read_text())
    if metadata.get("policy_family") != FAMILY:
        parser.error("Expected a pedaling DPPO run")
    cfg = metadata["environment"] | {"d_contact_power_definition": POWER_DISABLED}
    if not cfg.get("d_stationary_trainer") and cfg.get("speed_objective") is not None:
        cfg["speed_objective"] = road_speed_objective(cfg["speed_objective"])
    if args.phases is not None:
        cfg["d_start_phases_deg"] = args.phases
    from bicycle_sim.control.pedaling_startup import (
        combined_evaluation_seeds,
        configured_start_phases,
        evaluation_world_count,
    )

    if args.combined_evaluation and len(configured_start_phases(cfg)) != 1:
        parser.error("Combined six-stream evaluation requires one start phase")
    cfg["num_envs"] = (
        len(combined_evaluation_seeds(cfg, args.sampling_seeds[0]))
        if args.combined_evaluation
        else evaluation_world_count(cfg)
    )
    validate_d_config(cfg)
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    with precision_mode("ieee"), shared_cuda_stream(args.device):
        policy = load_dppo(args.run / args.checkpoint, args.device)
        evaluator = PedalingDppoStand(
            RiderGpuEnv(cfg, device=args.device),
            terminate_on_contact_failure=not args.continue_after_contact_failure,
        )
        if args.steps > evaluator.env.max_steps:
            parser.error("Evaluation exceeds the actual episode horizon")
        args.output.mkdir(parents=True)
        validation_meta = metadata | {
            "environment": cfg,
            "learning": False,
            "evaluation": True,
            "precision_protocol": PRECISION_PROTOCOL,
            "precision": precision_settings(),
            "source_precision_protocol": metadata.get("precision_protocol"),
            "contact_termination_enabled": not args.continue_after_contact_failure,
            "diagnostic_only": args.continue_after_contact_failure,
            "evaluation_layout": "combined_six_streams"
            if args.combined_evaluation
            else "single_group",
            "checkpoint": str(args.run / args.checkpoint),
            "checkpoint_sha256": hashlib.sha256(
                (args.run / args.checkpoint).read_bytes()
            ).hexdigest(),
        }
        (args.output / "run.json").write_text(json.dumps(validation_meta, indent=2) + "\n")
        results = []
        try:
            for seed in args.sampling_seeds:
                output = args.output / f"seed{seed}"
                result = evaluate_policy(
                    policy,
                    evaluator,
                    steps=args.steps,
                    seed=seed,
                    output=output,
                    explore=args.exploration,
                    world_seeds=combined_evaluation_seeds(cfg, seed)
                    if args.combined_evaluation
                    else None,
                )
                (output / "run.json").write_text(
                    json.dumps(validation_meta | {"sampling_seed": seed}, indent=2) + "\n"
                )
                results.append(
                    {
                        "seed": seed,
                        "output": str(output),
                        "score": evaluation_score(result),
                        "result": result,
                    }
                )
                (args.output / "validation.json").write_text(
                    json.dumps(
                        {
                            "finished": len(results) == len(args.sampling_seeds),
                            "actor_updates": 0,
                            "critic_updates": 0,
                            "trials": results,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                print(
                    json.dumps(
                        {
                            "stage": "seed_finished",
                            "seed": seed,
                            "score": evaluation_score(result),
                            "score_named": dict(
                                zip(
                                    (
                                        "qualified_full_horizon_episodes",
                                        "mean_target_speed_score_0_to_1",
                                        "mean_forward_distance_m",
                                    )
                                    if result.get("task_stage") == "supported_road_startup"
                                    else (
                                        "qualified_full_horizon_episodes",
                                        "first_two_turns_episodes",
                                        "mean_net_crank_turns",
                                    ),
                                    evaluation_score(result),
                                    strict=True,
                                )
                            ),
                            "actual_net_crank_turns": [
                                e["startup_protocol"]["net_crank_turns"] for e in result["episodes"]
                            ],
                        }
                    ),
                    flush=True,
                )
        except Exception as exc:
            (args.output / "failure.json").write_text(
                json.dumps({"finished": False, "error": repr(exc)}, indent=2) + "\n"
            )
            raise


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.validate_pedaling_dppo")
    main()
