"""Validate a fixed DP checkpoint at zero-speed phases and several sampling seeds."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.control.pedaling_startup import PHASES_DEG
from bicycle_sim.rl.contact_power import CONTACT_ONLY_PROTOCOL, POWER_DISABLED
from bicycle_sim.rl.pedaling_diffusion import FAMILY
from bicycle_sim.rl.pedaling_dppo import FAMILY as DPPO_FAMILY


def validation_cases(phases, seeds):
    """Check 0 degrees first; every case starts with a fresh policy/history."""
    if not phases or not seeds or len(set(phases)) != len(phases) or len(set(seeds)) != len(seeds):
        raise ValueError("Use nonempty distinct phases and sampling seeds")
    if any(p not in PHASES_DEG for p in phases) or any(s < 0 for s in seeds):
        raise ValueError("Use nominal six phases and nonnegative seeds")
    ordered = ([0] if 0 in phases else []) + [p for p in phases if p != 0]
    return [(phase, seed) for phase in ordered for seed in seeds]


def summarize(rows):
    result = {}
    for phase in dict.fromkeys(r["phase_deg"] for r in rows):
        group = [r for r in rows if r["phase_deg"] == phase]
        result[str(phase)] = {
            "trials": len(group),
            "first_two_turns_passed": sum(r["first_two_turns_passed"] for r in group),
            "whole_horizon_passed": sum(r["whole_horizon_passed"] for r in group),
            "median_net_turns": float(np.median([r["net_crank_turns"] for r in group])),
            "minimum_net_turns": min(r["net_crank_turns"] for r in group),
        }
    return result


def command(args, phase, seed, output):
    return [
        sys.executable,
        "-m",
        "bicycle_sim.cli.evaluate_pedaling_il",
        "--run",
        str(args.run),
        "--checkpoint",
        args.checkpoint,
        "--device",
        args.device,
        "--phase-deg",
        str(phase),
        "--sampling-seed",
        str(seed),
        "--steps",
        str(args.steps),
        "--power-definition",
        "disabled",
        "--execution-horizon",
        str(args.execution_horizon),
        "--output",
        str(output),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", default="final.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--phases", type=int, nargs="+", default=list(PHASES_DEG))
    p.add_argument("--sampling-seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--execution-horizon", type=int, default=4)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the complete workload without creating output or needing CUDA",
    )
    args = p.parse_args()
    try:
        cases = validation_cases(args.phases, args.sampling_seeds)
    except ValueError as exc:
        p.error(str(exc))
    if args.steps < 1 or args.execution_horizon < 1 or args.output.exists():
        p.error("Use positive step counts and a new output directory")
    if Path(args.checkpoint).name != args.checkpoint:
        p.error("Checkpoint must be a filename within --run")
    metadata = json.loads((args.run / "run.json").read_text())
    if metadata.get("policy_family") not in (FAMILY, DPPO_FAMILY):
        p.error("Expected a pedaling diffusion run")
    if metadata.get("task_stage") == "supported_road_startup":
        p.error("Supported-road DPPO uses bicycle_sim.cli.validate_pedaling_dppo")
    if args.execution_horizon > metadata["diffusion"]["prediction_horizon"]:
        p.error("Execution prefix exceeds prediction horizon")
    checkpoint = args.run / args.checkpoint
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    jobs = [
        {
            "phase_deg": phase,
            "sampling_seed": seed,
            "output": str(args.output / f"phase{phase:03d}" / f"seed{seed}"),
            "command": command(
                args, phase, seed, args.output / f"phase{phase:03d}" / f"seed{seed}"
            ),
        }
        for phase, seed in cases
    ]
    plan = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "power_definition": POWER_DISABLED,
        "qualification_protocol": CONTACT_ONLY_PROTOCOL,
        "steps": args.steps,
        "execution_horizon": args.execution_horizon,
        "cases": jobs,
        "total_trials": len(jobs),
        "sampling_seeds_do_not_make_gpu_physics_deterministic": True,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        p.error("Validation requires visible CUDA; no CPU fallback")
    args.output.mkdir(parents=True)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    rows = []

    def save(finished, failure=None):
        report = {
            "finished": finished,
            "power_definition": POWER_DISABLED,
            "qualification_protocol": CONTACT_ONLY_PROTOCOL,
            "checkpoint_sha256": digest,
            "requested_trials": len(jobs),
            "completed_trials": len(rows),
            "by_phase": summarize(rows),
            "trials": rows,
            "failure": failure,
            "sampling_seed_scope": "DDIM initial-noise stream; GPU physics still nondeterministic",
        }
        temp = args.output / "validation.tmp.json"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(args.output / "validation.json")

    for i, job in enumerate(jobs):
        print(
            json.dumps(
                {
                    "stage": "evaluating",
                    "trial": i + 1,
                    "total": len(jobs),
                    "phase_deg": job["phase_deg"],
                    "sampling_seed": job["sampling_seed"],
                }
            ),
            flush=True,
        )
        try:
            subprocess.run(job["command"], check=True)
            output = Path(job["output"])
            result = json.loads((output / "results.json").read_text())
            run = json.loads((output / "run.json").read_text())
            if (
                result.get("power_definition") != POWER_DISABLED
                or run.get("power_definition") != POWER_DISABLED
                or result.get("qualification_protocol") != CONTACT_ONLY_PROTOCOL
                or result.get("contact_work_statistics") is not False
                or result.get("contact_work_reward") is not False
            ):
                raise ValueError("Evaluation unexpectedly enabled retired contact work")
            if hashlib.sha256(Path(run["checkpoint"]).read_bytes()).hexdigest() != digest:
                raise ValueError("Evaluation loaded a different checkpoint")
            if run.get("initialization", {}).get("phase_deg") != job["phase_deg"]:
                raise ValueError("Evaluation used a different initial phase")
            sampling = result["diffusion_sampling"]
            if (
                sampling["sampling_seed"] != job["sampling_seed"]
                or sampling["execution_horizon"] != args.execution_horizon
            ):
                raise ValueError("Evaluation used a different sampling seed or execution prefix")
            whole, first = result["startup_protocol"], result["first_two_turns"]
            rows.append(
                {
                    "phase_deg": job["phase_deg"],
                    "sampling_seed": job["sampling_seed"],
                    "output": job["output"],
                    "duration_s": whole["duration_s"],
                    "net_crank_turns": whole["net_crank_turns"],
                    "first_two_turns_passed": bool(first and first["qualified_demonstration"]),
                    "time_to_two_turns_s": first["duration_s"] if first else None,
                    "whole_horizon_passed": bool(
                        result["requested_steps_completed"] and whole["qualified_demonstration"]
                    ),
                    "failed_gates": whole["failed_gates"],
                    "stop_reason": result["stop_reason"],
                    "sampling_seconds": sampling["sampling_seconds"],
                }
            )
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as exc:
            save(False, {"case": job["output"], "error": str(exc)})
            raise
        save(i + 1 == len(jobs))
        print(json.dumps({"stage": "trial_finished", **rows[-1]}), flush=True)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.validate_pedaling_diffusion")
    main()
