"""Evaluate MLP or diffusion actors at the same six zero-speed starts."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from bicycle_sim.control.pedaling_startup import PHASES_DEG
from bicycle_sim.rl.contact_power import CONTACT_ONLY_PROTOCOL, POWER_DISABLED
from bicycle_sim.rl.pedaling_corrections import physical_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="New absolute-action IL run")
    p.add_argument(
        "--checkpoints",
        nargs="+",
        default=["checkpoint_6000.pt", "final.pt"],
        help="New-run weights to compare; e.g. best.pt final.pt",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        default=Path("output/phase2/d_pedaling_il_absolute_corrected_6s_fraction25_seed42"),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--baseline-label", default="old_il25_final")
    p.add_argument("--sampling-seed", type=int, default=42)
    p.add_argument("--execution-horizon", type=int, help="Override diffusion execution prefix")
    p.add_argument("--power-definition", choices=("disabled",), default="disabled")
    args = p.parse_args()
    if args.steps < 1 or args.output.exists():
        p.error("Use positive steps and a new output directory")
    labels = [name.removesuffix(".pt").removeprefix("checkpoint_") for name in args.checkpoints]
    if len(set(labels)) != len(labels) or any(
        Path(name).name != name or not name.endswith(".pt") for name in args.checkpoints
    ):
        p.error("Use distinct checkpoint filenames ending in .pt within --run")
    metadata = json.loads((args.run / "run.json").read_text())
    cfg = metadata["environment"]
    baseline_cfg = json.loads((args.baseline / "run.json").read_text())["environment"]
    if physical_config(cfg) != physical_config(baseline_cfg):
        p.error("Baseline and new IL use different physical/control configurations")
    family = metadata.get("policy_family")
    prefix = {"pedaling_diffusion_action_chunk_v1": "new_dp_", "pedaling_dppo_v1": "new_dppo_"}.get(
        family, "new_il_"
    )
    if Path(args.baseline_label).name != args.baseline_label or args.baseline_label in {".", ".."}:
        p.error("Use a simple baseline label")
    if args.baseline_label in {prefix + label for label in labels}:
        p.error("Baseline label conflicts with a new policy label")
    policies = [
        (args.baseline_label, args.baseline, "final.pt"),
        *(
            (prefix + label, args.run, checkpoint)
            for label, checkpoint in zip(labels, args.checkpoints, strict=True)
        ),
    ]
    for _, run, checkpoint in policies:
        if not (run / checkpoint).is_file():
            p.error(f"Missing checkpoint: {run / checkpoint}")
    args.output.mkdir(parents=True)
    comparison = {
        "same_phases_deg": list(PHASES_DEG),
        "initial_velocities": "all_zero",
        "deterministic": prefix == "new_il_",
        "sampling_seed": args.sampling_seed,
        "fixed_sampling_seed_does_not_make_gpu_physics_deterministic": True,
        "policies": {},
        "power_definition": POWER_DISABLED,
        "qualification_protocol": CONTACT_ONLY_PROTOCOL,
    }
    for name, run, checkpoint in policies:
        phase_results = []
        for phase in PHASES_DEG:
            output = args.output / name / f"phase{phase:03d}"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bicycle_sim.cli.evaluate_pedaling_il",
                    "--run",
                    str(run),
                    "--checkpoint",
                    checkpoint,
                    "--device",
                    args.device,
                    "--phase-deg",
                    str(phase),
                    "--steps",
                    str(args.steps),
                    "--sampling-seed",
                    str(args.sampling_seed),
                    "--power-definition",
                    args.power_definition,
                    *(
                        ["--execution-horizon", str(args.execution_horizon)]
                        if args.execution_horizon is not None
                        else []
                    ),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            result = json.loads((output / "results.json").read_text())
            protocol = result["startup_protocol"]
            first_two = result["first_two_turns"]
            phase_results.append(
                {
                    "phase_deg": phase,
                    "two_turns_passed": bool(first_two and first_two["qualified_demonstration"]),
                    "time_to_two_turns_s": first_two["duration_s"] if first_two else None,
                    "net_crank_turns": protocol["net_crank_turns"],
                    "duration_s": protocol["duration_s"],
                    "forward_fraction": protocol["forward_rotation_fraction"],
                    "max_foot_position_error_m": protocol["max_foot_position_error_m"],
                    "stop_reason": result["stop_reason"],
                    "physics_error": result["physics_error"],
                    "whole_rollout": protocol,
                }
            )
        comparison["policies"][name] = {
            "checkpoint": str(run / checkpoint),
            "checkpoint_sha256": hashlib.sha256((run / checkpoint).read_bytes()).hexdigest(),
            "two_turns_passed_count": sum(r["two_turns_passed"] for r in phase_results),
            "median_net_turns": float(np.median([r["net_crank_turns"] for r in phase_results])),
            "minimum_net_turns": min(r["net_crank_turns"] for r in phase_results),
            "phases": phase_results,
        }
        (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: {
                    key: v[key]
                    for key in ("two_turns_passed_count", "median_net_turns", "minimum_net_turns")
                }
                for k, v in comparison["policies"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.compare_pedaling_startup_il")
    main()
