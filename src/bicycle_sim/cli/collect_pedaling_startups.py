"""Collect exactly six nominal phase starts, from rest to two net crank turns."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.cli.collect_pedaling_corrections import write_json
from bicycle_sim.cli.collect_pedaling_dataset import run_segment
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    PedalingSamplingMpc,
    validate_planning_environment,
)
from bicycle_sim.control.pedaling_startup import (
    PHASES_DEG,
    PROTOCOL,
    load_startup_dataset,
    qualify_startup,
)
from bicycle_sim.rl.rider_model import build_rider_model


def collect(args, cfg, settings):
    built = build_rider_model(cfg)
    cases = []
    # Prepare all phases before spending GPU planning time. No pose/pitch jitter.
    for phase in PHASES_DEG:
        q, ctrl, report = build_start(built, phase, pitch_offset_rad=0.0)
        cases.append((phase, q, ctrl, report))
    if not args.resume:
        write_json(
            args.output / "initialization_checks.json",
            {"cases": [c[3] for c in cases], "gpu_validated": False},
        )
    if args.prepare_only:
        print(json.dumps({"prepared_phases_deg": PHASES_DEG, "gpu_validated": False}))
        return
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "planner": asdict(settings),
        "backend": "mjlab/MuJoCo-Warp" if args.backend == "gpu" else "native_cpu_il_rollout",
        "phases_deg": list(PHASES_DEG),
        "min_net_turns": 2.0,
        "old_demonstrations_used": False,
        "augmentation": [],
        "seed": args.seed,
        "max_steps_per_phase": args.max_steps,
        "whole_body_control": True,
        "num_actions": 35,
        "num_observations": 207,
    }
    if args.resume:
        saved = json.loads((args.output / "run.json").read_text())
        if saved != metadata:
            raise ValueError(
                "Resume requires identical protocol, seed, planner, budget and environment"
            )
        _, _, audit = load_startup_dataset(args.output, completed_only=True)
        completed = {p["phase_deg"] for p in audit["phases"] if p["cold_controller"]["nominal"]}
        recollect = {
            p["phase_deg"]: "inherited_controller_targets"
            for p in audit["phases"]
            if not p["cold_controller"]["nominal"]
        }
        manifest = json.loads((args.output / "manifest.json").read_text())
        print(
            json.dumps(
                {
                    "stage": "resume_validated",
                    "preserved_phases_deg": sorted(completed),
                    "recollect_phases": recollect,
                }
            ),
            flush=True,
        )
    else:
        completed = set()
        recollect = {}
        manifest = {
            "finished": False,
            "branches": [],
            "dt": built[0].opt.timestep * cfg["control_decimation"],
            "leg_limits_rad": built[0].actuator_ctrlrange[built[3]["leg_act"]].tolist(),
        }
        write_json(args.output / "run.json", metadata)
        write_json(args.output / "manifest.json", manifest)
    pending = [c for c in cases if c[0] not in completed]
    if pending:
        if args.backend == "native":
            from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
            from bicycle_sim.control.pedaling_native_audit import NativeBatch, NativeClone

            env = NativePedalingIlEnv(cfg, built)
            rollout = NativeBatch(cfg, built, settings.candidates)
            clone_factory = NativeClone
        else:
            from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

            env = RiderGpuEnv(cfg, device=args.device)
            rollout = RiderGpuEnv(cfg | {"num_envs": settings.candidates}, device=args.device)
            clone_factory = None
        planner = PedalingSamplingMpc(
            env,
            rollout,
            settings,
            seed=args.seed,
            clone_factory=clone_factory,
            require_repeatability=args.strict_repeatability,
        )
        write_json(
            args.output / "clone_check_policy.json",
            {
                "state_copy_and_execution_isolation_required": True,
                "repeatability_required": args.strict_repeatability,
                "repeatability_is_diagnostic_by_default": True,
                "documentation": "https://mujoco.readthedocs.io/en/3.11.0/mjwarp/#frequently-asked-questions",
                "actual_demonstration_gates_unchanged": True,
            },
        )
        planner.execution_contacts.include_force_vectors = True
        if args.backend == "gpu":
            preflight_starts(args, env, planner, pending)
    for phase, q, ctrl, initialization in pending:
        # Preserve failed/interrupted attempts before retrying the same phase.
        archive_failed_branch(args.output, manifest, phase, recollect_reason=recollect.get(phase))
        install_start(env, q, ctrl, args.backend)
        planner.execution_contacts.reset()
        # Independent but reproducible CEM samples for each phase.
        planner.generator.manual_seed(args.seed + phase)
        path = args.output / f"phase{phase:03d}"
        report, _ = run_segment(
            path,
            env,
            planner,
            args.backend,
            args.max_steps,
            2.0,
            metadata | {"initialization": initialization},
            qualifier=qualify_startup,
            save_anchor=False,
        )
        record_branch(args.output, manifest, phase, path, report)
        print(json.dumps({"phase_deg": phase, **report}), flush=True)
        if report.get("error_stage") == "clone_check":
            write_json(
                args.output / "results.json",
                {
                    "finished": False,
                    "ready_for_il": False,
                    "qualified_phases": sum(
                        b["report"]["qualified_demonstration"] for b in manifest["branches"]
                    ),
                    "requested_phases": 6,
                    "stopped_phase_deg": phase,
                    "error": report["error"],
                    "error_stage": "clone_check",
                },
            )
            raise SystemExit(
                f"Phase {phase} clone check failed: {report['error']}; see {path / 'clone_check.json'}"
            )
    manifest["finished"] = True
    write_json(args.output / "manifest.json", manifest)
    accepted = sum(b["report"]["qualified_demonstration"] for b in manifest["branches"])
    write_json(
        args.output / "results.json",
        {
            "finished": True,
            "qualified_phases": accepted,
            "requested_phases": 6,
            "ready_for_il": accepted == 6,
            "augmentation": [],
        },
    )
    if accepted != 6:
        raise SystemExit(
            "Collection finished but not all six phases passed; inspect results before training"
        )


def record_branch(root, manifest, phase, path, report):
    """Record failed pre-execution branches without inventing a transition file."""

    def digest(name):
        source = path / name
        return hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None

    transition_digest = digest("transitions.npz")
    if report["qualified_demonstration"] and transition_digest is None:
        raise RuntimeError("Qualified branch has no transition file")
    manifest["branches"].append(
        {
            "phase_deg": phase,
            "path": path.name,
            "report": report,
            "sha256": transition_digest,
            "start_state_sha256": digest("start_state.npz"),
        }
    )
    write_json(root / "manifest.json", manifest)


def archive_failed_branch(root, manifest, phase, *, recollect_reason=None):
    previous = next((b for b in manifest["branches"] if b["phase_deg"] == phase), None)
    if (
        previous
        and previous["report"]["qualified_demonstration"]
        and recollect_reason != "inherited_controller_targets"
    ):
        raise ValueError("Cannot replace a completed demonstration")
    path = root / f"phase{phase:03d}"
    if path.exists():
        archive = root / "failed_attempts"
        archive.mkdir(exist_ok=True)
        attempt = 1
        target = archive / f"{path.name}_attempt{attempt:03d}"
        while target.exists():
            attempt += 1
            target = archive / f"{path.name}_attempt{attempt:03d}"
        path.rename(target)
        manifest.setdefault("failed_attempts", []).append(
            (previous or {"phase_deg": phase})
            | {"path": str(target.relative_to(root)), "recollect_reason": recollect_reason}
        )
    manifest["branches"] = [b for b in manifest["branches"] if b["phase_deg"] != phase]
    manifest["finished"] = False
    write_json(root / "manifest.json", manifest)


def preflight_starts(args, env, planner, cases):
    """Validate every pending start before spending time collecting any of them."""
    directory = args.output / "clone_preflight"
    directory.mkdir(exist_ok=True)
    for phase, q, ctrl, _ in cases:
        install_start(env, q, ctrl, args.backend)
        planner.execution_contacts.reset()
        planner.warm_actions = planner.warm_parameters = None
        started = time.monotonic()
        error = None
        try:
            planner.check_clone_consistency()
        except (RuntimeError, FloatingPointError) as exc:
            error = str(exc)
        report = {
            **planner.last_clone_check,
            "phase_deg": phase,
            "error": error,
            "wall_seconds": time.monotonic() - started,
            "scratch_reset_before_restore": True,
        }
        index = len(list(directory.glob(f"phase{phase:03d}_attempt*.json"))) + 1
        path = directory / f"phase{phase:03d}_attempt{index:03d}.json"
        write_json(path, report)
        if getattr(planner, "last_clone_trace", None):
            np.savez_compressed(path.with_suffix(".npz"), **planner.last_clone_trace)
        print(
            json.dumps(
                {
                    "stage": "clone_preflight",
                    "phase_deg": phase,
                    "passed": report.get("passed", False),
                    "wall_seconds": report["wall_seconds"],
                    "error": error,
                    "repeatability_warning": report.get("repeatability_warning"),
                    "repeated_rollouts_agree": report.get("repeated_rollouts_agree"),
                    "substep_diagnostics": report.get("substep_diagnostics"),
                }
            ),
            flush=True,
        )
        if error or not report.get("passed"):
            write_json(
                args.output / "results.json",
                {
                    "finished": False,
                    "ready_for_il": False,
                    "stopped_phase_deg": phase,
                    "error_stage": "clone_preflight",
                    "error": error,
                    "clone_check": str(path),
                },
            )
            raise SystemExit(
                f"Phase {phase} preflight failed before collection; see {path}: {error}"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json"),
    )
    p.add_argument("--planner", type=Path, default=Path("configs/planning/d_pedaling_cem.json"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--backend", choices=("gpu", "native"), default="gpu")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-steps", type=int, default=1000, help="At most 20 s per start; no retries")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--strict-repeatability",
        action="store_true",
        help="Also require deterministic rollout agreement; GPU default keeps this as a diagnostic",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Verify and keep completed new episodes; retry remaining phases",
    )
    p.add_argument(
        "--smoke", action="store_true", help="Tiny diagnostic planner; cannot supply training data"
    )
    args = p.parse_args()
    if args.max_steps < 1 or (args.output.exists() and not args.resume):
        p.error("Require positive steps and a new output directory")
    if args.resume and (
        args.prepare_only or args.backend != "gpu" or not (args.output / "manifest.json").is_file()
    ):
        p.error("Resume needs an existing GPU collection manifest and cannot use --prepare-only")
    if (
        not args.prepare_only
        and args.backend == "gpu"
        and (not torch.cuda.is_available() or not args.device.startswith("cuda"))
    ):
        p.error("CUDA is not visible; use --prepare-only or explicit --backend native diagnostics")
    cfg = json.loads(args.config.read_text()) | {"num_envs": 1}
    validate_planning_environment(cfg)
    settings = PedalingMpcSettings(**json.loads(args.planner.read_text()))
    if args.smoke:
        settings = replace(
            settings, candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=2
        )
        args.max_steps = 2
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    context = nullcontext()
    if not args.prepare_only and args.backend == "gpu":
        from bicycle_sim.rl.cuda_context import shared_cuda_stream

        context = shared_cuda_stream(args.device)
    with context:
        collect(args, cfg, settings)


if __name__ == "__main__":
    main()
