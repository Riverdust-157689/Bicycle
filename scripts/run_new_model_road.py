"""Run pinned upstream road-start checks/collection without changing the working tree."""

import argparse
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "tmp/upstream_review_562d1df/source"
DEFAULT_OUTPUT = ROOT / "tmp/new_model_road_20261201"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare(args):
    source = args.source_root.resolve()
    output = args.output_root.resolve()
    review = json.loads((ROOT / "configs/rl/new_model_road_source.json").read_text())
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=source.parent) as temporary:
            archive = Path(temporary) / "source.tar"
            with archive.open("wb") as stream:
                subprocess.run(
                    ["git", "archive", review["upstream_commit"]],
                    cwd=ROOT,
                    stdout=stream,
                    check=True,
                )
            source.mkdir()
            with tarfile.open(archive) as bundle:
                bundle.extractall(source, filter="data")
    reference = ROOT / review["phase_reference_asset"]
    if hashlib.sha256(reference.read_bytes()).hexdigest() != review["phase_reference_sha256"]:
        raise ValueError("Published phase reference checksum mismatch")
    target = source / "output/phase1/rider_kinematic_reference.npz"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference, target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != review["phase_reference_sha256"]:
        raise ValueError("Snapshot phase reference checksum mismatch")
    hashes = {}
    for name, expected in review["source_sha256"].items():
        actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Pinned upstream source changed: {name}")
        hashes[name] = actual
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "upstream_commit": review["upstream_commit"],
        "source_root": str(source),
        "source_sha256": hashes,
        "source_integration": "isolated snapshot; original working tree preserved",
        "frame_fixed": False,
        "crank_motor_assistance": 0,
        "temporary_roll_support": True,
        "upper_control": "initial targets held; non-leg MPC proposal actions masked to zero",
        "seed": args.seed,
        "physics_dt_s": 0.002,
        "control_dt_s": 0.02,
    }
    path = output / "experiment.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Experiment configuration changed; choose a new output root")
    write(path, manifest)
    cfg = json.loads((source / "configs/planning/d_supported_road_cem.json").read_text())
    cfg.update(horizon_steps=32, execute_steps=12)
    write(output / "planner_h32_e12_legs_only.json", cfg)
    sys.path.insert(0, str(source / "src"))
    os.chdir(source)
    return source, output


def physics(args, output):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; CPU-only diagnostics do not qualify GPU checks")
    from bicycle_sim.cli.audit_coasting_gap import configure_solver_candidate, run_structure_bench
    from bicycle_sim.control.transmission_audit import audit_native, audit_warp

    from bicycle_sim.cli.audit_coasting import build_coast_bench
    from bicycle_sim.rl.cuda_context import shared_cuda_stream

    report_path = output / "physics.json"
    if report_path.exists():
        raise ValueError("Physics report already exists; preserve it and choose a new output root")
    cfg = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
    started = time.monotonic()
    report = {"device": args.device, "gpu": torch.cuda.get_device_name(0), "complete": False}
    report["transmission_native"] = audit_native(cfg["transmission"])
    report["transmission_gpu"] = audit_warp(cfg["transmission"], args.device)
    write(report_path, report)
    report["coasting"] = {}
    with shared_cuda_stream(args.device):
        for backend in ("native", "warp"):
            model = build_coast_bench(
                mass_kg=43.3942352, rolling_m=0.00405, guided=False, separate_ballast=True
            )
            configure_solver_candidate(model, cone="elliptic", friction_time=0.005)
            result = run_structure_bench(model, seconds=20, backend=backend, device=args.device)
            report["coasting"][backend] = result
            print(
                json.dumps(
                    {
                        "event": "coasting",
                        "backend": backend,
                        **{k: v for k, v in result.items() if k != "samples"},
                    }
                ),
                flush=True,
            )
            write(report_path, report)
    checks = {
        "transmission_native": report["transmission_native"]["passed"],
        "transmission_gpu": report["transmission_gpu"]["passed"],
    }
    for backend, r in report["coasting"].items():
        checks[backend + "_drag"] = (
            abs(r["speed_at_10s_mps"]) < 0.55 and abs(r["speed_at_20s_mps"]) < 0.02
        )
        checks[backend + "_passive"] = r["maximum_sampled_passive_actuator_power_W"] < 1e-8
        checks[backend + "_warnings"] = r["solver_warnings"] == 0
    checks["coast_backend_agreement"] = (
        abs(
            report["coasting"]["native"]["speed_at_10s_mps"]
            - report["coasting"]["warp"]["speed_at_10s_mps"]
        )
        < 0.03
    )
    report.update(
        complete=True,
        checks=checks,
        passed=all(checks.values()),
        wall_seconds=time.monotonic() - started,
    )
    write(report_path, report)
    print(
        json.dumps(
            {
                "event": "physics_finished",
                "passed": report["passed"],
                "wall_seconds": report["wall_seconds"],
            }
        ),
        flush=True,
    )
    if not report["passed"]:
        raise RuntimeError("Physics audit failed; collection is disabled")


def collect(args, output):
    import bicycle_sim.control.pedaling_mpc as mpc

    class LegOnlyMpc(mpc.PedalingSamplingMpc):
        def evaluate(self, candidates, *positional, **keywords):
            # Mask BEFORE both candidate physics and plan selection. Returned
            # executable plans therefore have identical fixed upper targets.
            candidates[..., :20] = 0
            candidates[..., 32:] = 0
            return super().evaluate(candidates, *positional, **keywords)

    mpc.PedalingSamplingMpc = LegOnlyMpc
    stage = args.stage
    if stage != "prepare":
        report = json.loads((output / "physics.json").read_text())
        if not report.get("passed"):
            raise RuntimeError("Run and pass the physics stage first")
    destination = output / ("initialization" if stage == "prepare" else stage)
    argv = [
        "collect_supported_road_mpc",
        "--device",
        args.device,
        "--planner-config",
        str(output / "planner_h32_e12_legs_only.json"),
        "--output",
        str(destination),
        "--seed",
        str(args.seed),
        "--phases-deg",
        *map(str, args.phases_deg),
        "--budget-seconds",
        str(args.budget_seconds),
        "--attempt-budget-seconds",
        str(args.attempt_budget_seconds),
        "--max-attempts",
        str(args.max_attempts),
    ]
    if stage == "prepare":
        argv.append("--prepare-only")
    elif stage == "smoke":
        argv.append("--smoke")
    if args.resume:
        argv.append("--resume")
    write(output / (stage + "_command.json"), {"argv": argv, "cwd": str(Path.cwd())})
    sys.argv = argv
    runpy.run_module("bicycle_sim.cli.collect_supported_road_mpc", run_name="__main__")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "physics",
            "prepare",
            "smoke",
            "collect",
            "train",
            "evaluate",
            "render",
            "correct",
            "retry",
        ],
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--phases-deg", nargs="+", type=float, default=[0])
    parser.add_argument("--budget-seconds", type=float, default=1800)
    parser.add_argument("--attempt-budget-seconds", type=float, default=1200)
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--updates", type=int, default=10000)
    parser.add_argument("--evaluation-name", default="bc_evaluation")
    parser.add_argument("--fit-name", default="leg_bc")
    parser.add_argument("--startup-weight", type=float, default=1.0)
    parser.add_argument(
        "--controllers",
        nargs="+",
        choices=["hold", "current_angle", "bc", "replay", "phase_reference"],
        default=["hold", "current_angle", "bc"],
    )
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--correction-name", default="correction_round01")
    parser.add_argument("--max-branches", type=int, default=3)
    parser.add_argument("--retry-source")
    parser.add_argument("--proposal-ramp", type=float, default=3.0)
    parser.add_argument("--corrections", nargs="*", type=Path, default=[])
    parser.add_argument("--initial-fit")
    parser.add_argument("--correction-fraction", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--target-history", action="store_true")
    parser.add_argument("--full-observation", action="store_true")
    parser.add_argument(
        "--target-representation", choices=["absolute", "delta"], default="absolute"
    )
    args = parser.parse_args()
    args.corrections = [p.resolve() for p in args.corrections]
    if args.full_observation and args.target_history:
        parser.error("The full observation already includes target history")
    if not 0 < args.correction_fraction < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("Use a correction fraction in (0,1) and positive finite learning rate")
    if args.updates < 1 or not 0 < args.startup_weight < float("inf"):
        parser.error("Use positive updates and a finite positive startup weight")
    if not 0 < args.seconds <= 20:
        parser.error("Evaluation duration must be in (0,20] seconds")
    if not 1 <= args.repeats <= 10:
        parser.error("Use 1 to 10 explicitly budgeted evaluation repetitions")
    if Path(args.fit_name).name != args.fit_name or args.fit_name in (".", ".."):
        parser.error("Fit name must be a single directory name")
    if args.resume and args.stage not in ("collect", "prepare", "smoke"):
        parser.error("--resume currently applies to collection stages only")
    _, output = prepare(args)
    invocation = {
        "utc": datetime.now(UTC).isoformat(),
        "argv": sys.argv.copy(),
        "stage": args.stage,
        "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with (output / "invocations.jsonl").open("a") as stream:
        stream.write(json.dumps(invocation, ensure_ascii=False) + "\n")
    if args.stage == "physics":
        physics(args, output)
    elif args.stage in ("train", "evaluate", "render", "correct", "retry"):
        sys.path.insert(0, str(ROOT / "scripts"))
        from train_road_leg_bc import evaluate, train

        if args.stage == "retry":
            from road_leg_corrections import retry

            if not args.retry_source:
                parser.error("Retry requires --retry-source naming a completed collection")
            retry(
                output,
                source_name=args.retry_source,
                name=args.correction_name,
                proposal_ramp=args.proposal_ramp,
                device=args.device,
                seed=args.seed,
                budget_seconds=args.budget_seconds,
                branch_budget_seconds=args.attempt_budget_seconds,
            )
        elif args.stage == "correct":
            from road_leg_corrections import collect as collect_corrections

            collect_corrections(
                output,
                fit_name=args.fit_name,
                name=args.correction_name,
                device=args.device,
                seed=args.seed,
                budget_seconds=args.budget_seconds,
                branch_budget_seconds=args.attempt_budget_seconds,
                max_branches=args.max_branches,
            )
        elif args.stage == "train":
            train(
                output,
                updates=args.updates,
                seed=args.seed,
                fit_name=args.fit_name,
                startup_weight=args.startup_weight,
                correction_runs=args.corrections,
                initial_fit=args.initial_fit,
                correction_fraction=args.correction_fraction,
                learning_rate=args.learning_rate,
                target_history=args.target_history,
                target_representation=args.target_representation,
                full_observation=args.full_observation,
            )
        elif args.stage == "render":
            from render_new_model_road import render

            render(output, fit_name=args.fit_name, evaluation_name=args.evaluation_name)
        else:
            evaluate(
                output,
                device=args.device,
                seed=args.seed,
                evaluation_name=args.evaluation_name,
                fit_name=args.fit_name,
                controllers=args.controllers,
                seconds=args.seconds,
                repeats=args.repeats,
            )
    else:
        collect(args, output)


if __name__ == "__main__":
    main()
