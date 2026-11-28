"""Budgeted prediction/execution horizon sweep with unchanged road/contact physics."""

import argparse
import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import torch

from bicycle_sim.cli.collect_supported_road_mpc import collect_attempt, write_json
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    PedalingSamplingMpc,
    validate_planning_environment,
)
from bicycle_sim.control.road_mpc_benchmark import (
    PROTOCOL,
    comparison,
    recommendation,
    select_finalists,
    sequential_search,
    startup_screen,
    trial_order,
    validate_protocol,
    variants,
)
from bicycle_sim.tracking.reference import digest


def write_comparison(output, manifest, choices, base, args, dt):
    report = comparison(
        manifest["cases"],
        choices,
        screen_cases=len(args.phases_deg) * len(args.seeds),
        confirmation_cases=len(args.confirmation_phases_deg) * len(args.seeds),
        dt=dt,
        base=base,
    )
    selected = recommendation(report, choices)
    write_json(
        output / "comparison.json",
        {
            "variants": report,
            "recommendation": selected,
            "budget_used_seconds": manifest["budget_used_seconds"],
            "shared_setup_seconds": manifest.get("shared_setup_seconds"),
            "suite_qualified_seconds_per_wall_hour": (
                3600 * sum(r["qualified_seconds"] for r in report) / manifest["budget_used_seconds"]
                if manifest["budget_used_seconds"]
                else 0
            ),
            "contact_work_statistics": False,
            "contact_work_reward": False,
        },
    )
    columns = [k for k in report[0] if k != "full_case_failures"]
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report)
    text = [
        "# Road MPC horizon comparison",
        "",
        "All cases retain the same physics, search population, costs and contact gates.",
        "Screen prefixes are diagnostics, never accepted demonstrations.",
        "Wall costs include failed cases. Ideal work ratios are estimates, not measured speedups.",
        "",
        "| H / execute | Prediction / execution (s) | Ideal work ratio | Screen pass | Wall s / sim s (screen) | Qualified 20s | Accepted sim s / wall h |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report:
        cost = r["screen_wall_per_sim_second"]
        cost = f"{cost:.2f}" if cost is not None else "pending"
        text.append(
            f"| {r['horizon_steps']} / {r['execute_steps']} | "
            f"{r['prediction_seconds']:.2f} / {r['execution_seconds']:.2f} | "
            f"{r['ideal_work_ratio_to_baseline']:.3f} | "
            f"{r['screen_passes']}/{r['screen_cases']} | {cost} | "
            f"{r['qualified_20s_cases']}/{r['confirmation_cases']} | "
            f"{r['qualified_seconds_per_wall_hour']:.2f} |"
        )
    text.extend(
        [
            "",
            "Recommendation: "
            + (selected["variant"] if selected["available"] else selected["reason"]),
            "",
            "Details and per-case failure gates: comparison.json and manifest.json.",
        ]
    )
    (output / "comparison.md").write_text("\n".join(text) + "\n")
    write_json(output / "recommendation.json", selected)
    target = output / "recommended_planner.json"
    if selected["available"]:
        write_json(target, selected["planner"])
    elif target.exists():
        target.unlink()
    return report


def run(args):
    started = time.monotonic()
    validate_protocol(args)
    cfg = json.loads(args.config.read_text())
    cfg.update(num_envs=1, seed=args.seeds[0], episode_seconds=20.0)
    validate_planning_environment(cfg)
    if cfg.get("pedaling_planning_mode") != "supported_road":
        raise ValueError("Benchmark requires explicit supported-road planning physics")
    base = PedalingMpcSettings(**json.loads(args.planner_config.read_text()))
    if base.min_demo_seconds != 20:
        raise ValueError("Use the production planner with the unchanged 20-second qualification")
    choices = variants(base, args.horizons, args.execute_steps)
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("Use an empty output directory or --resume")
    if not args.prepare_only and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        raise ValueError("Requires visible CUDA; no CPU benchmark fallback")
    hashes = {
        str(p): digest(p)
        for p in (
            Path(__file__),
            Path("src/bicycle_sim/control/road_mpc_benchmark.py"),
            Path("src/bicycle_sim/cli/collect_supported_road_mpc.py"),
            Path("src/bicycle_sim/control/pedaling_mpc.py"),
            Path("src/bicycle_sim/models/transmission.py"),
            Path("src/bicycle_sim/control/transmission_audit.py"),
            Path("src/bicycle_sim/control/supported_road_collection.py"),
            Path("src/bicycle_sim/rl/rider_model.py"),
        )
    }
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "base_planner": asdict(base),
        "variants": {k: asdict(v) for k, v in choices.items()},
        "strategy": args.strategy,
        "phases_deg": args.phases_deg,
        "confirmation_phases_deg": args.confirmation_phases_deg,
        "seeds": args.seeds,
        "paired_phase_seeds": True,
        "screen_seconds": args.screen_seconds,
        "screen_min_turns": args.screen_min_turns,
        "screen_min_distance_m": args.screen_min_distance_m,
        "confirm_top": args.confirm_top,
        "budget_seconds": args.budget_seconds,
        "screen_case_budget_seconds": args.screen_case_budget_seconds,
        "confirmation_case_budget_seconds": args.confirmation_case_budget_seconds,
        "device": args.device,
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "source_sha256": hashes,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        saved = json.loads((args.output / "run.json").read_text())
        saved.setdefault("strategy", "grid")
        if {k: v for k, v in saved.items() if k != "source_sha256"} != {
            k: v for k, v in metadata.items() if k != "source_sha256"
        }:
            raise ValueError("Resume requires identical experiment parameters and physics")
        manifest = json.loads((args.output / "manifest.json").read_text())
        pending = manifest.pop("in_progress", None)
        if pending is not None:
            # A hard kill skips our finally block. The last per-case progress
            # still charges its recorded runtime against the cumulative budget.
            branch = Path(pending["path"])
            for name in ("results.json", "progress.json"):
                if (branch / name).exists():
                    partial = json.loads((branch / name).read_text())
                    manifest["budget_used_seconds"] += partial.get("wall_seconds", 0.0)
                    break
    else:
        write_json(args.output / "run.json", metadata)
        manifest = {"cases": [], "budget_used_seconds": 0.0, "sessions": []}
    previous = manifest["budget_used_seconds"]
    deadline = started + max(0.0, args.budget_seconds - previous)
    from bicycle_sim.rl.rider_model import build_rider_model

    built = build_rider_model(cfg)
    dt = built[0].opt.timestep * cfg["control_decimation"]
    screen_steps = round(args.screen_seconds / dt)
    if screen_steps < 1 or abs(screen_steps * dt - args.screen_seconds) > 1e-8:
        raise ValueError("screen_seconds must be an integer number of control steps")
    full_steps = round(20 / dt)
    cases, checks = {}, []
    for phase in dict.fromkeys(args.phases_deg + args.confirmation_phases_deg):
        q, ctrl, check = build_start(built, phase)
        cases[phase] = q, ctrl
        checks.append(check)
    write_json(
        args.output / "initialization_checks.json",
        {
            "cases": checks,
            "gpu_validated": False,
            "strategy": args.strategy,
            "trial_order": trial_order(choices) if args.strategy == "sequential" else list(choices),
            "screen_cases": len(choices) * len(args.phases_deg) * len(args.seeds),
            "confirmation_cases_up_to": (
                len(choices) if args.strategy == "sequential" else args.confirm_top
            )
            * len(args.confirmation_phases_deg)
            * len(args.seeds),
            "control_dt_s": dt,
            "production_episode_seconds": 20,
            "variants": {
                k: {
                    "prediction_seconds": v.horizon_steps * dt,
                    "execution_seconds": v.execute_steps * dt,
                }
                for k, v in choices.items()
            },
        },
    )
    if args.prepare_only:
        manifest["budget_used_seconds"] = previous + time.monotonic() - started
        write_json(args.output / "manifest.json", manifest)
        write_comparison(args.output, manifest, choices, base, args, dt)
        print(
            json.dumps({"stage": "prepared_only", "gpu_validated": False, "cases": checks}),
            flush=True,
        )
        return
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    manifest["sessions"].append({"source_sha256": hashes, "budget_used_at_start": previous})
    interrupted, error = False, None

    def persist():
        manifest["budget_used_seconds"] = previous + time.monotonic() - started
        write_json(args.output / "manifest.json", manifest)
        return write_comparison(args.output, manifest, choices, base, args, dt)

    def run_case(stage, key, phase, seed, env, rollout):
        case_id = f"{stage}_{key}_phase{phase}_seed{seed}"
        if any(r["case_id"] == case_id for r in manifest["cases"]):
            return
        if time.monotonic() >= deadline:
            return
        requested_steps = screen_steps if stage == "screen" else full_steps
        record = {
            "case_id": case_id,
            "stage": stage,
            "variant": key,
            "phase_deg": phase,
            "seed": seed,
            "requested_seconds": requested_steps * dt,
            "path": str(args.output / case_id),
        }
        manifest["in_progress"] = record
        persist()
        tick = time.monotonic()
        case_budget = (
            args.screen_case_budget_seconds
            if stage == "screen"
            else args.confirmation_case_budget_seconds
        )
        case_deadline = min(deadline, tick + case_budget)
        branch = args.output / case_id
        if branch.exists():
            # A hard-killed process can leave an orphaned recording. Retain it,
            # charge the recorded cost, and never label an unfinished run valid.
            result_path = branch / "results.json"
            result = (
                json.loads(result_path.read_text())
                if result_path.exists()
                else {
                    "qualified_demonstration": False,
                    "error": "interrupted_before_save",
                    "failed_gates": ["requested_steps_complete", "no_collection_error"],
                }
            )
            progress = branch / "progress.json"
            last_progress = json.loads(progress.read_text()) if progress.exists() else {}
            record["measured_wall_seconds"] = result.get(
                "wall_seconds", last_progress.get("wall_seconds", 0.0)
            )
        else:
            install_start(env, *cases[phase], "gpu")
            planner = PedalingSamplingMpc(
                env, rollout, choices[key], seed=seed, require_repeatability=False
            )
            try:
                result = collect_attempt(
                    branch,
                    env,
                    planner,
                    *cases[phase],
                    {
                        "environment": cfg,
                        "planner": asdict(choices[key]),
                        **record,
                        "benchmark_protocol": PROTOCOL,
                        "controller": "cem_sampling_mpc",
                        "source_sha256": hashes,
                    },
                    deadline=case_deadline,
                    requested_steps=requested_steps,
                    scene_path=args.output / "scene.mjb",
                )
            finally:
                # collect_attempt saves a result even on Ctrl-C.
                result_path = branch / "results.json"
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    record["result"] = result
                    record["measured_wall_seconds"] = time.monotonic() - tick
                    if stage == "screen":
                        record["screen"] = startup_screen(
                            result,
                            minimum_turns=args.screen_min_turns,
                            minimum_distance_m=args.screen_min_distance_m,
                        )
                    write_json(branch / "benchmark_case.json", record)
                    manifest["cases"].append(record)
                    manifest.pop("in_progress", None)
                    persist()
                    print(json.dumps({"event": "benchmark_case_finished", **record}), flush=True)
            return
        record["result"] = result
        if stage == "screen":
            record["screen"] = startup_screen(
                result,
                minimum_turns=args.screen_min_turns,
                minimum_distance_m=args.screen_min_distance_m,
            )
        manifest["cases"].append(record)
        manifest.pop("in_progress", None)
        persist()
        print(json.dumps({"event": "benchmark_case_finished", **record}), flush=True)

    try:
        report = persist()
        if args.strategy == "sequential":
            selected = recommendation(report, choices)
            if selected["available"]:
                manifest["selected_variant"] = selected["variant"]
                return
        if time.monotonic() >= deadline:
            return
        with shared_cuda_stream(args.device), torch.no_grad():
            torch.set_num_threads(1)
            from bicycle_sim.control.transmission_audit import require_gpu_transmission_audit

            require_gpu_transmission_audit(cfg, args.device, args.output)
            env = RiderGpuEnv(cfg, device=args.device)
            rollout = RiderGpuEnv(cfg | {"num_envs": base.candidates}, device=args.device)
            mujoco.mj_saveModel(env.m, str(args.output / "scene.mjb"))
            install_start(env, *next(iter(cases.values())), "gpu")
            # Warm shared GPU kernels outside the pairwise case timings.
            warm = PedalingSamplingMpc(
                env,
                rollout,
                replace(base, horizon_steps=4, execute_steps=1, knots=2, iterations=1),
                seed=args.seeds[0],
                require_repeatability=False,
            )
            warm.check_clone_consistency()
            manifest["shared_setup_seconds"] = time.monotonic() - started
            print(
                json.dumps(
                    {
                        "stage": "benchmark_started",
                        "budget_seconds": args.budget_seconds,
                        "control_dt_s": dt,
                        "shared_setup_seconds": manifest["shared_setup_seconds"],
                        "variant_count": len(choices),
                        "strategy": args.strategy,
                        "trial_order": trial_order(choices)
                        if args.strategy == "sequential"
                        else list(choices),
                        "screen_seconds": args.screen_seconds,
                        "confirmation_seconds": 20,
                        "candidate_count": base.candidates,
                        "iterations": base.iterations,
                        "physical_and_contact_gates_unchanged": True,
                    }
                ),
                flush=True,
            )
            if args.strategy == "sequential":
                manifest["selected_variant"] = sequential_search(
                    choices,
                    lambda stage, key, phase, seed: run_case(stage, key, phase, seed, env, rollout),
                    persist,
                    lambda: time.monotonic() >= deadline,
                    args.phases_deg,
                    args.confirmation_phases_deg,
                    args.seeds,
                )
                return
            for key in choices:
                for phase in args.phases_deg:
                    for seed in args.seeds:
                        run_case("screen", key, phase, seed, env, rollout)
            report = persist()
            if "finalists" not in manifest and time.monotonic() < deadline:
                manifest["finalists"] = select_finalists(report, args.confirm_top)
                persist()
            print(
                json.dumps(
                    {"stage": "screen_finished", "finalists": manifest.get("finalists", [])}
                ),
                flush=True,
            )
            # Test a first full episode for every finalist before spending time on
            # second phases or seeds. All requested confirmations must pass to export.
            for phase in args.confirmation_phases_deg:
                for seed in args.seeds:
                    for key in manifest.get("finalists", []):
                        run_case("confirmation", key, phase, seed, env, rollout)
    except KeyboardInterrupt:
        interrupted = True
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest.update(
            interrupted=interrupted,
            error=error,
            stop_reason="error"
            if error is not None
            else "interrupted"
            if interrupted
            else "qualified_found"
            if manifest.get("selected_variant")
            else "budget_exhausted"
            if time.monotonic() >= deadline
            else "candidates_exhausted"
            if args.strategy == "sequential"
            else "no_screen_passes"
            if not manifest.get("finalists")
            else "cases_complete",
        )
        persist()
        print(
            json.dumps(
                {
                    "stage": "benchmark_finished",
                    "interrupted": interrupted,
                    "error": error,
                    "budget_used_seconds": manifest["budget_used_seconds"],
                    "output": str(args.output),
                    "recommendation": json.loads((args.output / "recommendation.json").read_text()),
                }
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/rl/bicycle_d_supported_road_mpc.json")
    )
    p.add_argument(
        "--planner-config", type=Path, default=Path("configs/planning/d_supported_road_cem.json")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--strategy",
        choices=["sequential", "grid"],
        default="sequential",
        help="Sequential: cheapest setting first, stop after a full qualified confirmation",
    )
    p.add_argument("--horizons", nargs="+", type=int, default=[32, 48, 64])
    p.add_argument("--execute-steps", nargs="+", type=int, default=[4, 8, 12])
    p.add_argument("--phases-deg", nargs="+", type=float, default=[0])
    p.add_argument("--confirmation-phases-deg", nargs="+", type=float, default=[0])
    p.add_argument("--seeds", nargs="+", type=int, default=[2026])
    p.add_argument("--screen-seconds", type=float, default=2.0)
    p.add_argument("--screen-min-turns", type=float, default=0.1)
    p.add_argument("--screen-min-distance-m", type=float, default=0.02)
    p.add_argument(
        "--confirm-top", type=int, default=2, help="Grid strategy only: number of finalists"
    )
    p.add_argument("--budget-seconds", type=float, default=3600.0)
    p.add_argument("--screen-case-budget-seconds", type=float, default=240.0)
    p.add_argument("--confirmation-case-budget-seconds", type=float, default=1200.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, FileExistsError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
