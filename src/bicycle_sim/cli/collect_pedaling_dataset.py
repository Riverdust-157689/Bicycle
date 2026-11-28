"""Collect an entirely new multi-start / local-recovery MPC dataset for D."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.cli.collect_pedaling_corrections import save_rows, write_json
from bicycle_sim.cli.evaluate_pedaling_il import frame
from bicycle_sim.control.pedaling_dataset import (
    build_start,
    export_fresh,
    install_start,
    qualify_fresh,
    validate_suite,
)
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    PedalingSamplingMpc,
    hold_actions,
    planning_execution_action,
    require_unassisted,
    validate_planning_environment,
)
from bicycle_sim.control.pedaling_snapshot import capture_boundary, restore_boundary, save_snapshot
from bicycle_sim.rl.rider_gpu_env import phase_reference
from bicycle_sim.rl.rider_model import build_rider_model


def run_segment(
    path,
    env,
    planner,
    backend,
    budget,
    min_turns,
    metadata,
    max_turns=None,
    *,
    qualifier=qualify_fresh,
    save_anchor=True,
):
    path.mkdir(parents=True)
    monitor = planner.execution_contacts
    planner.warm_actions = planner.warm_parameters = None
    write_json(
        path / "run.json",
        metadata
        | {
            "controller": "cem_sampling_mpc",
            "whole_body_control": True,
            "backend": "mjlab/MuJoCo-Warp" if backend == "gpu" else "native_cpu_il_rollout",
        },
    )
    mujoco.mj_saveLastXML(str(path / "scene.xml"), env.m)
    save_snapshot(path / "start_state.npz", capture_boundary(env, monitor, backend))
    frames, rows, plans = [], [], []
    frames.append(frame(env, monitor))
    pending = []
    error = None
    error_stage = None
    stage = "clone_check"
    anchor = None
    started = time.monotonic()
    planning_seconds = 0.0
    clone_seconds = 0.0
    execution_seconds = 0.0
    latest_report = {}

    def progress(stage):
        value = {
            "branch": str(path),
            "stage": stage,
            "executed_steps": len(rows),
            "simulated_seconds": len(rows) * env.dt,
            "replans": len(plans),
            "wall_seconds": time.monotonic() - started,
            "planning_seconds": planning_seconds,
            "clone_seconds": clone_seconds,
            "execution_seconds": execution_seconds,
            "net_crank_turns": latest_report.get("net_crank_turns"),
            "remaining_gates": latest_report.get("failed_gates", []),
            "error": latest_report.get("error"),
            "error_stage": error_stage,
        }
        if qualifier is qualify_fresh:
            value.update(
                post_recovery_net_turns=latest_report.get("post_recovery_net_turns", 0.0),
                max_post_recovery_turns=max_turns,
            )
        else:
            value["target_net_turns"] = min_turns
        temporary = path / "progress.tmp"
        write_json(temporary, value)
        temporary.replace(path / "progress.json")
        print(json.dumps(value), flush=True)

    try:
        progress("clone_check")
        clone_started = time.monotonic()
        try:
            if backend == "gpu":
                planner.check_clone_consistency()
            else:
                planner.clone.capture()
                planner.clone.restore()
                state = np.empty_like(planner.clone.state)
                for data in planner.rollout.data:
                    mujoco.mj_getState(env.m, data, state, planner.clone.sig)
                    np.testing.assert_array_equal(state, planner.clone.state)
                planner.last_clone_check = {
                    "passed": True,
                    "scope": "native state copy only",
                    "gpu_validated": False,
                }
        finally:
            clone_seconds = time.monotonic() - clone_started
        for step in range(budget):
            if int(env.length[0]) >= env.max_steps - 1:
                break
            if not pending:
                stage = "planning"
                progress("planning")
                plan_started = time.monotonic()
                actions, report = planner.plan()
                plan_seconds = time.monotonic() - plan_started
                planning_seconds += plan_seconds
                plans.append({"step": step, "planning_wall_seconds": plan_seconds, **report})
                write_json(path / "plans.json", plans)
                if actions is None:
                    error = "all_candidates_failed"
                    break
                pending = list(actions)
            obs = env.observe()[0].cpu().numpy().copy()
            before = env.leg_target[0].cpu().numpy().copy()
            phase = float(env.q[0, env.crank_q])
            execution_started = time.monotonic()
            stage = "execution"
            _, _, terminated, truncated, _ = planner.execute(pending.pop(0)[None])
            require_unassisted(env)
            execution_seconds += time.monotonic() - execution_started
            sample = frame(
                env, monitor, terminated=bool(terminated[0, 0]), truncated=bool(truncated[0, 0])
            )
            frames.append(sample)
            metrics = {k: v[0].cpu().numpy().copy() for k, v in monitor.metrics().items()}
            row = {
                "step": step,
                "episode_id": 0,
                "observations": obs,
                "next_observations": env.observe()[0].cpu().numpy().copy(),
                "actions": env.previous[0].cpu().numpy().copy(),
                "leg_target_before": before,
                "leg_target_after": env.leg_target[0].cpu().numpy().copy(),
                "crank_before_rad": phase,
                "crank_after_rad": float(env.q[0, env.crank_q]),
                "crank_speed_rad_s": float(sample["crank_speed_rad_s"]),
                "motor_torque_Nm": float(sample["motor_torque_Nm"]),
                "hand_region": sample["d_hand_region_score"],
                "terminated": sample["terminated"],
                "truncated": sample["truncated"],
                **metrics,
            }
            rows.append(row)
            if row["terminated"] or row["truncated"] or bool(monitor.failed[0]):
                break
            advance = (row["crank_after_rad"] - rows[0]["crank_before_rad"]) / (2 * np.pi)
            if save_anchor and anchor is None and advance >= 0.75 and row["crank_speed_rad_s"] >= 1:
                anchor = capture_boundary(env, monitor, backend)
                save_snapshot(path / "anchor_state.npz", anchor)
            report = qualifier(rows, planner.settings, env.dt, backend, min_turns=min_turns)
            latest_report = report
            # Pure startup trials stop at their geometric target even if a
            # contact or safety gate failed.
            if report.get("target_reached", False):
                break
            # Native diagnostics cannot qualify as data, but have the same stopping rule.
            if not [g for g in report["failed_gates"] if g != "gpu_physics"]:
                break
            if max_turns is not None and report["post_recovery_net_turns"] >= max_turns:
                error = "quality_gates_not_met_within_turn_budget"
                break
            # After 2.2 s no new 0.2 s forward interval can start before the
            # immutable 2 s recovery deadline. Further rolling cannot qualify.
            if (
                len(rows) * env.dt > 2.2 + env.dt
                and "recovery_time_bound" in report["failed_gates"]
            ):
                error = "recovery_deadline_unreachable"
                break
    except (RuntimeError, FloatingPointError) as exc:
        error = str(exc)
        error_stage = stage
    finally:
        write_json(path / "clone_check.json", getattr(planner, "last_clone_check", {}))
        if getattr(planner, "last_clone_trace", None):
            np.savez_compressed(path / "clone_substeps.npz", **planner.last_clone_trace)
        save_rows(path / "trajectory.npz", frames)
        save_rows(path / "transitions.npz", rows)
        save_snapshot(path / "stopped_state.npz", capture_boundary(env, monitor, backend))
        result = qualifier(
            rows, planner.settings, env.dt, backend, min_turns=min_turns, error=error
        )
        result["executed_steps"] = len(rows)
        result["error_stage"] = error_stage
        result["timing"] = {
            "wall_seconds": time.monotonic() - started,
            "planning_seconds": planning_seconds,
            "clone_seconds": clone_seconds,
            "execution_seconds": execution_seconds,
            "replans": len(plans),
        }
        if qualifier is qualify_fresh:
            result["max_post_recovery_turns"] = max_turns
        latest_report = result
        progress("finished")
        write_json(path / "results.json", result)
    return result, anchor


def prepare_recovery(path, env, planner, snapshot, category, backend, seconds, direction=1):
    """Physical leg-only preparation; these control actions are never expert labels."""
    path.mkdir()
    monitor = planner.execution_contacts
    write_json(
        path / "run.json",
        json.loads((path.parent / "startup" / "run.json").read_text())
        | {"controller": "leg_only_preparation", "is_expert_demonstration": False},
    )
    mujoco.mj_saveLastXML(str(path / "scene.xml"), env.m)
    restore_boundary(env, monitor, snapshot, backend)
    save_snapshot(path / "before_state.npz", capture_boundary(env, monitor, backend))
    rows = []
    frames = [frame(env, monitor)]
    initial_target = env.leg_target.clone()
    target_reached = False
    error = None
    for step in range(round(seconds / env.dt)):
        search = hold_actions(env)[None].clone()
        if category == "neighborhood":
            search[:, 24] = direction * 0.15
            search[:, 30] = -direction * 0.15
        elif category == "reverse":
            phases = env.q[:, env.crank_q] - 0.10 - 0.6 * step * env.dt
            desired = phase_reference(phases, env.maps["leg_table"])
            search[:, 20:32] = (
                (desired - env.leg_target) / (env.cfg["leg_target_rate_rad_s"] * env.dt)
            ).clamp(-1, 1)
        # low_speed holds the live targets: feet resist the rotating crank.
        action = planning_execution_action(env, search)
        monitor.begin_step()
        try:
            _, _, terminated, truncated, _ = env.step(action, substep_callback=monitor.sample_gpu)
            require_unassisted(env)
        except (RuntimeError, FloatingPointError) as exc:
            error = str(exc)
            break
        sample = frame(
            env, monitor, terminated=bool(terminated[0, 0]), truncated=bool(truncated[0, 0])
        )
        frames.append(sample)
        rows.append(
            {
                "actions": env.previous[0].cpu().numpy().copy(),
                "crank_speed_rad_s": float(sample["crank_speed_rad_s"]),
            }
        )
        if sample["terminated"] or sample["truncated"] or bool(monitor.failed[0]):
            error = "preparation_contact_or_physical_failure"
            break
        speed = float(sample["crank_speed_rad_s"])
        if category == "neighborhood":
            target_reached = bool((env.leg_target - initial_target).abs().max() >= 0.025)
        elif category == "low_speed":
            target_reached = abs(speed) <= 0.25
        else:
            target_reached = speed <= -0.2
        if target_reached:
            break
    safe = target_reached and error is None
    save_rows(path / "trajectory.npz", frames)
    save_rows(path / "preparation_actions.npz", rows)
    after = capture_boundary(env, monitor, backend)
    save_snapshot(path / "after_state.npz", after)
    report = {
        "category": category,
        "direction": direction,
        "target_reached": target_reached,
        "safe": safe,
        "error": error,
        "is_expert_demonstration": False,
        "external_wrench_used": False,
        "velocities_edited": False,
        "final_crank_speed_rad_s": float(env.v[0, env.spins[0]]),
    }
    write_json(path / "results.json", report)
    return safe, after


def collect(args, cfg, suite, settings):
    built = build_rider_model(cfg)
    cases = []
    for phase in suite["phases_deg"]:
        for variant, pitch in enumerate(suite["pitch_offsets_rad"]):
            if args.limit_starts is not None and len(cases) >= args.limit_starts:
                break
            family = f"start{len(cases):03d}_phase{phase:06.1f}_variant{variant}"
            split = "validation" if variant == len(suite["pitch_offsets_rad"]) - 1 else "train"
            try:
                q, ctrl, report = build_start(built, phase, pitch)
                cases.append(
                    {
                        "family": family,
                        "split": split,
                        "q": q,
                        "ctrl": ctrl,
                        "initialization": report,
                    }
                )
            except (RuntimeError, ValueError) as exc:
                cases.append({"family": family, "split": split, "error": str(exc)})
    public = [{k: v for k, v in c.items() if k not in ("q", "ctrl")} for c in cases]
    write_json(
        args.output / "initialization_checks.json", {"cases": public, "gpu_validated": False}
    )
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "initialization_cases": len(cases),
                    "rejected": sum("error" in c for c in cases),
                    "gpu_validated": False,
                },
                indent=2,
            )
        )
        return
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
        env, rollout, settings, seed=args.seed, clone_factory=clone_factory
    )
    planner.execution_contacts.include_force_vectors = True
    canonical = capture_boundary(env, planner.execution_contacts, args.backend)
    metadata = {
        "format_version": 1,
        "environment": cfg,
        "planner": asdict(settings),
        "fresh_dataset": True,
        "old_demonstrations_used": False,
        "max_post_recovery_turns": args.max_post_recovery_turns,
        "backend": "mjlab/MuJoCo-Warp" if args.backend == "gpu" else "native_cpu_il_rollout",
        "suite": suite,
        "seed": args.seed,
        "num_actions": 35,
        "num_observations": 207,
    }
    write_json(args.output / "run.json", metadata)
    manifest = {
        "format_version": 1,
        "fresh_dataset": True,
        "old_demonstrations_used": False,
        "branches": [],
        "planner": asdict(settings),
        "dt": env.dt,
        "min_turns": suite["min_post_recovery_turns"],
        "leg_limits_rad": env.leg_limits.cpu().numpy().tolist(),
        "finished": False,
        "category_weights": suite["category_weights"],
        "requested_categories": ["startup"] + suite["recovery_categories"],
        "requested_branch_ids": [
            f"{c['family']}/{name}"
            for c in cases
            for name in ["startup"]
            + [
                name
                for cat in suite["recovery_categories"]
                for name in (
                    ["neighborhood_plus", "neighborhood_minus"] if cat == "neighborhood" else [cat]
                )
            ]
        ],
    }
    write_json(args.output / "manifest.json", manifest)

    def record(case, category, path, report):
        relative = str(path.relative_to(args.output))
        manifest["branches"].append(
            {
                "id": f"{case['family']}/{path.name}",
                "family": case["family"],
                "split": case["split"],
                "category": category,
                "path": relative,
                "report": report,
                "sha256": hashlib.sha256((path / "transitions.npz").read_bytes()).hexdigest()
                if (path / "transitions.npz").exists()
                else None,
                "start_state_sha256": hashlib.sha256(
                    (path / "start_state.npz").read_bytes()
                ).hexdigest(),
            }
        )
        write_json(args.output / "manifest.json", manifest)
        print(json.dumps({"family": case["family"], "category": category, **report}), flush=True)

    for case in cases:
        if "error" in case:
            continue
        root = args.output / case["family"]
        root.mkdir()
        restore_boundary(env, planner.execution_contacts, canonical, args.backend)
        planner.execution_contacts.reset()
        try:
            install_start(env, case["q"], case["ctrl"], args.backend)
        except (RuntimeError, ValueError) as exc:
            write_json(root / "initialization_failure.json", {"error": str(exc)})
            continue
        path = root / "startup"
        report, anchor = run_segment(
            path,
            env,
            planner,
            args.backend,
            args.max_steps,
            suite["min_post_recovery_turns"],
            metadata,
            max_turns=args.max_post_recovery_turns,
        )
        record(case, "startup", path, report)
        if not report["qualified_demonstration"] or anchor is None:
            continue
        variants = [
            (cat, sign)
            for cat in suite["recovery_categories"]
            for sign in ([1, -1] if cat == "neighborhood" else [1])
        ]
        for category, direction in variants:
            name = (
                f"neighborhood_{'plus' if direction > 0 else 'minus'}"
                if category == "neighborhood"
                else category
            )
            safe, snapshot = prepare_recovery(
                root / f"{name}_preparation",
                env,
                planner,
                anchor,
                category,
                args.backend,
                suite["preparation_seconds"],
                direction,
            )
            if not safe:
                continue
            restore_boundary(env, planner.execution_contacts, snapshot, args.backend)
            path = root / name
            report, _ = run_segment(
                path,
                env,
                planner,
                args.backend,
                args.max_steps,
                suite["min_post_recovery_turns"],
                metadata,
                max_turns=args.max_post_recovery_turns,
            )
            record(case, category, path, report)
    manifest["finished"] = True
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(export_fresh(args.output), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json"),
    )
    parser.add_argument(
        "--suite", type=Path, default=Path("configs/planning/d_pedaling_fresh_dataset.json")
    )
    parser.add_argument(
        "--planner", type=Path, default=Path("configs/planning/d_pedaling_cem.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["gpu", "native"], default="gpu")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit-starts", type=int)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument(
        "--max-post-recovery-turns",
        type=float,
        help="Optional compute budget; reject rather than extend low-quality segments",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {"num_envs": 1}
    suite = json.loads(args.suite.read_text())
    if (
        args.max_steps < 1
        or (args.limit_starts is not None and args.limit_starts < 1)
        or suite["min_post_recovery_turns"] < 1.5
        or len(suite["pitch_offsets_rad"]) < 2
        or suite["preparation_seconds"] <= 0
        or set(suite["recovery_categories"]) - {"neighborhood", "low_speed", "reverse"}
    ):
        parser.error("Invalid suite/budget; require >=1.5 net turns and train/validation variants")
    try:
        validate_suite(suite)
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.max_post_recovery_turns is not None and (
        not np.isfinite(args.max_post_recovery_turns)
        or args.max_post_recovery_turns < suite["min_post_recovery_turns"]
    ):
        parser.error("Maximum turns must be finite and no smaller than the required minimum")
    settings = PedalingMpcSettings(**json.loads(args.planner.read_text()))
    if args.smoke:
        settings = replace(
            settings, candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=2
        )
        args.max_steps = 4
        args.limit_starts = args.limit_starts or 2
    validate_planning_environment(cfg)
    if args.output.exists():
        parser.error("Use a new output directory")
    if (
        not args.prepare_only
        and args.backend == "gpu"
        and (not torch.cuda.is_available() or not args.device.startswith("cuda"))
    ):
        parser.error(
            "CUDA is required; use --prepare-only or explicit --backend native for diagnostics"
        )
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    context = nullcontext()
    if not args.prepare_only and args.backend == "gpu":
        from bicycle_sim.rl.cuda_context import shared_cuda_stream

        context = shared_cuda_stream(args.device)
    with context:
        collect(args, cfg, suite, settings)


if __name__ == "__main__":
    main()
