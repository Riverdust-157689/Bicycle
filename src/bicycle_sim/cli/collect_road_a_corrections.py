"""Fresh experiment-A DP rollouts, full-boundary capture, short road MPC recovery."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.cli.collect_supported_road_mpc import save_rows, write_json
from bicycle_sim.cli.evaluate_pedaling_il import frame
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    PedalingSamplingMpc,
    require_planning_forces,
    validate_planning_environment,
)
from bicycle_sim.control.pedaling_snapshot import capture_boundary, restore_boundary, save_snapshot
from bicycle_sim.control.road_corrections import pack, qualify
from bicycle_sim.rl.pedaling_diffusion import (
    DiffusionController,
    load_diffusion,
    preflight_cuda_diffusion,
)
from bicycle_sim.rl.pedaling_mixed import digest, load_mixed_dataset
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

DEFAULT_A = Path("runs/d_road20s_dp_il_ab_v1_seed42/A_uniform")


def safe_anchor(env, monitor):
    geometry = env.contact_geometry.measure(
        env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
    )
    metrics = monitor.metrics()
    return bool(
        not monitor.failed.any()
        and (geometry["foot_position_error_m"] <= 0.03).all()
        and (geometry["hand_region"] >= 1 - 1e-6).all()
        and (metrics["correct_foot_loaded_fraction"] >= 0.8).all()
        and (metrics["hand_opposed_substep_fraction"] >= 1 - 1e-6).all()
    )


def collect_branch(path, env, planner, snapshot, steps, deadline):
    path.mkdir()
    save_snapshot(path / "start_state.npz", snapshot)
    monitor = planner.execution_contacts
    restore = restore_boundary(env, monitor, snapshot, "gpu")
    write_json(path / "restore_check.json", restore)
    planner.warm_actions = planner.warm_parameters = None
    rows, frames, plans, pending = [], [frame(env, monitor)], [], []
    error = None
    try:
        planner.check_clone_consistency()
        for i in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("Correction collection wall-time budget exhausted")
            if not pending:
                action, report = planner.plan(deadline=deadline)
                plans.append({"step": i, **report})
                write_json(path / "plans.json", plans)
                print(
                    json.dumps(
                        {
                            "stage": "correction_planning",
                            "branch": str(path),
                            "step": i,
                            "net_turns": (
                                float(env.q[0, env.crank_q]) - float(frames[0]["qpos"][env.crank_q])
                            )
                            / (2 * np.pi),
                        }
                    ),
                    flush=True,
                )
                if action is None:
                    raise RuntimeError(report.get("reason", "no_feasible_candidate"))
                pending = list(action)
            obs = env.observe()[0].cpu().numpy().copy()
            before = env.leg_target[0].cpu().numpy().copy()
            qbefore, vbefore = env.q[0].cpu().numpy().copy(), env.v[0].cpu().numpy().copy()
            _, _, term, trunc, _ = planner.execute(pending.pop(0)[None])
            sample = frame(env, monitor, terminated=bool(term[0, 0]), truncated=bool(trunc[0, 0]))
            frames.append(sample)
            metrics = {k: v[0].cpu().numpy().copy() for k, v in monitor.metrics().items()}
            rows.append(
                {
                    "step": i,
                    "observations": obs,
                    "next_observations": env.observe()[0].cpu().numpy().copy(),
                    "actions": env.previous[0].cpu().numpy().copy(),
                    "leg_target_before": before,
                    "leg_target_after": env.leg_target[0].cpu().numpy().copy(),
                    "qpos_before": qbefore,
                    "qvel_before": vbefore,
                    "qpos_after": sample["qpos"],
                    "qvel_after": sample["qvel"],
                    "crank_before_rad": float(qbefore[env.crank_q]),
                    "crank_after_rad": float(env.q[0, env.crank_q]),
                    "crank_speed_rad_s": float(sample["crank_speed_rad_s"]),
                    "motor_torque_Nm": float(sample["motor_torque_Nm"]),
                    "hand_region": sample["d_hand_region_score"],
                    "terminated": sample["terminated"],
                    "truncated": sample["truncated"],
                    **metrics,
                }
            )
            if sample["terminated"] or sample["truncated"] or bool(monitor.failed.any()):
                error = "physical_or_contact_failure"
                break
    except (RuntimeError, ValueError, FloatingPointError, TimeoutError) as exc:
        error = str(exc)
    finally:
        # Retired foot work/power statistics are never exported here.
        for f in frames:
            f.pop("foot_to_crank_torque_Nm", None)
        report = qualify(rows, env.dt, steps, error)
        save_rows(path / "transitions.npz", rows)
        save_rows(path / "trajectory.npz", frames)
        write_json(path / "clone_check.json", getattr(planner, "last_clone_check", {}))
        write_json(path / "results.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_A)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument(
        "--original-dataset", type=Path, default=Path("runs/d_road20s_dp_dppo_v1_seed42/dataset")
    )
    p.add_argument(
        "--planner-config",
        type=Path,
        default=Path(
            "output/phase2/d_road_h32_e12_constraint_v1_seed2026_r2/recommended_planner.json"
        ),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sampling-seeds", type=int, nargs="+", default=[100045, 42])
    p.add_argument("--anchors-seconds", type=float, nargs="+", default=[0.4, 0.6, 0.8])
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--max-branches", type=int, default=3)
    p.add_argument("--budget-seconds", type=float, default=1200)
    p.add_argument("--branch-budget-seconds", type=float, default=240)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--early-recovery", action="store_true")
    p.add_argument("--anchor-lookback-seconds", type=float, default=1.0)
    p.add_argument(
        "--auto-anchors",
        action="store_true",
        help="Detect first failure/stall in fresh full rollout; one full-state anchor per stream",
    )
    args = p.parse_args()
    if (
        args.output.exists()
        or Path(args.checkpoint).name != args.checkpoint
        or not np.isfinite(args.seconds)
        or args.seconds < 2
        or args.max_branches < 1
        or not args.anchors_seconds
        or sorted(set(args.anchors_seconds)) != args.anchors_seconds
        or any(not np.isfinite(x) or x <= 0 for x in args.anchors_seconds)
        or not all(
            np.isfinite(x) and x > 0 for x in (args.budget_seconds, args.branch_budget_seconds)
        )
        or not args.sampling_seeds
        or min(args.sampling_seeds) < 0
        or len(set(args.sampling_seeds)) != len(args.sampling_seeds)
        or not np.isfinite(args.anchor_lookback_seconds)
        or args.anchor_lookback_seconds < 0.2
        or args.early_recovery
        and not args.auto_anchors
    ):
        p.error("Use a new output, safe ordered anchors, and positive budgets (recovery >=2s)")
    meta = json.loads((args.run / "run.json").read_text())
    # Fail closed against accidentally applying this recipe to experiment B.
    source_mode = meta["training"].get("window_sampling")
    corrected_A = (
        source_mode in ("correction-balanced", "correction-floor")
        and meta.get("source_teacher", {}).get("policy_source") == "experiment A only"
    )
    if source_mode != "uniform" and not (args.auto_anchors and corrected_A):
        p.error("This collection accepts experiment A uniform-window IL only")
    cfg = meta["environment"] | {"num_envs": 1}
    validate_planning_environment(cfg)
    if cfg.get("transmission", {}).get("model") != "one_way_constraint_freewheel" or cfg.get(
        "d_load"
    ):
        p.error("Expected unchanged revised-transmission full-road A IL")
    from bicycle_sim.rl.pedaling_corrections import physical_config

    original, original_cfg, original_audit = load_mixed_dataset(args.original_dataset)
    if (
        physical_config(cfg) != physical_config(original_cfg)
        or len(original_audit["episodes"]) != 1
    ):
        p.error("A and its original single-teacher dataset must use identical physics")
    with np.load(args.run / "training_labels.npz") as source_labels:
        if any(
            not np.array_equal(source_labels[k][: len(original[k])], original[k])
            for k in ("observations", "actions")
        ):
            p.error("A source labels differ from the original road teacher")
    built = build_rider_model(cfg)
    source_model = mujoco.MjModel.from_xml_path(str(args.run / "scene.xml"))
    if model_fingerprint(source_model) != model_fingerprint(built[0]):
        p.error("Source A model differs from current physics")
    q, ctrl, _ = build_start(built, 0)
    settings = PedalingMpcSettings(**json.loads(args.planner_config.read_text()))
    dt = built[0].opt.timestep * cfg["control_decimation"]
    steps = round(args.seconds / dt)
    anchors = [round(x / dt) for x in args.anchors_seconds]
    if len(set(anchors)) != len(anchors) or any(
        abs(i * dt - t) > 1e-6 for i, t in zip(anchors, args.anchors_seconds)
    ):
        p.error("Anchors must be distinct control boundaries")
    if max(args.anchors_seconds) + args.seconds >= cfg["episode_seconds"]:
        p.error("Recovery must finish before the original episode time limit")
    metadata = {
        "protocol": "road_A_full_state_corrections_v1",
        "environment": cfg,
        "planner": asdict(settings),
        "source_actor": str(args.run.resolve()),
        "checkpoint": str((args.run / args.checkpoint).resolve()),
        "checkpoint_sha256": digest(args.run / args.checkpoint),
        "original_labels_sha256": digest(args.original_dataset / "labels.npz"),
        "policy_update": torch.load(
            args.run / args.checkpoint, map_location="cpu", weights_only=True
        )["update"],
        "model_fingerprint": model_fingerprint(built[0]),
        "sampling_seeds": args.sampling_seeds,
        "anchors_steps": anchors,
        "auto_anchors": args.auto_anchors,
        "early_recovery": args.early_recovery,
        "anchor_lookback_seconds": args.anchor_lookback_seconds,
        "early_contact_duration_s": 0.2,
        "correction_seconds": args.seconds,
        "max_branches": args.max_branches,
        "snapshot_origin": "fresh GPU rollout; not reconstructed from old trajectory qpos/qvel",
        "state_reset_at_takeover": False,
        "original_dataset": str(args.original_dataset.resolve()),
        "correction_sampling_fraction": 0.2,
        "acceleration_sampling": False,
        "backend": "not_run" if args.prepare_only else "gpu",
        "gpu_validated": False,
        "source_sha256": {
            str(p): digest(p)
            for p in (
                Path(__file__),
                Path("src/bicycle_sim/control/road_corrections.py"),
                Path("src/bicycle_sim/control/pedaling_snapshot.py"),
                Path("src/bicycle_sim/control/pedaling_mpc.py"),
            )
        },
    }
    if not args.prepare_only and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        p.error("Requires actual visible CUDA; no CPU rollout fallback")
    # Fail on library/convolution problems before creating output or GPU worlds.
    started = time.monotonic()
    policy = None
    if not args.prepare_only:
        policy = load_diffusion(args.run / args.checkpoint, args.device)
        observations = torch.as_tensor(
            original["observations"][:1], device=args.device, dtype=torch.float32
        )
        history = observations[:, None].repeat(1, policy.settings.observation_horizon, 1)
        actions = torch.as_tensor(
            original["actions"][: policy.settings.prediction_horizon],
            device=args.device,
            dtype=torch.float32,
        )[None]
        metadata["cuda_preflight"] = preflight_cuda_diffusion(policy, history, actions)
        print(json.dumps({"stage": "cuda_preflight", **metadata["cuda_preflight"]}), flush=True)
    args.output.mkdir(parents=True)
    write_json(args.output / "run.json", metadata)
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "stage": "prepared",
                    "source": metadata["source_actor"],
                    "policy_update": metadata["policy_update"],
                    "anchor_seconds": args.anchors_seconds,
                    "max_branches": args.max_branches,
                    "seconds_each": args.seconds,
                    "gpu_validated": False,
                    "plan": str(args.output / "run.json"),
                },
                indent=2,
            )
        )
        return
    from bicycle_sim.control.transmission_audit import require_gpu_transmission_audit
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    deadline = started + args.budget_seconds
    manifest = {"branches": [], "anchors": [], "finished": False, "error": None}
    try:
        with shared_cuda_stream(args.device), torch.no_grad():
            torch.set_num_threads(1)
            require_gpu_transmission_audit(cfg, args.device, args.output)
            env = RiderGpuEnv(cfg, device=args.device)
            rollout = RiderGpuEnv(cfg | {"num_envs": settings.candidates}, device=args.device)
            install_start(env, q, ctrl, "gpu")
            planner = PedalingSamplingMpc(env, rollout, settings, require_repeatability=False)
            monitor = planner.execution_contacts
            mujoco.mj_saveModel(env.m, str(args.output / "scene.mjb"))
            snapshots = []
            for seed in args.sampling_seeds:
                install_start(env, q, ctrl, "gpu")
                monitor.reset()
                actor = DiffusionController(policy, seed=seed)
                frames = [frame(env, monitor)]
                from bicycle_sim.control.il_recovery_loop import (
                    ContactDegradation,
                    anchor_for_event,
                    stalled,
                )

                candidates = {}
                degradation = ContactDegradation(env.dt)
                phases = [float(env.q[0, env.crank_q])]
                last_capture_step = env.max_steps - steps - 1
                horizon = env.max_steps if args.auto_anchors else max(anchors)
                for step in range(1, horizon + 1):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Total collection budget exhausted")
                    observation = env.observe().clone()
                    action = actor.action(observation)
                    monitor.begin_step()
                    _, _, term, trunc, _ = env.step(action, substep_callback=monitor.sample_gpu)
                    require_planning_forces(env)
                    frames.append(
                        frame(
                            env, monitor, terminated=bool(term[0, 0]), truncated=bool(trunc[0, 0])
                        )
                    )
                    phases.append(float(env.q[0, env.crank_q]))
                    failed = bool(term.any() or trunc.any() or monitor.failed.any())
                    if (step in anchors and not args.auto_anchors) or (
                        args.auto_anchors and step % 5 == 0 and step <= last_capture_step
                    ):
                        safe = not bool(term.any() or trunc.any()) and safe_anchor(env, monitor)
                        entry = {"seed": seed, "step": step, "safe": safe}
                        manifest["anchors"].append(entry)
                        write_json(args.output / "manifest.json", manifest)
                        print(json.dumps({"stage": "actor_anchor", **entry}), flush=True)
                        if safe and (args.auto_anchors or len(snapshots) < args.max_branches):
                            snapshot = capture_boundary(env, monitor, "gpu")
                            snapshot["actor_rng_state"] = (
                                actor.generator.get_state().cpu().numpy().copy()
                            )
                            snapshot["previous_observation"] = observation.cpu().numpy().copy()
                            snapshot["actor_history"] = (
                                torch.stack(tuple(actor.history), dim=1).cpu().numpy().copy()
                            )
                            snapshot["actor_pending"] = np.array(
                                [x.cpu().numpy() for x in actor.pending]
                            )
                            anchor_path = args.output / f"anchor_seed{seed}_step{step:04d}.npz"
                            save_snapshot(anchor_path, snapshot)
                            entry["snapshot_file"] = anchor_path.name
                            entry["snapshot_sha256"] = digest(anchor_path)
                            if args.auto_anchors:
                                candidates[step] = snapshot
                                # Bounded ring: only recent pre-event states are useful.
                                candidates = {
                                    k: v
                                    for k, v in candidates.items()
                                    if step - k
                                    <= round((args.anchor_lookback_seconds + 0.2) / env.dt)
                                }
                            else:
                                snapshots.append((seed, step, snapshot))
                    early = args.early_recovery and degradation.update(frames[-1])
                    stall = step >= round(4 / env.dt) and stalled(phases, env.dt)
                    event = failed or early or stall
                    if args.auto_anchors and event:
                        chosen = anchor_for_event(
                            candidates,
                            min(step, last_capture_step + round(0.2 / env.dt)),
                            env.dt,
                            lookback_seconds=args.anchor_lookback_seconds,
                        )
                        if early and not failed and not stall and chosen is None:
                            # Do not stop rollout for a warning with no usable full state.
                            continue
                        manifest.setdefault("events", []).append(
                            {
                                "seed": seed,
                                "step": step,
                                "reason": "termination"
                                if failed
                                else "contact_degradation"
                                if early
                                else "stalled_progress",
                                "anchor_step": chosen,
                            }
                        )
                        if chosen is not None and len(snapshots) < args.max_branches:
                            snapshots.append((seed, chosen, candidates[chosen]))
                        break
                    if failed:
                        break
                for f in frames:
                    f.pop("foot_to_crank_torque_Nm", None)
                save_rows(args.output / f"fresh_actor_seed{seed}.npz", frames)
                if len(snapshots) >= args.max_branches:
                    break
            for index, (seed, step, snapshot) in enumerate(snapshots):
                if time.monotonic() >= deadline:
                    break
                path = args.output / f"correction{index:02d}_seed{seed}_step{step:04d}"
                report = collect_branch(
                    path,
                    env,
                    planner,
                    snapshot,
                    steps,
                    min(deadline, time.monotonic() + args.branch_budget_seconds),
                )
                (path / "scene.mjb").hardlink_to(args.output / "scene.mjb")
                manifest["branches"].append(
                    {
                        "path": path.name,
                        "sampling_seed": seed,
                        "anchor_step": step,
                        "requested_steps": steps,
                        "report": report,
                        "start_state_sha256": digest(path / "start_state.npz"),
                        "transitions_sha256": digest(path / "transitions.npz")
                        if (path / "transitions.npz").exists()
                        else None,
                    }
                )
                write_json(args.output / "manifest.json", manifest)
            manifest["finished"] = True
    except (RuntimeError, ValueError, TimeoutError, KeyboardInterrupt) as exc:
        manifest["error"] = str(exc) or type(exc).__name__
        raise
    finally:
        manifest["wall_seconds"] = time.monotonic() - started
        write_json(args.output / "manifest.json", manifest)
    metadata["gpu_validated"] = any(
        b["report"]["accepted_correction"] for b in manifest["branches"]
    )
    metadata["gpu_validation_scope"] = "short full-state corrections, not complete riding"
    write_json(args.output / "run.json", metadata)
    if metadata["gpu_validated"]:
        packed = pack(args.output, args.original_dataset, args.output / "dataset")
        print(
            json.dumps(
                {
                    "stage": "packed",
                    "transitions": packed["transitions"],
                    "episodes": packed["episode_count"],
                    "dataset": str(args.output / "dataset"),
                }
            ),
            flush=True,
        )
    else:
        print(
            json.dumps({"stage": "no_accepted_corrections", "output": str(args.output)}), flush=True
        )


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.collect_road_a_corrections")
    main()
