"""Collect qualified MPC corrections from complete states visited by the leg BC."""

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from train_road_leg_bc import accepted_source, actor_features, decoded_target, network, sha, write


def leg_only_planner_class():
    from bicycle_sim.control.pedaling_mpc import PedalingSamplingMpc

    class LegOnlyMpc(PedalingSamplingMpc):
        def evaluate(self, candidates, *positional, **keywords):
            candidates[..., :20] = 0
            candidates[..., 32:] = 0
            return super().evaluate(candidates, *positional, **keywords)

    return LegOnlyMpc


def retry(
    output,
    *,
    source_name,
    name,
    proposal_ramp=3.0,
    device="cuda:0",
    seed=2026,
    budget_seconds=900,
    branch_budget_seconds=240,
):
    """Change proposal ramp only, starting from identical recorded integration states."""
    from bicycle_sim.cli.collect_road_a_corrections import collect_branch
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    source, destination = output / source_name, output / name
    source_meta = json.loads((source / "run.json").read_text())
    previous = json.loads((source / "manifest.json").read_text())
    if not previous["finished"] or previous["error"]:
        raise ValueError("Retry source must have finished and saved complete boundaries")
    cfg = source_meta["environment"]
    settings = PedalingMpcSettings(
        **json.loads((output / "planner_h32_e12_legs_only.json").read_text())
    )
    settings = replace(settings, startup_ramp_s=proposal_ramp)
    destination.mkdir(exist_ok=False)
    write(
        destination / "run.json",
        {
            **source_meta,
            "retry_of": str(source),
            "planner_settings": asdict(settings),
            "changed_parameter": "proposal startup_ramp_s only",
            "physics_and_acceptance_gates_changed": False,
        },
    )
    manifest = {"finished": False, "branches": [], "error": None}
    start = time.monotonic()
    deadline = start + budget_seconds
    try:
        with shared_cuda_stream(device), torch.no_grad():
            torch.set_num_threads(1)
            env = RiderGpuEnv(cfg, device=device)
            rollout = RiderGpuEnv(cfg | {"num_envs": settings.candidates}, device=device)
            planner = leg_only_planner_class()(
                env, rollout, settings, seed=seed, require_repeatability=False
            )
            for index, item in enumerate(previous["branches"]):
                path = source / item["path"] / "start_state.npz"
                if sha(path) != item["start_state_sha256"]:
                    raise ValueError("Recorded retry state checksum changed")
                with np.load(path, allow_pickle=False) as data:
                    snapshot = {k: data[k] for k in data.files}
                planner.generator.manual_seed(seed + index)
                target = destination / f"correction{index:02d}_step{item['source_step']:04d}"
                result = collect_branch(
                    target,
                    env,
                    planner,
                    snapshot,
                    100,
                    min(deadline, time.monotonic() + branch_budget_seconds),
                )
                manifest["branches"].append(
                    {
                        "path": target.name,
                        "source_step": item["source_step"],
                        "requested_steps": 100,
                        "result": result,
                        "same_state_as": str(path),
                        "start_state_sha256": sha(target / "start_state.npz"),
                        "transitions_sha256": sha(target / "transitions.npz")
                        if (target / "transitions.npz").exists()
                        else None,
                    }
                )
                write(destination / "manifest.json", manifest)
                print(
                    json.dumps({"event": "retry_finished", "path": str(target), **result}),
                    flush=True,
                )
    except BaseException as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest.update(finished=manifest["error"] is None, wall_seconds=time.monotonic() - start)
        write(destination / "manifest.json", manifest)


def correction_arrays(folder, environment):
    """Admit only complete, independently requalified MPC labels with verified clones."""
    from bicycle_sim.control.pedaling_mpc import accepted_clone_check
    from bicycle_sim.control.road_corrections import qualify
    from bicycle_sim.rl.pedaling_corrections import validate_absolute_branch

    folder = Path(folder)
    metadata = json.loads((folder / "run.json").read_text())
    if metadata["environment"] != environment:
        raise ValueError("Correction and demonstration configurations differ")
    manifest = json.loads((folder / "manifest.json").read_text())
    if not manifest["finished"] or manifest.get("error"):
        raise ValueError("Incomplete correction collection cannot supply labels")
    accepted = []
    for item in manifest["branches"]:
        path = folder / item["path"]
        result = json.loads((path / "results.json").read_text())
        if not result["accepted_correction"]:
            continue
        if sha(path / "transitions.npz") != item["transitions_sha256"]:
            raise ValueError("Correction label checksum changed")
        if sha(path / "start_state.npz") != item["start_state_sha256"]:
            raise ValueError("Correction initial state checksum changed")
        if not accepted_clone_check(json.loads((path / "clone_check.json").read_text())):
            raise ValueError("Correction lacks a verified full-state clone")
        restored = json.loads((path / "restore_check.json").read_text())
        if restored["integration_state_max_error"] != 0 or restored["observation_max_error"] > 2e-5:
            raise ValueError("Correction snapshot restore was not exact")
        with np.load(path / "transitions.npz", allow_pickle=False) as source:
            data = {k: source[k] for k in source.files}
        rows = [{k: v[i] for k, v in data.items()} for i in range(len(data["actions"]))]
        if not qualify(rows, 0.02, item["requested_steps"])["accepted_correction"]:
            raise ValueError("Correction failed requalification")
        validate_absolute_branch(
            data,
            np.asarray(metadata["leg_limits_rad"]),
            dt=0.02,
            rate=environment["direct_leg_target_rate_rad_s"],
        )
        if np.abs(data["actions"][:, np.r_[0:20, 32:35]]).max() > 1e-8:
            raise ValueError("Upper targets changed in a leg-only correction")
        accepted.append(
            (
                data,
                {
                    "path": str(path),
                    "rows": len(rows),
                    "source_actor": metadata["actor_checkpoint_sha256"],
                    "sha256": item["transitions_sha256"],
                },
            )
        )
    if not accepted:
        raise ValueError("No qualified MPC corrections; unchanged-data retraining is disabled")
    return accepted


def collect(
    output,
    *,
    fit_name,
    name,
    device="cuda:0",
    seed=2026,
    budget_seconds=900,
    branch_budget_seconds=240,
    max_branches=3,
    actor_adapter=None,
    proposal_ramp=None,
    anchor_steps=None,
):
    from bicycle_sim.cli.collect_road_a_corrections import collect_branch, safe_anchor
    from bicycle_sim.cli.collect_supported_road_mpc import save_rows
    from bicycle_sim.cli.evaluate_pedaling_il import frame
    from bicycle_sim.control.pedaling_dataset import build_start, install_start
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.control.pedaling_snapshot import capture_boundary, save_snapshot

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    if not json.loads((output / "physics.json").read_text())["passed"]:
        raise ValueError("Physics must pass before correction collection")
    destination = output / name
    destination.mkdir(exist_ok=False)
    directory = output / fit_name
    if actor_adapter is None:
        meta = json.loads((directory / "preprocessing.json").read_text())
        fitted = json.loads((directory / "results.json").read_text())
        cfg = fitted["environment"]
        policy = network(meta["architecture"][0]).to(device).eval()
        policy.load_state_dict(
            torch.load(directory / "model.pt", map_location=device, weights_only=True)
        )
        mean, scale, ym, ys = [
            torch.tensor(meta[k], device=device)
            for k in ("input_mean", "input_scale", "output_mean_rad", "output_scale_rad")
        ]

        def get_target(env):
            return decoded_target(env, policy, meta, mean, scale, ym, ys)

        def get_features(env):
            return actor_features(env, meta)

    else:
        meta = actor_adapter.metadata
        cfg = actor_adapter.environment
        get_target = actor_adapter.target
        get_features = actor_adapter.features
    original_cfg = json.loads((accepted_source(output) / "run.json").read_text())["environment"]
    if cfg != original_cfg:
        raise ValueError("Actor and reference configurations differ")
    built = build_rider_model(cfg)
    if model_fingerprint(built[0]) != meta["physical_model_fingerprint"]:
        raise ValueError("Actor physics differs from current model")
    settings = PedalingMpcSettings(
        **json.loads((output / "planner_h32_e12_legs_only.json").read_text())
    )
    if proposal_ramp is not None:
        settings = replace(settings, startup_ramp_s=proposal_ramp)
    metadata = {
        "environment": cfg,
        "actor_checkpoint": str(directory / "model.pt"),
        "actor_checkpoint_sha256": sha(directory / "model.pt"),
        "actor_preprocessing_sha256": sha(directory / "preprocessing.json"),
        "actor_input_dimensions": meta["architecture"][0],
        "actor_target_representation": meta.get("target_representation", "absolute"),
        "anchor_selection": "explicit_safe_steps"
        if anchor_steps
        else "latest_safe_before_failure_or_20s_probe_limit",
        "requested_anchor_steps": list(anchor_steps) if anchor_steps else None,
        "leg_limits_rad": meta["leg_limits_rad"],
        "backend": "gpu",
        "control_dt_s": 0.02,
        "correction_seconds": 2.0,
        "upper_targets": "held initial; non-leg proposals masked",
        "snapshot_origin": "fresh BC-controlled GPU trajectory; complete integration state",
        "seed": seed,
        "temporary_roll_support": True,
        "crank_assistance": 0,
        "actor_data_are_supervised_labels": False,
        "proposal_startup_ramp_s": settings.startup_ramp_s,
    }
    write(destination / "run.json", metadata)
    manifest = {"finished": False, "branches": [], "anchors": [], "error": None}
    started = time.monotonic()
    deadline = started + budget_seconds
    snapshots, frames = [], []
    try:
        with shared_cuda_stream(device), torch.no_grad():
            torch.set_num_threads(1)
            torch.manual_seed(seed)
            env = RiderGpuEnv(cfg, device=device)
            rollout = RiderGpuEnv(cfg | {"num_envs": settings.candidates}, device=device)
            planner = leg_only_planner_class()(
                env, rollout, settings, seed=seed, require_repeatability=False
            )
            monitor = planner.execution_contacts
            q, ctrl, _ = build_start(built, 0)
            install_start(env, q, ctrl, "gpu")
            monitor.reset()
            frames.append(frame(env, monitor))
            for step in range(round(20 / env.dt)):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Budget exhausted during fresh actor rollout")
                target = get_target(env)
                action = torch.zeros((1, 35), device=device)
                action[:, LEG] = normalized_joint_targets(target, env.leg_limits)
                before_target = env.leg_target.clone()
                bounded = target.clamp(env.leg_limits[:, 0], env.leg_limits[:, 1])
                limit = cfg["direct_leg_target_rate_rad_s"] * env.dt
                expected = before_target + (bounded - before_target).clamp(-limit, limit)
                # BC outputs absolute targets. MPC.execute accepts rate proposals;
                # actor rollout must use the same direct decoder as standalone evaluation.
                monitor.begin_step()
                _, _, term, trunc, _ = env.step(action, substep_callback=monitor.sample_gpu)
                if (env.leg_target - expected).abs().max() > 1e-5:
                    raise RuntimeError("Actor rollout target decoding differs from evaluation")
                sample = frame(
                    env, monitor, terminated=bool(term[0, 0]), truncated=bool(trunc[0, 0])
                )
                sample.pop("foot_to_crank_torque_Nm", None)
                # Keep a uniform frame schema, including the initial frame.
                frames[0].pop("foot_to_crank_torque_Nm", None)
                frames.append(sample)
                if term.any() or trunc.any() or monitor.failed.any():
                    manifest["actor_stop"] = {
                        "seconds": (step + 1) * env.dt,
                        "reason": "physical_or_contact_failure",
                    }
                    break
                if (step + 1) % 5 == 0 and safe_anchor(env, monitor):
                    snapshot = capture_boundary(env, monitor, "gpu")
                    snapshot["actor_input"] = get_features(env).cpu().numpy().copy()
                    snapshot["actor_checkpoint_sha256"] = np.array(
                        metadata["actor_checkpoint_sha256"]
                    )
                    path = destination / f"actor_boundary_step{step + 1:04d}.npz"
                    save_snapshot(path, snapshot)
                    snapshots.append((step + 1, snapshot))
                    manifest["anchors"].append(
                        {
                            "step": step + 1,
                            "seconds": (step + 1) * env.dt,
                            "file": path.name,
                            "sha256": sha(path),
                        }
                    )
            manifest["actor_probe_seconds"] = (len(frames) - 1) * env.dt
            manifest["actor_probe_completed_without_contact_failure"] = "actor_stop" not in manifest
            save_rows(destination / "actor_trajectory.npz", frames)
            write(destination / "manifest.json", manifest)
            selected = snapshots[-max_branches:]
            if anchor_steps:
                selected = [(step, snap) for step, snap in snapshots if step in anchor_steps]
                manifest["unavailable_anchor_steps"] = sorted(
                    set(anchor_steps) - {step for step, _ in selected}
                )
                selected = selected[:max_branches]
            for index, (step, snapshot) in enumerate(selected):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Correction collection budget exhausted")
                path = destination / f"correction{index:02d}_step{step:04d}"
                planner.generator.manual_seed(seed + index)
                print(
                    json.dumps(
                        {"event": "MPC_takeover", "boundary_step": step, "time_s": step * env.dt}
                    ),
                    flush=True,
                )
                result = collect_branch(
                    path,
                    env,
                    planner,
                    snapshot,
                    100,
                    min(deadline, time.monotonic() + branch_budget_seconds),
                )
                manifest["branches"].append(
                    {
                        "path": path.name,
                        "source_step": step,
                        "requested_steps": 100,
                        "result": result,
                        "start_state_sha256": sha(path / "start_state.npz"),
                        "transitions_sha256": sha(path / "transitions.npz")
                        if (path / "transitions.npz").exists()
                        else None,
                    }
                )
                write(destination / "manifest.json", manifest)
                print(
                    json.dumps({"event": "correction_finished", "path": str(path), **result}),
                    flush=True,
                )
    except BaseException as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest.update(finished=manifest["error"] is None, wall_seconds=time.monotonic() - started)
        write(destination / "manifest.json", manifest)
    count = sum(b["result"]["accepted_correction"] for b in manifest["branches"])
    print(
        json.dumps(
            {
                "event": "correction_collection_finished",
                "accepted": count,
                "wall_seconds": manifest["wall_seconds"],
            }
        ),
        flush=True,
    )
