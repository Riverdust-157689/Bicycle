"""Pack one verified zero-aid joint-MPC episode for full-body DP pretraining."""

import json
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.control.balance_mpc import validate_environment
from bicycle_sim.control.lookup_balance import rolling_start_velocity
from bicycle_sim.control.pedaling_mpc import accepted_clone_check
from bicycle_sim.control.unassisted_joint_mpc import PROTOCOL as JOINT_PROTOCOL
from bicycle_sim.control.unassisted_joint_mpc import qualify_joint_expert
from bicycle_sim.rl.pedaling_corrections import validate_absolute_branch
from bicycle_sim.rl.pedaling_mixed import PROTOCOL, archive, digest, read
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint


def prepare(source, output, *, requested_seconds=40.0):
    source, output = Path(source).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    meta, result = read(source / "run.json"), read(source / "results.json")
    cfg = meta["environment"]
    validate_environment(cfg)
    if (
        meta.get("protocol") != JOINT_PROTOCOL
        or meta.get("backend") != "mjlab/MuJoCo-Warp"
        or meta.get("smoke_only")
        or not result.get("qualified_demonstration")
        or not result.get("data_usable_for_il")
        or result.get("error") is not None
        or abs(result["duration_s"] - requested_seconds) > 1e-6
        or abs(cfg["episode_seconds"] - requested_seconds) > 1e-6
        or cfg.get("leg_control_mode") != "direct_position"
        or not accepted_clone_check(read(source / "clone_check.json"))
    ):
        raise ValueError("Requires a complete qualified GPU zero-aid joint-MPC demonstration")
    model, _, _, maps = build_rider_model(cfg)
    saved = mujoco.MjModel.from_binary_path(str(source / "scene.mjb"))
    if model.neq or model_fingerprint(model) != model_fingerprint(saved):
        raise ValueError("Joint-MPC source physics differs or contains ideal constraints")
    raw = archive(source / "demonstrations.npz")
    dt = model.opt.timestep * cfg["control_decimation"]
    n = len(raw["actions"])
    if n != round(requested_seconds / dt):
        raise ValueError("Incomplete demonstration; partial data must not start IL")
    report = qualify_joint_expert(
        [{k: v[i] for k, v in raw.items()} for i in range(n)],
        cfg,
        dt,
        n,
        gpu=True,
        clone_verified=True,
        error=None,
    )
    if not report["qualified_demonstration"] or not raw["qualified_demonstration"].all():
        raise ValueError(f"Demonstration failed requalification: {report['failed_gates']}")
    for key, size in (("qpos", model.nq), ("qvel", model.nv)):
        before, after = raw[key + "_before"], raw[key + "_after"]
        if (
            before.shape != (n, size)
            or after.shape != (n, size)
            or not np.isfinite(before).all()
            or not np.isfinite(after).all()
            or not np.allclose(before[1:], after[:-1], atol=1e-6, rtol=0)
        ):
            raise ValueError("Discontinuous or invalid physical state history")
    speed = meta["initial_speed_mps"]
    expected_velocity, _ = rolling_start_velocity(model, raw["qpos_before"][0], speed)
    if not np.allclose(raw["qvel_before"][0], expected_velocity, atol=1e-5, rtol=0):
        raise ValueError("Recorded cold-start velocity differs from moving-start protocol")
    check = {k: v.copy() for k, v in raw.items()}
    # The calibrated 6cm pose error is soft here. Only actual hard failures reject labels.
    check["contact_constraint_failure"] = raw["hard_contact_failure"].copy()
    if not check["truncated"][-1] or check["truncated"][:-1].any():
        raise ValueError("Expected one final successful time-limit boundary")
    check["truncated"][-1] = False
    limits = model.actuator_ctrlrange[maps["leg_act"]]
    validate_absolute_branch(check, limits, dt=dt, rate=cfg["direct_leg_target_rate_rad_s"])
    labels = {
        "observations": raw["observations"],
        "actions": raw["actions"],
        "episode_id": np.zeros(n, dtype=np.int64),
        "source_step": np.arange(n),
        "sampling_weight": np.full(n, 1 / n, dtype=np.float64),
    }
    initial = {
        "task_variant": "moving_start",
        "initial_forward_speed_mps": speed,
        "initial_crank_speed_rad_s": result["initial_crank_speed_rad_s"],
        "qpos": raw["qpos_before"][0].tolist(),
        "qvel": raw["qvel_before"][0].tolist(),
        "start_state_file": str(source / "start_state.npz"),
        "start_state_sha256": digest(source / "start_state.npz"),
        "note": "Recorded moving start; the shared environment's nominal reset remains zero-speed",
    }
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg | {"num_envs": 1},
        "task_variant": "moving_start",
        "task_initialization": initial,
        "episodes": [
            {
                "episode_id": 0,
                "rows": n,
                "kind": "unassisted_joint_expert",
                "label": source.name,
                "source_file": str(source / "demonstrations.npz"),
                "source_run": str(source),
                "sha256": digest(source / "demonstrations.npz"),
            }
        ],
        "transitions": n,
        "episode_count": 1,
        "source_counts": {"unassisted_joint_expert": n},
        "old_demonstrations_used": False,
        "new_training_augmentation": [],
        "validation": "none; one continuous trajectory; training-fit diagnostics only",
        "teacher_requalification": report,
        "source_run_sha256": digest(source / "run.json"),
        "source_results_sha256": digest(source / "results.json"),
        "source_scene_sha256": digest(source / "scene.mjb"),
    }
    metadata_text = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True)
    mujoco.mj_saveLastXML(str(output / "scene.xml"), model)
    np.savez_compressed(output / "labels.npz", **labels)
    (output / "run.json").write_text(metadata_text)
    manifest = {
        "protocol": PROTOCOL,
        "leg_limits_rad": limits.tolist(),
        "dt": dt,
        "labels_sha256": digest(output / "labels.npz"),
        "scene_sha256": digest(output / "scene.xml"),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return metadata
