"""Fresh pedaling starts, recovery gates and lineage-preserving dataset export."""

import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.control.seated_leg_reference import leg_pose_ik
from bicycle_sim.rl.pedaling_corrections import validate_absolute_branch


def build_start(built, phase_deg, pitch_offset_rad=0.0, *, max_penetration_m=0.0015):
    """Kinematic initialization only; keep the accepted pelvis/hands and fixed stand."""
    m, q0, ctrl0, maps = built
    if not np.isfinite([phase_deg, pitch_offset_rad]).all() or abs(pitch_offset_rad) > 0.05:
        raise ValueError("Invalid phase or excessive initial pedal pitch offset")
    q, ctrl = q0.copy(), ctrl0.copy()
    phase = math.radians(phase_deg % 360)
    pitch = 0.08 + pitch_offset_rad
    q[m.joint("crank_spin").qposadr[0]] = phase
    q[maps["pedal_q"]] = -phase + pitch
    q[maps["leg_q"]] = [
        np.interp(phase, np.linspace(0, 2 * math.pi, 25), maps["leg_table"][:, j])
        for j in range(12)
    ]
    legs, ik = leg_pose_ik(m, q, pedal_pitch_rad=pitch)
    q[maps["leg_q"]] = legs
    ctrl[maps["leg_act"]] = legs
    ctrl[m.actuator("crank_drive").id] = 0
    limits = m.actuator_ctrlrange[maps["leg_act"]]
    if np.any(legs < limits[:, 0]) or np.any(legs > limits[:, 1]):
        raise ValueError("Initial leg target exceeds actuator limits")
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = q, ctrl
    mujoco.mj_forward(m, d)
    penetration = max([0.0] + [-float(c.dist) for c in d.contact])
    if penetration > max_penetration_m:
        raise ValueError(f"Initial penetration {penetration:g} exceeds {max_penetration_m:g} m")
    return (
        q,
        ctrl,
        {
            "phase_deg": phase_deg % 360,
            "pitch_offset_rad": pitch_offset_rad,
            "max_penetration_m": penetration,
            "ik": ik,
            "initial_velocity": "all_zero",
            "initialization_is_gpu_validation": False,
        },
    )


def install_start(env, q, ctrl, backend, *, initial_qvel=None):
    """Install a new cold start, never modify a running trajectory's velocities."""
    expected_velocity = (
        np.zeros(env.m.nv) if initial_qvel is None else np.asarray(initial_qvel, dtype=float)
    )
    if expected_velocity.shape != (env.m.nv,) or not np.isfinite(expected_velocity).all():
        raise ValueError("Initial velocity must be a finite model-sized vector")
    d = mujoco.MjData(env.m)
    d.qpos[:], d.ctrl[:] = q, ctrl
    d.qvel[:] = expected_velocity
    signature = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    state = np.zeros(mujoco.mj_stateSize(env.m, signature))
    mujoco.mj_getState(env.m, d, state, signature)
    if backend == "native":
        mujoco.mj_setState(env.m, env.data[0], state, signature)
        mujoco.mj_forward(env.m, env.data[0])
        mujoco.mj_setState(env.m, env.data[0], state, signature)
        env.refresh()
    else:
        import mujoco_warp as mjwarp
        import warp as wp

        env.sim.reset()
        storage = wp.from_numpy(state[None].astype(np.float32), dtype=wp.float32, device=env.device)
        mjwarp.set_state(env.sim.wp_model, env.sim.wp_data, storage, signature)
        env.sim.forward()
        mjwarp.set_state(env.sim.wp_model, env.sim.wp_data, storage, signature)
        env.sim.data.overflow[:] = 0
    env.leg_target[:] = torch.as_tensor(ctrl[env.maps["leg_act"].cpu().numpy()], device=env.device)
    # A cold start resets controller targets too. Physical q/v alone leave
    # retained arm/waist/finger targets from the preceding collected episode.
    for name in (
        "offset",
        "waist_offset",
        "leg_offset",
        "returns",
        "d_max_support",
        "d_max_auxiliary",
    ):
        value = getattr(env, name, None)
        if isinstance(value, torch.Tensor):
            value.zero_()
    env.closure.fill_(env.cfg["hand_nominal_closure"])
    env.previous.zero_()
    env.length.zero_()
    speed_metrics = getattr(env, "speed_metrics", None)
    if speed_metrics is not None:
        speed_metrics.reset(torch.arange(env.num_envs, device=env.device))
    if hasattr(env, "d_start_phase"):
        env.d_start_phase[:] = env.q[:, env.crank_q]
    env.update_finger_contacts()
    geometry = env.contact_geometry.measure(
        env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
    )
    if bool((geometry["hand_region"] < 1 - 1e-6).any()) or bool(
        (geometry["foot_position_error_m"] > 0.02).any()
    ):
        raise ValueError("Initial grasp/foot geometry is outside the preparation region")
    expected = torch.as_tensor(expected_velocity, device=env.device, dtype=env.v.dtype)
    tolerance = 1e-7 if initial_qvel is None else 1e-6
    if bool(((env.v - expected).abs() > tolerance).any()):
        raise RuntimeError("Startup velocity differs from the requested cold start")


def recovery_index(rows, dt, *, speed=1.0, dwell_s=0.2):
    """First sustained forward interval; re-enter if a later reverse episode occurs."""
    needed = round(dwell_s / dt)
    start, count = None, 0
    for i, r in enumerate(rows):
        if r["crank_speed_rad_s"] >= speed:
            count += 1
            if count >= needed and start is None:
                start = i - needed + 1
        else:
            count = 0
            if r["crank_speed_rad_s"] <= 0:
                start = None
    return start


def qualify_fresh(rows, settings, dt, backend, *, min_turns=1.5, error=None):
    """Hard safety on the whole segment and sustained forward motion after recovery."""
    idx = recovery_index(rows, dt) if rows else None
    tail = rows[idx:] if idx is not None else []
    turns = (
        (tail[-1]["crank_after_rad"] - tail[0]["crank_before_rad"]) / (2 * math.pi) if tail else 0.0
    )
    loads = (
        np.mean([r["correct_foot_loaded_fraction"] for r in tail], axis=0) if tail else np.zeros(2)
    )
    hands = (
        np.mean([r["hand_opposed_substep_fraction"] for r in rows], axis=0) if rows else np.zeros(2)
    )
    forward = float(np.mean([r["crank_speed_rad_s"] > 0.2 for r in tail])) if tail else 0.0
    reverse_turns = sum(
        max(0.0, r["crank_before_rad"] - r["crank_after_rad"])
        for r in rows[:idx]
        if idx is not None
    ) / (2 * math.pi)
    gates = {
        "recovery_time_bound": idx is not None and idx * dt <= 2.0,
        "reverse_excursion_bound": reverse_turns <= 0.25,
        "gpu_physics": backend == "gpu",
        "no_error": error is None,
        "physical_safety": bool(rows) and not any(r["terminated"] or r["truncated"] for r in rows),
        "contact_constraints": bool(rows)
        and not any(r["contact_constraint_failure"] for r in rows),
        "zero_motor": bool(rows) and all(abs(r["motor_torque_Nm"]) < 1e-6 for r in rows),
        "hand_regions": bool(rows)
        and all(np.all(np.asarray(r["hand_region"]) >= 1 - 1e-6) for r in rows),
        "hand_opposition": bool(np.all(hands >= 0.95)),
        "recovered": idx is not None,
        "post_recovery_net_turns": turns >= min_turns,
        "post_recovery_forward": forward >= 0.95,
        "finishes_moving": bool(tail) and tail[-1]["crank_speed_rad_s"] >= 1.0,
        "correct_surface_load": bool(np.all(loads >= 0.85)),
        "terminal_foot_region": bool(tail)
        and max(
            np.max(r.get("max_foot_position_error_m", np.full(2, np.inf)))
            for r in tail[-max(1, round(0.2 / dt)) :]
        )
        <= 0.025,
    }
    return {
        "qualified_demonstration": all(gates.values()),
        "failed_gates": [k for k, v in gates.items() if not v],
        "duration_s": len(rows) * dt,
        "recovery_step": idx,
        "recovery_time_s": idx * dt if idx is not None else None,
        "post_recovery_net_turns": float(turns),
        "post_recovery_forward_fraction": forward,
        "work_is_acceptance_gate": False,
        "each_correct_foot_loaded_fraction": loads.tolist(),
        "final_crank_speed_rad_s": rows[-1]["crank_speed_rad_s"] if rows else None,
        "error": error,
        "attraction_proven": False,
        "reverse_turns_before_recovery": reverse_turns,
    }


def export_fresh(root):
    """Only this new suite, whole-root splits and explicit category/branch mass."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    cfg = json.loads((root / "run.json").read_text())["environment"]
    if not manifest.get("fresh_dataset") or manifest.get("old_demonstrations_used") is not False:
        raise ValueError("Not a fresh-only dataset manifest")
    families = {
        s: {b["family"] for b in manifest["branches"] if b["split"] == s}
        for s in ("train", "validation")
    }
    if families["train"] & families["validation"]:
        raise ValueError("Root family leaked across splits")
    if any(b["split"] not in ("train", "validation") for b in manifest["branches"]):
        raise ValueError("Unknown dataset split")
    exported = {}
    for split in ("train", "validation"):
        accepted = [
            b
            for b in manifest["branches"]
            if b["split"] == split and b["report"]["qualified_demonstration"]
        ]
        chunks, ids, categories = [], [], sorted({b["category"] for b in accepted})
        for b in accepted:
            branch = (root / b["path"]).resolve()
            if not branch.is_relative_to(root.resolve()):
                raise ValueError("Branch must be inside the new dataset")
            if json.loads((root / "run.json").read_text()).get("backend") != "mjlab/MuJoCo-Warp":
                raise ValueError("Only actual GPU experts may be exported")
            if not json.loads((branch / "clone_check.json").read_text()).get("passed"):
                raise ValueError("Expert clone was not validated")
            path = branch / "transitions.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != b["sha256"]:
                raise ValueError("Dataset checksum changed")
            with np.load(path, allow_pickle=False) as a:
                raw = {k: a[k] for k in a.files}
            data = validate_absolute_branch(
                raw,
                np.array(manifest["leg_limits_rad"]),
                dt=manifest["dt"],
                rate=cfg["direct_leg_target_rate_rad_s"],
            )
            recheck = qualify_fresh(
                [{k: v[i] for k, v in raw.items()} for i in range(len(raw["actions"]))],
                PedalingMpcSettings(**manifest["planner"]),
                manifest["dt"],
                "gpu",
                min_turns=manifest["min_turns"],
            )
            if not recheck["qualified_demonstration"]:
                raise ValueError("Accepted branch failed requalification")
            mass = (
                manifest["category_weights"][b["category"]]
                / sum(manifest["category_weights"][c] for c in categories)
                / sum(x["category"] == b["category"] for x in accepted)
            )
            chunks.append(
                {
                    **data,
                    "sampling_weight": np.full(len(data["actions"]), mass / len(data["actions"])),
                }
            )
            ids.append(b["id"])
        if chunks:
            np.savez_compressed(
                root / f"{split}_labels.npz",
                **{
                    k: np.concatenate([c[k] for c in chunks])
                    for k in ["observations", "actions", "sampling_weight"]
                },
            )
        exported[split] = {
            "branches": ids,
            "rows": sum(len(c["actions"]) for c in chunks),
            "categories": categories,
        }
    families = {
        s: {b["family"] for b in manifest["branches"] if b["split"] == s}
        for s in ("train", "validation")
    }
    if families["train"] & families["validation"]:
        raise ValueError("Root family leaked across splits")
    exported["missing_categories"] = {
        s: sorted(set(manifest["requested_categories"]) - set(exported[s]["categories"]))
        for s in ("train", "validation")
    }
    exported["missing_branch_ids"] = sorted(
        set(manifest.get("requested_branch_ids", []))
        - {b["id"] for b in manifest["branches"] if b["report"]["qualified_demonstration"]}
    )
    exported["ready_for_training"] = not exported["missing_branch_ids"] and all(
        exported[s]["rows"] > 0 and not exported["missing_categories"][s]
        for s in ("train", "validation")
    )
    (root / "dataset_summary.json").write_text(json.dumps(exported, indent=2) + "\n")
    return exported


def validate_suite(suite):
    """Fail before writing outputs when roots, categories or weights are ambiguous."""
    phases = suite["phases_deg"]
    offsets = suite["pitch_offsets_rad"]
    cats = suite["recovery_categories"]
    if (
        not phases
        or not np.isfinite(phases).all()
        or len({float(p) % 360 for p in phases}) != len(phases)
    ):
        raise ValueError("Phases must be finite and unique modulo 360")
    if (
        len(offsets) < 2
        or not np.isfinite(offsets).all()
        or max(abs(float(x)) for x in offsets) > 0.05
        or len(set(offsets)) != len(offsets)
    ):
        raise ValueError("Need distinct feasible pitch variants for train/validation")
    if len(set(cats)) != len(cats) or set(cats) - {"neighborhood", "low_speed", "reverse"}:
        raise ValueError("Invalid recovery categories")
    weights = suite["category_weights"]
    if (
        set(weights) != set(cats) | {"startup"}
        or not np.isfinite(list(weights.values())).all()
        or min(weights.values()) <= 0
        or not np.isclose(sum(weights.values()), 1.0)
    ):
        raise ValueError("Category weights must be positive, sum to one and match categories")
    if (
        not np.isfinite([suite["min_post_recovery_turns"], suite["preparation_seconds"]]).all()
        or suite["min_post_recovery_turns"] < 1.5
        or not 0 < suite["preparation_seconds"] <= 2
    ):
        raise ValueError("Require >=1.5 net turns and preparation in (0,2] seconds")
