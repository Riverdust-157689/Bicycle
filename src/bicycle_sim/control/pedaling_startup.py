"""Six nominal zero-speed starts: no recovery branches or data augmentation."""

import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    accepted_clone_check,
    validate_planning_environment,
)
from bicycle_sim.rl.pedaling_corrections import validate_absolute_branch
from bicycle_sim.rl.pedaling_il import observation_slices

PHASES_DEG = (0, 60, 120, 180, 240, 300)
PROTOCOL = "six_phase_zero_speed_two_turns_v1"


def configured_start_phases(cfg):
    """Explicit start-state scope, with historical six-phase defaults."""
    phases = cfg.get("d_start_phases_deg", PHASES_DEG)
    if not isinstance(phases, (list, tuple)) or not phases:
        raise ValueError("Start phases must be a nonempty list")
    if any(
        isinstance(p, bool)
        or not isinstance(p, (int, float))
        or not math.isfinite(p)
        or not 0 <= p < 360
        for p in phases
    ):
        raise ValueError("Start phases must be finite in [0,360)")
    if len(set(phases)) != len(phases):
        raise ValueError("Start phases must be distinct")
    return tuple(float(p) for p in phases)


def evaluation_world_count(cfg):
    phases = configured_start_phases(cfg)
    # Three independent sampling streams at the one chosen start; no extra
    # startup-phase generalization requirement is imposed.
    return 3 if len(phases) == 1 else len(phases)


def evaluation_noise_seeds(seed, phase_count, worlds):
    return [seed + 100003 * (i // phase_count) for i in range(worlds)]


def combined_evaluation_seeds(cfg, seed):
    """Preserve both original S/S+1 seed groups in a single parallel cohort."""
    phase_count = len(configured_start_phases(cfg))
    worlds = evaluation_world_count(cfg)
    return evaluation_noise_seeds(seed, phase_count, worlds) + evaluation_noise_seeds(
        seed + 1, phase_count, worlds
    )


def cold_controller_report(snapshot, cfg):
    """A nominal cold start has no inherited arm/waist/finger target history."""
    errors = {}
    for name, nominal in (
        ("offset", 0),
        ("waist_offset", 0),
        ("closure", cfg["hand_nominal_closure"]),
        ("previous", 0),
        ("length", 0),
    ):
        key = "controller_" + name
        errors[name] = float(np.max(np.abs(snapshot[key] - nominal))) if key in snapshot else None
    return {
        "nominal": all(v is not None and v <= 1e-6 for v in errors.values()),
        "max_abs_errors": errors,
    }


def qualify_startup(rows, settings, dt, backend, *, min_turns=2.0, error=None):
    """Actual net turns, contact/grasp and zero assistance; no work measurement."""
    turns = (
        (rows[-1]["crank_after_rad"] - rows[0]["crank_before_rad"]) / (2 * math.pi) if rows else 0.0
    )
    loads = (
        np.mean([r["correct_foot_loaded_fraction"] for r in rows], axis=0) if rows else np.zeros(2)
    )
    hands = (
        np.mean([r["hand_opposed_substep_fraction"] for r in rows], axis=0) if rows else np.zeros(2)
    )
    forward = float(np.mean([r["crank_speed_rad_s"] > 0.2 for r in rows])) if rows else 0.0
    max_error = (
        np.max([r["max_foot_position_error_m"] for r in rows], axis=0)
        if rows
        else np.full(2, np.inf)
    )
    gates = {
        "gpu_physics": backend == "gpu",
        "no_error": error is None,
        # NPZ rows contain NumPy scalars. Reports are JSON-native, including
        # the target_reached value later embedded in training provenance.
        "two_net_turns": bool(turns >= min_turns),
        "physical_safety": bool(rows) and not any(r["terminated"] for r in rows),
        "contact_constraints": bool(rows)
        and not any(r["contact_constraint_failure"] for r in rows),
        "zero_motor": bool(rows) and all(abs(r["motor_torque_Nm"]) < 1e-6 for r in rows),
        "hand_regions": bool(rows)
        and all(np.all(np.asarray(r["hand_region"]) >= 1 - 1e-6) for r in rows),
        "hand_opposition": bool(np.all(hands >= settings.min_demo_both_hands_opposed_fraction)),
        "correct_surface_load": bool(np.all(loads >= settings.min_demo_each_foot_loaded_fraction)),
        "forward_rotation": forward >= settings.min_demo_forward_fraction,
    }
    report = {
        "qualified_demonstration": all(gates.values()),
        "target_reached": gates["two_net_turns"],
        "failed_gates": [k for k, v in gates.items() if not v],
        "duration_s": len(rows) * dt,
        "net_crank_turns": float(turns),
        "forward_rotation_fraction": forward,
        "each_correct_foot_loaded_fraction": loads.tolist(),
        "each_hand_opposed_fraction": hands.tolist(),
        "max_foot_position_error_m": max_error.tolist() if rows else None,
        "final_crank_speed_rad_s": float(rows[-1]["crank_speed_rad_s"]) if rows else None,
        "work_is_acceptance_gate": False,
        "error": error,
    }
    return report


def load_startup_dataset(root, *, completed_only=False):
    """Validate all six experts, or only completed branches for safe continuation.

    Training always uses the default complete-dataset contract. Partial results
    are used solely to verify which immutable episodes may be skipped on resume.
    """
    root = Path(root)
    metadata = json.loads((root / "run.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        metadata.get("protocol") != PROTOCOL
        or metadata.get("backend") != "mjlab/MuJoCo-Warp"
        or metadata.get("old_demonstrations_used") is not False
        or metadata.get("augmentation") != []
        or metadata.get("phases_deg") != list(PHASES_DEG)
        or (not completed_only and not manifest.get("finished"))
    ):
        raise ValueError("Require a finished, unaugmented six-phase GPU collection")
    branches = manifest["branches"]
    phases = [b["phase_deg"] for b in branches]
    if len(set(phases)) != len(phases) or set(phases) - set(PHASES_DEG):
        raise ValueError("Unexpected or duplicate starting phases")
    if completed_only:
        branches = [b for b in branches if b.get("report", {}).get("qualified_demonstration")]
    elif len(branches) != 6 or sorted(phases) != list(PHASES_DEG):
        raise ValueError("All six distinct phases are required; no partial or mixed old data")
    cfg = metadata["environment"]
    validate_planning_environment(cfg)
    if cfg.get("leg_control_mode") != "direct_position":
        raise ValueError("Pure startup labels must already use absolute actions")
    from bicycle_sim.rl.rider_model import build_rider_model

    model, _, _, maps = build_rider_model(cfg)
    start_data = mujoco.MjData(model)
    limits = model.actuator_ctrlrange[maps["leg_act"]]
    if not np.allclose(limits, manifest["leg_limits_rad"], atol=1e-7, rtol=0):
        raise ValueError("Recorded actuator limits differ from the physical model")
    settings = PedalingMpcSettings(**metadata["planner"])
    chunks, audits = [], []
    for episode, phase in enumerate(PHASES_DEG):
        b = next((b for b in branches if b["phase_deg"] == phase), None)
        if b is None:
            continue
        branch = (root / b["path"]).resolve()
        if not branch.is_relative_to(root.resolve()):
            raise ValueError("Branch outside collection")
        source = branch / "transitions.npz"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != b["sha256"]:
            raise ValueError("Source checksum changed")
        clone = json.loads((branch / "clone_check.json").read_text())
        if not accepted_clone_check(clone):
            raise ValueError("GPU clone check did not pass")
        with np.load(branch / "start_state.npz", allow_pickle=False) as start:
            from bicycle_sim.control.pedaling_snapshot import configuration_digest
            from bicycle_sim.rl.rider_model import model_fingerprint

            if start["model_fingerprint"].item() != model_fingerprint(model) or start[
                "configuration_digest"
            ].item() != configuration_digest(cfg):
                raise ValueError("Start snapshot model/configuration differs from collection")
            if (
                hashlib.sha256((branch / "start_state.npz").read_bytes()).hexdigest()
                != b["start_state_sha256"]
            ):
                raise ValueError("Start snapshot checksum changed")
            if (
                int(start["state_signature"]) != int(mujoco.mjtState.mjSTATE_INTEGRATION)
                or not np.isfinite(start["integration_state"]).all()
            ):
                raise ValueError("Invalid integration start snapshot")
            mujoco.mj_setState(
                model,
                start_data,
                start["integration_state"].astype(np.float64),
                int(start["state_signature"]),
            )
            if np.max(np.abs(start_data.qvel)) > 1e-7 or start_data.time != 0:
                raise ValueError("Recorded start is not at zero velocity")
            controller = cold_controller_report(start, cfg)
            if not completed_only and not controller["nominal"]:
                raise ValueError(
                    f"Phase {phase} inherited non-nominal controller targets; recollect this cold start"
                )
        with np.load(source, allow_pickle=False) as archive:
            raw = {k: archive[k] for k in archive.files}
        if not np.allclose(
            raw["observations"][0, observation_slices()["previous"]], 0, atol=1e-7, rtol=0
        ):
            raise ValueError("Cold-start previous-action features must be zero")
        if not np.allclose(
            raw["leg_target_before"][0], start_data.ctrl[maps["leg_act"]], atol=3e-6, rtol=0
        ):
            raise ValueError("Initial leg controller target differs from the start snapshot")
        validated = validate_absolute_branch(
            raw,
            np.asarray(manifest["leg_limits_rad"]),
            dt=manifest["dt"],
            rate=cfg["direct_leg_target_rate_rad_s"],
        )
        report = qualify_startup(
            [{k: v[i] for k, v in raw.items()} for i in range(len(raw["actions"]))],
            settings,
            manifest["dt"],
            "gpu",
        )
        if not report["qualified_demonstration"]:
            raise ValueError(f"Phase {phase} failed quality checks: {report['failed_gates']}")
        if not np.isclose(raw["crank_before_rad"][0], math.radians(phase), atol=1e-6):
            raise ValueError("Recorded phase differs from requested cold start")
        n = len(validated["actions"])
        chunks.append(
            {
                **{k: validated[k] for k in ("observations", "actions")},
                "episode_id": np.full(n, episode, dtype=np.int64),
                "sampling_weight": np.full(n, 1 / (6 * n), dtype=np.float64),
            }
        )
        audits.append(
            {
                "phase_deg": phase,
                "rows": n,
                "sha256": digest,
                "report": report,
                "cold_controller": controller,
            }
        )
    arrays = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]} if chunks else {}
    return arrays, cfg, {"source": str(root), "phases": audits, "phase_sampling": "equal_mass_1/6"}
