"""Validate absolute MPC takeover labels; never clone failed student actions."""

import hashlib
import json
from pathlib import Path

import numpy as np

from bicycle_sim.control.pedaling_corrections import qualify_correction
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.rl.pedaling_il import observation_slices


def physical_config(cfg):
    result = {
        k: v
        for k, v in cfg.items()
        if k not in {"num_envs", "ppo_raw_gaussian", "d_contact_power_definition"}
    }
    # Retired reward metadata must not prevent reuse of unchanged observations,
    # actions and physical models from older IL runs.
    for section in ("d_curriculum", "d_contact_reward"):
        if section in result:
            result[section] = {
                k: v
                for k, v in result[section].items()
                if k not in {"foot_power_weight", "foot_power_scale_W"}
            }
    return result


def validate_absolute_branch(data, limits, *, dt, rate):
    required = (
        "observations",
        "next_observations",
        "actions",
        "leg_target_before",
        "leg_target_after",
        "step",
        "motor_torque_Nm",
        "terminated",
        "truncated",
        "contact_constraint_failure",
    )
    if any(k not in data for k in required):
        raise ValueError("Correction lacks absolute transition/history contract")
    n = len(data["actions"])
    shapes = {
        "observations": (n, 207),
        "next_observations": (n, 207),
        "actions": (n, 35),
        "leg_target_before": (n, 12),
        "leg_target_after": (n, 12),
    }
    if any(
        data[k].shape != (n,) or not np.isfinite(data[k]).all() for k in required if k not in shapes
    ):
        raise ValueError("Invalid/nonfinite correction status arrays")
    if not n or any(
        data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in shapes.items()
    ):
        raise ValueError("Invalid/nonfinite correction arrays")
    if not np.array_equal(data["step"], np.arange(n)):
        raise ValueError("Discontinuous correction steps")
    if any(
        np.any(data[k]) for k in ("terminated", "truncated", "contact_constraint_failure")
    ) or np.any(np.abs(data["motor_torque_Nm"]) > 1e-6):
        raise ValueError("Failed or assisted correction")
    if np.any(np.abs(data["actions"]) > 1 + 1e-6):
        raise ValueError("Absolute correction actions out of range")
    before, after = data["leg_target_before"], data["leg_target_after"]
    if (
        np.any(before < limits[:, 0] - 1e-6)
        or np.any(before > limits[:, 1] + 1e-6)
        or np.any(after < limits[:, 0] - 1e-6)
        or np.any(after > limits[:, 1] + 1e-6)
    ):
        raise ValueError("Correction targets out of range")
    normalized = lambda value: 2 * (value - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1
    slices = observation_slices()
    checks = (
        (data["observations"][:, slices["leg_target"]], normalized(before)),
        (data["next_observations"][:, slices["leg_target"]], normalized(after)),
        (data["actions"][:, 20:32], normalized(after)),
        (data["next_observations"][:, slices["previous"]], data["actions"]),
        (before[1:], after[:-1]),
        (data["observations"][1:], data["next_observations"][:-1]),
    )
    if any(not np.allclose(a, b, atol=5e-6, rtol=0) for a, b in checks):
        raise ValueError("Correction target/action/observation history differs")
    if np.any(np.abs(after - before) > rate * dt + 3e-6):
        raise ValueError("Correction exceeds student target slew")
    # The first previous action is deliberately retained: this is not a reset.
    return {k: np.array(data[k], copy=True) for k in required}


def load_correction_branches(runs, cfg):
    branches, provenance = [], []
    sources = [Path(run).resolve() for run in runs]
    if len(set(sources)) != len(sources):
        raise ValueError("Duplicate correction collections would leak across branch holdout")
    for source in sources:
        meta = json.loads((source / "run.json").read_text())
        results = json.loads((source / "results.json").read_text())
        if (
            meta.get("format_version") != 1
            or meta.get("backend") != "gpu"
            or meta.get("controller") != "mpc_absolute_correction_collection"
        ):
            raise ValueError("Only validated GPU MPC correction collections supply IL labels")
        if not results.get("finished") or physical_config(meta["environment"]) != physical_config(
            cfg
        ):
            raise ValueError("Unfinished collection or physical/control configuration differs")
        for branch in results["branches"]:
            if not branch["teacher"].get("accepted_correction"):
                continue
            directory = source / branch["id"] / "teacher"
            report = json.loads((directory / "results.json").read_text())
            if (
                report.get("controller") != "mpc_absolute"
                or not report.get("accepted_correction")
                or report.get("failed_gates")
            ):
                raise ValueError("Rejected/student branch cannot supply labels")
            path = directory / "transitions.npz"
            with np.load(path, allow_pickle=False) as archive:
                data = {k: archive[k] for k in archive.files}
            raw = data
            data = validate_absolute_branch(
                data,
                np.asarray(meta["leg_limits_rad"]),
                dt=meta["control_dt_s"],
                rate=cfg["direct_leg_target_rate_rad_s"],
            )
            if len(data["actions"]) != report["executed_steps"]:
                raise ValueError("Correction report/transition count differs")
            clone_check = json.loads((source / branch["id"] / "clone_check.json").read_text())
            if not clone_check.get("passed"):
                raise ValueError("Correction planning clone was not validated")
            settings = PedalingMpcSettings(**meta["settings"])
            rechecked = qualify_correction(
                [{k: v[i] for k, v in raw.items()} for i in range(len(data["actions"]))],
                settings,
                meta["control_dt_s"],
                meta["requested_steps"],
                backend="gpu",
            )
            if not rechecked["accepted_correction"]:
                raise ValueError(
                    f"Correction acceptance recheck failed: {rechecked['failed_gates']}"
                )
            branches.append(data)
            provenance.append(
                {
                    "source": str(source),
                    "branch": branch["id"],
                    "anchor_time_s": branch["anchor_time_s"],
                    "transitions": len(data["actions"]),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    if not branches:
        raise ValueError("No accepted GPU correction branches; inspect collection failed_gates")
    return branches, provenance


def split_branches(branches):
    """Whole-branch holdout; adjacent source anchors still have limited independence."""
    if len(branches) < 2:
        return branches, []
    return branches[:-1], branches[-1:]


def concatenate_labels(branches):
    return {k: np.concatenate([b[k] for b in branches]) for k in ("observations", "actions")}


def mixed_batch_indices(base_count, correction_count, size, device, fraction=0.5):
    import torch

    new = max(1, min(size - 1, round(size * fraction))) if correction_count else 0
    base = size - new
    return (
        torch.cat(
            (
                torch.randint(base_count, (base,), device=device),
                base_count + torch.randint(correction_count, (new,), device=device),
            )
        )
        if new
        else torch.randint(base_count, (base,), device=device)
    )
