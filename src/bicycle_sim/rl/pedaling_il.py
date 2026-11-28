"""Absolute-action conversion and behavior cloning for executed pedaling demos."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.rl.whole_body import ARM, HAND, LEG, WAIST, normalized_joint_targets

GROUPS = {"arm": ARM, "hand": HAND, "leg": LEG, "waist": WAIST}


def observation_slices(robot_joints=43):
    """The existing 207-feature whole-body contract; no new task/history inputs."""
    previous = 16 + 2 * robot_joints
    return {
        "previous": slice(previous, previous + 35),
        "leg_target": slice(previous + 61, previous + 73),
    }


def absolute_demonstrations(arrays, leg_limits, *, rate, dt, robot_joints=43):
    """Relabel rate commands using saved executed targets, including previous actions."""
    required = (
        "observations",
        "next_observations",
        "actions",
        "leg_target_before",
        "leg_target_after",
        "episode_id",
        "step",
        "qualified_demonstration",
        "motor_torque_Nm",
        "contact_constraint_failure",
        "terminated",
    )
    if any(key not in arrays for key in required):
        raise ValueError("Demonstration lacks the executed-target/contact/action history contract")
    n = len(arrays["actions"])
    if not n or arrays["observations"].shape != (n, 207) or arrays["actions"].shape != (n, 35):
        raise ValueError("Expected nonempty 207-observation/35-action demonstrations")
    if not np.all(arrays["qualified_demonstration"]):
        raise ValueError("Only complete qualified demonstration episodes may be cloned")
    if np.any(arrays["contact_constraint_failure"]) or np.any(arrays["terminated"]):
        raise ValueError("Contact/physical failure in qualified demonstration")
    if np.any(np.abs(arrays["motor_torque_Nm"]) > 1e-6):
        raise ValueError("Demonstration used crank assistance")
    out = {key: np.array(arrays[key], copy=True) for key in required}
    for key in (
        "observations",
        "next_observations",
        "actions",
        "leg_target_before",
        "leg_target_after",
    ):
        if not np.isfinite(out[key]).all():
            raise ValueError(f"Nonfinite {key}")
        out[key] = out[key].astype(np.float32)
    limits = torch.as_tensor(leg_limits, dtype=torch.float32)
    before = torch.from_numpy(out["leg_target_before"])
    after = torch.from_numpy(out["leg_target_after"])
    if before.shape != (n, 12) or after.shape != (n, 12):
        raise ValueError("Expected 12 saved leg targets per transition")
    if ((after < limits[:, 0] - 1e-6) | (after > limits[:, 1] + 1e-6)).any():
        raise ValueError("Executed target lies outside the absolute action range")
    if ((after - before).abs() > rate * dt + 2e-6).any():
        raise ValueError("Saved trajectory exceeds the configured target slew bound")
    slices = observation_slices(robot_joints)
    normalized_before = normalized_joint_targets(before, limits).numpy()
    normalized_after = normalized_joint_targets(after, limits).numpy()
    for key, expected in (
        ("observations", normalized_before),
        ("next_observations", normalized_after),
    ):
        if not np.allclose(out[key][:, slices["leg_target"]], expected, atol=3e-6, rtol=0):
            raise ValueError(f"{key} leg-target features disagree with saved targets")
    previous_absolute = normalized_before.copy()
    for episode in np.unique(out["episode_id"]):
        indices = np.flatnonzero(out["episode_id"] == episode)
        if not np.array_equal(out["step"][indices], np.arange(len(indices))):
            raise ValueError("Need contiguous full episodes to relabel action history")
        previous_absolute[indices[0]] = 0  # reset previous-action features remain zero
        if len(indices) > 1:
            if not np.allclose(before.numpy()[indices[1:]], after.numpy()[indices[:-1]], atol=2e-6):
                raise ValueError("Executed target history is discontinuous")
            if not np.allclose(
                out["observations"][indices[1:], slices["previous"]],
                arrays["actions"][indices[:-1]],
                atol=2e-6,
            ):
                raise ValueError("Previous-action features disagree with the recorded commands")
    out["actions"][:, LEG] = normalized_after
    start = slices["previous"].start
    out["observations"][:, start + LEG.start : start + LEG.stop] = previous_absolute
    out["next_observations"][:, start + LEG.start : start + LEG.stop] = normalized_after
    return out


def load_demonstrations(source):
    """Build the same physical model, but configure absolute commands for the student."""
    from bicycle_sim.rl.rider_model import build_rider_model

    source = Path(source)
    meta = json.loads((source / "run.json").read_text())
    cfg = copy.deepcopy(meta["environment"])
    if cfg.get("leg_control_mode") != "rate_position" or not cfg.get("d_stationary_trainer"):
        raise ValueError("Initial IL experiment requires the fixed-stand rate-position teacher")
    built = build_rider_model(cfg)
    m, _, _, maps = built
    limits = m.actuator_ctrlrange[maps["leg_act"]].astype(np.float32)
    dt = m.opt.timestep * cfg["control_decimation"]
    with np.load(source / "demonstrations.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    converted = absolute_demonstrations(
        arrays,
        limits,
        rate=cfg["leg_target_rate_rad_s"],
        dt=dt,
        robot_joints=len(maps["robot_q"]),
    )
    cfg.update(
        leg_control_mode="direct_position",
        direct_leg_target_rate_rad_s=cfg["leg_target_rate_rad_s"],
    )
    audit = {
        "source_run": str(source),
        "source_demonstrations_sha256": hashlib.sha256(
            (source / "demonstrations.npz").read_bytes()
        ).hexdigest(),
        "source_actions": "rate_position",
        "student_actions": "absolute_position_with_slew_limit",
        "previous_action_features_relabelled": True,
        "transitions": len(converted["actions"]),
        "episodes": len(np.unique(converted["episode_id"])),
        "control_dt_s": dt,
        "leg_limits_rad": limits.tolist(),
        "max_target_conversion_error_rad": float(
            np.max(
                np.abs(
                    limits[:, 0]
                    + (converted["actions"][:, LEG] + 1) * 0.5 * (limits[:, 1] - limits[:, 0])
                    - converted["leg_target_after"]
                )
            )
        ),
    }
    return converted, cfg, built, audit


def group_loss(predicted, target):
    # All 35 outputs are learned jointly. Group means prevent the numerous arm
    # channels from hiding a leg error. No separate/frozen sub-policy.
    return (
        sum(
            (4 if name == "leg" else 1) * (predicted[:, part] - target[:, part]).square().mean()
            for name, part in GROUPS.items()
        )
        / 7
    )


def fit_metrics(predicted, target, observations, limits):
    error = predicted - target
    result = {
        f"{name}_action_rmse": float(error[:, part].square().mean().sqrt())
        for name, part in GROUPS.items()
    }
    result["action_rmse"] = float(error.square().mean().sqrt())
    span = (
        torch.as_tensor(limits, dtype=error.dtype, device=error.device).diff(dim=-1).squeeze(-1) / 2
    )
    result["leg_target_rmse_rad"] = float((error[:, LEG] * span).square().mean().sqrt())
    hold = observations[:, observation_slices()["leg_target"]]
    result["leg_hold_baseline_rmse_rad"] = float(
        ((hold - target[:, LEG]) * span).square().mean().sqrt()
    )
    result["out_of_bounds_fraction"] = float((predicted.abs() > 1).float().mean())
    return result


def normalization_statistics(observations, *, base_count=None, correction_fraction=None):
    """Compute train-only input statistics, optionally fixing a source mixture.

    The mixture can stay fixed during a sampling-ratio ablation, so changing
    the minibatches need not also change input scaling and actor initialization.
    """
    if correction_fraction is None:
        return observations.mean(0), observations.std(0, unbiased=False).clamp_min(0.05)
    if (
        not 0 < correction_fraction < 1
        or base_count is None
        or not 0 < base_count < len(observations)
    ):
        raise ValueError("Normalization needs two nonempty sources and a fraction in (0,1)")
    original, correction = observations[:base_count], observations[base_count:]
    fraction = correction_fraction
    mean = (1 - fraction) * original.mean(0) + fraction * correction.mean(0)
    variance = (1 - fraction) * (original - mean).square().mean(0) + fraction * (
        correction - mean
    ).square().mean(0)
    return mean, variance.sqrt().clamp_min(0.05)


def fold_input_normalization(net, mean, scale):
    """Export a plain existing PPO actor, with no hidden inference preprocessing."""
    result = copy.deepcopy(net).cpu()
    mean, scale = mean.cpu(), scale.cpu()
    with torch.no_grad():
        first = result[0]
        weight = first.weight.clone()
        first.weight.copy_(weight / scale)
        first.bias.sub_(weight @ (mean / scale))
    return result
