"""Audited finite reference clips and future-frame conditioning.

Reference state is a goal, not an action label. Demonstration actions are never
used as actor or WM supervision in this experiment.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bicycle_sim.tracking.state import CONTEXT_DIM, StateSpec, schema_from_model

FAMILY = "bicycle_tracker_wm_v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def tracking_environment(source):
    from bicycle_sim.rl.contact_power import POWER_DISABLED

    cfg = copy.deepcopy(source)
    if not cfg.get("whole_body_control") or not cfg.get("hand_control_enabled"):
        raise ValueError("Tracker v1 requires whole-body and hand control")
    if cfg.get("leg_control_mode") not in ("rate_position", "direct_position"):
        raise ValueError("Tracker v1 reference must contain executed direct/rate leg targets")
    if cfg.get("crank_assistance_override") != 0:
        raise ValueError("Tracker references must explicitly disable crank motor assistance")
    # Convert the command interface, keeping identical physical parameters.
    if cfg["leg_control_mode"] == "rate_position":
        cfg["direct_leg_target_rate_rad_s"] = cfg["leg_target_rate_rad_s"]
    cfg.update(
        leg_control_mode="direct_position",
        d_contact_power_definition=POWER_DISABLED,
        d_curriculum_fixed_transitions=0,
        d_curriculum_start_transitions=0,
        initial_speed_mps=0.0,
        initial_crank_speed_rad_s=0.0,
    )
    for name in ("d_curriculum", "d_contact_reward"):
        if name in cfg:
            cfg[name] = {
                k: v
                for k, v in cfg[name].items()
                if k not in ("foot_power_weight", "foot_power_scale_W")
            }
    return cfg


def unassisted_road_environment(source):
    """Restore full road contact/load and remove every support mechanism."""
    cfg = tracking_environment(source)
    for key in ("d_stationary_trainer", "d_curriculum", "d_load"):
        cfg.pop(key, None)
    cfg.update(crank_assistance_override=0.0, tracker_unassisted_road=True)
    return cfg


def prepare_reference(source, output, *, episode=0, unassisted_road=False):
    """Export one continuous accepted expert episode, including endpoint N.

    Context is recovered from saved observations rather than synthesized from q.
    Resetting a frame is a cold reference-state initialization, not an exact
    restoration of the original GPU contact solver or integration snapshot.
    """
    from bicycle_sim.rl.rider_model import build_rider_model

    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Reference directory is not empty: {output}")
    meta = json.loads((source / "run.json").read_text())
    cfg = tracking_environment(meta["environment"])
    if unassisted_road:
        cfg = unassisted_road_environment(cfg)
    path = source / "demonstrations.npz"
    if not path.exists():
        path = source / "transitions.npz"
    with np.load(path, allow_pickle=False) as data:
        mask = data["episode_id"] == episode
        if not mask.any():
            raise ValueError(f"No episode {episode}")
        required = (
            "step",
            "qpos_before",
            "qvel_before",
            "qpos_after",
            "qvel_after",
            "observations",
            "next_observations",
            "leg_target_before",
            "leg_target_after",
            "qualified_demonstration",
            "contact_constraint_failure",
            "motor_torque_Nm",
        )
        a = {k: data[k][mask] for k in required}
    n = len(a["step"])
    if n < 2 or not np.array_equal(a["step"], np.arange(n)):
        raise ValueError("Reference must be a complete contiguous episode starting at step zero")
    if not a["qualified_demonstration"].all() or a["contact_constraint_failure"].any():
        raise ValueError("Reference has failed qualification/contact constraints")
    if np.abs(a["motor_torque_Nm"]).max() > 1e-6:
        raise ValueError("Reference used crank motor assistance")
    for key, value in a.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite reference field: {key}")
    for prefix in ("qpos", "qvel"):
        if not np.allclose(a[prefix + "_after"][:-1], a[prefix + "_before"][1:], atol=3e-6, rtol=0):
            raise ValueError(f"Discontinuous reference {prefix}")
    m, q0, ctrl0, maps = build_rider_model(cfg)
    schema = schema_from_model(m, maps, cfg, q0, ctrl0)
    if a["observations"].shape != (n, 207):
        raise ValueError("Expected original 207-feature recorded observation contract")
    obs = np.concatenate((a["observations"], a["next_observations"][-1:]), 0)
    leg = np.concatenate((a["leg_target_before"], a["leg_target_after"][-1:]), 0)
    # 102 previous35, 137 arm14, 151 closure6, 157 force6, 163 leg12, 175 waist3.
    previous = obs[:, 102:137].copy()
    limits = np.asarray(schema["leg_limits"])
    if meta["environment"]["leg_control_mode"] == "rate_position":
        previous[1:, 20:32] = 2 * (leg[1:] - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1
    ctx = np.concatenate(
        (
            obs[:, 137:151] * cfg["arm_offset_limit_rad"],
            obs[:, 151:157],
            leg,
            obs[:, 175:178] * np.asarray(cfg["waist_offset_limit_rad"]),
            previous,
        ),
        -1,
    )
    assert ctx.shape == (n + 1, CONTEXT_DIM)
    q = np.concatenate((a["qpos_before"], a["qpos_after"][-1:]), 0)
    v = np.concatenate((a["qvel_before"], a["qvel_after"][-1:]), 0)
    x = np.concatenate((q, v, ctx), -1).astype(np.float32)
    if q.shape[1] != m.nq or v.shape[1] != m.nv:
        raise ValueError("Reference and rebuilt model dimensions disagree")
    for j in schema["joints"]:
        if j["kind"] == 0 and not np.allclose(
            np.linalg.norm(q[:, j["q"] + 3 : j["q"] + 7], axis=-1), 1, atol=1e-5
        ):
            raise ValueError("Reference contains invalid free-joint quaternions")
    if np.abs(v[0]).max() > 1e-6:
        raise ValueError("Tracker v1 cold-start evaluation requires a zero-speed reference start")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "reference.npz", states=x)
    manifest = {
        "family": FAMILY,
        "source": str(source.resolve()),
        "source_episode": episode,
        "source_data_sha256": digest(path),
        "source_metadata_sha256": digest(source / "run.json"),
        "reference_sha256": digest(output / "reference.npz"),
        "environment": cfg,
        "schema": schema,
        "transitions": n,
        "duration_s": n * schema["dt"],
        "action_supervision": False,
        "state_initialization": "cold qpos/qvel plus recorded controller memory; no exact snapshot claim",
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "environment_mode": "unassisted_road" if unassisted_road else "source_physics",
        "reference_motion_warning": (
            "Goals retain the original stationary-stand states; releasing the frame does not "
            "turn them into a validated rolling-road trajectory. No goal retargeting was applied."
            if unassisted_road and meta["environment"].get("d_stationary_trainer")
            else None
        ),
    }
    write_json(output / "reference.json", manifest)
    return manifest


class Reference(nn.Module):
    def __init__(self, manifest, states, future=25):
        super().__init__()
        if type(future) is not int or future < 1:
            raise ValueError("Future reference count must be positive")
        self.spec = StateSpec(manifest["schema"])
        self.future = future
        self.n = len(states) - 1
        self.dt = manifest["schema"]["dt"]
        x = torch.as_tensor(states, dtype=torch.float32)
        if x.shape != (self.n + 1, self.spec.state_dim) or not torch.isfinite(x).all():
            raise ValueError("Invalid reference states")
        self.register_buffer("x", x)
        physical = self.spec.physical_features(x)
        features = self.spec.features(x)
        # Physical floors for static dimensions, fixed from the reference only.
        self.register_buffer("mean", features.mean(0))
        self.register_buffer("scale", features.std(0, unbiased=False).clamp_min(0.1))
        self.register_buffer("goal_mean", physical.mean(0))
        self.register_buffer("goal_scale", physical.std(0, unbiased=False).clamp_min(0.1))
        with torch.no_grad():
            keypoints, _ = self.spec.kinematics(x[:, : self.spec.nq])
        self.register_buffer("keypoints", keypoints[:, self.spec.key_bodies])
        self.observation_dim = features.shape[-1]
        self.goal_dim = future * (2 * physical.shape[-1] + 1)

    @classmethod
    def load(cls, path, future=25, device="cpu"):
        path = Path(path)
        meta = json.loads((path / "reference.json").read_text())
        if meta["family"] != FAMILY or digest(path / "reference.npz") != meta["reference_sha256"]:
            raise ValueError("Reference family/hash mismatch")
        with np.load(path / "reference.npz", allow_pickle=False) as data:
            ref = cls(meta, data["states"], future).to(device)
        return ref, meta

    def terminal(self, tau):
        return tau >= self.n

    def features(self, x, tau):
        current = self.spec.physical_features(x)
        ids = tau[..., None] + torch.arange(1, self.future + 1, device=x.device)
        valid = ids <= self.n
        goals = self.spec.physical_features(self.x[ids.clamp_max(self.n)])
        g = torch.cat(
            (
                (goals - self.goal_mean) / self.goal_scale,
                (goals - current[..., None, :]) / self.goal_scale,
                valid[..., None].to(x.dtype),
            ),
            -1,
        )
        return (self.spec.features(x) - self.mean) / self.scale, g.flatten(-2)

    def critic_features(self, x, tau):
        obs, goals = self.features(x, tau)
        # Only the value function gets the finite-reference clock.
        return torch.cat((obs, (tau / self.n)[..., None]), -1), goals
