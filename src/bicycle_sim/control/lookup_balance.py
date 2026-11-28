"""Roll feedback and a precomputed contact-pose arm table, with IL legs/waist.

The feedback is the original diagnose_rider controller. The table is rebuilt
on the current no-weld physical model; no old ideal hand connections are used.
There is no online optimization or candidate simulation.
"""

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from bicycle_sim.control.balance_mpc import BalanceMpcSettings, HandlebarIK
from bicycle_sim.rl.pedaling_diffusion import DiffusionController
from bicycle_sim.rl.whole_body import ARM

PROTOCOL = "roll_feedback_arm_lookup_il_v1"


def rolling_start_velocity(model, qpos, speed_mps):
    """Once-only coasting initial state; crank and robot joints remain at rest.

    Both free roots translate together. Wheel spin matches the current tire
    radii; the one-way freewheel allows the rear wheel to overrun a stationary
    crank. No velocity command or motor is applied after this cold start.
    """
    if isinstance(speed_mps, bool) or not math.isfinite(speed_mps) or speed_mps < 0:
        raise ValueError("Initial forward speed must be finite and nonnegative")
    if model.neq:
        raise ValueError("Moving diagnostic requires a released bicycle and rider")
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    body = model.body("bike_frame").id
    joints = [
        j
        for j in range(model.njnt)
        if model.jnt_bodyid[j] == body and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    ]
    if len(joints) != 1:
        raise ValueError("Need one free bicycle root")
    heading = data.xmat[body].reshape(3, 3)[:, 0].copy()
    heading[2] = 0
    heading /= np.linalg.norm(heading)
    translation = speed_mps * heading
    velocity = np.zeros(model.nv)
    frame_v = int(model.jnt_dofadr[joints[0]])
    pelvis_v = int(model.joint("floating_base_joint").dofadr[0])
    velocity[frame_v : frame_v + 3] = translation
    velocity[pelvis_v : pelvis_v + 3] = translation
    wheels = {}
    for side in ("rear", "front"):
        tire = model.geom(f"{side}_wheel_tire")
        if tire.type[0] != mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            raise ValueError(
                "Moving lookup diagnostic is calibrated for the current ellipsoid tires"
            )
        radius = float(max(tire.size[[0, 2]]))
        if radius <= 0:
            raise ValueError("Invalid rolling radius")
        omega = speed_mps / radius
        velocity[int(model.joint(f"{side}_wheel_spin").dofadr[0])] = omega
        wheels[side] = {"radius_m": radius, "angular_speed_rad_s": omega}
    return velocity, {
        "initial_velocity": "all_zero" if speed_mps == 0 else "coasting_vehicle_and_rider",
        "requested_speed_mps": float(speed_mps),
        "translation_world_mps": translation.tolist(),
        "wheel_initialization": wheels,
        "crank_speed_rad_s": 0.0,
        "robot_joint_velocities_rad_s": 0.0,
        "velocity_applied_only_at_cold_reset": True,
    }


@dataclass(frozen=True)
class LookupBalanceSettings:
    roll_gain: float = 3.0
    roll_rate_gain: float = 0.7
    table_points: int = 41
    orientation_scale_m: float = 0.0
    posture_scale: float = 0.002
    ik_max_evaluations: int = 150
    lower_execution_steps: int = 16
    max_table_position_error_m: float = 0.02
    max_table_orientation_error_rad: float = 0.30

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{key} must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if (
            type(self.table_points) is not int
            or self.table_points < 3
            or self.table_points % 2 != 1
        ):
            raise ValueError("Use an odd table size >=3, including zero steer")
        for key in ("ik_max_evaluations", "lower_execution_steps"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in (
            "posture_scale",
            "max_table_position_error_m",
            "max_table_orientation_error_rad",
        ):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")


def build_arm_table(built, cfg, settings):
    """Offline bounded nonlinear IK; runtime only interpolates the saved table."""
    from bicycle_sim.rl.rider_model import model_fingerprint

    m, q0, _, _ = built
    if m.neq:
        raise ValueError("Contact-pose lookup must not use ideal hand/seat/frame constraints")
    ik = HandlebarIK(built, cfg, BalanceMpcSettings())
    physical = m.jnt_range[m.joint("steer").id]
    limit = float(cfg["steering_reference_limit_rad"])
    if not 0 < limit <= min(-physical[0], physical[1]) + 1e-8:
        raise ValueError("Requested steering table exceeds physical joint range")
    angles = np.linspace(-limit, limit, settings.table_points)
    targets = np.empty((settings.table_points, 14))
    position_error = np.empty((settings.table_points, 2))
    orientation_error = np.empty_like(position_error)
    evaluations = np.empty(settings.table_points, dtype=np.int64)
    center = settings.table_points // 2
    # Continue from the center in each direction, avoiding unrelated IK branches.
    order = [center, *range(center + 1, len(angles)), *range(center - 1, -1, -1)]
    d = ik.data
    for index in order:
        d.qpos[:] = q0
        d.qpos[ik.steer_q] = angles[index]
        mujoco.mj_kinematics(m, d)
        grip_R = d.geom_xmat[ik.grips].reshape(2, 3, 3)
        target_p = d.geom_xpos[ik.grips] + np.einsum("sij,sj->si", grip_R, ik.local_position)
        target_R = grip_R @ ik.local_rotation

        def pose_error(x, target_p=target_p, target_R=target_R):
            d.qpos[ik.qids] = x
            mujoco.mj_kinematics(m, d)
            rotation = Rotation.from_matrix(
                target_R @ d.site_xmat[ik.sites].reshape(2, 3, 3).transpose(0, 2, 1)
            ).as_rotvec()
            return target_p - d.site_xpos[ik.sites], rotation

        def residual(x):
            pos, rot = pose_error(x)
            return np.r_[
                pos.ravel(),
                settings.orientation_scale_m * rot.ravel(),
                settings.posture_scale * (x - ik.arm_nominal),
            ]

        start = (
            ik.arm_nominal
            if index == center
            else targets[index - 1 if index > center else index + 1]
        )
        fit = least_squares(
            residual,
            np.clip(start, ik.lower + 1e-9, ik.upper - 1e-9),
            bounds=(ik.lower + 1e-9, ik.upper - 1e-9),
            max_nfev=settings.ik_max_evaluations,
        )
        pos, rot = pose_error(fit.x)
        targets[index] = fit.x
        position_error[index] = np.linalg.norm(pos, axis=-1)
        orientation_error[index] = np.linalg.norm(rot, axis=-1)
        evaluations[index] = fit.nfev
    actions = (targets - ik.arm_nominal) / cfg["arm_offset_limit_rad"]
    passed = bool(
        np.isfinite(actions).all()
        and (abs(actions) <= 1 + 1e-7).all()
        and position_error.max() <= settings.max_table_position_error_m
        and (
            settings.orientation_scale_m == 0
            or orientation_error.max() <= settings.max_table_orientation_error_rad
        )
    )
    table = {
        "angles_rad": angles,
        "arm_targets_rad": targets,
        "arm_actions": actions,
        "position_error_m": position_error,
        "orientation_error_rad": orientation_error,
        "ik_evaluations": evaluations,
    }
    report = {
        "passed": passed,
        "model_fingerprint": model_fingerprint(m),
        "steering_limit_rad": limit,
        "points": len(angles),
        "max_each_hand_position_error_m": position_error.max(0).tolist(),
        "max_each_hand_orientation_error_rad": orientation_error.max(0).tolist(),
        "geometry_only_not_contact_validation": True,
        "ik_objective": "position_only_like_legacy"
        if settings.orientation_scale_m == 0
        else "position_and_orientation",
        "calibration_pose": "current settled no-weld rider; fixed nominal torso for offline IK only",
        "zero_steer_arm_action": actions[center].tolist(),
    }
    if not passed:
        raise ValueError(f"Arm lookup calibration failed: {report}")
    return table, report


class ArmTable:
    def __init__(self, table, device):
        self.angles = torch.as_tensor(table["angles_rad"], dtype=torch.float32, device=device)
        self.actions = torch.as_tensor(table["arm_actions"], dtype=torch.float32, device=device)
        if self.angles.ndim != 1 or self.actions.shape != (len(self.angles), 14):
            raise ValueError("Expected one angle and fourteen arm commands per table row")
        if (
            not torch.isfinite(self.angles).all()
            or not torch.isfinite(self.actions).all()
            or not (self.angles.diff() > 0).all()
        ):
            raise ValueError("Table must be finite and strictly ordered")
        if self.actions.abs().max() > 1 + 1e-6:
            raise ValueError("Table exceeds absolute arm action range")

    def lookup(self, reference):
        reference = reference.clamp(self.angles[0], self.angles[-1]).contiguous()
        right = torch.searchsorted(self.angles, reference).clamp(1, len(self.angles) - 1)
        left = right - 1
        alpha = (reference - self.angles[left]) / (self.angles[right] - self.angles[left])
        return torch.lerp(self.actions[left], self.actions[right], alpha[..., None])


class LookupBalanceController:
    """Every-step feedback replaces ARM only; real observations feed the IL history."""

    def __init__(self, policy, table, settings, *, seed=42):
        self.settings = settings
        self.il = DiffusionController(
            policy, seed=seed, execution_horizon=settings.lower_execution_steps
        )
        self.table = table

    def reset(self):
        self.il.reset()

    @torch.no_grad()
    def action(self, observation, rotation, omega, *, feedback=True):
        nominal = self.il.action(observation)
        roll = torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2])
        raw = -self.settings.roll_gain * roll - self.settings.roll_rate_gain * omega[:, 0]
        reference = raw.clamp(self.table.angles[0], self.table.angles[-1])
        action = nominal.clone()
        if feedback:
            action[:, ARM] = self.table.lookup(reference)
        return action, nominal, reference, raw


def latency_report(times_s, *, dt, execution_steps, update_mask):
    values = np.asarray(times_s, dtype=float)
    updates = np.asarray(update_mask, dtype=bool)
    if values.shape != updates.shape or not len(values):
        raise ValueError("Need a nonempty latency sample and update flag per tick")

    def summary(x):
        return (
            {
                "count": len(x),
                "mean_ms": float(x.mean() * 1000),
                "p95_ms": float(np.percentile(x, 95) * 1000),
                "max_ms": float(x.max() * 1000),
            }
            if len(x)
            else None
        )

    return {
        "scope": "synchronized observation + synchronous IL/lookup compute; excludes physics, file logging and hardware IO",
        "control_period_ms": dt * 1000,
        "il_update_period_ms": dt * execution_steps * 1000,
        "all_ticks": summary(values),
        "il_update_ticks": summary(values[updates]),
        "between_il_update_ticks": summary(values[~updates]),
        "control_deadline_misses": int((values > dt).sum()),
        "control_deadline_miss_fraction": float((values > dt).mean()),
        "all_measured_ticks_within_period": bool((values <= dt).all()),
        "amortized_control_compute_fraction": float(values.sum() / (len(values) * dt)),
        "hard_realtime_guarantee": False,
    }
