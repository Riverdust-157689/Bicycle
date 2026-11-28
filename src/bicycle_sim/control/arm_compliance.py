"""Opt-in arm servo experiment and signed hand/handlebar contact diagnostics.

Joint torque limits are not Cartesian contact-force limits. Finger servos and
all non-arm actuators retain their original parameters. No external wrench is
injected, and this is not a virtual spring between the hand and the handlebar.
"""

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
import torch


@dataclass(frozen=True)
class ArmServoSettings:
    proximal_kp_Nm_rad: float = 150.0
    wrist_kp_Nm_rad: float = 50.0
    proximal_torque_limit_Nm: float = 12.0
    wrist_torque_limit_Nm: float = 2.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{key} must be numeric")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")


def apply_arm_servo_settings(model, maps, settings):
    """After reference validation, before simulation construction; arms only.

    Scale viscous feedback by sqrt(kp_new / kp_old), retaining the original
    nominal damping ratio approximation. Joint and actuator force limits both
    remain active. No re-settling or claim of a validated new equilibrium.
    """
    ids = np.asarray(maps["arm_act"], dtype=int)
    joints = model.actuator_trnid[ids, 0]
    gear = np.zeros((14, 6))
    gear[:, 0] = 1
    if ids.shape != (14,) or not np.array_equal(model.actuator_gear[ids], gear):
        raise ValueError("Arm experiment requires fourteen unit-gear joint servos")
    if (
        np.any(model.actuator_trntype[ids] != mujoco.mjtTrn.mjTRN_JOINT)
        or np.any(model.actuator_gaintype[ids] != mujoco.mjtGain.mjGAIN_FIXED)
        or np.any(model.actuator_biastype[ids] != mujoco.mjtBias.mjBIAS_AFFINE)
        or np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE)
    ):
        raise ValueError("Arm experiment supports hinge position servos only")
    if any(np.count_nonzero(model.actuator_trnid[:, 0] == joint) != 1 for joint in joints):
        raise ValueError("Arm torque reporting requires one actuator per joint")
    old_kp = model.actuator_gainprm[ids, 0].copy()
    old_kd = -model.actuator_biasprm[ids, 2].copy()
    if (
        np.any(old_kp <= 0)
        or not np.array_equal(model.actuator_biasprm[ids, 1], -old_kp)
        or np.any(model.actuator_biasprm[ids, 0] != 0)
    ):
        raise ValueError("Expected kp*(target-q)-kd*qvel arm actuators")
    wrist = np.tile(np.arange(7) >= 4, 2)
    kp = np.where(wrist, settings.wrist_kp_Nm_rad, settings.proximal_kp_Nm_rad)
    kd = old_kd * np.sqrt(kp / old_kp)
    cap = np.where(wrist, settings.wrist_torque_limit_Nm, settings.proximal_torque_limit_Nm)
    if np.any(kp > old_kp + 1e-9):
        raise ValueError("This soft-arm experiment must not increase position stiffness")
    for index, joint in enumerate(joints):
        if model.jnt_actfrclimited[joint]:
            cap[index] = min(cap[index], *abs(model.jnt_actfrcrange[joint]))
        if model.actuator_forcelimited[ids[index]]:
            cap[index] = min(cap[index], *abs(model.actuator_forcerange[ids[index]]))
    model.actuator_gainprm[ids, 0] = kp
    model.actuator_biasprm[ids, 1] = -kp
    model.actuator_biasprm[ids, 2] = -kd
    for index, (actuator, joint) in enumerate(zip(ids, joints, strict=True)):
        # Keep original force-limit parameters where the existing joint cap
        # already enforces exactly the requested limit (wrist-only ablation).
        joint_cap = (
            min(abs(model.jnt_actfrcrange[joint])) if model.jnt_actfrclimited[joint] else np.inf
        )
        if cap[index] < joint_cap or model.actuator_forcelimited[actuator]:
            model.actuator_forcelimited[actuator] = 1
            model.actuator_forcerange[actuator] = (-cap[index], cap[index])
    return {
        "settings": asdict(settings),
        "actuator_names": [model.actuator(int(a)).name for a in ids],
        "original_kp_Nm_rad": old_kp.tolist(),
        "kp_Nm_rad": kp.tolist(),
        "original_kd_Nm_s_rad": old_kd.tolist(),
        "kd_Nm_s_rad": kd.tolist(),
        "effective_torque_limit_Nm": cap.tolist(),
        "damping_rule": "original_kd * sqrt(new_kp / original_kp)",
        "finger_leg_waist_parameters_changed": False,
        "cartesian_force_limit_guaranteed": False,
        "initial_pose": "original accepted reference; not re-settled under new gains",
    }


def hand_contact_wrenches(
    geom, frame, position, force, slots, valid, hand_side, grips, wrist_position, worlds
):
    """Sum solved contact forces ON each hand, moment about its wrist origin.

    Force is on geom2 in MuJoCo's contact frame. Signed world vectors allow
    opposing finger squeeze forces to cancel; summed normal loads do not.
    Only hand-subtree versus either grip-surface contacts are included.
    """
    result = torch.zeros(worlds, 2, 6, device=force.device, dtype=force.dtype)
    normal = torch.zeros(worlds, 2, device=force.device, dtype=force.dtype)
    world_force = (frame.transpose(-1, -2) @ force[:, :3, None]).squeeze(-1)
    world_moment = (frame.transpose(-1, -2) @ force[:, 3:, None]).squeeze(-1)
    for side in range(2):
        second = hand_side[geom[:, 1].clamp(0, len(hand_side) - 1)] == side
        first = hand_side[geom[:, 0].clamp(0, len(hand_side) - 1)] == side
        grip_first = (geom[:, 0, None] == grips).any(-1)
        grip_second = (geom[:, 1, None] == grips).any(-1)
        mask = valid & ((second & grip_first) | (first & grip_second))
        sign = torch.where(second, 1.0, -1.0)[:, None]
        f = world_force * sign
        moment = world_moment * sign + torch.cross(
            position - wrist_position[slots, side], f, dim=-1
        )
        wrench = torch.cat((f, moment), -1)
        result[:, side].index_add_(0, slots, torch.where(mask[:, None], wrench, 0))
        normal[:, side].scatter_add_(0, slots, torch.where(mask, force[:, 0].clamp_min(0), 0))
    return result, normal


class HandHandlebarMonitor:
    """Substep-resolved grip loads, applied arm torques and body displacement."""

    def __init__(self, env):
        m = env.m
        sides = np.full(m.ngeom, -1, dtype=int)
        self.wrists = [m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")]
        for geom in range(m.ngeom):
            body = int(m.geom_bodyid[geom])
            while body:
                if body in self.wrists:
                    sides[geom] = self.wrists.index(body)
                    break
                body = int(m.body_parentid[body])
        self.hand_side = torch.as_tensor(sides, device=env.device)
        self.grips = torch.as_tensor(env.grips, device=env.device)
        self.aids = env.maps["arm_act"]
        joints = m.actuator_trnid[self.aids.cpu().numpy(), 0]
        limits = np.full((14, 2), (-np.inf, np.inf))
        for index, joint in enumerate(joints):
            if m.jnt_actfrclimited[joint]:
                limits[index] = m.jnt_actfrcrange[joint]
        self.joint_limits = torch.as_tensor(limits, dtype=torch.float32, device=env.device)
        self.torso = m.body("torso_link").id
        self.initial_relative = self.body_relative(env).clone()
        self.initial_angles = self.body_angles(env).clone()
        self.worlds, self.device = env.num_envs, env.device
        self.begin_step()

    def body_relative(self, env):
        R = env.sim.data.xmat[:, env.frame].reshape(-1, 3, 3)
        positions = env.sim.data.xpos[:, [env.pelvis_body, self.torso]]
        return (
            R.transpose(-1, -2)[:, None]
            @ (positions - env.sim.data.xpos[:, env.frame, None])[..., None]
        ).squeeze(-1)

    def begin_step(self):
        self.elapsed = 0.0
        self.impulse = torch.zeros(self.worlds, 2, 6, device=self.device)
        self.normal_impulse = torch.zeros(self.worlds, 2, device=self.device)
        self.peak_force = torch.zeros_like(self.normal_impulse)
        self.peak_moment = torch.zeros_like(self.normal_impulse)
        self.peak_torque = torch.zeros(self.worlds, 14, device=self.device)

    def body_angles(self, env):
        R = env.sim.data.xmat[:, env.frame].reshape(-1, 3, 3)
        body_R = env.sim.data.xmat[:, [env.pelvis_body, self.torso]].reshape(-1, 2, 3, 3)
        relative = R.transpose(-1, -2)[:, None] @ body_R
        return torch.stack(
            (
                torch.atan2(relative[..., 1, 0], relative[..., 0, 0]),
                torch.asin((-relative[..., 2, 0]).clamp(-1, 1)),
                torch.atan2(relative[..., 2, 1], relative[..., 2, 2]),
            ),
            -1,
        )

    def sample_gpu(self, env):
        # PedalingContactMonitor must already have queried the same solved forces.
        contact = env.sim.data.contact
        geom, world = contact.geom[:].long(), contact.worldid[:].long()
        slots = world.clamp(0, self.worlds - 1)
        valid = (env._contact_slots < env.sim.data.nacon[0]) & (world >= 0) & (world < self.worlds)
        wrench, normal = hand_contact_wrenches(
            geom,
            contact.frame[:].reshape(-1, 3, 3),
            contact.pos[:],
            env._forces,
            slots,
            valid,
            self.hand_side,
            self.grips,
            env.sim.data.xpos[:, self.wrists],
            self.worlds,
        )
        dt = env.m.opt.timestep
        self.impulse += wrench * dt
        self.normal_impulse += normal * dt
        self.peak_force = torch.maximum(self.peak_force, wrench[..., :3].norm(dim=-1))
        self.peak_moment = torch.maximum(self.peak_moment, wrench[..., 3:].norm(dim=-1))
        # Unit-gear, one actuator per arm joint; MuJoCo's joint-level clamping
        # happens after actuator_force, so clamp again for honest torque reporting.
        torque = env.sim.data.actuator_force[:, self.aids].clamp(
            self.joint_limits[:, 0], self.joint_limits[:, 1]
        )
        self.peak_torque = torch.maximum(self.peak_torque, torque.abs())
        self.elapsed += dt

    def metrics(self, env):
        wrench = self.impulse / max(self.elapsed, 1e-12)
        R = env.sim.data.xmat[:, env.frame].reshape(-1, 3, 3)
        angle_delta = self.body_angles(env) - self.initial_angles
        return {
            "hand_mean_force_on_hand_world_N": wrench[..., :3].clone(),
            "hand_mean_force_on_hand_frame_N": (
                R.transpose(-1, -2)[:, None] @ wrench[..., :3, None]
            ).squeeze(-1),
            "hand_mean_moment_about_wrist_world_Nm": wrench[..., 3:].clone(),
            "hand_peak_net_force_N": self.peak_force.clone(),
            "hand_peak_net_moment_Nm": self.peak_moment.clone(),
            "hand_mean_summed_normal_N": self.normal_impulse / max(self.elapsed, 1e-12),
            "arm_peak_applied_joint_torque_Nm": self.peak_torque.clone(),
            "pelvis_torso_displacement_in_frame_m": self.body_relative(env) - self.initial_relative,
            "pelvis_torso_relative_yaw_pitch_roll_change_rad": torch.atan2(
                angle_delta.sin(), angle_delta.cos()
            ),
        }


def summarize_arm_diagnostics(rows):
    if not rows:
        return None
    force = np.array([r["hand_mean_force_on_hand_frame_N"] for r in rows])
    displacement = np.array([r["pelvis_torso_displacement_in_frame_m"] for r in rows])
    angles = np.array([r["pelvis_torso_relative_yaw_pitch_roll_change_rad"] for r in rows])
    return {
        "force_definition": "solved net grip force ON each hand; world/frame axes; N",
        "wrist_moment_definition": "grip contact moment about wrist origin; excludes hand inertia/gravity",
        "each_hand_peak_net_force_N": np.max(
            [r["hand_peak_net_force_N"] for r in rows], 0
        ).tolist(),
        "each_hand_p95_step_mean_net_force_N": np.percentile(
            np.linalg.norm(force, axis=-1), 95, axis=0
        ).tolist(),
        "each_hand_mean_abs_frame_forward_force_N": abs(force[..., 0]).mean(0).tolist(),
        "each_hand_mean_abs_frame_up_force_N": abs(force[..., 2]).mean(0).tolist(),
        "each_hand_peak_net_moment_Nm": np.max(
            [r["hand_peak_net_moment_Nm"] for r in rows], 0
        ).tolist(),
        "each_arm_joint_peak_applied_torque_Nm": np.max(
            [r["arm_peak_applied_joint_torque_Nm"] for r in rows], 0
        ).tolist(),
        "pelvis_torso_max_abs_frame_forward_displacement_m": abs(displacement[..., 0])
        .max(0)
        .tolist(),
        "pelvis_torso_max_abs_frame_up_displacement_m": abs(displacement[..., 2]).max(0).tolist(),
        "pelvis_torso_max_abs_relative_yaw_pitch_roll_change_deg": np.degrees(
            abs(angles).max(0)
        ).tolist(),
        "cartesian_force_limit_guaranteed": False,
    }
