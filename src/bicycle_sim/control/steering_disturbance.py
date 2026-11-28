"""Supported-road expert with real-arm steering disturbances and torso-frame IK.

The prescribed steer angle is a target, never a qpos/qvel assignment or a steer
motor. Every CEM world computes its own arm command from its own physical torso.
"""

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
import torch

from bicycle_sim.control.pedaling_mpc import PedalingSamplingMpc

PROTOCOL = "supported_road_arm_disturbance_v1"


@dataclass(frozen=True)
class SteeringDisturbanceSettings:
    amplitude_deg: float = 3.0
    start_s: float = 2.0
    period_s: float = 4.0
    cycles: int = 1
    ik_iterations: int = 4
    ik_damping_m: float = 0.003
    ik_orientation_scale_m: float = 0.015
    ik_posture_scale_m: float = 0.002
    steer_tracking_weight: float = 2.0
    tracking_scale_rad: float = 0.05
    max_tracking_rmse_deg: float = 1.5
    minimum_excursion_fraction: float = 0.5

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("cycles", "ik_iterations"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "period_s",
            "ik_damping_m",
            "ik_posture_scale_m",
            "tracking_scale_rad",
            "max_tracking_rmse_deg",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.amplitude_deg > 20 or not 0 < self.minimum_excursion_fraction <= 1:
            raise ValueError("Use amplitude <=20 degrees and excursion fraction in (0,1]")

    @property
    def end_s(self):
        return self.start_s + self.cycles * self.period_s

    def reference(self, time_s):
        # sin^3 has zero first and second derivatives at each zero crossing.
        # Ending after an integer number of periods returns smoothly to zero.
        phase = 2 * math.pi * (time_s - self.start_s) / self.period_s
        active = (time_s >= self.start_s) & (time_s <= self.end_s)
        return torch.where(active, math.radians(self.amplitude_deg) * phase.sin().pow(3), 0)


def quaternion_matrix(q):
    result = np.zeros(9)
    mujoco.mju_quat2Mat(result, q)
    return result.reshape(3, 3)


def skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*v.shape[:-1], 3, 3)


def rotate_axis(axis, angle):
    K = skew(axis)
    eye = torch.eye(3, device=axis.device, dtype=axis.dtype)
    return eye + angle.sin()[..., None, None] * K + (1 - angle.cos())[..., None, None] * (K @ K)


class TorsoFrameArmIK:
    """Batched bounded IK, calibrated and independently checked against MuJoCo.

    All FK/Jacobians are in torso_link coordinates. Only fourteen arm hinges
    are variables; actual torso/waist/leg states are never modified. Backtracking
    prevents accepting a step that increases the pose/posture objective.
    """

    def __init__(self, built, cfg, settings, device):
        m, q0, ctrl0, maps = built
        self.cfg, self.settings, self.device = cfg, settings, device
        self.torso = m.body("torso_link").id
        self.aids = np.asarray(maps["arm_act"])
        joints = m.actuator_trnid[self.aids, 0].reshape(2, 7)
        bodies = m.jnt_bodyid[joints]
        if np.any(m.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("Arm FK requires seven hinge joints per arm")
        for side in range(2):
            if (
                m.body_parentid[bodies[side, 0]] != self.torso
                or not np.array_equal(m.body_parentid[bodies[side, 1:]], bodies[side, :-1])
                or np.any(m.body_jntnum[bodies[side]] != 1)
            ):
                raise ValueError("Unexpected arm kinematic chain")
        self.sites = [m.site(f"{s}_grasp_reference").id for s in ("left", "right")]
        if not np.array_equal(m.site_bodyid[self.sites], bodies[:, -1]):
            raise ValueError("Grasp sites must be attached to the final wrist bodies")

        def tensor(x):
            return torch.as_tensor(np.array(x), dtype=torch.float32, device=device)

        self.body_pos = tensor(m.body_pos[bodies])
        self.body_rot = tensor([[quaternion_matrix(m.body_quat[b]) for b in row] for row in bodies])
        self.joint_pos = tensor(m.jnt_pos[joints])
        self.axis = tensor(m.jnt_axis[joints])
        self.joint_skew = skew(self.axis)
        self.joint_skew2 = self.joint_skew @ self.joint_skew
        self.q_reference = tensor(m.qpos0[m.jnt_qposadr[joints]])
        self.site_pos = tensor(m.site_pos[self.sites])
        self.site_rot = tensor([quaternion_matrix(m.site_quat[s]) for s in self.sites])
        self.nominal = tensor(ctrl0[self.aids])
        ranges = m.actuator_ctrlrange[self.aids]
        self.lower = tensor(
            np.maximum(
                np.maximum(ranges[:, 0], m.jnt_range[joints.ravel(), 0]),
                ctrl0[self.aids] - cfg["arm_offset_limit_rad"],
            )
        )
        self.upper = tensor(
            np.minimum(
                np.minimum(ranges[:, 1], m.jnt_range[joints.ravel(), 1]),
                ctrl0[self.aids] + cfg["arm_offset_limit_rad"],
            )
        )
        self.grips = [m.geom(f"{s}_grip_surface").id for s in ("left", "right")]
        d = mujoco.MjData(m)
        d.qpos[:] = q0
        mujoco.mj_kinematics(m, d)
        grip_R = d.geom_xmat[self.grips].reshape(2, 3, 3)
        self.local_position = tensor(
            np.einsum("sji,sj->si", grip_R, d.site_xpos[self.sites] - d.geom_xpos[self.grips])
        )
        self.local_rotation = tensor(
            grip_R.transpose(0, 2, 1) @ d.site_xmat[self.sites].reshape(2, 3, 3)
        )
        self.steer_joint = m.joint("steer").id
        self.steer_body = int(m.jnt_bodyid[self.steer_joint])
        self.steer_q = int(m.jnt_qposadr[self.steer_joint])
        self.steer_position = tensor(m.jnt_pos[self.steer_joint])
        self.steer_axis = tensor(m.jnt_axis[self.steer_joint])
        self.eye = torch.eye(3, device=device)
        self.eye7 = torch.eye(7, device=device)

    def forward(self, q):
        angles = q.reshape(-1, 2, 7) - self.q_reference
        count = len(q)
        R = self.eye.expand(count, 2, 3, 3)
        p = torch.zeros(count, 2, 3, device=q.device, dtype=q.dtype)
        axes, anchors = [], []
        for j in range(7):
            home_R = R @ self.body_rot[:, j]
            origin = p + (R @ self.body_pos[:, j, :, None]).squeeze(-1)
            anchor = origin + (home_R @ self.joint_pos[:, j, :, None]).squeeze(-1)
            axes.append((home_R @ self.axis[:, j, :, None]).squeeze(-1))
            anchors.append(anchor)
            angle = angles[..., j, None, None]
            rotation = (
                self.eye
                + angle.sin() * self.joint_skew[:, j]
                + (1 - angle.cos()) * self.joint_skew2[:, j]
            )
            R = home_R @ rotation
            p = anchor - (R @ self.joint_pos[:, j, :, None]).squeeze(-1)
        site = p + (R @ self.site_pos[..., None]).squeeze(-1)
        axes, anchors = torch.stack(axes, -2), torch.stack(anchors, -2)
        Jp = torch.cross(axes, site[..., None, :] - anchors, dim=-1).transpose(-1, -2)
        return site, R @ self.site_rot, Jp, axes.transpose(-1, -2)

    def target(self, env, steer):
        data = env.sim.data
        torso_R = data.xmat[:, self.torso].reshape(-1, 3, 3)
        torso_p = data.xpos[:, self.torso]
        steer_R = data.xmat[:, self.steer_body].reshape(-1, 3, 3)
        center = data.xpos[:, self.steer_body] + (steer_R @ self.steer_position[:, None]).squeeze(
            -1
        )
        axis = (steer_R @ self.steer_axis[:, None]).squeeze(-1)
        turn = rotate_axis(axis, steer - env.q[:, self.steer_q])
        grip_R = data.geom_xmat[:, self.grips].reshape(-1, 2, 3, 3)
        point = data.geom_xpos[:, self.grips] + (grip_R @ self.local_position[..., None]).squeeze(
            -1
        )
        point = center[:, None] + (turn[:, None] @ (point - center[:, None])[..., None]).squeeze(-1)
        target_p = (
            torso_R.transpose(-1, -2)[:, None] @ (point - torso_p[:, None])[..., None]
        ).squeeze(-1)
        target_R = torso_R.transpose(-1, -2)[:, None] @ turn[:, None] @ grip_R @ self.local_rotation
        return target_p, target_R

    def solve(self, env, steer):
        s = self.settings
        previous = self.nominal + env.offset
        delta = self.cfg["arm_target_rate_rad_s"] * env.dt
        lower = torch.maximum(self.lower, previous - delta).reshape(-1, 2, 7)
        upper = torch.minimum(self.upper, previous + delta).reshape(-1, 2, 7)
        prior = previous.reshape(-1, 2, 7)
        q = prior.clamp(lower, upper)
        target_p, target_R = self.target(env, steer)

        def residual(candidate):
            p, R, Jp, Jr = self.forward(candidate)
            # Spatial rotation error in torso coordinates, well behaved near
            # the small prescribed turn; zero at matching orientations.
            rotation_error = 0.5 * torch.cross(R, target_R, dim=-2).sum(-1)
            error = torch.cat((target_p - p, s.ik_orientation_scale_m * rotation_error), -1)
            objective = error.square().sum(-1) + s.ik_posture_scale_m**2 * (
                candidate - prior
            ).square().sum(-1)
            return error, objective, Jp, Jr

        for _ in range(s.ik_iterations):
            error, cost, Jp, Jr = residual(q)
            J = torch.cat((Jp, s.ik_orientation_scale_m * Jr), -2)
            lhs = (
                J.transpose(-1, -2) @ J + (s.ik_damping_m**2 + s.ik_posture_scale_m**2) * self.eye7
            )
            rhs = (J.transpose(-1, -2) @ error[..., None]).squeeze(-1) + s.ik_posture_scale_m**2 * (
                prior - q
            )
            update = torch.linalg.solve(lhs, rhs[..., None]).squeeze(-1)
            best, best_cost = q, cost
            for alpha in (1.0, 0.5, 0.25):
                proposal = (q + alpha * update).clamp(lower, upper)
                _, proposal_cost, _, _ = residual(proposal)
                improves = proposal_cost < best_cost
                best = torch.where(improves[..., None], proposal, best)
                best_cost = torch.minimum(best_cost, proposal_cost)
            q = best
        error, objective, _, _ = residual(q)
        actions = ((q.reshape(-1, 14) - self.nominal) / self.cfg["arm_offset_limit_rad"]).clamp(
            -1, 1
        )
        return actions, {
            "desired_steer_rad": steer.clone(),
            "arm_ik_position_error_m": error[..., :3].norm(dim=-1),
            "arm_ik_objective_m2": objective,
        }


class SteeringDisturbanceMpc(PedalingSamplingMpc):
    def __init__(self, execution, rollout, built, settings, disturbance, **kwargs):
        super().__init__(execution, rollout, settings, **kwargs)
        self.disturbance = disturbance
        self.arm_ik = TorsoFrameArmIK(built, execution.cfg, disturbance, execution.device)
        # Arm commands are imposed by the same feedback IK in every physical
        # world, so CEM must not pretend to search the overwritten channels.
        self.noise[:, :14] = 0
        self._clone_probe_arm_action = None
        self.reset_feedback()

    def reset_feedback(self):
        from bicycle_sim.control.arm_compliance import HandHandlebarMonitor

        self.hand_monitor = HandHandlebarMonitor(self.execution)
        # Paired cases must use the cold-start posture, not the preceding
        # trajectory's final pelvis offset as their planning reference.
        self.rollout._planning_body_offset = (
            self.execution.sim.data.xpos[0, self.execution.pelvis_body]
            - self.execution.sim.data.geom_xpos[0, self.execution.seat_geom]
        ).clone()
        rotation = self.execution.sim.data.xmat[0, self.execution.frame].reshape(3, 3)
        self.rollout._planning_body_offset_frame = (
            rotation.T @ self.rollout._planning_body_offset
        ).clone()
        self.rollout._planning_initial_vehicle_speed = self.execution.state()[1][0, 0].clone()
        self.execution._steering_disturbance_diagnostics = {
            "arm_ik_position_error_m": torch.zeros(1, 2, device=self.execution.device),
            "arm_ik_objective_m2": torch.zeros(1, 2, device=self.execution.device),
        }

    def execute(self, action, *, substep_callback=None):
        self.hand_monitor.begin_step()

        def sample(current, speed):
            self.hand_monitor.sample_gpu(current)
            if substep_callback is not None:
                substep_callback(current, speed)

        return super().execute(action, substep_callback=sample)

    def extra_execution_fields(self):
        env = self.execution
        times = (env.length[:, None].float() + torch.arange(64, device=env.device)) * env.dt
        return {
            **self.hand_monitor.metrics(env),
            **env._steering_disturbance_diagnostics,
            "desired_steer_rad": self.disturbance.reference(env.length.float() * env.dt),
            "actual_steer_rad": env.q[:, env.steer_q].clone(),
            "steering_reference_future_rad": self.disturbance.reference(times),
        }

    def check_clone_consistency(self):
        if str(self.execution.device).startswith("cuda"):
            # Probe state copies under identical OPEN-LOOP controls. Repeating
            # a feedback trajectory in nondeterministic contact physics can
            # legitimately produce different subsequent IK commands. Keep the
            # original hard control-identity check, rather than relaxing it.
            reference = self.disturbance.reference(
                (self.execution.length.float() + 1) * self.execution.dt
            )
            self._clone_probe_arm_action = self.arm_ik.solve(self.execution, reference)[0].clone()
            try:
                return super().check_clone_consistency()
            finally:
                self._clone_probe_arm_action = None
                self.last_clone_check["arm_probe"] = (
                    "fixed first IK command; feedback resumes after clone check"
                )
        # Explicit CPU check; never masquerades as the GPU preflight.
        from bicycle_sim.control.pedaling_mpc import hold_actions
        from bicycle_sim.control.pedaling_snapshot import integration_state

        before = integration_state(self.execution, "native")
        observed = self.execution.observe().clone()
        self.clone.capture()
        self.clone.restore()
        self.rollout.update_finger_contacts()
        maximum = 0.0
        for data in self.rollout.data:
            state = np.zeros_like(before)
            mujoco.mj_getState(
                self.rollout.m, data, state, int(mujoco.mjtState.mjSTATE_INTEGRATION)
            )
            maximum = max(maximum, float(abs(before - state).max()))
        obs_error = float(abs(self.rollout.observe() - observed).max())
        actions = (
            hold_actions(self.execution)
            .expand(self.settings.candidates, min(4, self.settings.horizon_steps), -1)
            .clone()
        )
        self.evaluate(actions)
        first = self.last_evaluation["raw_cost"].clone()
        self.evaluate(actions)
        repeated = float(abs(first - self.last_evaluation["raw_cost"]).max())
        unchanged = np.array_equal(
            before, integration_state(self.execution, "native")
        ) and torch.equal(observed, self.execution.observe())
        passed = (
            maximum == 0 and obs_error <= 2e-5 and unchanged and bool(torch.isfinite(first).all())
        )
        self.last_clone_check = {
            "passed": passed,
            "native_diagnostic_only": True,
            "execution_unchanged": unchanged,
            "integration_state_max_error": maximum,
            "observation_max_error": obs_error,
            "repeated_raw_cost_max_error": repeated,
        }
        if not passed:
            raise RuntimeError(f"Native clone consistency failed: {self.last_clone_check}")
        return self.last_clone_check

    def _verify_restored_clone(self):
        super()._verify_restored_clone()
        if self._clone_probe_arm_action is not None:
            # Also check the genuine feedback mapping on the restored initial
            # state, before freezing the short open-loop repeatability probe.
            reference = self.disturbance.reference(
                (self.rollout.length.float() + 1) * self.rollout.dt
            )
            arm, _ = self.arm_ik.solve(self.rollout, reference)
            error = float(abs(arm - self._clone_probe_arm_action).max())
            self.last_clone_check["initial_arm_ik_max_action_error"] = max(
                error, self.last_clone_check.get("initial_arm_ik_max_action_error", 0)
            )
            if not math.isfinite(error) or error > 1e-4:
                self.last_clone_check["failure_reason"] = "initial_feedback_arm_mapping_mismatch"
                raise RuntimeError(
                    f"Initial torso-frame IK mapping differs in restored worlds: {error}"
                )

    def action_for_environment(self, env, search_action):
        action = super().action_for_environment(env, search_action)
        reference = self.disturbance.reference((env.length.float() + 1) * env.dt)
        if self._clone_probe_arm_action is None:
            arm, diagnostics = self.arm_ik.solve(env, reference)
        else:
            arm = self._clone_probe_arm_action.expand(env.num_envs, -1)
            diagnostics = {"desired_steer_rad": reference.clone()}
        action = action.clone()
        action[:, :14] = arm
        env._steering_disturbance_diagnostics = diagnostics
        return action

    def extra_rate_cost_terms(self, env, info, executed):
        reference = env._steering_disturbance_diagnostics["desired_steer_rad"]
        error = env.q[:, env.steer_q] - reference
        rotation = env.sim.data.xmat[:, env.frame].reshape(-1, 3, 3)
        pelvis = env.sim.data.xpos[:, env.pelvis_body] - env.sim.data.geom_xpos[:, env.seat_geom]
        relative = (rotation.transpose(-1, -2) @ pelvis[..., None]).squeeze(-1)
        body_error = (relative - env._planning_body_offset_frame).norm(dim=-1)
        ramp = (env.length.float() * env.dt / self.settings.vehicle_startup_ramp_s).clamp(0, 1)
        target_speed = env._planning_initial_vehicle_speed + ramp * (
            self.settings.target_vehicle_speed_mps - env._planning_initial_vehicle_speed
        )
        velocity = env.state()[1][:, 0]
        return {
            # Same posture weight/scale, now relative to the moving bicycle;
            # rigid whole-vehicle yaw is not an unintended posture penalty.
            "body": self.settings.body_weight * (body_error / 0.08).square().clamp_max(16),
            "vehicle_speed": self.settings.vehicle_speed_weight
            * ((velocity - target_speed) / self.settings.target_vehicle_speed_mps)
            .square()
            .clamp_max(16),
            "steer_tracking": self.disturbance.steer_tracking_weight
            * (error / self.disturbance.tracking_scale_rad).square().clamp_max(16),
        }


def qualify_disturbance(
    rows, settings, disturbance, cfg, dt, steps, *, error=None, gpu=True, smoke=False
):
    """Short screening and full demonstrations are explicitly different outputs."""
    from dataclasses import replace

    from bicycle_sim.control.supported_road_collection import qualify_road

    seconds = steps * dt
    full = abs(seconds - 20) < 1e-6 and not smoke
    screening = replace(settings, min_demo_seconds=seconds, min_demo_net_turns=8.0 if full else 2.0)
    result = qualify_road(rows, screening, cfg, dt, steps, error=error, gpu=gpu)
    times = (np.arange(len(rows)) + 1) * dt
    active = (times >= disturbance.start_s) & (times <= disturbance.end_s)
    actual = np.array([r["actual_steer_rad"] for r in rows])
    desired = np.array([r["desired_steer_rad"] for r in rows])
    selected = active if disturbance.amplitude_deg else np.ones(len(rows), dtype=bool)
    rmse = (
        float(np.degrees(np.sqrt(np.mean((actual[selected] - desired[selected]) ** 2))))
        if selected.any()
        else None
    )
    positive = float(np.degrees(actual[active].max())) if active.any() else None
    negative = float(np.degrees(actual[active].min())) if active.any() else None
    gates = {
        "steering_rmse": rmse is not None and rmse <= disturbance.max_tracking_rmse_deg,
        "script_completed": not disturbance.amplitude_deg or seconds >= disturbance.end_s - 1e-6,
        "positive_steer_excursion": not disturbance.amplitude_deg
        or (
            positive is not None
            and positive >= disturbance.minimum_excursion_fraction * disturbance.amplitude_deg
        ),
        "negative_steer_excursion": not disturbance.amplitude_deg
        or (
            negative is not None
            and negative <= -disturbance.minimum_excursion_fraction * disturbance.amplitude_deg
        ),
        "not_smoke": not smoke,
    }
    failed = sorted(set(result["failed_gates"] + [k for k, v in gates.items() if not v]))
    return result | {
        "protocol": PROTOCOL,
        "qualified_demonstration": full and not failed,
        "screen_passed": not failed,
        "diagnostic_screen_passed_except_gpu": not [k for k in failed if k != "gpu_physics"],
        "failed_gates": failed,
        "data_usable_for_il": full and not failed,
        "stage": "full_20s_collection" if full else "short_screen_only",
        "steering": {
            "target_amplitude_deg": disturbance.amplitude_deg,
            "observed_positive_peak_deg": positive,
            "observed_negative_peak_deg": negative,
            "tracking_rmse_deg": rmse,
            "maximum_tracking_rmse_deg": disturbance.max_tracking_rmse_deg,
            "minimum_excursion_fraction": disturbance.minimum_excursion_fraction,
            "gates": gates,
        },
    }
