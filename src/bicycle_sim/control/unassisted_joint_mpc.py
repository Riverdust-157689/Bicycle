"""Zero-aid whole-body expert: phase-conditioned motion prior + joint CEM.

The supported demonstration is only a motion proposal. Every new label comes
from zero-aid physical execution; no IL actor or prescribed steering script.
"""

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from bicycle_sim.control.arm_compliance import HandHandlebarMonitor
from bicycle_sim.control.balance_mpc import hard_contact_failure
from bicycle_sim.control.body_posture import (
    PostureRecoveryMonitor,
    RiderPostureReference,
    summarize_body_posture,
    summarize_posture_recovery,
)
from bicycle_sim.control.pedaling_mpc import PedalingSamplingMpc, expand_knots
from bicycle_sim.control.steering_disturbance import SteeringDisturbanceSettings, TorsoFrameArmIK
from bicycle_sim.rl.pedaling_mixed import digest

PROTOCOL = "unassisted_joint_expert_cem_v1"
PARAMETERS = 18  # steer, phase lead, cadence, 12 leg corrections, 3 waist corrections


@dataclass(frozen=True)
class JointBalanceSettings:
    steer_rate_rad_s: float = 1.5
    steer_std_rad: float = 0.16
    phase_lead_rad: float = 0.06
    phase_lead_range_rad: float = 0.12
    cadence_fraction_range: float = 0.4
    leg_correction_limit_rad: float = 0.15
    leg_correction_std_rad: float = 0.035
    waist_correction_limit_rad: float = 0.08
    waist_correction_std_rad: float = 0.025
    roll_weight: float = 30.0
    roll_rate_weight: float = 3.0
    terminal_weight: float = 15.0
    terminal_lookahead_s: float = 0.3
    steer_tracking_weight: float = 0.5
    seed_roll_gain: float = 3.0
    seed_roll_rate_gain: float = 0.7
    body_lean_weight: float = 0.0
    body_lateral_weight: float = 0.0
    terminal_body_weight: float = 0.0
    body_lean_scale_rad: float = math.radians(5)
    body_lateral_scale_m: float = 0.03
    body_recovery_weight: float = 0.0
    body_lean_tolerance_rad: float = math.radians(5)
    body_yaw_tolerance_rad: float = math.radians(10)
    body_yaw_scale_rad: float = math.radians(10)
    body_recovery_grace_s: float = 0.75
    body_recovery_ramp_s: float = 0.75
    body_recovery_max_gain: float = 4.0
    body_recovery_reset_fraction: float = 0.6
    body_recovery_settle_s: float = 0.15

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in (
            "steer_rate_rad_s",
            "steer_std_rad",
            "phase_lead_range_rad",
            "leg_correction_limit_rad",
            "leg_correction_std_rad",
            "waist_correction_limit_rad",
            "waist_correction_std_rad",
            "body_lean_scale_rad",
            "body_lateral_scale_m",
            "body_lean_tolerance_rad",
            "body_yaw_tolerance_rad",
            "body_yaw_scale_rad",
            "body_recovery_ramp_s",
            "body_recovery_max_gain",
            "body_recovery_settle_s",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 < self.cadence_fraction_range < 1:
            raise ValueError("Cadence variation must stay in (0,1)")
        if not 0 < self.body_recovery_reset_fraction <= 1:
            raise ValueError("Body recovery reset fraction must stay in (0,1]")
        if self.body_lean_tolerance_rad >= math.pi or self.body_yaw_tolerance_rad >= math.pi:
            raise ValueError("Body angle tolerances must be smaller than pi")


class CollectedMotionPrior:
    """Interpolation of physical joint TARGETS, conditioned on crank phase.

    Keep the recorded startup cycle. Repeat the final complete cycle thereafter,
    removing its endpoint drift and smoothly joining it to the startup cycle.
    This is a proposal, not a replay or a claim of dynamic periodicity.
    """

    def __init__(self, source, device="cpu"):
        source = Path(source)
        metadata = json.loads((source / "run.json").read_text())
        result = json.loads((source / "results.json").read_text())
        if (
            metadata.get("backend") != "mjlab/MuJoCo-Warp"
            or result.get("error") is not None
            or not (result.get("screen_passed") or result.get("qualified_demonstration"))
        ):
            raise ValueError(
                "Motion reference must come from a successful previously collected GPU trajectory"
            )
        with np.load(source / "demonstrations.npz") as data:
            phase = np.r_[data["crank_before_rad"][0], data["crank_after_rad"]].astype(float)
            values = np.r_[
                np.r_[data["leg_target_before"][0], np.zeros(9)][None],
                np.c_[
                    data["leg_target_after"], data["actions"][:, 14:20], data["actions"][:, 32:35]
                ],
            ]
            initial_q = data["qpos_before"][0].copy()
            self.rows = len(data["actions"])
        if (
            not np.isfinite(phase).all()
            or not np.isfinite(values).all()
            or np.any(np.diff(phase) <= 0)
        ):
            raise ValueError("Recorded motion phases/targets must be finite and strictly forward")
        phase -= phase[0]
        cycles = math.floor(phase[-1] / (2 * math.pi))
        if cycles < 2:
            raise ValueError("Collected motion reference needs at least two complete crank turns")
        cycle_start = (cycles - 1) * 2 * math.pi
        grid = np.linspace(0, 2 * math.pi, 129)
        cycle = np.stack(
            [np.interp(cycle_start + grid, phase, values[:, i]) for i in range(21)], -1
        )
        cycle -= (grid / (2 * math.pi))[:, None] * (cycle[-1] - cycle[0])
        first_end = np.array([np.interp(2 * math.pi, phase, values[:, i]) for i in range(21)])
        self.phase = torch.as_tensor(phase, dtype=torch.float32, device=device)
        self.values = torch.as_tensor(values, dtype=torch.float32, device=device)
        self.grid = torch.as_tensor(grid, dtype=torch.float32, device=device)
        self.cycle = torch.as_tensor(cycle, dtype=torch.float32, device=device)
        self.join = torch.as_tensor(first_end - cycle[0], dtype=torch.float32, device=device)
        self.initial_q = initial_q
        self.environment = metadata["environment"]
        self.metadata = {
            "source": str(source.resolve()),
            "sha256": digest(source / "demonstrations.npz"),
            "rows": self.rows,
            "source_result": result,
            "reference": "recorded startup cycle, then closed last complete cycle with phase join",
            "cycle_start_rad": cycle_start,
            "phase_conditioned_not_time_replay": True,
            "role": "previously collected motion used as a bounded search reference, not new labels",
        }

    @staticmethod
    def interpolate(x, knots, values):
        x = x.contiguous().clamp(knots[0], knots[-1])
        right = torch.searchsorted(knots, x).clamp(1, len(knots) - 1)
        left = right - 1
        weight = (x - knots[left]) / (knots[right] - knots[left])
        return torch.lerp(values[left], values[right], weight[..., None])

    def sample(self, phase):
        phase = phase.clamp_min(0)
        startup = self.interpolate(phase.clamp_max(2 * math.pi), self.phase, self.values)
        delta = (phase - 2 * math.pi).clamp_min(0)
        cycle = self.interpolate(torch.remainder(delta, 2 * math.pi), self.grid, self.cycle)
        cycle += torch.exp(-delta / 0.5)[..., None] * self.join
        return torch.where((phase <= 2 * math.pi)[..., None], startup, cycle)


class UnassistedJointMpc(PedalingSamplingMpc):
    foot_position_is_hard = False
    runtime_force_checks = False

    def __init__(self, execution, rollout, built, settings, balance, prior, **kwargs):
        from bicycle_sim.control.balance_mpc import validate_environment

        for env in (execution, rollout):
            validate_environment(env.cfg)
            if env.m.neq:
                raise ValueError(
                    "Zero-aid joint planning forbids frame/rider/hand equality constraints"
                )
        super().__init__(execution, rollout, settings, **kwargs)
        self.balance, self.prior = balance, prior
        self.arm_ik = TorsoFrameArmIK(
            built, execution.cfg, SteeringDisturbanceSettings(), execution.device
        )
        self._frozen_probe_action = None
        self.warm_parameters = None
        self.reset_feedback()

    def reset_feedback(self):
        env = self.execution
        self.hand_monitor = HandHandlebarMonitor(env)
        self.body_posture = RiderPostureReference(env)
        self.execution_recovery = PostureRecoveryMonitor(env.num_envs, env.device)
        self.rollout_recovery = PostureRecoveryMonitor(self.rollout.num_envs, self.rollout.device)
        R, velocity, _ = env.state()
        offset = env.sim.data.xpos[0, env.pelvis_body] - env.sim.data.geom_xpos[0, env.seat_geom]
        self.rollout._planning_body_offset = offset.clone()
        self.rollout._planning_body_offset_frame = (R[0].T @ offset).clone()
        self.rollout._planning_initial_vehicle_speed = velocity[0, 0].clone()
        self.last_steer_reference = float(env.q[0, env.steer_q])
        self.warm_parameters = None
        self.execution._joint_mpc_diagnostics = {
            "desired_steer_rad": env.q[:, env.steer_q].clone(),
            "arm_ik_position_error_m": torch.zeros(1, 2, device=env.device),
            "arm_ik_objective_m2": torch.zeros(1, 2, device=env.device),
            "reference_phase_rad": env.q[:, env.crank_q].clone(),
            "cadence_reference_rad_s": torch.zeros(1, device=env.device),
        }

    def compose_feedback(self, env, parameters):
        b, s = self.balance, self.settings
        # Search format is private: channels 0:3 and 20:35 carry parameters.
        # Actual recorded/observed actions always use the original 35 targets.
        blend = 1 - torch.exp(-((env.length.float() + 1) * env.dt) / s.reference_blend_s)
        cadence = (
            s.target_crank_speed_rad_s
            * ((env.length.float() + 1) * env.dt / s.startup_ramp_s).clamp(0, 1)
            * (1 + b.cadence_fraction_range * parameters[:, 2])
        )
        query = (
            env.q[:, env.crank_q]
            + cadence * env.dt
            + blend * (b.phase_lead_rad + b.phase_lead_range_rad * parameters[:, 1])
        )
        # Plans carry an integrated phase clock. Direct one-step probes retain
        # the local phase-conditioned fallback above. The clock is re-anchored
        # at the measured crank phase on EVERY real replan, not a persistent
        # open-loop trajectory that can drift indefinitely from contact motion.
        query = torch.where(parameters[:, 4] > 0, parameters[:, 3], query)
        reference = self.prior.sample(query)
        legs = (reference[:, :12] + b.leg_correction_limit_rad * parameters[:, 20:32]).clamp(
            env.leg_limits[:, 0], env.leg_limits[:, 1]
        )
        limit = env.cfg["direct_leg_target_rate_rad_s"] * env.dt
        legs = env.leg_target + (legs - env.leg_target).clamp(-limit, limit)
        from bicycle_sim.rl.whole_body import advance_offset, normalized_joint_targets

        action = torch.zeros(env.num_envs, 35, device=env.device)
        action[:, 20:32] = normalized_joint_targets(legs, env.leg_limits)
        action[:, 14:20] = reference[:, 12:18].clamp(-1, 1)
        action[:, 32:35] = (
            reference[:, 18:21]
            + b.waist_correction_limit_rad * parameters[:, 32:35] / env.waist_scale
        ).clamp(-1, 1)
        action[:, 32:35] = (
            advance_offset(
                env.waist_offset,
                action[:, 32:35],
                env.waist_scale,
                env.cfg["waist_target_rate_rad_s"],
                env.dt,
            )
            / env.waist_scale
        )
        steer = parameters[:, 0] * env.cfg["steering_reference_limit_rad"]
        arm, diagnostics = self.arm_ik.solve(env, steer)
        action[:, :14] = arm
        diagnostics.update(reference_phase_rad=query.clone(), cadence_reference_rad_s=cadence)
        return action, diagnostics

    def action_for_environment(self, env, parameters):
        if self._frozen_probe_action is None:
            action, diagnostics = self.compose_feedback(env, parameters)
        else:
            action = self._frozen_probe_action.expand(env.num_envs, -1)
            diagnostics = {
                "desired_steer_rad": torch.full(
                    (env.num_envs,), self.last_steer_reference, device=env.device
                )
            }
        env._joint_mpc_diagnostics = diagnostics
        return action

    def candidate_contact_failure(self, env, metrics):
        geometry = env.contact_geometry.measure(
            env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
        )
        return hard_contact_failure(None, metrics, geometry, self.settings)

    def candidate_physical_failure(self, env, terminated):
        R = env.sim.data.xmat[:, env.frame].reshape(-1, 3, 3)
        failure = terminated[:, 0] | (
            torch.acos(R[:, 2, 2].clamp(-1, 1)) > env.cfg["fall_angle_rad"]
        )
        if not str(env.device).startswith("cuda"):
            floor = env.m.geom("ground").id
            tires = {env.m.geom(f"{s}_wheel_tire").id for s in ("rear", "front")}
            ground = [
                any(
                    c.dist <= 0
                    and floor in (c.geom1, c.geom2)
                    and (c.geom2 if c.geom1 == floor else c.geom1) not in tires
                    for c in d.contact
                )
                for d in env.data
            ]
            failure |= torch.tensor(ground, device=env.device)
        return failure

    def extra_rate_cost_terms(self, env, info, executed):
        b, s = self.balance, self.settings
        R, velocity, omega = env.state()
        roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        delta = env.sim.data.xpos[:, env.pelvis_body] - env.sim.data.geom_xpos[:, env.seat_geom]
        relative = (R.transpose(-1, -2) @ delta[..., None]).squeeze(-1)
        ramp = (env.length.float() * env.dt / s.vehicle_startup_ramp_s).clamp(0, 1)
        speed = env._planning_initial_vehicle_speed + ramp * (
            s.target_vehicle_speed_mps - env._planning_initial_vehicle_speed
        )
        steer_error = env.q[:, env.steer_q] - env._joint_mpc_diagnostics["desired_steer_rad"]
        lean, lateral = self.body_posture.errors(env)
        recovery = self.rollout_recovery.update(self.body_posture.angular_errors(env), env.dt, b)
        return {
            "body": s.body_weight
            * ((relative - env._planning_body_offset_frame).norm(dim=-1) / 0.08)
            .square()
            .clamp_max(16),
            "vehicle_speed": s.vehicle_speed_weight
            * ((velocity[:, 0] - speed) / s.target_vehicle_speed_mps).square().clamp_max(16),
            "roll": b.roll_weight * (roll / 0.2).square(),
            "roll_rate": b.roll_rate_weight * omega[:, 0].square(),
            "steer_tracking": b.steer_tracking_weight * (steer_error / 0.15).square().clamp_max(16),
            "body_lateral_lean": b.body_lean_weight
            * (lean / b.body_lean_scale_rad).square().mean(-1),
            "body_lateral_position": b.body_lateral_weight
            * (lateral / b.body_lateral_scale_m).square().mean(-1),
            "body_delayed_recovery": recovery,
        }

    def evaluate(self, actions, **kwargs):
        # Every candidate/iteration inherits the same REAL excursion history.
        # Prediction must never advance the execution world's recovery clocks.
        self.rollout_recovery.reset_from(self.execution_recovery)
        costs = super().evaluate(actions, **kwargs)
        R, _, omega = self.rollout.state()
        roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        terminal = (
            self.balance.terminal_weight
            * ((roll + self.balance.terminal_lookahead_s * omega[:, 0]) / 0.2).square()
        )
        costs += terminal
        self.last_evaluation["raw_cost"] += terminal
        self.last_evaluation["cost_terms"]["terminal_balance"] = terminal
        self.last_evaluation["terminal_roll_rad"] = roll.clone()
        self.last_evaluation["terminal_roll_rate_rad_s"] = omega[:, 0].clone()
        lean, lateral = self.body_posture.errors(self.rollout)
        body_terminal = self.balance.terminal_body_weight * (
            (lean / self.balance.body_lean_scale_rad).square().mean(-1)
            + (lateral / self.balance.body_lateral_scale_m).square().mean(-1)
        )
        costs += body_terminal
        self.last_evaluation["raw_cost"] += body_terminal
        self.last_evaluation["cost_terms"]["terminal_body_posture"] = body_terminal
        return costs

    def execute(self, action, *, substep_callback=None):
        self.hand_monitor.begin_step()

        def sample(current, speed):
            self.hand_monitor.sample_gpu(current)
            if substep_callback is not None:
                substep_callback(current, speed)

        result = super().execute(action, substep_callback=sample)
        self.execution_recovery.update(
            self.body_posture.angular_errors(self.execution),
            self.execution.dt,
            self.balance,
        )
        self.last_steer_reference = float(
            self.execution._joint_mpc_diagnostics["desired_steer_rad"][0]
        )
        return result

    def extra_execution_fields(self):
        return (
            self.hand_monitor.metrics(self.execution)
            | self.body_posture.metrics(self.execution)
            | self.execution_recovery.metrics()
            | self.execution._joint_mpc_diagnostics
        )

    def pack(self, parameters):
        # Rate bound the command trajectory from the LAST ADOPTED reference,
        # not from measured steer at every step (which can prevent actuation).
        p = parameters.clamp(-1, 1)
        command = p[..., 0] * self.execution.cfg["steering_reference_limit_rad"]
        previous = torch.full((len(p),), self.last_steer_reference, device=p.device)
        bounded = []
        for t in range(p.shape[1]):
            previous = previous + (command[:, t] - previous).clamp(
                -self.balance.steer_rate_rad_s * self.execution.dt,
                self.balance.steer_rate_rad_s * self.execution.dt,
            )
            bounded.append(previous)
        search = torch.zeros(*p.shape[:2], 35, device=p.device)
        search[..., 0] = (
            torch.stack(bounded, 1) / self.execution.cfg["steering_reference_limit_rad"]
        )
        search[..., 1:3] = p[..., 1:3]
        times = (
            self.execution.length[0].float() + torch.arange(1, p.shape[1] + 1, device=p.device)
        ) * self.execution.dt
        cadence = (
            self.settings.target_crank_speed_rad_s
            * (times / self.settings.startup_ramp_s).clamp(0, 1)[None]
            * (1 + self.balance.cadence_fraction_range * p[..., 2])
        )
        ahead = self.balance.phase_lead_rad + self.balance.phase_lead_range_rad * p[..., 1]
        lead_blend = 1 - torch.exp(
            -torch.arange(1, p.shape[1] + 1, device=p.device)
            * self.execution.dt
            / self.settings.reference_blend_s
        )
        search[..., 3] = (
            self.execution.q[0, self.execution.crank_q]
            + torch.cumsum(cadence * self.execution.dt, 1)
            + lead_blend[None] * ahead
        )
        search[..., 4] = 1  # channel 3 is an absolute guide phase, not an actor action
        search[..., 20:35] = p[..., 3:18]
        return search

    def plan(self, *, deadline=None):
        s, b, env = self.settings, self.balance, self.execution
        remaining = env.max_steps - int(env.length[0])
        horizon = s.horizon_steps
        if remaining < 1:
            return None, {"reason": "episode_horizon_reached"}
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Planning budget exhausted")
        self.clone.capture()
        mean = torch.zeros(s.knots, PARAMETERS, device=env.device)
        if self.warm_parameters is not None:
            tail = self.warm_parameters
            if len(tail) < horizon:
                tail = torch.cat((tail, tail[-1:].expand(horizon - len(tail), -1)))
            mean = F.interpolate(
                tail[:horizon].T[None], size=s.knots, mode="linear", align_corners=True
            )[0].T
        R, _, omega = env.state()
        roll = torch.atan2(R[0, 2, 1], R[0, 2, 2])
        limit = env.cfg["steering_reference_limit_rad"]
        feedback = (-(b.seed_roll_gain * roll + b.seed_roll_rate_gain * omega[0, 0]) / limit).clamp(
            -1, 1
        )
        initial_std = torch.tensor(
            [b.steer_std_rad / limit, 0.5, 0.5]
            + [b.leg_correction_std_rad / b.leg_correction_limit_rad] * 12
            + [b.waist_correction_std_rad / b.waist_correction_limit_rad] * 3,
            device=env.device,
        ).expand(s.knots, -1)
        std = initial_std.clone()
        best, best_cost, reports = None, float("inf"), []
        for iteration in range(s.iterations):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Planning budget exhausted")
            knots = (
                mean[None]
                + torch.randn(
                    s.candidates, s.knots, PARAMETERS, device=env.device, generator=self.generator
                )
                * std[None]
            ).clamp(-1, 1)
            knots[0] = mean
            # Deterministic physically evaluated anchors, not synthetic data.
            anchors = [
                float(feedback),
                -float(feedback),
                self.last_steer_reference / limit,
                0.05 / limit,
                -0.05 / limit,
                0.12 / limit,
                -0.12 / limit,
            ]
            for i, steer in enumerate(anchors, 1):
                if i >= s.candidates:
                    break
                knots[i] = 0
                knots[i, :, 0] = steer
            trajectories = expand_knots(knots, horizon)
            actions = self.pack(trajectories)
            costs = self.evaluate(actions, deadline=deadline)
            index = int(costs.argmin())
            value = float(costs[index])
            if value < best_cost:
                best_cost = value
                best = (
                    actions[index].clone(),
                    trajectories[index].clone(),
                    self.candidate_diagnostics(index),
                )
            finite = torch.isfinite(costs)
            reports.append(
                {
                    "iteration": iteration,
                    "valid_candidates": int(finite.sum()),
                    "best_cost": value if math.isfinite(value) else None,
                    "best_diagnostics": self.candidate_diagnostics(index)
                    if math.isfinite(value)
                    else None,
                    "rejection_counts": {
                        k: int(v.sum()) for k, v in self.last_evaluation["rejections"].items()
                    },
                    "terminal_roll_range_deg": [
                        float(torch.rad2deg(self.last_evaluation["terminal_roll_rad"]).min()),
                        float(torch.rad2deg(self.last_evaluation["terminal_roll_rad"]).max()),
                    ],
                }
            )
            count = min(int(finite.sum()), max(2, math.ceil(s.candidates * s.elite_fraction)))
            if count:
                ids = torch.topk(costs, count, largest=False).indices
                elites = knots[ids]
                mean = s.smoothing * mean + (1 - s.smoothing) * elites.mean(0)
                std = (
                    s.smoothing * std + (1 - s.smoothing) * elites.std(0, unbiased=False)
                ).clamp_min(initial_std * s.minimum_std_fraction)
        if best is None:
            self.warm_parameters = None
            return None, {"reason": "all_candidates_failed", "iterations": reports}
        execute = min(s.execute_steps, remaining)
        self.warm_parameters = torch.cat((best[1][execute:], best[1][-1:].expand(execute, -1)))
        return best[0][:execute], {
            "best_cost": best_cost,
            "horizon_steps": horizon,
            "execute_steps": execute,
            "iterations": reports,
            "selected_diagnostics": best[2],
        }

    def check_clone_consistency(self):
        # A fixed full-body action isolates simulator repeatability from the
        # phase-conditioned feedback law. Verify its initial mapping separately.
        probe = torch.zeros(1, 35, device=self.execution.device)
        probe[:, 0] = self.last_steer_reference / self.execution.cfg["steering_reference_limit_rad"]
        self._probe_parameters = probe
        self._frozen_probe_action = self.compose_feedback(self.execution, probe)[0].clone()
        try:
            if str(self.execution.device).startswith("cuda"):
                return super().check_clone_consistency()
            from bicycle_sim.control.pedaling_snapshot import integration_state

            before = integration_state(self.execution, "native")
            observed = self.execution.observe().clone()
            self.clone.capture()
            self.clone.restore()
            maximum = 0.0
            for data in self.rollout.data:
                state = np.zeros_like(before)
                mujoco.mj_getState(
                    self.rollout.m, data, state, int(mujoco.mjtState.mjSTATE_INTEGRATION)
                )
                maximum = max(maximum, float(abs(before - state).max()))
            actions = probe.expand(
                self.settings.candidates, min(4, self.settings.horizon_steps), -1
            )
            self.evaluate(actions)
            first = self.last_evaluation["raw_cost"].clone()
            self.evaluate(actions)
            unchanged = np.array_equal(
                before, integration_state(self.execution, "native")
            ) and torch.equal(observed, self.execution.observe())
            passed = maximum == 0 and unchanged and bool(torch.isfinite(first).all())
            self.last_clone_check = {
                "passed": passed,
                "native_diagnostic_only": True,
                "execution_unchanged": unchanged,
                "integration_state_max_error": maximum,
                "repeated_raw_cost_max_error": float(
                    abs(first - self.last_evaluation["raw_cost"]).max()
                ),
            }
            if not passed:
                raise RuntimeError(f"Native clone check failed: {self.last_clone_check}")
            return self.last_clone_check
        finally:
            self._frozen_probe_action = None
            if hasattr(self, "last_clone_check"):
                self.last_clone_check["probe"] = (
                    "fixed full-body action; initial feedback mapping checked separately on GPU"
                )

    def _verify_restored_clone(self):
        super()._verify_restored_clone()
        actual, _ = self.compose_feedback(
            self.rollout, self._probe_parameters.expand(self.rollout.num_envs, -1)
        )
        error = float(abs(actual - self._frozen_probe_action).max())
        self.last_clone_check["initial_feedback_max_action_error"] = error
        if not math.isfinite(error) or error > 1e-4:
            raise RuntimeError(f"Initial joint/IK feedback differs after cloning: {error}")


def qualify_joint_expert(rows, cfg, dt, steps, *, gpu, clone_verified, error, smoke=False):
    """Moving-start demonstrations; retain the 8s progress density on longer runs."""
    n = len(rows)
    requested_seconds = steps * dt
    required_turns = 2 * max(1, requested_seconds / 8)
    turns = (rows[-1]["crank_after_rad"] - rows[0]["crank_before_rad"]) / (2 * math.pi) if n else 0
    reverse = sum(max(0, r["crank_before_rad"] - r["crank_after_rad"]) for r in rows) / (
        2 * math.pi
    )
    loaded = np.mean([r["correct_foot_loaded_fraction"] for r in rows], 0) if n else np.zeros(2)
    hands = np.mean([r["hand_opposed_substep_fraction"] for r in rows], 0) if n else np.zeros(2)
    tail_start = max(0, steps - round(cfg["speed_objective"]["success_tail_seconds"] / dt))
    tail_speed = np.array([r["crank_speed_rad_s"] for r in rows[tail_start:]])
    forward = float(np.mean([r["crank_speed_rad_s"] > 0.2 for r in rows])) if n else 0
    motor = max([abs(r["motor_torque_Nm"]) for r in rows], default=0)
    from bicycle_sim.rl.pedaling_dppo_evaluation import road_startup_metrics

    gates = {
        "gpu_physics": gpu,
        "clone_verified": clone_verified,
        "no_collection_error": error is None,
        f"complete_{requested_seconds:g}_seconds": n == steps and requested_seconds >= 8,
        "no_physical_failure": n > 0 and not any(r["terminated"] for r in rows),
        "no_hard_contact_failure": n > 0 and not any(r["hard_contact_failure"] for r in rows),
        f"net_crank_turns_at_least_{required_turns:g}": turns >= required_turns,
        "each_foot_loaded_at_least_80_percent": bool((loaded >= 0.8).all()),
        "each_hand_opposed_at_least_90_percent": bool((hands >= 0.9).all()),
        "hands_in_region": n > 0 and all(np.min(r["hand_region"]) >= 1 - 1e-6 for r in rows),
        "forward_crank_fraction_at_least_80_percent": forward >= 0.8,
        "reverse_at_most_quarter_turn": reverse <= 0.25,
        "tail_mean_cadence_at_least_1_85_rad_s": bool(
            len(tail_speed) and tail_speed.mean() >= 1.85
        ),
        "finishes_pedaling": n > 0 and rows[-1]["crank_speed_rad_s"] >= 1.0,
        "forward_distance_at_least_1m": sum(r["forward_speed_mps"] * dt for r in rows) >= 1,
        "not_smoke": not smoke,
    }
    gates = {key: bool(value) for key, value in gates.items()}
    return {
        "protocol": PROTOCOL,
        "qualified_demonstration": all(gates.values()),
        "data_usable_for_il": all(gates.values()),
        "gates": gates,
        "failed_gates": [k for k, v in gates.items() if not v],
        "duration_s": n * dt,
        "requested_duration_s": requested_seconds,
        "minimum_net_crank_turns": required_turns,
        "progress_requirement": "2 net turns per requested 8 seconds; minimum 2 turns",
        "net_crank_turns": float(turns),
        "reverse_turns": float(reverse),
        "each_foot_loaded_fraction": loaded.tolist(),
        "each_hand_opposed_fraction": hands.tolist(),
        "forward_crank_fraction": forward,
        "tail_mean_crank_speed_rad_s": float(tail_speed.mean()) if len(tail_speed) else None,
        "max_motor_torque_Nm": float(motor),
        "road": road_startup_metrics(rows, cfg, dt, steps),
        "initial_forward_speed_mps": None,
        "physical_balance_support": False,
        "runtime_zero_force_assertions": False,
        "frame_fixed": False,
        "reference_foot_error_is_hard_gate": False,
        "task_variant": "moving_start",
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "body_posture_diagnostics": summarize_body_posture(rows, dt),
        "body_recovery_diagnostics": summarize_posture_recovery(rows),
        "error": error,
    }
