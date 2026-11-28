"""Offline unassisted teacher: IL legs, steering/waist CEM, contact arm IK.

Only scratch MjData is modified by IK. Candidate and execution worlds receive
the same absolute 35-action interface; steering is never directly actuated.
"""

import math
import time
from collections import deque
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
from bicycle_sim.control.pedaling_mpc import GpuPlanningClone, expand_knots, require_unassisted
from bicycle_sim.rl.whole_body import ARM, advance_offset

PROTOCOL = "unassisted_il_legs_steering_ik_cem_v1"


@dataclass(frozen=True)
class BalanceMpcSettings:
    horizon_steps: int = 32
    execute_steps: int = 4
    lower_update_steps: int = 16
    lower_min_update_steps: int = 4
    lower_resamples_on_infeasible: int = 2
    candidates: int = 64
    iterations: int = 3
    knots: int = 4
    elite_fraction: float = 0.125
    smoothing: float = 0.25
    steer_noise_rad: float = 0.16
    waist_noise_rad: float = 0.04
    max_waist_roll_correction_rad: float = 0.08
    steer_rate_rad_s: float = 1.5
    seed_roll_gain: float = 3.0
    seed_roll_rate_gain: float = 0.7
    seed_speed_floor_mps: float = 0.7
    ik_iterations: int = 6
    ik_orientation_scale_m: float = 0.06
    ik_damping: float = 0.01
    ik_posture_weight: float = 0.0001
    roll_weight: float = 30.0
    roll_rate_weight: float = 3.0
    terminal_weight: float = 5.0
    terminal_lookahead_s: float = 0.3
    speed_weight: float = 2.0
    target_speed_mps: float = 2.0
    startup_ramp_s: float = 3.0
    reverse_weight: float = 3.0
    foot_position_weight: float = 2.0
    foot_load_weight: float = 4.0
    hand_weight: float = 6.0
    ik_weight: float = 2.0
    steer_tracking_weight: float = 0.5
    action_change_weight: float = 0.02
    waist_weight: float = 0.1
    event_crank_speed_error_rad_s: float = 0.75
    event_foot_error_m: float = 0.04
    event_waist_deviation_rad: float = 0.07
    # The 6 cm calibrated-reference error remains a soft tracking term here.
    # Real sole loading and grip loss still have hard substep timers.
    max_foot_error_m: float = 0.06
    max_both_unloaded_s: float = 0.04
    max_each_unloaded_s: float = 0.30
    max_hand_ungrasped_s: float = 0.15
    foot_load_threshold_N: float = 1.0
    contact_face_tolerance_m: float = 0.006
    contact_edge_tolerance_m: float = 0.002

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{key} must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        for key in (
            "horizon_steps",
            "execute_steps",
            "lower_update_steps",
            "lower_min_update_steps",
            "candidates",
            "iterations",
            "knots",
            "ik_iterations",
        ):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.candidates < 4 or self.knots < 2:
            raise ValueError("Need at least four candidates and two knots")
        if not isinstance(self.lower_resamples_on_infeasible, int):
            raise TypeError("Lower resampling budget must be an integer")
        if self.execute_steps > self.horizon_steps:
            raise ValueError("Execution prefix exceeds prediction horizon")
        if self.lower_min_update_steps > self.lower_update_steps:
            raise ValueError("Minimum lower update interval exceeds scheduled interval")
        if not 0 < self.elite_fraction <= 1 or not 0 <= self.smoothing < 1:
            raise ValueError("Invalid elite fraction or smoothing")
        for key in (
            "steer_noise_rad",
            "waist_noise_rad",
            "steer_rate_rad_s",
            "seed_speed_floor_mps",
            "ik_orientation_scale_m",
            "ik_damping",
            "target_speed_mps",
            "startup_ramp_s",
            "max_foot_error_m",
            "max_both_unloaded_s",
            "max_each_unloaded_s",
            "max_hand_ungrasped_s",
            "foot_load_threshold_N",
        ):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")


def unassisted_config(source):
    """Preserve source road physics; explicitly turn off physical assistance."""
    import copy

    cfg = copy.deepcopy(source)
    cfg.update(
        num_envs=1,
        initial_speed_mps=0.0,
        initial_crank_speed_rad_s=0.0,
        initial_roll_rad=0.0,
        d_start_phases_deg=[0.0],
        crank_assistance_override=0.0,
        d_balance_support_scale=0.0,
        d_curriculum_fixed_transitions=0,
        d_contact_power_definition="disabled",
        pedaling_planning_mode="unassisted_balance",
    )
    validate_environment(cfg)
    return cfg


def validate_environment(cfg):
    from bicycle_sim.rl.d_curriculum import validate_d_config

    validate_d_config(cfg)
    if (
        cfg.get("d_stationary_trainer") is not None
        or cfg.get("d_load") is not None
        or cfg.get("d_balance_support_scale") != 0
        or cfg.get("crank_assistance_override") != 0
        or cfg.get("d_curriculum_fixed_transitions") != 0
        or cfg.get("leg_control_mode") != "direct_position"
        or cfg.get("initial_speed_mps") != 0
        or cfg.get("initial_crank_speed_rad_s") != 0
        or cfg.get("pedaling_planning_mode") != "unassisted_balance"
        or cfg.get("wheel_ground_rolling_friction_m", 0) <= 0
        or cfg.get("transmission", {}).get("model") != "one_way_constraint_freewheel"
    ):
        raise ValueError("Requires released road, original road load, absolute legs and zero aid")


class LowerBodyNominal:
    """One observation per REAL step, full DP forecast, separate refresh clock.

    History includes the actually composed action via env.observe(). Candidate
    rollouts never call this object and cannot advance its history or RNG.
    """

    def __init__(self, policy, settings, *, seed=42):
        self.policy, self.settings = policy, settings
        if settings.horizon_steps > policy.settings.prediction_horizon:
            raise ValueError("Upper horizon exceeds IL prediction horizon")
        self.generator = torch.Generator(device=policy.action_mean.device).manual_seed(seed)
        self.history = deque(maxlen=policy.settings.observation_horizon)
        self.chunk = None
        self.chunk_start = None
        self.observed_step = None
        self.updates = []

    def observe(self, observation, step):
        if self.observed_step is not None and step != self.observed_step + 1:
            raise ValueError("IL history must advance exactly once per real control step")
        if observation.shape != (1, self.policy.settings.observation_dim):
            raise ValueError("Expected a single-world policy observation")
        self.history.append(observation.clone())
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(observation.clone())
        self.observed_step = step

    @torch.no_grad()
    def forecast(self, step, event=None, *, force=False):
        if self.observed_step != step:
            raise ValueError("Observe the actual current boundary before planning")
        age = step - self.chunk_start if self.chunk is not None else 0
        remaining = len(self.chunk) - age if self.chunk is not None else 0
        reason = None
        if self.chunk is None:
            reason = "initial"
        elif force:
            reason = event or "infeasible_forecast_resample"
        elif age >= self.settings.lower_update_steps:
            reason = "scheduled"
        elif remaining < self.settings.horizon_steps:
            reason = "forecast_exhausted"
        elif event and age >= self.settings.lower_min_update_steps:
            reason = event
        if reason:
            noise = torch.randn(
                (1, self.policy.settings.prediction_horizon, 35),
                device=self.policy.action_mean.device,
                generator=self.generator,
            )
            self.chunk = self.policy.sample(
                torch.stack(tuple(self.history), dim=1),
                generator=self.generator,
                initial_noise=noise,
                inference_steps=self.policy.settings.inference_steps,
            )[0].clone()
            if not torch.isfinite(self.chunk).all():
                raise FloatingPointError("Nonfinite IL forecast")
            self.chunk_start, age = step, 0
            self.updates.append({"step": step, "reason": reason})
        return self.chunk[age : age + self.settings.horizon_steps].clone()

    def next_refresh_in(self, step):
        return self.settings.lower_update_steps - (step - self.chunk_start)

    def preview(self, step):
        """Frozen policy/history/RNG boundary for candidate-side future IL refreshes."""
        return {
            "policy": self.policy,
            "history": [x.clone() for x in self.history],
            "generator_state": self.generator.get_state().clone(),
            "next_refresh": self.next_refresh_in(step),
            "refresh_interval": self.settings.lower_update_steps,
        }


class CandidateLowerForecast:
    """Simulate scheduled IL updates inside the upper planning horizon.

    All candidates and CEM iterations share the same future latent draws. Only
    predicted observations differ. No candidate consumes execution history/RNG.
    """

    def __init__(self, preview, env):
        self.policy = preview["policy"]
        self.history = deque(
            [x.expand(env.num_envs, -1).clone() for x in preview["history"]],
            maxlen=self.policy.settings.observation_horizon,
        )
        self.generator = torch.Generator(device=env.device)
        self.generator.set_state(preview["generator_state"])
        self.next_refresh = preview["next_refresh"]
        self.interval = preview["refresh_interval"]
        self.chunk = None
        self.chunk_start = None
        self.updates = 0

    @torch.no_grad()
    def action(self, env, step, nominal):
        if step:
            self.history.append(env.observe().clone())
        if step == self.next_refresh:
            noise = (
                torch.randn(
                    (1, self.policy.settings.prediction_horizon, 35),
                    device=env.device,
                    generator=self.generator,
                )
                .expand(env.num_envs, -1, -1)
                .clone()
            )
            self.chunk = self.policy.sample(
                torch.stack(tuple(self.history), dim=1),
                initial_noise=noise,
                inference_steps=self.policy.settings.inference_steps,
            )
            if not torch.isfinite(self.chunk).all():
                raise FloatingPointError("Nonfinite candidate-side IL forecast")
            self.chunk_start = step
            self.next_refresh += self.interval
            self.updates += 1
        if self.chunk is None:
            return nominal[step].expand(env.num_envs, -1)
        return self.chunk[:, step - self.chunk_start]


class HandlebarIK:
    """Two 6D hand frames attached to grip geometry; no added connections.

    Solve on scratch data using each candidate's predicted torso. Bounds include
    physical ranges, the actor's absolute offset range AND target slew limits.
    """

    def __init__(self, built, cfg, settings):
        self.m, q0, ctrl0, maps = built
        self.cfg, self.s = cfg, settings
        self.data = mujoco.MjData(self.m)
        self.qids, self.vids = maps["arm_q"], maps["arm_v"]
        self.wq = maps["waist_q"]
        self.steer_q = int(self.m.joint("steer").qposadr[0])
        self.sites = [self.m.site(f"{side}_grasp_reference").id for side in ("left", "right")]
        self.grips = [self.m.geom(f"{side}_grip_surface").id for side in ("left", "right")]
        self.arm_nominal = ctrl0[maps["arm_act"]].copy()
        self.waist_nominal = ctrl0[maps["waist_act"]].copy()
        ranges = self.m.actuator_ctrlrange[maps["arm_act"]]
        self.lower = np.maximum(ranges[:, 0], self.arm_nominal - cfg["arm_offset_limit_rad"])
        self.upper = np.minimum(ranges[:, 1], self.arm_nominal + cfg["arm_offset_limit_rad"])
        self.data.qpos[:] = q0
        mujoco.mj_kinematics(self.m, self.data)
        grip_R = self.data.geom_xmat[self.grips].reshape(2, 3, 3)
        site_R = self.data.site_xmat[self.sites].reshape(2, 3, 3)
        self.local_position = np.einsum(
            "sji,sj->si",
            grip_R,
            self.data.site_xpos[self.sites] - self.data.geom_xpos[self.grips],
        )
        self.local_rotation = grip_R.transpose(0, 2, 1) @ site_R
        self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    def solve(self, qpos, steer, waist_offset, previous_offset, dt):
        d, s = self.data, self.s
        d.qpos[:] = qpos  # scratch only, never an execution or rollout world
        d.qpos[self.steer_q] = steer
        d.qpos[self.wq] = self.waist_nominal + waist_offset
        mujoco.mj_kinematics(self.m, d)
        grip_R = d.geom_xmat[self.grips].reshape(2, 3, 3)
        target_p = d.geom_xpos[self.grips] + np.einsum("sij,sj->si", grip_R, self.local_position)
        target_R = grip_R @ self.local_rotation
        previous = self.arm_nominal + previous_offset
        delta = self.cfg["arm_target_rate_rad_s"] * dt
        lower, upper = (
            np.maximum(self.lower, previous - delta),
            np.minimum(self.upper, previous + delta),
        )
        target = np.clip(previous, lower, upper)
        for _ in range(s.ik_iterations):
            d.qpos[self.qids] = target
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            current_R = d.site_xmat[self.sites].reshape(2, 3, 3)
            orientation = Rotation.from_matrix(target_R @ current_R.transpose(0, 2, 1)).as_rotvec()
            error, jac = [], []
            for side, site in enumerate(self.sites):
                mujoco.mj_jacSite(self.m, d, self.jp, self.jr, site)
                error.extend(
                    (
                        target_p[side] - d.site_xpos[site],
                        s.ik_orientation_scale_m * orientation[side],
                    )
                )
                jac.extend(
                    (
                        self.jp[:, self.vids].copy(),
                        s.ik_orientation_scale_m * self.jr[:, self.vids].copy(),
                    )
                )
            J, e = np.vstack(jac), np.concatenate(error)
            update = np.linalg.solve(
                J.T @ J + (s.ik_damping**2 + s.ik_posture_weight) * np.eye(14),
                J.T @ e + s.ik_posture_weight * (previous - target),
            )
            target = np.clip(target + np.clip(update, -0.15, 0.15), lower, upper)
            if np.max(np.abs(update)) < 1e-5:
                break
        d.qpos[self.qids] = target
        mujoco.mj_kinematics(self.m, d)
        position_error = np.linalg.norm(target_p - d.site_xpos[self.sites], axis=-1)
        orientation_error = np.linalg.norm(
            Rotation.from_matrix(
                target_R @ d.site_xmat[self.sites].reshape(2, 3, 3).transpose(0, 2, 1)
            ).as_rotvec(),
            axis=-1,
        )
        return (
            (target - self.arm_nominal) / self.cfg["arm_offset_limit_rad"],
            position_error,
            orientation_error,
        )


def hard_contact_failure(monitor, metrics, geometry, settings):
    """Physical loading/opposition timers are hard; reference-pose error is soft."""
    return torch.stack(tuple(contact_failures(metrics, geometry, settings).values())).any(0)


def contact_failures(metrics, geometry, settings):
    return {
        "both_feet_unloaded": metrics["max_both_unloaded_s"] > settings.max_both_unloaded_s + 1e-7,
        "one_foot_unloaded": metrics["max_each_unloaded_s"].amax(-1)
        > settings.max_each_unloaded_s + 1e-7,
        "hand_ungrasped": metrics["max_hand_ungrasped_s"].amax(-1)
        > settings.max_hand_ungrasped_s + 1e-7,
        "hand_outside_region": geometry["hand_region"].amin(-1) < 1 - 1e-6,
    }


def deadline_check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Offline collection wall-time budget exhausted")


class BalanceSamplingMpc:
    def __init__(self, execution, rollout, built, settings, *, seed=2026, clone_factory=None):
        validate_environment(execution.cfg)
        if execution.num_envs != 1 or rollout.num_envs != settings.candidates:
            raise ValueError("Need one execution world and one rollout world per candidate")
        if execution.m.neq or rollout.m.neq:
            raise ValueError("No frame, seat or ideal hand constraints are permitted")
        from bicycle_sim.rl.rider_model import model_fingerprint

        if model_fingerprint(built[0]) != model_fingerprint(execution.m):
            raise ValueError("IK and dynamics must use the same physical model")
        self.execution, self.rollout, self.s = execution, rollout, settings
        self.clone = (clone_factory or GpuPlanningClone)(execution, rollout)
        self.ik = HandlebarIK(built, execution.cfg, settings)
        self.execution_contacts = PedalingContactMonitor(1, execution.device, settings)
        self.rollout_contacts = PedalingContactMonitor(rollout.num_envs, rollout.device, settings)
        for env in (execution, rollout):
            env._planning_pedal_halfsize = torch.as_tensor(
                env.m.geom_size[env.contact_geometry.pedals],
                device=env.device,
                dtype=torch.float32,
            )
        self.generator = torch.Generator(device=execution.device).manual_seed(seed)
        self.warm_controls = None
        self.used_prefix = 0
        self.events = []
        self.last_prediction = None
        self.last_steer_reference = float(execution.q[0, execution.steer_q])

    def seed_controls(self, nominal):
        env, s = self.execution, self.s
        rotation, velocity, omega = env.state()
        roll = torch.atan2(rotation[0, 2, 1], rotation[0, 2, 2])
        # Proposal only. Both steering signs are also explicitly evaluated.
        angle = -(s.seed_roll_gain * roll + s.seed_roll_rate_gain * omega[0, 0])
        angle /= velocity[0, 0].square() + s.seed_speed_floor_mps**2
        limit = env.cfg["steering_reference_limit_rad"]
        angle = angle.clamp(-limit, limit)
        current = env.q[0, env.steer_q]
        t = torch.arange(1, s.horizon_steps + 1, device=env.device) * env.dt
        steer = current + (angle - current).clamp(-s.steer_rate_rad_s * t, s.steer_rate_rad_s * t)
        return torch.stack((steer, torch.zeros_like(steer)), -1)

    def compose(self, env, nominal, controls, *, baseline=None):
        """Same per-step IK/controller in simulated candidates and actual execution."""
        action = nominal.clone()
        correction = controls[:, 1].clamp(
            -self.s.max_waist_roll_correction_rad, self.s.max_waist_roll_correction_rad
        )
        action[:, 33] = (action[:, 33] + correction / env.waist_scale[1]).clamp(-1, 1)
        next_waist = advance_offset(
            env.waist_offset,
            action[:, 32:35],
            env.waist_scale,
            env.cfg["waist_target_rate_rad_s"],
            env.dt,
        )
        # Rate-limit the COMMAND trajectory in plan(), not measured steer
        # error. Resetting the target to measured steer + one dt each step
        # prevents enough arm/contact force building up under tracking lag.
        target = controls[:, 0]
        q = env.q.detach().cpu().numpy()
        waist, offset = next_waist.cpu().numpy(), env.offset.cpu().numpy()
        target_np = target.cpu().numpy()
        errors = np.zeros((env.num_envs, 2, 2))
        for world in range(env.num_envs):
            if baseline is not None and bool(baseline[world]):
                action[world] = nominal[world]
                continue
            arm, pos, rot = self.ik.solve(
                q[world], target_np[world], waist[world], offset[world], env.dt
            )
            action[world, ARM] = torch.as_tensor(arm, device=env.device, dtype=action.dtype)
            errors[world, 0], errors[world, 1] = pos, rot
        return action, torch.as_tensor(errors, device=env.device, dtype=torch.float32)

    def evaluate(
        self, controls, nominal, *, baseline=None, deadline=None, progress=None, lower_preview=None
    ):
        env, s = self.rollout, self.s
        self.clone.restore()
        self.rollout_contacts.reset(self.execution_contacts)
        lower = CandidateLowerForecast(lower_preview, env) if lower_preview is not None else None
        cost = torch.zeros(env.num_envs, device=env.device)
        failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        failure_counts = {key: torch.zeros_like(failed) for key in ("physical", "contact")}
        first_failure = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        actions, speeds, rolls, terms = [], [], [], {}
        for step in range(controls.shape[1]):
            deadline_check(deadline)
            step_nominal = (
                lower.action(env, step, nominal)
                if lower is not None
                else nominal[step].expand(env.num_envs, -1)
            )
            action, ik_error = self.compose(env, step_nominal, controls[:, step], baseline=baseline)
            previous = env.previous.clone()
            self.rollout_contacts.begin_step()
            _, _, terminated, _, _ = env.step(
                action, substep_callback=self.rollout_contacts.sample_gpu
            )
            require_unassisted(env)
            metrics = self.rollout_contacts.metrics()
            geometry = env.contact_geometry.measure(
                env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
            )
            physical = terminated[:, 0]
            contact = hard_contact_failure(self.rollout_contacts, metrics, geometry, s)
            for key, flag in contact_failures(metrics, geometry, s).items():
                failure_counts[key] = failure_counts.get(key, torch.zeros_like(failed)) | flag
            first_failure[(first_failure < 0) & (physical | contact)] = step + 1
            failure_counts["physical"] |= physical
            failure_counts["contact"] |= contact
            failed |= physical | contact
            R, velocity, omega = env.state()
            roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
            ramp = (env.length.float() * env.dt / s.startup_ramp_s).clamp(0, 1)
            crank_speed = env.v[:, env.spins[0]]
            rates = {
                "roll": s.roll_weight * (roll / 0.2).square(),
                "roll_rate": s.roll_rate_weight * omega[:, 0].square(),
                "speed": s.speed_weight
                * ((velocity[:, 0] - s.target_speed_mps * ramp) / s.target_speed_mps).square(),
                "reverse": s.reverse_weight * (-crank_speed).clamp_min(0).square(),
                "foot_position": s.foot_position_weight
                * (geometry["foot_position_error_m"] / 0.035).square().mean(-1),
                "foot_load": s.foot_load_weight
                * (1 - metrics["correct_foot_loaded_fraction"]).mean(-1),
                "hand": s.hand_weight * (1 - metrics["hand_opposed_substep_fraction"]).mean(-1),
                "ik": s.ik_weight
                * (
                    (ik_error[:, 0] / 0.03).square().mean(-1)
                    + (ik_error[:, 1] / 0.3).square().mean(-1)
                ),
                "steer_tracking": s.steer_tracking_weight
                * ((env.q[:, env.steer_q] - controls[:, step, 0]) / 0.35).square(),
                "change": s.action_change_weight * (action - previous).square().mean(-1),
                "waist": s.waist_weight * controls[:, step, 1].square(),
            }
            for key, value in rates.items():
                integral = value * env.dt
                terms[key] = terms.get(key, 0) + integral
                cost += integral
            actions.append(action.clone())
            speeds.append(crank_speed.clone())
            rolls.append(roll.clone())
            if progress and (step + 1) % 8 == 0:
                progress(
                    {
                        "prediction_step": step + 1,
                        "prediction_steps": controls.shape[1],
                        "surviving_candidates": int((~failed).sum()),
                    }
                )
            if bool(failed.all()):
                break
        terminal = (
            s.terminal_weight * ((roll + s.terminal_lookahead_s * omega[:, 0]) / 0.2).square()
        )
        cost += terminal
        terms["terminal_balance"] = terminal
        failed |= ~torch.isfinite(cost)
        raw = cost.clone()
        cost[failed] = torch.inf
        return cost, {
            "raw_cost": raw,
            "failures": failure_counts,
            "first_failure_step": first_failure,
            "cost_terms": terms,
            "actions": torch.stack(actions),
            "crank_speed": torch.stack(speeds),
            "roll": torch.stack(rolls),
            "candidate_lower_updates": lower.updates if lower is not None else 0,
        }

    def plan(self, nominal, *, deadline=None, progress=None, lower_preview=None):
        s, device = self.s, self.execution.device
        if nominal.shape != (s.horizon_steps, 35):
            raise ValueError("Nominal forecast must cover the complete upper horizon")
        self.clone.capture()
        seed = self.seed_controls(nominal)
        mean = seed[torch.linspace(0, s.horizon_steps - 1, s.knots).round().long()]
        if self.warm_controls is not None:
            shifted = torch.cat(
                (
                    self.warm_controls[self.used_prefix :],
                    self.warm_controls[-1:].expand(self.used_prefix, -1),
                ),
                0,
            )
            mean = shifted[torch.linspace(0, s.horizon_steps - 1, s.knots).round().long()]
        initial_std = torch.tensor([s.steer_noise_rad, s.waist_noise_rad], device=device).expand(
            s.knots, -1
        )
        std = initial_std.clone()
        best = None
        iteration_reports = []
        for iteration in range(s.iterations):
            deadline_check(deadline)
            knots = (
                mean[None]
                + torch.randn(s.candidates, s.knots, 2, device=device, generator=self.generator)
                * std[None]
            )
            knots[0] = mean
            knots[1] = seed[torch.linspace(0, s.horizon_steps - 1, s.knots).round().long()]
            knots[2] = knots[1]
            knots[2, :, 0] *= -1
            knots[:, :, 0].clamp_(
                -self.execution.cfg["steering_reference_limit_rad"],
                self.execution.cfg["steering_reference_limit_rad"],
            )
            knots[:, :, 1].clamp_(-s.max_waist_roll_correction_rad, s.max_waist_roll_correction_rad)
            controls = expand_knots(knots, s.horizon_steps)
            controls[:, :, 0].clamp_(
                -self.execution.cfg["steering_reference_limit_rad"],
                self.execution.cfg["steering_reference_limit_rad"],
            )
            controls[:, :, 1].clamp_(
                -s.max_waist_roll_correction_rad, s.max_waist_roll_correction_rad
            )
            previous_reference = torch.full(
                (s.candidates,), self.last_steer_reference, device=device
            )
            for step in range(s.horizon_steps):
                controls[:, step, 0] = previous_reference + (
                    controls[:, step, 0] - previous_reference
                ).clamp(
                    -s.steer_rate_rad_s * self.execution.dt,
                    s.steer_rate_rad_s * self.execution.dt,
                )
                previous_reference = controls[:, step, 0]
            # Fair IL-only baseline: zero balance correction, no arm IK.
            baseline = torch.zeros(s.candidates, dtype=torch.bool, device=device)
            baseline[3] = True
            controls[3] = 0
            costs, evaluation = self.evaluate(
                controls,
                nominal,
                baseline=baseline,
                deadline=deadline,
                progress=progress,
                lower_preview=lower_preview,
            )
            valid = torch.isfinite(costs)
            report = {
                "iteration": iteration,
                "valid_candidates": int(valid.sum()),
                "physical_rejections": int(evaluation["failures"]["physical"].sum()),
                "contact_rejections": int(evaluation["failures"]["contact"].sum()),
                "best_cost": float(costs[valid].min()) if valid.any() else None,
                "contact_rejection_details": {
                    key: int(flag.sum())
                    for key, flag in evaluation["failures"].items()
                    if key not in ("physical", "contact")
                },
                "first_failure_step_min": int(
                    evaluation["first_failure_step"][evaluation["first_failure_step"] >= 0].min()
                )
                if (evaluation["first_failure_step"] >= 0).any()
                else None,
                "il_baseline_first_failure_step": int(evaluation["first_failure_step"][3]),
                "candidate_lower_updates": evaluation["candidate_lower_updates"],
            }
            iteration_reports.append(report)
            if progress:
                progress(report)
            index = int(costs.argmin())
            if valid.any() and (best is None or float(costs[index]) < best[0]):
                best = (
                    float(costs[index]),
                    controls[index].clone(),
                    bool(baseline[index]),
                    {k: float(v[index]) for k, v in evaluation["cost_terms"].items()},
                    evaluation["crank_speed"][:, index].clone(),
                    evaluation["roll"][:, index].clone(),
                )
            fit_costs = costs.clone()
            if not valid.any():
                # Search through infeasible proposals, but never execute one.
                fit_costs = evaluation["raw_cost"].clone()
                fit_costs += 1000 * evaluation["failures"]["physical"].float()
                fit_costs += 100 * evaluation["failures"]["contact"].float()
                fit_costs[~torch.isfinite(fit_costs)] = torch.inf
            fit_costs[3] = torch.inf  # IL baseline is not represented by the IK parameterization.
            count = min(
                int(torch.isfinite(fit_costs).sum()),
                max(2, math.ceil(s.candidates * s.elite_fraction)),
            )
            if count:
                elite = knots[torch.topk(fit_costs, count, largest=False).indices]
                mean = s.smoothing * mean + (1 - s.smoothing) * elite.mean(0)
                std = (
                    s.smoothing * std + (1 - s.smoothing) * elite.std(0, unbiased=False)
                ).clamp_min(initial_std * 0.15)
        if best is None:
            return None, {"reason": "all_candidates_failed", "iterations": iteration_reports}
        value, controls, baseline, terms, speeds, rolls = best
        self.warm_controls, self.used_prefix = controls.clone(), 0
        self.last_prediction = {"crank_speed": speeds, "roll": rolls}
        return {"controls": controls, "nominal": nominal.clone(), "baseline": baseline}, {
            "cost": value,
            "cost_terms": terms,
            "il_only_baseline_selected": baseline,
            "iterations": iteration_reports,
            "predicted_terminal_roll_rad": float(rolls[-1]),
            "predicted_terminal_crank_speed_rad_s": float(speeds[-1]),
        }

    def execute(self, plan, index):
        env = self.execution
        baseline = torch.tensor([plan["baseline"]], device=env.device)
        action, errors = self.compose(
            env,
            plan["nominal"][index : index + 1],
            plan["controls"][index : index + 1],
            baseline=baseline,
        )
        self.execution_contacts.begin_step()
        result = env.step(action, substep_callback=self.execution_contacts.sample_gpu)
        require_unassisted(env)
        self.used_prefix = index + 1
        self.last_steer_reference = (
            float(env.q[0, env.steer_q]) if plan["baseline"] else float(plan["controls"][index, 0])
        )
        return result, errors

    def lower_refresh_event(self, plan, index):
        env, s = self.execution, self.s
        reasons = []
        error = float((env.v[0, env.spins[0]] - self.last_prediction["crank_speed"][index]).abs())
        if error > s.event_crank_speed_error_rad_s:
            reasons.append("crank_prediction_error")
        if float(self.execution_contacts.max_foot_error_m.max()) > s.event_foot_error_m:
            reasons.append("foot_tracking_error")
        deviation = abs(
            float((env.previous[0, 33] - plan["nominal"][index, 33]) * env.waist_scale[1])
        )
        if deviation > s.event_waist_deviation_rad:
            reasons.append("waist_correction")
        return "+".join(reasons) or None

    def check_clone(self, nominal, *, deadline=None):
        """Hard state-copy/isolation gates, separate stochastic-GPU diagnostic."""
        from bicycle_sim.control.pedaling_mpc import ENV_BUFFERS
        from bicycle_sim.control.pedaling_snapshot import integration_state

        backend = "gpu" if isinstance(self.clone, GpuPlanningClone) else "native"
        env = self.execution
        before = integration_state(env, backend)
        observed = env.observe().clone()
        buffers = {
            k: getattr(env, k).clone()
            for k in ENV_BUFFERS
            if isinstance(getattr(env, k, None), torch.Tensor)
        }
        self.clone.capture()
        checks = []
        predictions = []
        n = min(4, self.s.horizon_steps)
        controls = self.seed_controls(nominal)[:n].expand(self.s.candidates, -1, -1).clone()
        for _ in range(2):
            self.clone.restore()
            if backend == "gpu":
                import mujoco_warp as mjwarp
                import warp as wp

                actual = wp.zeros_like(self.clone.target_state)
                mjwarp.get_state(
                    self.rollout.sim.wp_model, self.rollout.sim.wp_data, actual, self.clone.sig
                )
                state_error = float((wp.to_torch(actual) - self.clone.target_tensor).abs().max())
                observation_error = float((self.rollout.observe() - observed).abs().max())
            else:
                states = []
                for d in self.rollout.data:
                    state = np.empty_like(before)
                    mujoco.mj_getState(self.rollout.m, d, state, self.clone.sig)
                    states.append(state)
                state_error = float(np.abs(np.array(states) - before).max())
                observation_error = float((self.rollout.q - env.q).abs().max())
            checks.append(
                {
                    "integration_state_max_error": state_error,
                    "observation_max_error": observation_error,
                }
            )
            _, evaluation = self.evaluate(controls, nominal[:n], deadline=deadline)
            predictions.append(evaluation)
        unchanged = bool(
            np.array_equal(before, integration_state(env, backend))
            and torch.equal(observed, env.observe())
            and all(torch.equal(v, getattr(env, k)) for k, v in buffers.items())
        )
        repeated = bool(torch.equal(predictions[0]["actions"], predictions[1]["actions"]))
        max_speed_error = float(
            (predictions[0]["crank_speed"] - predictions[1]["crank_speed"]).abs().max()
        )
        finite = all(bool(torch.isfinite(p["raw_cost"]).all()) for p in predictions)
        self.last_clone_check = {
            "passed": unchanged
            and finite
            and all(
                c["integration_state_max_error"] == 0 and c["observation_max_error"] <= 2e-5
                for c in checks
            ),
            "execution_unchanged": unchanged,
            "restore_checks": checks,
            "raw_costs_finite": finite,
            "repeated_feedback_actions_identical": repeated,
            "repeated_crank_speed_max_error_rad_s": max_speed_error,
            "repeatability_required": False,
            "repeatability_note": "IK is recomputed from predicted states, so GPU trajectory variation may change subsequent feedback actions; exact initial state copy and source isolation remain mandatory.",
            "backend": backend,
        }
        if not self.last_clone_check["passed"]:
            raise RuntimeError(f"Balance clone preflight failed: {self.last_clone_check}")
        return self.last_clone_check


class NativeBalanceBatch:
    """Construct explicit CPU rollout diagnostics, never production demonstrations."""

    @staticmethod
    def create(cfg, built, worlds):
        from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv

        class Batch(NativePedalingIlEnv):
            def __init__(self):
                super().__init__(cfg, built, worlds=worlds)

            def step(self, *args, **kwargs):
                obs, reward, terminated, truncated, info = super().step(*args, **kwargs)
                rotation, _, _ = self.state()
                terminated |= (torch.acos(rotation[:, 2, 2].clamp(-1, 1)) > cfg["fall_angle_rad"])[
                    :, None
                ]
                return obs, reward, terminated, truncated, info

        return Batch()
