"""Sampling MPC teacher for D's fixed stand; no gradients or crank actuation.

Kinematic phase targets are proposals only. Every executable plan is scored by
actual contact dynamics, from a cloned execution state, in a separate batch.
"""

import math
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from bicycle_sim.rl.whole_body import LEG


@dataclass(frozen=True)
class PedalingMpcSettings:
    candidates: int = 64
    horizon_steps: int = 64
    knots: int = 6
    iterations: int = 2
    execute_steps: int = 4
    elite_fraction: float = 0.125
    smoothing: float = 0.25
    arm_noise: float = 0.03
    finger_noise: float = 0.03
    leg_noise: float = 0.25
    waist_noise: float = 0.03
    minimum_std_fraction: float = 0.15
    structured_fraction: float = 0.75
    phase_speed_noise_fraction: float = 0.35
    phase_lead_noise_rad: float = 0.12
    contact_joint_noise_rad: float = 0.025
    reference_blend_s: float = 0.20
    structured_residual_scale: float = 0.15
    target_crank_speed_rad_s: float = 3.7
    startup_ramp_s: float = 1.0
    phase_lead_rad: float = 0.08
    progress_weight: float = 2.0
    speed_weight: float = 4.0
    reverse_speed_weight: float = 2.0
    foot_pose_weight: float = 2.0
    foot_position_weight: float = 3.0
    foot_position_scale_m: float = 0.025
    foot_load_weight: float = 4.0
    hand_opposition_weight: float = 4.0
    hand_pose_weight: float = 2.0
    hand_region_weight: float = 4.0
    body_weight: float = 2.0
    # Retired fields accepted for loading historical planner metadata only.
    foot_power_weight: float = 0.0
    negative_foot_power_weight: float = 0.0
    foot_power_scale_W: float = 10.0
    foot_force_weight: float = 0.5
    foot_force_scale_N: float = 350.0
    foot_load_threshold_N: float = 1.0
    contact_face_tolerance_m: float = 0.006
    contact_edge_tolerance_m: float = 0.002
    max_foot_error_m: float = 0.06
    terminal_foot_error_m: float = 0.06
    max_both_unloaded_s: float = 0.04
    max_each_unloaded_s: float = 0.30
    max_hand_ungrasped_s: float = 0.15
    target_limit_weight: float = 1.0
    action_change_weight: float = 0.02
    vehicle_speed_weight: float = 0.0
    target_vehicle_speed_mps: float = 2.0
    vehicle_startup_ramp_s: float = 3.0
    heading_weight: float = 0.0
    lateral_position_weight: float = 0.0
    min_demo_seconds: float = 5.0
    min_demo_net_turns: float = 1.0
    min_demo_net_foot_work_J: float = 1.0
    min_demo_each_foot_work_J: float = 0.1
    min_demo_forward_fraction: float = 0.6
    min_demo_hand_region_fraction: float = 0.9
    min_demo_both_hands_opposed_fraction: float = 0.6
    min_demo_each_foot_loaded_fraction: float = 0.4

    def __post_init__(self):
        for key in ("candidates", "horizon_steps", "knots", "iterations", "execute_steps"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.candidates < 4 or self.knots < 2 or self.execute_steps > self.horizon_steps:
            raise ValueError("Need >=4 candidates, >=2 knots and execute_steps <= horizon_steps")
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        for key in ("elite_fraction", "minimum_std_fraction"):
            if not 0 < getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in (0,1]")
        if not 0 <= self.smoothing < 1:
            raise ValueError("smoothing must be in [0,1)")
        for key in (
            "reference_blend_s",
            "phase_speed_noise_fraction",
            "phase_lead_noise_rad",
            "contact_joint_noise_rad",
            "target_crank_speed_rad_s",
            "startup_ramp_s",
            "target_vehicle_speed_mps",
            "vehicle_startup_ramp_s",
            "progress_weight",
            "foot_position_scale_m",
            "foot_power_scale_W",
            "foot_force_scale_N",
            "foot_load_threshold_N",
            "max_foot_error_m",
            "terminal_foot_error_m",
            "max_both_unloaded_s",
            "max_each_unloaded_s",
            "max_hand_ungrasped_s",
        ):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if self.terminal_foot_error_m > self.max_foot_error_m:
            raise ValueError("Terminal foot tolerance must not exceed the path tolerance")
        if not 0 <= self.structured_fraction <= 1 or not 0 < self.structured_residual_scale <= 1:
            raise ValueError("structured_fraction must be in [0,1], residual scale in (0,1]")
        for key in ("arm_noise", "finger_noise", "leg_noise", "waist_noise"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive; all action groups remain searchable")
        if (
            self.min_demo_seconds <= 0
            or self.min_demo_net_turns <= 0
            or self.min_demo_net_foot_work_J <= 0
            or self.min_demo_each_foot_work_J <= 0
        ):
            raise ValueError("Demonstration duration, turns and work thresholds must be positive")
        for key in (
            "min_demo_forward_fraction",
            "min_demo_hand_region_fraction",
            "min_demo_both_hands_opposed_fraction",
            "min_demo_each_foot_loaded_fraction",
        ):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0,1]")


def validate_planning_environment(cfg):
    from bicycle_sim.rl.d_curriculum import validate_d_config
    from bicycle_sim.rl.d_trainer import validate_trainer

    validate_d_config(cfg)
    validate_trainer(cfg)
    if cfg.get("transmission") is not None:
        from bicycle_sim.models.transmission import validate_transmission

        validate_transmission(cfg["transmission"])
    road = cfg.get("pedaling_planning_mode") == "supported_road"
    free_road = cfg.get("pedaling_planning_mode") == "unassisted_balance"
    if free_road:
        from bicycle_sim.control.balance_mpc import validate_environment

        validate_environment(cfg)
    if road or free_road:
        if cfg.get("d_stationary_trainer") is not None or cfg.get("d_load") is not None:
            raise ValueError("Road teacher requires a released frame and full road load")
        if cfg.get("d_curriculum_fixed_transitions") != 0:
            raise ValueError("Road teacher must keep full roll support throughout collection")
        if cfg.get("wheel_ground_rolling_friction_m", 0) <= 0:
            raise ValueError("Road teacher requires physical wheel-ground rolling resistance")
    if (not (road or free_road) and cfg.get("d_stationary_trainer") is None) or cfg.get(
        "leg_control_mode"
    ) not in (
        "rate_position",
        "direct_position",
    ):
        raise ValueError("This teacher requires the D fixed stand and position-controlled legs")
    if cfg.get("leg_control_mode") == "direct_position":
        rate = cfg.get("direct_leg_target_rate_rad_s")
        if (
            rate is None
            or not math.isfinite(rate)
            or rate <= 0
            or rate != cfg.get("leg_target_rate_rad_s")
        ):
            raise ValueError("Absolute planning requires the same finite target slew bound")
    if not cfg.get("whole_body_control") or cfg.get("crank_assistance_override") != 0:
        raise ValueError("Teacher requires whole-body control and exactly zero crank assistance")
    if (
        cfg.get("hand_closure_action_scale", 0) <= 0
        or min(cfg.get("waist_offset_limit_rad", [0])) <= 0
    ):
        raise ValueError("Teacher needs nonzero hand and waist action scales")
    if cfg.get("initial_speed_mps") != 0 or cfg.get("initial_crank_speed_rad_s") != 0:
        raise ValueError("Teacher collection must start from zero speed")


def expand_knots(knots, horizon):
    """C,K,A -> C,T,A. Smooth noise in time, rather than white noise each step."""
    return F.interpolate(
        knots.transpose(1, 2), size=horizon, mode="linear", align_corners=True
    ).transpose(1, 2)


def shift_plan(actions, executed):
    if not 0 < executed <= len(actions):
        raise ValueError("Invalid executed prefix length")
    return torch.cat((actions[executed:], actions[-1:].expand(executed, -1)), 0)


def planning_execution_action(env, search_action):
    """Keep rate proposals internal; execute/observe absolute targets for IL students."""
    if env.cfg.get("leg_control_mode") != "direct_position":
        return search_action
    from bicycle_sim.rl.whole_body import normalized_joint_targets

    action = search_action.clone()
    target = env.leg_target + search_action[..., LEG] * env.cfg["leg_target_rate_rad_s"] * env.dt
    target = target.clamp(env.leg_limits[:, 0], env.leg_limits[:, 1])
    action[..., LEG] = normalized_joint_targets(target, env.leg_limits)
    return action


def hold_actions(env):
    """Hold existing actuator targets, including arm/finger/waist offsets."""
    action = torch.zeros(35, device=env.device)
    action[:14] = env.offset[0] / env.cfg["arm_offset_limit_rad"]
    action[14:20] = (env.closure[0] - env.cfg["hand_nominal_closure"]) / env.cfg[
        "hand_closure_action_scale"
    ]
    action[32:35] = env.waist_offset[0] / env.waist_scale
    return action.clamp(-1, 1)


def kinematic_seed(env, settings, horizon):
    """Plan around a cyclic pose proposal; never write a simulated coordinate.

    The target ramp and phase lead avoid a zero-phase, zero-motion seed. Actual
    current crank phase anchors every replan. B's table is not a torque teacher.
    """
    from bicycle_sim.rl.rider_gpu_env import phase_reference

    times = (env.length[0].float() + torch.arange(1, horizon + 1, device=env.device)) * env.dt
    speeds = settings.target_crank_speed_rad_s * (times / settings.startup_ramp_s).clamp(0, 1)
    phases = env.q[0, env.crank_q] + settings.phase_lead_rad + torch.cumsum(speeds * env.dt, 0)
    desired = phase_reference(phases, env.maps["leg_table"])
    desired = desired.clamp(env.leg_limits[:, 0], env.leg_limits[:, 1])
    seed = hold_actions(env).expand(horizon, -1).clone()
    target = env.leg_target[0].clone()
    for i in range(horizon):
        seed[i, LEG] = ((desired[i] - target) / (env.cfg["leg_target_rate_rad_s"] * env.dt)).clamp(
            -1, 1
        )
        target = (target + seed[i, LEG] * env.cfg["leg_target_rate_rad_s"] * env.dt).clamp(
            env.leg_limits[:, 0], env.leg_limits[:, 1]
        )
    return seed


def proposal_candidates(mean, std, seed, hold, settings, generator):
    residual = (
        mean[None]
        + torch.randn(
            settings.candidates, settings.knots, 35, device=mean.device, generator=generator
        )
        * std[None]
    )
    residual[0] = mean
    residual[1] = 0  # Always re-evaluate the fresh kinematic seed.
    actions = (seed[None] + expand_knots(residual, len(seed))).clamp(-1, 1)
    actions[2] = hold  # Always re-evaluate a target-holding baseline.
    return residual, actions


def update_elites(residual, costs, mean, std, initial_std, settings):
    """Only physically valid candidates update the CEM proposal distribution."""
    valid = torch.isfinite(costs)
    count = min(int(valid.sum()), max(2, math.ceil(settings.candidates * settings.elite_fraction)))
    if count < 1:
        return mean, std
    indices = torch.topk(costs, count, largest=False).indices
    # Candidate 2 is an explicitly inserted hold sequence, not residual[2].
    indices = indices[indices != 2]
    if not len(indices):
        return mean, std
    elites = residual[indices]
    keep = settings.smoothing
    return (
        keep * mean + (1 - keep) * elites.mean(0),
        (keep * std + (1 - keep) * elites.std(0, unbiased=False)).clamp_min(
            initial_std * settings.minimum_std_fraction
        ),
    )


# These controller/episode buffers affect actions, observations or metrics even
# when qpos/qvel match. Full MuJoCo integration state is copied separately below.
ENV_BUFFERS = (
    "offset",
    "previous",
    "length",
    "returns",
    "leg_offset",
    "leg_target",
    "waist_offset",
    "assistance",
    "support_forces",
    "pedal_torque",
    "closure",
    "finger_forces",
    "wheel_ground_normal",
    "wheel_ground_torque",
    "wheel_ground_rolling_torque",
    "d_start_phase",
    "d_max_support",
    "d_max_auxiliary",
)
SPEED_BUFFERS = ("total", "good", "tail_good", "tail_count", "eligible_count")


class GpuPlanningClone:
    """Broadcast an execution world into a separate batch, with solver warmstart.

    Uses the installed MuJoCo-Warp full-state API, not a qpos-only reset. Restore
    integration state after forward as well: forward can update warmstart.
    """

    def __init__(self, execution, rollout):
        import mujoco
        import warp as wp

        from bicycle_sim.rl.rider_model import model_fingerprint

        if execution.num_envs != 1 or model_fingerprint(execution.m) != model_fingerprint(
            rollout.m
        ):
            raise ValueError("Planning clone requires one execution world and identical models")
        if execution.m.nplugin or execution.m.nhistory:
            raise ValueError("Planner state copy has not been validated for plugins/history")
        self.source, self.target = execution, rollout
        self.sig = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        size = mujoco.mj_stateSize(execution.m, self.sig)
        self.source_state = wp.zeros((1, size), dtype=wp.float32, device=execution.device)
        self.target_state = wp.zeros(
            (rollout.num_envs, size), dtype=wp.float32, device=execution.device
        )
        self.source_tensor = wp.to_torch(self.source_state)
        self.target_tensor = wp.to_torch(self.target_state)
        self.python_state = {}
        self.speed_state = {}

    def capture(self):
        import mujoco_warp as mjwarp

        mjwarp.get_state(
            self.source.sim.wp_model, self.source.sim.wp_data, self.source_state, self.sig
        )
        self.python_state = {name: getattr(self.source, name)[:1].clone() for name in ENV_BUFFERS}
        self.speed_state = {
            name: getattr(self.source.speed_metrics, name)[:1].clone() for name in SPEED_BUFFERS
        }
        self.clock = self.source.training_transitions
        self.target_tensor.copy_(self.source_tensor.expand_as(self.target_tensor))

    def restore(self):
        import mujoco_warp as mjwarp

        env = self.target
        # Integration state excludes contact/collision work buffers and solver
        # bookkeeping. Rebuild them from the same clean scratch on every trial,
        # rather than inheriting the preceding candidate or starting phase.
        # Use mjlab's captured reset graph; then restore *all* integration
        # fields, including the source warmstart, rather than zeroing it.
        env.sim.reset()
        mjwarp.set_state(env.sim.wp_model, env.sim.wp_data, self.target_state, self.sig)
        env.sim.forward()
        mjwarp.set_state(env.sim.wp_model, env.sim.wp_data, self.target_state, self.sig)
        for name, value in self.python_state.items():
            getattr(env, name).copy_(value.expand_as(getattr(env, name)))
        for name, value in self.speed_state.items():
            target = getattr(env.speed_metrics, name)
            target.copy_(value.expand_as(target))
        env.training_transitions = self.clock
        env.sim.data.overflow[:] = 0


def require_unassisted(env):
    # Reduce on device, then read one boolean rather than synchronizing the
    # host once per source. Keep all four checks at each control boundary.
    violation = torch.stack(
        (
            env.assistance.abs().max() > 1e-6,
            env.sim.data.actuator_force[:, env.crank_act].abs().max() > 1e-6,
            env.sim.data.xfrc_applied[:].abs().max() > 1e-6,
            env.sim.data.qfrc_applied[:].abs().max() > 1e-6,
        )
    ).any()
    if violation:
        raise RuntimeError("Planner detected crank assistance or an applied external wrench")


def require_planning_forces(env):
    if env.cfg.get("pedaling_planning_mode") == "supported_road":
        from bicycle_sim.rl.pedaling_dppo_rollout import require_roll_support_only

        require_roll_support_only(env)
    else:
        require_unassisted(env)


def rollout_rate_cost_terms(env, info, actions, settings):
    """Weighted cost rates; their physics-time integrals sum to the reported cost."""
    state = env.contact_geometry.measure(
        env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
    )
    target_speed = settings.target_crank_speed_rad_s * (
        env.length.float() * env.dt / settings.startup_ramp_s
    ).clamp(0, 1)
    speed = info["crank_speed_rad_s"]
    pelvis = env.sim.data.xpos[:, env.pelvis_body] - env.sim.data.geom_xpos[:, env.seat_geom]
    body_error = torch.linalg.vector_norm(pelvis - env._planning_body_offset, dim=-1)
    terms = {
        "speed": settings.speed_weight
        * ((speed - target_speed) / settings.target_crank_speed_rad_s).square().clamp_max(16),
        "reverse_speed": settings.reverse_speed_weight
        * (-speed / settings.target_crank_speed_rad_s).clamp_min(0).square().clamp_max(16),
        "foot_pose": settings.foot_pose_weight * (1 - state["foot_pose"].mean(-1)),
        "foot_position": settings.foot_position_weight
        * (state["foot_position_error_m"] / settings.foot_position_scale_m)
        .square()
        .clamp_max(16)
        .mean(-1),
        "foot_load": settings.foot_load_weight
        * (1 - info["correct_foot_loaded_fraction"]).mean(-1),
        "hand_opposition": settings.hand_opposition_weight
        * (1 - info["hand_opposed_substep_fraction"]).mean(-1),
        "hand_pose": settings.hand_pose_weight * (1 - state["hand_pose"].amin(-1)),
        "hand_region": settings.hand_region_weight * (1 - state["hand_region"].amin(-1)),
        "body": settings.body_weight * (body_error / 0.08).square().clamp_max(16),
        "target_limit": settings.target_limit_weight * state["limit_cost"],
        "action_change": settings.action_change_weight
        * (actions - env._planning_previous).square().mean(-1),
        "excess_foot_force": settings.foot_force_weight
        * (info["correct_foot_mean_normal_N"] / settings.foot_force_scale_N - 1)
        .clamp_min(0)
        .square()
        .mean(-1),
    }
    if env.cfg.get("pedaling_planning_mode") == "supported_road":
        rotation, velocity, _ = env.state()
        ramp = (env.length.float() * env.dt / settings.vehicle_startup_ramp_s).clamp(0, 1)
        terms["vehicle_speed"] = settings.vehicle_speed_weight * (
            (velocity[:, 0] - settings.target_vehicle_speed_mps * ramp)
            / settings.target_vehicle_speed_mps
        ).square().clamp_max(16)
        heading = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        terms["heading"] = settings.heading_weight * (heading / 0.35).square().clamp_max(16)
        terms["lateral_position"] = settings.lateral_position_weight * (
            (env.q[:, 1] - env.q0[1]) / 0.5
        ).square().clamp_max(16)
    return terms


def rollout_rate_cost(env, info, actions, settings):
    """Compatibility wrapper for the sum of weighted cost rates."""
    return sum(rollout_rate_cost_terms(env, info, actions, settings).values())


def progress_cost(progress, target_progress, settings):
    """Bounded target shortfall; spinning faster than the target earns no extra reward."""
    return settings.progress_weight * (1 - progress / target_progress.clamp_min(0.02)).clamp(0, 2)


def repeated_rollout_diagnostics(first, second):
    """Check paths, contact decisions, and phase-sensitive unmasked cost terms.

    Progress cost uses a small denominator during startup. Only that term may
    inherit the observed phase error times its recorded Lipschitz bound; other
    cost terms retain the ordinary tolerance. Legacy evaluations without term
    sensitivity metadata retain the original raw-cost comparison.
    """
    # The crank's unwrapped coordinate has an arbitrary origin. A relative
    # tolerance admits more error after every revolution and rejects the same
    # GPU contact-solver variation near zero. Use a fixed 0.0057 degree bound
    # for every phase, including cold starts and multi-turn recovery states.
    phase_atol = 1e-4
    report = {
        "repeated_comparison_tolerances": {
            "cost_atol": 1e-4,
            "crank_phase_atol_rad": phase_atol,
            "crank_phase_rtol": 0.0,
            "rtol": 1e-4,
        }
    }
    for name, key, atol, rtol in (
        ("cost", "raw_cost", 1e-4, 1e-4),
        ("crank_phase", "predicted_phases", phase_atol, 0.0),
    ):
        a, b = first[key], second[key]
        finite = torch.isfinite(a) & torch.isfinite(b)
        same_nonfinite = (~torch.isfinite(a)) & (~torch.isfinite(b)) & (a == b)
        close = finite & torch.isclose(a, b, atol=atol, rtol=rtol)
        if name == "cost":
            close |= same_nonfinite
        report[f"repeated_{name}_agrees"] = bool(close.all())
        report[f"repeated_{name}_max_error"] = (
            float((a[finite] - b[finite]).abs().max()) if finite.any() else None
        )
    report["repeated_raw_cost_agrees"] = report["repeated_cost_agrees"]
    # Near zero speed, progress_cost divides by a small target progress
    # (floored at 0.02 rad). A phase difference that passes the trajectory
    # check can therefore exceed the ordinary raw-cost tolerance. Account
    # only for the observed final-phase difference and the known Lipschitz
    # bound of that term, keeping every other cost term under the old gate.
    has_sensitivity = all("progress_cost_phase_sensitivity" in run for run in (first, second))
    if has_sensitivity:
        a, b = first["raw_cost"], second["raw_cost"]
        slope_a, slope_b = (run["progress_cost_phase_sensitivity"] for run in (first, second))
        phase_error = (first["predicted_phases"][-1] - second["predicted_phases"][-1]).abs()
        allowance = torch.maximum(slope_a, slope_b) * phase_error
        terms_a, terms_b = first["cost_terms"], second["cost_terms"]
        sensitivity_agrees = bool(
            torch.isfinite(slope_a).all()
            and torch.isfinite(slope_b).all()
            and (slope_a >= 0).all()
            and torch.equal(slope_a, slope_b)
        )

        def cost_close(x, y, extra=0):
            return bool(
                (
                    torch.isfinite(x)
                    & torch.isfinite(y)
                    & ((x - y).abs() <= 1e-4 + 1e-4 * y.abs() + extra)
                ).all()
            )

        nonprogress_agrees = terms_a.keys() == terms_b.keys() and all(
            cost_close(terms_a[key], terms_b[key]) for key in terms_a if key != "progress"
        )
        # Check the sum independently too; many small component differences
        # must not bypass the original non-progress cost tolerance.
        nonprogress_agrees = nonprogress_agrees and cost_close(
            a - terms_a["progress"], b - terms_b["progress"]
        )
        progress_agrees = cost_close(terms_a["progress"], terms_b["progress"], allowance)
        report.update(
            repeated_cost_comparison="phase_sensitivity_adjusted",
            repeated_progress_sensitivity_agrees=sensitivity_agrees,
            repeated_nonprogress_cost_agrees=nonprogress_agrees,
            repeated_progress_cost_agrees=progress_agrees,
            repeated_progress_cost_max_allowance=float(allowance.max())
            if torch.isfinite(allowance).all()
            else None,
            repeated_cost_agrees=bool(
                sensitivity_agrees
                and nonprogress_agrees
                and progress_agrees
                and cost_close(a, b, allowance)
            ),
        )
    else:
        report["repeated_cost_comparison"] = "raw_cost"
    report["repeated_rejections_agree"] = all(
        torch.equal(first["rejections"][key], second["rejections"][key])
        for key in first["rejections"]
    )
    report["repeated_rollouts_agree"] = all(
        report[key]
        for key in (
            "repeated_cost_agrees",
            "repeated_crank_phase_agrees",
            "repeated_rejections_agree",
        )
    )
    return report


def clone_state_checks_pass(report):
    """Hard clone correctness, independent of the GPU's numerical repeatability."""
    checks = report.get("restore_checks", [])
    return bool(
        report.get("execution_unchanged") is True
        and len(checks) == 2
        and all(
            c.get("integration_state_max_error") == 0
            and math.isfinite(c.get("observation_max_error", math.inf))
            and c["observation_max_error"] <= 2e-5
            for c in checks
        )
        and report.get("repeated_raw_costs_finite") is True
        and report.get("repeated_controls_identical") is True
    )


def complete_clone_check(report, *, require_repeatability):
    """Keep a strict diagnostic result even when stochastic GPU probes are allowed."""
    report["repeatability_required"] = require_repeatability
    report["clone_state_verified"] = clone_state_checks_pass(report)
    report["passed"] = bool(
        report["clone_state_verified"]
        and (not require_repeatability or report.get("repeated_rollouts_agree") is True)
    )
    report["passed_scope"] = "state_copy_and_execution_isolation"
    if report["passed"] and not report.get("repeated_rollouts_agree"):
        report["repeatability_warning"] = (
            "GPU repeatability diagnostic failed; state copies and execution isolation passed. "
            "This is not a deterministic simulator; actual demonstration contact/motion gates still apply."
        )
    return report


def accepted_clone_check(report):
    """Accept legacy strict checks or explicitly verified stochastic-GPU checks."""
    if report.get("passed") is not True or report.get("execution_unchanged") is not True:
        return False
    if "clone_state_verified" in report:
        return bool(
            report["clone_state_verified"] is True
            and clone_state_checks_pass(report)
            and (
                report.get("repeatability_required") is False
                or report.get("repeated_rollouts_agree") is True
            )
        )
    return report.get("repeated_rollouts_agree") is True


def clone_substep_diagnostics(first, second, crank_q, dt):
    """Locate divergence in real 2 ms steps rather than only control boundaries."""
    error = (first["qpos"][:, :, crank_q] - second["qpos"][:, :, crank_q]).abs()
    divergent = (error > 1e-4).nonzero()
    point = divergent[0].tolist() if len(divergent) else None
    return {
        "substeps": len(error),
        "physics_dt_s": dt,
        "crank_error_threshold_rad": 1e-4,
        "max_crank_phase_error_rad": float(error.max()),
        "max_qvel_component_error": float((first["qvel"] - second["qvel"]).abs().max()),
        "first_crank_divergence_substep": point[0] + 1 if point else None,
        "first_crank_divergence_time_s": (point[0] + 1) * dt if point else None,
        "first_divergent_world": point[1] if point else None,
    }


class PedalingSamplingMpc:
    foot_position_is_hard = True
    runtime_force_checks = True

    def __init__(
        self,
        execution,
        rollout,
        settings,
        *,
        seed=42,
        clone_factory=None,
        require_repeatability=True,
    ):
        self.execution, self.rollout, self.settings = execution, rollout, settings
        self.require_repeatability = require_repeatability
        self._checking_clone_restore = False
        if rollout.num_envs != settings.candidates:
            raise ValueError("Rollout world count must equal candidate count")
        validate_planning_environment(execution.cfg)
        if execution.cfg.get("pedaling_planning_mode") == "supported_road" and (
            execution.m.neq or rollout.m.neq
        ):
            raise ValueError("Road planner must not contain frame/rider equality constraints")
        self.clone = (clone_factory or GpuPlanningClone)(execution, rollout)
        from bicycle_sim.control.pedaling_contact import PedalingContactMonitor

        self.execution_contacts = PedalingContactMonitor(1, execution.device, settings)
        self.rollout_contacts = PedalingContactMonitor(rollout.num_envs, rollout.device, settings)
        for env in (execution, rollout):
            env._planning_pedal_halfsize = torch.tensor(
                env.m.geom_size[env.contact_geometry.pedals],
                dtype=torch.float32,
                device=env.device,
            )
        self.generator = torch.Generator(device=execution.device).manual_seed(seed)
        self.warm_actions = None
        self.warm_parameters = None
        self.noise = torch.tensor(
            [settings.arm_noise] * 14
            + [settings.finger_noise] * 6
            + [settings.leg_noise] * 12
            + [settings.waist_noise] * 3,
            device=execution.device,
        ).expand(settings.knots, -1)
        self.rollout._planning_body_offset = (
            execution.sim.data.xpos[0, execution.pelvis_body]
            - execution.sim.data.geom_xpos[0, execution.seat_geom]
        ).clone()

    def action_for_environment(self, env, search_action):
        """Map a proposal to the real command; subclasses may add feedback arms."""
        return planning_execution_action(env, search_action)

    def extra_rate_cost_terms(self, env, info, executed):
        """Optional costs evaluated in the same predicted physical state."""
        return {}

    def candidate_contact_failure(self, env, metrics):
        return metrics["contact_constraint_failure"]

    def candidate_physical_failure(self, env, terminated):
        return terminated[:, 0]

    def reset_feedback(self):
        """Reset optional feedback diagnostics after a fresh physical start."""

    def extra_execution_fields(self):
        """Optional per-world tensor diagnostics for recorded real transitions."""
        return {}

    def execute(self, action, *, substep_callback=None):
        """Execute only actions in the real world; retain substep contact-loss history."""
        self.execution_contacts.begin_step()
        action = self.action_for_environment(self.execution, action)

        def sample(current, speed_before):
            self.execution_contacts.sample_gpu(current, speed_before)
            substep_callback(current, speed_before)

        obs, reward, terminated, truncated, info = self.execution.step(
            action,
            substep_callback=sample if substep_callback else self.execution_contacts.sample_gpu,
        )
        info.update(self.execution_contacts.metrics())
        if self.runtime_force_checks:
            require_planning_forces(self.execution)
        return obs, reward, terminated, truncated, info

    def evaluate(self, actions, *, trace_substeps=False, deadline=None):
        env, s = self.rollout, self.settings
        self.clone.restore()
        if getattr(self, "_checking_clone_restore", False):
            self._verify_restored_clone()
        self.rollout_contacts.reset(self.execution_contacts)
        initial_phase = env.q[:, env.crank_q].clone()
        costs = torch.zeros(env.num_envs, device=env.device)
        target_progress = torch.zeros_like(costs)
        cost_terms = {}
        failed = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        physical_failed = torch.zeros_like(failed)
        contact_failed = torch.zeros_like(failed)
        max_both_unloaded = torch.zeros_like(costs)
        max_each_unloaded = torch.zeros(env.num_envs, 2, device=env.device)
        max_hand_ungrasped = torch.zeros_like(max_each_unloaded)
        predicted_phases = []
        trace = {"qpos": [], "qvel": [], "ctrl": []}

        def sample_trace(current, speed_before):
            self.rollout_contacts.sample_gpu(current, speed_before)
            trace["qpos"].append(current.q.clone())
            trace["qvel"].append(current.v.clone())
            trace["ctrl"].append(current.sim.data.ctrl[:].clone())

        callback = sample_trace if trace_substeps else self.rollout_contacts.sample_gpu
        loaded_time = torch.zeros(env.num_envs, 2, device=env.device)
        max_foot_error = torch.zeros_like(loaded_time)
        for t in range(actions.shape[1]):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Planning wall-time budget exhausted")
            env._planning_previous = env.previous.clone()
            self.rollout_contacts.begin_step()
            executed = self.action_for_environment(env, actions[:, t])
            _, _, terminated, _, info = env.step(executed, substep_callback=callback)
            info.update(self.rollout_contacts.metrics())
            predicted_phases.append(env.q[:, env.crank_q].clone())
            loaded_time += info["correct_foot_loaded_fraction"] * env.dt
            max_foot_error = torch.maximum(max_foot_error, info["max_foot_position_error_m"])
            max_both_unloaded = torch.maximum(max_both_unloaded, info["max_both_unloaded_s"])
            max_each_unloaded = torch.maximum(max_each_unloaded, info["max_each_unloaded_s"])
            max_hand_ungrasped = torch.maximum(max_hand_ungrasped, info["max_hand_ungrasped_s"])
            if self.runtime_force_checks:
                require_planning_forces(env)
            physical_failed |= self.candidate_physical_failure(env, terminated)
            contact_failed |= self.candidate_contact_failure(env, info)
            failed |= physical_failed | contact_failed
            rates = rollout_rate_cost_terms(env, info, executed, s)
            rates.update(self.extra_rate_cost_terms(env, info, executed))
            costs += sum(rates.values()) * env.dt
            for key, rate in rates.items():
                cost_terms[key] = cost_terms.get(key, torch.zeros_like(costs)) + rate * env.dt
            target_progress += (
                s.target_crank_speed_rad_s
                * (env.length.float() * env.dt / s.startup_ramp_s).clamp(0, 1)
                * env.dt
            )
        progress = env.q[:, env.crank_q] - initial_phase
        cost_terms["progress"] = progress_cost(progress, target_progress, s)
        costs += cost_terms["progress"]
        terminal_error = env.contact_geometry.measure(
            env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
        )["foot_position_error_m"]
        terminal = (
            terminal_error.amax(-1) > s.terminal_foot_error_m
            if self.foot_position_is_hard
            else torch.zeros_like(failed)
        )
        raw_cost = costs.clone()
        rejections = {
            "physical_failure": physical_failed,
            "contact_failure": contact_failed.clone(),
            "foot_position": (max_foot_error.amax(-1) > s.max_foot_error_m)
            if self.foot_position_is_hard
            else torch.zeros_like(failed),
            "both_feet_unloaded": max_both_unloaded > s.max_both_unloaded_s + 1e-7,
            "one_foot_unloaded": max_each_unloaded.amax(-1) > s.max_each_unloaded_s + 1e-7,
            "hand_ungrasped": max_hand_ungrasped.amax(-1) > s.max_hand_ungrasped_s + 1e-7,
            "terminal_foot_position": terminal,
            "nonfinite_cost": ~torch.isfinite(raw_cost),
        }
        costs[failed | terminal | ~torch.isfinite(costs)] = torch.inf
        self.last_evaluation = {
            "raw_cost": raw_cost,
            "cost_terms": cost_terms,
            "progress_cost_phase_sensitivity": s.progress_weight / target_progress.clamp_min(0.02),
            "rejections": rejections,
            "physical_failure": physical_failed,
            "contact_failure": contact_failed.clone(),
            "terminal_contact_failure": terminal,
            "terminal_foot_error_m": terminal_error,
            "max_both_unloaded_s": max_both_unloaded,
            "max_each_unloaded_s": max_each_unloaded,
            "max_hand_ungrasped_s": max_hand_ungrasped,
            "progress_rad": progress,
            "predicted_phases": torch.stack(predicted_phases),
            "each_correct_foot_loaded_fraction": loaded_time / (actions.shape[1] * env.dt),
            "max_foot_error_m": max_foot_error,
        }
        if trace_substeps:
            self.last_evaluation["substep_trace"] = {k: torch.stack(v) for k, v in trace.items()}
        return costs

    def candidate_diagnostics(self, index):
        evaluation = self.last_evaluation
        record = {
            "cost_terms": {
                key: float(value[index]) if torch.isfinite(value[index]) else None
                for key, value in evaluation["cost_terms"].items()
            },
            "rejection_reasons": [
                key for key, value in evaluation["rejections"].items() if value[index]
            ],
            **{
                key: evaluation[key][index].cpu().tolist()
                for key in (
                    "raw_cost",
                    "progress_cost_phase_sensitivity",
                    "terminal_foot_error_m",
                    "max_foot_error_m",
                    "max_both_unloaded_s",
                    "max_each_unloaded_s",
                    "max_hand_ungrasped_s",
                    "progress_rad",
                    "each_correct_foot_loaded_fraction",
                )
            },
        }
        if not math.isfinite(record["raw_cost"]):
            record["raw_cost"] = None
        return record

    def _verify_restored_clone(self):
        import mujoco_warp as mjwarp
        import warp as wp

        actual_wp = wp.zeros_like(self.clone.target_state)
        mjwarp.get_state(
            self.rollout.sim.wp_model, self.rollout.sim.wp_data, actual_wp, self.clone.sig
        )
        state_error = float((wp.to_torch(actual_wp) - self.clone.target_tensor).abs().max())
        observation_error = float((self.rollout.observe() - self.execution.observe()).abs().max())
        report = self.last_clone_check
        report.setdefault("restore_checks", []).append(
            {
                "integration_state_max_error": state_error,
                "observation_max_error": observation_error,
            }
        )
        report["integration_state_max_error"] = max(
            state_error, report.get("integration_state_max_error", 0)
        )
        report["observation_max_error"] = max(
            observation_error, report.get("observation_max_error", 0)
        )
        if state_error != 0 or not math.isfinite(observation_error) or observation_error > 2e-5:
            report["failure_reason"] = "initial_clone_mismatch"
            raise RuntimeError(
                f"Planning clone mismatch: state={state_error}, observation={observation_error}"
            )

    def check_clone_consistency(self):
        """Verify each restored state; diagnose GPU repeatability separately."""
        import mujoco_warp as mjwarp

        self.last_clone_check = {
            "passed": False,
            "scratch_reset_before_restore": isinstance(self.clone, GpuPlanningClone),
        }
        self.clone.capture()
        original = self.clone.source_tensor.clone()
        observed = self.execution.observe().clone()
        report = self.last_clone_check
        self.last_clone_trace = {}
        actions = (
            hold_actions(self.execution)
            .expand(self.settings.candidates, min(4, self.settings.horizon_steps), -1)
            .clone()
        )
        self._checking_clone_restore = True
        try:
            first_costs = self.evaluate(actions, trace_substeps=True)
            first = self.last_evaluation
            report["first_hold_candidates"] = [
                self.candidate_diagnostics(i) for i in range(len(first_costs))
            ]
            second_costs = self.evaluate(actions, trace_substeps=True)
            second = self.last_evaluation
        finally:
            self._checking_clone_restore = False
        report["second_hold_candidates"] = [
            self.candidate_diagnostics(i) for i in range(len(second_costs))
        ]
        report.update(repeated_rollout_diagnostics(first, second))
        report["repeated_raw_costs_finite"] = bool(
            torch.isfinite(first["raw_cost"]).all() and torch.isfinite(second["raw_cost"]).all()
        )
        report["repeated_controls_identical"] = bool(
            torch.equal(
                first["substep_trace"]["ctrl"],
                second["substep_trace"]["ctrl"],
            )
        )
        report["substep_diagnostics"] = clone_substep_diagnostics(
            first["substep_trace"],
            second["substep_trace"],
            self.execution.crank_q,
            self.execution.m.opt.timestep,
        )
        self.last_clone_trace = {
            f"{prefix}_{k}": v.cpu().numpy()
            for prefix, run in (("first", first), ("second", second))
            for k, v in run["substep_trace"].items()
        }
        self.last_clone_trace.update(
            physics_dt_s=float(self.execution.m.opt.timestep),
            crank_q_index=int(self.execution.crank_q),
            search_actions=actions.cpu().numpy(),
        )
        report["nominal_hold_feasible"] = bool(
            torch.isfinite(first_costs).all() and torch.isfinite(second_costs).all()
        )
        mjwarp.get_state(
            self.execution.sim.wp_model,
            self.execution.sim.wp_data,
            self.clone.source_state,
            self.clone.sig,
        )
        report["execution_unchanged"] = bool(
            torch.equal(original, self.clone.source_tensor)
            and torch.equal(observed, self.execution.observe())
        )
        if not report["execution_unchanged"]:
            report["failure_reason"] = "execution_world_modified"
            raise RuntimeError("Planning modified the execution world")
        if not report["repeated_raw_costs_finite"]:
            report["failure_reason"] = "nonfinite_probe_cost"
            raise RuntimeError("Clone probe produced nonfinite raw rollout costs")
        if not report["repeated_controls_identical"]:
            report["failure_reason"] = "probe_control_mismatch"
            raise RuntimeError(
                "Identical clone probes produced different actuator controls; inspect clone_substeps.npz"
            )
        complete_clone_check(report, require_repeatability=self.require_repeatability)
        if not report["passed"]:
            report["failure_reason"] = "repeated_rollout_mismatch"
            raise RuntimeError(
                "Repeated candidate rollouts disagree: "
                f"cost_error={report['repeated_cost_max_error']}, "
                f"phase_error={report['repeated_crank_phase_max_error']}, "
                f"rejections_agree={report['repeated_rejections_agree']}; see clone_check.json"
            )
        return report

    def feasibility_summary(self, costs, indices=None):
        evaluation = self.last_evaluation
        if indices is None:
            indices = slice(None)
        finite = torch.isfinite(costs[indices])
        forward = evaluation["progress_rad"][indices] > 0.10
        return {
            "candidates": len(costs[indices]),
            "valid": int(finite.sum()),
            "valid_forward_over_0_1_rad": int((finite & forward).sum()),
            "best_cost": float(costs[indices][finite].min()) if finite.any() else None,
        }

    def plan(self, *, deadline=None):
        from bicycle_sim.control.pedaling_proposals import (
            PARAMETER_COUNT,
            decode_parameters,
            sample_structured,
            update_parameter_elites,
        )

        env, s = self.execution, self.settings
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Planning wall-time budget exhausted")
        horizon = min(s.horizon_steps, env.max_steps - int(env.length[0]))
        if horizon < 1:
            return None, {"reason": "episode_horizon_reached"}
        self.clone.capture()
        seed = kinematic_seed(env, s, horizon)
        mean = torch.zeros(s.knots, 35, device=env.device)
        if self.warm_actions is not None:
            warm = self.warm_actions
            if len(warm) < horizon:
                warm = torch.cat((warm, warm[-1:].expand(horizon - len(warm), -1)))
            mean = F.interpolate(
                (warm[:horizon] - seed).T[None], size=s.knots, mode="linear", align_corners=True
            )[0].T
        std = self.noise.clone()
        count = (
            min(s.candidates - 3, max(1, round((s.candidates - 3) * s.structured_fraction)))
            if s.structured_fraction
            else 0
        )
        parameter_mean = getattr(self, "warm_parameters", None)
        parameter_mean = (
            parameter_mean.clone()
            if parameter_mean is not None
            else torch.zeros(PARAMETER_COUNT, device=env.device)
        )
        parameter_std = torch.ones_like(parameter_mean)
        structured_slice = slice(3, 3 + count)
        families = (
            ["warm", "kinematic", "hold"]
            + ["structured"] * count
            + ["residual"] * (s.candidates - 3 - count)
        )
        best_cost, best_actions, best_predicted_phases = float("inf"), None, None
        best_diagnostics, best_origin, best_parameters = None, None, None
        iteration_reports = []
        hold = hold_actions(env)
        for _ in range(s.iterations):
            residual, candidates = proposal_candidates(mean, std, seed, hold, s, self.generator)
            if count:
                parameters, candidates[structured_slice] = sample_structured(
                    env,
                    s,
                    horizon,
                    count,
                    parameter_mean,
                    parameter_std,
                    self.noise,
                    hold,
                    self.generator,
                )
            costs = self.evaluate(
                candidates, **({"deadline": deadline} if deadline is not None else {})
            )
            index = int(costs.argmin())
            value = float(costs[index])
            if value < best_cost:
                best_cost, best_actions = value, candidates[index].clone()
                best_predicted_phases = self.last_evaluation["predicted_phases"][:, index].clone()
                best_diagnostics = self.candidate_diagnostics(index)
                best_origin = families[index]
                best_parameters = None
                if 3 <= index < 3 + count:
                    best_parameters = {
                        key: tensor[0].cpu().tolist()
                        for key, tensor in decode_parameters(
                            parameters[index - 3 : index - 2], s
                        ).items()
                    }
            evaluation = self.last_evaluation
            forward_candidates = torch.isfinite(costs) & (evaluation["progress_rad"] > 0.10)
            drive_index = (
                int(costs.masked_fill(~forward_candidates, torch.inf).argmin())
                if forward_candidates.any()
                else None
            )
            iteration_reports.append(
                {
                    "valid_candidates": int(torch.isfinite(costs).sum()),
                    "best_candidate_index": index if math.isfinite(value) else None,
                    "best_candidate_origin": families[index] if math.isfinite(value) else None,
                    "best_diagnostics": self.candidate_diagnostics(index)
                    if math.isfinite(value)
                    else None,
                    "best_forward_diagnostics": self.candidate_diagnostics(drive_index)
                    if drive_index is not None
                    else None,
                    "seed_diagnostics": self.candidate_diagnostics(1),
                    "hold_diagnostics": self.candidate_diagnostics(2),
                    "structured_nominal_diagnostics": self.candidate_diagnostics(
                        4 if count > 1 else 3
                    )
                    if count
                    else None,
                    "feasibility": self.feasibility_summary(costs),
                    "family_feasibility": {
                        family: self.feasibility_summary(
                            costs,
                            torch.tensor(
                                [i for i, name in enumerate(families) if name == family],
                                device=env.device,
                                dtype=torch.long,
                            ),
                        )
                        for family in dict.fromkeys(families)
                    },
                    "rejection_counts": {
                        key: int(mask.sum()) for key, mask in evaluation["rejections"].items()
                    },
                    "best_cost": value if math.isfinite(value) else None,
                    "seed_cost": float(costs[1]) if torch.isfinite(costs[1]) else None,
                    "hold_cost": float(costs[2]) if torch.isfinite(costs[2]) else None,
                    "seed_predicted_progress_rad": float(evaluation["progress_rad"][1]),
                    "best_predicted_each_foot_loaded_fraction": evaluation[
                        "each_correct_foot_loaded_fraction"
                    ][index]
                    .cpu()
                    .tolist()
                    if math.isfinite(value)
                    else None,
                    "contact_rejected": int(evaluation["contact_failure"].sum()),
                    "terminal_contact_rejected": int(evaluation["terminal_contact_failure"].sum()),
                    "best_predicted_progress_rad": float(evaluation["progress_rad"][index])
                    if math.isfinite(value)
                    else None,
                }
            )
            # The structured paths are not seed+residual; exclude them from the
            # legacy residual update so unrelated parameterizations cannot mix.
            residual_costs = costs.clone()
            residual_costs[structured_slice] = torch.inf
            mean, std = update_elites(residual, residual_costs, mean, std, self.noise, s)
            if count:
                parameter_mean, parameter_std = update_parameter_elites(
                    parameters, costs[structured_slice], parameter_mean, parameter_std, s
                )
        if best_actions is None:
            self.warm_actions, self.warm_parameters = None, None
            return None, {
                "reason": "all_candidates_failed",
                "horizon_steps": horizon,
                "iterations": iteration_reports,
            }
        execute = min(s.execute_steps, horizon)
        self.warm_actions = shift_plan(best_actions, execute)
        self.warm_parameters = parameter_mean.clone() if count else None
        return best_actions[:execute], {
            "horizon_steps": horizon,
            "best_cost": best_cost,
            "best_candidate_origin": best_origin,
            "best_parameters": best_parameters,
            "best_diagnostics": best_diagnostics,
            "iterations": iteration_reports,
            "predicted_execution_crank_rad": best_predicted_phases[:execute].cpu().tolist(),
        }
