"""Independent parallel first-episode evaluations with per-world action queues."""

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.control.pedaling_startup import evaluation_noise_seeds, qualify_startup
from bicycle_sim.rl.contact_power import CONTACT_ONLY_PROTOCOL
from bicycle_sim.rl.pedaling_evaluation_report import (
    ROAD_MIN_NET_TURNS,
    episode_report,
    print_episode_report,
)
from bicycle_sim.rl.pedaling_recovery import contact_recovery_report, episode_termination_report

ROAD_PROTOCOL = "supported_road_zero_speed_v2_net8"


def road_startup_metrics(rows, cfg, dt, max_steps):
    """Same fixed grace/tail speed bands as EpisodeSpeedMetrics; no early-exit bias."""
    objective = cfg["speed_objective"]
    speed = np.asarray([row["forward_speed_mps"] for row in rows])
    length = np.arange(1, len(rows) + 1)
    good = (speed >= objective["minimum_mps"]) & (speed <= objective["maximum_mps"])
    eligible = length > round(objective.get("startup_grace_seconds", 0) / dt)
    tail = length > max_steps - max(1, round(objective["success_tail_seconds"] / dt))
    fraction = float(np.sum(good & eligible) / max(1, eligible.sum()))
    tail_fraction = float(np.sum(good & tail) / max(1, tail.sum()))
    full = len(rows) == max_steps and not rows[-1]["terminated"]
    score = np.exp(-(((speed - objective["target_mps"]) / objective["reward_sigma_mps"]) ** 2))
    rest = math.exp(-((objective["target_mps"] / objective["reward_sigma_mps"]) ** 2))
    # Unobserved future after an early failure contributes zero, rather than
    # letting one short burst outrank a sustained complete episode.
    budget_score = float(np.clip((score - rest) / (1 - rest), 0, 1).sum() / max_steps)
    return {
        "speed_qualified": full
        and fraction >= objective.get("success_fraction_after_grace", objective["success_fraction"])
        and tail_fraction >= objective["success_fraction"],
        "mean_forward_speed_mps": float(speed.mean()) if len(speed) else 0.0,
        "final_forward_speed_mps": float(speed[-1]) if len(speed) else 0.0,
        "forward_distance_m": float(speed.sum() * dt),
        "speed_in_band_fraction_after_grace": fraction,
        "tail_speed_in_band_fraction": tail_fraction,
        "full_budget_target_speed_score": budget_score,
    }


@torch.no_grad()
def evaluate_policy(
    policy, stand, *, steps, seed, output, explore=False, promotion_profile=None, world_seeds=None
):
    """Finished worlds reset immediately; live worlds keep their 4-step clock."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    env = stand.env
    road = getattr(stand, "supported_road", False)
    mujoco.mj_saveLastXML(str(output / "scene.xml"), env.m)
    if steps > env.max_steps:
        raise ValueError("Evaluation exceeds the actual episode horizon")
    n, device = stand.num_envs, stand.device
    contact_termination_enabled = getattr(stand, "terminate_on_contact_failure", True)
    if promotion_profile is not None:
        from bicycle_sim.rl.pedaling_promotion import validate_promotion_profile

        promotion_profile = validate_promotion_profile(promotion_profile)
        if not road or not contact_termination_enabled:
            raise ValueError(
                "Formal stage promotion requires road evaluation with contact termination"
            )
    stand.reset_count.zero_()
    observation = stand.reset(torch.arange(n, device=device))
    history = observation[:, None].repeat(1, policy.settings.observation_horizon, 1)
    phase_count = len(stand.initialization)
    if world_seeds is None:
        world_seeds = evaluation_noise_seeds(seed, phase_count, n)
    elif len(world_seeds) != n or any(type(s) is not int or s < 0 for s in world_seeds):
        raise ValueError("Explicit sampling seeds must match evaluation worlds")
    generators = [torch.Generator(device=device).manual_seed(s) for s in world_seeds]
    noise_generator = torch.Generator(device=device).manual_seed(seed + 1000003)
    pending = torch.zeros(n, policy.settings.execution_horizon, 35, device=device)
    position = torch.full((n,), policy.settings.execution_horizon, device=device, dtype=torch.long)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    first_episode_chunk_calls = torch.zeros(n, dtype=torch.long, device=device)
    rewards = torch.zeros(n, device=device)
    rows = [[] for _ in range(n)]
    frames = []
    started = time.monotonic()
    if not contact_termination_enabled:
        print(
            "[恢复诊断] 接触超限继续执行，不施加接触失败终止惩罚；物理失败仍终止。"
            "原严格验收仍保留；本次诊断不用于课程晋级。"
            "恢复接触定义：误差/失载回到原阈值内、每脚加载及每手对握在每控制步均>=50%、"
            "双手在区域内，连续维持0.5s；这不等于已恢复持续踩踏。",
            flush=True,
        )
    moving = bool(getattr(stand, "moving_start", None))
    required_turns = (
        2 * max(1, env.max_steps * stand.dt / 8) if moving else ROAD_MIN_NET_TURNS if road else 2.0
    )
    print(
        f"[评估开始] 模式={'探索采样' if explore else 'DDIM固定噪声'}；环境数={n}；"
        f"完整回合={env.max_steps * stand.dt:g}s；采样种子={world_seeds}；"
        f"曲柄净正转要求={promotion_profile['min_net_crank_turns'] if promotion_profile else required_turns:g}圈；"
        f"起始相位={[s['phase_deg'] for s in stand.initialization]}度；"
        f"预测={policy.settings.prediction_horizon}步({policy.settings.prediction_horizon * stand.dt:g}s)；"
        f"执行={policy.settings.execution_horizon}步({policy.settings.execution_horizon * stand.dt:g}s)；"
        f"平衡辅助={getattr(stand, 'cfg', {}).get('d_balance_support_scale', 1.0):.0%}；无曲柄电机辅助。"
        "中途仅显示当前进度，首回合结束后冻结指标。",
        flush=True,
    )

    if promotion_profile is not None:
        after_grace = stand.cfg["speed_objective"].get(
            "success_fraction_after_grace", stand.cfg["speed_objective"]["success_fraction"]
        )
        print(
            f"[本级验收] {promotion_profile['name']}：末5s车速达标比例>={promotion_profile['min_tail_speed_fraction']:.0%}；"
            f"起步宽限后的速度占比={f'要求>={after_grace:.0%}' if promotion_profile['require_full_speed'] else '仅观察，不影响本级晋级'}。"
            "结果另存原严格最终验收，不混用两种通过数。",
            flush=True,
        )

    def report_for(i, ended, *, strict=False):
        report = episode_report(
            rows[i],
            dt=stand.dt,
            max_steps=env.max_steps,
            settings=stand.monitor.settings,
            backend="gpu" if stand.backend == "gpu" else "native",
            finished=ended,
            road_metrics=road_startup_metrics(rows[i], stand.cfg, stand.dt, env.max_steps)
            if road
            else None,
            objective=stand.cfg["speed_objective"] if road else None,
            promotion_profile=None if strict else promotion_profile,
            minimum_net_turns=required_turns if moving else None,
        )
        report["contact_termination_enabled"] = contact_termination_enabled
        return report

    def capture(valid, ended=None, truncated=None, physical_terminated=None, physical_info=None):
        rotation, velocity, omega = env.state()
        geometry = env.contact_geometry.measure(
            env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
        )
        values = {
            "qpos": env.q,
            "qvel": env.v,
            "action": env.previous,
            "roll_rad": torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2]),
            "roll_rate_rad_s": omega[:, 0],
            "tilt_rad": torch.acos(rotation[:, 2, 2].clamp(-1, 1)),
            "speed_mps": velocity[:, 0],
            "actual_steer_rad": env.q[:, env.steer_q],
            "desired_steer_rad": torch.full((n,), float("nan"), device=device),
            "time_s": torch.full((n,), step * stand.dt, device=device),
            "episode_id": torch.zeros(n, device=device, dtype=torch.long),
            "support_normal_force_N": env.support_forces,
            "finger_normal_force_N": env.finger_forces,
            "crank_speed_rad_s": env.v[:, env.spins[0]],
            "motor_torque_Nm": env.sim.data.actuator_force[:, env.crank_act],
            "crank_assistance": env.assistance,
            "d_hand_region_score": geometry["hand_region"],
            "d_foot_pose_quality": geometry["foot_pose"],
            "d_grasp_pose_quality": geometry["hand_pose"],
            "terminated": torch.zeros(n, dtype=torch.bool, device=device)
            if ended is None
            else ended,
            "truncated": torch.zeros(n, dtype=torch.bool, device=device)
            if truncated is None
            else truncated,
            "valid_first_episode": valid,
            "physical_terminated": torch.zeros(n, dtype=torch.bool, device=device)
            if physical_terminated is None
            else physical_terminated,
            **(
                stand.contact_metrics()
                if hasattr(stand, "contact_metrics")
                else stand.monitor.metrics()
            ),
        }
        physical_info = physical_info or {}
        reasons = ("tilt_failure", "ground_failure", "rider_failure")
        values["physical_failure_reasons_recorded"] = torch.full(
            (n,), all(key in physical_info for key in reasons), dtype=torch.bool, device=device
        )
        for key in reasons:
            values[key] = physical_info.get(
                key, torch.zeros(n, dtype=torch.bool, device=device)
            ).reshape(n)
        if road:
            values["roll_support_torque_Nm"] = env.sim.data.xfrc_applied[:, env.frame, 3:]
        return {key: value.detach().cpu().numpy().copy() for key, value in values.items()}

    step = 0
    frames.append(capture(~finished))
    reported_done = set()
    for step in range(1, steps + 1):
        need = position >= policy.settings.execution_horizon
        if bool(need.any()):
            ids = need.nonzero().flatten()
            first_episode_chunk_calls[ids] += (~finished[ids]).long()
            noise = torch.stack(
                [
                    torch.randn(
                        (policy.settings.prediction_horizon, 35),
                        device=device,
                        generator=generators[i],
                    )
                    for i in ids.tolist()
                ]
            )
            sample = policy.sample_chain(
                history[ids], initial_noise=noise, generator=noise_generator, explore=explore
            )
            pending[ids] = sample.actions[:, : policy.settings.execution_horizon]
            position[ids] = 0
        action = pending[torch.arange(n, device=device), position]
        if step == 1:
            # Persist before the first physics step: distinguish input/noise drift
            # from policy inference drift without reconstructing observations.
            np.savez_compressed(
                output / "first_decision.npz",
                observations=observation.detach().cpu().numpy(),
                history=history.detach().cpu().numpy(),
                initial_noise=noise.detach().cpu().numpy(),
                predicted_actions=sample.actions.detach().cpu().numpy(),
                denoising_chain=sample.chains.detach().cpu().numpy(),
                executed_actions=action.detach().cpu().numpy(),
                qpos=env.q.detach().cpu().numpy(),
                qvel=env.v.detach().cpu().numpy(),
                world_seeds=np.asarray(world_seeds),
            )
        before = env.q[:, env.crank_q].clone()
        observation, reward, terminated, truncated, info = stand.step(action)
        position += 1
        history = torch.cat((history[:, 1:], observation[:, None]), dim=1)
        valid = ~finished
        rewards += reward * valid
        frame = capture(
            valid, terminated, truncated, info.get("physical_terminated", terminated), info
        )
        frames.append(frame)
        for i in valid.nonzero().flatten().tolist():
            rows[i].append(
                {
                    "crank_before_rad": float(before[i]),
                    "crank_after_rad": float(env.q[i, env.crank_q]),
                    "crank_speed_rad_s": float(frame["crank_speed_rad_s"][i]),
                    "motor_torque_Nm": float(frame["motor_torque_Nm"][i]),
                    "hand_region": frame["d_hand_region_score"][i],
                    "correct_foot_loaded_fraction": frame["correct_foot_loaded_fraction"][i],
                    "hand_opposed_substep_fraction": frame["hand_opposed_substep_fraction"][i],
                    "max_foot_position_error_m": frame["max_foot_position_error_m"][i],
                    "contact_constraint_failure": bool(frame["contact_constraint_failure"][i]),
                    "terminated": bool(terminated[i]),
                    "truncated": bool(truncated[i]),
                    "physical_terminated": bool(frame["physical_terminated"][i]),
                    "physical_failure_reasons_recorded": bool(
                        frame["physical_failure_reasons_recorded"][i]
                    ),
                    **{
                        k: bool(frame[k][i])
                        for k in ("tilt_failure", "ground_failure", "rider_failure")
                    },
                    **{k: float(frame[k][i]) for k in ("roll_rad", "roll_rate_rad_s", "tilt_rad")},
                    "forward_speed_mps": float(frame["speed_mps"][i]),
                    **{
                        k: frame[k][i]
                        for k in (
                            "max_each_unloaded_s",
                            "max_both_unloaded_s",
                            "max_hand_ungrasped_s",
                        )
                        if k in frame
                    },
                }
            )
        done = terminated | truncated
        finished |= done
        for i in (valid & done).nonzero().flatten().tolist():
            print("[首回合结束] 以下为该回合最终验收，后续重置不覆盖本结果：", flush=True)
            print_episode_report(report_for(i, True), i, world_seeds[i], detailed=True)
            reported_done.add(i)
        if step % 100 == 0:
            print(
                json.dumps(
                    {
                        "stage": "evaluation",
                        "mode": "exploration" if explore else "ddim",
                        "step": step,
                        "first_episodes_finished": int(finished.sum()),
                    }
                ),
                flush=True,
            )
            for i in range(n):
                print_episode_report(report_for(i, bool(finished[i])), i, world_seeds[i])
        if bool(finished.all()):
            break
        if bool(done.any()):
            ids = done.nonzero().flatten()
            reset = stand.reset(ids)
            history[ids] = reset[ids, None].expand(-1, history.shape[1], -1)
            position[ids] = policy.settings.execution_horizon
    episodes = []
    for i, trajectory in enumerate(rows):
        backend = "gpu" if stand.backend == "gpu" else "native"
        full = qualify_startup(trajectory, stand.monitor.settings, stand.dt, backend)
        crossing = next(
            (
                j + 1
                for j, row in enumerate(trajectory)
                if row["crank_after_rad"] - trajectory[0]["crank_before_rad"] >= 4 * math.pi
            ),
            None,
        )
        first = (
            qualify_startup(trajectory[:crossing], stand.monitor.settings, stand.dt, backend)
            if crossing
            else None
        )
        episodes.append(
            {
                "env": i,
                "phase_deg": stand.initialization[i % phase_count]["phase_deg"],
                "initial_noise_seed": world_seeds[i],
                "episode_return": float(rewards[i]),
                "sampled_action_chunks": int(first_episode_chunk_calls[i]),
                "mean_executed_prefix_steps": len(trajectory)
                / max(1, int(first_episode_chunk_calls[i])),
                "startup_protocol": full,
                "first_two_turns": first,
                "requested_steps_completed": len(trajectory) == steps,
                "whole_horizon_passed": len(trajectory) == env.max_steps
                and full["qualified_demonstration"],
                "survived_horizon": len(trajectory) == env.max_steps
                and not trajectory[-1]["terminated"],
                "d_free_riding_success": False,
                "backward_crank_turns": sum(
                    max(0.0, r["crank_before_rad"] - r["crank_after_rad"]) for r in trajectory
                )
                / (2 * math.pi),
            }
        )
        if road:
            metrics = road_startup_metrics(trajectory, stand.cfg, stand.dt, env.max_steps)
            episodes[-1]["supported_road"] = metrics
            episodes[-1]["whole_horizon_passed"] &= metrics["speed_qualified"]
            episodes[-1]["supported_riding_success"] = episodes[-1]["whole_horizon_passed"]
        qualification = report_for(i, bool(finished[i]), strict=True)
        episodes[-1]["evaluation_criteria"] = qualification
        episodes[-1]["termination_diagnostic"] = episode_termination_report(trajectory, stand.dt)
        if promotion_profile is not None:
            episodes[-1]["promotion_criteria"] = report_for(i, bool(finished[i]))
        if not contact_termination_enabled:
            recovery = contact_recovery_report(trajectory, stand.monitor.settings, stand.dt)
            episodes[-1]["recovery_diagnostic"] = recovery
            print(
                f"[恢复诊断] 环境{i} seed={world_seeds[i]}："
                f"超限事件={recovery['contact_violation_events']}，"
                f"恢复接触={recovery['recovered_events']}，未恢复={recovery['unrecovered_events']}；"
                f"完整存活={episodes[-1]['survived_horizon']}，净转={full['net_crank_turns']:.3f}圈",
                flush=True,
            )
            for event in recovery["events"]:
                print(
                    json.dumps({"stage": "contact_recovery_event", "env": i, **event}), flush=True
                )
            print(
                json.dumps(
                    {
                        "stage": "termination_diagnostic",
                        "env": i,
                        "seed": world_seeds[i],
                        **episodes[-1]["termination_diagnostic"],
                    }
                ),
                flush=True,
            )
        if road:
            episodes[-1]["whole_horizon_passed"] = qualification["passed"]
            episodes[-1]["supported_riding_success"] = qualification["passed"]
        if i not in reported_done:
            print(
                "[评估结束] "
                + ("仅完成部分时长，尚未正式验收" if not bool(finished[i]) else "首回合最终验收"),
                flush=True,
            )
            print_episode_report(report_for(i, bool(finished[i])), i, world_seeds[i], detailed=True)
    result = {
        "diagnostic_only": not contact_termination_enabled,
        "contact_termination_enabled": contact_termination_enabled,
        "qualification_protocol": "moving_start_road_net_turns_v1"
        if moving
        else ROAD_PROTOCOL
        if road
        else CONTACT_ONLY_PROTOCOL,
        "task_variant": "moving_start" if moving else "zero_speed_start",
        "initial_forward_speed_mps": stand.moving_start["initial_forward_speed_mps"]
        if moving
        else 0,
        "contact_qualification_protocol": CONTACT_ONLY_PROTOCOL,
        "task_stage": "supported_road_startup" if road else "stationary_pedaling",
        "balance_support_enabled": road and stand.cfg.get("d_balance_support_scale", 1.0) > 0,
        "balance_support_scale": stand.cfg.get("d_balance_support_scale", 1.0) if road else None,
        "free_riding_result": False,
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "learning": False,
        "requested_evaluation_steps": steps,
        "prediction_horizon": policy.settings.prediction_horizon,
        "execution_horizon": policy.settings.execution_horizon,
        "control_dt_s": stand.dt,
        "full_episode_steps": env.max_steps,
        "sampling_mode": "exploration" if explore else "deterministic_ddim",
        "dppo_sampling_settings": asdict(policy.dppo_settings)
        if hasattr(policy, "dppo_settings")
        else None,
        "sampling_seed": seed,
        "sampling_seeds": world_seeds,
        "initial_phases_deg": [s["phase_deg"] for s in stand.initialization],
        "generalization_to_other_start_phases_established": False,
        "gpu_physics_deterministic": False,
        "qualified_full_horizon_count": sum(e["whole_horizon_passed"] for e in episodes),
        "first_two_turns_passed_count": sum(
            bool(e["first_two_turns"] and e["first_two_turns"]["qualified_demonstration"])
            for e in episodes
        ),
        "mean_net_crank_turns": float(
            np.mean([e["startup_protocol"]["net_crank_turns"] for e in episodes])
        ),
        "required_net_crank_turns": required_turns,
        "evaluation_criteria_version": "full_episode_net_turns_v2",
        "episodes": episodes,
        "wall_seconds": time.monotonic() - started,
        "native_result_is_gpu_validation": False,
    }
    if road:
        result["mean_full_budget_target_speed_score"] = float(
            np.mean([e["supported_road"]["full_budget_target_speed_score"] for e in episodes])
        )
        result["mean_forward_distance_m"] = float(
            np.mean([e["supported_road"]["forward_distance_m"] for e in episodes])
        )
    if promotion_profile is not None:
        from bicycle_sim.rl.pedaling_load_curriculum import stage_gate

        result["stage_promotion"] = stage_gate(result, profile=promotion_profile)
    arrays = {key: np.stack([f[key] for f in frames]) for key in frames[0]}
    np.savez_compressed(output / "cohort_trajectory.npz", **arrays)
    valid0 = arrays["valid_first_episode"][:, 0]
    np.savez_compressed(
        output / "trajectory.npz",
        **{key: value[valid0, 0] for key, value in arrays.items() if key != "valid_first_episode"},
    )
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "[评估汇总] "
        + ("最终严格标准诊断通过=" if promotion_profile else "完整回合全部条件通过=")
        + f"{result['qualified_full_horizon_count']}/{n}；"
        f"前两圈诊断通过={result['first_two_turns_passed_count']}/{n}（不等于课程通过）；"
        f"实际净圈数={[round(e['startup_protocol']['net_crank_turns'], 3) for e in episodes]}",
        flush=True,
    )
    if promotion_profile is not None:
        gate = result["stage_promotion"]
        print(
            f"[本级晋级汇总] {promotion_profile['name']}：通过={gate['passed_count']}/{n}，"
            f"本组要求>={gate['required_count']}/{n}；满足={gate['passed']}。"
            "是否需要另组确认由课程评测布局决定。",
            flush=True,
        )
    return result


def evaluation_score(result):
    if result.get("task_stage") == "supported_road_startup":
        return (
            result["qualified_full_horizon_count"],
            result["mean_full_budget_target_speed_score"],
            result["mean_forward_distance_m"],
        )
    return (
        result["qualified_full_horizon_count"],
        result["first_two_turns_passed_count"],
        result["mean_net_crank_turns"],
    )
