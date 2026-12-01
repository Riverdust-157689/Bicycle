"""Collect frozen leg-SAC demonstrations or compare an observation-limited student in closed loop."""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.deployment_observations import write_observation_contract
from bicycle_sim.rl.energy_audit import SubstepEnergyAudit, actuator_groups
from bicycle_sim.rl.leg_student import (
    LegDispatch,
    load_student,
    observable_leg_state,
    reference_environment,
    snapshot_sources,
    sources_unchanged,
    write_json,
)
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.skrl_agents import deterministic_actions

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("collect", "evaluate"))
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "demos/zero_support_riding/policies/upper_bc/upper_policy.pt",
    )
    p.add_argument("--student", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument(
        "--episodes", type=int, default=32, help="Collection worlds; evaluation uses --pairs"
    )
    p.add_argument("--train-episodes", type=int, default=24)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--seed", type=int, default=12042)
    args = p.parse_args()
    args.output, args.checkpoint = args.output.resolve(), args.checkpoint.resolve()
    if args.student:
        args.student = args.student.resolve()
    if (
        args.output.exists()
        or not 0.02 <= args.seconds <= 60
        or not 1 <= args.pairs <= 32
        or not 2 <= args.episodes <= 64
        or not 1 <= args.train_episodes < args.episodes
        or (args.mode == "evaluate" and args.student is None)
    ):
        p.error("Use a new output and valid episode/paired counts; evaluation requires --student")
    if not torch.cuda.is_available():
        p.error("Visible CUDA required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    n = args.episodes if args.mode == "collect" else 2 * args.pairs
    started = time.monotonic()
    failure = None
    frames = []
    endings = {}
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        env, upper, _ = reference_environment(args.checkpoint, n, args.seconds, args.seed)
        inner, leg = env.inner, env.upper.leg_env
        teacher = env.upper.leg_policy
        student, student_metadata = (
            load_student(args.student, "cuda:0") if args.student else (None, None)
        )
        if args.mode == "evaluate":
            idx = torch.arange(n, device=env.device) % args.pairs
            for tensor in (inner.q, inner.v, inner.sim.data.ctrl[:]):
                tensor.copy_(tensor[idx].clone())
            inner.sim.data.qacc_warmstart[:].zero_()
            inner.sim.forward()
            inner.update_finger_contacts()
            leg.initial_position.copy_(inner.q[:, :3])
            leg.initial_crank.copy_(inner.q[:, inner.crank_q])
            leg.initial_forward.copy_(
                inner.sim.data.xmat[:, inner.frame].reshape(-1, 3, 3)[:, :, 0]
            )
        initial = {
            "qpos": inner.q.cpu().numpy().copy(),
            "qvel": inner.v.cpu().numpy().copy(),
            "ctrl": inner.sim.data.ctrl[:].cpu().numpy().copy(),
        }
        if args.mode == "evaluate":
            for v in initial.values():
                np.testing.assert_array_equal(v[: args.pairs], v[args.pairs :])
        np.savez_compressed(args.output / "initial_states.npz", **initial)
        mujoco.mj_saveLastXML(str(args.output / "model.xml"), env.model)
        contract = write_observation_contract(env, args.output)
        kept = [
            r["index"]
            for r in contract["leg_sac"]["features"]
            if not r["hardware_or_estimator_decision_required"]
        ]
        names = [
            r["group"] + ":" + r["feature"]
            for r in contract["leg_sac"]["features"]
            if not r["hardware_or_estimator_decision_required"]
        ]
        assert len(kept) == 190
        if student_metadata:
            assert student_metadata["feature_order"] == names
            assert student_metadata["teacher_kept_indices"] == kept
        hashes = snapshot_sources(args.output, args.checkpoint, env, __file__)
        if args.student:
            import hashlib

            hashes[str(args.student)] = hashlib.sha256(args.student.read_bytes()).hexdigest()
        run = {
            "mode": args.mode,
            "command": sys.argv,
            "task": env.cfg,
            "seed": args.seed,
            "seconds": args.seconds,
            "episodes": n,
            "pairs": args.pairs if args.mode == "evaluate" else None,
            "train_episode_ids": list(range(args.train_episodes)) if args.mode == "collect" else [],
            "validation_episode_ids": list(range(args.train_episodes, args.episodes))
            if args.mode == "collect"
            else [],
            "feature_order": names,
            "teacher_kept_indices": kept,
            "student_dim": 190,
            "teacher_dim": 227,
            "source_sha256": hashes,
            "upper_checkpoint": str(args.checkpoint),
            "student_checkpoint": str(args.student) if args.student else None,
            "controls": ["teacher", "student"] if args.mode == "evaluate" else ["teacher"],
            "leg_task": leg.cfg,
            "leg_limits_rad": inner.leg_limits.cpu().numpy().tolist(),
            "control_timestep_s": env.dt,
            "physics_timestep_s": inner.m.opt.timestep,
            "upper_power_protocol": {
                "student_upper_positive_power_factor_of_paired_teacher": 2.0,
                "student_upper_net_power_margin_W": 2.0,
                "scope": "relative simulation supply screen, not measured hardware ratings",
            },
            "sensor_scope": "ideal simulation proxies for encoders and bike IMU; no real sensor calibration/noise/latency validation",
            "weights_frozen": True,
            "joint_names": [env.model.actuator(int(a)).name for a in inner.maps["leg_act"]],
        }
        write_json(args.output / "run.json", run)
        if args.mode == "evaluate":
            dispatch = LegDispatch(leg, teacher.net, student, teacher_count=args.pairs)
            env.upper.leg_policy = SimpleNamespace(net=dispatch)
        else:
            dispatch = None
        monitor = SubstepEnergyAudit(inner) if args.mode == "evaluate" else None
        if monitor:
            original = inner.physics_substep

            def observed_step():
                before = inner.v.clone()
                original()
                monitor.after_step(before)

            inner.physics_substep = observed_step
        active = torch.ones(n, dtype=torch.bool, device=env.device)
        max_observation_error = 0.0
        try:
            for step in range(round(args.seconds / env.dt)):
                full = leg.observe()
                visible = observable_leg_state(leg)
                difference = float((visible - full[:, kept]).abs().max())
                max_observation_error = max(max_observation_error, difference)
                assert difference < 1e-6
                before = {
                    "qpos_before": inner.q.cpu().numpy().copy(),
                    "qvel_before": inner.v.cpu().numpy().copy(),
                    "teacher_observation": full.cpu().numpy().copy(),
                    "student_observation": visible.cpu().numpy().copy(),
                    "active": active.cpu().numpy().copy(),
                    "time_s": step * env.dt,
                }
                label = (
                    deterministic_actions(teacher, full, "sac") if args.mode == "collect" else None
                )
                action = deterministic_actions(upper, env.observe(), "sac")
                alive = active.clone()
                if monitor:
                    monitor.active.copy_(alive)
                _, _, terminated, truncated, info = env.step(action)
                applied = env.upper.last_leg_actions
                if label is not None:
                    torch.testing.assert_close(applied, label, atol=0, rtol=0)
                if dispatch:
                    torch.testing.assert_close(dispatch.last_observation, visible, atol=0, rtol=0)
                    torch.testing.assert_close(applied, dispatch.last_logits.tanh(), atol=0, rtol=0)
                assert inner.sim.data.xfrc_applied[:].abs().max() == 0
                assert inner.sim.data.qfrc_applied[:].abs().max() == 0
                assert inner.sim.data.actuator_force[:, inner.crank_act].abs().max() == 0
                before.update(
                    action=applied.cpu().numpy().copy(),
                    base_targets=leg.last_nominal.cpu().numpy().copy(),
                    leg_targets=leg.last_target.cpu().numpy().copy(),
                    qpos=inner.q.cpu().numpy().copy(),
                    qvel=inner.v.cpu().numpy().copy(),
                    ctrl=inner.sim.data.ctrl[:].cpu().numpy().copy(),
                    upper_command=action.cpu().numpy().copy(),
                    time_after_s=(step + 1) * env.dt,
                )
                for key, source in (
                    ("speed_mps", "forward_speed"),
                    ("roll_rad", "roll_rad"),
                    ("foot_work_J", "foot_net_work_J"),
                    ("rear_work_J", "rear_drive_work_J"),
                    ("crank_turns", "crank_net_turns"),
                    ("foot_contact_fraction", "foot_contact_fraction"),
                    ("both_hands", "both_hands_contact"),
                    ("heading_error_rad", "heading_error_rad"),
                    ("lateral_m", "lateral_m"),
                ):
                    before[key] = info[source].cpu().numpy().copy()
                if monitor:
                    before.update(
                        actuator_work=monitor.work.cpu().numpy().copy(),
                        actuator_positive_work=monitor.positive.cpu().numpy().copy(),
                    )
                frames.append(before)
                done = (terminated | truncated).flatten()
                for i in (active & done).nonzero().flatten().tolist():
                    endings[str(i)] = {
                        "time_s": (step + 1) * env.dt,
                        **{
                            k: bool(info[k][i])
                            for k in (
                                "tilt_failure",
                                "ground_failure",
                                "rider_failure",
                                "penetration_failure",
                            )
                        },
                    }
                active &= ~done
                if (step + 1) % 250 == 0:
                    print(
                        f"{args.mode}: t={(step + 1) * env.dt:.2f}s active={int(active.sum())}/{n}",
                        flush=True,
                    )
                if not active.any():
                    break
        except (RiderPhysicsError, RuntimeError, ValueError, AssertionError) as exc:
            failure = {"time_s": len(frames) * env.dt, "reason": str(exc)}
        if not frames:
            write_json(args.output / "interruption.json", failure)
            raise RuntimeError(failure)
        arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
        np.savez_compressed(
            args.output / ("demonstrations.npz" if args.mode == "collect" else "states.npz"),
            **arrays,
        )
        rows = []
        groups = actuator_groups(env.model)
        for i in range(n):
            last = int(np.flatnonzero(arrays["active"][:, i])[-1])
            duration = (last + 1) * env.dt
            row = {
                "world": i,
                "sample": i if args.mode == "collect" else i % args.pairs,
                "control": "teacher" if args.mode == "collect" or i < args.pairs else "student",
                "completed": str(i) not in endings and abs(duration - args.seconds) < 1e-6,
                "seconds": duration,
                "ending": endings.get(str(i)),
                "end_speed_mps": float(arrays["speed_mps"][last, i]),
                "max_abs_roll_deg": float(np.degrees(abs(arrays["roll_rad"][: last + 1, i]).max())),
                "foot_work_J": float(arrays["foot_work_J"][last, i]),
                "rear_work_J": float(arrays["rear_work_J"][last, i]),
                "crank_turns": float(arrays["crank_turns"][last, i]),
                "foot_contact_fraction": arrays["foot_contact_fraction"][last, i].tolist(),
                "mean_abs_heading_deg": float(
                    np.degrees(abs(arrays["heading_error_rad"][: last + 1, i]).mean())
                ),
                "both_hands_fraction": float(arrays["both_hands"][: last + 1, i].mean()),
                "speed_in_band_fraction": float(
                    (
                        (arrays["speed_mps"][: last + 1, i] >= 1.5)
                        & (arrays["speed_mps"][: last + 1, i] <= 2.5)
                    ).mean()
                ),
            }
            row["drive_gate_passed"] = bool(
                row["completed"]
                and min(row["foot_work_J"], row["rear_work_J"]) >= 2 * duration
                and row["max_abs_roll_deg"] <= np.degrees(0.15)
                and row["both_hands_fraction"] >= 0.8
                and row["speed_in_band_fraction"] >= 0.9
            )
            row["strict_foot_contact_passed"] = bool(
                row["completed"] and min(row["foot_contact_fraction"]) >= 0.8
            )
            if monitor:
                row["actuator_work_J"] = {
                    k: float(arrays["actuator_work"][last, i, ids].sum())
                    for k, ids in groups.items()
                }
                row["upper_positive_power_W"] = float(
                    arrays["actuator_positive_work"][
                        last, i, groups["arms"] + groups["waist"] + groups["fingers"]
                    ].sum()
                    / duration
                )
                row["upper_net_power_W"] = (
                    sum(row["actuator_work_J"][k] for k in ("arms", "waist", "fingers")) / duration
                )
            rows.append(row)
        if monitor:
            for i in range(args.pairs):
                a, b = rows[i], rows[args.pairs + i]
                b["upper_supply_gate_passed"] = bool(
                    b["completed"]
                    and a["completed"]
                    and b["upper_positive_power_W"] <= 2 * a["upper_positive_power_W"]
                    and b["upper_net_power_W"] <= a["upper_net_power_W"] + 2
                )
                b["observable_drive_gate_passed"] = bool(
                    b["upper_supply_gate_passed"] and b["drive_gate_passed"]
                )
        summary = []
        for control in run["controls"]:
            rs = [r for r in rows if r["control"] == control]
            summary.append(
                {
                    "control": control,
                    "episodes": len(rs),
                    "completed": sum(r["completed"] for r in rs),
                    "drive_gate_passed": sum(r["drive_gate_passed"] for r in rs),
                    "strict_foot_contact_passed": sum(r["strict_foot_contact_passed"] for r in rs),
                    **{
                        "mean_" + k: float(np.mean([r[k] for r in rs]))
                        for k in (
                            "seconds",
                            "end_speed_mps",
                            "foot_work_J",
                            "rear_work_J",
                            "crank_turns",
                            "mean_abs_heading_deg",
                        )
                    },
                    "upper_supply_gate_passed": sum(
                        r.get("upper_supply_gate_passed", r["completed"]) for r in rs
                    ),
                    "observable_drive_gate_passed": sum(
                        r.get("observable_drive_gate_passed", r["drive_gate_passed"]) for r in rs
                    ),
                }
            )
        report = {
            "completed_without_exception": failure is None,
            "interruption": failure,
            "groups": summary,
            "episodes": rows,
            "elapsed_seconds": time.monotonic() - started,
            "student_observation_max_error": max_observation_error,
            "sources_unchanged": sources_unchanged(hashes),
            "physics_substeps": monitor.calls if monitor else len(frames) * 10,
            "delivered_joint_force_reconstruction_max_error": float(
                monitor.delivered_force_max_error
            )
            if monitor
            else None,
        }
        write_json(args.output / "results.json", report)
        write_json(
            args.output / "validation.json",
            {
                "data_checks_passed": failure is None and max_observation_error < 1e-6,
                "sources_unchanged": report["sources_unchanged"],
                "student_uses_only_190_observations": True,
                "source_input_order_checked_against_teacher": True,
                "zero_support_motor_and_external_force": True,
                "no_equality_or_steering_actuator": True,
                "teacher_labels_equal_applied_actions": args.mode == "collect",
                "paired_initial_states_identical": args.mode == "evaluate",
                "new_policy_training": False,
            },
        )
        for row in summary:
            print(json.dumps(row), flush=True)
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
