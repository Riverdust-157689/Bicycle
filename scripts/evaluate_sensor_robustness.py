"""Frozen riding policies under shared, sampled sensor noise and delivery delay."""

import argparse
import hashlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.energy_audit import SubstepEnergyAudit
from bicycle_sim.rl.leg_student import (
    load_student,
    observable_leg_state,
    reference_environment,
    snapshot_sources,
    sources_unchanged,
    write_json,
)
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.sensor_robustness import (
    NOISE_STD,
    PROFILES,
    SensorController,
    SensorStream,
    upper_bc_input,
)
from bicycle_sim.rl.skrl_agents import deterministic_actions
from bicycle_sim.rl.upper_imu_filter import UpperImuFilter, filter_spec

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student", type=Path, default=ROOT / "tmp/leg_student_bc/model.pt")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "demos/zero_support_riding/policies/upper_bc/upper_policy.pt",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--seed", type=int, default=14042)
    p.add_argument("--noise-seed", type=int, default=16042)
    p.add_argument(
        "--shared-noise",
        action="store_true",
        help="Use the same acquisition noise draws for paired initial states across profiles",
    )
    p.add_argument(
        "--profiles",
        nargs="+",
        choices=list(PROFILES),
        default=["ideal", "noise", "delay20", "noise_delay20", "noise_delay40"],
    )
    args = p.parse_args()
    args.output, args.student, args.checkpoint = (
        args.output.resolve(),
        args.student.resolve(),
        args.checkpoint.resolve(),
    )
    if (
        args.output.exists()
        or not 1 <= args.pairs <= 16
        or not 0.02 <= args.seconds <= 60
        or len(set(args.profiles)) != len(args.profiles)
    ):
        p.error("Use a new output, unique profiles and valid duration/count")
    if args.profiles[0] not in ("ideal", "legacy") or not torch.cuda.is_available():
        p.error("First profile must be an ideal reference; visible CUDA required")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    started = time.monotonic()
    frames, sensor_frames, endings = [], [], {}
    failure = None
    n = args.pairs * len(args.profiles)
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        env, upper, _ = reference_environment(args.checkpoint, n, args.seconds, args.seed)
        inner, leg = env.inner, env.upper.leg_env
        assert upper.net.scale == 0
        idx = torch.arange(n, device=env.device) % args.pairs
        for value in (inner.q, inner.v, inner.sim.data.ctrl[:]):
            value.copy_(value[idx].clone())
        inner.sim.data.qacc_warmstart[:].zero_()
        inner.sim.forward()
        inner.update_finger_contacts()
        leg.initial_position.copy_(inner.q[:, :3])
        leg.initial_crank.copy_(inner.q[:, inner.crank_q])
        leg.initial_forward.copy_(inner.sim.data.xmat[:, inner.frame].reshape(-1, 3, 3)[:, :, 0])
        np.savez_compressed(
            args.output / "initial_states.npz",
            qpos=inner.q.cpu().numpy(),
            qvel=inner.v.cpu().numpy(),
            ctrl=inner.sim.data.ctrl[:].cpu().numpy(),
        )
        mujoco.mj_saveLastXML(str(args.output / "model.xml"), env.model)
        student, saved = load_student(args.student, env.device)
        stream = SensorStream(
            args.profiles,
            args.pairs,
            seed=args.noise_seed,
            device=env.device,
            shared_noise=args.shared_noise,
        )
        controller = SensorController(leg, student, stream)
        imu_filter = UpperImuFilter(args.profiles, args.pairs, dt=env.dt, device=env.device)
        env.upper.leg_policy = SimpleNamespace(net=controller)
        monitor = SubstepEnergyAudit(inner)
        original_substep = inner.physics_substep

        def substep():
            before = inner.v.clone()
            original_substep()
            monitor.after_step(before)

        inner.physics_substep = substep
        hashes = snapshot_sources(args.output, args.checkpoint, env, __file__)
        for path in (
            args.student,
            ROOT / "src/bicycle_sim/rl/sensor_robustness.py",
            ROOT / "src/bicycle_sim/rl/upper_imu_filter.py",
        ):
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        import shutil

        shutil.copyfile(
            ROOT / "src/bicycle_sim/rl/sensor_robustness.py",
            args.output / "sources/sensor_robustness.py",
        )
        shutil.copyfile(
            ROOT / "src/bicycle_sim/rl/upper_imu_filter.py",
            args.output / "sources/upper_imu_filter.py",
        )
        run = {
            "command": sys.argv,
            "profiles": args.profiles,
            "pairs": args.pairs,
            "seconds": args.seconds,
            "seed": args.seed,
            "noise_seed": args.noise_seed,
            "upper_imu_filters": {
                profile: filter_spec(profile, env.dt) for profile in args.profiles
            },
            "shared_noise_across_profiles": args.shared_noise,
            "consumer_routes": {
                profile: {
                    consumer: bool(stream.routes[consumer][i * args.pairs])
                    for consumer in ("leg", "upper")
                }
                for i, profile in enumerate(args.profiles)
            },
            "student_checkpoint": str(args.student),
            "upper_checkpoint": str(args.checkpoint),
            "task": env.cfg,
            "leg_task": leg.cfg,
            "feature_order": saved["feature_order"],
            "leg_limits_rad": inner.leg_limits.cpu().numpy().tolist(),
            "robot_leg_indices": controller.robot_leg_indices,
            "origin_crank": float(leg.origin_crank),
            "robot_q0": inner.q0[inner.maps["robot_q"]].cpu().numpy().tolist(),
            "joint_names": saved["joint_names"],
            "source_sha256": hashes,
            "control_timestep_s": env.dt,
            "physics_timestep_s": env.model.opt.timestep,
            "profile_specs": {
                k: {"noise": PROFILES[k][0], "delay_steps": PROFILES[k][1]} for k in args.profiles
            },
            "noise_standard_deviation": NOISE_STD,
            "noise_clip_sigma": 3,
            "sampling": "50 Hz acquisition; additive noise before delivery delay; startup holds first acquired packet",
            "affected_consumers": [
                "190D leg student",
                "29D frozen base BC",
                "crank phase clamp",
                "2D upper BC",
            ],
            "scope": "policy observations only; ideal actuator-level servos, physics and reward/termination truth retained; sensitivity parameters are not measured hardware specifications",
            "gates": {
                "minimum_foot_and_rear_power_W": 2,
                "maximum_roll_rad": 0.15,
                "minimum_speed_band_fraction": 0.9,
                "minimum_both_hands_fraction": 0.8,
                "strict_each_foot_contact_fraction": 0.8,
                "upper_positive_factor": 2,
                "upper_net_margin_W": 2,
                "stall_window_seconds": 2,
                "stall_min_forward_turns": 0.1,
            },
            "weights_frozen": True,
        }
        write_json(args.output / "run.json", run)

        def sensor_snapshot():
            return {
                "true": controller.true_packet.cpu().numpy().copy(),
                "acquired": stream.acquired.cpu().numpy().copy(),
                "delivered": stream.current.cpu().numpy().copy(),
                "source_step": stream.source_step.cpu().numpy().copy(),
            }

        sensor_frames.append(sensor_snapshot())
        active = torch.ones(n, dtype=torch.bool, device=env.device)
        upper_identity_error = 0.0
        try:
            for step in range(round(args.seconds / env.dt)):
                upper_input_raw = upper_bc_input(stream.packet_for("upper"))
                if stream.legacy.any():
                    upper_input_raw[stream.legacy] = env.observe()[stream.legacy]
                upper_input = imu_filter.apply(upper_input_raw)
                assert imu_filter.calls == step + 1
                before = {
                    "time_s": step * env.dt,
                    "active": active.cpu().numpy().copy(),
                    "ideal_observation": observable_leg_state(leg).cpu().numpy().copy(),
                    "phase_before": leg.phase.cpu().numpy().copy(),
                    "upper_input": upper_input.cpu().numpy().copy(),
                    "upper_input_raw": upper_input_raw.cpu().numpy().copy(),
                }
                upper_action = deterministic_actions(upper, upper_input, "sac")
                ideal = stream.ideal_mask("upper") & ~imu_filter.enabled
                original_upper = deterministic_actions(upper, env.observe(), "sac")
                upper_identity_error = max(
                    upper_identity_error,
                    float((upper_action[ideal] - original_upper[ideal]).abs().max()),
                )
                assert upper_identity_error < 1e-6
                monitor.active.copy_(active)
                _, _, terminated, truncated, info = env.step(upper_action)
                assert stream.index == step + 1
                assert inner.sim.data.xfrc_applied[:].abs().max() == 0
                assert inner.sim.data.qfrc_applied[:].abs().max() == 0
                assert inner.sim.data.actuator_force[:, inner.crank_act].abs().max() == 0
                before.update(
                    student_observation=controller.last_features.cpu().numpy().copy(),
                    base_raw=controller.last_base_raw.cpu().numpy().copy(),
                    base_targets=leg.last_nominal.cpu().numpy().copy(),
                    leg_targets=leg.last_target.cpu().numpy().copy(),
                    action=env.upper.last_leg_actions.cpu().numpy().copy(),
                    upper_action=upper_action.cpu().numpy().copy(),
                    phase_after=leg.phase.cpu().numpy().copy(),
                    cadence=leg.cadence.cpu().numpy().copy(),
                    qpos=inner.q.cpu().numpy().copy(),
                    qvel=inner.v.cpu().numpy().copy(),
                    ctrl=inner.sim.data.ctrl[:].cpu().numpy().copy(),
                    actuator_work=monitor.work.cpu().numpy().copy(),
                    actuator_positive_work=monitor.positive.cpu().numpy().copy(),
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
                frames.append(before)
                sensor_frames.append(sensor_snapshot())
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
                    write_json(
                        args.output / "progress.json",
                        {
                            "step": step + 1,
                            "simulation_time_s": (step + 1) * env.dt,
                            "active_worlds": int(active.sum()),
                            "trajectory_saved": False,
                        },
                    )
                    print(
                        f"t={(step + 1) * env.dt:.2f}s active={int(active.sum())}/{n}", flush=True
                    )
                if not active.any():
                    break
        except (RiderPhysicsError, RuntimeError, ValueError, AssertionError) as exc:
            failure = {
                "time_s": len(frames) * env.dt,
                "reason": str(exc),
                "exception_type": type(exc).__name__,
            }
        if not frames:
            write_json(args.output / "interruption.json", failure)
            raise RuntimeError(failure)
        arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
        sensors = {k: np.stack([f[k] for f in sensor_frames]) for k in sensor_frames[0]}
        np.savez_compressed(args.output / "states.npz", **arrays)
        np.savez_compressed(args.output / "sensors.npz", **sensors)
        report = {
            "completed_without_exception": failure is None,
            "interruption": failure,
            "endings": endings,
            "sources_unchanged": sources_unchanged(hashes),
            "physics_substeps": monitor.calls,
            "delivered_joint_force_reconstruction_max_error": float(
                monitor.delivered_force_max_error
            ),
            "elapsed_seconds": time.monotonic() - started,
            "same_state_ideal_interface_max_errors": {
                **controller.identity_errors,
                "upper_action": upper_identity_error,
            },
        }
        write_json(args.output / "results.json", report)
        print(report, flush=True)
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
