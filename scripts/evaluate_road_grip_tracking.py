"""Evaluate current-torso arm IK and grip closure with a frozen road phase leg reference."""

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_arm_pose_bc import features as arm_pose_features
from train_road_arm_pose_bc import load_arm_pose
from train_road_phase_bc import sha, write


def reference_command(case, time, roll, rate, yaw, steer, steer_rate):
    kind = case["kind"]
    if kind in ("nominal", "table_zero"):
        return torch.zeros_like(roll)
    if kind == "pulse":
        phase = (time - case["start_s"]) / case["duration_s"]
        value = 0.5 * (1 - np.cos(2 * np.pi * phase)) if 0 <= phase <= 1 else 0.0
        return torch.full_like(roll, case["amplitude_rad"] * value)
    if kind == "feedback":
        error = torch.atan2((-yaw).sin(), (-yaw).cos())
        return (
            case.get("heading_gain", 0) * error
            + case.get("roll_gain", 0) * roll
            + case.get("roll_rate_gain", 0) * rate
            - case.get("steer_gain", 0) * steer
            - case.get("steer_rate_gain", 0) * steer_rate
        )
    raise ValueError(f"Unknown controller: {kind}")


def run(args):
    import mujoco
    import mujoco_warp as mjwarp
    import warp as wp
    from bicycle_sim.control.balance_mpc import BalanceMpcSettings, HandlebarIK
    from bicycle_sim.control.lookup_balance import ArmTable, rolling_start_velocity
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.control.supported_road_collection import qualify_road
    from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand, require_roll_support_only

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    meta = json.loads(args.reference.read_text())
    cal = json.loads((args.table / "calibration.json").read_text())
    if sha(args.table / "table.npz") != cal["table_sha256"] or cal["reference_sha256"] != sha(
        args.reference
    ):
        raise ValueError("Calibration or leg reference changed")
    definitions = json.loads(args.cases.read_text())
    bc_actor, bc_meta = load_arm_pose(args.bc_model, args.device) if args.bc_model else (None, None)
    if any(c.get("arm_mode") == "bc" for c in definitions) and bc_actor is None:
        raise ValueError("BC arm mode needs --bc-model")
    if bc_meta is not None and (
        bc_meta["physics_fingerprint"] != meta["physics_fingerprint"]
        or bc_meta["joint_names"] != cal["joint_names"]
    ):
        raise ValueError("BC physics or joint order differs")
    cases = [c | {"repeat": r} for c in definitions for r in range(args.repeats)]
    cfg = meta["environment"] | {
        "num_envs": len(cases),
        "episode_seconds": args.seconds,
        "d_balance_support_scale": args.support,
    }
    cfg["failure_penalty"] = meta["environment"]["failure_penalty"] * max(
        1, args.seconds / meta["environment"]["episode_seconds"]
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(
        args.output / "run.json",
        {
            "command": sys.argv,
            "environment": cfg,
            "cases": cases,
            "initial_speed_mps": args.speed,
            "reference_sha256": sha(args.reference),
            "table_sha256": sha(args.table / "table.npz"),
            "script_sha256": sha(Path(__file__)),
            "source_reference_controller_sha256": sha(ROOT / "scripts/probe_road_arm_steering.py"),
            "ik_source_sha256": sha(DEFAULT_SOURCE / "src/bicycle_sim/control/balance_mpc.py"),
            "case_file_sha256": sha(args.cases),
            "calibration": str(args.table),
            "reference": str(args.reference),
            "training_updates": 0,
            "bc_model": str(args.bc_model) if args.bc_model else None,
            "bc_model_sha256": sha(args.bc_model / "model.pt") if args.bc_model else None,
            "scope": "per-case static lookup,current-pose IK or trained BC arm targets;BC uses its own current state;no direct steering motor",
        },
    )
    frames = []
    failure = None
    with (
        shared_cuda_stream(args.device),
        torch.no_grad(),
        (args.output / "console.log").open("x") as log,
        contextlib.redirect_stdout(log),
    ):
        env = RiderGpuEnv(cfg, device=args.device)
        if env.m.neq or model_fingerprint(env.m) != meta["physics_fingerprint"]:
            raise ValueError("Runtime physics changed")
        arm_names = [env.m.joint(int(env.m.dof_jntid[int(v)])).name for v in env.maps["arm_v"]]
        if arm_names != cal["joint_names"]:
            raise ValueError("Arm order differs")
        stand = PedalingDppoStand(env, seed=args.seed)
        ids = torch.arange(len(cases), device=args.device)
        stand.reset(ids)
        v, velocity_meta = rolling_start_velocity(env.m, env.q[0].cpu().numpy(), args.speed)
        env.sim.data.qvel[:] = torch.tensor(v, device=args.device, dtype=torch.float32)
        env.sim.forward()
        env.sim.data.qacc_warmstart[:] = 0
        env.update_finger_contacts()
        settings = PedalingMpcSettings(**meta["task"]["contact_settings"])
        monitor = PedalingContactMonitor(len(cases), args.device, settings, measure_work=True)
        table = ArmTable(dict(np.load(args.table / "table.npz")), args.device)
        coefficients = torch.tensor(
            meta["phase_coefficients"], device=args.device, dtype=torch.float32
        )
        signature = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        storage = wp.zeros(
            (len(cases), mujoco.mj_stateSize(env.m, signature)),
            dtype=wp.float32,
            device=args.device,
        )
        mjwarp.get_state(env.sim.wp_model, env.sim.wp_data, storage, signature)
        initial = wp.to_torch(storage).cpu().numpy()
        assert np.all(initial == initial[:1])
        np.savez_compressed(
            args.output / "initial_states.npz",
            integration_state=initial,
            qpos=env.q.cpu().numpy(),
            qvel=env.v.cpu().numpy(),
            leg_target=env.leg_target.cpu().numpy(),
            arm_target=env.sim.data.ctrl[:, env.maps["arm_act"]].cpu().numpy(),
        )
        mujoco.mj_saveModel(env.m, str(args.output / "scene.mjb"))
        write(args.output / "velocity_initialization.json", velocity_meta)
        built = build_rider_model(cfg)
        nominal_q = built[1].copy()
        nominal_q[built[3]["arm_q"]] = built[2][built[3]["arm_act"]]
        nominal_q[int(built[0].joint("steer").qposadr[0])] = 0.0
        ik = HandlebarIK(
            (built[0], nominal_q, built[2], built[3]),
            cfg,
            BalanceMpcSettings(ik_orientation_scale_m=0.05),
        )
        closure_action = torch.tensor(
            [c.get("closure_action", 0.0) for c in cases], device=args.device
        )[:, None].expand(-1, 6)
        active = torch.ones(len(cases), device=args.device, dtype=torch.bool)
        try:
            for step in range(round(args.seconds / env.dt)):
                rotation, _, omega = env.state()
                roll = torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2])
                yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
                rawref = torch.cat(
                    [
                        reference_command(
                            c,
                            step * env.dt,
                            roll[i : i + 1],
                            omega[i : i + 1, 0],
                            yaw[i : i + 1],
                            env.q[i : i + 1, env.steer_q],
                            env.v[i : i + 1, env.steer_v],
                        )
                        for i, c in enumerate(cases)
                    ]
                )
                ref = rawref.clamp(float(table.angles[0]), float(table.angles[-1]))
                arm_action = table.lookup(ref)
                for i, c in enumerate(cases):
                    if c["kind"] == "nominal":
                        arm_action[i] = 0
                ik_position = torch.zeros(len(cases), 2, device=args.device)
                ik_orientation = torch.zeros_like(ik_position)
                ik_used = torch.zeros(len(cases), device=args.device, dtype=torch.bool)
                tick_start = time.perf_counter()
                q_cpu = env.q.cpu().numpy()
                previous_cpu = env.offset.cpu().numpy()
                ref_cpu = ref.cpu().numpy()
                for i, c in enumerate(cases):
                    if c.get("arm_mode", "lookup") == "ik" and bool(active[i]):
                        waist = q_cpu[i, built[3]["waist_q"]] - ik.waist_nominal
                        action, position_error, orientation_error = ik.solve(
                            q_cpu[i], float(ref_cpu[i]), waist, previous_cpu[i], env.dt
                        )
                        arm_action[i] = torch.tensor(
                            action, device=args.device, dtype=torch.float32
                        )
                        ik_position[i] = torch.tensor(
                            position_error, device=args.device, dtype=torch.float32
                        )
                        ik_orientation[i] = torch.tensor(
                            orientation_error, device=args.device, dtype=torch.float32
                        )
                        ik_used[i] = True
                ik_compute_ms = (time.perf_counter() - tick_start) * 1000
                bc_raw = torch.zeros(len(cases), 63, device=args.device)
                bc_prediction = torch.zeros(len(cases), 14, device=args.device)
                if bc_actor is not None:
                    bc_raw = arm_pose_features(env.q, env.v, env.offset, ref, bc_meta)
                    bc_prediction = bc_actor(bc_raw, ref)
                    for i, c in enumerate(cases):
                        if c.get("arm_mode") == "bc":
                            arm_action[i] = bc_prediction[i]
                phi = env.q[:, env.crank_q]
                sn, cs = phi.sin(), phi.cos()
                h = torch.stack((torch.ones_like(phi), cs, sn, cs * cs - sn * sn, 2 * sn * cs), -1)
                target = h @ coefficients
                command = torch.zeros(len(cases), 35, device=args.device)
                command[:, :14] = torch.where(
                    active[:, None], arm_action, env.offset / cfg["arm_offset_limit_rad"]
                )
                command[:, LEG] = normalized_joint_targets(
                    torch.where(active[:, None], target, env.leg_target), env.leg_limits
                )
                command[:, 14:20] = torch.where(
                    active[:, None],
                    closure_action,
                    (env.closure - cfg["hand_nominal_closure"]) / cfg["hand_closure_action_scale"],
                )
                sample = {
                    "active": active.clone(),
                    "ik_used": ik_used.clone(),
                    "ik_position_error_m": ik_position.clone(),
                    "ik_orientation_error_rad": ik_orientation.clone(),
                    "ik_total_compute_ms": torch.full(
                        (len(cases),), ik_compute_ms, device=args.device
                    ),
                    "closure_before": env.closure.clone(),
                    "bc_raw63": bc_raw.clone(),
                    "bc_prediction": bc_prediction.clone(),
                    "qpos_before": env.q.clone(),
                    "qvel_before": env.v.clone(),
                    "previous_leg_target": env.leg_target.clone(),
                    "previous_arm_offset": env.offset.clone(),
                    "requested_leg_target": target.clone(),
                    "requested_steer_rad": ref.clone(),
                    "unclipped_steer_rad": rawref.clone(),
                    "arm_action": arm_action.clone(),
                    "full_action": command.clone(),
                    "roll_rad": roll.clone(),
                    "yaw_rad": yaw.clone(),
                    "gyro": omega.clone(),
                }
                monitor.begin_step()
                _, _, term, trunc, info = env.step(command, substep_callback=monitor.sample_gpu)
                require_roll_support_only(env)
                contact = monitor.metrics()
                geometry = env.contact_geometry.measure(
                    env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
                )
                sample.update(
                    {
                        "qpos_after": env.q.clone(),
                        "qvel_after": env.v.clone(),
                        "executed_leg_target": env.leg_target.clone(),
                        "executed_arm_target": env.sim.data.ctrl[:, env.maps["arm_act"]].clone(),
                        "closure_after": env.closure.clone(),
                        "finger_targets": env.sim.data.ctrl[:, env.maps["hand_act"]].clone(),
                        "steer_after_rad": env.q[:, env.steer_q].clone(),
                        "forward_speed_mps": info["forward_speed"].clone(),
                        "hand_region": geometry["hand_region"].clone(),
                        "physical_terminated": term.flatten().clone(),
                        "truncated": trunc.flatten().clone(),
                        "motor_torque": env.sim.data.actuator_force[:, env.crank_act].clone(),
                        "support_torque": env.sim.data.xfrc_applied[:, env.frame, 3:].clone(),
                        **contact,
                    }
                )
                frames.append({k: value.cpu().numpy().copy() for k, value in sample.items()})
                done = term.flatten() | trunc.flatten() | contact["contact_constraint_failure"]
                active = active & ~done
                if (step + 1) % 100 == 0:
                    print(
                        json.dumps({"seconds": (step + 1) * env.dt, "active": int(active.sum())}),
                        flush=True,
                    )
                if not active.any():
                    break
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            failure = {"step": len(frames), "reason": str(exc)}
        if not frames:
            raise RuntimeError(f"No valid records:{failure}")
        d = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
        np.savez_compressed(args.output / "states.npz", **d)
        rows = []
        for i, case in enumerate(cases):
            n = int(d["active"][:, i].sum())
            q = d["qpos_after"][:n, i]
            w, x, y, z = q[:, 3:7].T
            yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
            records = []
            for t in range(n):
                records.append(
                    {
                        "crank_before_rad": float(d["qpos_before"][t, i, env.crank_q]),
                        "crank_after_rad": float(q[t, env.crank_q]),
                        "crank_speed_rad_s": float(d["qvel_after"][t, i, env.spins[0]]),
                        "rear_wheel_speed_rad_s": float(d["qvel_after"][t, i, env.spins[1]]),
                        "motor_torque_Nm": float(d["motor_torque"][t, i]),
                        "hand_region": d["hand_region"][t, i],
                        "hand_opposition": d["hand_opposed_substep_fraction"][t, i] >= 1 - 1e-6,
                        "foot_normal_N": d["correct_foot_mean_normal_N"][t, i],
                        "forward_speed_mps": float(d["forward_speed_mps"][t, i]),
                        "frame_position_before_m": d["qpos_before"][t, i, :3],
                        "frame_position_world_m": q[t, :3],
                        "terminated": bool(d["physical_terminated"][t, i]),
                        **{k: d[k][t, i] for k in contact},
                    }
                )
            qualification = qualify_road(
                records,
                settings,
                cfg,
                env.dt,
                round(args.seconds / env.dt),
                error=str(failure) if failure else None,
            )
            rows.append(
                case
                | {
                    "duration_s": n * env.dt,
                    "net_turns": float(
                        (q[-1, env.crank_q] - d["qpos_before"][0, i, env.crank_q]) / (2 * np.pi)
                    ),
                    "final_yaw_deg": float(np.degrees(yaw[-1])),
                    "max_abs_roll_deg": float(abs(np.degrees(roll)).max()),
                    "final_lateral_m": float(q[-1, 1] - d["qpos_before"][0, i, 1]),
                    "mean_abs_steer_deg": float(
                        np.degrees(abs(d["steer_after_rad"][:n, i])).mean()
                    ),
                    "mean_each_hand_opposed_fraction": d["hand_opposed_substep_fraction"][:n, i]
                    .mean(0)
                    .tolist(),
                    "mean_each_hand_region_fraction": (d["hand_region"][:n, i] >= 1 - 1e-6)
                    .mean(0)
                    .tolist(),
                    "max_foot_error_m": float(d["max_foot_position_error_m"][:n, i].max()),
                    "feet_net_work_J": float(d["correct_foot_work_J"][:n, i].sum(dtype=float)),
                    "qualification": qualification,
                }
            )
        write(
            args.output / "results.json",
            {"episodes": rows, "engine_failure": failure, "training_updates": 0},
        )
    print(
        json.dumps(
            [
                {k: r[k] for k in ["name", "repeat", "duration_s", "net_turns", "final_yaw_deg"]}
                for r in rows
            ]
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference",
        type=Path,
        default=ROOT
        / "tmp/new_model/new_model_moving_pedaling_20261208/phase_reference/controller.json",
    )
    p.add_argument(
        "--table",
        type=Path,
        default=ROOT / "tmp/new_model/new_model_arm_steering_20261209/calibration_v4",
    )
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--bc-model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--speed", type=float, default=1.25)
    p.add_argument("--support", type=float, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.bc_model:
        args.bc_model = args.bc_model.resolve()
    for name in ["reference", "table", "cases", "output"]:
        setattr(args, name, getattr(args, name).resolve())
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=args.seed))
    run(args)
