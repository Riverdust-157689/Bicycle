"""Moving-start supported road controls: once-only initial speed, live state feedback."""

import argparse
import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_road_target_drift import load_policy, requested_target
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_absolute_bc import harmonics, load_absolute
from train_road_phase_bc import PhaseActor, sha, write
from train_road_synergy_sac import observations


def evaluate(args):
    import mujoco
    import mujoco_warp as mjwarp
    import warp as wp
    from bicycle_sim.control.lookup_balance import rolling_start_velocity
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.control.supported_road_collection import qualify_road
    from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand, require_roll_support_only

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
    from bicycle_sim.rl.rider_model import model_fingerprint
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    if args.phase_reference:
        meta = json.loads(args.phase_reference.read_text())
        if meta["format"] != "road_absolute_crank_phase_reference_v1" or any(
            m not in ("phase", "hold") for m in args.modes
        ):
            raise ValueError("Standalone phase reference supports phase/hold only")
        run = {"environment": meta["environment"], "task": meta["task"]}
        decoder = policy = None
        phase_coefficients = torch.tensor(
            meta["phase_coefficients"], device=args.device, dtype=torch.float32
        )
        if phase_coefficients.shape != (5, 12) or not torch.isfinite(phase_coefficients).all():
            raise ValueError("Invalid phase coefficients")
    else:
        run, decoder, policy, meta = load_policy(args.experiment, args.device)
    modes = args.modes
    if (
        any(m in modes for m in ["absolute", "phase"])
        and args.candidate is None
        and not args.phase_reference
    ):
        raise ValueError("Candidate required")
    candidate, cm = load_absolute(args.candidate, args.device) if args.candidate else (None, None)
    if cm is not None and (
        cm["joint_names"] != meta["joint_names"]
        or cm["physics_fingerprint"] != meta["physics_fingerprint"]
    ):
        raise ValueError("Candidate model/order differs")
    cases = [
        {"mode": m, "initial_speed_mps": s, "repeat": r}
        for s in args.speeds
        for m in modes
        for r in range(args.repeats)
    ]
    cfg = run["environment"] | {"num_envs": len(cases), "episode_seconds": args.seconds}
    # This environment validates reward bounds against the horizon. Evaluation
    # ignores its reward; scale only that terminal cost for longer recordings.
    cfg["failure_penalty"] = run["environment"]["failure_penalty"] * max(
        1.0, args.seconds / run["environment"]["episode_seconds"]
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(
        args.output / "run.json",
        {
            "command": sys.argv,
            "environment": cfg,
            "task": run["task"],
            "cases": cases,
            "script_sha256": sha(Path(__file__)),
            "candidate_dir": str(args.candidate) if args.candidate else None,
            "candidate_sha256": sha(args.candidate / "model.pt") if args.candidate else None,
            "frozen_bc_sha256": sha(Path(run["task"]["base_dir"]) / "last_model.pt")
            if decoder
            else None,
            "sac_policy_sha256": sha(args.experiment / "anchored/policy.pt") if policy else None,
            "phase_reference": str(args.phase_reference) if args.phase_reference else None,
            "phase_reference_sha256": sha(args.phase_reference) if args.phase_reference else None,
            "conditions": "free frame, original ground/rolling resistance/transmission,temporary roll torque support,crank motor0,upper initial targets,once-only coasting speed",
            "scope": "moving-start assessment; not zero-speed startup or autonomous balance",
        },
    )
    settings = PedalingMpcSettings(**run["task"]["contact_settings"])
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
            raise ValueError("Physics differs")
        stand = PedalingDppoStand(env, seed=args.seed)
        monitor = PedalingContactMonitor(len(cases), args.device, settings, measure_work=True)
        stand.reset(torch.arange(len(cases), device=args.device))
        expected = []
        for i, case in enumerate(cases):
            v, init = rolling_start_velocity(
                env.m, env.q[i].cpu().numpy(), case["initial_speed_mps"]
            )
            expected.append(v)
            case["velocity_initialization"] = init
        env.sim.data.qvel[:] = torch.tensor(
            np.stack(expected), device=args.device, dtype=torch.float32
        )
        env.sim.forward()
        env.sim.data.qacc_warmstart[:] = 0
        env.update_finger_contacts()
        if (
            float(
                (env.v - torch.tensor(np.stack(expected), device=args.device, dtype=torch.float32))
                .abs()
                .max()
            )
            != 0
        ):
            raise ValueError("Initial velocity mismatch")
        signature = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        storage = wp.zeros(
            (len(cases), mujoco.mj_stateSize(env.m, signature)),
            dtype=wp.float32,
            device=args.device,
        )
        mjwarp.get_state(env.sim.wp_model, env.sim.wp_data, storage, signature)
        np.savez_compressed(
            args.output / "initial_states.npz",
            integration_state=wp.to_torch(storage).cpu().numpy(),
            qpos=env.q.cpu().numpy(),
            qvel=env.v.cpu().numpy(),
            leg_target=env.leg_target.cpu().numpy(),
        )
        mujoco.mj_saveModel(env.m, str(args.output / "scene.mjb"))
        phase = PhaseActor(Path(run["task"]["phase_dir"]), args.device) if decoder else None
        pedal_q = [int(env.m.joint(side + "_pedal_spin").qposadr[0]) for side in ("left", "right")]
        pedal_v = [int(env.m.joint(side + "_pedal_spin").dofadr[0]) for side in ("left", "right")]
        active = torch.ones(len(cases), device=args.device, dtype=torch.bool)
        previous_delta = torch.zeros(len(cases), 12, device=args.device)
        hold = env.leg_target.clone()
        mask = torch.tensor([c["mode"] == "difference" for c in cases], device=args.device)
        try:
            for step in range(round(args.seconds / env.dt)):
                if decoder is None:
                    raw = torch.cat(
                        (
                            env.q[:, env.maps["leg_q"]],
                            env.v[:, env.maps["leg_v"]],
                            env.q[:, env.crank_q, None].sin(),
                            env.q[:, env.crank_q, None].cos(),
                            env.v[:, env.spins[0], None],
                            env.leg_target,
                            torch.stack(
                                (
                                    env.q[:, pedal_q].sin(),
                                    env.q[:, pedal_q].cos(),
                                    env.v[:, pedal_v],
                                ),
                                -1,
                            ).flatten(1),
                        ),
                        -1,
                    )
                    obs = torch.zeros(len(cases), 55, device=args.device)
                    learned = delta = torch.zeros(len(cases), 12, device=args.device)
                    requested = harmonics(raw) @ phase_coefficients
                else:
                    obs, raw = observations(env, phase, decoder)
                    learned = policy(obs).tanh()
                    base = decoder.base(raw)
                    corrected = decoder.components(raw, learned)["desired"]
                    requested, delta = requested_target(base, corrected, previous_delta, mask)
                for i, c in enumerate(cases):
                    if c["mode"] == "bc":
                        requested[i] = base[i]
                    elif c["mode"] == "hold":
                        requested[i] = hold[i]
                if candidate is not None:
                    cc = candidate.components(raw)
                    for i, c in enumerate(cases):
                        if c["mode"] == "absolute":
                            requested[i] = cc["desired"][i]
                        elif c["mode"] == "phase":
                            requested[i] = cc["phase"][i]
                before_q = env.q.clone()
                before_v = env.v.clone()
                before_target = env.leg_target.clone()
                command = torch.zeros(len(cases), 35, device=args.device)
                command[:, LEG] = normalized_joint_targets(
                    torch.where(active[:, None], requested, env.leg_target), env.leg_limits
                )
                monitor.begin_step()
                _, _, term, trunc, info = env.step(command, substep_callback=monitor.sample_gpu)
                require_roll_support_only(env)
                contact = monitor.metrics()
                geometry = env.contact_geometry.measure(
                    env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
                )
                done = term.flatten() | trunc.flatten() | contact["contact_constraint_failure"]
                record = {
                    "active": active,
                    "qpos_before": before_q,
                    "qvel_before": before_v,
                    "previous_target": before_target,
                    "raw45": raw,
                    "actor55": obs[:, :55],
                    "sac_action": learned,
                    "previous_delta": previous_delta,
                    "joint_delta": delta,
                    "requested": requested,
                    "executed_target": env.leg_target,
                    "qpos_after": env.q,
                    "qvel_after": env.v,
                    "forward_speed_mps": info["forward_speed"],
                    "hand_region": geometry["hand_region"],
                    "motor_torque": env.sim.data.actuator_force[:, env.crank_act],
                    "support_torque": env.sim.data.xfrc_applied[:, env.frame, 3:],
                    "physical_terminated": term.flatten(),
                    "truncated": trunc.flatten(),
                    **contact,
                }
                frames.append({k: v.detach().cpu().numpy().copy() for k, v in record.items()})
                previous_delta = delta.clone()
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
            raise RuntimeError(f"No frames: {failure}")
        d = {k: np.stack([r[k] for r in frames]) for k in frames[0]}
        np.savez_compressed(args.output / "states.npz", **d)
        rows = []
        for i, c in enumerate(cases):
            n = int(d["active"][:, i].sum())
            last = n - 1
            full = (
                n == round(args.seconds / env.dt)
                and not bool(
                    d["contact_constraint_failure"][last, i] or d["physical_terminated"][last, i]
                )
                and failure is None
            )
            crank = (
                float(d["qpos_after"][last, i, env.crank_q])
                - float(d["qpos_before"][0, i, env.crank_q])
            ) / (2 * np.pi)
            tail = d["qvel_after"][max(0, n - 250) : n, i, env.spins[0]]
            distance = float(d["qpos_after"][last, i, 0] - d["qpos_before"][0, i, 0])
            qualified_rows = [
                {
                    "crank_before_rad": float(d["qpos_before"][t, i, env.crank_q]),
                    "crank_after_rad": float(d["qpos_after"][t, i, env.crank_q]),
                    "crank_speed_rad_s": float(d["qvel_after"][t, i, env.spins[0]]),
                    "rear_wheel_speed_rad_s": float(d["qvel_after"][t, i, env.spins[1]]),
                    "motor_torque_Nm": float(d["motor_torque"][t, i]),
                    "hand_region": d["hand_region"][t, i],
                    "hand_opposition": d["hand_opposed_substep_fraction"][t, i] >= 1 - 1e-6,
                    "foot_normal_N": d["correct_foot_mean_normal_N"][t, i],
                    "forward_speed_mps": float(d["forward_speed_mps"][t, i]),
                    "frame_position_before_m": d["qpos_before"][t, i, :3],
                    "frame_position_world_m": d["qpos_after"][t, i, :3],
                    "terminated": bool(d["physical_terminated"][t, i]),
                    **{k: d[k][t, i] for k in contact},
                }
                for t in range(n)
            ]
            qualification = qualify_road(
                qualified_rows,
                settings,
                cfg,
                env.dt,
                round(args.seconds / env.dt),
                error=str(failure) if failure else None,
            )
            rows.append(
                c
                | {
                    "duration_s": n * env.dt,
                    "net_crank_turns": crank,
                    "forward_distance_m": distance,
                    "final_forward_speed_mps": float(d["forward_speed_mps"][last, i]),
                    "actual_last5s_crank_speed_rad_s": float(tail.mean()),
                    "actual_last5s_forward_speed_mps": float(
                        d["forward_speed_mps"][max(0, n - 250) : n, i].mean()
                    ),
                    "each_foot_work_J": d["correct_foot_work_J"][:n, i]
                    .sum(0, dtype=float)
                    .tolist(),
                    "each_foot_positive_work_J": d["correct_foot_positive_work_J"][:n, i]
                    .sum(0, dtype=float)
                    .tolist(),
                    "each_foot_negative_work_J": d["correct_foot_negative_work_J"][:n, i]
                    .sum(0, dtype=float)
                    .tolist(),
                    "max_foot_error_m": float(d["max_foot_position_error_m"][:n, i].max()),
                    "contact_failed": bool(d["contact_constraint_failure"][last, i]),
                    "physical_failed": bool(d["physical_terminated"][last, i]),
                    "complete_window": full,
                    "moving_continuation_qualification": qualification,
                    "sustained_pedaling": bool(
                        full and crank >= 3 and tail.mean() >= 1.85 and distance >= 10
                    ),
                    "scope": "supported moving-start20s continuation; not original cold-start qualification",
                }
            )
        write(
            args.output / "results.json",
            {
                "episodes": rows,
                "engine_failure": failure,
                "training_updates": 0,
                "frozen_bc_unchanged": True,
            },
        )
        write(args.output / "initialization.json", cases)
    summary = {}
    for speed in args.speeds:
        for mode in modes:
            rr = [r for r in rows if r["initial_speed_mps"] == speed and r["mode"] == mode]
            summary[f"{speed:g}_{mode}"] = {
                "mean_duration_s": float(np.mean([r["duration_s"] for r in rr])),
                "mean_net_turns": float(np.mean([r["net_crank_turns"] for r in rr])),
                "full_window": sum(r["complete_window"] for r in rr),
                "sustained_pedaling": sum(r["sustained_pedaling"] for r in rr),
            }
    write(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "tmp/new_model/new_model_synergy_anchor_20261207"
    )
    parser.add_argument("--candidate", type=Path)
    parser.add_argument(
        "--phase-reference",
        type=Path,
        help="Standalone JSON reference; no neural checkpoints loaded",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speeds", type=float, nargs="+", default=[0, 0.5, 1, 1.5, 2])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["bc", "difference", "hold", "absolute", "phase"],
        default=["bc", "difference", "hold"],
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (
        args.repeats < 1
        or args.seconds <= 0
        or any(not np.isfinite(s) or s < 0 for s in args.speeds)
    ):
        parser.error("Positive horizon/repeats and finite nonnegative speeds required")
    args.output = args.output.resolve()
    args.experiment = args.experiment.resolve()
    if args.candidate:
        args.candidate = args.candidate.resolve()
    if args.phase_reference:
        args.phase_reference = args.phase_reference.resolve()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=args.seed))
    evaluate(args)
