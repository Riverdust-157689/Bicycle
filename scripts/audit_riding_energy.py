"""Paired free-frame energy audit: learned pedaling, fixed leg targets, and zero leg actuators."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.deployment_observations import write_observation_contract
from bicycle_sim.rl.energy_audit import (
    SubstepEnergyAudit,
    actuator_groups,
    assert_xml_roundtrip_match,
    mechanical_energy,
)
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.skrl_agents import deterministic_actions
from bicycle_sim.rl.steering_env import SteeringGpuEnv
from bicycle_sim.rl.steering_policy import load_deployment

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ("learned_legs", "fixed_leg_targets", "leg_actuators_off")


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(model, arrays, run, endings):
    pairs = run["pairs"]
    print("Computing CPU energy from saved GPU states; no CPU integration", flush=True)
    energy = mechanical_energy(model, arrays["qpos"], arrays["qvel"])
    arrays["energy_potential_J"], arrays["energy_kinetic_J"] = energy[..., 0], energy[..., 1]
    arrays["energy_change_J"] = energy.sum(-1) - energy[0].sum(-1)
    arrays["balance_residual_J"] = (
        arrays["energy_change_J"]
        - arrays["work"].sum(-1)
        - arrays["passive_work"]
        - arrays["constraint_work"]
    )
    arrays["effective_work"] = arrays["work"] + arrays["implicit_work"]
    arrays["effective_passive_work"] = arrays["passive_work"] + arrays["implicit_passive_work"]
    arrays["integration_residual_J"] = (
        arrays["balance_residual_J"]
        - arrays["implicit_work"].sum(-1)
        - arrays["implicit_passive_work"]
    )
    groups = actuator_groups(model)
    episodes = []
    for i in range(pairs * len(CONTROLS)):
        last = int(np.flatnonzero(arrays["active"][:, i])[-1])
        row = {
            "world": i,
            "sample": i % pairs,
            "control": CONTROLS[i // pairs],
            "seconds": float(arrays["time_s"][last]),
            "completed": last == len(arrays["time_s"]) - 1 and str(i) not in endings,
            "ending": endings.get(str(i)),
            "end_speed_mps": float(arrays["speed_mps"][last, i]),
            "max_abs_roll_deg": float(np.degrees(abs(arrays["roll_rad"][: last + 1, i]).max())),
            "foot_work_J": float(arrays["foot_work_J"][last, i]),
            "foot_midpoint_work_J": float(arrays["foot_mid_work"][last, i]),
            "rear_work_J": float(arrays["rear_work_J"][last, i]),
            "crank_turns": float(arrays["crank_turns"][last, i]),
            "foot_contact_fraction": arrays["foot_contact_fraction"][last, i].tolist(),
            "initial_kinetic_J": float(energy[0, i, 1]),
            "kinetic_change_J": float(energy[last, i, 1] - energy[0, i, 1]),
            "potential_change_J": float(energy[last, i, 0] - energy[0, i, 0]),
            "passive_work_J": float(arrays["passive_work"][last, i]),
            "constraint_work_J": float(arrays["constraint_work"][last, i]),
            "balance_residual_J": float(arrays["balance_residual_J"][last, i]),
            "integration_residual_J": float(arrays["integration_residual_J"][last, i]),
            "effective_passive_work_J": float(arrays["effective_passive_work"][last, i]),
            "effective_actuator_work_J": {
                k: float(arrays["effective_work"][last, i, ids].sum()) for k, ids in groups.items()
            },
            "implicit_work_correction_J": {
                k: float(arrays["implicit_work"][last, i, ids].sum()) for k, ids in groups.items()
            },
            "actuator_work_J": {
                k: float(arrays["work"][last, i, ids].sum()) for k, ids in groups.items()
            },
            "unclamped_actuator_work_J": {
                k: float(arrays["unclamped_work"][last, i, ids].sum()) for k, ids in groups.items()
            },
            "actuator_positive_work_J": {
                k: float(arrays["positive"][last, i, ids].sum()) for k, ids in groups.items()
            },
            "actuator_pre_velocity_work_J": {
                k: float(arrays["pre_work"][last, i, ids].sum()) for k, ids in groups.items()
            },
        }
        delta = row["kinetic_change_J"] + row["potential_change_J"]
        scale = max(
            1.0,
            abs(delta),
            sum(abs(v) for v in row["actuator_work_J"].values())
            + abs(row["passive_work_J"])
            + abs(row["constraint_work_J"]),
        )
        row["energy_closure_tolerance_J"] = max(1.0, 0.05 * scale)
        row["raw_energy_closure_passed"] = (
            abs(row["balance_residual_J"]) <= row["energy_closure_tolerance_J"]
        )
        adjusted_scale = max(
            1.0,
            abs(delta),
            sum(abs(v) for v in row["effective_actuator_work_J"].values())
            + abs(row["effective_passive_work_J"])
            + abs(row["constraint_work_J"]),
        )
        row["integration_closure_tolerance_J"] = max(1.0, 0.05 * adjusted_scale)
        row["integration_energy_closure_passed"] = (
            abs(row["integration_residual_J"]) <= row["integration_closure_tolerance_J"]
        )
        episodes.append(row)
    paired = []
    for sample in range(pairs):
        ids = [j * pairs + sample for j in range(len(CONTROLS))]
        last = min(int(np.flatnonzero(arrays["active"][:, i])[-1]) for i in ids)
        paired.append(
            {
                "sample": sample,
                "common_seconds": float(arrays["time_s"][last]),
                "controls": [
                    {
                        "control": CONTROLS[j],
                        "speed_mps": float(arrays["speed_mps"][last, i]),
                        "foot_work_J": float(arrays["foot_work_J"][last, i]),
                        "kinetic_change_J": float(energy[last, i, 1] - energy[0, i, 1]),
                    }
                    for j, i in enumerate(ids)
                ],
            }
        )
    summary = []
    for control in CONTROLS:
        rows = [r for r in episodes if r["control"] == control]
        summary.append(
            {
                "control": control,
                "completed": sum(r["completed"] for r in rows),
                "episodes": len(rows),
                **{
                    "mean_" + k: float(np.mean([r[k] for r in rows]))
                    for k in (
                        "seconds",
                        "end_speed_mps",
                        "foot_work_J",
                        "rear_work_J",
                        "kinetic_change_J",
                        "potential_change_J",
                        "passive_work_J",
                        "constraint_work_J",
                        "balance_residual_J",
                        "integration_residual_J",
                    )
                },
                "mean_actuator_work_J": {
                    k: float(np.mean([r["actuator_work_J"][k] for r in rows])) for k in groups
                },
                "mean_effective_actuator_work_J": {
                    k: float(np.mean([r["effective_actuator_work_J"][k] for r in rows]))
                    for k in groups
                },
                "mean_implicit_work_correction_J": {
                    k: float(np.mean([r["implicit_work_correction_J"][k] for r in rows]))
                    for k in groups
                },
                "raw_energy_closure_passed": sum(r["raw_energy_closure_passed"] for r in rows),
                "integration_energy_closure_passed": sum(
                    r["integration_energy_closure_passed"] for r in rows
                ),
            }
        )
    return {
        "groups": summary,
        "episodes": episodes,
        "paired_common_horizon": paired,
        "energy_scope": "Mechanical work after native joint-level actuatorfrcrange, not battery energy. Unclamped actuator_force work is retained only for comparison. Freewheel work is internal dissipation; rear work is not an additional source. Constraint work includes stabilization and friction.",
        "quadrature": "cached force times mean(pre,post) velocity; implicitfast smooth-force Jacobian correction D*(v_post-v_pre) integrated separately; none of these terms uses endpoint energy to force closure",
        "cpu_physics_steps": 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "demos/zero_support_riding/policies/upper_bc/upper_policy.pt",
    )
    p.add_argument(
        "--initial",
        type=Path,
        default=ROOT / "output/phase2/riding_models_20261123/upper_sac_heading/holdout",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--seconds", type=float, default=30)
    args = p.parse_args()
    args.output, args.checkpoint, args.initial = (
        args.output.resolve(),
        args.checkpoint.resolve(),
        args.initial.resolve(),
    )
    if args.output.exists() or not 1 <= args.pairs <= 16 or not 0.02 <= args.seconds <= 60:
        p.error("Choose a new output, 1..16 pairs and .02..60 seconds")
    if not torch.cuda.is_available():
        p.error("Visible CUDA is required")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    policy, saved = load_deployment(args.checkpoint, "cpu")
    if saved.get("training_stage") != "bc_balance_only":
        p.error("Use the recommended BC deployment")
    if "runtime_root" in saved:
        os.chdir((args.checkpoint.parent / saved["runtime_root"]).resolve())
    task = dict(
        saved["task"], num_envs=3 * args.pairs, episode_seconds=max(5.0, args.seconds + 0.04)
    )
    sources = [
        args.checkpoint,
        args.initial / "initial_states.npz",
        args.initial / "model.xml",
        Path(task["leg_checkpoint"]) / "agent.pt",
        Path(task["leg_checkpoint"]) / "checkpoint.json",
        ROOT / "scripts/audit_riding_energy.py",
        ROOT / "src/bicycle_sim/rl/energy_audit.py",
        ROOT / "src/bicycle_sim/rl/deployment_observations.py",
    ]
    sources += [
        ROOT / "src/bicycle_sim/rl" / name
        for name in (
            "steering_env.py",
            "upper_balance_env.py",
            "pedaling_env.py",
            "rider_gpu_env.py",
        )
    ]
    sources = [f.resolve() for f in sources]
    hashes = {str(f): sha(f) for f in sources}
    (args.output / "sources").mkdir()
    for f in sources:
        if f.suffix == ".py":
            shutil.copyfile(f, args.output / "sources" / f.name)
    run = {
        "command": sys.argv,
        "task": task,
        "pairs": args.pairs,
        "seconds": args.seconds,
        "controls": CONTROLS,
        "source_sha256": hashes,
        "checkpoint": str(args.checkpoint),
        "initial": str(args.initial),
        "control_timestep_s": 0.02,
        "physics_timestep_s": 0.002,
        "closure_protocol": "abs(residual) <= max(1 J, 5% of max(abs(delta energy), sum(abs(group work))+abs(passive)+abs(constraint)))",
        "integration_closure_protocol": "same threshold using work with the separately recorded implicitfast Jacobian adjustment; no endpoint energy is used to calculate work",
        "fixed_legs": "initial actuator ctrl targets, all leg servos retained",
        "off_legs": "per-world leg actuator gainprm and biasprm set to zero; passive joint damping retained",
    }
    write(args.output / "run.json", run)
    started = time.monotonic()
    failure = None
    frames, endings = [], {}
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        policy = policy.to("cuda:0").eval().requires_grad_(False)
        env = SteeringGpuEnv(task)
        inner = env.inner
        reference = mujoco.MjModel.from_xml_path(str(args.initial / "model.xml"))
        run["xml_geometry_rounding_m"] = assert_xml_roundtrip_match(env.model, reference)
        np.testing.assert_array_equal(env.model.jnt_actfrclimited, reference.jnt_actfrclimited)
        np.testing.assert_array_equal(env.model.jnt_actfrcrange, reference.jnt_actfrcrange)
        write(args.output / "run.json", run)
        assert env.model.neq == 0 and env.model.opt.timestep == 0.002 and env.dt == 0.02
        env.reset(torch.arange(env.num_envs, device=env.device))
        source_run = json.loads((args.initial / "run.json").read_text())
        source_start = source_run["controls"].index("bc_nn") * source_run["pairs"]
        source_ids = source_start + np.arange(env.num_envs) % args.pairs
        initial = {}
        with np.load(args.initial / "initial_states.npz") as f:
            for key, dst in (
                ("qpos", inner.q),
                ("qvel", inner.v),
                ("ctrl", inner.sim.data.ctrl[:]),
            ):
                initial[key] = f[key][source_ids].copy()
                dst.copy_(torch.as_tensor(initial[key], device=env.device, dtype=dst.dtype))
        for value in initial.values():
            np.testing.assert_array_equal(
                value.reshape(3, args.pairs, -1),
                np.broadcast_to(value[: args.pairs], (3, args.pairs, value.shape[-1])),
            )
        np.savez_compressed(args.output / "initial_states.npz", **initial)
        inner.sim.data.qacc_warmstart[:].zero_()
        inner.sim.expand_model_fields(("actuator_gainprm", "actuator_biasprm"))
        legs = inner.maps["leg_act"]
        off = torch.arange(2 * args.pairs, 3 * args.pairs, device=env.device)
        for name in ("actuator_gainprm", "actuator_biasprm"):
            field = getattr(inner.sim.model, name)
            field[off[:, None], legs[None, :], :] = 0
            np.testing.assert_array_equal(
                field[: args.pairs].cpu().numpy(),
                np.broadcast_to(
                    np.asarray(getattr(env.model, name), dtype=np.float32),
                    tuple(field[: args.pairs].shape),
                ),
            )
        np.savez_compressed(
            args.output / "actuator_variants.npz",
            **{
                name: getattr(inner.sim.model, name).cpu().numpy()
                for name in ("actuator_gainprm", "actuator_biasprm")
            },
        )
        inner.sim.forward()
        inner.update_finger_contacts()
        env.upper.leg_env.initial_position.copy_(inner.q[:, :3])
        env.upper.leg_env.initial_crank.copy_(inner.q[:, inner.crank_q])
        env.upper.leg_env.initial_forward.copy_(
            inner.sim.data.xmat[:, inner.frame].reshape(-1, 3, 3)[:, :, 0]
        )
        mujoco.mj_saveLastXML(str(args.output / "model.xml"), env.model)
        hold = torch.arange(args.pairs, 2 * args.pairs, device=env.device)
        fixed = inner.sim.data.ctrl[:][hold[:, None], legs[None, :]].clone()
        original_control = inner.apply_leg_control

        def leg_control():
            original_control()
            inner.leg_target[hold] = fixed
            inner.sim.data.ctrl[hold[:, None], legs[None, :]] = fixed

        inner.apply_leg_control = leg_control
        monitor = SubstepEnergyAudit(inner)
        write_observation_contract(env, args.output)
        original = inner.physics_substep

        def physics_substep():
            before = inner.v.clone()
            original()
            monitor.after_step(before)

        inner.physics_substep = physics_substep
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

        def snapshot(t, alive, info=None):
            R, velocity, _ = inner.state()
            item = {
                "time_s": t,
                "qpos": inner.q.cpu().numpy().copy(),
                "qvel": inner.v.cpu().numpy().copy(),
                "ctrl": inner.sim.data.ctrl[:].cpu().numpy().copy(),
                "active": alive.cpu().numpy().copy(),
                "speed_mps": velocity[:, 0].cpu().numpy().copy(),
                "roll_rad": torch.atan2(R[:, 2, 1], R[:, 2, 2]).cpu().numpy().copy(),
                "foot_work_J": np.zeros(env.num_envs),
                "rear_work_J": np.zeros(env.num_envs),
                "crank_turns": np.zeros(env.num_envs),
                "foot_contact_fraction": np.zeros((env.num_envs, 2)),
            }
            if info is not None:
                for key, source in (
                    ("foot_work_J", "foot_net_work_J"),
                    ("rear_work_J", "rear_drive_work_J"),
                    ("crank_turns", "crank_net_turns"),
                    ("foot_contact_fraction", "foot_contact_fraction"),
                ):
                    item[key] = info[source].cpu().numpy().copy()
            item.update(monitor.snapshot())
            return item

        frames.append(snapshot(0.0, active))
        try:
            for step in range(round(args.seconds / env.dt)):
                monitor.active.copy_(active)
                action = deterministic_actions(policy, env.observe(), "sac")
                alive = active.clone()
                _, _, terminated, truncated, info = env.step(action)
                assert inner.sim.data.xfrc_applied[:].abs().max() == 0
                assert inner.sim.data.qfrc_applied[:].abs().max() == 0
                assert inner.sim.data.actuator_force[off[:, None], legs[None, :]].abs().max() == 0
                assert inner.sim.data.actuator_force[:, inner.crank_act].abs().max() == 0
                frames.append(snapshot((step + 1) * env.dt, alive, info))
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
                        f"t={(step + 1) * env.dt:.2f}s active={int(active.sum())}/{env.num_envs}",
                        flush=True,
                    )
                if not active.any():
                    break
        except (RiderPhysicsError, RuntimeError, ValueError) as exc:
            failure = {"time_s": len(frames[1:]) * env.dt, "reason": str(exc)}
        arrays = {key: np.stack([f[key] for f in frames]) for key in frames[0]}
        report = summarize(env.model, arrays, run, endings)
        report.update(
            completed_without_exception=failure is None,
            interruption=failure,
            elapsed_wall_seconds=time.monotonic() - started,
            substep_calls=monitor.calls,
            transmission_velocity_max_error=float(monitor.transmission_max_error),
            delivered_joint_force_reconstruction_max_error=float(monitor.delivered_force_max_error),
            maximum_actuator_force=monitor.force_max.cpu().numpy().tolist(),
            maximum_integration_effective_actuator_force=monitor.effective_force_max.cpu()
            .numpy()
            .tolist(),
        )
        np.savez_compressed(args.output / "states.npz", **arrays)
        write(args.output / "results.json", report)
        write(
            args.output / "validation.json",
            {
                "data_checks_passed": failure is None
                and float(monitor.transmission_max_error) < 1e-4
                and float(monitor.delivered_force_max_error) < 1e-4,
                "paired_initial_states_identical": True,
                "zero_external_forces": True,
                "zero_crank_motor": True,
                "leg_off_group_actuator_force_zero": True,
                "source_files_unchanged": all(sha(Path(k)) == v for k, v in hashes.items()),
                "raw_energy_closure_passed": all(
                    r["raw_energy_closure_passed"] for r in report["episodes"]
                ),
                "integration_energy_closure_passed": all(
                    r["integration_energy_closure_passed"] for r in report["episodes"]
                ),
                "closure_is_separate_from_data_checks": True,
            },
        )
        for row in report["groups"]:
            print(json.dumps(row), flush=True)
        print(json.dumps({"output": str(args.output), "interruption": failure}), flush=True)
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
