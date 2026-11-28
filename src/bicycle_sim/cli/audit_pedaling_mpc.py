"""Cold-replan native CPU probes from saved GPU poses/controllers; not GPU validation."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.control.hand_synergy import finger_targets_tensor
from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    PedalingSamplingMpc,
    require_unassisted,
    validate_planning_environment,
)
from bicycle_sim.control.pedaling_native_audit import NativeBatch, NativeClone, tensor
from bicycle_sim.rl.rider_model import build_rider_model
from bicycle_sim.rl.whole_body import advance_offset


def restore_recorded_state(env, planner, track, cfg, at_seconds):
    matches = np.flatnonzero(np.isclose(track["time_s"], at_seconds, atol=1e-6, rtol=0))
    if len(matches) != 1:
        raise ValueError(f"Need exactly one recorded frame at {at_seconds} s")
    index = int(matches[0])
    expected_times = np.arange(index + 1) * env.dt
    if not np.allclose(track["time_s"][: index + 1], expected_times, atol=1e-6, rtol=0):
        raise ValueError("Probe requires a single contiguous episode starting at zero")
    for action in tensor(track["action"][1 : index + 1]):
        env.offset = advance_offset(
            env.offset,
            action[None, :14],
            cfg["arm_offset_limit_rad"],
            cfg["arm_target_rate_rad_s"],
            env.dt,
        )
        env.waist_offset = advance_offset(
            env.waist_offset,
            action[None, 32:],
            env.waist_scale,
            cfg["waist_target_rate_rad_s"],
            env.dt,
        )
        desired = (
            cfg["hand_nominal_closure"] + cfg["hand_closure_action_scale"] * action[None, 14:20]
        ).clamp(0, 1)
        delta = cfg["hand_closure_rate_per_s"] * env.dt
        env.closure += (desired - env.closure).clamp(-delta, delta)
    env.leg_target.copy_(tensor(track["leg_executed_target_rad"][index : index + 1]))
    env.previous.copy_(tensor(track["action"][index : index + 1]))
    env.length.fill_(index)
    hands = finger_targets_tensor(
        env.closure,
        env.maps["hand_open"],
        env.maps["hand_closed"],
        env.maps["hand_columns"],
        env.hand_limits,
    )
    d = env.data[0]
    d.qpos[:], d.qvel[:], d.time = track["qpos"][index], track["qvel"][index], at_seconds
    d.ctrl[env.maps["leg_act"]] = env.leg_target[0].numpy()
    d.ctrl[env.maps["arm_act"]] = (
        (tensor(env.ctrl0[env.maps["arm_act"]]) + env.offset[0])
        .clamp(env.arm_limits[:, 0], env.arm_limits[:, 1])
        .numpy()
    )
    d.ctrl[env.maps["waist_act"]] = (
        (tensor(env.ctrl0[env.maps["waist_act"]]) + env.waist_offset[0])
        .clamp(env.waist_limits[:, 0], env.waist_limits[:, 1])
        .numpy()
    )
    d.ctrl[env.maps["hand_act"]] = hands[0].numpy()
    d.qacc_warmstart[:] = 0
    mujoco.mj_forward(env.m, d)
    env.refresh()
    monitor = planner.execution_contacts
    # Only interval maxima were saved, not the last 2 ms timer values. Start
    # conservatively from those upper bounds instead of silently zeroing them.
    for key in ("both_unloaded_s", "each_unloaded_s", "hand_ungrasped_s"):
        getattr(monitor, key).copy_(tensor(track[f"max_{key}"][index : index + 1]))
    if "contact_constraint_failure" in track:
        monitor.failed.fill_(bool(track["contact_constraint_failure"][index]))
    monitor.begin_step()
    require_unassisted(env)
    return index


def make_probe(cfg, settings, built, track, at_seconds, seed):
    validate_planning_environment(cfg)
    execution, rollout = NativeBatch(cfg, built, 1), NativeBatch(cfg, built, settings.candidates)
    planner = object.__new__(PedalingSamplingMpc)
    planner.execution, planner.rollout, planner.settings = execution, rollout, settings
    planner.clone = NativeClone(execution, rollout)
    planner.execution_contacts = PedalingContactMonitor(1, "cpu", settings)
    planner.rollout_contacts = PedalingContactMonitor(settings.candidates, "cpu", settings)
    planner.generator = torch.Generator().manual_seed(seed)
    planner.warm_actions, planner.warm_parameters = None, None
    planner.noise = tensor(
        [settings.arm_noise] * 14
        + [settings.finger_noise] * 6
        + [settings.leg_noise] * 12
        + [settings.waist_noise] * 3
    ).expand(settings.knots, -1)
    # Preserve the accepted initial pelvis/seat offset, not a displaced probe pose.
    rollout._planning_body_offset = (
        execution.sim.data.xpos[0, execution.pelvis_body]
        - execution.sim.data.geom_xpos[0, execution.seat_geom]
    ).clone()
    restore_recorded_state(execution, planner, track, cfg, at_seconds)
    return planner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--times", type=float, nargs="+", default=[1.68, 2.0])
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--horizon-steps", type=int, default=64)
    parser.add_argument("--execute-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--modes", choices=("legacy", "structured"), nargs="+", default=["legacy", "structured"]
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new output directory")
    if args.execute_steps < 0:
        parser.error("execute-steps must be nonnegative")
    meta = json.loads((args.recording / "run.json").read_text())
    cfg = meta["environment"]
    settings = replace(
        PedalingMpcSettings(), candidates=args.candidates, horizon_steps=args.horizon_steps
    )
    with np.load(args.recording / "trajectory.npz") as data:
        track = {key: data[key] for key in data.files}
    torch.set_num_threads(1)
    built = build_rider_model(cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "backend": "MuJoCo/native/CPU",
        "scope": "Cold replan from recorded qpos/qvel and reconstructed controller targets; not exact GPU state replay, qualification, or demonstrations",
        "limitations": [
            "GPU solver warmstart and previous teacher plan were not saved; native forward initializes a new solver state.",
            "Contact-loss timers start from conservative saved interval maxima, not exact end-of-substep timers.",
            "Source weights/physical configuration are taken from the recording; structured proposal settings use current defaults.",
        ],
        "recording": str(args.recording),
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path("src/bicycle_sim").rglob("*.py"))
        },
        "probes": [],
    }
    for at_seconds in args.times:
        for mode in args.modes:
            s = replace(
                settings,
                **{
                    **meta["planner"],
                    "candidates": args.candidates,
                    "horizon_steps": args.horizon_steps,
                    "execute_steps": min(meta["planner"]["execute_steps"], args.horizon_steps),
                    "structured_fraction": 0.0
                    if mode == "legacy"
                    else settings.structured_fraction,
                },
            )
            planner = make_probe(cfg, s, built, track, at_seconds, args.seed)
            probe = {
                "at_seconds": at_seconds,
                "mode": mode,
                "settings": asdict(s),
                "plans": [],
                "executed": [],
            }
            start = time.monotonic()
            phase_before = float(planner.execution.q[0, planner.execution.crank_q])
            while True:
                actions, plan = planner.plan()
                probe["plans"].append(plan)
                if actions is None or len(probe["executed"]) >= args.execute_steps:
                    break
                for action in actions[: args.execute_steps - len(probe["executed"])]:
                    _, _, failure, _, info = planner.execute(action[None])
                    require_unassisted(planner.execution)
                    probe["executed"].append(
                        {
                            "time_s": float(planner.execution.length[0]) * planner.execution.dt,
                            "crank_rad": float(planner.execution.q[0, planner.execution.crank_q]),
                            "crank_speed_rad_s": float(info["crank_speed_rad_s"][0]),
                            "physical_failure": bool(failure[0, 0]),
                            **{
                                key: value[0].tolist()
                                for key, value in planner.execution_contacts.metrics().items()
                            },
                        }
                    )
                    if failure.any() or planner.execution_contacts.failed.any():
                        break
                if (
                    len(probe["executed"]) >= args.execute_steps
                    or planner.execution_contacts.failed.any()
                    or failure.any()
                ):
                    break
            probe["wall_seconds"] = time.monotonic() - start
            probe["executed_progress_rad"] = (
                float(planner.execution.q[0, planner.execution.crank_q]) - phase_before
            )
            report["probes"].append(probe)
            (args.output / "results.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            print(
                json.dumps(
                    {
                        "time_s": at_seconds,
                        "mode": mode,
                        "wall_s": round(probe["wall_seconds"], 1),
                        "chosen_origin": probe["plans"][0].get("best_candidate_origin"),
                        "executed_progress_rad": probe["executed_progress_rad"],
                        "iterations": [
                            row["feasibility"] for row in probe["plans"][0]["iterations"]
                        ],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    with torch.no_grad():
        main()
