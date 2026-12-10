"""Separate target-recurrence sensitivity from short, full-state physical perturbation tests."""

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
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_phase_bc import PhaseActor, sha, write
from train_road_residual_sac import ActorPrefix
from train_road_synergy_bc import load_synergy, servo_target
from train_road_synergy_sac import SynergyAdjustment, observations

MODES = (
    "bc",
    "pulse_pos",
    "pulse_neg",
    "constant_pos",
    "constant_neg",
    "difference_pos",
    "difference_neg",
    "learned_increment",
    "learned_difference",
)


def perturbations(mode_ids, step, amplitude, coordinate, learned):
    action = torch.zeros_like(learned)
    for name, sign in (("pos", 1), ("neg", -1)):
        for prefix in ("pulse", "constant", "difference"):
            if prefix != "pulse" or step == 0:
                action[mode_ids == MODES.index(prefix + "_" + name), coordinate] = sign * amplitude
    for mode in ("learned_increment", "learned_difference"):
        selected = mode_ids == MODES.index(mode)
        action[selected] = learned[selected]
    return action


def difference_mask(mode_ids):
    return (
        (mode_ids == MODES.index("difference_pos"))
        | (mode_ids == MODES.index("difference_neg"))
        | (mode_ids == MODES.index("learned_difference"))
    )


def requested_target(base, corrected, previous_delta, mask):
    delta = corrected - base
    return corrected - torch.where(mask[:, None], previous_delta, 0), delta


def load_policy(experiment, device):
    run = json.loads((experiment / "anchored/run.json").read_text())
    task = run["task"]
    if sha(Path(task["base_dir"]) / "last_model.pt") != task["base_model_sha256"]:
        raise ValueError("Frozen BC changed")
    base, meta = load_synergy(Path(task["base_dir"]), device)
    decoder = SynergyAdjustment(base, task["logit_adjustment_scale"])
    policy = ActorPrefix(inputs=55, outputs=12).to(device)
    state = torch.load(experiment / "anchored/policy.pt", map_location=device, weights_only=True)
    policy.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("net.")})
    return run, decoder, policy.eval(), meta


def offline(args):
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    run, decoder, policy, meta = load_policy(args.experiment, "cpu")
    model, _, _, maps = build_rider_model(run["environment"] | {"num_envs": 1})
    if model_fingerprint(model) != meta["physics_fingerprint"]:
        raise ValueError("Physical model differs")
    limits = torch.tensor(model.actuator_ctrlrange[maps["leg_act"]], dtype=torch.float32)
    basis = decoder.base.basis.double().numpy()
    projection = np.eye(12) - basis @ basis.T
    args.output.mkdir(parents=True, exist_ok=False)
    reports = []
    jacobians = []
    for folder_name in ("evaluation", "matched_evaluation"):
        entries = json.loads((args.experiment / folder_name / "results.json").read_text())[
            "episodes"
        ]
        for row in entries:
            path = args.experiment / folder_name / row["path"]
            data = dict(
                np.load(
                    path / ("demonstrations.npz" if row["role"] == "cold" else "transitions.npz")
                )
            )
            if row["role"] != "cold":
                data.update(dict(np.load(path / "policy_inputs.npz")))
            raw = torch.tensor(data["raw_input45"])
            with torch.no_grad():
                zero = servo_target(raw[:, 27:39], decoder.base(raw), limits).numpy().astype(float)
                actual = servo_target(
                    raw[:, 27:39],
                    decoder.components(raw, torch.tensor(data["sac_action"]))["desired"],
                    limits,
                ).numpy()
            assert np.max(np.abs(actual - data["leg_target_after"])) < 2e-5
            before, after = (
                data["leg_target_before"].astype(float),
                data["leg_target_after"].astype(float),
            )
            np.testing.assert_array_equal(before[1:], after[:-1])
            local = after - zero
            baseline = zero - before
            identity = float(np.max(np.abs((baseline + local).sum(0) - (after[-1] - before[0]))))
            assert identity < 1e-10
            cumulative = np.cumsum(local, axis=0)
            report = {
                "controller": row["controller"],
                "role": row["role"],
                "repeat": row["repeat"],
                "frames": len(raw),
                "mean_local_absolute_correction_mrad": float(np.abs(local).mean() * 1000),
                "max_local_absolute_correction_mrad": float(np.abs(local).max() * 1000),
                "max_accumulated_local_correction_mrad": float(np.abs(cumulative).max() * 1000),
                "max_accumulated_orthogonal_correction_mrad": float(
                    np.abs(cumulative @ projection).max() * 1000
                ),
                "algebraic_identity_max_error_rad": identity,
            }
            reports.append(report)
            np.savez_compressed(
                args.output / (row["path"] + ".npz"),
                local_correction=local,
                cumulative=cumulative,
                baseline_increment=baseline,
                previous=before,
                executed=after,
            )
            if row["controller"] == "bc" and row["repeat"] == 0:
                frozen = raw[0].clone()
                extra = torch.tensor(data["sac_actor_input"][0, 45:])
                matrices = {}
                for kind in ("bc", "learned"):

                    def target(previous, frozen=frozen, extra=extra, kind=kind):
                        feature = torch.cat((frozen[:27], previous, frozen[39:]))[None]
                        actor = torch.cat(
                            (
                                (feature - decoder.base.input_mean) / decoder.base.input_scale,
                                extra[None],
                            ),
                            -1,
                        ).clamp(-10, 10)
                        action = torch.zeros(1, 12) if kind == "bc" else policy(actor).tanh()
                        desired = decoder.components(feature, action)["desired"][0]
                        return servo_target(previous, desired, limits)

                    matrix = (
                        torch.autograd.functional.jacobian(target, frozen[27:39]).detach().numpy()
                    )
                    matrices[kind] = matrix
                    jacobians.append(
                        {
                            "role": row["role"],
                            "controller": kind,
                            "spectral_radius": float(np.abs(np.linalg.eigvals(matrix)).max()),
                            "max_singular_value": float(
                                np.linalg.svd(matrix, compute_uv=False).max()
                            ),
                        }
                    )
                np.savez_compressed(args.output / (row["role"] + "_jacobian.npz"), **matrices)
    summary = {}
    for role in ("cold", "heldout331", "midpoint410"):
        for kind in ("bc", "control", "anchored"):
            selected = [r for r in reports if r["role"] == role and r["controller"] == kind]
            summary[role + "_" + kind] = {
                k: float(np.mean([r[k] for r in selected]))
                for k in (
                    "mean_local_absolute_correction_mrad",
                    "max_accumulated_local_correction_mrad",
                    "max_accumulated_orthogonal_correction_mrad",
                )
            }
    write(
        args.output / "results.json",
        {
            "reports": reports,
            "summary": summary,
            "frozen_state_jacobians": jacobians,
            "script_sha256": sha(Path(__file__)),
            "training_updates": 0,
            "scope": "local target contributions along recorded states, not the total counterfactual physical effect; Jacobian freezes physical state, not a plant stability proof",
        },
    )
    print(json.dumps({"summary": summary, "jacobians": jacobians}), flush=True)


def probe(args):
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.control.pedaling_snapshot import (
        capture_boundary,
        configuration_digest,
        save_snapshot,
    )
    from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand, require_roll_support_only
    from road_synergy_curriculum import BoundaryInstaller

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    run, decoder, policy, _meta = load_policy(args.experiment, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    count = len(MODES) * args.pairs
    cfg = run["environment"] | {"num_envs": 1}
    settings = PedalingMpcSettings(**run["task"]["contact_settings"])
    records = []
    with (
        shared_cuda_stream(args.device),
        torch.no_grad(),
        (args.output / "console.log").open("x") as log,
        contextlib.redirect_stdout(log),
    ):
        source = RiderGpuEnv(cfg, device=args.device)
        stand = PedalingDppoStand(source, seed=args.seed)
        stand.monitor = PedalingContactMonitor(1, args.device, settings)
        stand.reset(torch.tensor([0], device=args.device))
        cold = capture_boundary(source, stand.monitor, "gpu")
        save_snapshot(args.output / "cold_state.npz", cold)
        bank_meta = json.loads((args.bank / "manifest.json").read_text())
        middle = bank_meta["snapshots"][5]
        if middle["source_step"] != 410 or sha(args.bank / middle["file"]) != middle["sha256"]:
            raise ValueError("Expected unchanged midpoint410")
        cases = {
            "cold": (cold, cfg),
            "midpoint410": (dict(np.load(args.bank / middle["file"])), bank_meta["environment"]),
        }
        env = RiderGpuEnv(cfg | {"num_envs": count}, device=args.device)
        env._planning_pedal_halfsize = torch.tensor(
            env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=args.device
        )
        monitor = PedalingContactMonitor(count, args.device, settings)
        phase = PhaseActor(Path(run["task"]["phase_dir"]), args.device)
        mode_ids = torch.arange(len(MODES), device=args.device).repeat_interleave(args.pairs)
        mask = difference_mask(mode_ids)
        ids = torch.arange(count, device=args.device)
        steps = round(args.seconds / env.dt)
        for role, (snapshot, original_cfg) in cases.items():
            assert snapshot["configuration_digest"].item() == configuration_digest(original_cfg)
            for amplitude in args.amplitudes:
                path = args.output / f"{role}_a{amplitude:g}"
                path.mkdir()
                installer = BoundaryInstaller(env, monitor, snapshot, original_cfg)
                restore = installer.install(ids, ids, installer.capture())
                initial_state = installer.get_state().cpu().numpy()
                assert np.all(initial_state == initial_state[:1])
                np.savez_compressed(
                    path / "initial_states.npz",
                    integration_state=initial_state,
                    qpos=env.q.cpu().numpy(),
                    qvel=env.v.cpu().numpy(),
                )
                active = torch.ones(count, dtype=torch.bool, device=args.device)
                previous_delta = torch.zeros(count, 12, device=args.device)
                frames = []
                failure = None
                initial_crank = env.q[:, env.crank_q].clone()
                try:
                    for step in range(steps):
                        obs, raw = observations(env, phase, decoder)
                        learned = policy(obs).tanh()
                        action = perturbations(mode_ids, step, amplitude, args.coordinate, learned)
                        base = decoder.base(raw)
                        corrected = decoder.components(raw, action)["desired"]
                        desired, delta = requested_target(base, corrected, previous_delta, mask)
                        command = torch.zeros(count, 35, device=args.device)
                        target = torch.where(active[:, None], desired, env.leg_target)
                        command[:, LEG] = normalized_joint_targets(target, env.leg_limits)
                        sample = {
                            "active": active.clone(),
                            "qpos_before": env.q.clone(),
                            "qvel_before": env.v.clone(),
                            "raw45": raw.clone(),
                            "actor55": obs[:, :55].clone(),
                            "action": action.clone(),
                            "previous_target": env.leg_target.clone(),
                            "base_requested": base.clone(),
                            "joint_delta": delta.clone(),
                            "previous_delta": previous_delta.clone(),
                            "requested": desired.clone(),
                            "zero_delivered": servo_target(env.leg_target, base, env.leg_limits),
                        }
                        monitor.begin_step()
                        _, _, term, trunc, _ = env.step(
                            command, substep_callback=monitor.sample_gpu
                        )
                        require_roll_support_only(env)
                        contact = monitor.metrics()
                        done = (
                            term.flatten() | trunc.flatten() | contact["contact_constraint_failure"]
                        )
                        sample.update(
                            qpos_after=env.q.clone(),
                            qvel_after=env.v.clone(),
                            executed_target=env.leg_target.clone(),
                            physical_terminated=term.flatten().clone(),
                            truncated=trunc.flatten().clone(),
                            motor_torque=env.sim.data.actuator_force[:, env.crank_act].clone(),
                            support_torque=env.sim.data.xfrc_applied[:, env.frame, 3:].clone(),
                            **{k: v.clone() for k, v in contact.items()},
                        )
                        frames.append({k: v.cpu().numpy() for k, v in sample.items()})
                        previous_delta = delta
                        active = active & ~done
                        if step % 100 == 0:
                            print(
                                json.dumps(
                                    {
                                        "role": role,
                                        "amplitude": amplitude,
                                        "seconds": (step + 1) * env.dt,
                                        "active": int(active.sum()),
                                    }
                                ),
                                flush=True,
                            )
                        if not active.any():
                            break
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    failure = {"step": len(frames), "reason": str(exc)}
                if not frames:
                    raise RuntimeError(f"Probe produced no frames: {failure}")
                data = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
                np.savez_compressed(path / "states.npz", **data)
                rows = []
                for world in range(count):
                    valid = np.flatnonzero(data["active"][:, world])
                    last = int(valid[-1])
                    rows.append(
                        {
                            "mode": MODES[world // args.pairs],
                            "repeat": world % args.pairs,
                            "duration_s": len(valid) * env.dt,
                            "net_turns": float(
                                (
                                    data["qpos_after"][last, world, env.crank_q]
                                    - float(initial_crank[world])
                                )
                                / (2 * np.pi)
                            ),
                            "contact_failed": bool(data["contact_constraint_failure"][last, world]),
                            "physical_failed": bool(data["physical_terminated"][last, world]),
                            "max_foot_error_m": float(
                                data["max_foot_position_error_m"][valid, world].max()
                            ),
                            "complete_window": len(valid) == steps
                            and not bool(
                                data["contact_constraint_failure"][last, world]
                                or data["physical_terminated"][last, world]
                            ),
                        }
                    )
                result = {
                    "role": role,
                    "amplitude": amplitude,
                    "restore": restore,
                    "rows": rows,
                    "failure": failure,
                    "frames": len(frames),
                }
                write(path / "results.json", result)
                records.append(result)
                write(args.output / "results.json", {"batches": records, "training_updates": 0})
        write(
            args.output / "run.json",
            {
                "command": sys.argv,
                "script_sha256": sha(Path(__file__)),
                "task": run["task"],
                "environment": cfg | {"num_envs": count},
                "modes": MODES,
                "pairs": args.pairs,
                "amplitudes": args.amplitudes,
                "coordinate": args.coordinate,
                "seconds": args.seconds,
                "policy_sha256": sha(args.experiment / "anchored/policy.pt"),
                "inactive_worlds": "hold targets after first failure; excluded from metrics; no world reset within batch",
                "difference_filter": "desired=BCdesired+delta(t)-delta(t-1); frozen policy weights, modified controller mapping",
                "training_updates": 0,
                "scope": "short sensitivity test, not20s task or causal root-cause proof",
            },
        )
    print(
        json.dumps(
            {
                "batches": len(records),
                "worlds_per_batch": count,
                "failures": [r["failure"] for r in records],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["offline", "probe"])
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "tmp/new_model/new_model_synergy_anchor_20261207"
    )
    parser.add_argument(
        "--bank", type=Path, default=ROOT / "tmp/new_model/new_model_synergy_bank_20261207/bank"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--amplitudes", type=float, nargs="+", default=[0.001, 0.01])
    parser.add_argument("--coordinate", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (
        args.pairs < 1
        or args.seconds <= 0
        or args.coordinate not in range(12)
        or any(not 0 < a <= 1 for a in args.amplitudes)
    ):
        parser.error("Invalid probe settings")
    for key in ("experiment", "bank", "output"):
        setattr(args, key, getattr(args, key).resolve())
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=2026))
    {"offline": offline, "probe": probe}[args.stage](args)
