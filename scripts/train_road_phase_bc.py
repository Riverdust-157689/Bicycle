"""Fit phase-conditioned action chunks and evaluate on pinned supported-road physics."""

import argparse
import contextlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_leg_bc import LEG_NAMES, accepted_source, features, sha, write


def context(t, cadence=3.7, ramp=3.0):
    """Internal command clock; no future measured states or reference actions."""
    t = np.asarray(t, dtype=np.float32)
    phase = cadence * np.where(t < ramp, t * t / (2 * ramp), t - ramp / 2)
    return np.stack((np.sin(phase), np.cos(phase), np.minimum(t / ramp, 1), t / 20), -1)


def make_network(inputs, horizon):
    return nn.Sequential(
        nn.Linear(inputs, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, horizon * 12),
    )


def feature_names(phase_context):
    names = (
        [n + "/actual_rad" for n in LEG_NAMES]
        + [n + "/velocity_rad_s" for n in LEG_NAMES]
        + ["sin(absolute_crank_rad)", "cos(absolute_crank_rad)", "crank_speed_rad_s"]
        + [n + "/previous_target_rad" for n in LEG_NAMES]
    )
    return names + (
        ["sin(command_phase)", "cos(command_phase)", "startup_fraction", "elapsed_s/20"]
        if phase_context
        else []
    )


def restore_initial(directory, net, *, fingerprint, phase_context, horizon, environment):
    """Keep the parent actor's feature meaning and all four normalizers unchanged."""
    meta = json.loads((directory / "preprocessing.json").read_text())
    if (
        meta["physics_fingerprint"] != fingerprint
        or meta["environment"] != environment
        or meta["phase_context"] != phase_context
        or meta["horizon"] != horizon
        or meta["joint_names"] != LEG_NAMES
        or meta["feature_order"] != feature_names(phase_context)
        or meta["target_representation"]
        != "each future executed target minus current previous target"
        or meta["crank_convention"]
        != "absolute crank_spin hinge angle; no initial-angle subtraction"
    ):
        raise ValueError("Initial actor physical model, feature order or target semantics differ")
    net.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return meta


def update_parameters(net, scope):
    for name, value in net.named_parameters():
        value.requires_grad_(scope == "all" or name.startswith("4."))
    return [value for value in net.parameters() if value.requires_grad]


def actor_input(env, meta):
    angle = env.q[:, env.crank_q]
    values = [
        env.q[:, env.maps["leg_q"]],
        env.v[:, env.maps["leg_v"]],
        angle.sin()[:, None],
        angle.cos()[:, None],
        env.v[:, env.spins[0], None],
        env.leg_target,
    ]
    if meta["phase_context"]:
        clock = context(
            env.length.cpu().numpy().reshape(-1) * env.dt,
            meta["command_cadence_rad_s"],
            meta["command_ramp_s"],
        )
        values.append(torch.tensor(clock, device=env.q.device))
    return torch.cat(values, -1)


class PhaseActor:
    def __init__(self, directory, device):
        from bicycle_sim.rl.rider_model import build_rider_model

        self.metadata = json.loads((directory / "preprocessing.json").read_text())
        self.environment = self.metadata["environment"]
        model, _, _, maps = build_rider_model(self.environment)
        self.metadata.update(
            physical_model_fingerprint=self.metadata["physics_fingerprint"],
            leg_limits_rad=model.actuator_ctrlrange[maps["leg_act"]].tolist(),
        )
        self.net = (
            make_network(self.metadata["architecture"][0], self.metadata["horizon"])
            .to(device)
            .eval()
        )
        self.net.load_state_dict(
            torch.load(directory / "model.pt", map_location=device, weights_only=True)
        )
        self.norm = [
            torch.tensor(self.metadata[k], device=device)
            for k in ("input_mean", "input_scale", "output_mean_rad", "output_scale_rad")
        ]

    def features(self, env):
        return actor_input(env, self.metadata)

    def chunks(self, env):
        mean, scale, ym, ys = self.norm
        offsets = self.net((self.features(env) - mean) / scale).reshape(
            self.metadata["horizon"], 12
        )
        return offsets * ys + ym + env.leg_target

    def target(self, env):
        if self.metadata["horizon"] != 1:
            raise ValueError(
                "Fresh correction collection currently supports the single-step actor only"
            )
        return self.chunks(env)


def datasets(output, corrections):
    from road_leg_corrections import correction_arrays

    source = accepted_source(output)
    cfg = json.loads((source / "run.json").read_text())["environment"]
    with np.load(source / "demonstrations.npz") as f:
        original = {k: f[k] for k in f.files}
    if not original["qualified_demonstration"].all():
        raise ValueError("Unqualified original demonstration")
    runs = [(original, 0, {"path": str(source), "sha256": sha(source / "demonstrations.npz")})]
    hashes = set()
    for folder in corrections:
        manifest = json.loads((folder / "manifest.json").read_text())
        steps = {
            str((folder / b["path"]).resolve()): b["source_step"] for b in manifest["branches"]
        }
        for raw, provenance in correction_arrays(folder, cfg):
            if provenance["sha256"] in hashes:
                raise ValueError("Duplicate correction labels")
            hashes.add(provenance["sha256"])
            runs.append((raw, steps[str(Path(provenance["path"]).resolve())], provenance))
    return cfg, runs


def make_windows(runs, maps, model, horizon, phase_context):
    cq = int(model.joint("crank_spin").qposadr[0])
    cv = int(model.joint("crank_spin").dofadr[0])
    xs, ys, provenance, times = [], [], [], []
    for raw, start_step, source in runs:
        n = len(raw["actions"])
        if n < horizon or not np.array_equal(raw["step"], np.arange(n)):
            raise ValueError("Expected contiguous local steps in each independent branch")
        if np.abs(raw["actions"][:, np.r_[0:20, 32:35]]).max() > 1e-8:
            raise ValueError("Non-leg reference actions moved")
        before, after = raw["leg_target_before"], raw["leg_target_after"]
        x = features(
            raw["qpos_before"], raw["qvel_before"], maps["leg_q"], maps["leg_v"], cq, cv, before
        )
        t = (np.arange(n) + start_step) * 0.02
        if phase_context:
            x = np.concatenate((x, context(t)), -1)
        count = n - horizon + 1
        labels = np.stack([after[i : i + horizon] - before[i] for i in range(count)])
        xs.append(x[:count])
        ys.append(labels)
        times.append(t[:count])
        provenance.append(dict(source, global_start_step=start_step, windows=count, rows=n))
    x, y, t = (
        np.concatenate(xs).astype(np.float32),
        np.concatenate(ys).astype(np.float32),
        np.concatenate(times),
    )
    if not all(np.isfinite(a).all() for a in (x, y, t)):
        raise ValueError("Non-finite state or target in training windows")
    return x, y, t, provenance


def train(args, output, destination):
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    cfg, runs = datasets(output, args.corrections)
    model, _, _, maps = build_rider_model(cfg)
    names = [model.joint(int(model.dof_jntid[i])).name for i in maps["leg_v"]]
    if names != LEG_NAMES:
        raise ValueError("Leg joint order mismatch")
    x, y, times, provenance = make_windows(runs, maps, model, args.horizon, not args.no_phase)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    # Floors prevent tiny reference variances from amplifying ordinary state deviations.
    floor = np.r_[np.full(12, 0.05), np.full(12, 0.5), [0.2, 0.2, 0.5], np.full(12, 0.05)]
    noise = np.r_[np.full(12, 0.002), np.full(12, 0.02), [0.001, 0.001, 0.01], np.full(12, 0.002)]
    if not args.no_phase:
        floor = np.r_[floor, [0.2, 0.2, 0.1, 0.1]]
        noise = np.r_[noise, np.zeros(4)]
    mean, scale = x.mean(0), np.maximum(x.std(0), floor).astype(np.float32)
    ym, ys = y.mean(0), np.maximum(y.std(0), 0.01)
    net = make_network(x.shape[1], args.horizon)
    retained_count = 0
    parent_meta = None
    if args.initial_model:
        parent_meta = restore_initial(
            args.initial_model,
            net,
            fingerprint=model_fingerprint(model),
            phase_context=not args.no_phase,
            horizon=args.horizon,
            environment=cfg,
        )
        mean, scale, ym, ys = [
            np.asarray(parent_meta[k], dtype=np.float32)
            for k in ("input_mean", "input_scale", "output_mean_rad", "output_scale_rad")
        ]
        noise = np.asarray(parent_meta["input_noise_std"])
        parent_report = json.loads((args.initial_model / "results.json").read_text())
        previous_sources = parent_report["provenance"]
        for a, b in zip(previous_sources, provenance, strict=False):
            if any(a[k] != b[k] for k in ("sha256", "global_start_step", "windows")):
                raise ValueError(
                    "Parent reference data are not an unchanged prefix of this dataset"
                )
        if len(previous_sources) > len(provenance):
            raise ValueError("Parent reference data missing from fine-tuning dataset")
        retained_count = sum(a["windows"] for a in previous_sources)
        if retained_count != parent_report["training_windows"]:
            raise ValueError("Parent reference window count differs")
    destination.mkdir(parents=True, exist_ok=False)
    nx = torch.tensor((x - mean) / scale)
    ny = torch.tensor((y - ym) / ys)
    sigma = torch.tensor((noise / scale).astype(np.float32))
    trainable = update_parameters(net, args.update_scope)
    optimizer = torch.optim.Adam(trainable, lr=args.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.updates, eta_min=min(args.learning_rate, 1e-5)
    )
    with torch.no_grad():
        initial_prediction = net(nx).reshape(-1, args.horizon, 12).clone() if parent_meta else None
    original_count = provenance[0]["windows"]
    weights = torch.tensor(np.where(times < 1, 4.0, 1.0), dtype=torch.float32)

    @torch.no_grad()
    def error():
        predicted = net(nx).reshape(-1, args.horizon, 12).numpy() * ys + ym
        e = np.rad2deg(np.abs(predicted - y))
        result = {
            "all_chunk_mae_deg": float(e.mean()),
            "first_action_mae_deg": float(e[:, 0].mean()),
            "original_mae_deg": float(e[:original_count].mean()),
            "correction_mae_deg": float(e[original_count:].mean())
            if len(e) > original_count
            else None,
        }
        if retained_count:
            drift = np.abs(predicted - (initial_prediction.numpy() * ys + ym))
            result.update(
                retained_reference_mae_deg=float(e[:retained_count].mean()),
                new_reference_mae_deg=float(e[retained_count:].mean())
                if len(e) > retained_count
                else None,
                retained_max_target_drift_rad=float(drift[:retained_count].max()),
                all_reference_max_target_drift_rad=float(drift.max()),
            )
        return result

    before = error()
    history = []
    tick = time.monotonic()
    for update in range(1, args.updates + 1):
        if len(x) > original_count:
            ids = torch.cat(
                (
                    torch.randint(original_count, (192,)),
                    torch.randint(original_count, len(x), (64,)),
                )
            )
        else:
            ids = torch.randint(len(x), (256,))
        batch = nx[ids] + torch.randn((len(ids), len(mean))) * sigma
        predicted = net(batch).reshape(-1, args.horizon, 12)
        loss = ((predicted - ny[ids]).square().mean((1, 2)) * weights[ids]).mean()
        if args.anchor_weight:
            anchor_ids = torch.randint(retained_count, (256,))
            unchanged = net(nx[anchor_ids]).reshape(-1, args.horizon, 12)
            loss = (
                loss
                + args.anchor_weight * (unchanged - initial_prediction[anchor_ids]).square().mean()
            )
        optimizer.zero_grad()
        loss.backward()
        if parent_meta:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        schedule.step()
        if update % (250 if parent_meta else 2500) == 0 or update == args.updates:
            row = {
                "update": update,
                "training_error": error(),
                "wall_seconds": time.monotonic() - tick,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
    feature_order = feature_names(not args.no_phase)
    meta = {
        "architecture": [len(mean), 128, 128, args.horizon * 12],
        "horizon": args.horizon,
        "phase_context": not args.no_phase,
        "command_cadence_rad_s": 3.7,
        "command_ramp_s": 3.0,
        "feature_order": feature_order,
        "joint_names": LEG_NAMES,
        "input_mean": mean.tolist(),
        "input_scale": scale.tolist(),
        "input_noise_std": noise.tolist(),
        "output_mean_rad": ym.tolist(),
        "output_scale_rad": ys.tolist(),
        "target_representation": "each future executed target minus current previous target",
        "physics_fingerprint": model_fingerprint(model),
        "environment": cfg,
        "seed": args.seed,
        "crank_convention": "absolute crank_spin hinge angle; no initial-angle subtraction",
    }
    torch.save(net.state_dict(), destination / "model.pt")
    torch.save(
        {
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": schedule.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "updates": args.updates,
        },
        destination / "training_state.pt",
    )
    write(destination / "preprocessing.json", meta)
    write(destination / "history.json", history)
    report = {
        "method": "phase_conditioned_action_chunk_behavior_cloning",
        "before": before,
        "after": error(),
        "updates": args.updates,
        "initial_model": str(args.initial_model) if args.initial_model else None,
        "initial_model_sha256": sha(args.initial_model / "model.pt")
        if args.initial_model
        else None,
        "initial_preprocessing_sha256": sha(args.initial_model / "preprocessing.json")
        if args.initial_model
        else None,
        "normalizers_frozen_from_initial_model": bool(parent_meta),
        "optimizer_initialization": "new Adam; parent optimizer not resumed",
        "learning_rate": args.learning_rate,
        "update_scope": args.update_scope,
        "anchor_weight": args.anchor_weight,
        "anchor_reference_windows": retained_count,
        "trainable_parameters": sum(v.numel() for v in trainable),
        "training_wall_seconds": time.monotonic() - tick,
        "training_windows": len(x),
        "provenance": provenance,
        "model_sha256": sha(destination / "model.pt"),
        "error_scope": "training data only; overlapping windows, no independent validation",
        "augmentation_scope": "small state noise with unchanged labels; not MPC recovery labels",
        "normalization_floor": floor.tolist(),
        "command": sys.argv,
    }
    write(destination / "results.json", report)


def evaluate(args, output, directory):
    import mujoco
    from bicycle_sim.cli.collect_supported_road_mpc import collect_attempt
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_dataset import build_start
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    meta = json.loads((directory / "preprocessing.json").read_text())
    cfg = meta["environment"] | {"num_envs": 1, "seed": args.seed}
    built = build_rider_model(cfg)
    if model_fingerprint(built[0]) != meta["physics_fingerprint"]:
        raise ValueError("Evaluation physics changed")
    horizon = meta["horizon"]
    if args.execute_steps > horizon:
        raise ValueError("Cannot execute more steps than the trained action chunk")
    actor = PhaseActor(directory, args.device)
    settings = PedalingMpcSettings(
        **json.loads((output / "planner_h32_e12_legs_only.json").read_text())
    )
    settings = replace(settings, execute_steps=args.execute_steps)
    target = directory / args.evaluation_name
    target.mkdir(exist_ok=False)

    class Controller:
        def __init__(self, env):
            self.execution = env
            self.settings = settings
            self.execution_contacts = PedalingContactMonitor(1, args.device, settings)
            self.last_clone_check = {
                "applicable": False,
                "reason": "learned policy, no MPC cloning",
            }

        def reset_feedback(self):
            pass

        def check_clone_consistency(self):
            return self.last_clone_check

        def extra_execution_fields(self):
            return {}

        def plan(self, **kwargs):
            env = self.execution
            desired = actor.chunks(env)
            # Preserve the same per-step target slew limit used by MPC and single-step BC.
            previous = env.leg_target[0].clone()
            targets = []
            limit = cfg["direct_leg_target_rate_rad_s"] * env.dt
            for item in desired[: args.execute_steps]:
                previous = (previous + (item - previous).clamp(-limit, limit)).clamp(
                    env.leg_limits[:, 0], env.leg_limits[:, 1]
                )
                targets.append(previous)
            actions = torch.zeros((len(targets), 35), device=args.device)
            actions[:, LEG] = normalized_joint_targets(torch.stack(targets), env.leg_limits)
            return actions, {
                "controller": "phase_chunk_bc",
                "teacher_labels_used": False,
                "horizon_steps": horizon,
                "executed_steps": args.execute_steps,
            }

        def execute(self, action):
            self.execution_contacts.begin_step()
            return self.execution.step(action, substep_callback=self.execution_contacts.sample_gpu)

    results = []
    with (
        (target / "console.log").open("x") as console,
        contextlib.redirect_stdout(console),
        shared_cuda_stream(args.device),
        torch.no_grad(),
    ):
        torch.set_num_threads(1)
        env = RiderGpuEnv(cfg, device=args.device)
        env._planning_pedal_halfsize = torch.tensor(
            env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=args.device
        )
        scene = target / "scene.mjb"
        mujoco.mj_saveModel(env.m, str(scene))
        for repeat in range(args.repeats):
            q, ctrl, initialization = build_start(built, 0)
            result = collect_attempt(
                target / f"repeat{repeat:02d}",
                env,
                Controller(env),
                q,
                ctrl,
                {
                    "environment": cfg,
                    "phase_deg": 0.0,
                    "seed": args.seed,
                    "initialization": initialization,
                    "model_sha256": sha(directory / "model.pt"),
                    "teacher_labels_used_in_control": False,
                    "controller": "phase_chunk_bc",
                },
                deadline=time.monotonic() + 600,
                requested_steps=round(args.seconds / env.dt),
                scene_path=scene,
            )
            results.append(result)
            write(
                target / "results.json",
                {
                    "episodes": results,
                    "support_enabled": True,
                    "frame_fixed": False,
                    "free_riding_success": False,
                    "execute_steps": args.execute_steps,
                    "repeat_scope": "same training reset; not independent generalization tests",
                },
            )
    print(
        json.dumps(
            {
                "evaluation": str(target),
                "episodes": [
                    {
                        k: row[k]
                        for k in (
                            "duration_s",
                            "net_crank_turns",
                            "qualified_demonstration",
                            "error",
                        )
                    }
                    for row in results
                ],
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "evaluate", "correct"])
    p.add_argument("--data-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output-root", type=Path, default=ROOT / "tmp/new_model_phase_bc_20261202")
    p.add_argument("--name", required=True)
    p.add_argument("--horizon", type=int, choices=[1, 4, 12], default=12)
    p.add_argument("--execute-steps", type=int, choices=[1, 4, 12], default=12)
    p.add_argument("--no-phase", action="store_true")
    p.add_argument("--updates", type=int, default=10000)
    p.add_argument("--initial-model", type=Path)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--update-scope", choices=["all", "output"], default="all")
    p.add_argument("--anchor-weight", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--corrections", nargs="*", type=Path, default=[])
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--evaluation-name", default="evaluation")
    p.add_argument("--correction-name", default="phase_correction_round01")
    p.add_argument("--anchor-times", nargs="+", type=float)
    args = p.parse_args()
    if (
        not np.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not np.isfinite(args.anchor_weight)
        or args.anchor_weight < 0
    ):
        p.error("Use a finite positive learning rate and nonnegative anchor weight")
    if (args.anchor_weight or args.update_scope != "all") and not args.initial_model:
        p.error("Anchoring and output-only updates require --initial-model")
    if args.anchor_times and (
        len(args.anchor_times) > 3
        or any(
            not np.isfinite(t) or not 0 < t < 20 or abs(t / 0.1 - round(t / 0.1)) > 1e-6
            for t in args.anchor_times
        )
    ):
        p.error("Choose at most three anchor times on the 0.1 second capture grid")
    if (
        args.updates < 1
        or not 0 < args.seconds <= 20
        or not 1 <= args.repeats <= 5
        or any(
            Path(n).name != n or n in (".", "..")
            for n in [args.name, args.evaluation_name, args.correction_name]
        )
    ):
        p.error("Use positive updates, duration (0,20], repeats 1..5 and single directory names")
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    args.corrections = [f.resolve() for f in args.corrections]
    args.initial_model = args.initial_model.resolve() if args.initial_model else None
    prepare(SimpleNamespace(source_root=args.source_root, output_root=args.data_root, seed=2026))
    directory = args.output_root / args.name
    if args.stage == "train":
        train(args, args.data_root, directory)
    elif args.stage == "correct":
        from road_leg_corrections import collect

        collect(
            args.data_root,
            fit_name=directory,
            name=args.output_root / args.correction_name,
            device=args.device,
            seed=args.seed,
            actor_adapter=PhaseActor(directory, args.device),
            proposal_ramp=3.0,
            max_branches=3,
            budget_seconds=900,
            branch_budget_seconds=240,
            anchor_steps=[round(t / 0.02) for t in args.anchor_times]
            if args.anchor_times
            else None,
        )
    else:
        evaluate(args, args.data_root, directory)


if __name__ == "__main__":
    main()
