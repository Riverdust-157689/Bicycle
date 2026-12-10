"""Fit bounded recovery corrections over frozen BC with source validation and early stopping."""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_phase_bc import PhaseActor, sha, write
from train_road_residual_sac import ActorPrefix, evaluate


def validation_split(sources, held_sources):
    held = np.isin(sources, held_sources)
    missing = set(held_sources) - set(sources.tolist())
    if missing or not held.any() or held.all():
        raise ValueError(f"Need all predeclared validation sources and a nonempty split: {missing}")
    return ~held, held


def balanced_indices(source, train_mask, generator):
    """Normal cycling 25%, older corrections 25%, new SAC-state recovery 50%."""
    groups = (
        train_mask & (source == 0),
        train_mask & (source > 0) & (source < 10),
        train_mask & (source >= 10),
    )
    result = []
    for mask, count in zip(groups, (64, 64, 128), strict=True):
        ids = torch.tensor(np.flatnonzero(mask))
        if not len(ids):
            raise ValueError("Balanced training requires all three source groups")
        result.append(ids[torch.randint(len(ids), (count,), generator=generator)])
    return torch.cat(result)


@torch.no_grad()
def metrics(net, x, target, sources, mask, scale):
    error = (net(x).tanh() - target) * scale
    groups = {
        str(i): float(error[torch.tensor(mask & (sources == i))].abs().mean())
        for i in np.unique(sources[mask])
    }
    return {
        "rows": int(mask.sum()),
        "target_mae_rad": float(error[torch.tensor(mask)].abs().mean()),
        "source_mean_mae_rad": float(np.mean(list(groups.values()))),
        "per_source_mae_rad": groups,
    }


def fit(args):
    args.output.mkdir(parents=True, exist_ok=False)
    meta = json.loads(args.dataset.with_suffix(".json").read_text())
    if sha(args.dataset) != meta["archive_sha256"] or meta["training_horizon_s"] != 20:
        raise ValueError("Expected hash-verified full-length supervised dataset")
    bc = PhaseActor(args.base_dir, "cpu")
    if (
        sha(args.base_dir / "model.pt") != meta["base_model_sha256"]
        or sha(args.base_dir / "preprocessing.json") != meta["base_preprocessing_sha256"]
    ):
        raise ValueError("Frozen base differs from admitted recovery labels")
    with np.load(args.dataset, allow_pickle=False) as archive:
        x = torch.tensor(archive["states"], dtype=torch.float32)
        target = torch.tensor(archive["actions"], dtype=torch.float32)
        sources = archive["source_index"]
    train, held = validation_split(sources, args.validation_sources)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    net = ActorPrefix()
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(args.scope == "all" or name.startswith("net.4."))
    optimizer = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=args.learning_rate
    )
    scale = meta["residual_scale_rad"]
    log_std = math.log(0.00067 / scale)

    def export(path):
        torch.save(
            {
                "log_std": torch.full((12,), log_std),
                **{"net." + k: v for k, v in net.state_dict().items()},
            },
            path,
        )

    export(args.output / "initial_policy.pt")
    initial_train = metrics(net, x, target, sources, train, scale)
    initial_val = metrics(net, x, target, sources, held, scale)
    best_score, best_step, best = (
        initial_val["source_mean_mae_rad"],
        0,
        copy.deepcopy(net.state_dict()),
    )
    history = [{"update": 0, "training": initial_train, "validation": initial_val}]
    start = time.monotonic()
    with (args.output / "training.jsonl").open("x") as stream:
        for step in range(1, args.updates + 1):
            ids = balanced_indices(sources, train, generator)
            prediction = net(x[ids]).tanh()
            supervised = (prediction - target[ids]).square().mean()
            loss = supervised + args.regularization * prediction.square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite recovery imitation loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            optimizer.step()
            if step % 100 == 0 or step == args.updates:
                row = {
                    "update": step,
                    "training": metrics(net, x, target, sources, train, scale),
                    "validation": metrics(net, x, target, sources, held, scale),
                    "sampled_loss": float(loss.detach()),
                }
                history.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                score = row["validation"]["source_mean_mae_rad"]
                if score < best_score:
                    best_score, best_step, best = score, step, copy.deepcopy(net.state_dict())
    export(args.output / "last_policy.pt")
    torch.save(
        {
            "network": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "sampler_rng": generator.get_state(),
            "updates": args.updates,
        },
        args.output / "last_training_state.pt",
    )
    net.load_state_dict(best)
    export(args.output / "policy.pt")
    task = {
        "seed": args.seed,
        "base_dir": str(args.base_dir),
        "residual_scale_rad": scale,
        "base_model_sha256": meta["base_model_sha256"],
        "base_preprocessing_sha256": meta["base_preprocessing_sha256"],
        "training_kind": "supervised_recovery_bc",
        "controller_name": "BC_plus_recovery_BC",
    }
    write(
        args.output / "run.json",
        {
            "task": task,
            "environment": bc.environment,
            "command": sys.argv,
            "dataset": str(args.dataset),
            "dataset_sha256": sha(args.dataset),
            "validation_sources": args.validation_sources,
            "training_scope": args.scope,
            "regularization": args.regularization,
            "initial_physical_exploration_scale_rad": scale * math.exp(log_std),
            "supervised_only": True,
            "critic_updates": 0,
            "script_sha256": sha(Path(__file__)),
        },
    )
    write(
        args.output / "preprocessing.json",
        {
            key: bc.metadata[key]
            for key in (
                "feature_order",
                "joint_names",
                "input_mean",
                "input_scale",
                "crank_convention",
                "physics_fingerprint",
            )
        }
        | {
            "base_dir": str(args.base_dir),
            "residual_scale_rad": scale,
            "actor_contract": "original frozen-BC 39D features, normalized and clipped to [-10,10]",
            "training_kind": "supervised_recovery_bc",
            "scope": "supported road only",
        },
    )
    result = {
        "updates": args.updates,
        "selected_update": best_step,
        "initial_training": initial_train,
        "initial_validation": initial_val,
        "selected_training": metrics(net, x, target, sources, train, scale),
        "selected_validation": metrics(net, x, target, sources, held, scale),
        "history": history,
        "wall_seconds": time.monotonic() - start,
        "validation_gate_improved": best_step > 0,
        "scope": "source-group validation; related trajectories; not independent closed-loop acceptance",
    }
    write(args.output / "results.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)


def takeover(args):
    """Compare policies and recorded reference targets from one held full-state boundary."""
    import mujoco_warp as mjwarp
    import train_road_residual_sac as rl
    import warp as wp
    from bicycle_sim.control.pedaling_mpc import GpuPlanningClone
    from bicycle_sim.control.pedaling_snapshot import restore_boundary

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    args.output.mkdir(exist_ok=False, parents=True)
    with np.load(args.snapshot_correction / "start_state.npz", allow_pickle=False) as f:
        snapshot = {k: f[k] for k in f.files}
    reference = np.load(args.snapshot_correction / "transitions.npz", allow_pickle=False)
    base_meta = json.loads((args.base_dir / "preprocessing.json").read_text())
    task = {
        "seed": args.seed,
        "base_dir": str(args.base_dir),
        "residual_scale_rad": 0.05,
        "failure_penalty": 70,
    }
    kinds = [
        "base_bc",
        "output_layer_recovery_bc",
        "all_layers_recovery_bc",
        "planned_target_replay",
    ]
    rows = []
    with shared_cuda_stream(args.device), torch.no_grad():
        source = rl.ResidualRoad(base_meta["environment"] | {"num_envs": 1}, task, args.device)
        restored = restore_boundary(source.inner, source.stand.monitor, snapshot, "gpu")
        target = rl.ResidualRoad(base_meta["environment"] | {"num_envs": 4}, task, args.device)
        clone = GpuPlanningClone(source.inner, target.inner)
        clone.capture()
        actual = wp.zeros_like(clone.target_state)
        nets = []
        for name in args.candidate_subdirs:
            state = torch.load(
                args.candidate_root / name / "last_policy.pt",
                map_location=args.device,
                weights_only=True,
            )
            net = ActorPrefix().to(args.device)
            net.load_state_dict(
                {k[len("net.") :]: v for k, v in state.items() if k.startswith("net.")}
            )
            nets.append(net)
        teacher = torch.tensor(reference["leg_target_after"], device=args.device)
        for repeat in range(args.repeats):
            clone.restore()
            target.stand.monitor.reset(source.stand.monitor)
            mjwarp.get_state(target.inner.sim.wp_model, target.inner.sim.wp_data, actual, clone.sig)
            integration_error = float((wp.to_torch(actual) - clone.target_tensor).abs().max())
            observation_error = float((target.observe() - source.observe()).abs().max())
            if integration_error or observation_error > 2e-5:
                raise RuntimeError("Takeover full-state clone mismatch")
            active = torch.ones(4, dtype=torch.bool, device=args.device)
            duration, turns = torch.zeros(4, device=args.device), torch.zeros(4, device=args.device)
            crank0 = target.inner.q[:, target.inner.crank_q].clone()
            saved = {
                key: []
                for key in (
                    "observation",
                    "active",
                    "leg_target_before",
                    "requested_target",
                    "leg_target_after",
                    "foot_error_m",
                    "terminated",
                    "qpos_after",
                    "qvel_after",
                )
            }
            first_error = None
            max_replay_offset = 0.0
            for step in range(len(teacher)):
                obs = target.observe()
                base = rl.base_target(target.inner, target.bc)
                correction = torch.zeros((4, 12), device=args.device)
                correction[1] = nets[0](obs[1:2]).tanh()[0]
                correction[2] = nets[1](obs[2:3]).tanh()[0]
                desired = base + 0.05 * correction
                desired[3] = teacher[step]
                if step == 0:
                    first_error = (desired - teacher[0]).abs().mean(-1).cpu().tolist()
                if active[3]:
                    max_replay_offset = max(
                        max_replay_offset, float((teacher[step] - base[3]).abs().max())
                    )
                command = torch.zeros((4, 35), device=args.device)
                command[:, LEG] = normalized_joint_targets(desired, target.inner.leg_limits)
                before = target.inner.leg_target.clone()
                _, _, terminated, truncated, _ = target.stand.step(command)
                done = (terminated | truncated).flatten()
                duration += target.dt * active
                turns = torch.where(
                    active,
                    (target.inner.q[:, target.inner.crank_q] - crank0) / (2 * math.pi),
                    turns,
                )
                foot_error = target.stand.contact_metrics()["max_foot_position_error_m"]
                for key, value in zip(
                    saved,
                    (
                        obs,
                        active,
                        before,
                        desired,
                        target.inner.leg_target,
                        foot_error,
                        done,
                        target.inner.q,
                        target.inner.v,
                    ),
                    strict=True,
                ):
                    saved[key].append(value.cpu().numpy().copy())
                active &= ~done
                if not active.any():
                    break
            np.savez_compressed(
                args.output / f"repeat{repeat}.npz", **{k: np.stack(v) for k, v in saved.items()}
            )
            row = {
                "repeat": repeat,
                "integration_state_max_error": integration_error,
                "observation_max_error": observation_error,
                "max_replay_required_offset_rad": max_replay_offset,
                "controllers": [
                    {
                        "kind": kind,
                        "duration_s": float(duration[i]),
                        "net_turns": float(turns[i]),
                        "completed_2s": bool(active[i] and len(saved["active"]) == 100),
                        "first_target_mae_vs_reference_rad": first_error[i],
                    }
                    for i, kind in enumerate(kinds)
                ],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    write(
        args.output / "results.json",
        {
            "cases": rows,
            "source_restore": restored,
            "source_correction": str(args.snapshot_correction),
            "candidate_subdirs": args.candidate_subdirs,
            "command": sys.argv,
            "script_sha256": sha(Path(__file__)),
            "reference_targets_used_by_policy_worlds": False,
            "scope": "held nominal 0.3s state, 2s recovery diagnostic; recorded target replay is not live MPC or task acceptance",
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "evaluate", "takeover"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "tmp/new_model_recovery_training_20261202/recovery_dataset.npz",
    )
    p.add_argument(
        "--base-dir", type=Path, default=ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1"
    )
    p.add_argument("--validation-sources", type=int, nargs="+", default=[3, 6, 9, 13])
    p.add_argument("--scope", choices=["outputs", "all"], default="outputs")
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--regularization", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--evaluation-name", default="evaluation")
    p.add_argument("--policy-name", default="policy.pt")
    p.add_argument(
        "--candidate-subdirs", nargs=2, default=["output_layer_early", "all_layers_early"]
    )
    p.add_argument(
        "--candidate-root", type=Path, default=ROOT / "tmp/new_model_recovery_training_20261202"
    )
    p.add_argument(
        "--snapshot-correction",
        type=Path,
        default=ROOT
        / "tmp/new_model_recovery_training_20261202/recovery_validation/corrections/correction00_step0015",
    )
    args = p.parse_args()
    for key in ("output", "dataset", "base_dir", "candidate_root", "snapshot_correction"):
        setattr(args, key, getattr(args, key).resolve())
    if (
        args.updates < 1
        or not 0 < args.learning_rate < 1
        or not 0 <= args.regularization < 100
        or not 1 <= args.repeats <= 5
        or Path(args.evaluation_name).name != args.evaluation_name
        or args.evaluation_name in (".", "..")
        or Path(args.policy_name).name != args.policy_name
        or args.policy_name in (".", "..")
        or any(Path(name).name != name or name in (".", "..") for name in args.candidate_subdirs)
    ):
        p.error("Use bounded training budgets and one evaluation directory name")
    torch.set_num_threads(1)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=2026))
    if args.stage == "fit":
        fit(args)
    elif args.stage == "evaluate":
        args.data_root = DEFAULT_OUTPUT
        evaluate(args, args.output)
    else:
        takeover(args)


if __name__ == "__main__":
    main()
