"""Clone the executed 20-second MPC demo using absolute full-body actions."""

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.rl.pedaling_corrections import (
    concatenate_labels,
    load_correction_branches,
    mixed_batch_indices,
    split_branches,
)
from bicycle_sim.rl.pedaling_il import (
    fit_metrics,
    fold_input_normalization,
    group_loss,
    load_demonstrations,
    normalization_statistics,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-run", type=Path, default=Path("output/phase2/d_pedaling_cem_v3r1_20s_seed42")
    )
    parser.add_argument(
        "--validation-run", type=Path, help="Separate teacher episode; never used for gradients"
    )
    parser.add_argument(
        "--correction-run",
        type=Path,
        action="append",
        default=[],
        help="Repeatable accepted GPU correction collection",
    )
    parser.add_argument("--correction-fraction", type=float, default=0.5)
    parser.add_argument(
        "--normalization-correction-fraction",
        type=float,
        help="Input-statistics mixture; defaults to correction-fraction. Fix for sampling ablations.",
    )
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="auto",
        help="Offline IL can run on CPU; auto chooses available hardware",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(args.updates, args.batch_size, args.threads, args.log_every) < 1
        or args.learning_rate <= 0
    ):
        parser.error("Training counts and learning rate must be positive")
    if not 0 < args.correction_fraction < 1 or (args.correction_run and args.batch_size < 2):
        parser.error("Correction fraction must be in (0,1), mixed batches need at least two rows")
    if args.normalization_correction_fraction is not None and (
        not args.correction_run or not 0 < args.normalization_correction_fraction < 1
    ):
        parser.error("Normalization fraction needs correction data and must lie in (0,1)")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = (
        ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    arrays, cfg, _, audit = load_demonstrations(args.source_run)
    limits = np.asarray(audit["leg_limits_rad"], dtype=np.float32)
    if args.validation_run:
        if args.validation_run.resolve() == args.source_run.resolve():
            parser.error("Validation must be a separate episode/run")
        validation, other_cfg, _, validation_audit = load_demonstrations(args.validation_run)
        if cfg != other_cfg:
            parser.error("Validation physical/control configuration differs from training")
        train_rows = np.arange(len(arrays["actions"]))
        validation_kind = "separate_teacher_run; same fixed reset; limited generalization evidence"
    else:
        cut = int(len(arrays["actions"]) * 0.8)
        if cut < 1 or cut == len(arrays["actions"]):
            parser.error("Need at least two examples for a temporal holdout")
        train_rows = np.arange(cut)
        validation = {key: value[cut:] for key, value in arrays.items()}
        validation_audit = {
            "source_run": str(args.source_run),
            "held_out_rows": [cut, len(arrays["actions"])],
        }
        validation_kind = "last_20_percent_temporal_block; not independent episodes"
    corrections, correction_provenance, correction_validation = [], [], None
    base_training = {k: arrays[k][train_rows] for k in ("observations", "actions")}
    base_count = len(base_training["actions"])
    training = base_training
    if args.correction_run:
        branches, correction_provenance = load_correction_branches(args.correction_run, cfg)
        corrections, held_out = split_branches(branches)
        for index, entry in enumerate(correction_provenance):
            entry["role"] = "training" if index < len(corrections) else "validation"
        extra = concatenate_labels(corrections)
        training = {k: np.concatenate([base_training[k], extra[k]]) for k in base_training}
        if held_out:
            correction_validation = concatenate_labels(held_out)
    correction_count = len(training["actions"]) - base_count
    # Fold normalization into the first linear layer at export. Runtime uses
    # the unchanged 207-feature observation and the existing PPO Policy.
    from gymnasium.spaces import Box

    from bicycle_sim.rl.skrl_agents import Policy

    policy = Policy(
        Box(-np.inf, np.inf, (207,), np.float32),
        Box(-1, 1, (35,), np.float32),
        device,
        cfg["hidden_dims"],
        raw_gaussian=True,
    ).to(device)
    policy.log_std.requires_grad_(False)
    policy.log_std.fill_(-4.0)
    x = torch.as_tensor(training["observations"], dtype=torch.float32, device=device)
    y = torch.as_tensor(training["actions"], dtype=torch.float32, device=device)
    vx = torch.as_tensor(validation["observations"], dtype=torch.float32, device=device)
    vy = torch.as_tensor(validation["actions"], dtype=torch.float32, device=device)
    normalization_fraction = None
    if correction_count:
        normalization_fraction = (
            args.correction_fraction
            if args.normalization_correction_fraction is None
            else args.normalization_correction_fraction
        )
    mean, scale = normalization_statistics(
        x, base_count=base_count, correction_fraction=normalization_fraction
    )
    cx = cy = ncx = None
    if correction_validation is not None:
        cx = torch.as_tensor(
            correction_validation["observations"], dtype=torch.float32, device=device
        )
        cy = torch.as_tensor(correction_validation["actions"], dtype=torch.float32, device=device)
        ncx = (cx - mean) / scale
    nx, nvx = (x - mean) / scale, (vx - mean) / scale
    with torch.no_grad():
        policy.net[-1].weight.mul_(0.01)
        policy.net[-1].bias.copy_(y.mean(0))
    optimizer = torch.optim.Adam(policy.net.parameters(), lr=args.learning_rate)
    cfg.update(num_envs=1, ppo_raw_gaussian=True)
    metadata = {
        "algorithm": "ppo",
        "training_method": "behavior_cloning",
        "learning": True,
        "backend": f"offline_{device}",
        "environment": cfg,
        "whole_body_control": True,
        "hand_control_enabled": True,
        "leg_control_mode": "direct_position",
        "observe_pedal_joints": True,
        "num_actions": 35,
        "num_observations": 207,
        "seed": args.seed,
        "controller": "ppo_mean_policy",
        "source_teacher": audit,
        "correction_sources": correction_provenance,
        "correction_training_branches": len(corrections),
        "correction_holdout": "last complete branch; nearby anchors share source trajectory and are not independent episodes"
        if correction_validation is not None
        else "none; original teacher validation only",
        "training_source_counts": {"original": base_count, "correction": correction_count},
        "correction_sampling_fraction": args.correction_fraction if correction_count else 0,
        "validation": validation_audit,
        "validation_kind": validation_kind,
        "input_normalization": "train-only statistics folded into first layer on export",
        "normalization_correction_fraction": normalization_fraction,
        "all_action_groups_trained": True,
        "critic_trained": False,
        "training": {k: v for k, v in vars(args).items() if k != "correction_run"}
        | {
            "correction_run": [str(p) for p in args.correction_run],
            "source_run": str(args.source_run),
            "validation_run": str(args.validation_run) if args.validation_run else None,
            "output": str(args.output),
        },
        "checkpoint_contract": "skrl policy-only checkpoint; deterministic mean; no optimizer/value pretraining",
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    shutil.copyfile(args.source_run / "scene.xml", args.output / "scene.xml")
    np.savez_compressed(args.output / "dataset_absolute.npz", **arrays)
    np.savez_compressed(args.output / "training_labels.npz", **training)
    np.savez_compressed(
        args.output / "input_normalization.npz",
        mean=mean.detach().cpu().numpy(),
        scale=scale.detach().cpu().numpy(),
    )
    if correction_validation is not None:
        np.savez_compressed(
            args.output / "correction_validation_labels.npz", **correction_validation
        )
    history, best_loss, best_state, best_update = [], float("inf"), None, 0
    started = time.monotonic()

    def evaluate(update):
        nonlocal best_loss, best_state, best_update
        with torch.no_grad():
            predicted, vpredicted = policy.net(nx), policy.net(nvx)
            base_loss = float(group_loss(vpredicted, vy))
            correction_loss = float(group_loss(policy.net(ncx), cy)) if ncx is not None else None
            loss = (base_loss + correction_loss) / 2 if correction_loss is not None else base_loss
            row = {
                "update": update,
                "training_loss": float(group_loss(predicted, y)),
                "validation_loss": loss,
                "original_validation_loss": base_loss,
                "correction_validation_loss": correction_loss,
                "training": fit_metrics(predicted, y, x, limits),
                "validation": fit_metrics(vpredicted, vy, vx, limits),
                "correction_validation": fit_metrics(policy.net(ncx), cy, cx, limits)
                if ncx is not None
                else None,
            }
        history.append(row)
        if loss < best_loss:
            best_loss, best_state, best_update = (
                loss,
                copy.deepcopy(policy.net.state_dict()),
                update,
            )
        print(
            json.dumps(
                {
                    "update": update,
                    "train_leg_rmse_rad": row["training"]["leg_target_rmse_rad"],
                    "validation_leg_rmse_rad": row["validation"]["leg_target_rmse_rad"],
                    "validation_loss": loss,
                    "original_validation_loss": base_loss,
                    "correction_validation_loss": correction_loss,
                    "correction_validation_leg_rmse_rad": row["correction_validation"][
                        "leg_target_rmse_rad"
                    ]
                    if ncx is not None
                    else None,
                }
            ),
            flush=True,
        )

    evaluate(0)
    for update in range(1, args.updates + 1):
        ids = mixed_batch_indices(
            base_count, correction_count, args.batch_size, device, args.correction_fraction
        )
        loss = group_loss(policy.net(nx[ids]), y[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.net.parameters(), 1)
        optimizer.step()
        if update % args.log_every == 0 or update == args.updates:
            evaluate(update)
    last_state = copy.deepcopy(policy.net.state_dict())
    export_errors = {}
    for filename, state in (("final.pt", last_state), ("best.pt", best_state)):
        policy.net.load_state_dict(state)
        exported = fold_input_normalization(policy.net, mean, scale)
        with torch.no_grad():
            expected = policy.net(nx).cpu()
            actual = exported(x.cpu())
            export_errors[filename] = float((expected - actual).abs().max())
        payload = {
            "policy": {
                "log_std": policy.log_std.detach().cpu(),
                **{"net." + k: v for k, v in exported.state_dict().items()},
            }
        }
        torch.save(payload, args.output / filename)
    summary = {
        "finished": True,
        "training_transitions": len(x),
        "training_source_counts": {"original": base_count, "correction": correction_count},
        "correction_validation_transitions": len(cx) if cx is not None else 0,
        "best_selection": "mean(original_validation_loss, correction_validation_loss)"
        if cx is not None
        else "original_validation_loss",
        "validation_transitions": len(vx),
        "validation_kind": validation_kind,
        "best_validation_update": best_update,
        "best_validation_loss": best_loss,
        "wall_seconds": time.monotonic() - started,
        "source_conversion": audit,
        "folded_export_max_action_error": export_errors,
        "closed_loop_evaluated": False,
        "free_riding_success": False,
        "last": history[-1],
        "best": min(history, key=lambda row: row["validation_loss"]),
    }
    (args.output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {"finished": True, "best_update": best_update, "wall_seconds": summary["wall_seconds"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
