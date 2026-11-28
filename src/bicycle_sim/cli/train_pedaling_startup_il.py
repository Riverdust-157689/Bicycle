"""Fit one full-body absolute actor using only the six new startup episodes."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.control.pedaling_startup import PROTOCOL, load_startup_dataset
from bicycle_sim.rl.pedaling_il import fit_metrics, fold_input_normalization, group_loss


def train(args, arrays, cfg, audit, *, recipe=None, validation=None):
    from gymnasium.spaces import Box

    from bicycle_sim.rl.skrl_agents import Policy

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = (
        ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    x = torch.as_tensor(arrays["observations"], dtype=torch.float32, device=device)
    y = torch.as_tensor(arrays["actions"], dtype=torch.float32, device=device)
    weights = torch.as_tensor(arrays["sampling_weight"], dtype=torch.float32, device=device)
    weights = weights / weights.sum()
    mean = (x * weights[:, None]).sum(0)
    scale = ((x - mean).square() * weights[:, None]).sum(0).sqrt().clamp_min(0.05)
    nx = (x - mean) / scale
    save_every = getattr(args, "save_every", 1000)
    eval_every = getattr(args, "eval_every", 500)
    vx = vy = nvx = None
    if validation is not None:
        vx = torch.as_tensor(validation["observations"], dtype=torch.float32, device=device)
        vy = torch.as_tensor(validation["actions"], dtype=torch.float32, device=device)
        nvx = (vx - mean) / scale
    policy = Policy(
        Box(-np.inf, np.inf, (207,), np.float32),
        Box(-1, 1, (35,), np.float32),
        device,
        cfg["hidden_dims"],
        raw_gaussian=True,
    ).to(device)
    policy.log_std.requires_grad_(False)
    policy.log_std.fill_(-4)
    with torch.no_grad():
        policy.net[-1].weight.mul_(0.01)
        policy.net[-1].bias.copy_((y * weights[:, None]).sum(0))
    optimizer = torch.optim.Adam(policy.net.parameters(), lr=args.learning_rate)
    cfg = cfg | {"num_envs": 1, "ppo_raw_gaussian": True}
    metadata = {
        "algorithm": "ppo",
        "training_method": "behavior_cloning",
        "protocol": PROTOCOL,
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
        "old_demonstrations_used": False,
        "augmentation": [],
        "critic_trained": False,
        "phase_sampling": "equal_mass_1/6; uniform rows within each episode",
        "validation_kind": "none; all six episodes trained; compare by matched closed-loop evaluation",
        "checkpoint_selection": "periodic policy weights and final.pt; no best.pt without validation",
        "input_normalization": "equal-phase training statistics folded into first layer",
        "training": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    if recipe is not None:
        metadata.update(recipe)
    if validation is not None:
        metadata["validation_kind"] = (recipe or {}).get(
            "validation_kind", "explicit held-out validation arrays; training-only normalization"
        )
        metadata["checkpoint_selection"] = (
            "best.pt by minimum held-out group_loss; periodic weights and final.pt also saved"
        )
    metadata["checkpoints"] = {
        "save_every_updates": save_every,
        "validation_every_updates": eval_every if validation is not None else None,
        "validation_transitions": len(vx) if vx is not None else 0,
        "best_metric": "held-out group_loss; lower is better" if validation is not None else None,
        "payload": "policy weights only; input normalization folded; no optimizer/resume state",
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    scene = args.dataset / "scene.xml"
    if not scene.is_file():
        scene = args.dataset / "phase000" / "scene.xml"
    shutil.copyfile(scene, args.output / "scene.xml")
    np.savez_compressed(args.output / "training_labels.npz", **arrays)
    if validation is not None:
        np.savez_compressed(args.output / "validation_labels.npz", **validation)
    # Existing actor evaluation reads this archive too; these are already absolute.
    np.savez_compressed(
        args.output / "dataset_absolute.npz",
        observations=arrays["observations"],
        actions=arrays["actions"],
    )
    np.savez_compressed(
        args.output / "input_normalization.npz", mean=mean.cpu().numpy(), scale=scale.cpu().numpy()
    )
    limits = np.asarray(json.loads((args.dataset / "manifest.json").read_text())["leg_limits_rad"])
    history, exports = [], {}
    best_update, best_loss = None, None
    started = time.monotonic()

    def export(name):
        net = fold_input_normalization(policy.net, mean, scale)
        with torch.no_grad():
            error = float((net(x.cpu()) - policy.net(nx).cpu()).abs().max())
        if not np.isfinite(error) or error > 1e-3:
            raise RuntimeError(f"Folded checkpoint action mismatch: {error}")
        torch.save(
            {
                "policy": {
                    "log_std": policy.log_std.detach().cpu(),
                    **{"net." + k: v for k, v in net.state_dict().items()},
                }
            },
            args.output / name,
        )
        exports[name] = error

    for update in range(1, args.updates + 1):
        ids = torch.multinomial(weights, args.batch_size, replacement=True)
        loss = group_loss(policy.net(nx[ids]), y[ids])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite IL loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.net.parameters(), 1)
        optimizer.step()
        if update % save_every == 0:
            export(f"checkpoint_{update}.pt")
        evaluate = validation is not None and (update % eval_every == 0 or update == args.updates)
        if evaluate or update % args.log_every == 0 or update == args.updates:
            validation_loss, validation_fit = None, None
            with torch.no_grad():
                prediction = policy.net(nx)
                by_group = {
                    str(p.get("label", p.get("phase_deg"))): fit_metrics(
                        prediction[ids], y[ids], x[ids], limits
                    )
                    for i, p in enumerate(audit.get("episodes", audit.get("phases", [])))
                    for ids in [
                        torch.as_tensor(
                            arrays["episode_id"] == p.get("episode_id", i), device=device
                        )
                    ]
                }
                if evaluate:
                    vp = policy.net(nvx)
                    validation_loss = float(group_loss(vp, vy))
                    if not np.isfinite(validation_loss):
                        raise FloatingPointError("Nonfinite validation loss")
                    validation_fit = fit_metrics(vp, vy, vx, limits)
            if evaluate and (best_loss is None or validation_loss < best_loss):
                best_loss, best_update = validation_loss, update
                export("best.pt")
            batch_loss = float(loss.detach())
            group_key = (
                recipe.get("fit_history_key", "training_fit_by_phase")
                if recipe
                else "training_fit_by_phase"
            )
            row = {
                "update": update,
                "batch_loss": batch_loss,
                group_key: by_group,
                "validation_evaluated": evaluate,
                "validation_loss": validation_loss,
                "validation_fit": validation_fit,
                "best_validation_update": best_update,
                "best_validation_loss": best_loss,
            }
            history.append(row)
            (args.output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "update",
                            "batch_loss",
                            "validation_loss",
                            "best_validation_update",
                        )
                    }
                ),
                flush=True,
            )
    export("final.pt")
    result = {
        "finished": True,
        "training_transitions": len(x),
        "source_teacher": audit,
        "updates": args.updates,
        "wall_seconds": time.monotonic() - started,
        "folded_export_max_action_error": exports,
        "closed_loop_evaluated": False,
        "validation_transitions": len(vx) if vx is not None else 0,
        "best_validation_update": best_update,
        "best_validation_loss": best_loss,
        "checkpoint_save_every_updates": save_every,
        "validation_every_updates": eval_every if validation is not None else None,
        "checkpoints": list(exports),
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "finished",
                    "training_transitions",
                    "validation_transitions",
                    "best_validation_update",
                    "best_validation_loss",
                    "updates",
                    "wall_seconds",
                    "folded_export_max_action_error",
                    "checkpoints",
                    "closed_loop_evaluated",
                )
            },
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=500)
    args = p.parse_args()
    if (
        min(
            args.updates,
            args.batch_size,
            args.threads,
            args.log_every,
            args.save_every,
            args.eval_every,
        )
        < 1
        or not np.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        p.error("Training counts and learning rate must be positive and finite")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        p.error("Use a new output directory")
    arrays, cfg, audit = load_startup_dataset(args.dataset)
    # Fail before allocating a run directory if provenance cannot be saved.
    json.dumps(audit, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=True)
    train(args, arrays, cfg, audit)


if __name__ == "__main__":
    main()
