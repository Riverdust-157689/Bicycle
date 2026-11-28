"""Train full-body Diffusion Policy from existing contiguous qualified experts."""

import argparse
import copy
import json
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.rl.diffusion_sampling import WindowSampler, deduplicate_windows
from bicycle_sim.rl.pedaling_diffusion import (
    FAMILY,
    DiffusionSettings,
    PedalingDiffusion,
    build_windows,
    load_diffusion,
    preflight_cuda_diffusion,
    sequence_group_loss,
)
from bicycle_sim.rl.pedaling_il import fit_metrics
from bicycle_sim.rl.pedaling_mixed import load_mixed_dataset, split_mixed_validation


def validation_indices(windows, maximum):
    """Fixed coverage includes each held-out segment start, then uniform anchors."""
    first = np.flatnonzero(
        np.r_[True, (np.diff(windows["episode_id"]) != 0) | (np.diff(windows["source_step"]) != 1)]
    )
    maximum = min(maximum, len(windows["anchor_indices"]))
    if maximum < len(first):
        raise ValueError("Validation sample budget must cover all validation segment starts")
    remaining = np.setdiff1d(np.arange(len(windows["anchor_indices"])), first)
    extra = maximum - len(first)
    return np.sort(
        np.r_[
            first,
            remaining[np.linspace(0, len(remaining) - 1, extra).round().astype(int)]
            if extra
            else np.empty(0, dtype=int),
        ]
    )


def train(args, training, validation, cfg, audit, split, settings):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    windows = build_windows(training, settings)
    vw = build_windows(validation, settings)
    deduplication = {"enabled": False}
    if getattr(args, "deduplicate_windows", False):
        windows, deduplication = deduplicate_windows(windows, training)
        deduplication["enabled"] = True
    dt = json.loads((args.dataset / "manifest.json").read_text()).get("dt", 0.02)
    sampler = WindowSampler(
        windows,
        dt=dt,
        device=device,
        seed=args.seed + 20001,
        mode=getattr(args, "window_sampling", "uniform"),
        acceleration_seconds=getattr(args, "acceleration_seconds", 6.0),
        fraction=getattr(args, "correction_fraction", 0.2)
        if getattr(args, "window_sampling", "uniform")
        in ("correction-balanced", "correction-floor")
        else getattr(args, "acceleration_fraction", 0.5),
    )
    if sampler.mode == "correction-floor":
        sampler.audit["expected_batch_correction_fraction"] = (
            math.ceil(args.batch_size * sampler.fraction) / args.batch_size
            if sampler.resample_floor
            else sampler.audit["natural_correction_fraction"]
        )
    # Build and validate windows before writing any output.
    selected = validation_indices(vw, args.validation_samples)
    tx, ty = (
        torch.as_tensor(training[k], device=device, dtype=torch.float32)
        for k in ("observations", "actions")
    )
    vx, vy = (
        torch.as_tensor(validation[k], device=device, dtype=torch.float32)
        for k in ("observations", "actions")
    )
    oi, ai = (
        torch.as_tensor(windows[k], device=device)
        for k in ("observation_indices", "action_indices")
    )
    voi, vai = (
        torch.as_tensor(vw[k], device=device) for k in ("observation_indices", "action_indices")
    )
    selected_tensor = torch.as_tensor(selected, device=device)
    initialization = {"kind": "fresh", "normalization": "fitted on first-round training data"}
    initial_checkpoint = getattr(args, "initialize_from", None)
    if initial_checkpoint is not None:
        policy = load_diffusion(initial_checkpoint, device)
        if policy.settings != settings:
            raise ValueError("Warm start must preserve the complete diffusion configuration")
        # Never recompute normalizers when carrying the actor across rounds.
        import hashlib

        initialization = {
            "kind": "best_actor_warm_start",
            "checkpoint": str(initial_checkpoint.resolve()),
            "sha256": hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest(),
            "normalization": "inherited unchanged; optimizer freshly initialized",
        }
        with torch.no_grad():
            normalization_error = (
                (((ty - policy.action_mean) / policy.action_scale).abs() > 1 + 1e-5).float().mean()
            )
        if float(normalization_error) > 0:
            raise ValueError(
                "Correction labels exceed inherited sampling range; use the fixed-physical-range v2 baseline"
            )
        probe = tx[oi[:2]]
        fixed_noise = torch.zeros((len(probe), settings.prediction_horizon, 35), device=device)
        reference = load_diffusion(initial_checkpoint, device)
        with torch.no_grad():
            loaded_output = policy.sample(probe, initial_noise=fixed_noise)
            reference_output = reference.sample(probe, initial_noise=fixed_noise)
            output_error = float((loaded_output - reference_output).abs().max())
        if not torch.allclose(loaded_output, reference_output, atol=1e-6, rtol=1e-6):
            raise RuntimeError("Loaded actor output does not match parent checkpoint")
        initialization["zero_update_output_max_error"] = output_error
        del reference
        policy.train()
    else:
        policy = PedalingDiffusion(settings).to(device)
        policy.fit_normalization(tx, ty)
        if getattr(args, "action_normalization", "dataset") == "physical":
            policy.action_mean.zero_()
            policy.action_scale.fill_(1)
            initialization["normalization"] = (
                "observation fitted once; action identity on physical [-1,1]"
            )

    cuda_preflight = preflight_cuda_diffusion(policy, tx[oi[:1]], ty[ai[:1]])
    if device.type == "cuda":
        print(json.dumps({"stage": "cuda_preflight", **cuda_preflight}), flush=True)
    ema = copy.deepcopy(policy).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=1e-6)

    def learning_rate_factor(update):
        if update < args.warmup_updates:
            return (update + 1) / args.warmup_updates
        progress = (update - args.warmup_updates) / max(1, args.updates - args.warmup_updates)
        return 0.1 + 0.9 * (1 + math.cos(math.pi * min(1, progress))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    val_rng = torch.Generator(device=device).manual_seed(args.seed + 10001)
    vt = torch.randint(settings.diffusion_steps, (len(voi),), generator=val_rng, device=device)
    vn = torch.randn((len(voi), settings.prediction_horizon, 35), generator=val_rng, device=device)
    sample_noise = torch.randn(
        (len(selected), settings.prediction_horizon, 35), generator=val_rng, device=device
    )
    cold_ids = {e["episode_id"] for e in audit["episodes"] if e["kind"] == "six_phase_startup"}
    cold = np.flatnonzero(
        np.isin(windows["episode_id"], list(cold_ids)) & (windows["source_step"] == 0)
    )
    cold_tensor = torch.as_tensor(cold, device=device)
    cold_noise = torch.randn(
        (len(cold), settings.prediction_horizon, 35), generator=val_rng, device=device
    )
    limits = np.asarray(json.loads((args.dataset / "manifest.json").read_text())["leg_limits_rad"])
    source_counts = {
        str(e["episode_id"]): int(np.sum(windows["episode_id"] == e["episode_id"]))
        for e in audit["episodes"]
    }
    split = {
        **split,
        "training_windows": len(oi),
        "validation_windows": len(voi),
        "training_windows_by_episode": source_counts,
        "validation_selection_windows": len(selected),
        "validation_selected_indices": selected.tolist(),
        "normalization": initialization["normalization"],
        "window_alignment": "obs[t-To+1:t+1], actions[t:t+Tp]; full future only",
        "window_sampling": sampler.audit,
        "window_deduplication": deduplication,
        "past_boundary": "repeat first observation within segment",
        "future_padding": False,
    }
    metadata = {
        "algorithm": "diffusion_policy_bc",
        "training_method": "behavior_cloning",
        "policy_family": FAMILY,
        "diffusion": asdict(settings),
        "environment": cfg | {"num_envs": 1},
        "cuda_preflight": cuda_preflight,
        "initialization": initialization,
        "whole_body_control": True,
        "hand_control_enabled": True,
        "leg_control_mode": "direct_position",
        "num_actions": 35,
        "num_observations": 207,
        "critic_trained": False,
        "controller": "diffusion_ddim_receding_horizon",
        "augmentation": [],
        "dataset_split": split,
        "source_teacher": audit,
        **(
            {
                "task_variant": audit["task_variant"],
                "task_initialization": audit["task_initialization"],
            }
            if "task_initialization" in audit
            else {}
        ),
        "selection_metric": "fixed-seed DDIM execution-prefix group MSE; "
        + split.get("kind", "held-out windows"),
        "best_is_not_closed_loop_success": True,
        "ema_decay_max": args.ema_decay,
        "seed": args.seed,
        "training": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "sources": [
            "https://diffusion-policy.cs.columbia.edu/",
            "https://github.com/irom-princeton/dppo",
        ],
        "dppo_implemented": False,
    }
    json.dumps(metadata, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "dataset_split.json").write_text(json.dumps(split, indent=2) + "\n")
    shutil.copyfile(args.dataset / "scene.xml", args.output / "scene.xml")
    for name, data in (
        ("training_labels", training),
        ("validation_labels", validation),
        ("training_windows", windows),
        ("validation_windows", vw),
    ):
        np.savez_compressed(args.output / (name + ".npz"), **data)
    np.savez_compressed(
        args.output / "dataset_absolute.npz",
        observations=training["observations"],
        actions=training["actions"],
    )
    history, exports = [], []
    best_loss, best_update = None, None
    started = time.monotonic()

    def export(name, update):
        torch.save(
            {
                "policy_family": FAMILY,
                "settings": asdict(settings),
                "policy": {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()},
                "update": update,
                "ema": True,
                "normalization_in_policy": True,
            },
            args.output / name,
        )
        if name not in exports:
            exports.append(name)

    @torch.inference_mode()
    def validate():
        noise_loss = 0.0
        for start in range(0, len(voi), args.batch_size):
            sl = slice(start, start + args.batch_size)
            noise_loss += float(ema.noise_loss(vx[voi[sl]], vy[vai[sl]], vt[sl], vn[sl])) * len(
                voi[sl]
            )
        samples = ema.sample(vx[voi[selected_tensor]], initial_noise=sample_noise)
        prefix = settings.execution_horizon
        target = vy[vai[selected_tensor, :prefix]]
        action_loss = float(sequence_group_loss(samples[:, :prefix], target))
        metrics = fit_metrics(
            samples[:, :prefix].reshape(-1, 35),
            target.reshape(-1, 35),
            vx[vai[selected_tensor, :prefix]].reshape(-1, 207),
            limits,
        )
        cold_fit = {}
        if len(cold):
            predicted = ema.sample(tx[oi[cold_tensor]], initial_noise=cold_noise)
            for i, index in enumerate(cold):
                label = next(
                    e["label"]
                    for e in audit["episodes"]
                    if e["episode_id"] == windows["episode_id"][index]
                )
                cold_fit[label] = fit_metrics(
                    predicted[i, :1], ty[ai[index, :1]], tx[oi[index, -1:]], limits
                )
        segment_loss = {}
        selected_times = vw["source_step"][selected] * dt
        if sampler.mode in ("correction-balanced", "correction-floor"):
            masks = (
                ("original", vw["episode_id"][selected] == 0),
                ("correction", vw["episode_id"][selected] != 0),
                (
                    "initial_original",
                    (vw["episode_id"][selected] == 0) & (vw["source_step"][selected] == 0),
                ),
            )
        else:
            masks = (
                ("acceleration", selected_times < getattr(args, "acceleration_seconds", 6.0)),
                ("later", selected_times >= getattr(args, "acceleration_seconds", 6.0)),
                ("initial", vw["source_step"][selected] == 0),
            )
        for name, mask in masks:
            if mask.any():
                ids = torch.as_tensor(np.flatnonzero(mask), device=device)
                segment_loss[name] = float(sequence_group_loss(samples[ids, :prefix], target[ids]))
        return {
            "execution_prefix_fit_by_segment": segment_loss,
            "validation_noise_loss": noise_loss / len(voi),
            "validation_execution_group_loss": action_loss,
            "validation_execution_fit": metrics,
            "training_cold_start_first_action_fit": cold_fit,
        }

    print(
        json.dumps(
            {
                "stage": "training",
                "device": str(device),
                "parameters": sum(p.numel() for p in policy.parameters()),
                "training_windows": len(oi),
                "validation_windows": len(voi),
                "settings": asdict(settings),
            }
        ),
        flush=True,
    )
    for update in range(1, args.updates + 1):
        ids = sampler.sample(args.batch_size)
        t = torch.randint(settings.diffusion_steps, (args.batch_size,), device=device)
        noise = torch.randn((args.batch_size, settings.prediction_horizon, 35), device=device)
        loss = policy.noise_loss(tx[oi[ids]], ty[ai[ids]], t, noise)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite diffusion training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError("Nonfinite diffusion gradient norm")
        optimizer.step()
        scheduler.step()
        decay = min(args.ema_decay, (1 + update) / (10 + update))
        with torch.no_grad():
            for averaged, current in zip(ema.parameters(), policy.parameters(), strict=True):
                averaged.lerp_(current, 1 - decay)
        if update % args.save_every == 0:
            export(f"checkpoint_{update}.pt", update)
        evaluate = update % args.eval_every == 0 or update == args.updates
        if evaluate or update % args.log_every == 0:
            row = {
                "update": update,
                "training_noise_loss": float(loss.detach()),
                "learning_rate": scheduler.get_last_lr()[0],
                "validation_evaluated": evaluate,
            }
            if evaluate:
                row.update(validate())
                score = row["validation_execution_group_loss"]
                if not all(
                    np.isfinite(row[k])
                    for k in ("validation_execution_group_loss", "validation_noise_loss")
                ):
                    raise FloatingPointError("Nonfinite diffusion validation loss")
                if best_loss is None or score < best_loss:
                    best_loss, best_update = score, update
                    export("best.pt", update)
            row.update(
                best_validation_update=best_update,
                best_validation_loss=best_loss,
                wall_seconds=time.monotonic() - started,
            )
            row["estimated_remaining_seconds"] = (
                row["wall_seconds"] / update * (args.updates - update)
            )
            history.append(row)
            (args.output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
            print(json.dumps({k: v for k, v in row.items() if not isinstance(v, dict)}), flush=True)
    export("final.pt", args.updates)
    result = {
        "finished": True,
        "policy_family": FAMILY,
        "training_transitions": len(tx),
        "validation_transitions": len(vx),
        "training_windows": len(oi),
        "validation_windows": len(voi),
        "updates": args.updates,
        "wall_seconds": time.monotonic() - started,
        "best_validation_update": best_update,
        "best_validation_loss": best_loss,
        "checkpoints": exports,
        "closed_loop_evaluated": False,
        "dppo_implemented": False,
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initialize-from", type=Path)
    p.add_argument("--deduplicate-windows", action="store_true")
    p.add_argument("--action-normalization", choices=("dataset", "physical"), default="dataset")
    p.add_argument("--validation-mode", choices=("held-out", "training-fit"), default="held-out")
    p.add_argument(
        "--window-sampling",
        choices=("uniform", "acceleration-balanced", "correction-balanced", "correction-floor"),
        default="uniform",
    )
    p.add_argument("--correction-fraction", type=float, default=0.2)
    p.add_argument("--acceleration-seconds", type=float, default=6.0)
    p.add_argument("--acceleration-fraction", type=float, default=0.5)
    p.add_argument("--dataset", type=Path, default=Path("output/phase2/d_pedaling_all_experts_v1"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--updates", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--warmup-updates", type=int, default=500)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--validation-samples", type=int, default=64)
    for name in (
        "observation_horizon",
        "prediction_horizon",
        "execution_horizon",
        "diffusion_steps",
        "inference_steps",
        "channels",
        "embedding_dim",
    ):
        p.add_argument(
            "--" + name.replace("_", "-"), type=int, default=getattr(DiffusionSettings(), name)
        )
    args = p.parse_args()
    if (
        min(
            args.updates,
            args.batch_size,
            args.threads,
            args.save_every,
            args.eval_every,
            args.log_every,
            args.validation_samples,
            args.warmup_updates,
        )
        < 1
        or not np.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not 0 < args.ema_decay < 1
    ):
        p.error("Counts/lr must be positive and finite; EMA decay in (0,1)")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("GPU training requires visible CUDA; no CPU fallback")
    if args.device != "cpu" and not args.device.startswith("cuda"):
        p.error("Specify cuda device, or cpu for a diagnostic")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        p.error("Use a new or empty output directory")
    try:
        settings = DiffusionSettings(
            **{k: getattr(args, k) for k in asdict(DiffusionSettings()) if hasattr(args, k)}
        )
        arrays, cfg, audit = load_mixed_dataset(args.dataset)
        if args.validation_mode == "training-fit":
            training, validation = arrays, arrays
            split = {
                "kind": "training-fit diagnostic; no held-out validation",
                "training_transitions": len(arrays["actions"]),
                "validation_transitions": len(arrays["actions"]),
                "not_independent_generalization_test": True,
                "validation_overlaps_training": True,
            }
        else:
            training, validation, audit, split = split_mixed_validation(arrays, audit)
        train(args, training, validation, cfg, audit, split, settings)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.train_pedaling_diffusion")
    main()
