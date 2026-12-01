"""Distill frozen 227D leg SAC into a 190D observation-limited actor; split by whole episodes."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.rl.leg_student import LegStudent, load_student, save_student, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=242)
    p.add_argument("--batch-size", type=int, default=1024)
    args = p.parse_args()
    if args.output.exists() or args.steps < 1:
        p.error("Use a new output and positive steps")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    run = json.loads((args.dataset / "run.json").read_text())
    assert json.loads((args.dataset / "results.json").read_text())["completed_without_exception"]
    assert set(run["train_episode_ids"]).isdisjoint(run["validation_episode_ids"])
    source = args.dataset / "demonstrations.npz"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with np.load(source) as f:
        active = f["active"].copy()
        arrays = {
            k: f[k].copy()
            for k in ("student_observation", "action", "base_targets", "leg_targets", "time_s")
        }
    splits = {}
    for name, ids in (
        ("train", run["train_episode_ids"]),
        ("validation", run["validation_episode_ids"]),
    ):
        mask = active[:, ids]
        time_grid = np.broadcast_to(arrays["time_s"][:, None], mask.shape)
        splits[name] = {
            k: torch.tensor(arrays[k][:, ids][mask], dtype=torch.float32)
            for k in ("student_observation", "action", "base_targets", "leg_targets")
        }
        splits[name]["startup"] = torch.tensor(time_grid[mask] < 2.0)
        assert len(splits[name]["action"]) > 0
    mean = splits["train"]["student_observation"].mean(0)
    scale = splits["train"]["student_observation"].std(0, correction=0).clamp_min(0.05)
    model = LegStudent(mean, scale)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-6)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)
    cfg = run["leg_task"]
    limits = torch.tensor(run["leg_limits_rad"])

    def metrics(split):
        x = split["student_observation"]
        y = split["action"]
        with torch.no_grad():
            pred = model.actions(x)
            diff = (pred - y).abs()
            targets = (split["base_targets"] + cfg["residual_scale_rad"] * pred[:, :12]).clamp(
                limits[:, 0], limits[:, 1]
            )
            target_error = (targets - split["leg_targets"]).abs()
            cadence = lambda a: (
                cfg["nominal_cadence_rad_s"] + cfg["cadence_action_scale_rad_s"] * a[:, 12]
            ).clamp(cfg["minimum_cadence_rad_s"], cfg["maximum_cadence_rad_s"])
            sq = (pred - y).square().mean(-1)
            startup = split["startup"]
            balanced = (
                (sq[startup].mean() + sq[~startup].mean()) * 0.5
                if startup.any() and (~startup).any()
                else sq.mean()
            )
            return {
                "action_mae": diff.mean().item(),
                "leg_action_mae": diff[:, :12].mean().item(),
                "cadence_action_mae": diff[:, 12].mean().item(),
                "target_mae_rad": target_error.mean().item(),
                "target_max_error_rad": target_error.max().item(),
                "cadence_mae_rad_s": (cadence(pred) - cadence(y)).abs().mean().item(),
                "balanced_mse": balanced.item(),
                "samples": len(x),
            }

    before = {name: metrics(s) for name, s in splits.items()}
    args.output.mkdir(parents=True)
    metadata = {
        "feature_order": run["feature_order"],
        "teacher_kept_indices": run["teacher_kept_indices"],
        "joint_names": run["joint_names"],
        "action_order": run["joint_names"] + ["cadence_correction"],
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": digest,
        "seed": args.seed,
        "normalization_fit_episode_ids": run["train_episode_ids"],
        "validation_episode_ids": run["validation_episode_ids"],
        "sensor_scope": run["sensor_scope"],
        "output_semantics": "12 normalized residuals scaled by .05 rad plus normalized cadence correction; frozen base BC is still required",
    }
    write_json(
        args.output / "run.json",
        {
            "command": __import__("sys").argv,
            "steps": args.steps,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "startup_sampling": "half before 2s, half remaining samples where available",
            "selection": "minimum validation startup/steady balanced MSE; validation episodes never in optimizer or normalizer",
            "metadata": metadata,
        },
    )
    train = splits["train"]
    startup_ids = train["startup"].nonzero().flatten()
    steady_ids = (~train["startup"]).nonzero().flatten()
    best = float("inf")
    best_state = None
    selected = 0
    start = time.monotonic()
    with (args.output / "training.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            if len(startup_ids) and len(steady_ids):
                half = args.batch_size // 2
                idx = torch.cat(
                    (
                        startup_ids[torch.randint(len(startup_ids), (half,))],
                        steady_ids[torch.randint(len(steady_ids), (args.batch_size - half,))],
                    )
                )
            else:
                idx = torch.randint(len(train["action"]), (args.batch_size,))
            pred = model.actions(train["student_observation"][idx])
            loss = (pred - train["action"][idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            if step % 250 == 0 or step == args.steps:
                val = metrics(splits["validation"])
                row = {"updates": step, "batch_mse": loss.item(), "validation": val}
                log.write(json.dumps(row) + "\n")
                log.flush()
                if val["balanced_mse"] < best:
                    best = val["balanced_mse"]
                    selected = step
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if step % 1000 == 0 or step == args.steps:
                    print(json.dumps(row), flush=True)
    save_student(args.output / "last.pt", model, dict(metadata, updates=args.steps, selected=False))
    model.load_state_dict(best_state)
    after = {name: metrics(s) for name, s in splits.items()}
    save_student(args.output / "model.pt", model, dict(metadata, updates=selected, selected=True))
    write_json(
        args.output / "preprocessing.json",
        {
            "input_dim": 190,
            "feature_order": run["feature_order"],
            "input_mean": mean.tolist(),
            "input_scale": scale.tolist(),
            "joint_names": run["joint_names"],
            "normalization_fit_episode_ids": run["train_episode_ids"],
        },
    )
    baseline = {}
    constant = train["action"].mean(0)
    for name, split in splits.items():
        error = (constant - split["action"]).abs()
        baseline[name] = {
            "action_mae": error.mean().item(),
            "leg_action_mae": error[:, :12].mean().item(),
        }
    reloaded, _ = load_student(args.output / "model.pt")
    with torch.no_grad():
        torch.testing.assert_close(
            reloaded.actions(splits["validation"]["student_observation"]),
            model.actions(splits["validation"]["student_observation"]),
            atol=0,
            rtol=0,
        )
    result = {
        "before": before,
        "after": after,
        "constant_mean_action_baseline": baseline,
        "selected_update": selected,
        "total_updates": args.steps,
        "elapsed_seconds": time.monotonic() - start,
        "seed": args.seed,
        "dataset_unchanged": hashlib.sha256(source.read_bytes()).hexdigest() == digest,
        "normalizer_uses_training_episodes_only": True,
        "model_file_reload_identical": True,
        "scope": "imitation on demonstration states; independent closed-loop rollout required before performance claims",
    }
    write_json(args.output / "metrics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
