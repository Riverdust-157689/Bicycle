"""Fit demonstration control frames, optionally emphasizing startup; training-data errors only."""

import argparse
import hashlib
import json
import random
import shlex
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO / "output/phase2/fixed_frame_pedaling_cycle_3s_20261121/results.json"
LEG_NAMES = [
    f"{side}_{part}_joint"
    for side in ("left", "right")
    for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]


def file_hashes(directory):
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def load_demonstration(path):
    recording = json.loads(path.read_text())
    if recording["leg_joint_names"] != LEG_NAMES:
        raise ValueError("Archived leg joint order differs from the expected 12 joints")
    samples = recording["samples"]
    count = len(samples)
    if count < 2:
        raise ValueError("Expected at least two demonstration control frames")
    actual = np.asarray([s["leg_actual_rad"] for s in samples], dtype=np.float64)
    velocity = np.asarray([s["leg_velocity_rad_s"] for s in samples], dtype=np.float64)
    target = np.asarray([s["leg_target_rad"] for s in samples], dtype=np.float64)
    if any(a.shape != (count, 12) for a in (actual, velocity, target)):
        raise ValueError("Expected matching N by 12 leg angle, velocity and target arrays")
    crank = np.asarray([s["crank_rad"] for s in samples], dtype=np.float64)
    speed = np.asarray([s["crank_speed_rad_s"] for s in samples], dtype=np.float64)
    inputs = np.column_stack((actual, velocity, np.sin(crank), np.cos(crank), speed))
    if (
        inputs.shape != (count, 27)
        or not np.isfinite(inputs).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Invalid input or target values")
    times = np.asarray([s["time_s"] for s in samples])
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError("Expected finite, strictly increasing sample times")
    if any("control_updated" in s and not s["control_updated"] for s in samples):
        raise ValueError("Use control-boundary states, not intermediate held-action states")
    features = (
        [f"{name}/actual_rad" for name in LEG_NAMES]
        + [f"{name}/velocity_rad_s" for name in LEG_NAMES]
        + ["sin(crank_rad)", "cos(crank_rad)", "crank_speed_rad_s"]
    )
    return recording, inputs, target, features


def make_model(hidden_dim, input_dim=27):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, 12),
    )


def predict(model, inputs):
    model.eval()
    with torch.no_grad():
        return model(inputs).numpy().astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=REPO / "tmp/leg_bc_smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--startup-seconds", type=float, default=0.1)
    parser.add_argument("--startup-weight", type=float, default=1)
    parser.add_argument("--initial-weight", type=float, default=1)
    parser.add_argument(
        "--phase-command",
        action="store_true",
        help="Append desired cadence phase sin/cos to the 27 sensed inputs",
    )
    parser.add_argument(
        "--state-noise-std",
        type=float,
        default=0,
        help="Training-only Gaussian noise on the 27 normalized sensed inputs",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new directory to preserve previous results")
    if args.epochs <= 0 or args.hidden_dim <= 0 or not 0 < args.learning_rate < float("inf"):
        parser.error("Use positive finite training settings")
    if (
        not 0 <= args.startup_seconds < float("inf")
        or not 0 < args.startup_weight < float("inf")
        or not 0 < args.initial_weight < float("inf")
        or not 0 <= args.state_noise_std < float("inf")
    ):
        parser.error("Use a nonnegative finite startup window and positive finite weights")
    archive_before = file_hashes(args.data.resolve().parent)
    recording, raw_inputs, targets, features = load_demonstration(args.data)
    cadence = recording.get("conditions", {}).get("cadence_rad_s", 3.7037037037)
    if args.phase_command:
        phase_time = np.array([s["time_s"] for s in recording["samples"]])
        phase = cadence * np.where(phase_time < 1, 0.5 * phase_time**2, phase_time - 0.5)
        raw_inputs = np.column_stack((raw_inputs, np.sin(phase), np.cos(phase)))
        features += ["sin(reference_phase_rad)", "cos(reference_phase_rad)"]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    mean = raw_inputs.mean(axis=0)
    std = raw_inputs.std(axis=0, ddof=0)
    scale = np.maximum(std, 1e-6)
    inputs = torch.tensor((raw_inputs - mean) / scale, dtype=torch.float32)
    labels = torch.tensor(targets, dtype=torch.float32)
    times = np.asarray([s["time_s"] for s in recording["samples"]])
    startup = times <= times[0] + args.startup_seconds + 1e-12
    weights = np.where(startup, args.startup_weight, 1.0)
    weights[0] = args.initial_weight
    sample_weights = torch.tensor(weights, dtype=torch.float32)
    model = make_model(args.hidden_dim, input_dim=len(features))
    before = predict(model, inputs)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.01
    )
    model.train()
    for _ in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        train_inputs = inputs
        if args.state_noise_std:
            train_inputs = inputs.clone()
            train_inputs[:, :27] += torch.randn_like(train_inputs[:, :27]) * args.state_noise_std
        if args.startup_weight == 1 and args.initial_weight == 1:
            loss = nn.functional.mse_loss(model(train_inputs), labels)
        else:
            per_sample_loss = (model(train_inputs) - labels).square().mean(dim=1)
            loss = (per_sample_loss * sample_weights).sum() / sample_weights.sum()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        scheduler.step()
    after = predict(model, inputs)
    if not np.isfinite(after).all():
        raise RuntimeError("Nonfinite model predictions")

    args.output.mkdir(parents=True)
    preprocessing = {
        "leg_joint_names": LEG_NAMES,
        "input_feature_names": features,
        "input_mean": mean.tolist(),
        "input_std_population": std.tolist(),
        "input_scale": scale.tolist(),
        "normalization": "(raw_input - input_mean) / input_scale",
        "scale_floor": 1e-6,
        "phase_command": {
            "enabled": args.phase_command,
            "cadence_rad_s": cadence,
            "formula": "cadence*(0.5*t*t if t<1 else t-0.5)",
        },
        "output": "12 absolute leg position targets in radians, no output normalization",
    }
    (args.output / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2) + "\n")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hidden_dim": args.hidden_dim,
            "input_dim": len(features),
            "output_dim": 12,
            "activation": "Tanh",
            "leg_joint_names": LEG_NAMES,
        },
        args.output / "model.pt",
    )

    # Check that the saved weights and saved preprocessing reproduce inference.
    saved = json.loads((args.output / "preprocessing.json").read_text())
    checkpoint = torch.load(args.output / "model.pt", map_location="cpu", weights_only=True)
    restored = make_model(checkpoint["hidden_dim"], input_dim=checkpoint["input_dim"])
    restored.load_state_dict(checkpoint["model_state_dict"])
    restored_inputs = torch.tensor(
        (raw_inputs - np.asarray(saved["input_mean"])) / np.asarray(saved["input_scale"]),
        dtype=torch.float32,
    )
    np.testing.assert_array_equal(after, predict(restored, restored_inputs))
    if saved["leg_joint_names"] != checkpoint["leg_joint_names"]:
        raise RuntimeError("Saved joint order mismatch")
    if archive_before != file_hashes(args.data.resolve().parent):
        raise RuntimeError("Archived files changed during training")

    metrics = {
        "evaluation_scope": f"training data only; all {len(targets)} frames, no held-out set",
        "mae_definition": f"unweighted mean absolute error over {len(targets)} x 12 angles",
        "training_data_mae_before_rad": float(np.mean(np.abs(before - targets))),
        "training_data_mae_after_rad": float(np.mean(np.abs(after - targets))),
        "copy_current_angles_mae_rad": float(np.mean(np.abs(raw_inputs[:, :12] - targets))),
        "initial_frame_mae_rad": float(np.mean(np.abs(after[0] - targets[0]))),
        "initial_frame_max_error_rad": float(np.max(np.abs(after[0] - targets[0]))),
        "startup_mae_rad": float(np.mean(np.abs(after[startup] - targets[startup]))),
        "initial_frame_error_per_joint_rad": (after[0] - targets[0]).tolist(),
        "startup_frame_count": int(startup.sum()),
        "checks": {"checkpoint_reload_predictions_identical": True, "archive_unchanged": True},
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.output / "predictions.json").write_text(
        json.dumps(
            {
                "evaluation_scope": metrics["evaluation_scope"],
                "leg_joint_names": LEG_NAMES,
                "time_s": [s["time_s"] for s in recording["samples"]],
                "teacher_target_rad": targets.tolist(),
                "prediction_before_rad": before.tolist(),
                "prediction_after_rad": after.tolist(),
            },
            indent=2,
        )
        + "\n"
    )
    run = {
        "command": shlex.join([sys.executable, "-B", "-I", *sys.argv]),
        "data": str(args.data.resolve()),
        "archive_sha256": archive_before,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "device": "cpu",
        "torch_threads": 1,
        "seed": args.seed,
        "sample_count": len(targets),
        "input_dim": len(features),
        "output_dim": 12,
        "architecture": [len(features), args.hidden_dim, args.hidden_dim, 12],
        "activation": "Tanh",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "epochs": args.epochs,
        "batch_size": len(targets),
        "startup_seconds": args.startup_seconds,
        "startup_weight": args.startup_weight,
        "initial_weight": args.initial_weight,
        "sample_weights": weights.tolist(),
        "phase_command": args.phase_command,
        "reference_cadence_rad_s": cadence,
        "state_noise_std_normalized": args.state_noise_std,
        "noise_labels": "nominal actions retained; no recovery-expert claim",
        "optimizer": "Adam",
        "initial_learning_rate": args.learning_rate,
        "final_learning_rate": scheduler.get_last_lr()[0],
        "scheduler": "cosine decay to initial_learning_rate * 0.01",
        "loss": "sample-weighted MSE on absolute target angles; reported MAEs are unweighted",
        "evaluation_scope": metrics["evaluation_scope"],
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"误差范围：全部 {len(targets)} 帧训练数据，未划分验证集或测试集。")
    print(f"输入 {len(features)} 维，输出 12 维；顺序为左腿六关节、右腿六关节。")
    for label, key in [
        ("训练前 MAE", "training_data_mae_before_rad"),
        ("训练后 MAE", "training_data_mae_after_rad"),
        ("直接输出当前角度对照 MAE", "copy_current_angles_mae_rad"),
        ("第 0 帧 MAE", "initial_frame_mae_rad"),
        ("第 0 帧最大误差", "initial_frame_max_error_rad"),
        ("启动窗口 MAE", "startup_mae_rad"),
    ]:
        value = metrics[key]
        print(f"{label}: {value:.9f} rad ({np.rad2deg(value):.6f} deg)")
    print("保存权重及归一化数据的重新加载检查通过；归档文件哈希保持一致。")
    print(f"输出目录：{args.output.resolve()}")


if __name__ == "__main__":
    main()
