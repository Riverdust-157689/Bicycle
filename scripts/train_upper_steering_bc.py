"""Train a neural balance initializer from recorded feedback states and labeled perturbations."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.rl.steering_policy import OddBalanceNet, balance_teacher


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/rl/upper_steering_residual_sac.json")
    )
    p.add_argument("--output", type=Path, default=Path("tmp/upper_steering_bc_trial"))
    p.add_argument("--steps", type=int, default=6000)
    args = p.parse_args()
    if args.output.exists() or args.steps < 1:
        p.error("Use a new directory and positive training steps")
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    args.output.mkdir(parents=True)
    datasets = [Path("output/phase2/riding_models_20261123/feedback_screen"), Path("output/phase2/riding_models_20261123/feedback_30s")]
    samples = []
    hashes = {}
    for folder in datasets:
        run = json.loads((folder / "run.json").read_text())
        assert json.loads((folder / "summary.json").read_text())["completed"]
        group = next(
            i
            for i, g in enumerate(run["variants"])
            if g["kp"] == 30 and g["kd"] == 2 and g["sign"] == -1 and "measured" in g["name"]
        )
        ids = slice(group * run["pairs"], (group + 1) * run["pairs"])
        with np.load(folder / "states.npz") as states:
            active = states["active"][:, ids]
            samples.append(
                np.stack(
                    (
                        states["command_roll"][:, ids][active],
                        states["command_roll_rate"][:, ids][active],
                    ),
                    -1,
                )
            )
        hashes[str(folder / "states.npz")] = hashlib.sha256(
            (folder / "states.npz").read_bytes()
        ).hexdigest()
    actual = torch.tensor(np.concatenate(samples), dtype=torch.float32)
    # These are synthetic labels from the analytic teacher, not measured recovery demonstrations.
    synthetic = torch.tensor(
        rng.uniform([-0.08, -0.6], [0.08, 0.6], size=(20000, 2)), dtype=torch.float32
    )
    physical = torch.cat((actual, synthetic), 0)
    normalizer = torch.tensor([0.1, 1.0])
    x = physical / normalizer
    y = balance_teacher(physical[:, 0], physical[:, 1])[:, None]
    model = OddBalanceNet(cfg["bc_hidden_dims"])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)
    actual_y = balance_teacher(actual[:, 0], actual[:, 1])[:, None]

    def metrics():
        with torch.no_grad():
            err = (model(actual / normalizer).tanh() - actual_y).abs()
            return {
                "actual_recorded_state_mae_normalized": err.mean().item(),
                "actual_recorded_state_max_error_normalized": err.max().item(),
            }

    before = metrics()
    started = time.monotonic()
    with (args.output / "training.jsonl").open("w") as log:
        for step in range(args.steps):
            # Give recorded operating states equal mass to the wider synthetic domain.
            ia = torch.randint(len(actual), (768,))
            ib = torch.randint(len(synthetic), (256,)) + len(actual)
            ids = torch.cat((ia, ib))
            loss = (model(x[ids]).tanh() - y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            scheduler.step()
            if (step + 1) % 1000 == 0:
                row = {"steps": step + 1, "loss": loss.item(), **metrics()}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
    after = metrics()
    test = torch.tensor(
        rng.uniform([-0.02, -0.1], [0.02, 0.1], size=(10000, 2)), dtype=torch.float32
    )
    with torch.no_grad():
        test_err = (
            model(test / normalizer).tanh()[:, 0] - balance_teacher(test[:, 0], test[:, 1])
        ).abs()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hidden_dims": cfg["bc_hidden_dims"],
            "input_scales": [0.1, 1.0],
            "input_order": ["roll_rad", "roll_rate_rad_s"],
            "output": "normalized scalar arm command; multiply by .8 then fixed 17-joint vector",
            "teacher": {"kp": 30, "kd": 2, "limit": 0.8},
            "architecture": "odd_symmetrized_ELU_MLP",
        },
        args.output / "model.pt",
    )
    np.savez_compressed(
        args.output / "teacher_states.npz", actual=actual.numpy(), synthetic=synthetic.numpy()
    )
    result = {
        "seed": cfg["seed"],
        "steps": args.steps,
        "recorded_states": len(actual),
        "synthetic_states": len(synthetic),
        "before": before,
        "after": after,
        "new_synthetic_state_mae_normalized": test_err.mean().item(),
        "new_synthetic_state_max_error_normalized": test_err.max().item(),
        "scope": "imitation errors against analytic teacher; independent physical rollout required",
        "source_sha256": hashes,
        "source_data_unchanged": all(
            hashlib.sha256(Path(f).read_bytes()).hexdigest() == h for f, h in hashes.items()
        ),
        "elapsed_s": time.monotonic() - started,
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "preprocessing.json").write_text(
        json.dumps(
            {
                "input_order": ["roll_rad", "roll_rate_rad_s"],
                "input_scales": [0.1, 1.0],
                "output_command_limit": 0.8,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
