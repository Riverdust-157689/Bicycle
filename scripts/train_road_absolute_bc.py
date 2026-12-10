"""Fit bounded absolute synergy/residual joint targets to archived road MPC demonstrations."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_road_phase_bc import sha, write
from train_road_synergy_sac import residual_basis

FEATURE_IDS = list(range(27)) + list(range(39, 45))


def harmonics(raw):
    sn, cs = raw[..., 24], raw[..., 25]
    return torch.stack((torch.ones_like(sn), cs, sn, cs * cs - sn * sn, 2 * sn * cs), -1)


class AbsoluteActor(nn.Module):
    def __init__(self, metadata):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(33, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 12)
        )
        for key in (
            "input_mean",
            "input_scale",
            "phase_coefficients",
            "coordinate_basis",
            "correction_cap_rad",
        ):
            self.register_buffer(key, torch.tensor(metadata[key], dtype=torch.float32))

    def components(self, raw):
        phase = harmonics(raw) @ self.phase_coefficients
        action = self.net((raw[..., FEATURE_IDS] - self.input_mean) / self.input_scale).tanh()
        delta = (action * self.correction_cap_rad) @ self.coordinate_basis.T
        return {"phase": phase, "action": action, "desired": phase + delta}

    def forward(self, raw):
        return self.components(raw)["desired"]


def load_absolute(path, device="cpu"):
    metadata = json.loads((path / "preprocessing.json").read_text())
    if (
        metadata["format"] != "absolute_phase_synergy_residual_bc_v1"
        or metadata["feature_ids_in_raw45"] != FEATURE_IDS
    ):
        raise ValueError("Absolute-target metadata contract differs")
    actor = AbsoluteActor(metadata).to(device)
    actor.load_state_dict(torch.load(path / "model.pt", map_location=device, weights_only=True))
    for key in (
        "input_mean",
        "input_scale",
        "phase_coefficients",
        "coordinate_basis",
        "correction_cap_rad",
    ):
        if not torch.equal(
            getattr(actor, key).cpu(), torch.tensor(metadata[key], dtype=torch.float32)
        ):
            raise ValueError(f"Buffer differs from metadata: {key}")
    return actor.eval(), metadata


def fit(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    info = json.loads(args.basis.read_text())
    path = Path(info["dataset"])
    data = np.load(path)
    if sha(path) != info["dataset_sha256"]:
        raise ValueError("Archived dataset changed")
    dm = json.loads(path.with_suffix(".json").read_text())
    indices = np.load(args.basis.parent / "identification_indices.npz")
    train = ~np.isin(data["source_index"], dm["validation_sources"])
    fitting = indices["fitting"]
    weights = indices["weights"]
    raw = torch.tensor(data["inputs"][:, :45], dtype=torch.float32)
    targets = torch.tensor(data["target_after"], dtype=torch.float32)
    h = harmonics(raw).numpy().astype(float)
    coefficients = np.linalg.lstsq(
        h[fitting] * np.sqrt(weights[fitting, None]),
        data["target_after"][fitting] * np.sqrt(weights[fitting, None]),
        rcond=None,
    )[0]
    basis = torch.tensor(info["basis"], dtype=torch.float32)
    coordinate = torch.cat((basis, residual_basis(basis)), -1).numpy()
    latent = (data["target_after"] - h @ coefficients) @ coordinate
    cap = np.maximum(abs(latent[train]).max(0) * 1.1, 0.01)
    features = raw.numpy()[:, FEATURE_IDS]
    mean = features[train].mean(0)
    scale = np.maximum(features[train].std(0), 0.01)
    metadata = {
        "format": "absolute_phase_synergy_residual_bc_v1",
        "seed": args.seed,
        "input_mean": mean.tolist(),
        "input_scale": scale.tolist(),
        "phase_coefficients": coefficients.tolist(),
        "coordinate_basis": coordinate.tolist(),
        "correction_cap_rad": cap.tolist(),
        "feature_ids_in_raw45": FEATURE_IDS,
        "feature_order": [info["feature_order"][i] for i in FEATURE_IDS],
        "joint_names": info["joint_names"],
        "physics_fingerprint": info["physics_fingerprint"],
        "dataset": str(path),
        "dataset_sha256": sha(path),
        "validation_sources": dm["validation_sources"],
        "basis_file": str(args.basis),
        "basis_sha256": sha(args.basis),
        "action_definition": "absolute phase target + bounded2 synergy/10 orthogonal posture corrections; no previous-target integration",
        "phase_definition": "absolute current crank hinge sin/cos, before action; no clock or artificial phase oscillator",
        "command": sys.argv,
        "script_sha256": sha(Path(__file__)),
    }
    write(args.output / "preprocessing.json", metadata)
    actor = AbsoluteActor(metadata)
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    ids = torch.tensor(np.flatnonzero(train))
    valid = torch.tensor(np.flatnonzero(~train))

    def errors(mask):
        with torch.no_grad():
            c = actor.components(raw[mask])
            return {
                "rows": len(mask),
                "absolute_target_mae_mrad": float(abs(c["desired"] - targets[mask]).mean() * 1000),
                "phase_only_mae_mrad": float(abs(c["phase"] - targets[mask]).mean() * 1000),
            }

    before = {"training": errors(ids), "validation": errors(valid)}
    start = time.monotonic()
    history = []
    for step in range(args.updates):
        selected = ids[torch.randint(len(ids), (256,))]
        predicted = actor(raw[selected])
        loss = (predicted - targets[selected]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1)
        optimizer.step()
        if (step + 1) % 500 == 0:
            row = {"updates": step + 1, "training": errors(ids), "validation": errors(valid)}
            history.append(row)
            print(json.dumps(row), flush=True)
    torch.save(actor.state_dict(), args.output / "model.pt")
    torch.save(
        {
            "model": actor.state_dict(),
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "updates": args.updates,
        },
        args.output / "training_state.pt",
    )
    np.savez_compressed(
        args.output / "split.npz",
        train=train,
        phase_fitting=fitting,
        source_index=data["source_index"],
    )
    write(
        args.output / "results.json",
        {
            "before": before,
            "after": {"training": errors(ids), "validation": errors(valid)},
            "updates": args.updates,
            "wall_seconds": time.monotonic() - start,
            "history": history,
            "scope": "supervised target errors; closed-loop tests reported separately; sources related",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--basis", type=Path, default=ROOT / "tmp/new_model/current/rate_variant/synergy.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=2026)
    fit(parser.parse_args())
