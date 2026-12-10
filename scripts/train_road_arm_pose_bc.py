"""Distill qualified current-pose arm IK into a static-steering-table residual BC."""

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


def rotation(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def features(q, v, previous, reference, meta):
    ids = meta["maps"]
    pq = ids["pelvis_q"]
    rb = rotation(q[..., 3:7])
    rr = rotation(q[..., pq + 3 : pq + 7])
    relp = (rb.transpose(-1, -2) @ (q[..., pq : pq + 3] - q[..., :3])[..., None]).squeeze(-1)
    relr = rb.transpose(-1, -2) @ rr
    nominal = torch.as_tensor(meta["arm_nominal_rad"], device=q.device, dtype=q.dtype)
    phi = q[..., ids["crank_q"]]
    return torch.cat(
        (
            q[..., ids["arm_q"]] - nominal,
            v[..., ids["arm_v"]] / 10,
            previous / 0.5,
            q[..., ids["steer_q"], None],
            v[..., ids["steer_v"], None] / 10,
            reference[..., None],
            relp,
            relr[..., :, :2].flatten(-2),
            q[..., ids["waist_q"]],
            v[..., ids["waist_v"]] / 10,
            phi.sin()[..., None],
            phi.cos()[..., None],
            v[..., ids["crank_v"], None] / 10,
        ),
        -1,
    )


class ArmPoseActor(nn.Module):
    def __init__(self, meta):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(63, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 14)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        for key in ["input_mean", "input_scale", "residual_cap", "table_angles", "table_actions"]:
            self.register_buffer(key, torch.tensor(meta[key], dtype=torch.float32))

    def baseline(self, reference):
        ref = reference.clamp(self.table_angles[0], self.table_angles[-1]).contiguous()
        right = torch.searchsorted(self.table_angles, ref).clamp(1, len(self.table_angles) - 1)
        left = right - 1
        alpha = (ref - self.table_angles[left]) / (
            self.table_angles[right] - self.table_angles[left]
        )
        return torch.lerp(self.table_actions[left], self.table_actions[right], alpha[..., None])

    def forward(self, raw, reference):
        return (
            self.baseline(reference)
            + self.net((raw - self.input_mean) / self.input_scale).tanh() * self.residual_cap
        ).clamp(-1, 1)


def load_arm_pose(path, device="cpu"):
    meta = json.loads((path / "preprocessing.json").read_text())
    if meta["format"] != "road_arm_pose_table_residual_bc_v1" or meta["input_dim"] != 63:
        raise ValueError("Arm pose BC format differs")
    actor = ArmPoseActor(meta).to(device)
    actor.load_state_dict(torch.load(path / "model.pt", map_location=device, weights_only=True))
    for key in ["input_mean", "input_scale", "residual_cap", "table_angles", "table_actions"]:
        if not torch.equal(getattr(actor, key).cpu(), torch.tensor(meta[key], dtype=torch.float32)):
            raise ValueError("Arm pose BC buffer mismatch")
    return actor.eval(), meta


def train(args):
    import mujoco

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    run = json.loads((args.source / "run.json").read_text())
    reports = json.loads((args.source / "results.json").read_text())["episodes"]
    d = np.load(args.source / "states.npz")
    cal = json.loads((Path(run["calibration"]) / "calibration.json").read_text())
    m = mujoco.MjModel.from_binary_path(str(args.source / "scene.mjb"))
    table = np.load(Path(run["calibration"]) / "table.npz")
    ids = {
        "arm_q": [int(m.joint(n).qposadr[0]) for n in cal["joint_names"]],
        "arm_v": [int(m.joint(n).dofadr[0]) for n in cal["joint_names"]],
        "pelvis_q": int(m.joint("floating_base_joint").qposadr[0]),
        "waist_q": [
            int(m.joint(n).qposadr[0])
            for n in ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
        ],
        "waist_v": [
            int(m.joint(n).dofadr[0])
            for n in ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
        ],
        "steer_q": int(m.joint("steer").qposadr[0]),
        "steer_v": int(m.joint("steer").dofadr[0]),
        "crank_q": int(m.joint("crank_spin").qposadr[0]),
        "crank_v": int(m.joint("crank_spin").dofadr[0]),
    }
    worlds = [
        i
        for i, c in enumerate(run["cases"])
        if c.get("arm_mode") == "ik" and reports[i]["qualification"]["qualified_demonstration"]
    ]
    held = next(
        i
        for i in worlds
        if run["cases"][i]["name"] == "ik_grip0" and run["cases"][i]["repeat"] == 2
    )
    meta = {
        "format": "road_arm_pose_table_residual_bc_v1",
        "input_dim": 63,
        "joint_names": cal["joint_names"],
        "maps": ids,
        "arm_nominal_rad": cal["arm_nominal_rad"],
        "table_angles": table["angles_rad"].tolist(),
        "table_actions": table["arm_actions"].tolist(),
        "physics_fingerprint": cal["model_fingerprint"],
        "source": str(args.source),
        "source_states_sha256": sha(args.source / "states.npz"),
        "source_results_sha256": sha(args.source / "results.json"),
        "reference_controller_sha256": run["script_sha256"],
        "seed": args.seed,
        "script_sha256": sha(Path(__file__)),
        "input_order": [
            "14arm q minus nominal",
            "14arm velocity/10",
            "14previous target offsets/.5",
            "steer",
            "steer velocity/10",
            "desired steer",
            "3rider-root position in bike frame",
            "6relative root rotation columns",
            "3waist angles",
            "3waist velocities/10",
            "sincrank",
            "coscrank",
            "crank velocity/10",
        ],
        "observation_scope": "full simulated rider/bike relative pose is privileged; not a sensor-ready deployment policy",
        "action_definition": "14 bounded absolute arm target offsets: static coordination table + learned posture residual",
        "heldout_world": held,
        "training_worlds": [i for i in worlds if i != held],
    }
    raw = []
    refs = []
    labels = []
    source = []
    for i in worlds:
        keep = d["active"][:, i]
        q = torch.tensor(d["qpos_before"][keep, i])
        v = torch.tensor(d["qvel_before"][keep, i])
        ref = torch.tensor(d["requested_steer_rad"][keep, i])
        raw.append(features(q, v, torch.tensor(d["previous_arm_offset"][keep, i]), ref, meta))
        refs.append(ref)
        labels.append(torch.tensor(d["arm_action"][keep, i]))
        source.extend([i] * len(q))
    raw = torch.cat(raw)
    refs = torch.cat(refs)
    labels = torch.cat(labels)
    source = np.array(source)
    original_rows = len(source)
    meta["correction_sources"] = []
    for correction_index, path in enumerate(args.corrections):
        extra = np.load(path)
        raw = torch.cat((raw, torch.tensor(extra["features63"])))
        refs = torch.cat((refs, torch.tensor(extra["reference_rad"])))
        labels = torch.cat((labels, torch.tensor(extra["arm_action"])))
        source = np.r_[source, extra["source_world"] + 1000 * (correction_index + 1)]
        meta["correction_sources"].append(
            {"path": str(path), "sha256": sha(path), "rows": len(extra["reference_rad"])}
        )
    meta["sampling"] = (
        "half original qualified rows,half BC-reached corrections balanced equally by round"
        if args.corrections
        else "original qualified training rows"
    )
    mask = source != held
    meta["input_mean"] = raw[mask].mean(0).tolist()
    meta["input_scale"] = raw[mask].std(0, unbiased=False).clamp_min(0.01).tolist()
    meta["residual_cap"] = [1.0] * 14
    actor = ArmPoseActor(meta)
    delta = labels - actor.baseline(refs)
    meta["residual_cap"] = delta[mask].abs().amax(0).mul(1.2).clamp_min(0.02).tolist()
    actor = ArmPoseActor(meta)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "preprocessing.json", meta)
    idx = torch.tensor(np.flatnonzero(mask))
    valid = torch.tensor(np.flatnonzero(~mask))
    original_idx = idx[idx < original_rows]
    correction_idx = idx[idx >= original_rows]
    correction_groups = [
        idx[torch.tensor(source[idx.numpy()] // 1000 == group)]
        for group in range(1, len(args.corrections) + 1)
    ]
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)

    def metrics(indices):
        with torch.no_grad():
            pred = actor(raw[indices], refs[indices])
            base = actor.baseline(refs[indices])
            return {
                "rows": len(indices),
                "target_mae_mrad": float((pred - labels[indices]).abs().mean() * 0.5 * 1000),
                "static_table_mae_mrad": float((base - labels[indices]).abs().mean() * 0.5 * 1000),
            }

    before = {"training": metrics(idx), "related_validation": metrics(valid)}
    start = time.monotonic()
    for step in range(args.updates):
        batch = (
            torch.cat(
                (
                    original_idx[torch.randint(len(original_idx), (128,))],
                    torch.cat(
                        [
                            group[
                                torch.randint(
                                    len(group),
                                    (
                                        128 // len(correction_groups)
                                        + (j < 128 % len(correction_groups)),
                                    ),
                                )
                            ]
                            for j, group in enumerate(correction_groups)
                        ]
                    ),
                )
            )
            if len(correction_idx)
            else idx[torch.randint(len(idx), (256,))]
        )
        loss = (actor(raw[batch], refs[batch]) - labels[batch]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1)
        optimizer.step()
        if (step + 1) % 1000 == 0:
            print(
                json.dumps(
                    {
                        "updates": step + 1,
                        "training": metrics(idx),
                        "related_validation": metrics(valid),
                    }
                ),
                flush=True,
            )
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
        args.output / "dataset.npz",
        features63=raw.numpy(),
        reference_rad=refs.numpy(),
        arm_action=labels.numpy(),
        source_world=source,
        train=mask,
    )
    write(
        args.output / "results.json",
        {
            "before": before,
            "after": {"training": metrics(idx), "related_validation": metrics(valid)},
            "updates": args.updates,
            "wall_seconds": time.monotonic() - start,
            "scope": "supervised target errors:qualified IK reference episodes plus any recorded correction sources; related validation; closed-loop performance separate",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=6000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--corrections", type=Path, nargs="*", default=[])
    args = p.parse_args()
    args.source = args.source.resolve()
    args.output = args.output.resolve()
    train(args)
