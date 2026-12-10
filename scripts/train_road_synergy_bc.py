"""Identify two phase-coordinated leg synergies and learn their correction plus orthogonal residual."""

import argparse
import contextlib
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "tmp/new_model_leg_synergy_20261203"
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_observation_bc import load_actor as load_direct
from train_road_observation_bc import pedal_features, supervised_pools
from train_road_phase_bc import PhaseActor, actor_input, sha, write
from train_road_residual_sac import ActorPrefix, base_target, policy_observation

FORMAT = "phase_locked_two_synergy_increment_residual_bc_v2"


def harmonic_features(raw):
    sin, cos = raw[..., 24], raw[..., 25]
    return torch.stack((torch.ones_like(sin), cos, sin, cos * cos - sin * sin, 2 * sin * cos), -1)


def nominal_increment(raw, mean, basis, coefficients, gain=0.1):
    zref = harmonic_features(raw) @ coefficients
    zprevious = (raw[..., 27:39] - mean) @ basis
    advance = (raw[..., 26] + 0.5).clamp(0.5, 3.7) * 0.02
    sin, cos = raw[..., 24], raw[..., 25]
    sn = sin * advance.cos() + cos * advance.sin()
    cn = cos * advance.cos() - sin * advance.sin()
    hnext = torch.stack((torch.ones_like(sn), cn, sn, cn * cn - sn * sn, 2 * sn * cn), -1)
    nominal = hnext @ coefficients - zref + gain * (zref - zprevious)
    return nominal, zref, zprevious


def bounded_orthogonal_residual(raw, basis, cap):
    residual = raw.tanh() * cap
    residual = residual - (residual @ basis) @ basis.T
    return residual / torch.maximum(
        torch.ones_like(residual[..., :1]), residual.abs().amax(-1, keepdim=True) / cap
    )


def servo_target(previous, desired, limits):
    return previous + (desired.clamp(limits[:, 0], limits[:, 1]) - previous).clamp(-0.05, 0.05)


class SynergyActor(nn.Module):
    def __init__(self, meta):
        super().__init__()
        outputs = 14 if meta["residual_enabled"] else 2
        self.net = nn.Sequential(
            nn.Linear(45, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, outputs)
        )
        self.residual_enabled = meta["residual_enabled"]
        for key in (
            "input_mean",
            "input_scale",
            "joint_mean_rad",
            "basis",
            "phase_coefficients",
            "synergy_correction_cap_rad",
            "residual_step_cap_rad",
        ):
            self.register_buffer(key, torch.tensor(meta[key], dtype=torch.float32))

    def decode(self, raw, correction, residual):
        previous = raw[..., 27:39]
        nominal, zref, zprevious = nominal_increment(
            raw, self.joint_mean_rad, self.basis, self.phase_coefficients
        )
        desired = previous + (nominal + correction) @ self.basis.T + residual
        return {
            "desired": desired,
            "phase_coefficients": zref,
            "synergy_correction": correction,
            "orthogonal_residual": residual,
            "previous_coefficients": zprevious,
            "nominal_increment": nominal,
        }

    def components(self, raw, phase_only=False):
        if phase_only:
            correction = torch.zeros_like(raw[..., :2])
            residual = torch.zeros_like(raw[..., :12])
        else:
            action = self.net((raw - self.input_mean) / self.input_scale)
            correction = action[..., :2].tanh() * self.synergy_correction_cap_rad
            residual = (
                bounded_orthogonal_residual(action[..., 2:], self.basis, self.residual_step_cap_rad)
                if self.residual_enabled
                else torch.zeros_like(raw[..., :12])
            )
        return self.decode(raw, correction, residual)

    def forward(self, raw):
        return self.components(raw)["desired"]


def load_synergy(folder, device="cpu"):
    meta = json.loads((folder / "preprocessing.json").read_text())
    if meta.get("format") != FORMAT:
        raise ValueError("Two-synergy model metadata required")
    actor = SynergyActor(meta).to(device)
    actor.load_state_dict(
        torch.load(folder / "last_model.pt", weights_only=True, map_location=device)
    )
    for key in (
        "input_mean",
        "input_scale",
        "joint_mean_rad",
        "basis",
        "phase_coefficients",
        "synergy_correction_cap_rad",
        "residual_step_cap_rad",
    ):
        if not torch.equal(
            getattr(actor, key), torch.tensor(meta[key], dtype=torch.float32, device=device)
        ):
            raise ValueError("Decoder buffers differ from metadata")
    return actor.eval(), meta


def identify(args):
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "synergy.json"
    if path.exists():
        raise FileExistsError(path)
    dm = json.loads(args.dataset.with_suffix(".json").read_text())
    if sha(args.dataset) != dm["dataset_sha256"]:
        raise ValueError("Supervised dataset checksum differs")
    data = np.load(args.dataset, allow_pickle=False)
    model, _, _, maps = build_rider_model(dm["environment"])
    if [model.joint(int(model.dof_jntid[i])).name for i in maps["leg_v"]] != dm["joint_names"]:
        raise ValueError("Identification leg joint order differs")
    if model_fingerprint(model) != dm["physics_fingerprint"]:
        raise ValueError("Physical model differs")
    source = data["source_index"]
    train = ~np.isin(source, dm["validation_sources"])
    angle = data["qpos_before"][:, int(model.joint("crank_spin").qposadr[0])].astype(float)
    initial = float(angle[np.flatnonzero(source == 0)[0]])
    cycle = np.floor((angle - initial) / (2 * np.pi)).astype(int)
    bins = np.floor(np.mod(angle - initial, 2 * np.pi) / (2 * np.pi) * 24).astype(int)
    eligible = train & (source == 0) & (data["global_step"] >= 150)
    complete = [
        int(index)
        for index in sorted(set(cycle[eligible]))
        if len(set(bins[eligible & (cycle == index)])) == 24
    ]
    if len(complete) < 3:
        raise ValueError("Need at least three complete steady cycles for identification")
    held_cycle = complete[-1]
    fitting = eligible & np.isin(cycle, complete[:-1])
    held_basis = eligible & (cycle == held_cycle)
    weights = np.zeros(len(source))
    for index in complete[:-1]:
        for bin_id in range(24):
            selected = fitting & (cycle == index) & (bins == bin_id)
            weights[selected] = 1 / (len(complete[:-1]) * 24 * selected.sum())
    target = data["target_after"].astype(float)
    mean = (target * weights[:, None]).sum(0)
    _, singular, vt = np.linalg.svd(
        (target[fitting] - mean) * np.sqrt(weights[fitting, None]), full_matrices=False
    )
    basis = vt[:2].T.copy()
    for col in range(2):
        if basis[np.abs(basis[:, col]).argmax(), col] < 0:
            basis[:, col] *= -1
    h = np.stack(
        (np.ones_like(angle), np.cos(angle), np.sin(angle), np.cos(2 * angle), np.sin(2 * angle)),
        -1,
    )
    latent = (target - mean) @ basis
    coefficient = np.linalg.lstsq(
        h[fitting] * np.sqrt(weights[fitting, None]),
        latent[fitting] * np.sqrt(weights[fitting, None]),
        rcond=None,
    )[0]
    nominal = h @ coefficient
    sin, cos = np.sin(angle), np.cos(angle)
    advance = np.clip(data["inputs"][:, 26] + 0.5, 0.5, 3.7) * 0.02
    sn = sin * np.cos(advance) + cos * np.sin(advance)
    cn = cos * np.cos(advance) - sin * np.sin(advance)
    hnext = np.stack((np.ones_like(sn), cn, sn, cn * cn - sn * sn, 2 * sn * cn), -1)
    previous_latent = (data["previous_target"] - mean) @ basis
    nominal_delta = (hnext - h) @ coefficient + 0.1 * (nominal - previous_latent)
    z_correction = data["increments_rad"].astype(float) @ basis - nominal_delta
    increments = data["increments_rad"].astype(float)
    residual = increments - (increments @ basis) @ basis.T
    zcap = np.maximum(abs(z_correction[train]).max(0) * 1.25, 0.02)
    rcap = max(float(abs(residual[train]).max()) * 1.25, 0.02)
    metrics = {}
    for name, mask in (
        ("identification_training", fitting),
        ("identification_held_cycle", held_basis),
        ("policy_training", train),
        ("policy_validation", ~train),
    ):
        projection = mean + latent @ basis.T
        phase = mean + nominal @ basis.T
        metrics[name] = {
            "rows": int(mask.sum()),
            "oracle_rank2_target_mae_mrad": float(
                abs(projection[mask] - target[mask]).mean() * 1000
            ),
            "phase_rank2_target_mae_mrad": float(abs(phase[mask] - target[mask]).mean() * 1000),
            "orthogonal_increment_mae_mrad": float(abs(residual[mask]).mean() * 1000),
            "latent_cap_overflow_rows": int((abs(z_correction[mask]) > zcap + 1e-6).any(-1).sum()),
            "residual_cap_overflow_rows": int((abs(residual[mask]) > rcap + 1e-6).any(-1).sum()),
        }
    coefficients_full = np.linalg.lstsq(
        h[fitting] * np.sqrt(weights[fitting, None]),
        target[fitting] * np.sqrt(weights[fitting, None]),
        rcond=None,
    )[0]
    lags = []
    for joint in range(6):
        a = np.arctan2(coefficients_full[2, joint], coefficients_full[1, joint])
        b = np.arctan2(coefficients_full[2, joint + 6], coefficients_full[1, joint + 6])
        delta = (b - a + np.pi) % (2 * np.pi) - np.pi
        lags.append(
            {
                "joint_pair": dm["joint_names"][joint].replace("left_", ""),
                "absolute_phase_difference_deg": float(abs(delta) * 180 / np.pi),
                "left_harmonic_amplitude_rad": float(
                    np.hypot(coefficients_full[1, joint], coefficients_full[2, joint])
                ),
            }
        )
    reconstructed = data["previous_target"] + (nominal_delta + z_correction) @ basis.T + residual
    if abs(reconstructed - target).max() > 1e-6:
        raise ValueError("Synergy-plus-residual labels do not reconstruct actual executed targets")
    np.savez_compressed(
        args.output / "identification_indices.npz",
        fitting=fitting,
        held_basis=held_basis,
        policy_train=train,
        cycle=cycle,
        phase_bins=bins,
        weights=weights,
    )
    result = {
        "format": FORMAT,
        "joint_mean_rad": mean.tolist(),
        "basis": basis.tolist(),
        "phase_coefficients": coefficient.tolist(),
        "synergy_correction_cap_rad": zcap.tolist(),
        "residual_step_cap_rad": rcap,
        "dataset": str(args.dataset),
        "dataset_sha256": sha(args.dataset),
        "environment": dm["environment"],
        "physics_fingerprint": dm["physics_fingerprint"],
        "joint_names": dm["joint_names"],
        "feature_order": dm["feature_order"][:45],
        "complete_cycles": complete,
        "identification_held_cycle": held_cycle,
        "rank2_variance_fraction": float((singular[:2] ** 2).sum() / (singular**2).sum()),
        "phase_lags": lags,
        "metrics": metrics,
        "decoder": "q_previous + U (nominal_phase_increment + learned_synergy_increment_correction) + bounded P_perp residual_increment",
        "nominal_phase_increment": "z_phase(phi+dt*clip(crank_speed+0.5,0.5,3.7))-z_phase(phi)+0.1*(z_phase(phi)-z_previous)",
        "phase_convention": "absolute before-action crank hinge sin/cos; harmonic order [1,cos,sin,cos2,sin2]; no clock or initial-angle subtraction",
        "residual_definition": "per-control-step orthogonal target increment in radians; projection precedes unchanged native joint/rate clipping",
        "basis_scope": "empirical linear coordination; variance is not control success; held identification cycle remains within policy training source 0",
        "command": sys.argv,
        "script_sha256": sha(Path(__file__)),
    }
    write(path, result)
    print(
        json.dumps(
            {
                "rank2_variance_fraction": result["rank2_variance_fraction"],
                "cycles": complete,
                "metrics": metrics,
                "synergy_correction_cap_rad": zcap.tolist(),
                "residual_step_cap_rad": rcap,
                "phase_lags": lags,
            }
        ),
        flush=True,
    )


@torch.no_grad()
def metrics(actor, raw, targets, mask, limits):
    c = actor.components(raw[mask])
    previous = raw[mask, 27:39]
    delivered = servo_target(previous, c["desired"], limits)
    return {
        "rows": int(mask.sum()),
        "executed_target_mae_rad": float((delivered - targets[mask]).abs().mean()),
        "raw_target_mae_rad": float((c["desired"] - targets[mask]).abs().mean()),
        "residual_rms_rad": float(c["orthogonal_residual"].square().mean().sqrt()),
        "synergy_correction_rms_rad": float(c["synergy_correction"].square().mean().sqrt()),
        "rate_clipped_fraction": float(((c["desired"] - previous).abs() > 0.05).float().mean()),
    }


def fit(args):
    from bicycle_sim.rl.rider_model import build_rider_model

    args.output.mkdir(parents=True, exist_ok=False)
    basis = json.loads(args.basis.read_text())
    dm = json.loads(args.dataset.with_suffix(".json").read_text())
    if (
        basis["format"] != FORMAT
        or sha(args.dataset) != basis["dataset_sha256"]
        or sha(args.dataset) != dm["dataset_sha256"]
    ):
        raise ValueError("Identification and fitting datasets differ")
    data = np.load(args.dataset, allow_pickle=False)
    source, steps = data["source_index"], data["global_step"]
    train = ~np.isin(source, dm["validation_sources"])
    held = ~train
    bc = PhaseActor(ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1", "cpu")
    normalizer = json.loads(args.normalization_from.read_text())
    if (
        normalizer["feature_order"] != basis["feature_order"]
        or normalizer["physics_fingerprint"] != basis["physics_fingerprint"]
    ):
        raise ValueError("Normalizer features/physics differ")
    model, _, _, maps = build_rider_model(dm["environment"])
    limits = torch.tensor(model.actuator_ctrlrange[maps["leg_act"]], dtype=torch.float32)
    raw = torch.tensor(data["inputs"][:, :45], dtype=torch.float32)
    target = torch.tensor(data["target_after"], dtype=torch.float32)
    masks = {
        "training": torch.tensor(train),
        "validation": torch.tensor(held),
        "full_cycle_validation": torch.tensor(
            held & np.isin(source, dm["cycle_validation_sources"])
        ),
    }
    results = {}
    for kind, enabled in (("synergy2", False), ("synergy_residual", True)):
        folder = args.output / kind
        folder.mkdir()
        torch.manual_seed(args.seed)
        meta = {
            key: basis[key]
            for key in (
                "joint_mean_rad",
                "basis",
                "phase_coefficients",
                "synergy_correction_cap_rad",
                "residual_step_cap_rad",
                "joint_names",
                "feature_order",
                "physics_fingerprint",
                "phase_convention",
                "residual_definition",
            )
        }
        meta.update(
            format=FORMAT,
            residual_enabled=enabled,
            input_mean=normalizer["input_mean"],
            input_scale=normalizer["input_scale"],
            architecture=[45, 128, 128, 14 if enabled else 2],
            activation="Tanh",
            control_dt_s=0.02,
            step_limit_rad=0.05,
            identification_sha256=sha(args.basis),
            normalization_source_sha256=sha(args.normalization_from),
            scope="supervised phase-coordinated leg policy; supported road",
        )
        actor = SynergyActor(meta)
        with torch.no_grad():
            actor.net[0].weight.zero_()
            actor.net[0].weight[:, :39].copy_(bc.net[0].weight)
            actor.net[0].bias.copy_(bc.net[0].bias)
            actor.net[2].load_state_dict(bc.net[2].state_dict())
            actor.net[4].weight.zero_()
            actor.net[4].bias.zero_()
        initial = copy.deepcopy(actor.state_dict())
        nominal_delta, _, _ = nominal_increment(
            raw, actor.joint_mean_rad, actor.basis, actor.phase_coefficients
        )
        latent_label = (target - raw[:, 27:39]) @ actor.basis - nominal_delta
        delta = target - raw[:, 27:39]
        residual_label = delta - (delta @ actor.basis) @ actor.basis.T
        if (latent_label[train].abs() > actor.synergy_correction_cap_rad + 1e-6).any() or (
            residual_label[train].abs() > actor.residual_step_cap_rad + 1e-6
        ).any():
            raise ValueError("Training labels exceed predeclared action representation")
        optimizer = torch.optim.Adam(actor.parameters(), lr=3e-5)
        generator = torch.Generator().manual_seed(args.seed + 1)
        pools, counts = supervised_pools(source, steps, train, dm, 10)
        batch_hash = hashlib.sha256()
        before = {name: metrics(actor, raw, target, mask, limits) for name, mask in masks.items()}
        history = [{"update": 0, **before}]
        best_score, best_step, best = (
            before["validation"]["executed_target_mae_rad"],
            0,
            copy.deepcopy(actor.state_dict()),
        )
        start = time.monotonic()
        with (folder / "training.jsonl").open("x") as log:
            for step in range(1, args.updates + 1):
                ids = torch.cat(
                    [
                        pool[torch.randint(len(pool), (count,), generator=generator)]
                        for pool, count in zip(pools, counts, strict=True)
                    ]
                )
                batch_hash.update(ids.numpy().tobytes())
                c = actor.components(raw[ids])
                loss = ((c["desired"] - target[ids]) / 0.05).square().mean() + 0.1 * (
                    (c["synergy_correction"] - latent_label[ids]) / actor.synergy_correction_cap_rad
                ).square().mean()
                if enabled:
                    loss = (
                        loss
                        + 0.1
                        * (
                            (c["orthogonal_residual"] - residual_label[ids])
                            / actor.residual_step_cap_rad
                        )
                        .square()
                        .mean()
                        + 0.001
                        * (c["orthogonal_residual"] / actor.residual_step_cap_rad).square().mean()
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite synergy loss")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1)
                optimizer.step()
                if step % 100 == 0 or step == args.updates:
                    row = {
                        "update": step,
                        **{
                            name: metrics(actor, raw, target, mask, limits)
                            for name, mask in masks.items()
                        },
                    }
                    history.append(row)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    if row["validation"]["executed_target_mae_rad"] < best_score:
                        best_score, best_step, best = (
                            row["validation"]["executed_target_mae_rad"],
                            step,
                            copy.deepcopy(actor.state_dict()),
                        )
        torch.save(initial, folder / "initial_model.pt")
        torch.save(actor.state_dict(), folder / "last_model.pt")
        torch.save(best, folder / "best_model.pt")
        torch.save(
            {
                "network": actor.state_dict(),
                "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "sampler_rng": generator.get_state(),
                "updates": args.updates,
            },
            folder / "training_state.pt",
        )
        write(folder / "preprocessing.json", meta)
        write(
            folder / "run.json",
            {
                "environment": dm["environment"],
                "command": sys.argv,
                "script_sha256": sha(Path(__file__)),
                "dataset": str(args.dataset),
                "dataset_sha256": sha(args.dataset),
                "basis": str(args.basis),
                "basis_sha256": sha(args.basis),
                "normalization_from": str(args.normalization_from),
                "normalization_sha256": sha(args.normalization_from),
                "train_sources": sorted(set(source[train].tolist())),
                "validation_sources": dm["validation_sources"],
                "seed": args.seed,
                "updates": args.updates,
                "learning_rate": 3e-5,
                "sampling_counts": counts,
                "sampled_ids_sha256": batch_hash.hexdigest(),
                "critical_prefix_steps": 10,
                "new_sac_updates": 0,
                "output_actions": 14 if enabled else 2,
                "effective_residual_rank": 10 if enabled else 0,
                "residual_penalty_weight": 0.001 if enabled else 0,
                "zero_head_initialization": True,
                "parameter_count": sum(p.numel() for p in actor.parameters()),
            },
        )
        result = {
            "before": before,
            "after": {
                name: metrics(actor, raw, target, mask, limits) for name, mask in masks.items()
            },
            "best_validation_update": best_step,
            "history": history,
            "wall_seconds": time.monotonic() - start,
            "scope": "supervised current-state executed-target errors, not closed-loop task acceptance",
        }
        write(folder / "results.json", result)
        results[kind] = {key: value for key, value in result.items() if key != "history"}
        print(json.dumps({"kind": kind, **results[kind]}), flush=True)
    write(args.output / "results.json", results)


def evaluate(args):
    import mujoco
    from bicycle_sim.cli.collect_supported_road_mpc import collect_attempt
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_dataset import build_start
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.rl.pedaling_dppo_rollout import require_roll_support_only

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    args.output.mkdir(parents=True, exist_ok=False)
    basis = json.loads(args.basis.read_text())
    bc = PhaseActor(ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1", args.device)
    cfg = basis["environment"] | {"num_envs": 1, "episode_seconds": 20.0}
    built = build_rider_model(cfg)
    if built[0].neq or model_fingerprint(built[0]) != basis["physics_fingerprint"]:
        raise ValueError("Physical model changed")
    actors = {}
    paths = [args.basis, args.normalization_from]
    for kind in ("synergy2", "synergy_residual"):
        actors[kind], meta = load_synergy(args.fits / kind, args.device)
        if (
            meta["identification_sha256"] != sha(args.basis)
            or meta["feature_order"] != basis["feature_order"]
            or meta["joint_names"] != basis["joint_names"]
        ):
            raise ValueError("Synergy decoder feature/joint order differs")
        paths.extend(
            [
                args.fits / kind / "last_model.pt",
                args.fits / kind / "preprocessing.json",
                args.fits / kind / "run.json",
            ]
        )
    direct, meta = load_direct(args.direct_dir, device=args.device)
    if meta["feature_order"] != basis["feature_order"]:
        raise ValueError("Direct BC feature order differs")
    paths.extend([args.direct_dir / "last_model.pt", args.direct_dir / "preprocessing.json"])
    startup_dir = ROOT / "tmp/new_model_actor_warmstart_20261202/sac_continue"
    task = json.loads((startup_dir / "run.json").read_text())["task"]
    if task["base_model_sha256"] != sha(
        ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1/model.pt"
    ):
        raise ValueError("Startup base differs")
    startup = ActorPrefix().to(args.device)
    saved = torch.load(startup_dir / "policy.pt", weights_only=True, map_location=args.device)
    startup.load_state_dict(
        {key[4:]: value for key, value in saved.items() if key.startswith("net.")}
    )
    paths.extend(
        [
            startup_dir / "policy.pt",
            startup_dir / "run.json",
            ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1/model.pt",
            ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1/preprocessing.json",
        ]
    )
    settings = PedalingMpcSettings(
        **json.loads((DEFAULT_OUTPUT / "planner_h32_e12_legs_only.json").read_text())
    )
    pq = [int(built[0].joint(side + "_pedal_spin").qposadr[0]) for side in ("left", "right")]
    pv = [int(built[0].joint(side + "_pedal_spin").dofadr[0]) for side in ("left", "right")]
    write(
        args.output / "run.json",
        {
            "environment": cfg,
            "command": sys.argv,
            "script_sha256": sha(Path(__file__)),
            "source_sha256": {str(path): sha(path) for path in paths},
            "controllers": args.controllers,
            "conditions": args.conditions,
            "repeats": args.repeats,
            "seed": args.seed,
            "fits": str(args.fits),
            "direct_dir": str(args.direct_dir),
            "pedal_qpos_ids": pq,
            "pedal_dof_ids": pv,
            "checkpoint": "last_model.pt",
            "startup_steps": 15,
            "startup_scale_rad": task["residual_scale_rad"],
            "no_runtime_mpc_or_reference_actions": True,
            "phase_only_kind": "fixed identified phase feedback; no learned action",
            "scope": "free frame with temporary anti-roll support; same nominal reset repeats; no zero-support claim",
        },
    )

    class Controller:
        def __init__(self, env, kind, condition):
            self.env, self.kind, self.condition, self.settings = env, kind, condition, settings
            self.execution_contacts = PedalingContactMonitor(1, args.device, settings)
            self.reset_feedback()

        def reset_feedback(self):
            self.decision = {
                "input45": torch.zeros((1, 45), device=args.device),
                "synergy_phase_coefficients": torch.zeros((1, 2), device=args.device),
                "synergy_correction": torch.zeros((1, 2), device=args.device),
                "orthogonal_residual": torch.zeros((1, 12), device=args.device),
                "requested_leg_target": torch.zeros((1, 12), device=args.device),
                "startup_active": torch.zeros(1, device=args.device),
                "control_step": torch.zeros(1, device=args.device),
                "decision_valid": torch.zeros(1, device=args.device),
            }

        def extra_execution_fields(self):
            return self.decision

        def check_clone_consistency(self):
            return {
                "applicable": False,
                "reason": "live phase feedback and frozen policies; no runtime planning",
            }

        def plan(self, **kwargs):
            env = self.env
            raw = torch.cat(
                (actor_input(env, bc.metadata), pedal_features(env.q, env.v, pq, pv)), -1
            )
            step = int(env.length[0])
            active = self.condition == "startup" and step < 15
            scalar = lambda value: torch.tensor([value], device=args.device, dtype=torch.float32)
            decoded = actors["synergy2"].components(raw, phase_only=True)
            if active:
                desired = (
                    base_target(env, bc)
                    + task["residual_scale_rad"] * startup(policy_observation(env, bc)).tanh()
                )
            elif self.kind == "direct45":
                desired = env.leg_target + direct(raw).clamp(-0.05, 0.05)
                desired = desired.clamp(env.leg_limits[:, 0], env.leg_limits[:, 1])
            else:
                decoded = actors["synergy2" if self.kind == "phase_only" else self.kind].components(
                    raw, phase_only=self.kind == "phase_only"
                )
                desired = decoded["desired"]
            self.decision = {
                "input45": raw.clone(),
                "synergy_phase_coefficients": decoded["phase_coefficients"].clone(),
                "synergy_correction": decoded["synergy_correction"].clone(),
                "orthogonal_residual": decoded["orthogonal_residual"].clone(),
                "requested_leg_target": desired.clone(),
                "startup_active": scalar(active),
                "control_step": scalar(step),
                "decision_valid": torch.ones(1, device=args.device),
            }
            command = torch.zeros((1, 35), device=args.device)
            command[:, LEG] = normalized_joint_targets(desired, env.leg_limits)
            return command, {
                "controller": self.kind,
                "condition": self.condition,
                "reference_actions_used": False,
            }

        def execute(self, action):
            self.execution_contacts.begin_step()
            result = self.env.step(action, substep_callback=self.execution_contacts.sample_gpu)
            require_roll_support_only(self.env)
            return result

    rows = []
    with (
        shared_cuda_stream(args.device),
        torch.no_grad(),
        (args.output / "console.log").open("x") as log,
        contextlib.redirect_stdout(log),
    ):
        env = RiderGpuEnv(cfg, device=args.device)
        env._planning_pedal_halfsize = torch.tensor(
            env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=args.device
        )
        scene = args.output / "scene.mjb"
        mujoco.mj_saveModel(env.m, str(scene))
        for repeat in range(args.repeats):
            for condition in args.conditions:
                for kind in args.controllers:
                    q, ctrl, initial = build_start(built, 0)
                    result = collect_attempt(
                        args.output / f"{kind}_{condition}_{repeat:02d}",
                        env,
                        Controller(env, kind, condition),
                        q,
                        ctrl,
                        {
                            "environment": cfg,
                            "phase_deg": 0.0,
                            "seed": args.seed,
                            "initialization": initial,
                            "controller": kind,
                            "condition": condition,
                            "reference_labels_used_in_control": False,
                        },
                        deadline=time.monotonic() + 600,
                        requested_steps=1000,
                        scene_path=scene,
                    )
                    rows.append(
                        {"controller": kind, "condition": condition, "repeat": repeat, **result}
                    )
                    write(
                        args.output / "results.json",
                        {
                            "episodes": rows,
                            "support_enabled": True,
                            "free_riding_success": False,
                            "repeat_scope": "same nominal reset; not independent generalization",
                        },
                    )
    print(
        json.dumps(
            [
                {
                    key: row[key]
                    for key in (
                        "controller",
                        "condition",
                        "repeat",
                        "duration_s",
                        "net_crank_turns",
                        "qualified_demonstration",
                    )
                }
                for row in rows
            ]
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["identify", "fit", "evaluate"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "tmp/new_model_cycle_recovery_20261203/observations/observations.npz",
    )
    p.add_argument("--basis", type=Path, default=DEFAULT / "rate_variant/synergy.json")
    p.add_argument("--fits", type=Path, default=DEFAULT / "rate_variant/fits")
    p.add_argument(
        "--normalization-from",
        type=Path,
        default=ROOT
        / "tmp/new_model_cycle_recovery_20261203/fit_critical/pedal45/preprocessing.json",
    )
    p.add_argument(
        "--direct-dir",
        type=Path,
        default=ROOT / "tmp/new_model_cycle_recovery_20261203/fit_critical/pedal45",
    )
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--controllers",
        nargs="+",
        choices=["phase_only", "synergy2", "synergy_residual", "direct45"],
        default=["phase_only", "synergy2", "synergy_residual", "direct45"],
    )
    p.add_argument(
        "--conditions", nargs="+", choices=["cold", "startup"], default=["cold", "startup"]
    )
    args = p.parse_args()
    if (
        args.updates < 1
        or not 1 <= args.repeats <= 5
        or len(set(args.controllers)) != len(args.controllers)
        or len(set(args.conditions)) != len(args.conditions)
    ):
        p.error("Use positive budgets and distinct controllers/conditions")
    for key in ("output", "dataset", "basis", "fits", "normalization_from", "direct_dir"):
        setattr(args, key, getattr(args, key).resolve())
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=2026))
    {"identify": identify, "fit": fit, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
