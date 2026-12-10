"""Learn executed target increments and evaluate cold starts and matched startup compositions."""

import argparse
import contextlib
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "tmp/new_model_target_increment_20261203"
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_leg_bc import features
from train_road_phase_bc import PhaseActor, actor_input, datasets, make_network, sha, write
from train_road_recovery_bc import validation_split
from train_road_residual_sac import ActorPrefix, base_target, policy_observation

REPRESENTATION = "executed_leg_target_increment_rad"


def increment_target(previous, increment, limits, step_limit=0.05):
    if not torch.isfinite(increment).all():
        raise FloatingPointError("Nonfinite target increment")
    return (previous + increment.clamp(-step_limit, step_limit)).clamp(limits[:, 0], limits[:, 1])


class DirectIncrementActor(nn.Module):
    def __init__(self, meta):
        super().__init__()
        self.net = make_network(39, 1)
        for key in ("input_mean", "input_scale", "output_mean_rad", "output_scale_rad"):
            self.register_buffer(key, torch.tensor(meta[key], dtype=torch.float32))

    def forward(self, raw):
        normalized = (raw - self.input_mean) / self.input_scale
        return (
            self.net(normalized) * self.output_scale_rad.reshape(-1, 12)[0]
            + self.output_mean_rad.reshape(-1, 12)[0]
        )


def load_direct(folder, filename="last_model.pt", device="cpu"):
    meta = json.loads((folder / "preprocessing.json").read_text())
    if meta.get("action_representation") != REPRESENTATION:
        raise ValueError(
            "Expected executed-target-increment metadata, not BC-relative residual weights"
        )
    actor = DirectIncrementActor(meta).to(device)
    actor.load_state_dict(torch.load(folder / filename, map_location=device, weights_only=True))
    return actor, meta


def build(args):
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "target_updates.npz"
    if path.exists():
        raise FileExistsError(path)
    corrections = [
        ROOT / name
        for name in (
            "tmp/new_model_road_20261201/correction_round01_direct_decode",
            "tmp/new_model_road_20261201/correction_round02_slow_proposal",
            "tmp/new_model_phase_bc_20261202/no_phase_early_corrections",
            "tmp/new_model_control_diagnosis_20261202/mpc_recovery_safe/corrections",
            "tmp/new_model_recovery_training_20261202/recovery_train/corrections",
            "tmp/new_model_recovery_training_20261202/recovery_validation/corrections",
            "tmp/new_model_recovery_switch_20261203/continuation_corrections/corrections",
        )
    ]
    if set(args.corrections) & set(args.held_corrections):
        raise ValueError("Training and held correction folders must be distinct")
    corrections.extend(args.corrections + args.held_corrections)
    cfg, sources = datasets(DEFAULT_OUTPUT, corrections)
    model, _, _, maps = build_rider_model(cfg)
    bc = PhaseActor(args.base_dir, "cpu")
    if model_fingerprint(model) != bc.metadata["physics_fingerprint"]:
        raise ValueError("Source physics differs from initialization")
    dt = model.opt.timestep * cfg["control_decimation"]
    limit = cfg["direct_leg_target_rate_rad_s"] * dt
    if not np.isclose(dt, 0.02) or not np.isclose(limit, 0.05):
        raise ValueError("Pinned target-update timing changed")
    limits = model.actuator_ctrlrange[maps["leg_act"]]
    arrays, lineage = [], []
    for index, (d, start, provenance) in enumerate(sources):
        if not all(np.isfinite(v).all() for v in d.values()):
            raise ValueError("Nonfinite demonstration")
        if (
            abs(d["motor_torque_Nm"]).max() > 1e-6
            or abs(d["actions"][:, np.r_[0:20, 32:35]]).max() > 1e-8
        ):
            raise ValueError("Unexpected propulsion or upper-body command")
        delta = d["leg_target_after"] - d["leg_target_before"]
        if abs(delta).max() > limit + 1e-6:
            raise ValueError("Expert increment exceeds physical servo rate")
        decoded = (d["leg_target_before"] + delta.clip(-limit, limit)).clip(
            limits[:, 0], limits[:, 1]
        )
        error = float(abs(decoded - d["leg_target_after"]).max())
        if error > 1e-5:
            raise ValueError("Executed increment does not reconstruct expert target")
        raw = features(
            d["qpos_before"],
            d["qvel_before"],
            maps["leg_q"],
            maps["leg_v"],
            int(model.joint("crank_spin").qposadr[0]),
            int(model.joint("crank_spin").dofadr[0]),
            d["leg_target_before"],
        ).astype(np.float32)
        arrays.append(
            {
                "inputs": raw,
                "increments_rad": delta.astype(np.float32),
                "previous_target": d["leg_target_before"],
                "target_after": d["leg_target_after"],
                "qpos_before": d["qpos_before"],
                "qvel_before": d["qvel_before"],
                "source_index": np.full(len(raw), index),
                "global_step": np.arange(len(raw)) + start,
            }
        )
        lineage.append(
            provenance
            | {
                "source_index": index,
                "start_step": start,
                "rows": len(raw),
                "target_reconstruction_max_error_rad": error,
                "held_out": any(
                    Path(provenance["path"]).is_relative_to(folder)
                    for folder in args.held_corrections
                ),
            }
        )
    combined = {key: np.concatenate([a[key] for a in arrays]) for key in arrays[0]}
    np.savez_compressed(path, **combined)
    write(
        path.with_suffix(".json"),
        {
            "format": "road_target_increment_bc_v1",
            "rows": len(combined["inputs"]),
            "dataset_sha256": sha(path),
            "lineage": lineage,
            "environment": cfg,
            "physics_fingerprint": model_fingerprint(model),
            "step_limit_rad": limit,
            "control_dt_s": dt,
            "base_model_sha256": sha(args.base_dir / "model.pt"),
            "base_preprocessing_sha256": sha(args.base_dir / "preprocessing.json"),
            "action_representation": REPRESENTATION,
            "feature_order": bc.metadata["feature_order"],
            "validation_sources": sorted(
                set([3, 6, 9, 13, 15] + [p["source_index"] for p in lineage if p["held_out"]])
            ),
            "joint_names": bc.metadata["joint_names"],
            "command": sys.argv,
            "script_sha256": sha(Path(__file__)),
            "scope": "supervision only; complete related trajectories, not an RL replay archive",
        },
    )
    print(
        json.dumps(
            {
                "rows": len(combined["inputs"]),
                "sources": len(sources),
                "max_increment_rad": float(abs(combined["increments_rad"]).max()),
            }
        ),
        flush=True,
    )


@torch.no_grad()
def fit_metrics(actor, x, target, mask, step_limit):
    raw = actor(x[mask])
    clipped = raw.clamp(-step_limit, step_limit)
    return {
        "rows": int(mask.sum()),
        "target_mae_rad": float((clipped - target[mask]).abs().mean()),
        "raw_target_mae_rad": float((raw - target[mask]).abs().mean()),
        "clipped_output_fraction": float((raw.abs() > step_limit).float().mean()),
    }


def sampling_pools(source, global_step, train, protect_startup=False):
    if protect_startup:
        new = train & (source >= 16)
        masks = (
            train & (source == 0) & (global_step < 15),
            train & (source == 0) & (global_step >= 15),
            train & (source > 0) & (source < 16),
            new,
        )
        counts = (64, 64, 64, 64) if new.any() else (64, 64, 128, 0)
    else:
        masks = (
            train & (source == 0),
            train & (source > 0) & (source < 14),
            train & (source >= 14),
        )
        counts = (64, 128, 64) if masks[-1].any() else (64, 192, 0)
    pools = [torch.tensor(np.flatnonzero(mask)) for mask in masks]
    if any(count and not len(pool) for pool, count in zip(pools, counts, strict=True)):
        raise ValueError("Missing requested training group")
    return pools, counts


def fit(args):
    args.output.mkdir(parents=True, exist_ok=False)
    data_meta = json.loads(args.dataset.with_suffix(".json").read_text())
    if (
        data_meta["action_representation"] != REPRESENTATION
        or sha(args.dataset) != data_meta["dataset_sha256"]
    ):
        raise ValueError("Dataset action contract/hash mismatch")
    bc = PhaseActor(args.base_dir, "cpu")
    if (
        sha(args.base_dir / "model.pt") != data_meta["base_model_sha256"]
        or sha(args.base_dir / "preprocessing.json") != data_meta["base_preprocessing_sha256"]
    ):
        raise ValueError("Initialization changed")
    with np.load(args.dataset, allow_pickle=False) as data:
        x = torch.tensor(data["inputs"], dtype=torch.float32)
        target = torch.tensor(data["increments_rad"], dtype=torch.float32)
        source = data["source_index"]
        global_step = data["global_step"]
    held_sources = data_meta.get("validation_sources", [3, 6, 9, 13, 15])
    train, val = validation_split(source, held_sources)
    if args.old_data_only:
        train &= source < 14
    if args.exclude_sources_from is not None:
        train &= source < args.exclude_sources_from
    masks = {
        "training": torch.tensor(train),
        "validation": torch.tensor(val),
        "late_validation": torch.tensor(source == 15),
        "startup_training": torch.tensor((source == 0) & (global_step < 15)),
    }
    torch.manual_seed(args.seed)
    actor = DirectIncrementActor(bc.metadata)
    actor.net.load_state_dict(bc.net.state_dict())
    initial = copy.deepcopy(actor)
    initial.requires_grad_(False)
    step_limit = float(data_meta["step_limit_rad"])
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.learning_rate)
    generator = torch.Generator().manual_seed(args.seed + 1)
    group_ids, counts = sampling_pools(source, global_step, train, args.protect_startup)
    before = {name: fit_metrics(actor, x, target, mask, step_limit) for name, mask in masks.items()}
    best_score, best_step, best = (
        before["validation"]["target_mae_rad"],
        0,
        copy.deepcopy(actor.state_dict()),
    )
    torch.save(actor.state_dict(), args.output / "initial_model.pt")
    history = [{"update": 0, **before}]
    start = time.monotonic()
    with (args.output / "training.jsonl").open("x") as log:
        for step in range(1, args.updates + 1):
            ids = torch.cat(
                [
                    pool[torch.randint(len(pool), (count,), generator=generator)]
                    for pool, count in zip(group_ids, counts, strict=True)
                    if count
                ]
            )
            prediction = actor(x[ids])
            loss = ((prediction - target[ids]) / step_limit).square().mean()
            normal_ids = ids[torch.tensor(source[ids.numpy()] == 0)]
            loss = (
                loss
                + args.anchor_weight
                * ((actor(x[normal_ids]) - initial(x[normal_ids])) / step_limit).square().mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite direct-increment loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1)
            optimizer.step()
            if step % 100 == 0 or step == args.updates:
                row = {
                    "update": step,
                    **{
                        name: fit_metrics(actor, x, target, mask, step_limit)
                        for name, mask in masks.items()
                    },
                    "batch_loss": float(loss.detach()),
                }
                history.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if row["validation"]["target_mae_rad"] < best_score:
                    best_score, best_step, best = (
                        row["validation"]["target_mae_rad"],
                        step,
                        copy.deepcopy(actor.state_dict()),
                    )
    torch.save(actor.state_dict(), args.output / "last_model.pt")
    torch.save(best, args.output / "best_model.pt")
    torch.save(
        {
            "network": actor.state_dict(),
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "sampler_rng": generator.get_state(),
            "updates": args.updates,
        },
        args.output / "training_state.pt",
    )
    metadata = {
        key: bc.metadata[key]
        for key in (
            "input_mean",
            "input_scale",
            "output_mean_rad",
            "output_scale_rad",
            "feature_order",
            "joint_names",
            "crank_convention",
            "physics_fingerprint",
        )
    }
    metadata.update(
        action_representation=REPRESENTATION,
        step_limit_rad=step_limit,
        architecture=[39, 128, 128, 12],
        activation="Tanh",
        input_clip=None,
        initializer_model_sha256=data_meta["base_model_sha256"],
        scope="direct target update BC, supported road",
    )
    write(args.output / "preprocessing.json", metadata)
    write(
        args.output / "run.json",
        {
            "environment": data_meta["environment"],
            "command": sys.argv,
            "script_sha256": sha(Path(__file__)),
            "dataset": str(args.dataset),
            "dataset_sha256": sha(args.dataset),
            "base_dir": str(args.base_dir),
            "train_sources": sorted(set(source[train].tolist())),
            "validation_sources": held_sources,
            "old_data_only": args.old_data_only,
            "exclude_sources_from": args.exclude_sources_from,
            "protect_startup": args.protect_startup,
            "sampling_counts": counts,
            "seed": args.seed,
            "updates": args.updates,
            "learning_rate": args.learning_rate,
            "anchor_weight": args.anchor_weight,
            "action_representation": REPRESENTATION,
            "new_sac_updates": 0,
        },
    )
    result = {
        "before": before,
        "after": {
            name: fit_metrics(actor, x, target, mask, step_limit) for name, mask in masks.items()
        },
        "best_validation_update": best_step,
        "history": history,
        "wall_seconds": time.monotonic() - start,
        "scope": "source-group validation of updates; related trajectories and partly previously seen base sources; not task acceptance",
    }
    write(args.output / "results.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)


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
    bc = PhaseActor(args.base_dir, args.device)
    cfg = bc.environment | {"num_envs": 1, "episode_seconds": 20.0}
    built = build_rider_model(cfg)
    if built[0].neq or model_fingerprint(built[0]) != bc.metadata["physics_fingerprint"]:
        raise ValueError("Physical model changed")
    actors = {}
    source_files = [args.base_dir / "model.pt", args.base_dir / "preprocessing.json"]
    for name, folder, filename in (
        ("initial", args.new_fit, "initial_model.pt"),
        ("old", args.old_fit, "last_model.pt"),
        ("new", args.new_fit, "last_model.pt"),
    ):
        actors[name], meta = load_direct(folder, filename, args.device)
        if (
            meta["feature_order"] != bc.metadata["feature_order"]
            or meta["joint_names"] != bc.metadata["joint_names"]
            or meta["physics_fingerprint"] != bc.metadata["physics_fingerprint"]
            or meta["crank_convention"] != bc.metadata["crank_convention"]
            or meta["initializer_model_sha256"] != sha(args.base_dir / "model.pt")
            or not np.isclose(meta["step_limit_rad"], 0.05)
        ):
            raise ValueError("Direct actor feature/joint order differs")
        for key in ("input_mean", "input_scale", "output_mean_rad", "output_scale_rad"):
            expected = torch.tensor(bc.metadata[key], device=args.device, dtype=torch.float32)
            if (
                not torch.equal(getattr(actors[name], key), expected)
                or meta[key] != bc.metadata[key]
            ):
                raise ValueError("Direct actor frozen normalizer differs")
        source_files.extend([folder / filename, folder / "preprocessing.json", folder / "run.json"])
    residual = ActorPrefix().to(args.device)
    startup = ActorPrefix().to(args.device)
    for net, path in (
        (residual, args.residual / "last_policy.pt"),
        (startup, args.startup / "policy.pt"),
    ):
        state = torch.load(path, map_location=args.device, weights_only=True)
        net.load_state_dict({k[len("net.") :]: v for k, v in state.items() if k.startswith("net.")})
    startup_scale = json.loads((args.startup / "run.json").read_text())["task"][
        "residual_scale_rad"
    ]
    for folder, filename in ((args.residual, "last_policy.pt"), (args.startup, "policy.pt")):
        task = json.loads((folder / "run.json").read_text())["task"]
        if any(
            task[f"base_{key}_sha256"] != sha(args.base_dir / filename_)
            for key, filename_ in (("model", "model.pt"), ("preprocessing", "preprocessing.json"))
        ):
            raise ValueError("Residual/startup base changed")
        source_files.extend([folder / filename, folder / "run.json", folder / "preprocessing.json"])
    settings = PedalingMpcSettings(
        **json.loads((DEFAULT_OUTPUT / "planner_h32_e12_legs_only.json").read_text())
    )
    write(
        args.output / "run.json",
        {
            "environment": cfg,
            "command": sys.argv,
            "modes": args.modes,
            "repeats": args.repeats,
            "seed": args.seed,
            "script_sha256": sha(Path(__file__)),
            "old_fit": str(args.old_fit),
            "new_fit": str(args.new_fit),
            "base_dir": str(args.base_dir),
            "startup": str(args.startup),
            "residual": str(args.residual),
            "startup_steps": 15,
            "startup_scale_rad": startup_scale,
            "step_limit_rad": 0.05,
            "controller_kind": "frozen BC evaluation; fixed startup selection; no MPC or replay",
            "input_contract": "39 current raw features; original frozen normalizers, no input clipping",
            "source_sha256": {str(path): sha(path) for path in source_files},
        },
    )

    class Controller:
        def __init__(self, env, mode):
            self.env, self.mode, self.settings = env, mode, settings
            self.execution_contacts = PedalingContactMonitor(1, args.device, settings)
            self.reset_feedback()

        def reset_feedback(self):
            self.decision = {
                "direct_input_before": torch.zeros((1, 39), device=args.device),
                "raw_increment_rad": torch.zeros((1, 12), device=args.device),
                "requested_leg_target": torch.zeros((1, 12), device=args.device),
                "startup_action": torch.zeros((1, 12), device=args.device),
                "residual_action": torch.zeros((1, 12), device=args.device),
                "startup_active": torch.zeros(1, device=args.device),
                "control_step": torch.zeros(1, device=args.device),
                "decision_valid": torch.zeros(1, device=args.device),
            }

        def extra_execution_fields(self):
            return self.decision

        def check_clone_consistency(self):
            return {"applicable": False, "reason": "live learned control, no runtime planning"}

        def plan(self, **kwargs):
            env = self.env
            raw = actor_input(env, bc.metadata)
            index = int(env.length[0])
            cold = self.mode in ("base_cold", "old_cold", "new_cold")
            starting = not cold and index < 15
            source_action = torch.zeros((1, 12), device=args.device)
            residual_action = torch.zeros_like(source_action)
            if starting:
                source_action = startup(policy_observation(env, bc)).tanh()
                desired = base_target(env, bc) + startup_scale * source_action
                prediction = desired - env.leg_target
            elif self.mode == "residual_startup":
                residual_action = residual(policy_observation(env, bc)).tanh()
                desired = base_target(env, bc) + 0.05 * residual_action
                prediction = desired - env.leg_target
            else:
                key = (
                    "initial"
                    if self.mode in ("base_cold", "initial_startup")
                    else "old"
                    if self.mode in ("old_startup", "old_cold")
                    else "new"
                )
                prediction = actors[key](raw)
                desired = increment_target(env.leg_target, prediction, env.leg_limits)
            self.decision = {
                "direct_input_before": raw.clone(),
                "raw_increment_rad": prediction.clone(),
                "requested_leg_target": desired.clone(),
                "startup_action": source_action.clone(),
                "residual_action": residual_action.clone(),
                "startup_active": torch.tensor([starting], device=args.device, dtype=torch.float32),
                "control_step": torch.tensor([index], device=args.device, dtype=torch.float32),
                "decision_valid": torch.ones(1, device=args.device),
            }
            command = torch.zeros((1, 35), device=args.device)
            command[:, LEG] = normalized_joint_targets(desired, env.leg_limits)
            return command, {"controller": self.mode, "reference_labels_used": False}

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
            for mode in args.modes:
                q, ctrl, initial = build_start(built, 0)
                result = collect_attempt(
                    args.output / f"{mode}_{repeat:02d}",
                    env,
                    Controller(env, mode),
                    q,
                    ctrl,
                    {
                        "environment": cfg,
                        "phase_deg": 0.0,
                        "seed": args.seed,
                        "initialization": initial,
                        "controller": mode,
                        "reference_labels_used_in_control": False,
                    },
                    deadline=time.monotonic() + 600,
                    requested_steps=1000,
                    scene_path=scene,
                )
                rows.append({"mode": mode, "repeat": repeat, **result})
                write(
                    args.output / "results.json",
                    {
                        "episodes": rows,
                        "support_enabled": True,
                        "free_riding_success": False,
                        "repeat_scope": "same nominal zero-speed reset; not independent generalization",
                    },
                )
    print(
        json.dumps(
            [
                {
                    k: r[k]
                    for k in (
                        "mode",
                        "repeat",
                        "duration_s",
                        "net_crank_turns",
                        "qualified_demonstration",
                    )
                }
                for r in rows
            ]
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["build", "fit", "evaluate"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=DEFAULT / "target_updates.npz")
    p.add_argument(
        "--base-dir", type=Path, default=ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1"
    )
    p.add_argument("--old-fit", type=Path, default=DEFAULT / "old_data")
    p.add_argument("--new-fit", type=Path, default=DEFAULT / "new_data")
    p.add_argument(
        "--startup", type=Path, default=ROOT / "tmp/new_model_actor_warmstart_20261202/sac_continue"
    )
    p.add_argument(
        "--residual",
        type=Path,
        default=ROOT / "tmp/new_model_recovery_training_20261202/all_layers_bc",
    )
    p.add_argument("--old-data-only", action="store_true")
    p.add_argument("--corrections", type=Path, nargs="*", default=[])
    p.add_argument("--held-corrections", type=Path, nargs="*", default=[])
    p.add_argument("--exclude-sources-from", type=int)
    p.add_argument("--protect-startup", action="store_true")
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--learning-rate", type=float, default=3e-5)
    p.add_argument("--anchor-weight", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=[
            "base_cold",
            "initial_startup",
            "residual_startup",
            "old_startup",
            "new_startup",
            "new_cold",
            "old_cold",
        ],
        default=[
            "base_cold",
            "initial_startup",
            "residual_startup",
            "old_startup",
            "new_startup",
            "new_cold",
        ],
    )
    args = p.parse_args()
    args.corrections = [path.resolve() for path in args.corrections]
    args.held_corrections = [path.resolve() for path in args.held_corrections]
    for key in ("output", "dataset", "base_dir", "old_fit", "new_fit", "startup", "residual"):
        setattr(args, key, getattr(args, key).resolve())
    if (
        args.updates < 1
        or not 0 < args.learning_rate < 1
        or not 0 <= args.anchor_weight < 100
        or not 1 <= args.repeats <= 5
        or len(args.modes) != len(set(args.modes))
    ):
        p.error("Use positive bounded training budgets and distinct modes")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=2026))
    {"build": build, "fit": fit, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
