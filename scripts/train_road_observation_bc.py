"""Compare current-state leg BC observations under identical initialization and supervised batches."""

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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "tmp/new_model_observation_ablation_20261203"
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_phase_bc import PhaseActor, actor_input, make_network, sha, write
from train_road_residual_sac import ActorPrefix, base_target, policy_observation
from train_road_target_increment import (
    REPRESENTATION,
    fit_metrics,
    increment_target,
    sampling_pools,
)

VARIANTS = {"proprio39": 39, "pedal45": 45, "geometry63": 63}


def pedal_features(q, v, qids, vids):
    angles = q[..., qids]
    return torch.stack((angles.sin(), angles.cos(), v[..., vids]), -1).flatten(-2)


def geometry_features(geometry, data):
    from bicycle_sim.rl.d_contact_reward import local_vector, surface_frames

    up = data.xmat[:, geometry.frame].reshape(-1, 3, 3)[:, :, 2]
    pedal = surface_frames(geometry.rotation(data, "pedals"), up)
    position = (
        local_vector(pedal, data.geom_xpos[:, geometry.feet] - data.geom_xpos[:, geometry.pedals])
        - geometry.foot_offset
    )
    relative = pedal.transpose(-1, -2) @ geometry.rotation(data, "feet")
    error = geometry.foot_rotation.transpose(-1, -2) @ relative
    return torch.cat((position, error[..., :, 0], error[..., :, 1]), -1).flatten(-2)


def extra_names():
    pedal = [
        f"{side}_pedal_spin/{kind}"
        for side in ("left", "right")
        for kind in ("sin", "cos", "velocity_rad_s")
    ]
    geometry = [
        f"{side}_sole_in_upward_pedal/{kind}_{axis}"
        for side in ("left", "right")
        for kind in ("position_error_m", "rotation_error_column0", "rotation_error_column1")
        for axis in ("x", "y", "z")
    ]
    return pedal + geometry


class ObservationActor(torch.nn.Module):
    def __init__(self, meta):
        super().__init__()
        self.net = make_network(meta["architecture"][0], 1)
        for key in ("input_mean", "input_scale", "output_mean_rad", "output_scale_rad"):
            self.register_buffer(key, torch.tensor(meta[key], dtype=torch.float32))

    def forward(self, raw):
        return (
            self.net((raw - self.input_mean) / self.input_scale)
            * self.output_scale_rad.reshape(-1, 12)[0]
            + self.output_mean_rad.reshape(-1, 12)[0]
        )


def initialize(actor, base_net):
    with torch.no_grad():
        actor.net[0].weight.zero_()
        actor.net[0].weight[:, :39].copy_(base_net[0].weight)
        actor.net[0].bias.copy_(base_net[0].bias)
        for i in (2, 4):
            actor.net[i].load_state_dict(base_net[i].state_dict())


def supervised_pools(source, steps, train, metadata, critical_prefix_steps=0):
    pools, counts = sampling_pools(source, steps, train, True)
    if not critical_prefix_steps:
        return pools, counts
    critical = np.zeros(len(source), dtype=bool)
    for index in metadata.get("cycle_training_sources", []):
        mask = train & (source == index)
        if mask.any():
            critical |= mask & (steps < steps[mask].min() + critical_prefix_steps)
    if not critical.any() or len(pools) != 4:
        raise ValueError("Critical-prefix sampling requires admitted full-cycle training sources")
    ordinary = pools[-1][torch.tensor(~critical[pools[-1].numpy()])]
    if not len(ordinary):
        raise ValueError("Critical-prefix sampling also requires ordinary recovery rows")
    return pools[:3] + [ordinary, torch.tensor(np.flatnonzero(critical))], (64, 64, 64, 32, 32)


def load_actor(folder, filename="last_model.pt", device="cpu"):
    meta = json.loads((folder / "preprocessing.json").read_text())
    if (
        meta.get("format") != "road_observation_bc_v1"
        or meta["action_representation"] != REPRESENTATION
    ):
        raise ValueError("Observation BC metadata required")
    actor = ObservationActor(meta).to(device)
    actor.load_state_dict(torch.load(folder / filename, map_location=device, weights_only=True))
    for key in ("input_mean", "input_scale", "output_mean_rad", "output_scale_rad"):
        if not torch.equal(
            getattr(actor, key), torch.tensor(meta[key], dtype=torch.float32, device=device)
        ):
            raise ValueError("Normalizer buffers and metadata differ")
    return actor.eval(), meta


def build(args):
    import mujoco
    from bicycle_sim.rl.d_contact_reward import ContactGeometry

    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "observations.npz"
    if path.exists():
        raise FileExistsError(path)
    meta = json.loads(args.source.with_suffix(".json").read_text())
    if sha(args.source) != meta["dataset_sha256"] or meta["rows"] < 1:
        raise ValueError("Expected a nonempty checksum-verified qualified dataset")
    model, q0, _, _ = build_rider_model(meta["environment"])
    if model_fingerprint(model) != meta["physics_fingerprint"]:
        raise ValueError("Physical model differs")
    geometry = ContactGeometry(model, q0, meta["environment"]["d_contact_reward"], "cpu")
    d = mujoco.MjData(model)
    qids = [int(model.joint(s + "_pedal_spin").qposadr[0]) for s in ("left", "right")]
    vids = [int(model.joint(s + "_pedal_spin").dofadr[0]) for s in ("left", "right")]
    with np.load(args.source, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    extras = []
    for q in arrays["qpos_before"]:
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        proxy = SimpleNamespace(
            xmat=torch.tensor(d.xmat[None], dtype=torch.float32),
            geom_xpos=torch.tensor(d.geom_xpos[None], dtype=torch.float32),
        )
        extras.append(geometry_features(geometry, proxy)[0].numpy())
    pedal = pedal_features(
        torch.tensor(arrays["qpos_before"]), torch.tensor(arrays["qvel_before"]), qids, vids
    ).numpy()
    arrays["inputs"] = np.concatenate((arrays["inputs"], pedal, np.stack(extras)), -1).astype(
        np.float32
    )
    if arrays["inputs"].shape != (meta["rows"], 63) or not np.isfinite(arrays["inputs"]).all():
        raise ValueError("Nonfinite or malformed before-action features")
    np.savez_compressed(path, **arrays)
    write(
        path.with_suffix(".json"),
        meta
        | {
            "dataset_sha256": sha(path),
            "source_dataset": str(args.source),
            "source_dataset_sha256": sha(args.source),
            "feature_order": meta["feature_order"] + extra_names(),
            "pedal_qpos_ids": qids,
            "pedal_dof_ids": vids,
            "feature_geometry": "calibrated sole position error and first two columns of reference-relative rotation in actual upward pedal frame",
            "privileged_features": "geometry columns 45:63 are current simulation kinematics; real-world estimator not validated",
            "command": sys.argv,
            "script_sha256": sha(Path(__file__)),
        },
    )
    print(json.dumps({"rows": meta["rows"], "variants": VARIANTS}), flush=True)


def fit(args):
    args.output.mkdir(parents=True, exist_ok=False)
    dm = json.loads(args.dataset.with_suffix(".json").read_text())
    if sha(args.dataset) != dm["dataset_sha256"]:
        raise ValueError("Observation dataset checksum differs")
    base_dir = ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1"
    bc = PhaseActor(base_dir, "cpu")
    if (
        sha(base_dir / "model.pt") != dm["base_model_sha256"]
        or sha(base_dir / "preprocessing.json") != dm["base_preprocessing_sha256"]
    ):
        raise ValueError("Base checkpoint changed")
    with np.load(args.dataset, allow_pickle=False) as d:
        source, steps = d["source_index"], d["global_step"]
        raw, targets = d["inputs"].copy(), d["increments_rad"].copy()
    validation = np.isin(source, dm["validation_sources"])
    train = ~validation & ~np.isin(source, args.exclude_sources)
    if not train.any() or not validation.any() or (train & validation).any():
        raise ValueError("Need disjoint nonempty training and validation sources")
    floors = np.array([0.05, 0.05, 0.1] * 2 + ([0.005] * 3 + [0.05] * 6) * 2, dtype=np.float32)
    emean, escale = raw[train, 39:].mean(0), np.maximum(raw[train, 39:].std(0), floors)
    all_mean = np.concatenate((bc.metadata["input_mean"], emean)).astype(np.float32)
    all_scale = np.concatenate((bc.metadata["input_scale"], escale)).astype(np.float32)
    inherited = None
    if args.normalization_from is not None:
        inherited = json.loads((args.normalization_from / "preprocessing.json").read_text())
        width = len(inherited["input_mean"])
        if (
            inherited["feature_order"] != dm["feature_order"][:width]
            or inherited["physics_fingerprint"] != dm["physics_fingerprint"]
        ):
            raise ValueError("Inherited normalizer feature order or physics differs")
        if any(VARIANTS[variant] != width for variant in args.variants):
            raise ValueError("Selected variants must match the inherited normalizer width")
        if (
            inherited["input_mean"][:39] != bc.metadata["input_mean"]
            or inherited["input_scale"][:39] != bc.metadata["input_scale"]
        ):
            raise ValueError("Inherited proprioceptive normalizer differs from frozen base")
        all_mean[:width] = np.array(inherited["input_mean"], dtype=np.float32)
        all_scale[:width] = np.array(inherited["input_scale"], dtype=np.float32)
    fits = {}
    for variant in args.variants:
        n = VARIANTS[variant]
        folder = args.output / variant
        folder.mkdir()
        torch.manual_seed(args.seed)
        meta = {
            key: bc.metadata[key]
            for key in (
                "output_mean_rad",
                "output_scale_rad",
                "joint_names",
                "crank_convention",
                "physics_fingerprint",
            )
        }
        meta.update(
            format="road_observation_bc_v1",
            variant=variant,
            architecture=[n, 128, 128, 12],
            activation="Tanh",
            input_mean=all_mean[:n].tolist(),
            input_scale=all_scale[:n].tolist(),
            input_clip=None,
            feature_order=dm["feature_order"][:n],
            action_representation=REPRESENTATION,
            step_limit_rad=0.05,
            initializer_model_sha256=dm["base_model_sha256"],
            extra_input_normalization="inherited fixed baseline training normalizer"
            if inherited
            else "training rows only; frozen",
            privileged_geometry=n == 63,
            scope="supported-road BC observation comparison; no real-world deployment claim",
        )
        actor = ObservationActor(meta)
        initialize(actor, bc.net)
        initial = copy.deepcopy(actor).requires_grad_(False)
        x, y = torch.tensor(raw[:, :n]), torch.tensor(targets)
        masks = {
            "training": torch.tensor(train),
            "validation": torch.tensor(validation),
            "startup_training": torch.tensor((source == 0) & (steps < 15)),
            "new_recovery_validation": torch.tensor(validation & (source >= 16)),
        }
        cycle_held = [
            item["source_index"]
            for item in dm["lineage"]
            if item["source_index"] > 0 and item["rows"] >= 200 and item.get("held_out")
        ]
        if cycle_held:
            masks["full_cycle_validation"] = torch.tensor(validation & np.isin(source, cycle_held))
        optimizer = torch.optim.Adam(actor.parameters(), lr=3e-5)
        generator = torch.Generator().manual_seed(args.seed + 1)
        pools, counts = supervised_pools(source, steps, train, dm, args.critical_prefix_steps)
        sampling_hash = hashlib.sha256()
        before = {key: fit_metrics(actor, x, y, mask, 0.05) for key, mask in masks.items()}
        best_score, best_step, best = (
            before["validation"]["target_mae_rad"],
            0,
            copy.deepcopy(actor.state_dict()),
        )
        torch.save(actor.state_dict(), folder / "initial_model.pt")
        history = [{"update": 0, **before}]
        start = time.monotonic()
        with (folder / "training.jsonl").open("x") as log:
            for step in range(1, args.updates + 1):
                ids = torch.cat(
                    [
                        pool[torch.randint(len(pool), (count,), generator=generator)]
                        for pool, count in zip(pools, counts, strict=True)
                        if count
                    ]
                )
                sampling_hash.update(ids.numpy().tobytes())
                loss = ((actor(x[ids]) - y[ids]) / 0.05).square().mean()
                normal_ids = ids[torch.tensor(source[ids.numpy()] == 0)]
                loss = (
                    loss
                    + 0.05
                    * ((actor(x[normal_ids]) - initial(x[normal_ids])) / 0.05).square().mean()
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite observation BC loss")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1)
                optimizer.step()
                if step % 100 == 0 or step == args.updates:
                    row = {
                        "update": step,
                        **{
                            key: fit_metrics(actor, x, y, mask, 0.05) for key, mask in masks.items()
                        },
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
                "command": sys.argv,
                "script_sha256": sha(Path(__file__)),
                "dataset": str(args.dataset),
                "dataset_sha256": sha(args.dataset),
                "environment": dm["environment"],
                "base_dir": str(base_dir),
                "seed": args.seed,
                "updates": args.updates,
                "learning_rate": 3e-5,
                "anchor_weight": 0.05,
                "train_sources": sorted(set(source[train].tolist())),
                "validation_sources": dm["validation_sources"],
                "sampling_counts": counts,
                "sampled_ids_sha256": sampling_hash.hexdigest(),
                "zero_extra_columns_at_initialization": True,
                "parameter_count": sum(p.numel() for p in actor.parameters()),
                "new_sac_updates": 0,
                "exclude_sources": args.exclude_sources,
                "critical_prefix_steps": args.critical_prefix_steps,
                "normalization_from": str(args.normalization_from)
                if args.normalization_from
                else None,
                "normalization_source_sha256": sha(args.normalization_from / "preprocessing.json")
                if args.normalization_from
                else None,
            },
        )
        result = {
            "before": before,
            "after": {key: fit_metrics(actor, x, y, mask, 0.05) for key, mask in masks.items()},
            "best_validation_update": best_step,
            "history": history,
            "wall_seconds": time.monotonic() - start,
            "scope": "related-source supervised errors; partly previously seen old validation data; not closed-loop task acceptance",
        }
        write(folder / "results.json", result)
        fits[variant] = {key: val for key, val in result.items() if key != "history"}
        print(json.dumps({"variant": variant, **fits[variant]}), flush=True)
    write(args.output / "results.json", fits)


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
    dm = json.loads(args.dataset.with_suffix(".json").read_text())
    bc = PhaseActor(ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1", args.device)
    cfg = dm["environment"] | {"num_envs": 1, "episode_seconds": 20.0}
    built = build_rider_model(cfg)
    if built[0].neq or model_fingerprint(built[0]) != dm["physics_fingerprint"]:
        raise ValueError("Free-frame physics changed")
    actors = {}
    source_paths = [
        args.dataset,
        args.dataset.with_suffix(".json"),
        ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1/model.pt",
        ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1/preprocessing.json",
    ]
    for variant in args.variants:
        folder = args.fits / variant
        actor, meta = load_actor(folder, args.checkpoint, device=args.device)
        if (
            meta["feature_order"] != dm["feature_order"][: VARIANTS[variant]]
            or meta["physics_fingerprint"] != dm["physics_fingerprint"]
            or meta["joint_names"] != dm["joint_names"]
        ):
            raise ValueError("Model observation order/physics differs")
        actors[variant] = actor
        source_paths.extend(
            [folder / args.checkpoint, folder / "preprocessing.json", folder / "run.json"]
        )
    startup_dir = ROOT / "tmp/new_model_actor_warmstart_20261202/sac_continue"
    startup_task = json.loads((startup_dir / "run.json").read_text())["task"]
    if (
        startup_task["base_model_sha256"] != dm["base_model_sha256"]
        or startup_task["base_preprocessing_sha256"] != dm["base_preprocessing_sha256"]
    ):
        raise ValueError("Startup base differs")
    startup = ActorPrefix().to(args.device)
    state = torch.load(startup_dir / "policy.pt", map_location=args.device, weights_only=True)
    startup.load_state_dict(
        {key[4:]: value for key, value in state.items() if key.startswith("net.")}
    )
    source_paths.extend([startup_dir / "policy.pt", startup_dir / "run.json"])
    settings = PedalingMpcSettings(
        **json.loads((DEFAULT_OUTPUT / "planner_h32_e12_legs_only.json").read_text())
    )
    write(
        args.output / "run.json",
        {
            "environment": cfg,
            "command": sys.argv,
            "script_sha256": sha(Path(__file__)),
            "variants": {key: VARIANTS[key] for key in args.variants},
            "repeats": args.repeats,
            "seed": args.seed,
            "fits": str(args.fits),
            "source_sha256": {str(path): sha(path) for path in source_paths},
            "control_conditions": ["cold", "startup"],
            "startup_steps": 15,
            "startup_scale_rad": startup_task["residual_scale_rad"],
            "checkpoint": args.checkpoint,
            "observation_geometry": "current simulated kinematics; real-world estimation not validated",
            "runtime_reference_actions_or_mpc": False,
        },
    )

    class Controller:
        def __init__(self, env, variant, condition):
            self.env, self.variant, self.condition, self.settings = (
                env,
                variant,
                condition,
                settings,
            )
            self.execution_contacts = PedalingContactMonitor(1, args.device, settings)
            self.reset_feedback()

        def reset_feedback(self):
            self.decision = {
                "raw_input63": torch.zeros((1, 63), device=args.device),
                "raw_increment_rad": torch.zeros((1, 12), device=args.device),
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
                "reason": "frozen live-state BC control; no runtime planning",
            }

        def plan(self, **kwargs):
            env = self.env
            raw = torch.cat(
                (
                    actor_input(env, bc.metadata),
                    pedal_features(env.q, env.v, dm["pedal_qpos_ids"], dm["pedal_dof_ids"]),
                    geometry_features(env.contact_geometry, env.sim.data),
                ),
                -1,
            )
            index = int(env.length[0])
            active = self.condition == "startup" and index < 15
            if active:
                desired = (
                    base_target(env, bc)
                    + startup_task["residual_scale_rad"]
                    * startup(policy_observation(env, bc)).tanh()
                )
                delta = desired - env.leg_target
            else:
                delta = actors[self.variant](raw[:, : VARIANTS[self.variant]])
                desired = increment_target(env.leg_target, delta, env.leg_limits)
            self.decision = {
                "raw_input63": raw.clone(),
                "raw_increment_rad": delta.clone(),
                "requested_leg_target": desired.clone(),
                "startup_active": torch.tensor([active], device=args.device, dtype=torch.float32),
                "control_step": torch.tensor([index], device=args.device, dtype=torch.float32),
                "decision_valid": torch.ones(1, device=args.device),
            }
            command = torch.zeros((1, 35), device=args.device)
            command[:, LEG] = normalized_joint_targets(desired, env.leg_limits)
            return command, {
                "variant": self.variant,
                "condition": self.condition,
                "reference_labels_used": False,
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
            for condition in ("cold", "startup"):
                for variant in args.variants:
                    q, ctrl, initial = build_start(built, 0)
                    result = collect_attempt(
                        args.output / f"{variant}_{condition}_{repeat:02d}",
                        env,
                        Controller(env, variant, condition),
                        q,
                        ctrl,
                        {
                            "environment": cfg,
                            "phase_deg": 0.0,
                            "seed": args.seed,
                            "initialization": initial,
                            "controller": variant,
                            "condition": condition,
                            "reference_labels_used_in_control": False,
                        },
                        deadline=time.monotonic() + 600,
                        requested_steps=1000,
                        scene_path=scene,
                    )
                    rows.append(
                        {"variant": variant, "condition": condition, "repeat": repeat, **result}
                    )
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
                    key: row[key]
                    for key in (
                        "variant",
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
    p.add_argument("stage", choices=["build", "fit", "evaluate"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--source",
        type=Path,
        default=ROOT / "tmp/new_model_target_aggregation_20261203/target_updates.npz",
    )
    p.add_argument("--dataset", type=Path, default=DEFAULT / "observations.npz")
    p.add_argument("--fits", type=Path, default=DEFAULT / "fits")
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--variants", choices=list(VARIANTS), nargs="+", default=list(VARIANTS))
    p.add_argument("--exclude-sources", type=int, nargs="*", default=[])
    p.add_argument("--normalization-from", type=Path)
    p.add_argument("--critical-prefix-steps", type=int, default=0)
    p.add_argument(
        "--checkpoint", choices=["last_model.pt", "best_model.pt"], default="last_model.pt"
    )
    args = p.parse_args()
    if (
        args.updates < 1
        or not 1 <= args.repeats <= 5
        or len(args.variants) != len(set(args.variants))
        or not 0 <= args.critical_prefix_steps <= 100
    ):
        p.error("Use positive updates and 1..5 repeats")
    for key in ("output", "source", "dataset", "fits"):
        setattr(args, key, getattr(args, key).resolve())
    if args.normalization_from is not None:
        args.normalization_from = args.normalization_from.resolve()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=2026))
    {"build": build, "fit": fit, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
