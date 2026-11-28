"""Mix verified raw D experts, with absolute labels and exact-copy deduplication."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings, accepted_clone_check
from bicycle_sim.control.pedaling_startup import PROTOCOL as STARTUP_PROTOCOL
from bicycle_sim.control.pedaling_startup import load_startup_dataset, qualify_startup
from bicycle_sim.rl.pedaling_corrections import (
    load_correction_branches,
    physical_config,
    validate_absolute_branch,
)
from bicycle_sim.rl.pedaling_il import load_demonstrations
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

PROTOCOL = "all_qualified_pedaling_experts_v1"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archive(path):
    with np.load(path, allow_pickle=False) as a:
        return {key: a[key].copy() for key in a.files}


def deduplicate_episodes(episodes):
    """Remove exact overlaps between episodes; keep repeats within each episode.

    Saved source step numbers expose any removed overlaps. This is a single-step
    BC dataset; future temporal policies should use the contiguous raw sources.
    """
    seen, kept, records = set(), [], []
    for episode in episodes:
        x = np.asarray(episode["observations"], dtype=np.float32)
        y = np.asarray(episode["actions"], dtype=np.float32)
        if x.shape != (len(y), 207) or y.shape != (len(y), 35) or not len(y):
            raise ValueError("Expected nonempty 207-observation / 35-action expert episode")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(abs(y) > 1 + 1e-6):
            raise ValueError("Nonfinite or out-of-range expert labels")
        hashes = [hashlib.sha256(np.r_[a, b].tobytes()).digest() for a, b in zip(x, y)]
        ids = np.asarray([i for i, key in enumerate(hashes) if key not in seen], dtype=np.int64)
        seen.update(hashes)
        record = {k: v for k, v in episode.items() if k not in ("observations", "actions")}
        record.update(rows_before_dedup=len(y), rows=len(ids), duplicate_rows=len(y) - len(ids))
        if len(ids):
            record["episode_id"] = len(kept)
            kept.append(
                {
                    "observations": x[ids],
                    "actions": y[ids],
                    "episode_id": np.full(len(ids), len(kept), dtype=np.int64),
                    "source_step": ids,
                }
            )
        records.append(record)
    if not kept:
        raise ValueError("No eligible expert rows")
    arrays = {key: np.concatenate([e[key] for e in kept]) for key in kept[0]}
    arrays["sampling_weight"] = np.full(
        len(arrays["actions"]), 1 / len(arrays["actions"]), dtype=np.float64
    )
    return arrays, records


def _compatible(cfg, expected):
    if physical_config(cfg) != physical_config(expected):
        raise ValueError("Expert physical/control configuration differs from target environment")


def _absolute_startup(root, entry, cfg, manifest):
    """Archived completed startups can be useful with their real target history."""
    path = (root / entry["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Archived source escapes collection")
    if (
        digest(path / "transitions.npz") != entry["sha256"]
        or digest(path / "start_state.npz") != entry["start_state_sha256"]
    ):
        raise ValueError("Archived startup checksum changed")
    if not accepted_clone_check(read(path / "clone_check.json")):
        raise ValueError("Archived startup lacks a verified clone")
    raw = archive(path / "transitions.npz")
    labels = validate_absolute_branch(
        raw,
        np.asarray(manifest["leg_limits_rad"]),
        dt=manifest["dt"],
        rate=cfg["direct_leg_target_rate_rad_s"],
    )
    report = qualify_startup(
        [{k: v[i] for k, v in raw.items()} for i in range(len(raw["actions"]))],
        PedalingMpcSettings(**read(root / "run.json")["planner"]),
        manifest["dt"],
        "gpu",
    )
    if not report["qualified_demonstration"]:
        raise ValueError("Archived startup failed physical requalification")
    # Do not rewrite its real nonzero arm/waist history to a nominal reset.
    start = archive(path / "start_state.npz")
    if not np.allclose(start["observation"][0], raw["observations"][0], atol=2e-5, rtol=0):
        raise ValueError("Archived startup observation differs from its snapshot")
    return labels


def prepare_mixed_dataset(source_root, output, cfg):
    from bicycle_sim.cli.curate_pedaling_dataset import verify_branch

    source_root, output = Path(source_root).resolve(), Path(output)
    if output.exists():
        raise ValueError("Use a new dataset output directory")
    cfg = cfg | {"num_envs": 1}
    model, _, _, maps = build_rider_model(cfg)
    limits = model.actuator_ctrlrange[maps["leg_act"]]
    dt = model.opt.timestep * cfg["control_decimation"]
    episodes, excluded = [], []
    scene = None

    def add(data, *, kind, label, source_file, run):
        nonlocal scene
        episodes.append(
            {
                "observations": data["observations"],
                "actions": data["actions"],
                "kind": kind,
                "label": label,
                "source_file": str(source_file.resolve()),
                "sha256": digest(source_file),
                "source_run": str(run),
            }
        )
        if scene is None and (source_file.parent / "scene.xml").is_file():
            scene = source_file.parent / "scene.xml"

    candidates = sorted({*source_root.glob("*/run.json"), *source_root.glob("*/data/run.json")})
    for metadata_path in candidates:
        root, meta = metadata_path.parent, read(metadata_path)
        controller = meta.get("controller")
        if controller == "cem_sampling_mpc" and (root / "demonstrations.npz").is_file():
            result = read(root / "results.json")
            if meta.get("backend") != "mjlab/MuJoCo-Warp" or not result.get(
                "qualified_transitions", 0
            ):
                excluded.append({"source": str(root), "reason": "not_a_qualified_GPU_teacher"})
                continue
            data, converted_cfg, _, _ = load_demonstrations(root)
            _compatible(converted_cfg, cfg)
            for episode_id in np.unique(data["episode_id"]):
                mask = data["episode_id"] == episode_id
                add(
                    {k: data[k][mask] for k in ("observations", "actions")},
                    kind="legacy_teacher",
                    label=f"{root.name}/episode{int(episode_id)}",
                    source_file=root / "demonstrations.npz",
                    run=root,
                )
        elif controller == "mpc_absolute_correction_collection":
            result = read(root / "results.json") if (root / "results.json").is_file() else {}
            if (
                meta.get("backend") != "gpu"
                or not result.get("finished")
                or not any(
                    b.get("teacher", {}).get("accepted_correction")
                    for b in result.get("branches", [])
                )
            ):
                excluded.append(
                    {"source": str(root), "reason": "no_complete_accepted_GPU_corrections"}
                )
                continue
            branches, provenance = load_correction_branches([root], cfg)
            for data, entry in zip(branches, provenance):
                add(
                    data,
                    kind="correction",
                    label=f"{root.name}/{entry['branch']}",
                    source_file=root / entry["branch"] / "teacher/transitions.npz",
                    run=root,
                )
        elif meta.get("fresh_dataset") and (root / "manifest.json").is_file():
            manifest = read(root / "manifest.json")
            if meta.get("backend") != "mjlab/MuJoCo-Warp":
                continue
            _compatible(meta["environment"], cfg)
            for entry in manifest["branches"]:
                if not entry["report"]["qualified_demonstration"]:
                    excluded.append(
                        {
                            "source": str(root / entry["path"]),
                            "reason": "rejected_or_interrupted_fresh_branch",
                        }
                    )
                    continue
                _, labels = verify_branch(root, entry, meta, manifest)
                add(
                    labels,
                    kind="fresh_" + entry["category"],
                    label=f"{root.name}/{entry['path']}",
                    source_file=root / entry["path"] / "transitions.npz",
                    run=root,
                )
        elif meta.get("protocol") == STARTUP_PROTOCOL and (root / "manifest.json").is_file():
            _compatible(meta["environment"], cfg)
            manifest = read(root / "manifest.json")
            arrays, _, audit = load_startup_dataset(root, completed_only=True)
            for entry in audit["phases"]:
                phase = entry["phase_deg"]
                mask = arrays["episode_id"] == phase // 60
                branch = next(b for b in manifest["branches"] if b["phase_deg"] == phase)
                add(
                    {k: arrays[k][mask] for k in ("observations", "actions")},
                    kind="six_phase_startup",
                    label=f"{root.parent.name}/{branch['path']}",
                    source_file=root / branch["path"] / "transitions.npz",
                    run=root,
                )
            for entry in manifest.get("failed_attempts", []):
                if not entry.get("report", {}).get("qualified_demonstration"):
                    excluded.append(
                        {
                            "source": str(root / entry["path"]),
                            "reason": "archived_incomplete_or_failed",
                        }
                    )
                    continue
                data = _absolute_startup(root, entry, cfg, manifest)
                add(
                    data,
                    kind="archived_qualified_startup",
                    label=f"{root.parent.name}/{entry['path']}",
                    source_file=root / entry["path"] / "transitions.npz",
                    run=root,
                )
    arrays, records = deduplicate_episodes(episodes)
    active = [r for r in records if r["rows"]]
    counts = Counter()
    for r in active:
        counts[r["kind"]] += r["rows"]
    for r in active:
        r["sampling_fraction"] = r["rows"] / len(arrays["actions"])
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "sampling": "uniform_deduplicated_transitions_with_replacement",
        "old_demonstrations_used": True,
        "former_validation_episodes_used": True,
        "new_training_augmentation": [],
        "episode_count": len(active),
        "transitions": len(arrays["actions"]),
        "source_counts": dict(counts),
        "rows_before_dedup": sum(r["rows_before_dedup"] for r in records),
        "duplicates_removed": sum(r["duplicate_rows"] for r in records),
        "episodes": active,
        "excluded": excluded,
        "validation": "none; all eligible historical validation episodes now used for gradients",
        "sequence_contract": "single-step BC; source_step preserves gaps after dedup; use raw sources for temporal policies",
    }
    json.dumps(metadata, allow_nan=False)
    if scene is None:
        raise ValueError("No source scene available")
    # One canonical model is used for all data; never mix road/stand/action variants.
    source_model = mujoco.MjModel.from_xml_path(str(scene))
    if (source_model.nq, source_model.nv, source_model.nu) != (model.nq, model.nv, model.nu):
        raise ValueError("Source scene dimensions differ")
    if model_fingerprint(source_model) != model_fingerprint(model):
        raise ValueError("Source scene physical model differs")
    output.mkdir(parents=True)
    shutil.copyfile(scene, output / "scene.xml")
    np.savez_compressed(output / "labels.npz", **arrays)
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "leg_limits_rad": limits.tolist(),
                "dt": dt,
                "labels_sha256": digest(output / "labels.npz"),
                "scene_sha256": digest(output / "scene.xml"),
            },
            indent=2,
        )
        + "\n"
    )
    return metadata


def load_mixed_dataset(root):
    root = Path(root)
    meta, manifest = read(root / "run.json"), read(root / "manifest.json")
    if meta.get("protocol") != PROTOCOL or manifest.get("protocol") != PROTOCOL:
        raise ValueError("Not a mixed expert dataset")
    if (
        digest(root / "labels.npz") != manifest["labels_sha256"]
        or digest(root / "scene.xml") != manifest["scene_sha256"]
    ):
        raise ValueError("Packed dataset checksum changed")
    for source in meta["episodes"]:
        if digest(source["source_file"]) != source["sha256"]:
            raise ValueError("Raw expert source changed since mixing")
    arrays = archive(root / "labels.npz")
    n = len(arrays["actions"])
    if (
        n != meta["transitions"]
        or arrays["observations"].shape != (n, 207)
        or arrays["actions"].shape != (n, 35)
    ):
        raise ValueError("Packed label dimensions/count differ")
    if not all(
        np.isfinite(arrays[k]).all() for k in ("observations", "actions", "sampling_weight")
    ) or np.any(abs(arrays["actions"]) > 1 + 1e-6):
        raise ValueError("Invalid mixed labels")
    if not np.allclose(arrays["sampling_weight"], 1 / n, rtol=1e-12, atol=0):
        raise ValueError("Mixed dataset must use uniform transition sampling")
    expected_ids = [item["episode_id"] for item in meta["episodes"]]
    if (
        arrays["episode_id"].shape != (n,)
        or arrays["source_step"].shape != (n,)
        or len(expected_ids) != len(set(expected_ids))
        or set(np.unique(arrays["episode_id"])) != set(expected_ids)
    ):
        raise ValueError("Mixed episode identities or source steps differ")
    for item in meta["episodes"]:
        if int(np.sum(arrays["episode_id"] == item["episode_id"])) != item["rows"]:
            raise ValueError("Mixed episode/source count differs")
    return arrays, meta["environment"], meta


def split_mixed_validation(arrays, audit, validation_ids=None):
    """Hold out complete historical validation episodes, not neighboring rows."""
    episodes = audit["episodes"]
    if validation_ids is None:
        validation_ids = []
        for item in episodes:
            held_out = item.get("original_split") == "validation"
            source = Path(item["source_run"])
            if item["kind"] == "legacy_teacher" and source.name == "d_pedaling_cem_v3r1_h64_seed42":
                held_out = True  # Original separate five-second teacher validation.
            elif item["kind"].startswith("fresh_"):
                manifest_path = source / "manifest.json"
                if manifest_path.is_file():
                    relative = str(Path(item["source_file"]).parent.relative_to(source))
                    held_out |= any(
                        b["path"] == relative and b["split"] == "validation"
                        for b in read(manifest_path)["branches"]
                    )
            if held_out:
                validation_ids.append(item["episode_id"])
        if not validation_ids:
            raise ValueError(
                "No historical validation episodes found; specify IDs or --no-validation"
            )
    requested = set(validation_ids)
    available = {e["episode_id"] for e in episodes}
    if requested - available or len(requested) != len(validation_ids):
        raise ValueError("Unknown or duplicate validation episode IDs")
    mask = np.isin(arrays["episode_id"], list(requested))
    if mask.all():
        raise ValueError("Validation cannot consume every training episode")

    def subset(selected):
        out = {k: v[selected].copy() for k, v in arrays.items()}
        out["sampling_weight"] = np.full(
            int(selected.sum()), 1 / int(selected.sum()), dtype=np.float64
        )
        return out

    training = subset(~mask)
    validation = subset(mask) if mask.any() else None
    train_episodes = [e for e in episodes if e["episode_id"] not in requested]
    val_episodes = [e for e in episodes if e["episode_id"] in requested]
    counts = Counter()
    for e in train_episodes:
        counts[e["kind"]] += e["rows"]
    training_audit = {
        **audit,
        "transitions": len(training["actions"]),
        "episode_count": len(train_episodes),
        "episodes": train_episodes,
        "source_counts": dict(counts),
        "former_validation_episodes_used": not bool(requested),
    }
    # Do not mutate the packed source audit or its pre-split fractions.
    training_audit["episodes"] = [
        {**e, "sampling_fraction": e["rows"] / len(training["actions"])} for e in train_episodes
    ]
    split = {
        "kind": (
            "complete historical validation episodes; related fixed-reset/phase families"
            if requested
            else "none; all packed transitions used for gradients"
        ),
        "training_transitions": len(training["actions"]),
        "validation_transitions": int(mask.sum()),
        "training_episode_ids": sorted(available - requested),
        "validation_episode_ids": sorted(requested),
        "validation_sources": [
            {k: e[k] for k in ("episode_id", "label", "rows")} for e in val_episodes
        ],
        "packed_transitions": audit["transitions"],
        "normalization_uses_training_only": True,
        "not_independent_generalization_test": True,
    }
    training_audit["split"] = split
    training_audit["validation"] = split["kind"]
    return training, validation, training_audit, split
