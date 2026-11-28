"""Short full-state recovery labels for experiment A only; not full riding demos."""

import json
import math
from pathlib import Path

import numpy as np

from bicycle_sim.rl.pedaling_mixed import PROTOCOL, archive, digest, load_mixed_dataset


def qualify(rows, dt, requested_steps, error=None):
    n = len(rows)
    delta = np.array([r["crank_after_rad"] - r["crank_before_rad"] for r in rows])
    turns = float(delta.sum() / (2 * math.pi))
    tail = rows[-max(1, round(0.5 / dt)) :]
    gates = {
        "complete": n == requested_steps and error is None,
        "safe": n > 0
        and not any(
            r["terminated"] or r["truncated"] or r["contact_constraint_failure"] for r in rows
        ),
        "zero_motor": n > 0 and max(abs(r["motor_torque_Nm"]) for r in rows) < 1e-6,
        "duration": n * dt >= 2 - 1e-6,
        "net_progress": turns >= 0.1,
        "limited_reverse": float(-delta.clip(max=0).sum() / (2 * math.pi)) <= 0.05,
        "finishes_moving": bool(tail) and np.mean([r["crank_speed_rad_s"] for r in tail]) >= 0.5,
        "correct_foot_load": n > 0
        and bool(np.all(np.mean([r["correct_foot_loaded_fraction"] for r in rows], axis=0) >= 0.8)),
        "opposed_grasp": n > 0
        and bool(
            np.all(np.mean([r["hand_opposed_substep_fraction"] for r in rows], axis=0) >= 0.95)
        ),
        "hand_regions": n > 0
        and np.mean([np.all(r["hand_region"] >= 1 - 1e-6) for r in rows]) >= 0.95,
    }
    return {
        "accepted_correction": bool(all(gates.values())),
        "failed_gates": [k for k, v in gates.items() if not v],
        "net_crank_turns": turns,
        "duration_s": n * dt,
        "executed_steps": n,
        "error": error,
        "protocol": "road_short_recovery_v1",
        "full_riding_demonstration": False,
        "contact_work_statistics": False,
        "contact_work_reward": False,
    }


def pack(root, original, output):
    """Keep original A labels and accepted MPC labels, never the actor's commands."""
    from bicycle_sim.control.pedaling_mpc import accepted_clone_check
    from bicycle_sim.rl.pedaling_corrections import physical_config, validate_absolute_branch

    root, original, output = Path(root), Path(original), Path(output)
    meta = json.loads((root / "run.json").read_text())
    if meta.get("backend") != "gpu":
        raise ValueError("Only actual GPU correction collection may provide training labels")
    arrays, cfg, audit = load_mixed_dataset(original)
    if physical_config(cfg) != physical_config(meta["environment"]):
        raise ValueError("Correction and original physical/control configuration differ")
    if len(audit["episodes"]) != 1 or len(arrays["actions"]) != 1000:
        raise ValueError("Expected one original road teacher")
    manifest = json.loads((original / "manifest.json").read_text())
    settings = json.loads((root / "manifest.json").read_text())
    if not settings.get("finished") or settings.get("error"):
        raise ValueError(
            "Collection did not finish cleanly; do not silently train on a partial collection"
        )
    chunks = [{k: v.copy() for k, v in arrays.items()}]
    chunks[0]["valid_anchor"] = np.ones(len(arrays["actions"]), bool)
    episodes = list(audit["episodes"])
    for entry in settings["branches"]:
        folder = root / entry["path"]
        report = json.loads((folder / "results.json").read_text())
        if not report["accepted_correction"]:
            continue
        if (
            not json.loads((folder / "restore_check.json").read_text())[
                "integration_state_max_error"
            ]
            == 0
        ):
            raise ValueError("Correction snapshot restore failed")
        if not accepted_clone_check(json.loads((folder / "clone_check.json").read_text())):
            raise ValueError("Correction lacks verified clone state copies")
        if (
            entry.get("start_state_sha256") is not None
            and digest(folder / "start_state.npz") != entry["start_state_sha256"]
        ):
            raise ValueError("Correction initial snapshot changed")
        if (
            entry.get("transitions_sha256") is not None
            and digest(folder / "transitions.npz") != entry["transitions_sha256"]
        ):
            raise ValueError("Correction labels changed")
        raw = archive(folder / "transitions.npz")
        if (folder / "start_state.npz").exists():
            state = archive(folder / "start_state.npz")
            if not np.allclose(raw["observations"][0], state["observation"][0], atol=2e-5, rtol=0):
                raise ValueError("Correction observation differs from full boundary")
        rows = [{k: v[i] for k, v in raw.items()} for i in range(len(raw["actions"]))]
        if not qualify(rows, manifest["dt"], entry["requested_steps"])["accepted_correction"]:
            raise ValueError("Saved correction failed requalification")
        validate_absolute_branch(
            raw,
            np.asarray(manifest["leg_limits_rad"]),
            dt=manifest["dt"],
            rate=cfg["direct_leg_target_rate_rad_s"],
        )
        n = len(raw["actions"])
        eid = len(episodes)
        chunk = {
            "observations": raw["observations"],
            "actions": raw["actions"],
            "episode_id": np.full(n, eid, dtype=np.int64),
            "source_step": np.arange(n),
            "sampling_weight": np.ones(n),
            "valid_anchor": np.r_[False, np.ones(n - 1, bool)],
        }
        # Exclude the first correction anchor: its missing previous observation
        # must not be replaced with a fabricated repeated cold-start history.
        chunks.append(chunk)
        episodes.append(
            {
                "episode_id": eid,
                "kind": "road_mpc_correction",
                "label": entry["path"],
                "source_run": str(root.resolve()),
                "source_file": str((folder / "transitions.npz").resolve()),
                "sha256": digest(folder / "transitions.npz"),
                "rows": n,
            }
        )
    if len(chunks) == 1:
        raise ValueError("No accepted corrections; original data were not repacked")
    combined = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    combined["sampling_weight"][:] = 1 / len(combined["actions"])
    output.mkdir(parents=True, exist_ok=False)
    import shutil

    shutil.copyfile(original / "scene.xml", output / "scene.xml")
    np.savez_compressed(output / "labels.npz", **combined)
    newmeta = {
        **audit,
        "episodes": episodes,
        "episode_count": len(episodes),
        "transitions": len(combined["actions"]),
        "correction_collection": str(root.resolve()),
        "sampling": "80% original expert windows, 20% accepted MPC correction windows",
        "source_counts": {"original": 1000, "correction": len(combined["actions"]) - 1000},
        "acceleration_weighting": False,
        "policy_source": "experiment A only",
    }
    (output / "run.json").write_text(json.dumps(newmeta, indent=2) + "\n")
    (output / "manifest.json").write_text(
        json.dumps(
            {
                **manifest,
                "protocol": PROTOCOL,
                "labels_sha256": digest(output / "labels.npz"),
                "scene_sha256": digest(output / "scene.xml"),
            },
            indent=2,
        )
        + "\n"
    )
    return newmeta


def accumulate(datasets, output):
    """Union accepted A corrections across rounds, original teacher exactly once."""
    import shutil

    from bicycle_sim.rl.pedaling_corrections import physical_config

    output = Path(output)
    chunks = []
    episodes = []
    seen = set()
    base = None
    cfg = None
    for root in map(Path, datasets):
        data, current, audit = load_mixed_dataset(root)
        if cfg is None:
            cfg = current
            base = root
            metadata = audit
        if physical_config(current) != physical_config(cfg):
            raise ValueError("Round physics differ")
        for item in audit["episodes"]:
            mask = data["episode_id"] == item["episode_id"]
            if item["episode_id"] == 0:
                if chunks:
                    if not all(
                        np.array_equal(data[k][mask], chunks[0][k])
                        for k in ("observations", "actions")
                    ):
                        raise ValueError("Original teacher changed between rounds")
                    continue
            elif item["kind"] != "road_mpc_correction":
                raise ValueError("Only A road corrections allowed")
            key = (item["source_file"], item["sha256"])
            if key in seen:
                continue
            seen.add(key)
            n = int(mask.sum())
            eid = len(episodes)
            chunk = {k: data[k][mask].copy() for k in ("observations", "actions", "source_step")}
            chunk.update(
                episode_id=np.full(n, eid, dtype=np.int64),
                sampling_weight=np.ones(n),
                valid_anchor=data["valid_anchor"][mask].copy()
                if "valid_anchor" in data
                else np.ones(n, bool),
            )
            chunks.append(chunk)
            episodes.append({**item, "episode_id": eid})
    arrays = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    arrays["sampling_weight"][:] = 1 / len(arrays["actions"])
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(base / "scene.xml", output / "scene.xml")
    np.savez_compressed(output / "labels.npz", **arrays)
    (output / "run.json").write_text(
        json.dumps(
            {
                **metadata,
                "episodes": episodes,
                "episode_count": len(episodes),
                "transitions": len(arrays["actions"]),
                "policy_source": "experiment A only",
                "acceleration_weighting": False,
                "accumulated_datasets": [str(Path(p).resolve()) for p in datasets],
                "source_counts": {
                    "original": len(chunks[0]["actions"]),
                    "correction": len(arrays["actions"]) - len(chunks[0]["actions"]),
                },
            },
            indent=2,
        )
        + "\n"
    )
    manifest = json.loads((base / "manifest.json").read_text())
    (output / "manifest.json").write_text(
        json.dumps(
            {
                **manifest,
                "labels_sha256": digest(output / "labels.npz"),
                "scene_sha256": digest(output / "scene.xml"),
            },
            indent=2,
        )
        + "\n"
    )
    return len(episodes) - 1
