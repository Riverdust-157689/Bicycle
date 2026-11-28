"""Pack one qualified supported-road episode without mixing or augmentation."""

import json
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings, accepted_clone_check
from bicycle_sim.control.supported_road_collection import qualify_road
from bicycle_sim.rl.pedaling_corrections import validate_absolute_branch
from bicycle_sim.rl.pedaling_mixed import PROTOCOL, archive, digest, read
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    meta, result = read(source / "run.json"), read(source / "results.json")
    cfg = meta["environment"]
    if (
        cfg.get("pedaling_planning_mode") != "supported_road"
        or cfg.get("transmission", {}).get("model") != "one_way_constraint_freewheel"
        or not result.get("qualified_demonstration")
        or result.get("duration_s") != 20
        or not accepted_clone_check(read(source / "clone_check.json"))
    ):
        raise ValueError("Requires the qualified 20s revised-transmission GPU road teacher")
    model, _, _, maps = build_rider_model(cfg)
    saved = mujoco.MjModel.from_binary_path(str(source / "scene.mjb"))
    if model_fingerprint(model) != model_fingerprint(saved):
        raise ValueError("Recorded teacher physics differs from current model")
    raw = archive(source / "demonstrations.npz")
    dt = model.opt.timestep * cfg["control_decimation"]
    n = len(raw["actions"])
    report = qualify_road(
        [{k: v[i] for k, v in raw.items()} for i in range(n)],
        PedalingMpcSettings(**meta["planner"]),
        cfg,
        dt,
        round(20 / dt),
    )
    if not report["qualified_demonstration"] or result.get("initial_velocity_max") != 0:
        raise ValueError("Teacher failed requalification or zero-speed start")
    check = {k: v.copy() for k, v in raw.items()}
    # A successful time-limit transition is a valid BC label, not a failure.
    if not check["truncated"][-1] or check["truncated"][:-1].any():
        raise ValueError("Expected one terminal time-limit boundary")
    check["truncated"][-1] = False
    limits = model.actuator_ctrlrange[maps["leg_act"]]
    validate_absolute_branch(check, limits, dt=dt, rate=cfg["direct_leg_target_rate_rad_s"])
    cfg = cfg | {"num_envs": 1, "d_start_phases_deg": [float(meta["phase_deg"])]}
    data = {
        "observations": raw["observations"],
        "actions": raw["actions"],
        "episode_id": np.zeros(n, dtype=np.int64),
        "source_step": np.arange(n),
        "sampling_weight": np.full(n, 1 / n, dtype=np.float64),
    }
    episode = {
        "episode_id": 0,
        "rows": n,
        "kind": "supported_road_expert",
        "label": source.name,
        "source_file": str(source / "demonstrations.npz"),
        "source_run": str(source),
        "sha256": digest(source / "demonstrations.npz"),
    }
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "episodes": [episode],
        "transitions": n,
        "episode_count": 1,
        "source_counts": {"supported_road_expert": n},
        "old_demonstrations_used": False,
        "new_training_augmentation": [],
        "validation": "none; all 20s train, training-fit diagnostics only",
        "teacher_requalification": report,
        "source_scene_sha256": digest(source / "scene.mjb"),
    }
    output.mkdir(parents=True)
    # Last compiled XML is the checked current model, not loaded from old data.
    mujoco.mj_saveLastXML(str(output / "scene.xml"), model)
    np.savez_compressed(output / "labels.npz", **data)
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = {
        "protocol": PROTOCOL,
        "leg_limits_rad": limits.tolist(),
        "dt": dt,
        "labels_sha256": digest(output / "labels.npz"),
        "scene_sha256": digest(output / "scene.xml"),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return metadata
