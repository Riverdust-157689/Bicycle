"""Read-only audit and export of the verified subset of a paused fresh dataset."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bicycle_sim.control.pedaling_dataset import qualify_fresh
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.control.pedaling_snapshot import configuration_digest
from bicycle_sim.rl.pedaling_corrections import validate_absolute_branch
from bicycle_sim.rl.pedaling_il import observation_slices


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k].copy() for k in a.files}


def verify_branch(source, entry, meta, manifest):
    branch = (source / entry["path"]).resolve()
    if not branch.is_relative_to(source.resolve()):
        raise ValueError("Branch escapes source")
    if digest(branch / "transitions.npz") != entry["sha256"]:
        raise ValueError("Transition checksum mismatch")
    if digest(branch / "start_state.npz") != entry["start_state_sha256"]:
        raise ValueError("Start snapshot checksum mismatch")
    if not read(branch / "clone_check.json").get("passed"):
        raise ValueError("Clone check not passed")
    report = read(branch / "results.json")
    if not report["qualified_demonstration"]:
        raise ValueError("Branch report disagrees with manifest")
    data = archive(branch / "transitions.npz")
    labels = validate_absolute_branch(
        data,
        np.array(manifest["leg_limits_rad"]),
        dt=manifest["dt"],
        rate=meta["environment"]["direct_leg_target_rate_rad_s"],
    )
    recheck = qualify_fresh(
        [{k: v[i] for k, v in data.items()} for i in range(len(data["actions"]))],
        PedalingMpcSettings(**manifest["planner"]),
        manifest["dt"],
        "gpu",
        min_turns=manifest["min_turns"],
    )
    if not recheck["qualified_demonstration"]:
        raise ValueError(f"Requalification failed: {recheck['failed_gates']}")
    start, stop = archive(branch / "start_state.npz"), archive(branch / "stopped_state.npz")
    for snapshot in [start, stop]:
        if snapshot["backend"].item() != "gpu" or snapshot[
            "configuration_digest"
        ].item() != configuration_digest(meta["environment"]):
            raise ValueError("Snapshot backend/configuration mismatch")
        if not np.isfinite(snapshot["integration_state"]).all():
            raise ValueError("Nonfinite snapshot")
    if start["model_fingerprint"].item() != stop["model_fingerprint"].item():
        raise ValueError("Snapshot models differ")
    for snapshot, observation, target in [
        (start, data["observations"][0], data["leg_target_before"][0]),
        (stop, data["next_observations"][-1], data["leg_target_after"][-1]),
    ]:
        np.testing.assert_allclose(snapshot["observation"][0], observation, atol=2e-5, rtol=0)
        np.testing.assert_array_equal(snapshot["controller_leg_target"][0], target)
        np.testing.assert_array_equal(
            snapshot["controller_previous"][0], observation[observation_slices()["previous"]]
        )
    track = archive(branch / "trajectory.npz")
    if len(track["qpos"]) != len(data["actions"]) + 1:
        raise ValueError("Frame/transition lengths differ")
    np.testing.assert_allclose(track["action"][1:], data["actions"], atol=5e-6, rtol=0)
    return data, labels


def branch_stats(path, dt):
    if not (path / "transitions.npz").exists():
        return {"rows": 0, "duration_s": 0.0}
    d = archive(path / "transitions.npz")
    speed = d["observations"][:, 99] * 15
    phase = np.degrees(d["crank_before_rad"]) % 360
    return {
        "rows": len(speed),
        "duration_s": len(speed) * dt,
        "initial_speed_rad_s": float(speed[0]),
        "initial_phase_deg": float(phase[0]),
        "speed_min_rad_s": float(speed.min()),
        "speed_max_rad_s": float(speed.max()),
        "low_speed_rows": int((abs(speed) <= 1).sum()),
        "negative_speed_rows": int((speed < 0).sum()),
        "max_foot_error_cm": (100 * d["max_foot_position_error_m"].max(0)).tolist(),
        "phase_45deg_bins": np.histogram(phase, np.arange(0, 361, 45))[0].tolist(),
    }


def curate(source, output):
    source = Path(source).resolve()
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new curation output directory")
    manifest_hash = digest(source / "manifest.json")
    manifest, meta = read(source / "manifest.json"), read(source / "run.json")
    if (
        not manifest.get("fresh_dataset")
        or manifest.get("old_demonstrations_used") is not False
        or meta.get("backend") != "mjlab/MuJoCo-Warp"
    ):
        raise ValueError("Requires a fresh GPU collection")
    families = {
        s: {b["family"] for b in manifest["branches"] if b["split"] == s}
        for s in ["train", "validation"]
    }
    if families["train"] & families["validation"]:
        raise ValueError("Root-family leakage")
    indexed = {b["path"]: b for b in manifest["branches"]}
    accepted = []
    for b in manifest["branches"]:
        if not b["report"]["qualified_demonstration"]:
            continue
        data, labels = verify_branch(source, b, meta, manifest)
        accepted.append({"entry": b, "data": data, "labels": labels})
    inventory = []
    for f in sorted(source.glob("start*/*/results.json")):
        path = f.parent
        rel = str(path.relative_to(source))
        result = read(f)
        if rel.endswith("_preparation"):
            status = "preparation_only"
        elif rel not in indexed:
            status = "interrupted_unindexed"
        elif indexed[rel]["report"]["qualified_demonstration"]:
            status = "verified_expert"
        elif (path / "clone_check.json").exists() and not read(path / "clone_check.json").get(
            "passed"
        ):
            status = "clone_check_rejected"
        else:
            status = "quality_rejected"
        stats = (
            branch_stats(path, manifest["dt"])
            if status != "preparation_only"
            else {"rows": 0, "duration_s": None}
        )
        inventory.append(
            {
                "path": rel,
                "status": status,
                **stats,
                "error": result.get("error"),
                "failed_gates": result.get("failed_gates", []),
                "post_recovery_net_turns": result.get("post_recovery_net_turns"),
                "target_reached": result.get("target_reached"),
                "primary_reason": result.get("error")
                if status == "clone_check_rejected"
                else status,
            }
        )
    if digest(source / "manifest.json") != manifest_hash:
        raise ValueError("Source changed during curation")
    output.mkdir(parents=True)
    export_info = {}
    for split in ["train", "validation"]:
        chosen = [(i, c) for i, c in enumerate(accepted) if c["entry"]["split"] == split]
        for kind in ["all_accepted", "startup_only"]:
            selected = [
                (i, c)
                for i, c in chosen
                if kind != "startup_only" or c["entry"]["category"] == "startup"
            ]
            if not selected:
                continue
            cats = {c["entry"]["category"] for _, c in selected}
            arrays = {
                k: []
                for k in [
                    "observations",
                    "actions",
                    "sampling_weight",
                    "equal_branch_weight",
                    "branch_index",
                ]
            }
            intervals = []
            offset = 0
            for i, c in selected:
                b = c["entry"]
                n = len(c["labels"]["actions"])
                mass = (
                    manifest["category_weights"][b["category"]]
                    / sum(manifest["category_weights"][k] for k in cats)
                    / sum(v["entry"]["category"] == b["category"] for _, v in selected)
                )
                for k in ["observations", "actions"]:
                    arrays[k].append(c["labels"][k])
                arrays["sampling_weight"].append(np.full(n, mass / n))
                arrays["equal_branch_weight"].append(np.full(n, 1 / len(selected) / n))
                arrays["branch_index"].append(np.full(n, i, np.int32))
                intervals.append(
                    {
                        "id": b["id"],
                        "branch_index": i,
                        "row_start": offset,
                        "row_end_exclusive": offset + n,
                        "category": b["category"],
                        "family": b["family"],
                        "sampling_mass": mass,
                    }
                )
                offset += n
            filename = (
                f"{split}_labels.npz" if kind == "all_accepted" else f"startup_{split}_labels.npz"
            )
            np.savez_compressed(
                output / filename, **{k: np.concatenate(v) for k, v in arrays.items()}
            )
            export_info[filename] = {
                "rows": offset,
                "sha256": digest(output / filename),
                "row_intervals": intervals,
                "weight_policy": "original planned category masses, renormalized to present categories; equal branch mass within category",
            }
    preparations = []
    for f in sorted(source.glob("start*/*_preparation/trajectory.npz")):
        d = archive(f)
        preparations.append(
            {
                "path": str(f.parent.relative_to(source)),
                "steps": len(d["time_s"]) - 1,
                "start_speed_rad_s": float(d["crank_speed_rad_s"][0]),
                "end_speed_rad_s": float(d["crank_speed_rad_s"][-1]),
            }
        )
    counts = dict(Counter(x["status"] for x in inventory))
    stats = [
        {
            "id": c["entry"]["id"],
            "split": c["entry"]["split"],
            **branch_stats(source / c["entry"]["path"], manifest["dt"]),
            "source_transition_sha256": c["entry"]["sha256"],
            "source_start_sha256": c["entry"]["start_state_sha256"],
        }
        for c in accepted
    ]
    roots = {
        split: sorted({c["entry"]["family"] for c in accepted if c["entry"]["split"] == split})
        for split in ["train", "validation"]
    }
    phases = sorted(
        {
            round(s["initial_phase_deg"], 3)
            for s, c in zip(stats, accepted)
            if c["entry"]["category"] == "startup"
        }
    )
    missing = sorted(
        set(manifest.get("requested_branch_ids", [])) - {c["entry"]["id"] for c in accepted}
    )
    full = bool(manifest.get("requested_branch_ids")) and not missing
    masses = {}
    for split in ["train", "validation"]:
        masses[split] = dict(Counter())
        for row in export_info.get(f"{split}_labels.npz", {}).get("row_intervals", []):
            masses[split][row["category"]] = (
                masses[split].get(row["category"], 0.0) + row["sampling_mass"]
            )
    report = {
        "source": str(source),
        "source_manifest_sha256": manifest_hash,
        "source_collection_finished": manifest["finished"],
        "operator_paused": True,
        "old_demonstrations_used": False,
        "verified_branches": stats,
        "inventory_counts": counts,
        "exports": export_info,
        "preparations": preparations,
        "full_requested_recipe_complete": full,
        "ready_for_full_recipe_training": full,
        "accepted_root_families": roots,
        "accepted_startup_phases_deg": phases,
        "missing_requested_branch_ids": missing,
        "effective_sampling_mass": masses,
        "scope": "Only verified, manifest-indexed branches; coverage must be assessed from roots, categories and actual initial states.",
        "warnings": [
            "Do not promote unindexed interrupted branches or preparation actions into positive labels.",
            "Evaluate validation-category coverage separately; absent recovery validation is not evidence of recovery generalization.",
            "Assess actual post-preparation speed, rather than inferring state coverage from category names.",
            "Sampling weights are an export policy, not a validated optimal training recipe.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    with (output / "inventory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "path",
                "status",
                "rows",
                "duration_s",
                "post_recovery_net_turns",
                "primary_reason",
            ],
        )
        writer.writeheader()
        for row in inventory:
            writer.writerow({k: row.get(k) for k in writer.fieldnames})
    (output / "source_run.json").write_text(json.dumps(meta, indent=2) + "\n")
    lines = [
        "# 已暂停试采的核验子集",
        "",
        f"来源：`{source}`。原目录未修改、未继续采集、未混入旧数据。",
        "",
        "仅核验通过的专家分支进入导出；未登记中断段、失败执行和准备动作只保留来源索引。原试采仍未完成，完整配方尚不齐备。",
        "",
        "| 分支 | split | 行数 | 时长s |",
        "| --- | --- | ---: | ---: |",
    ]
    for s in stats:
        lines.append(f"| {s['id']} | {s['split']} | {s['rows']} | {s['duration_s']:.2f} |")
    lines += [
        "",
        "`train_labels.npz` / `validation_labels.npz` 是全部合格子集；`startup_train_labels.npz` / `startup_validation_labels.npz` 只包含合格零速起步。每行包含`branch_index`、`sampling_weight`和`equal_branch_weight`，行区间、来源哈希与类别质量见manifest。",
        "",
        f"已接收训练根起点{len(roots['train'])}个、验证根起点{len(roots['validation'])}个；合格零速起步相位{phases}度。中断未登记片段不计入合格覆盖。完整范围需结合inventory中的实际初始速度和准备过程解释。",
        "",
        f"现有类别归一化抽样质量：{json.dumps(masses, ensure_ascii=False)}。按原始行数均匀抽样不等于按此质量抽样；每分支边界与权重均已记录。",
        "",
        "同一分支内的各帧高度相关；类别名称与真实运动状态需分别核对。此目录可供有限IL对照或诊断，不代表完整新采集方案已经完成。",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "output": str(output),
                "counts": counts,
                "exports": {k: v["rows"] for k, v in export_info.items()},
            },
            indent=2,
        )
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curate(args.source, args.output)


if __name__ == "__main__":
    main()
