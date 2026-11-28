"""Budgeted A-only IL -> failure-state MPC -> accumulated-label IL loop."""

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

from bicycle_sim.control.il_recovery_loop import improves, score, success
from bicycle_sim.control.road_corrections import accumulate
from bicycle_sim.rl.pedaling_mixed import digest, load_mixed_dataset


def write(path, data):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


UPDATE_SCHEDULE = [50000, 30000, 20000, 15000, 10000, 7500, 5000]


def training_command(args, index, actor, dataset, parent=None):
    schedule = getattr(args, "update_schedule", None)
    command = [
        sys.executable,
        "-m",
        "bicycle_sim.cli.train_pedaling_diffusion",
        "--dataset",
        str(dataset),
        "--output",
        str(actor),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--updates",
        str(
            schedule[min(index + getattr(args, "update_offset", 0), len(schedule) - 1)]
            if schedule
            else args.updates
        ),
        "--validation-mode",
        "training-fit",
        "--window-sampling",
        "correction-floor" if schedule else "correction-balanced",
        "--correction-fraction",
        "0.2",
        "--save-every",
        "1000",
        "--eval-every",
        "500",
    ]
    if schedule:
        command += ["--deduplicate-windows", "--action-normalization", "physical"]
        if index:
            if parent is None:
                raise ValueError("Every update round must inherit the evaluated champion")
            checkpoint = Path(parent["run"]) / parent["checkpoint"]
            command += ["--initialize-from", str(checkpoint)]
    return command


def run(args):
    schedule = getattr(args, "update_schedule", None)
    continuation = None
    completed_training_offset = 0
    if getattr(args, "continue_from", None):
        continuation = json.loads(args.continue_from.read_text())
        skip_baseline = int(bool(continuation["plan"].get("continuation")))
        completed_training_offset = continuation["plan"].get("completed_training_offset", 0) + sum(
            bool(r.get("evaluations")) for r in continuation["rounds"][skip_baseline:]
        )
        if (
            continuation["plan"].get("version") != 2
            or continuation["status"] not in ("no_usable_corrections", "interrupted", "stagnation")
            or not continuation.get("best")
            or continuation["used_seconds"] >= args.budget_seconds
            or not 0 < completed_training_offset < args.max_rounds
            or continuation["plan"].get("seed", args.seed) != args.seed
        ):
            raise ValueError("Continuation needs a stopped v2 champion, remaining time and rounds")
        args.run = Path(continuation["best"]["run"])
        args.checkpoint = continuation["best"]["checkpoint"]
        args.update_offset = completed_training_offset - 1
    plan = {
        "source": str(args.run.resolve()),
        "source_sha256": digest(args.run / args.checkpoint),
        "checkpoint": args.checkpoint,
        "initial_dataset": str(args.dataset.resolve()),
        "dataset_sha256": digest(args.dataset / "labels.npz"),
        "budget_seconds": args.budget_seconds,
        "updates": args.updates,
        "patience": args.patience,
        "max_rounds": args.max_rounds,
        "seed": args.seed,
        "device": args.device,
        "success": "all 3 streams safe through first two net turns",
        "scope": "phase 0, full road load, full roll support; A only; no RL",
        "minimum_turn_gain": 0.05,
    }
    if schedule:
        plan.pop("updates")
        plan.update(
            version=2,
            update_schedule=schedule,
            initialization="round zero fresh on original 20s; later historical best actor",
            sampling="uniform unique valid windows; correction floor 20%; no upper cap",
            normalization="observation fitted once and frozen; action fixed physical [-1,1]",
            optimizer="fresh AdamW each round; inherited actor and EMA start at parent weights",
            source_role="reference for A physics only; weights unused in round zero",
        )
    if getattr(args, "early_recovery", False):
        plan["recovery_selection"] = {"early_contact_seconds": 0.2, "lookback_seconds": 4.0}
    if continuation:
        plan.update(
            continuation=str(args.continue_from.resolve()),
            continuation_sha256=digest(args.continue_from),
            continued_datasets=[
                {"path": p, "sha256": digest(Path(p) / "labels.npz")}
                for p in continuation["datasets"]
            ],
            update_offset=args.update_offset,
            completed_training_offset=completed_training_offset,
            initialization="baseline uses previous champion; new rounds warm start historical best",
            source_role="inherited actor, normalizers and all accepted data; no fresh baseline training",
        )
    _, cfg, audit = load_mixed_dataset(args.dataset)
    if schedule and (
        len(audit.get("episodes", [])) != 1 or audit["episodes"][0]["episode_id"] != 0
    ):
        raise ValueError("V2 must start from the single original teacher, without old corrections")
    metadata = json.loads((args.run / "run.json").read_text())
    from bicycle_sim.rl.pedaling_corrections import physical_config

    if (
        metadata.get("training", {}).get("window_sampling")
        not in ("uniform", "correction-balanced", "correction-floor")
        or cfg.get("pedaling_planning_mode") != "supported_road"
        or physical_config(metadata["environment"]) != physical_config(cfg)
    ):
        raise ValueError("Requires an A-family policy and matching full-road dataset")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "loop.json"
    if args.resume:
        state = json.loads(path.read_text())
        if state["plan"] != plan:
            raise ValueError("Loop configuration changed; use a new output")
    else:
        state = {
            "plan": plan,
            "used_seconds": continuation["used_seconds"] if continuation else 0.0,
            "rounds": [],
            "best": continuation["best"] if continuation else None,
            "stale_rounds": continuation.get("stale_rounds", 0) if continuation else 0,
            "datasets": list(continuation["datasets"])
            if continuation
            else [str(args.dataset.resolve())],
            "status": "prepared",
        }
        write(path, state)
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return
    if state["status"] in (
        "success",
        "stagnation",
        "max_rounds",
        "budget_exhausted",
        "no_usable_corrections",
    ):
        print(json.dumps({"status": state["status"], "best": state["best"]}))
        return
    start = time.monotonic()
    previous = state["used_seconds"]
    deadline = start + max(0, args.budget_seconds - previous)

    def persist():
        state["used_seconds"] = previous + time.monotonic() - start
        write(path, state)

    def completed(completion):
        if not completion.exists():
            return False
        try:
            content = json.loads(completion.read_text())
        except (ValueError, OSError):
            return False
        if not content.get("finished"):
            return False
        if completion.name == "manifest.json" and any(
            b["report"]["accepted_correction"] for b in content.get("branches", [])
        ):
            return (completion.parent / "dataset/manifest.json").exists()
        return True

    def execute(command, folder, completion):
        if completed(completion):
            return
        if folder.exists():
            # Preserve interrupted output, rerun its unfinished job from scratch.
            archived = folder.with_name(folder.name + "_interrupted_" + str(time.time_ns()))
            folder.rename(archived)
        if time.monotonic() >= deadline:
            raise TimeoutError
        state["active_command"] = command
        state["status"] = "running"
        persist()
        process = subprocess.Popen(command, start_new_session=True)
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline - 8:
                    os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise TimeoutError
                time.sleep(0.25)
            if process.returncode:
                raise RuntimeError(f"Child exit {process.returncode}: {command}")
            if not completed(completion):
                raise RuntimeError(f"Child missing completion: {completion}")
        except KeyboardInterrupt:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        finally:
            state.pop("active_command", None)
            persist()

    def evaluate(run, ckpt, folder):
        command = [
            sys.executable,
            "-m",
            "bicycle_sim.cli.train_pedaling_dppo",
            "--run",
            str(run),
            "--checkpoint",
            ckpt,
            "--output",
            str(folder),
            "--device",
            args.device,
            "--seed",
            str(args.seed),
            "--num-envs",
            "3",
            "--phases",
            "0",
            "--load-kind",
            "road",
            "--load-scale",
            "1",
            "--balance-support-scale",
            "1",
            "--motion-reward",
            "--preflight-only",
            "--skip-exploration-preflight",
            "--evaluation-steps",
            "1000",
        ]
        execute(command, folder, folder / "completion.json")
        return json.loads((folder / "evaluation/iteration0000_ddim/results.json").read_text())

    try:
        last_index = (
            (args.max_rounds - completed_training_offset)
            if continuation
            else (args.max_rounds - 1 if schedule else args.max_rounds)
        )
        for index in range(last_index + 1):
            if index < len(state["rounds"]):
                record = state["rounds"][index]
            else:
                record = {"index": index, "phase": "evaluate", "evaluations": []}
                state["rounds"].append(record)
                persist()
            if record.get("done"):
                continue
            folder = args.output / f"round{index:03d}"
            folder.mkdir(exist_ok=True)
            if index == 0 and (not schedule or continuation):
                actor = args.run
                checkpoints = [args.checkpoint]
            else:
                dataset = folder / "dataset"
                if dataset.exists() and not (dataset / "manifest.json").exists():
                    dataset.rename(
                        dataset.with_name(dataset.name + "_incomplete_" + str(time.time_ns()))
                    )
                if not dataset.exists():
                    accumulate(state["datasets"], dataset)
                actor = folder / "il"
                checkpoints = ["best.pt", "final.pt"]
                if schedule and index and "parent_actor" not in record:
                    # Persist before launching so an interrupted round keeps its parent.
                    record["parent_actor"] = dict(state["best"])
                    parent_path = Path(state["best"]["run"]) / state["best"]["checkpoint"]
                    record["parent_sha256"] = digest(parent_path)
                parent = record.get("parent_actor")
                if (
                    parent
                    and digest(Path(parent["run"]) / parent["checkpoint"])
                    != record["parent_sha256"]
                ):
                    raise ValueError("Recorded parent actor changed")
                command = training_command(args, index, actor, dataset, parent)
                record["training_updates"] = int(command[command.index("--updates") + 1])
                record["phase"] = "train"
                persist()
                execute(command, actor, actor / "results.json")
            for ckpt in checkpoints:
                if any(e["checkpoint"] == ckpt for e in record["evaluations"]):
                    continue
                result = evaluate(actor, ckpt, folder / ("eval_" + ckpt[:-3]))
                item = {
                    "run": str(actor.resolve()),
                    "checkpoint": ckpt,
                    "score": score(result),
                    "success": success(result),
                    "result": str(
                        folder
                        / ("eval_" + ckpt[:-3])
                        / "evaluation/iteration0000_ddim/results.json"
                    ),
                }
                record["evaluations"].append(item)
                persist()
            candidate = max(record["evaluations"], key=lambda e: e["score"])
            if any(e["success"] for e in record["evaluations"]):
                state["best"] = next(e for e in record["evaluations"] if e["success"])
                state["status"] = "success"
                persist()
                return
            improved = improves(
                candidate["score"], state["best"]["score"] if state["best"] else None
            )
            if improved:
                state["best"] = candidate
                state["stale_rounds"] = 0
            elif index:
                state["stale_rounds"] += 1
            # Commit evaluation once: resume must not count this round as stale twice.
            if not record.get("evaluation_committed"):
                record.update(evaluation_committed=True, improved=improved)
                record["best_after_evaluation"] = state["best"]
                record["stale_after_evaluation"] = state["stale_rounds"]
            else:
                state["best"] = record["best_after_evaluation"]
                state["stale_rounds"] = record["stale_after_evaluation"]
            persist()
            if state["stale_rounds"] >= args.patience:
                state["status"] = "stagnation"
                persist()
                return
            if index == last_index:
                state["status"] = "max_rounds"
                persist()
                return
            best = state["best"]
            collection = folder / "corrections"
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            cmd = [
                sys.executable,
                "-m",
                "bicycle_sim.cli.collect_road_a_corrections",
                "--run",
                best["run"],
                "--checkpoint",
                best["checkpoint"],
                "--output",
                str(collection),
                "--device",
                args.device,
                "--auto-anchors",
                "--sampling-seeds",
                str(args.seed),
                str(args.seed + 100003),
                str(args.seed + 200006),
                "--max-branches",
                "3",
                "--budget-seconds",
                str(min(600, remaining)),
                "--branch-budget-seconds",
                "180",
            ]
            if schedule:
                cmd += ["--original-dataset", str(args.dataset)]
            if getattr(args, "early_recovery", False):
                cmd += ["--early-recovery", "--anchor-lookback-seconds", "4"]
            record["phase"] = "collect"
            persist()
            execute(cmd, collection, collection / "manifest.json")
            manifest = json.loads((collection / "manifest.json").read_text())
            if manifest.get("error") or not manifest.get("finished"):
                raise RuntimeError("Incomplete collection")
            newdata = collection / "dataset"
            if newdata.exists() and str(newdata.resolve()) not in state["datasets"]:
                load_mixed_dataset(newdata)
                state["datasets"].append(str(newdata.resolve()))
            record["accepted_corrections"] = sum(
                b["report"]["accepted_correction"] for b in manifest["branches"]
            )
            record["done"] = True
            persist()
            if not record["accepted_corrections"]:
                state["status"] = "no_usable_corrections"
                persist()
                return
        state["status"] = "max_rounds"
    except TimeoutError:
        state["status"] = "budget_exhausted"
    except KeyboardInterrupt:
        state["status"] = "interrupted"
    except Exception as exc:
        state["status"] = "error"
        state["error"] = repr(exc)
        raise
    finally:
        if state["best"]:
            best = state["best"]

            source = Path(best["run"]) / best["checkpoint"]
            shutil.copyfile(source, args.output / "best.pt")
            shutil.copyfile(Path(best["run"]) / "run.json", args.output / "run.json")
            if (Path(best["run"]) / "scene.xml").exists():
                shutil.copyfile(Path(best["run"]) / "scene.xml", args.output / "scene.xml")
            for label_file in ("preflight_inputs.npz", "training_labels.npz"):
                label_path = Path(best["run"]) / label_file
                if label_path.exists():
                    import numpy as np

                    with np.load(label_path) as labels:
                        np.savez_compressed(
                            args.output / "preflight_inputs.npz",
                            observations=labels["observations"][:8],
                            actions=labels["actions"][:8],
                        )
                    break
            write(args.output / "best_reference.json", best)
        persist()


def main(version=1):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        type=Path,
        default=Path(
            "runs/d_road20s_dp_il_ab_v1_seed42/A_uniform"
            if version == 2
            else "runs/d_road_A_corrected_il_v1_seed42"
        ),
    )
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "runs/d_road20s_dp_dppo_v1_seed42/dataset"
            if version == 2
            else "output/phase2/d_road_A_corrections_v1_r1/dataset"
        ),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--budget-seconds", type=float, default=3600)
    if version == 1:
        p.add_argument("--updates", type=int, default=100000)
    else:
        p.set_defaults(updates=UPDATE_SCHEDULE[0])
    if version == 2:
        p.add_argument("--update-schedule", type=int, nargs="+", default=UPDATE_SCHEDULE)
        p.add_argument(
            "--continue-from",
            type=Path,
            help="Stopped v2 loop.json; keep consumed budget, champion and labels",
        )
        p.add_argument("--early-recovery", action="store_true")
    p.add_argument("--max-rounds", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if version == 2 and (
        min(args.update_schedule) < 5000
        or any(a < b for a, b in zip(args.update_schedule, args.update_schedule[1:]))
    ):
        p.error("Update schedule must be nonincreasing with minimum 5000 updates")
    if (
        not math.isfinite(args.budget_seconds)
        or min(args.budget_seconds, args.updates, args.max_rounds, args.patience) <= 0
        or args.seed < 0
        or Path(args.checkpoint).name != args.checkpoint
    ):
        p.error("Positive budgets required")
    if args.output.exists() != args.resume:
        p.error("Use a fresh output or --resume")
    if not args.prepare_only and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        p.error("Visible CUDA required")
    run(args)


if __name__ == "__main__":
    main()
