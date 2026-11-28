"""Fixed-actor execution-horizon ablation, interleaved independent GPU evaluations."""

import argparse
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.cli.repeat_road_il_evaluation import command
from bicycle_sim.cli.run_road_il_recovery_loop import write
from bicycle_sim.rl.pedaling_diffusion import FAMILY
from bicycle_sim.rl.pedaling_dppo import DppoSettings
from bicycle_sim.rl.pedaling_mixed import digest


def jobs(args):
    # Interleave horizons across repeats instead of finishing one length first.
    for repeat in range(args.repeats):
        for horizon in args.execution_horizons:
            folder = args.output / f"execute{horizon:02d}" / f"trial{repeat:02d}"
            cmd = command(args, folder) + ["--evaluation-execution-horizon", str(horizon)]
            if getattr(args, "exploration", False):
                cmd.remove("--skip-exploration-preflight")
                cmd += ["--preflight-exploration-only", "--config", str(args.exploration_config)]
            yield {
                "execution_horizon": horizon,
                "repeat": repeat,
                "output": str(folder),
                "command": cmd,
            }


def summarize(trials, horizons, repeats):
    groups = []
    for horizon in horizons:
        selected = [t for t in trials if t["execution_horizon"] == horizon]
        episodes = [e for t in selected for e in t["result"]["episodes"]]
        if not episodes:
            continue
        groups.append(
            {
                "execution_horizon": horizon,
                "execution_seconds": horizon * selected[0]["result"]["control_dt_s"],
                "completed_repeats": len(selected),
                "requested_repeats": repeats,
                "episodes": len(episodes),
                "first_two_turns_passed": sum(
                    bool(
                        e.get("first_two_turns") and e["first_two_turns"]["qualified_demonstration"]
                    )
                    for e in episodes
                ),
                "full_net8_qualified": sum(e["whole_horizon_passed"] for e in episodes),
                "survived_20s": sum(e["survived_horizon"] for e in episodes),
                "median_net_crank_turns": float(
                    np.median([e["startup_protocol"]["net_crank_turns"] for e in episodes])
                ),
                "mean_net_crank_turns": float(
                    np.mean([e["startup_protocol"]["net_crank_turns"] for e in episodes])
                ),
                "mean_duration_s": float(
                    np.mean([e["startup_protocol"]["duration_s"] for e in episodes])
                ),
                "median_duration_s": float(
                    np.median([e["startup_protocol"]["duration_s"] for e in episodes])
                ),
                "mean_forward_rotation_time_s": float(
                    np.mean(
                        [
                            e["startup_protocol"]["duration_s"]
                            * e["startup_protocol"]["forward_rotation_fraction"]
                            for e in episodes
                        ]
                    )
                )
                if all("forward_rotation_fraction" in e["startup_protocol"] for e in episodes)
                else None,
                "mean_executed_prefix_steps": float(
                    np.mean([e["mean_executed_prefix_steps"] for e in episodes])
                ),
                "evaluation_wall_seconds": sum(t["result"]["wall_seconds"] for t in selected),
            }
        )
    return groups


def run(args):
    checkpoint = args.run / args.checkpoint
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("policy_family") != FAMILY or payload["settings"]["prediction_horizon"] != 64:
        raise ValueError("Requires the original 64-step IL actor")
    if any(h > 64 for h in args.execution_horizons):
        raise ValueError("Executed steps cannot exceed the 64-step prediction")
    tasks = list(jobs(args))
    exploration = getattr(args, "exploration", False)
    plan = {
        "source_checkpoint": str(checkpoint.resolve()),
        "source_sha256": digest(checkpoint),
        "source_metadata_sha256": digest(args.run / "run.json"),
        "observation_horizon": payload["settings"]["observation_horizon"],
        "prediction_horizon": 64,
        "execution_horizons": args.execution_horizons,
        "repeats": args.repeats,
        "sampling_seed": args.seed,
        "actor_updates": 0,
        "critic_updates": 0,
        "scope": "phase0, zero speed, full road load and roll support; deterministic DDIM",
        "sampling": "same three noise streams in every trial; not 45 distinct noise seeds",
        "schedule": "interleaved independent processes; first-episode per-world queues",
        "criteria": "20s, net8 and existing contact/speed gates; first2 retained as diagnostic",
        "jobs": tasks,
    }
    if exploration:
        noise = json.loads(args.exploration_config.read_text())["policy"]
        plan.update(
            exploration=True,
            exploration_config=str(args.exploration_config.resolve()),
            exploration_config_sha256=digest(args.exploration_config),
            dppo_sampling_settings=noise,
            scope="phase0, zero speed, full road load and roll support; noisy DPPO sampling, frozen IL actor",
            sampling="same three fixed initial-noise seeds repeated; additional denoising noise follows the current DPPO sampler",
        )
    if args.resume:
        if json.loads((args.output / "plan.json").read_text()) != plan:
            raise ValueError("Plan/source changed; use a new output")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write(args.output / "plan.json", plan)
    if args.prepare_only:
        print(json.dumps({k: v for k, v in plan.items() if k != "jobs"}, indent=2))
        return
    trials = []
    for task in tasks:
        folder = Path(task["output"])
        completion = folder / "completion.json"
        mode = "exploration" if exploration else "ddim"
        result_path = folder / f"evaluation/iteration0000_{mode}/results.json"
        complete = (
            completion.exists()
            and json.loads(completion.read_text()).get("finished")
            and result_path.exists()
        )
        if digest(checkpoint) != plan["source_sha256"]:
            raise ValueError("Source actor changed during comparison")
        if not complete:
            if folder.exists():
                folder.rename(folder.with_name(folder.name + "_interrupted_" + str(time.time_ns())))
            print(
                f"[执行步长对照] 模式={'带噪DPPO' if exploration else 'DDIM'}；执行={task['execution_horizon']}步；重复={task['repeat'] + 1}/{args.repeats}；actor/critic零更新",
                flush=True,
            )
            subprocess.run(task["command"], check=True)
        end = json.loads(completion.read_text())
        result = json.loads(result_path.read_text())
        if (
            end.get("actor_updates") != 0
            or end.get("critic_updates") != 0
            or result["execution_horizon"] != task["execution_horizon"]
        ):
            raise ValueError("Unexpected updates or execution length in a comparison job")
        if exploration and (
            result.get("sampling_mode") != "exploration"
            or asdict(DppoSettings(**result.get("dppo_sampling_settings", {})))
            != asdict(DppoSettings(**noise))
        ):
            raise ValueError("Noisy comparison did not use the configured DPPO sampler")
        if digest(checkpoint) != plan["source_sha256"]:
            raise ValueError("Source actor changed during comparison")
        trials.append({**{k: v for k, v in task.items() if k != "command"}, "result": result})
        groups = summarize(trials, args.execution_horizons, args.repeats)
        write(
            args.output / "comparison.json",
            {
                "finished": len(trials) == len(tasks),
                "actor_updates": 0,
                "critic_updates": 0,
                "source_sha256": plan["source_sha256"],
                "groups": groups,
                "trials": trials,
                "sampling_mode": "exploration" if exploration else "deterministic_ddim",
            },
        )
        lines = [
            "# 固定IL权重" + ("带噪DPPO" if exploration else "DDIM") + "执行步长对照",
            "",
            "完整8圈栏还要求接触与车速达标。所有组完成重复后再比较；这是固定采样流的重复试验。",
            "",
            "|执行步数|执行秒数|已完成重复|前两圈通过|完整8圈通过|存活20s|净圈数中位数|平均时长(s)|时长中位数(s)|平均正转时长(s)|",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for g in sorted(groups, key=lambda g: g["execution_horizon"]):
            n = g["episodes"]
            forward_time = (
                f"{g['mean_forward_rotation_time_s']:.2f}"
                if g["mean_forward_rotation_time_s"] is not None
                else "未记录"
            )
            lines.append(
                f"|{g['execution_horizon']}|{g['execution_seconds']:.2f}|{g['completed_repeats']}/{args.repeats}|{g['first_two_turns_passed']}/{n}|{g['full_net8_qualified']}/{n}|{g['survived_20s']}/{n}|{g['median_net_crank_turns']:.3f}|{g['mean_duration_s']:.2f}|{g['median_duration_s']:.2f}|{forward_time}|"
            )
        (args.output / "comparison.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        type=Path,
        default=Path("runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il"),
    )
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--execution-horizons", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--exploration",
        action="store_true",
        help="Freeze actor; use current DPPO noisy denoising instead of DDIM",
    )
    p.add_argument(
        "--exploration-config",
        type=Path,
        default=Path("configs/rl/d_pedaling_dppo_supported_road.json"),
    )
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (
        args.repeats < 1
        or args.seed < 0
        or min(args.execution_horizons) < 1
        or len(set(args.execution_horizons)) != len(args.execution_horizons)
        or Path(args.checkpoint).name != args.checkpoint
    ):
        p.error("Positive counts, unique horizons and a checkpoint filename required")
    if args.output.exists() != args.resume:
        p.error("Use a new output or --resume")
    if not args.prepare_only and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        p.error("Visible CUDA required; no CPU physics fallback")
    run(args)


if __name__ == "__main__":
    main()
