"""Compare grouped DPPO noise with frozen IL, using independent GPU evaluations."""

import argparse
import copy
import json
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.cli.benchmark_road_execution_horizon import summarize
from bicycle_sim.cli.repeat_road_il_evaluation import command
from bicycle_sim.cli.run_road_il_recovery_loop import write
from bicycle_sim.rl.pedaling_diffusion import FAMILY
from bicycle_sim.rl.pedaling_dppo import DppoSettings
from bicycle_sim.rl.pedaling_mixed import digest
from bicycle_sim.rl.whole_body import ARM, HAND, LEG, WAIST

# Experimental starting points, not calibrated physical safety limits. The
# uniform-small control matches grouped hand/leg noise, isolating larger arm
# and waist exploration. Do not change the initial Gaussian or DDIM mean.
NOISE_SCALES = {
    "ddim": (1.0, 1.0, 1.0, 1.0),
    "isotropic": (1.0, 1.0, 1.0, 1.0),
    "uniform_small": (0.025, 0.025, 0.025, 0.025),
    "grouped": (0.25, 0.025, 0.025, 0.125),
    "grouped_contact_div5": (0.25, 0.005, 0.005, 0.125),
    "grouped_contact_div10": (0.25, 0.0025, 0.0025, 0.125),
    "grouped_arm_full": (1.0, 0.025, 0.025, 0.125),
}
GROUPS = {"arm": ARM, "hand": HAND, "leg": LEG, "waist": WAIST}


def configurations(base, names):
    result = {}
    for name in names:
        cfg = copy.deepcopy(base)
        cfg["policy"].update(
            {f"{group}_noise_scale": value for group, value in zip(GROUPS, NOISE_SCALES[name])}
        )
        cfg["policy"] = asdict(DppoSettings(**cfg["policy"]))
        result[name] = cfg
    return result


def first_decision_metrics(path, reference, horizon):
    """Requested normalized actions BEFORE environment target slew limiting."""
    with np.load(path) as data:
        actions = data["predicted_actions"][:, :horizon]
        metrics = {
            "units": "normalized requested action, before target rate limits",
            "adjacent_action_rms": {
                group: float(np.sqrt(np.mean(np.diff(actions[..., ids], axis=1) ** 2)))
                for group, ids in GROUPS.items()
            },
            "clipped_action_fraction": {
                group: float(np.mean(np.abs(actions[..., ids]) >= 1))
                for group, ids in GROUPS.items()
            },
        }
        if reference.exists():
            with np.load(reference) as other:
                same_noise = np.array_equal(data["initial_noise"], other["initial_noise"])
                metrics["same_initial_latent_as_ddim"] = bool(same_noise)
                metrics["observation_max_error_vs_ddim"] = float(
                    np.max(np.abs(data["observations"] - other["observations"]))
                )
                if same_noise:
                    delta = actions - other["predicted_actions"][:, :horizon]
                    metrics["action_rms_vs_ddim"] = {
                        group: float(np.sqrt(np.mean(delta[..., ids] ** 2)))
                        for group, ids in GROUPS.items()
                    }
        return metrics


def comparison(trials, args, plan, finished):
    groups = []
    for name in args.profiles:
        selected = [t for t in trials if t["profile"] == name]
        if not selected:
            continue
        group = summarize(selected, [args.execution_horizon], args.repeats)[0]
        episodes = [e for t in selected for e in t["result"]["episodes"]]
        failures = Counter(gate for e in episodes for gate in e["startup_protocol"]["failed_gates"])
        foot_errors = [e["startup_protocol"].get("max_foot_position_error_m") for e in episodes]
        foot_errors = [e for e in foot_errors if e is not None]
        group.update(
            profile=name,
            sampling_mode="deterministic_ddim" if name == "ddim" else "exploration",
            dppo_sampling_settings=plan["configurations"][name]["policy"],
            failed_contact_gate_count=failures["contact_constraints"],
            startup_failed_gate_counts=dict(failures),
            max_foot_position_error_m=np.max(foot_errors, axis=0).tolist() if foot_errors else None,
            first_decision_metrics=[t["first_decision_metrics"] for t in selected],
        )
        groups.append(group)
    result = {
        "finished": finished,
        "actor_updates": 0,
        "critic_updates": 0,
        "source_sha256": plan["source_sha256"],
        "interpretation": "Same three noise streams repeated, phase0 only; not new-seed generalization. No curriculum or policy updates.",
        "groups": groups,
        "trials": trials,
    }
    write(args.output / "comparison.json", result)
    lines = [
        "# 冻结 IL 的分组探索噪声对照",
        "",
        "均为 0° 零速、正常道路负载、100% 平衡支撑、无曲柄电机；Actor/Critic 零更新。",
        "前两圈通过要求接触与安全达标；20s 合格另要求净正转≥8圈及既有车速标准。",
        "接触失败列是启动接触门槛失败数；动作变化 RMS 来自首个预测块、关节目标限速之前。",
        "",
        "|采样方案|重复|前两圈通过|20s合格|存活20s|净圈数中位数|平均时长(s)|接触失败|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        n = g["episodes"]
        lines.append(
            f"|{g['profile']}|{g['completed_repeats']}/{args.repeats}|"
            f"{g['first_two_turns_passed']}/{n}|{g['full_net8_qualified']}/{n}|"
            f"{g['survived_20s']}/{n}|{g['median_net_crank_turns']:.3f}|"
            f"{g['mean_duration_s']:.2f}|{g['failed_contact_gate_count']}/{n}|"
        )
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    return groups


def run(args):
    source = args.run / args.checkpoint
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if payload.get("policy_family") != FAMILY or payload["settings"]["prediction_horizon"] != 64:
        raise ValueError("Requires a pretrained 64-step IL actor, not a fine-tuned DPPO actor")
    configs = configurations(json.loads(args.config.read_text()), args.profiles)
    tasks = []
    for repeat in range(args.repeats):
        for name in args.profiles:
            folder = args.output / name / f"trial{repeat:02d}"
            cmd = command(args, folder) + [
                "--evaluation-execution-horizon",
                str(args.execution_horizon),
                "--config",
                str(args.output / "configs" / f"{name}.json"),
            ]
            if name != "ddim":
                cmd.remove("--skip-exploration-preflight")
                cmd.append("--preflight-exploration-only")
            tasks.append({"profile": name, "repeat": repeat, "command": cmd, "output": str(folder)})
    code = [
        Path(__file__),
        *Path("src/bicycle_sim/rl").glob("pedaling_dppo*.py"),
        Path("src/bicycle_sim/cli/train_pedaling_dppo.py"),
    ]
    plan = {
        "source_checkpoint": str(source.resolve()),
        "source_sha256": digest(source),
        "source_metadata_sha256": digest(args.run / "run.json"),
        "base_config_sha256": digest(args.config),
        "implementation_sha256": {str(p): digest(p) for p in code},
        "configurations": configs,
        "execution_horizon": args.execution_horizon,
        "prediction_horizon": 64,
        "repeats": args.repeats,
        "seed": args.seed,
        "device": args.device,
        "actor_updates": 0,
        "critic_updates": 0,
        "scope": "phase0 zero-speed, road load1, balance support1, no crank motor",
        "schedule": "interleaved independent processes; per-world action queues",
        "noise_scaling": "multiply full floored transition std; keep eta/mean and initial latent unchanged",
        "jobs": tasks,
    }
    if args.resume:
        if json.loads((args.output / "plan.json").read_text()) != plan:
            raise ValueError("Plan, source or implementation changed; use a new output")
        for name, cfg in configs.items():
            if json.loads((args.output / "configs" / f"{name}.json").read_text()) != cfg:
                raise ValueError("Saved sampling configuration changed")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "configs").mkdir()
        for name, cfg in configs.items():
            write(args.output / "configs" / f"{name}.json", cfg)
        write(args.output / "plan.json", plan)
    if args.prepare_only:
        print(
            json.dumps(
                {k: v for k, v in plan.items() if k not in {"jobs", "implementation_sha256"}},
                indent=2,
            )
        )
        return
    trials = []
    for task in tasks:
        name, folder = task["profile"], Path(task["output"])
        mode = "ddim" if name == "ddim" else "exploration"
        evaluation = folder / f"evaluation/iteration0000_{mode}"
        completion = folder / "completion.json"
        if digest(source) != plan["source_sha256"]:
            raise ValueError("Source actor changed")
        completed = completion.exists() and json.loads(completion.read_text()).get("finished")
        if not completed or not (evaluation / "results.json").exists():
            if folder.exists():
                folder.rename(folder.with_name(folder.name + "_interrupted_" + str(time.time_ns())))
            print(
                f"[分组噪声] {name}；重复={task['repeat'] + 1}/{args.repeats}；执行={args.execution_horizon}步；零更新",
                flush=True,
            )
            subprocess.run(task["command"], check=True)
        end = json.loads(completion.read_text())
        result = json.loads((evaluation / "results.json").read_text())
        if (
            not end.get("preflight_only")
            or end.get("actor_updates") != 0
            or end.get("critic_updates") != 0
            or result["execution_horizon"] != args.execution_horizon
            or result["prediction_horizon"] != 64
            or result.get("sampling_mode")
            != ("deterministic_ddim" if name == "ddim" else "exploration")
            or result.get("dppo_sampling_settings") != configs[name]["policy"]
            or result.get("initial_phases_deg") != [0.0]
            or result.get("balance_support_scale") != 1.0
            or len(result["episodes"]) != 3
        ):
            raise ValueError("Comparison job changed sampling, task scope or updated weights")
        if digest(source) != plan["source_sha256"]:
            raise ValueError("Source actor changed")
        reference = (
            args.output
            / "ddim"
            / f"trial{task['repeat']:02d}"
            / "evaluation/iteration0000_ddim/first_decision.npz"
        )
        trials.append(
            {
                "profile": name,
                "repeat": task["repeat"],
                "output": str(folder),
                "execution_horizon": args.execution_horizon,
                "result": result,
                "first_decision_metrics": first_decision_metrics(
                    evaluation / "first_decision.npz", reference, args.execution_horizon
                ),
            }
        )
        groups = comparison(trials, args, plan, len(trials) == len(tasks))
        group = next(g for g in groups if g["profile"] == name)
        print(
            f"[分组噪声累计] {name}：前两圈={group['first_two_turns_passed']}/{group['episodes']}；20s合格={group['full_net8_qualified']}/{group['episodes']}；净圈数中位数={group['median_net_crank_turns']:.3f}；平均时长={group['mean_duration_s']:.2f}s",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        type=Path,
        default=Path("runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il"),
    )
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument(
        "--config", type=Path, default=Path("configs/rl/d_pedaling_dppo_supported_road.json")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--execution-horizon", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--profiles",
        nargs="+",
        choices=list(NOISE_SCALES),
        default=["ddim", "isotropic", "uniform_small", "grouped"],
    )
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (
        args.repeats < 1
        or args.seed < 0
        or not 2 <= args.execution_horizon <= 64
        or Path(args.checkpoint).name != args.checkpoint
        or len(set(args.profiles)) != len(args.profiles)
    ):
        p.error(
            "Positive repeats, nonnegative seed, unique profiles, horizon 2..64 and checkpoint filename required"
        )
    if args.output.exists() != args.resume:
        p.error("Use a new output or --resume")
    if not args.prepare_only and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        p.error("Visible CUDA required; no CPU physics fallback")
    run(args)


if __name__ == "__main__":
    main()
