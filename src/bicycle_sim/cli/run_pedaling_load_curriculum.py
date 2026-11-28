"""Probe fixed passive loads, then train one unified DPPO actor across gated stages."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from bicycle_sim.control.pedaling_startup import configured_start_phases
from bicycle_sim.rl.dppo_precision import PRECISION_PROTOCOL
from bicycle_sim.rl.pedaling_diffusion import FAMILY as DP_FAMILY
from bicycle_sim.rl.pedaling_dppo import FAMILY
from bicycle_sim.rl.pedaling_load_curriculum import probe_passes


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def load_config(path):
    cfg = read(path)
    if "balance_scales" in cfg:
        if set(cfg) - {"promotion_profiles", "evaluation_layout"} != {"training_config", "balance_scales", "probe_steps", "stage_iterations"}:
            raise ValueError("Unexpected balance curriculum configuration")
        if "evaluation_layout" in cfg and (
            cfg["evaluation_layout"] != "combined_six_streams" or "promotion_profiles" not in cfg
        ):
            raise ValueError("Combined evaluation requires explicit promotion profiles")
        if "promotion_profiles" in cfg:
            from bicycle_sim.rl.pedaling_promotion import validate_promotion_profile

            profiles = cfg["promotion_profiles"]
            if not isinstance(profiles, dict) or set(profiles) != {"supported", "final"}:
                raise ValueError("Expected supported and final promotion profiles")
            for name in profiles:
                validate_promotion_profile(profiles[name])
            if profiles["supported"]["name"] != "supported_progress" or profiles["final"]["name"] != "unassisted_final":
                raise ValueError("Promotion profiles are assigned to the wrong stage")
        values = cfg["balance_scales"]
        if (
            not isinstance(values, list)
            or len(values) < 2
            or values[0] != 1
            or values[-1] != 0
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values)
            or sorted(set(values), reverse=True) != values
            or type(cfg["stage_iterations"]) is not int
            or cfg["stage_iterations"] < 1
            or type(cfg["probe_steps"]) is not int
            or not 1 <= cfg["probe_steps"] <= 1000
        ):
            raise ValueError("Balance curriculum must decrease from one to zero")
        return cfg | {"road_scales": [1.0], "trainer_scales": [], "probe_road_scales": []}
    if set(cfg) != {
        "training_config",
        "probe_road_scales",
        "road_scales",
        "trainer_scales",
        "probe_steps",
        "stage_iterations",
    }:
        raise ValueError("Unexpected load-curriculum configuration")
    for key in ("probe_road_scales", "road_scales", "trainer_scales"):
        values = cfg[key]
        if (
            not isinstance(values, list)
            or not values
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1
                for v in values
            )
            or sorted(set(values)) != values
        ):
            raise ValueError("Load scales must be distinct and ascending in [0,1]")
    if (
        cfg["road_scales"][0] != 0
        or cfg["road_scales"][-1] != 1
        or cfg["trainer_scales"][0] != 0
        or cfg["trainer_scales"][-1] != 1
    ):
        raise ValueError("Training load ladders must span [0,1]")
    if set(cfg["probe_road_scales"]) - set(cfg["road_scales"]):
        raise ValueError("Probe scales must belong to the road ladder")
    if (
        type(cfg["probe_steps"]) is not int
        or not 1 <= cfg["probe_steps"] <= 1000
        or type(cfg["stage_iterations"]) is not int
        or cfg["stage_iterations"] < 1
    ):
        raise ValueError("Invalid probe horizon or stage budget")
    return cfg


def choose_stages(probes, cfg, start=None):
    if "balance_scales" in cfg:
        return [
            {"kind": "road", "scale": 1.0, "balance_support_scale": s, "require_speed": True}
            | (
                {"promotion_profile": cfg["promotion_profiles"]["final" if s == 0 else "supported"],
                 "require_speed": s == 0}
                if "promotion_profiles" in cfg else {}
            )
            | ({"evaluation_layout": cfg["evaluation_layout"]} if "evaluation_layout" in cfg else {})
            for s in cfg["balance_scales"]
        ]
    if start is not None:
        kind, scale = start["kind"], start["scale"]
        stages = []
        if kind == "trainer":
            values = sorted({scale, *[s for s in cfg["trainer_scales"] if s >= scale]})
            stages.extend({"kind": kind, "scale": s, "require_speed": False} for s in values)
            scale = 0
        values = sorted({scale, *[s for s in cfg["road_scales"] if s >= scale]})
        stages.extend({"kind": "road", "scale": s, "require_speed": s == 1} for s in values)
        return stages
    eligible = [p["scale"] for p in probes if p["feasibility"]["passed"]]
    stages = []
    if eligible:
        first = max(eligible)
    else:
        first = 0
        stages.extend(
            {"kind": "trainer", "scale": s, "require_speed": False} for s in cfg["trainer_scales"]
        )
    stages.extend(
        {"kind": "road", "scale": s, "require_speed": s == 1}
        for s in cfg["road_scales"]
        if s >= first
    )
    return stages


def command(args, cfg, source, target, stage, *, probe=False):
    cmd = [
        sys.executable,
        "-m",
        "bicycle_sim.cli.train_pedaling_dppo",
        "--run",
        str(source.parent),
        "--checkpoint",
        source.name,
        "--config",
        str(Path(cfg["training_config"]).resolve()),
        "--output",
        str(target),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--load-kind",
        stage["kind"],
        "--load-scale",
        str(stage["scale"]),
        "--motion-reward",
    ]
    if "balance_support_scale" in stage:
        cmd.extend(["--balance-support-scale", str(stage["balance_support_scale"])])
    if getattr(args, "phases", None) is not None:
        cmd.extend(["--phases", *map(str, args.phases)])
    if probe:
        cmd.extend(
            [
                "--preflight-only",
                "--skip-exploration-preflight",
                "--evaluation-steps",
                str(cfg["probe_steps"]),
            ]
        )
    elif args.cpu_diagnostic:
        cmd.append("--cpu-diagnostic")
    elif args.smoke:
        cmd.append("--smoke")
    else:
        cmd.extend(
            [
                "--curriculum-gate",
                "--skip-exploration-preflight",
                "--iterations",
                str(args.stage_iterations or cfg["stage_iterations"]),
            ]
        )
        if stage["require_speed"]:
            cmd.append("--stage-require-road-speed")
        if "promotion_profile" in stage:
            cmd.extend(["--stage-promotion", json.dumps(stage["promotion_profile"], sort_keys=True)])
        if stage.get("evaluation_layout") == "combined_six_streams":
            cmd.append("--combined-evaluation")
    return cmd


def run(args, cfg):
    resumed = read(args.output / "curriculum.json") if args.resume else None
    if resumed is not None:
        if getattr(args, "phases", None) is None and "start_phases_deg" in resumed:
            args.phases = resumed["start_phases_deg"]
        if getattr(args, "start_kind", None) is None and "explicit_start_load" in resumed:
            args.start_kind = resumed["explicit_start_load"]["kind"]
            args.start_scale = resumed["explicit_start_load"]["scale"]
    source = (args.run / args.checkpoint).resolve()
    metadata = read(args.run / "run.json")
    family = metadata.get("policy_family")
    source_cfg = metadata["environment"]
    road_source = source_cfg.get("pedaling_planning_mode") == "supported_road"
    if family not in (FAMILY, DP_FAMILY) or not (
        source_cfg.get("d_stationary_trainer") or road_source
    ):
        raise ValueError("Start from fixed-stand or supported-road DP IL/DPPO")
    if road_source and getattr(args, "start_kind", None) != "road":
        raise ValueError(
            "Road IL requires explicit --start-kind road --start-scale; no stand fallback"
        )
    binding = {
        "source_checkpoint": str(source),
        "source_sha256": digest(source),
        "source_metadata_sha256": digest(args.run / "run.json"),
        "config_sha256": digest(args.config),
        "training_config_sha256": digest(Path(cfg["training_config"])),
        "sampling_seed": args.seed,
        "precision_protocol": PRECISION_PROTOCOL,
        "start_phases_deg": list(
            configured_start_phases(
                metadata["environment"]
                | (
                    {"d_start_phases_deg": args.phases}
                    if getattr(args, "phases", None) is not None
                    else {}
                )
            )
        ),
    }
    start = None
    if getattr(args, "start_kind", None) is not None:
        start = {"kind": args.start_kind, "scale": args.start_scale}
        binding["explicit_start_load"] = start
    if args.dry_run:
        print(
            json.dumps(
                {
                    **binding,
                    "source_policy_family": family,
                    "initial_actor_origin": "direct_diffusion_IL"
                    if family == DP_FAMILY
                    else "transferred_DPPO",
                    "probes": [
                        command(
                            args,
                            cfg,
                            source,
                            args.output / f"probe_{s:g}",
                            {"kind": "road", "scale": s},
                            probe=True,
                        )
                        for s in cfg["probe_road_scales"]
                        if start is None
                    ],
                    "road_ladder": cfg["road_scales"],
                    "balance_support_scales": cfg.get("balance_scales"),
                    "fallback_trainer_ladder": cfg["trainer_scales"],
                    "stage_iteration_budget": args.stage_iterations or cfg["stage_iterations"],
                    "promotion": cfg.get("promotion_profiles", "at least 80% complete trials at seeds S and S+1; one phase uses 3 sampling streams per seed and requires 3/3"),
                    "explicit_start_stages": choose_stages([], cfg, start)
                    if start is not None
                    else None,
                    "creates_output": False,
                },
                indent=2,
            )
        )
        return
    manifest_path = args.output / "curriculum.json"
    if args.resume:
        manifest = resumed
        if any(
            manifest.get(
                k,
                list(configured_start_phases(metadata["environment"]))
                if k == "start_phases_deg"
                else None,
            )
            != v
            for k, v in binding.items()
        ):
            raise ValueError("Curriculum source, seed or configuration changed; use a new output")
        if manifest.get("diagnostic_only"):
            raise ValueError("A smoke/CPU diagnostic cannot resume as formal training")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        manifest = {
            **binding,
            "source_policy_family": family,
            "initial_actor_origin": "direct_diffusion_IL"
            if family == DP_FAMILY
            else "transferred_DPPO",
            "finished": False,
            "status": "created",
            "probes": [],
            "stages": None,
            "stage_index": 0,
            "attempts": [],
            "diagnostic_only": args.smoke or args.cpu_diagnostic,
            "contact_work_statistics": False,
            "contact_work_reward": False,
            "balance_support_fixed": "balance_scales" not in cfg,
            "curriculum_kind": "balance_withdrawal" if "balance_scales" in cfg else "load",
            "road_load_scale": 1.0 if "balance_scales" in cfg else None,
        }

    def save():
        temporary = manifest_path.with_suffix(".tmp.json")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(manifest_path)

    def execute(cmd):
        manifest["active_command"] = cmd
        save()
        subprocess.run(cmd, check=True)
        manifest.pop("active_command", None)

    save()
    try:
        if args.smoke or args.cpu_diagnostic:
            target = args.output / "smoke"
            diagnostic_stage = {"kind": "road", "scale": 0, "require_speed": False} | (start or {})
            execute(command(args, cfg, source, target, diagnostic_stage))
            manifest.update(
                status="diagnostic_finished", finished=True, supported_startup_qualified=False
            )
            save()
            return
        if manifest.get("finished"):
            print(json.dumps({"status": "already_finished", "output": str(args.output)}))
            return
        for scale in cfg["probe_road_scales"] if start is None else ():
            previous = next(
                (p for p in manifest["probes"] if p["scale"] == scale and p.get("finished")), None
            )
            if previous:
                if digest(Path(previous["result_path"])) != previous["result_sha256"]:
                    raise ValueError("Saved probe results changed")
                continue
            attempt = 1 + sum(p["scale"] == scale for p in manifest["probes"])
            target = args.output / "probes" / f"road{round(scale * 1000):04d}_attempt{attempt:03d}"
            probe = {"scale": scale, "output": str(target), "finished": False}
            manifest["probes"].append(probe)
            manifest["status"] = "probing"
            execute(
                command(args, cfg, source, target, {"kind": "road", "scale": scale}, probe=True)
            )
            result_path = target / "evaluation/iteration0000_ddim/results.json"
            probe.update(
                finished=True,
                feasibility=probe_passes(read(result_path)),
                result_path=str(result_path),
                result_sha256=digest(result_path),
            )
            print(json.dumps({"stage": "probe_finished", **probe}), flush=True)
            save()
        if manifest["stages"] is None:
            manifest["stages"] = choose_stages(
                [p for p in manifest["probes"] if p["finished"]], cfg, start
            )
        manifest["status"] = "ready"
        save()
        if args.probe_only:
            print(
                json.dumps(
                    {
                        "status": "probes_finished",
                        "stages": manifest["stages"],
                        "output": str(args.output),
                    }
                ),
                flush=True,
            )
            return
        actor = Path(manifest.get("current_actor", str(source)))
        # A parent interruption can happen after the child exported weights
        # but before its completion was committed to this manifest.
        if manifest["attempts"]:
            pending = manifest["attempts"][-1]
            if pending["stage_index"] == manifest["stage_index"] and not pending["finished"]:
                folder = Path(pending["output"])
                completion_path = folder / "completion.json"
                recovered = read(completion_path) if completion_path.exists() else {}
                if recovered.get("finished"):
                    pending.update(finished=True, completion=recovered)
                candidate = folder / (
                    "passed.pt" if recovered.get("curriculum_gate_passed") else "best.pt"
                )
                if candidate.exists():
                    actor = candidate.resolve()
                    manifest["current_actor"] = str(actor)
                if recovered.get("curriculum_gate_passed"):
                    manifest["stage_index"] += 1
                save()
        while manifest["stage_index"] < len(manifest["stages"]):
            index = manifest["stage_index"]
            stage = manifest["stages"][index]
            print(
                f"[课程阶段 {index + 1}/{len(manifest['stages'])}] "
                f"平衡辅助={stage.get('balance_support_scale', 1.0):.0%}；"
                f"道路负载比例={stage['scale']:g}；"
                + (
                    f"晋级规则={stage['promotion_profile']}；物理和接触终止保留。"
                    if "promotion_profile" in stage else
                    "正式道路晋级要求完整20s、曲柄净正转至少8圈，保留接触/正转/车速验收；不设末段圈数门槛。"
                ),
                flush=True,
            )
            number = 1 + sum(a["stage_index"] == index for a in manifest["attempts"])
            target = (
                args.output
                / "stages"
                / f"stage{index:02d}_{stage['kind']}{round(stage['scale'] * 1000):04d}_attempt{number:03d}"
            )
            attempt = {
                "stage_index": index,
                "load": stage,
                "source_checkpoint": str(actor),
                "source_sha256": digest(actor),
                "output": str(target),
                "finished": False,
            }
            manifest["attempts"].append(attempt)
            manifest["status"] = "training_stage"
            execute(command(args, cfg, actor, target, stage))
            completion = read(target / "completion.json")
            attempt.update(finished=True, completion=completion)
            if not completion.get("curriculum_gate_passed"):
                manifest.update(
                    status="stage_budget_exhausted",
                    current_actor=str((target / "best.pt").resolve()),
                )
                save()
                print(
                    json.dumps(
                        {
                            "status": "stage_budget_exhausted",
                            "stage_index": index,
                            "load": stage,
                            "output": str(target),
                            "next_action": "Inspect results; --resume may continue this same level from its best actor",
                        }
                    ),
                    flush=True,
                )
                return
            actor = (target / "passed.pt").resolve()
            manifest.update(stage_index=index + 1, current_actor=str(actor))
            save()
        for name in ("run.json", "preflight_inputs.npz", "scene.xml"):
            shutil.copyfile(actor.parent / name, args.output / name)
        shutil.copyfile(actor, args.output / "final.pt")
        shutil.copyfile(actor, args.output / "best.pt")
        unassisted = "balance_scales" in cfg and cfg["balance_scales"][-1] == 0
        manifest.update(
            status="unassisted_riding_qualified" if unassisted else "supported_startup_qualified",
            finished=True,
            supported_startup_qualified=True,
            free_riding_success=unassisted,
        )
        (args.output / "completion.json").write_text(
            json.dumps(
                {
                    "finished": True,
                    "supported_startup_qualified": True,
                    "free_riding_success": unassisted,
                    "source_stage_checkpoint": str(actor),
                    "transitions": sum(
                        a.get("completion", {}).get("transitions", 0) for a in manifest["attempts"]
                    ),
                },
                indent=2,
            )
            + "\n"
        )
        save()
    except Exception as exc:
        manifest.update(status="failed", error=repr(exc))
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/d_pedaling_dppo_v1_seed42"))
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/rl/d_pedaling_load_curriculum.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage-iterations", type=int)
    parser.add_argument(
        "--phases",
        type=float,
        nargs="+",
        help="Fix the training/evaluation start scope; --phases 0 selects one initial phase",
    )
    parser.add_argument(
        "--start-kind",
        choices=("road", "trainer"),
        help="Branch directly at a known load instead of repeating probes/earlier stages",
    )
    parser.add_argument("--start-scale", type=float)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-diagnostic", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (args.start_kind is None) != (args.start_scale is None) or (
        args.start_scale is not None and not 0 <= args.start_scale <= 1
    ):
        parser.error("Supply a start kind and finite scale in [0,1] together")
    if (
        Path(args.checkpoint).name != args.checkpoint
        or args.seed < 0
        or (args.stage_iterations is not None and args.stage_iterations < 1)
    ):
        parser.error("Invalid checkpoint filename, seed or stage budget")
    if args.smoke and args.cpu_diagnostic or args.resume and (args.smoke or args.cpu_diagnostic):
        parser.error("Diagnostic modes are separate from formal curriculum continuation")
    if not args.dry_run and args.output.exists() != args.resume:
        parser.error("Use a new output, or --resume an existing curriculum")
    if not (args.dry_run or args.cpu_diagnostic) and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        parser.error("Curriculum requires visible CUDA; no CPU fallback")
    run(args, load_config(args.config))


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.run_pedaling_load_curriculum")
    main()
