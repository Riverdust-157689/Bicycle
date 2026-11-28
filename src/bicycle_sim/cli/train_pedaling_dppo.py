"""Fine-tune existing pedaling DP with reference-based denoising PPO on the GPU."""

import argparse
import copy
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.contact_power import CONTACT_ONLY_PROTOCOL, POWER_DISABLED
from bicycle_sim.rl.dppo_precision import (
    PRECISION_PROTOCOL,
    check_probability_consistency,
    precision_mode,
    precision_settings,
)
from bicycle_sim.rl.pedaling_diffusion import (
    FAMILY as DP_FAMILY,
)
from bicycle_sim.rl.pedaling_diffusion import (
    load_diffusion,
    preflight_cuda_diffusion,
)
from bicycle_sim.rl.pedaling_dppo import (
    FAMILY,
    UPSTREAM_COMMIT,
    DppoSettings,
    PedalingDppo,
    checkpoint_payload,
    load_dppo,
    prefix_mean,
)
from bicycle_sim.rl.pedaling_dppo_evaluation import ROAD_PROTOCOL, evaluate_policy, evaluation_score
from bicycle_sim.rl.pedaling_dppo_rollout import ChunkCollector, PedalingDppoStand
from bicycle_sim.rl.pedaling_dppo_update import (
    UPDATE_PROTOCOL,
    DppoTrainSettings,
    make_optimizers,
    update_policy,
)
from bicycle_sim.rl.pedaling_evaluation_report import crank_turn_bins, training_console_row
from bicycle_sim.rl.pedaling_promotion import PROTOCOL as PROMOTION_PROTOCOL
from bicycle_sim.rl.riding_speed import road_speed_objective


def environment_config(
    metadata,
    num_envs,
    *,
    release_trainer=False,
    load_kind=None,
    load_scale=None,
    motion_reward=False,
    phases=None,
    balance_support_scale=None,
    preserve_moving_start=False,
):
    cfg = copy.deepcopy(metadata["environment"])
    cfg.update(num_envs=num_envs, d_contact_power_definition=POWER_DISABLED)
    for section in ("d_curriculum", "d_contact_reward"):
        cfg[section] = {
            k: v
            for k, v in cfg[section].items()
            if k not in {"foot_power_weight", "foot_power_scale_W"}
        }
    if preserve_moving_start:
        from bicycle_sim.control.balance_mpc import validate_environment

        validate_environment(cfg)
        if (
            metadata.get("task_variant") != "moving_start"
            or release_trainer
            or load_kind is not None
            or balance_support_scale not in (None, 0)
            or phases not in (None, [0], [0.0])
        ):
            raise ValueError("Moving-start transfer preserves zero-aid road physics and phase zero")
        initial = copy.deepcopy(metadata["task_initialization"])
        path = Path(initial["start_state_file"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != initial["start_state_sha256"]:
            raise ValueError("Moving-start source state changed")
        cfg["d_moving_start"] = initial
        cfg["d_moving_start_contact_settings"] = json.loads((path.parent / "run.json").read_text())[
            "planner"
        ]
    if cfg.get("d_curriculum_fixed_transitions") != 0 or (
        not cfg.get("d_stationary_trainer") and load_kind is None and not preserve_moving_start
    ):
        raise ValueError("Source policy must use the fixed-stand stage-one environment")
    if release_trainer:
        # Rebuild the accepted road model: restore wheel/ground collision and
        # remove BOTH the frame weld and the trainer's extra crank damping.
        cfg.pop("d_stationary_trainer", None)
        cfg["initial_roll_rad"] = 0.0
        cfg["d_curriculum_start_transitions"] = 0
    from bicycle_sim.rl.pedaling_load_curriculum import motion_config, stage_config

    if load_kind is not None:
        if load_scale is None:
            raise ValueError("Load kind needs an explicit scale")
        cfg = stage_config(cfg, load_kind, load_scale)
    if balance_support_scale is not None:
        cfg["d_balance_support_scale"] = balance_support_scale
    if motion_reward:
        original_penalty = cfg["failure_penalty"]
        cfg = motion_config(cfg)
        if preserve_moving_start:
            cfg["failure_penalty"] = max(
                original_penalty, cfg["failure_penalty"] * max(1, cfg["episode_seconds"] / 20)
            )
    if phases is not None:
        cfg["d_start_phases_deg"] = list(phases)
    if not cfg.get("d_stationary_trainer") and cfg.get("speed_objective") is not None:
        cfg["speed_objective"] = road_speed_objective(cfg["speed_objective"])
    from bicycle_sim.rl.d_curriculum import validate_d_config

    validate_d_config(cfg)
    return cfg


def transfer_policy(source, settings, device):
    """Keep both denoisers and normalization; initialize a fresh road critic."""
    base = source.base_policy if isinstance(source, PedalingDppo) else source
    policy = PedalingDppo(base, settings).to(device)
    if isinstance(source, PedalingDppo):
        if settings.ft_denoising_steps != source.dppo_settings.ft_denoising_steps:
            raise ValueError("Transfer must preserve the source fine-tuned denoising schedule")
        policy.actor_ft.load_state_dict(source.actor_ft.state_dict())
    return policy


def preflight_inputs(run, device):
    """Follow checkpoint provenance; these eight rows are only a parity probe."""
    visited = set()
    while run.resolve() not in visited:
        visited.add(run.resolve())
        for name in ("preflight_inputs.npz", "training_labels.npz"):
            path = run / name
            if path.exists():
                with np.load(path) as labels:
                    return tuple(
                        torch.as_tensor(labels[k][:8], dtype=torch.float32, device=device)
                        for k in ("observations", "actions")
                    )
        metadata = json.loads((run / "run.json").read_text())
        if "source_checkpoint" not in metadata:
            break
        run = Path(metadata["source_checkpoint"]).parent
    raise ValueError("Cannot find original normalization/parity probe inputs")


def load_settings(path, args):
    cfg = json.loads(path.read_text())
    if set(cfg) != {"policy", "training"}:
        raise ValueError("Expected policy/training sections")
    policy = DppoSettings(**cfg["policy"])
    training = DppoTrainSettings(**cfg["training"])
    for name in ("iterations", "num_envs", "rollout_chunks", "evaluation_steps"):
        if getattr(args, name, None) is not None:
            training = replace(training, **{name: getattr(args, name)})
    if args.smoke or args.cpu_diagnostic:
        training = replace(
            training,
            iterations=2,
            num_envs=1 if args.cpu_diagnostic else 6,
            rollout_chunks=2 if args.cpu_diagnostic else 8,
            critic_warmup_iterations=1,
            epochs=1,
            batch_size=16,
            evaluation_steps=8 if args.cpu_diagnostic else 32,
            save_interval=1,
            evaluation_interval=2,
        )
    return policy, training


def set_policy_execution_horizon(source, horizon):
    """Explicit queue configuration; denoiser, normalization and output stay intact."""
    if horizon is None:
        return
    if type(horizon) is not int or not 1 <= horizon <= source.settings.prediction_horizon:
        raise ValueError("Execution horizon must lie within the prediction horizon")
    source.settings = replace(source.settings, execution_horizon=horizon)
    if hasattr(source, "base_policy"):
        source.base_policy.settings = source.settings


def override_evaluation_execution(source, horizon, *, preflight_only):
    """Change only the queue length for a zero-update comparison, never weights."""
    if horizon is None:
        return
    if (
        not preflight_only
        or type(horizon) is not int
        or not 1 <= horizon <= source.settings.prediction_horizon
    ):
        raise ValueError(
            "Execution override requires --preflight-only and 1 <= steps <= prediction horizon"
        )
    set_policy_execution_horizon(source, horizon)


def training_preflight(source, policy, observations):
    """Same latent, same deterministic DDIM actions before any optimizer update."""
    generator = torch.Generator(device=observations.device).manual_seed(2026)
    latent = torch.randn(
        (len(observations), source.settings.prediction_horizon, 35),
        device=observations.device,
        generator=generator,
    )
    with torch.no_grad():
        wanted = source.sample(observations, initial_noise=latent)
        actual = policy.sample_chain(observations, initial_noise=latent, explore=False).actions
    difference = float((actual - wanted).abs().max())
    if not np.isfinite(difference) or difference > 2e-5:
        raise ValueError(f"DP -> DPPO deterministic sampling changed before updates: {difference}")
    normalization = all(
        torch.equal(
            getattr(getattr(source, "base_policy", source), k), getattr(policy.base_policy, k)
        )
        for k in (
            "observation_mean",
            "observation_scale",
            "action_mean",
            "action_scale",
            "alpha_bar",
        )
    )
    if not normalization:
        raise ValueError("Pretrained normalization/schedule changed")
    return {
        "deterministic_action_max_error": difference,
        "normalization_identical": True,
        "stochastic_sampler_is_identical_to_il": False,
        "stochastic_settings_identical_to_source_dppo": isinstance(source, PedalingDppo)
        and all(
            getattr(source.dppo_settings, k) == getattr(policy.dppo_settings, k)
            for k in (
                "ft_denoising_steps",
                "eta",
                "min_denoising_std",
                "arm_noise_scale",
                "hand_noise_scale",
                "leg_noise_scale",
                "waist_noise_scale",
            )
        ),
        "optimizer_updates": 0,
    }


def probability_preflight(policy, observations, training):
    """Real noisy samples, then mixed-time training-size grad-enabled forwards."""
    reports = []
    device = observations.device
    k = policy.dppo_settings.ft_denoising_steps
    clip = min(policy.dppo_settings.clip_ratio, policy.dppo_settings.clip_ratio_base)
    for count in sorted({1, min(training.num_envs, 24)}):
        with torch.no_grad():
            obs = observations[torch.arange(count, device=device) % len(observations)]
            sample = policy.sample_chain(
                obs, generator=torch.Generator(device=device).manual_seed(2026 + count)
            )
            old = policy.chain_log_probabilities(obs, sample.chains)
            order = torch.randperm(count * k, generator=torch.Generator().manual_seed(2026)).to(
                device
            )
            order = order.repeat((training.batch_size + len(order) - 1) // len(order))[
                : training.batch_size
            ]
            rows, indices = order // k, order % k
            lengths = torch.full_like(rows, policy.settings.execution_horizon)
            old_reduced = prefix_mean(old[rows, indices], lengths)
        with torch.enable_grad():
            new = policy.log_probability(
                obs[rows], sample.chains[rows, indices], sample.chains[rows, indices + 1], indices
            )
            new_reduced = prefix_mean(new, lengths)
        report = check_probability_consistency(old_reduced, new_reduced, clip)
        reports.append(
            {
                "capture_batch": count,
                "training_batch": training.batch_size,
                "autograd_forward_enabled": True,
                **report,
            }
        )
    return {"passed": True, "optimizer_updates": 0, "cases": reports}


def run(args, policy_settings, training):
    # The complete invocation is guarded, including CUDA probes, sampling,
    # evaluation, likelihood recomputation and optimization. Old running
    # Python processes are unaffected by this new invocation's backend flags.
    with precision_mode("ieee"):
        return run_ieee(args, policy_settings, training)


def run_ieee(args, policy_settings, training):
    exploration_only = getattr(args, "preflight_exploration_only", False)
    if exploration_only and not args.preflight_only:
        raise ValueError(
            "Exploration-only comparison requires --preflight-only; no optimizer updates"
        )
    if not args.dry_run:
        print(
            json.dumps(
                {
                    "stage": "initializing",
                    "cpu_diagnostic": args.cpu_diagnostic,
                    "preflight_only": args.preflight_only,
                }
            ),
            flush=True,
        )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    metadata = json.loads((args.run / "run.json").read_text())
    family = metadata.get("policy_family")
    if family not in (DP_FAMILY, FAMILY):
        raise ValueError("Initialize from a trained pedaling DP or DPPO run")
    if family == FAMILY and not args.release_trainer and args.load_kind is None:
        raise ValueError("DPPO actor transfer currently requires --release-trainer")
    cfg = environment_config(
        metadata,
        training.num_envs,
        release_trainer=args.release_trainer,
        load_kind=args.load_kind,
        load_scale=args.load_scale,
        motion_reward=args.motion_reward,
        phases=getattr(args, "phases", None),
        balance_support_scale=getattr(args, "balance_support_scale", None),
        preserve_moving_start=getattr(args, "preserve_moving_start", False),
    )
    road = not bool(cfg.get("d_stationary_trainer"))
    combined_evaluation = getattr(args, "combined_evaluation", False)
    if combined_evaluation:
        from bicycle_sim.control.pedaling_startup import configured_start_phases

        if len(configured_start_phases(cfg)) != 1:
            raise ValueError("Combined six-stream evaluation requires one configured start phase")
    promotion = getattr(args, "stage_promotion", None)
    if promotion is not None:
        from bicycle_sim.rl.pedaling_promotion import validate_promotion_profile

        promotion = validate_promotion_profile(promotion)
        if not road or not args.curriculum_gate:
            raise ValueError("Stage promotion profiles require a road curriculum gate")
        if (promotion["name"] == "unassisted_final") != (cfg.get("d_balance_support_scale") == 0):
            raise ValueError("Strict final promotion must correspond to zero balance support")
    device = "cpu" if args.cpu_diagnostic else args.device
    source_path = args.run / args.checkpoint
    source = (load_dppo if family == FAMILY else load_diffusion)(source_path, device)
    if policy_settings.ft_denoising_steps > source.settings.inference_steps:
        raise ValueError("Fine-tuned transitions exceed source schedule")
    if source.settings.prediction_horizon != 64:
        raise ValueError("DPPO requires the existing 64-step prediction contract")
    set_policy_execution_horizon(source, training.execution_horizon)
    override_evaluation_execution(
        source,
        getattr(args, "evaluation_execution_horizon", None),
        preflight_only=args.preflight_only,
    )
    first, actions = preflight_inputs(args.run, device)
    observations = first[:, None].repeat(1, source.settings.observation_horizon, 1)
    # The frozen source must not be mutated just to run a CUDA backward probe.
    probe = copy.deepcopy(getattr(source, "base_policy", source)).requires_grad_(True)
    if family == FAMILY:
        probe.denoiser.load_state_dict(source.actor_ft.state_dict())
    convolution = preflight_cuda_diffusion(
        probe, observations[:2], actions[:2, None].expand(-1, 64, -1)
    )
    del probe
    policy = transfer_policy(source, policy_settings, device)
    parity = training_preflight(source, policy, observations)
    likelihood_check = probability_preflight(policy, observations, training)
    if not args.dry_run:
        print(json.dumps({"stage": "initialization_checked", **parity}), flush=True)
        print(
            json.dumps(
                {
                    "stage": "zero_update_probability_checked",
                    "precision": precision_settings(),
                    **likelihood_check,
                }
            ),
            flush=True,
        )
    del source
    if args.dry_run:
        from bicycle_sim.control.pedaling_startup import combined_evaluation_seeds

        print(
            json.dumps(
                {
                    "environment": cfg,
                    "policy": asdict(policy_settings),
                    "training": asdict(training),
                    "initialization": parity,
                    "precision_protocol": PRECISION_PROTOCOL,
                    "update_protocol": UPDATE_PROTOCOL,
                    "precision": precision_settings(),
                    "probability_preflight": likelihood_check,
                    "upstream_commit": UPSTREAM_COMMIT,
                    "maximum_training_transitions": training.iterations
                    * training.rollout_chunks
                    * training.num_envs
                    * policy.settings.execution_horizon,
                    "creates_output": False,
                    "curriculum_gate_enabled": args.curriculum_gate,
                    "evaluation_layout": "combined_six_streams"
                    if combined_evaluation
                    else "sequential_groups",
                    "evaluation_sampling_seeds": combined_evaluation_seeds(cfg, args.seed)
                    if combined_evaluation
                    else None,
                },
                indent=2,
            )
        )
        return
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "preflight_inputs.npz",
        observations=first.cpu().numpy(),
        actions=actions.cpu().numpy(),
    )
    run_meta = {
        "algorithm": "dppo",
        "training_method": "reinforcement_learning",
        "policy_family": FAMILY,
        "diffusion": asdict(policy.settings),
        "action_queue_policy": "per-world; only episode or rollout-batch boundaries shorten a chunk",
        "dppo": asdict(policy_settings),
        "training": asdict(training),
        "environment": cfg,
        "task_variant": "moving_start" if cfg.get("d_moving_start") else "zero_speed_start",
        "task_initialization": cfg.get("d_moving_start"),
        "task_stage": "supported_road_startup" if road else "stationary_pedaling",
        "actor_transfer": family == FAMILY,
        "critic_initialization": "fresh",
        "optimizers_initialization": "fresh",
        "iteration_and_transition_clock": "new stage, starts at zero",
        "support_and_auxiliary_fade": False,
        "upstream": {
            "repository": "https://github.com/irom-princeton/dppo",
            "commit": UPSTREAM_COMMIT,
        },
        "source_checkpoint": str(source_path),
        "source_checkpoint_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "cuda_preflight": convolution,
        "initialization": parity,
        "precision_protocol": PRECISION_PROTOCOL,
        "update_protocol": UPDATE_PROTOCOL,
        "actor_kl_stop_also_stops_critic": False,
        "first_actor_step_probe": "same saved transitions; prefix probability ratio and per-coordinate Gaussian KL",
        "precision": precision_settings(),
        "probability_preflight": likelihood_check,
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "qualification_protocol": ROAD_PROTOCOL if road else CONTACT_ONLY_PROTOCOL,
        "curriculum_gate_enabled": args.curriculum_gate,
        "curriculum_gate_requires_target_speed": args.stage_require_road_speed,
        "stage_promotion": promotion,
        "stage_promotion_protocol": PROMOTION_PROTOCOL if promotion else None,
        "evaluation_layout": "combined_six_streams" if combined_evaluation else "sequential_groups",
        "num_actions": 35,
        "num_observations": 207,
        "whole_body_control": True,
        "hand_control_enabled": True,
        "leg_control_mode": "direct_position",
        "seed": args.seed,
        "backend": "native_cpu_diagnostic" if args.cpu_diagnostic else "mjlab/MuJoCo-Warp",
        "smoke_only": args.smoke or args.cpu_diagnostic,
        "preflight_only": args.preflight_only,
        "dppo_implemented": True,
        "best_selection": "diagnostic only; not a performance result"
        if args.smoke or args.cpu_diagnostic
        else "configured-start fixed-seed validation; supported road requires target vehicle speed"
        if road
        else "configured-start fixed-seed deterministic full-episode validation",
        "initial_noise_seed_does_not_make_gpu_physics_deterministic": True,
        "sources": [str(Path(__file__).resolve()), "src/bicycle_sim/rl/pedaling_dppo.py"],
        "implementation_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__),
                *Path("src/bicycle_sim/rl").glob("pedaling_dppo*.py"),
                *[
                    Path("src/bicycle_sim/rl") / name
                    for name in (
                        "pedaling_load_curriculum.py",
                        "pedaling_promotion.py",
                        "pedaling_evaluation_report.py",
                        "d_contact_reward.py",
                        "d_curriculum.py",
                        "rider_model.py",
                        "rider_gpu_env.py",
                    )
                ],
            ]
        },
    }
    if args.curriculum_gate:
        run_meta["best_selection"] = (
            "stage-qualified episode count, full-budget target-speed score, mean net crank turns"
            if promotion is not None
            else "curriculum-qualified phases, first two turns, mean net turns; final road stage uses target vehicle speed"
        )
    (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    (args.output / "probability_preflight.json").write_text(
        json.dumps(likelihood_check, indent=2) + "\n"
    )

    def save(name, iteration, transitions):
        torch.save(
            checkpoint_payload(policy, iteration=iteration, transitions=transitions),
            args.output / name,
        )

    save("initial.pt", 0, 0)
    if args.cpu_diagnostic:
        from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
        from bicycle_sim.rl.rider_model import build_rider_model

        def make_env(count):
            if count != 1:
                raise ValueError("CPU diagnostic only supports one world")
            return NativePedalingIlEnv(cfg | {"num_envs": 1}, build_rider_model(cfg))
    else:
        from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

        def make_env(count):
            return RiderGpuEnv(cfg | {"num_envs": count}, device=args.device)

    backend = "native" if args.cpu_diagnostic else "gpu"
    from bicycle_sim.control.pedaling_startup import (
        combined_evaluation_seeds,
        configured_start_phases,
        evaluation_world_count,
    )

    combined_seeds = combined_evaluation_seeds(cfg, args.seed) if combined_evaluation else None

    run_meta["initial_phases_deg"] = list(configured_start_phases(cfg))
    run_meta["evaluation_sampling_seeds"] = combined_seeds
    run_meta["generalization_to_other_start_phases_established"] = False
    (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    evaluator = PedalingDppoStand(
        make_env(
            1
            if args.cpu_diagnostic
            else len(combined_seeds)
            if combined_seeds
            else evaluation_world_count(cfg)
        ),
        backend=backend,
        seed=args.seed,
    )
    mujoco.mj_saveLastXML(str(args.output / "scene.xml"), evaluator.env.m)
    best_score = None

    from bicycle_sim.rl.pedaling_load_curriculum import curriculum_score, stage_gate

    def score(result):
        return (
            curriculum_score(result, require_speed=args.stage_require_road_speed, profile=promotion)
            if args.curriculum_gate
            else evaluation_score(result)
        )

    def evaluate(iteration, explore=False, sampling_seed=None):
        actual_seed = args.seed if sampling_seed is None else sampling_seed
        target = (
            args.output
            / "evaluation"
            / f"iteration{iteration:04d}_{'exploration' if explore else 'ddim'}"
        )
        if sampling_seed is not None:
            target = target.with_name(target.name + f"_seed{actual_seed}")
        result = evaluate_policy(
            policy,
            evaluator,
            steps=training.evaluation_steps,
            seed=actual_seed,
            output=target,
            explore=explore,
            promotion_profile=promotion,
            world_seeds=combined_seeds,
        )
        (target / "run.json").write_text(
            json.dumps(
                run_meta
                | {
                    "learning": False,
                    "evaluation": True,
                    "environment": evaluator.cfg,
                    "checkpoint_iteration": iteration,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            json.dumps(
                {
                    "stage": "evaluation_finished",
                    "iteration": iteration,
                    "exploration": explore,
                    "score": score(result),
                    "score_named": dict(
                        zip(
                            (
                                "qualified_full_horizon_episodes",
                                "mean_target_speed_score_0_to_1",
                                "mean_forward_distance_m",
                            )
                            if road
                            and promotion is None
                            and (not args.curriculum_gate or args.stage_require_road_speed)
                            else (
                                "qualified_stage_episodes"
                                if args.curriculum_gate
                                else "qualified_full_horizon_episodes",
                                "mean_target_speed_score_0_to_1"
                                if promotion
                                else "first_two_turns_episodes",
                                "mean_net_crank_turns",
                            ),
                            score(result),
                            strict=True,
                        )
                    ),
                    "actual_net_crank_turns": [
                        e["startup_protocol"]["net_crank_turns"] for e in result["episodes"]
                    ],
                    "required_net_crank_turns": promotion["min_net_crank_turns"]
                    if promotion
                    else result["required_net_crank_turns"],
                    "strict_required_net_crank_turns": result["required_net_crank_turns"],
                    "stage_promotion": result.get("stage_promotion"),
                    "qualified_full_horizon_count": result["qualified_full_horizon_count"],
                    "evaluation_worlds": len(result["episodes"]),
                    "output": str(target),
                }
            ),
            flush=True,
        )
        return result

    gate_trials = []

    def check_gate(result, iteration):
        if not args.curriculum_gate or args.smoke or args.cpu_diagnostic:
            return False
        trial = stage_gate(result, require_speed=args.stage_require_road_speed, profile=promotion)
        print(
            f"[课程晋级检查] seed={args.seed}：通过={trial['passed_count']}/{len(trial['episodes'])}；"
            f"本组要求>={trial['required_count']}/{len(trial['episodes'])}；"
            f"要求完整20s、曲柄净转>={trial['required_net_crank_turns']:g}圈及其他阶段条件。"
            + (
                f"规则={promotion['name']}，末5s速度达标>={promotion['min_tail_speed_fraction']:.0%}，"
                f"全程速度占比={'硬要求' if promotion['require_full_speed'] else '仅观察'}。"
                if promotion
                else ""
            )
            + (
                (
                    "全部采样流满足，可以晋级。"
                    if combined_evaluation
                    else "本组满足，接下来用另一组采样流确认。"
                )
                if trial["passed"]
                else "未满足，继续在当前平衡辅助等级训练。"
            ),
            flush=True,
        )
        trial.update(iteration=iteration, sampling_seed=args.seed, sampling_seeds=combined_seeds)
        gate_trials.append(trial)
        passed = bool(trial["passed"]) if combined_evaluation else False
        if trial["passed"] and not combined_evaluation:
            confirmation = evaluate(iteration, sampling_seed=args.seed + 1)
            confirm_gate = stage_gate(
                confirmation, require_speed=args.stage_require_road_speed, profile=promotion
            )
            confirm_gate.update(iteration=iteration, sampling_seed=args.seed + 1)
            gate_trials.append(confirm_gate)
            passed = confirm_gate["passed"]
            print(
                f"[课程晋级确认] seed={args.seed + 1}：通过={confirm_gate['passed_count']}/{len(confirm_gate['episodes'])}；"
                f"本组要求>={confirm_gate['required_count']}/{len(confirm_gate['episodes'])}；"
                + ("两组均满足，可以进入下一级。" if passed else "确认未通过，继续当前级。"),
                flush=True,
            )
        (args.output / "curriculum_gate.json").write_text(
            json.dumps(
                {
                    "passed": passed,
                    "evaluation_layout": run_meta["evaluation_layout"],
                    "trials": gate_trials,
                },
                indent=2,
            )
            + "\n"
        )
        return passed

    # Critic/actor parameters are untouched in both baseline modes.
    initial = evaluate(0, explore=exploration_only)
    if not args.skip_exploration_preflight and not exploration_only:
        evaluate(0, explore=True)
    best_score = score(initial)
    save("best.pt", 0, 0)
    if args.preflight_only:
        (args.output / "completion.json").write_text(
            json.dumps(
                {"finished": True, "preflight_only": True, "actor_updates": 0, "critic_updates": 0},
                indent=2,
            )
            + "\n"
        )
        return
    gate_passed = check_gate(initial, 0)
    if gate_passed:
        save("passed.pt", 0, 0)
        save("final.pt", 0, 0)
        (args.output / "completion.json").write_text(
            json.dumps(
                {
                    "finished": True,
                    "iteration": 0,
                    "transitions": 0,
                    "actor_updates": 0,
                    "critic_updates": 0,
                    "best_score": best_score,
                    "curriculum_gate_passed": True,
                    "smoke_only": False,
                },
                indent=2,
            )
            + "\n"
        )
        return
    stand = PedalingDppoStand(make_env(training.num_envs), backend=backend, seed=args.seed)
    collector = ChunkCollector(stand, policy, seed=args.seed, gamma=training.gamma)
    actor_optimizer, critic_optimizer = make_optimizers(policy, training)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    history, started = [], time.monotonic()
    iteration = 0
    try:
        for iteration in range(1, training.iterations + 1):
            batch, episodes = collector.collect(training.rollout_chunks)
            metrics = update_policy(
                policy,
                batch,
                actor_optimizer,
                critic_optimizer,
                training,
                iteration=iteration,
                generator=generator,
            )
            row = {
                "iteration": iteration,
                "transitions": collector.transitions,
                "balance_support_scale": cfg.get("d_balance_support_scale", 1.0) if road else None,
                "wall_seconds": time.monotonic() - started,
                "completed_episodes": len(episodes),
                "requested_execution_steps": policy.settings.execution_horizon,
                "completed_episodes_meaning": "本次rollout结束的回合数，并非成功数",
                "rollout_episode_summary": {
                    "early_terminated": sum(e["terminated"] for e in episodes),
                    "contact_failed": sum(e["contact_failure"] for e in episodes),
                    "actual_net_crank_turns": [e["net_crank_turns"] for e in episodes],
                    "net_crank_turns_bins": crank_turn_bins(e["net_crank_turns"] for e in episodes),
                },
                "episodes": episodes,
                **metrics,
            }
            history.append(row)
            with (args.output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(
                json.dumps(
                    training_console_row(row),
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if iteration % training.save_interval == 0:
                save(f"checkpoint_{iteration:04d}.pt", iteration, collector.transitions)
            if iteration % training.evaluation_interval == 0 or iteration == training.iterations:
                result = evaluate(iteration)
                if score(result) > best_score:
                    best_score = score(result)
                    save("best.pt", iteration, collector.transitions)
                gate_passed = check_gate(result, iteration)
                if gate_passed:
                    # Export precisely the policy that passed both sampling
                    # seeds; an earlier lexicographic best may be different.
                    save("passed.pt", iteration, collector.transitions)
                    break
    except (Exception, KeyboardInterrupt) as exc:
        # Preserve the current actor even if a failure happens before the next
        # periodic export. This is a weight recovery point, not an exact resume.
        payload = checkpoint_payload(policy, iteration=iteration, transitions=collector.transitions)
        payload["interrupted"] = True
        torch.save(payload, args.output / "interrupted.pt")
        if hasattr(exc, "report"):
            (args.output / "physics_failure.json").write_text(
                json.dumps(exc.report, indent=2) + "\n"
            )
        (args.output / "completion.json").write_text(
            json.dumps(
                {
                    "finished": False,
                    "iteration": iteration,
                    "transitions": collector.transitions,
                    "interrupted_checkpoint": "interrupted.pt",
                    "error": repr(exc),
                },
                indent=2,
            )
            + "\n"
        )
        raise
    save("final.pt", iteration, collector.transitions)
    torch.save(
        {
            "actor_optimizer": actor_optimizer.state_dict(),
            "critic_optimizer": critic_optimizer.state_dict(),
            "iteration": iteration,
            "transitions": collector.transitions,
        },
        args.output / "optimizer_final.pt",
    )
    (args.output / "completion.json").write_text(
        json.dumps(
            {
                "finished": True,
                "transitions": collector.transitions,
                "actor_updates": sum(r["actor_optimizer_steps"] for r in history),
                "critic_updates": sum(r["critic_optimizer_steps"] for r in history),
                "best_score": best_score,
                "iteration": iteration,
                "curriculum_gate_passed": gate_passed,
                "smoke_only": args.smoke or args.cpu_diagnostic,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", type=Path, required=True, help="Existing diffusion IL or DPPO directory"
    )
    p.add_argument(
        "--release-trainer",
        action="store_true",
        help="Transfer to zero-speed road starts with full roll support and fresh critic/optimizers",
    )
    p.add_argument("--checkpoint", default="final.pt")
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--preserve-moving-start",
        action="store_true",
        help="Keep joint-MPC IL's recorded moving start, zero aid and soft reference-foot error",
    )
    p.add_argument("--iterations", type=int)
    p.add_argument("--num-envs", type=int)
    p.add_argument("--rollout-chunks", type=int)
    p.add_argument("--evaluation-steps", type=int)
    p.add_argument(
        "--evaluation-execution-horizon",
        type=int,
        help="Zero-update --preflight-only comparison; change executed queue length only",
    )
    p.add_argument(
        "--phases",
        type=float,
        nargs="+",
        help="Initial phases in degrees; e.g. --phases 0 fixes every reset to zero degrees",
    )
    p.add_argument(
        "--balance-support-scale",
        type=float,
        help="Fixed roll-support scale for a gated balance stage",
    )
    p.add_argument("--load-kind", choices=("road", "trainer"))
    p.add_argument("--load-scale", type=float)
    p.add_argument(
        "--motion-reward",
        action="store_true",
        help="D v3 signed crank displacement, dense speed and contact deficit costs",
    )
    p.add_argument(
        "--curriculum-gate",
        action="store_true",
        help="End this fixed-load stage after two independent checks of the configured starts pass",
    )
    p.add_argument("--stage-require-road-speed", action="store_true")
    p.add_argument(
        "--stage-promotion", type=json.loads, help="Explicit stage promotion profile JSON"
    )
    p.add_argument(
        "--combined-evaluation",
        action="store_true",
        help="Evaluate both original seed groups together; no second confirmation run",
    )
    p.add_argument(
        "--skip-exploration-preflight",
        action="store_true",
        help="Use for short deterministic load scans",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--smoke", action="store_true", help="Short GPU physics and actor/critic update check"
    )
    p.add_argument(
        "--preflight-only",
        action="store_true",
        help="Zero-update deterministic/exploration closed-loop comparison",
    )
    p.add_argument(
        "--preflight-exploration-only",
        action="store_true",
        help="Only evaluate noisy DPPO sampling; requires --preflight-only",
    )
    p.add_argument(
        "--cpu-diagnostic",
        action="store_true",
        help="Explicit native CPU two-iteration diagnostic; not GPU training",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate initialization on CPU without output or GPU",
    )
    args = p.parse_args()
    if args.preflight_exploration_only and not args.preflight_only:
        p.error("--preflight-exploration-only requires --preflight-only")
    if args.config is None:
        args.config = Path(
            "configs/rl/d_pedaling_dppo_supported_road.json"
            if args.release_trainer or args.load_kind is not None or args.preserve_moving_start
            else "configs/rl/d_pedaling_dppo.json"
        )
    if args.output.exists() or Path(args.checkpoint).name != args.checkpoint:
        p.error("Use a new output directory and a checkpoint filename within --run")
    if args.threads < 1 or args.seed < 0 or (args.smoke and args.cpu_diagnostic):
        p.error("Invalid threads/seed or mutually exclusive diagnostic modes")
    if (args.load_kind is None) != (args.load_scale is None):
        p.error("Supply --load-kind and --load-scale together")
    if args.curriculum_gate and (args.load_kind is None or args.preflight_only):
        p.error("Curriculum training gates require an explicit load stage and optimization")
    if args.stage_require_road_speed and (not args.curriculum_gate or args.load_kind != "road"):
        p.error("Target-speed gates require a road curriculum stage")
    if args.combined_evaluation and not (
        args.load_kind == "road" or args.release_trainer or args.preserve_moving_start
    ):
        p.error("Combined evaluation requires a road environment")
    if not (args.cpu_diagnostic or args.dry_run) and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        p.error("DPPO training requires visible CUDA; no CPU fallback")
    policy, training = load_settings(args.config, args)
    torch.set_num_threads(args.threads)
    if args.dry_run:
        args.device = "cpu"
    try:
        if args.cpu_diagnostic or args.dry_run:
            run(args, policy, training)
        else:
            from bicycle_sim.rl.cuda_context import shared_cuda_stream

            with shared_cuda_stream(args.device):
                run(args, policy, training)
    except Exception as exc:
        if args.output.exists():
            (args.output / "failure.json").write_text(
                json.dumps({"finished": False, "error": repr(exc)}, indent=2) + "\n"
            )
        raise


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.train_pedaling_dppo")
    main()
