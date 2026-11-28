"""Alternating real collection, multi-step WM fit, imagined actor and critic fit.

Adapted to the bicycle from square_mimic's basic reference-conditioned recipe.
Only real policy interaction enters replay. Actor training has no action labels.
"""

import contextlib
import copy
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bicycle_sim.tracking.checkpoint import (
    atomic_save,
    read_checkpoint,
    restore_rng,
    rng_state,
    validate_resume,
)
from bicycle_sim.tracking.env import TrackingEnv
from bicycle_sim.tracking.models import (
    Actor,
    Critic,
    WorldModel,
    dynamics_loss,
    lambda_returns,
    tracking_reward,
)
from bicycle_sim.tracking.reference import FAMILY, Reference, digest, write_json
from bicycle_sim.tracking.replay import Replay


def validate_settings(cfg):
    if type(cfg.get("require_unassisted_road", False)) is not bool:
        raise ValueError("require_unassisted_road must be boolean")
    integers = (
        "future_frames",
        "actor_width",
        "model_width",
        "num_envs",
        "max_vector_steps",
        "model_window",
        "imagination_horizon",
        "wm_batch",
        "actor_batch",
        "wm_updates",
        "critic_epochs",
        "critic_minibatches",
        "replay_capacity",
        "log_interval",
        "save_interval",
        "evaluation_interval",
    )
    for k in integers:
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    for k in ("budget_seconds", "updates_per_vector_step", "actor_lr", "model_lr", "critic_lr"):
        if not math.isfinite(cfg[k]) or cfg[k] <= 0:
            raise ValueError(f"{k} must be finite and positive")
    for k in ("gamma", "lambda", "start_zero_fraction"):
        if not math.isfinite(cfg[k]) or not 0 <= cfg[k] <= 1:
            raise ValueError(f"{k} must be in [0, 1]")
    for k in ("action_noise_std", "smooth_weight", "failure_penalty"):
        if not math.isfinite(cfg[k]) or cfg[k] < 0:
            raise ValueError(f"{k} must be finite and nonnegative")
    from bicycle_sim.tracking.models import DEFAULT_REWARD

    if set(cfg["reward_weights"]) != set(DEFAULT_REWARD):
        raise ValueError("Tracking reward group names differ from the version-one schema")
    if any(
        not math.isfinite(v) or v < 0 for v in cfg["reward_weights"].values()
    ) or not math.isclose(sum(cfg["reward_weights"].values()), 1.0, abs_tol=1e-7):
        raise ValueError("Tracking reward weights must be nonnegative and sum to one")
    if cfg["replay_capacity"] // cfg["num_envs"] < cfg["model_window"]:
        raise ValueError("Replay is smaller than one model window")
    return cfg


def reward(x, action, previous, tau, ref, cfg):
    return tracking_reward(
        x, action, previous, tau, ref, cfg["reward_weights"], cfg["smooth_weight"]
    )


@contextlib.contextmanager
def frozen(*modules):
    flags = [[p.requires_grad for p in m.parameters()] for m in modules]
    try:
        for module in modules:
            module.requires_grad_(False)
        yield
    finally:
        for module, original in zip(modules, flags):
            for p, flag in zip(module.parameters(), original):
                p.requires_grad_(flag)


def finite_step(loss, optimizer, module):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite tracker optimization loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def update_world(model, optimizer, replay, ref, cfg, generator):
    states, actions = replay.windows(cfg["wm_batch"], cfg["model_window"], generator)
    current, losses, groups = states[:, 0], [], {}
    for k in range(actions.shape[1]):
        current = model(current, actions[:, k], ref)
        loss, components = dynamics_loss(current, states[:, k + 1], ref)
        losses.append(loss)
        for name, value in components.items():
            groups.setdefault(name, []).append(value.detach())
    loss = torch.stack(losses).mean()
    norm = finite_step(loss, optimizer, model)
    return dict(
        wm_loss=float(loss.detach()),
        wm_grad_norm=norm,
        **{"wm_" + k: float(torch.stack(v).mean()) for k, v in groups.items()},
    )


def update_actor(actor, critic, model, actor_opt, critic_opt, replay, ref, cfg, generator):
    x, tau = replay.starts(cfg["actor_batch"], generator)
    rewards, values, ends, masks, features, tracks = [], [], [], [], [], []
    alive = ~ref.terminal(tau)
    with frozen(model, critic):
        for _ in range(cfg["imagination_horizon"]):
            feat = ref.features(x, tau)
            action = actor(feat)
            y = model(x, action, ref)
            next_tau = (tau + 1).clamp_max(ref.n)
            r, tracking, _ = reward(y, action, x[..., -35:], next_tau, ref, cfg)
            failure = ref.spec.physical_failure(y)
            end = ref.terminal(next_tau) | failure
            r = r - cfg["failure_penalty"] * failure.to(r.dtype)
            value = critic(ref.critic_features(y, next_tau))
            rewards.append(r * alive)
            values.append(torch.where(end, 0, value))
            ends.append(end | ~alive)
            masks.append(alive)
            tracks.append(tracking * alive)
            features.append(tuple(f.detach() for f in ref.critic_features(x, tau)))
            alive = alive & ~end
            x = torch.where(alive[..., None], y, x)
            tau = next_tau
        rs, vs, dones, mask = map(torch.stack, (rewards, values, ends, masks))
        discounts = cfg["gamma"] ** torch.arange(len(rs), device=x.device, dtype=x.dtype)
        short = (rs * discounts[:, None]).sum(0)
        tail = cfg["gamma"] ** len(rs) * vs[-1] * alive
        actor_loss = -(short + tail).mean() / len(rs)
        actor_norm = finite_step(actor_loss, actor_opt, actor)
    targets = lambda_returns(rs.detach(), vs.detach(), dones, cfg["gamma"], cfg["lambda"])[mask]
    obs = torch.stack([f[0] for f in features])[mask]
    goals = torch.stack([f[1] for f in features])[mask]
    critic_steps = 0
    for _ in range(cfg["critic_epochs"]):
        order = torch.randperm(len(targets), device=x.device, generator=generator)
        for ids in order.chunk(cfg["critic_minibatches"]):
            if not len(ids):
                continue
            critic_loss = (critic((obs[ids], goals[ids])) - targets[ids]).square().mean()
            finite_step(critic_loss, critic_opt, critic)
            critic_steps += 1
    return {
        "actor_loss": float(actor_loss.detach()),
        "actor_grad_norm": actor_norm,
        "critic_loss": float(critic_loss.detach()),
        "critic_optimizer_steps": critic_steps,
        "imagined_control_steps": int(mask.sum()),
        "imagined_tracking": float(torch.stack(tracks).sum().detach() / mask.sum().clamp_min(1)),
        "actor_short_return": float(short.detach().mean()),
        "actor_tail_value": float(tail.detach().mean()),
    }


class Collector:
    def __init__(self, env, actor, ref, cfg, generator):
        self.env, self.actor, self.ref, self.cfg, self.generator = env, actor, ref, cfg, generator
        n, device = env.num_envs, env.device
        self.episode = torch.zeros(n, dtype=torch.long, device=device)
        self.tau = self.starts(n)
        self.start_tau = self.tau.clone()
        self.x = env.reset(torch.arange(n, device=device), self.tau)
        self.returns = torch.zeros(n, device=device)
        self.tracks = torch.zeros(n, device=device)
        self.length = torch.zeros(n, dtype=torch.long, device=device)
        self.completed = 0

    def starts(self, n):
        tau = torch.randint(self.ref.n, (n,), device=self.env.device, generator=self.generator)
        zero = (
            torch.rand(n, device=self.env.device, generator=self.generator)
            < self.cfg["start_zero_fraction"]
        )
        return torch.where(zero, 0, tau)

    @torch.no_grad()
    def collect(self, replay):
        action = self.actor(self.ref.features(self.x, self.tau))
        noise = torch.randn(action.shape, device=self.env.device, generator=self.generator)
        action = (action + self.cfg["action_noise_std"] * noise).clamp(-1, 1)
        y, failed, truncated, _ = self.env.step(action)
        replay.add(self.x, action, y, self.tau, self.episode)
        next_tau = self.tau + 1
        r, tr, _ = reward(y, action, self.x[..., -35:], next_tau, self.ref, self.cfg)
        r -= self.cfg["failure_penalty"] * failed.to(r.dtype)
        self.returns += r
        self.tracks += tr
        self.length += 1
        done = failed | truncated | self.ref.terminal(next_tau)
        self.x, self.tau = y, next_tau
        records = []
        if done.any():
            ids = done.nonzero().flatten()
            for i in ids.tolist():
                records.append(
                    {
                        "start_reference_frame": int(self.start_tau[i]),
                        "steps": int(self.length[i]),
                        "duration_s": float(self.length[i] * self.ref.dt),
                        "mean_tracking": float(self.tracks[i] / self.length[i]),
                        "return_value": float(self.returns[i]),
                        "physical_or_contact_failure": bool(failed[i]),
                        "reference_endpoint_reached": bool(
                            not failed[i] and self.ref.terminal(next_tau[i])
                        ),
                    }
                )
            new_tau = self.starts(len(ids))
            self.x = self.env.reset(ids, new_tau)
            self.tau[ids], self.start_tau[ids] = new_tau, new_tau
            self.returns[ids], self.tracks[ids], self.length[ids] = 0, 0, 0
            self.episode[ids] += 1
            self.completed += len(ids)
        return records, float(tr.mean())


@torch.no_grad()
def evaluate(env, actor, model, ref, cfg, output, *, max_steps=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tau = torch.zeros(1, dtype=torch.long, device=env.device)
    x = env.reset(torch.zeros_like(tau), tau)
    frames = [x[0].cpu().numpy()]
    actions, scores, components, errors, wm_groups = [], [], {}, [], {}
    loads, hands = [], []
    failed = False
    limit = min(ref.n, max_steps) if max_steps is not None else ref.n
    for step in range(limit):
        action = actor(ref.features(x, tau))
        prediction = model(x, action, ref)
        y, failure, truncated, contact = env.step(action)
        tau += 1
        _, score, terms = reward(y, action, x[..., -35:], tau, ref, cfg)
        loss, groups = dynamics_loss(prediction, y, ref)
        errors.append(float(loss))
        for k, value in groups.items():
            wm_groups.setdefault(k, []).append(float(value))
        frames.append(y[0].cpu().numpy())
        actions.append(action[0].cpu().numpy())
        scores.append(float(score[0]))
        loads.append(contact["correct_foot_loaded_fraction"][0].cpu().numpy())
        hands.append(contact["hand_opposed_substep_fraction"][0].cpu().numpy())
        for k, v in terms.items():
            components.setdefault(k, []).append(float(v[0]))
        x = y
        if bool(failure[0]) or bool(truncated[0]) or step + 1 == ref.n:
            failed = bool(failure[0])
            break
    spec = ref.spec
    states = np.asarray(frames)
    actual_q = torch.as_tensor(states[1:, : spec.nq], device=ref.x.device)
    error_q = spec.difference(actual_q, ref.x[1 : len(frames), : spec.nq])
    error_v = (
        torch.as_tensor(states[1:, spec.nq : spec.physical_dim], device=ref.x.device)
        - ref.x[1 : len(frames), spec.nq : spec.physical_dim]
    )

    def rmse(values):
        return float(values.square().mean().sqrt())

    bike = spec.names["bike_root"]["v"]
    crank = spec.names["crank_spin"]["v"]
    result = {
        "reference_completed": bool(len(actions) == ref.n and not failed),
        "evaluation_from_reference_frame": 0,
        "initial_velocity_max": float(abs(frames[0][spec.nq : spec.physical_dim]).max()),
        "executed_steps": len(actions),
        "duration_s": len(actions) * ref.dt,
        "reference_duration_s": ref.n * ref.dt,
        "physical_or_contact_failure": failed,
        "mean_tracking": float(np.mean(scores)),
        "coverage_adjusted_tracking": float(np.sum(scores) / ref.n),
        "tracking_groups": {k: float(np.mean(v)) for k, v in components.items()},
        "mean_one_step_wm_loss": float(np.mean(errors)),
        "one_step_wm_groups": {k: float(np.mean(v)) for k, v in wm_groups.items()},
        "tracking_rmse": {
            "bicycle_position_m": rmse(error_q[:, bike : bike + 3]),
            "bicycle_rotation_rad": rmse(error_q[:, bike + 3 : bike + 6]),
            "bicycle_linear_velocity_mps": rmse(error_v[:, bike : bike + 3]),
            "steering_rad": rmse(error_q[:, spec.names["steer"]["v"]]),
            "crank_unwrapped_rad": rmse(error_q[:, crank]),
            "crank_speed_rad_s": rmse(error_v[:, crank]),
            "robot_joint_rad": rmse(error_q[:, spec.robot_v]),
        },
        "net_crank_turns": float(
            (states[-1, spec.crank_q] - states[0, spec.crank_q]) / (2 * np.pi)
        ),
        "each_foot_loaded_fraction": np.mean(loads, 0).tolist(),
        "each_hand_opposed_fraction": np.mean(hands, 0).tolist(),
        "free_riding_success": False,
        "contact_work_statistics": False,
        "contact_work_reward": False,
    }
    np.savez_compressed(
        output / "trajectory.npz",
        states=states,
        qpos=states[:, : spec.nq],
        qvel=states[:, spec.nq : spec.physical_dim],
        actions=np.asarray(actions),
        time_s=np.arange(len(frames)) * ref.dt,
        reference_qpos=ref.x[: len(frames), : spec.nq].cpu().numpy(),
        tracking=np.asarray(scores),
        **{k: np.asarray(v) for k, v in components.items()},
    )
    write_json(output / "results.json", result)
    return result


def load_run(run, checkpoint="best.pt", device="cpu"):
    run = Path(run)
    meta = json.loads((run / "run.json").read_text())
    if meta["family"] != FAMILY:
        raise ValueError("Unknown tracker policy family")
    if digest(run / "reference" / "reference.json") != meta["reference_manifest_sha256"]:
        raise ValueError("Reference manifest changed after training")
    ref, manifest = Reference.load(run / "reference", meta["settings"]["future_frames"], device)
    payload = torch.load(run / checkpoint, map_location=device, weights_only=True)
    if payload["family"] != FAMILY or payload["reference_sha256"] != manifest["reference_sha256"]:
        raise ValueError("Checkpoint reference mismatch")
    if payload["reference_manifest_sha256"] != meta["reference_manifest_sha256"]:
        raise ValueError("Checkpoint reference manifest mismatch")
    cfg = meta["settings"]
    if payload["settings"] != cfg:
        raise ValueError("Checkpoint and run settings mismatch")
    actor = Actor(ref, cfg["actor_width"]).to(device)
    model = WorldModel(ref, cfg["model_width"]).to(device)
    actor.load_state_dict(payload["actor"])
    model.load_state_dict(payload["world_model"])
    return actor.eval(), model.eval(), ref, manifest, meta


def train(
    reference_path, output, cfg, *, device="cuda:0", seed=42, cpu_diagnostic=False, resume=None
):
    started = time.monotonic()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run output is not empty: {output}")
    validate_settings(cfg)
    torch.manual_seed(seed)
    if cpu_diagnostic:
        torch.set_num_threads(2)
    elif not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. CPU use must be explicit --cpu-diagnostic")
    generator = torch.Generator(device=device).manual_seed(seed)
    ref, manifest = Reference.load(reference_path, cfg["future_frames"], device)
    if cfg.get("require_unassisted_road") and manifest.get("environment_mode") != "unassisted_road":
        raise ValueError(
            "Unassisted configuration requires a reference prepared with --unassisted-road; "
            "the old reference binds a different physical model"
        )
    payload = read_checkpoint(resume) if resume is not None else None
    if payload is not None:
        validate_resume(payload, cfg, manifest, reference_path)
        source_meta = json.loads((Path(resume).parent / "run.json").read_text())
        if source_meta["cpu_diagnostic"] != cpu_diagnostic:
            raise ValueError("Cannot resume across CPU/GPU physics backends")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(reference_path, output / "reference")
    meta = {
        "family": FAMILY,
        "stage": 3,
        "settings": cfg,
        "seed": seed,
        "device": device,
        "cpu_diagnostic": cpu_diagnostic,
        "environment": manifest["environment"],
        "reference_sha256": manifest["reference_sha256"],
        "reference_manifest_sha256": digest(output / "reference" / "reference.json"),
        "observation_dim": ref.observation_dim,
        "action_dim": 35,
        "future_goal_dim": ref.goal_dim,
        "actor_reference_input": "all future n frames, values + errors + endpoint masks",
        "reference_prediction_head": False,
        "evaluation_selection": "coverage-adjusted tracking first; reference clock completion is not tracking success",
        "action_definition": "35 absolute requests; original slew limits",
        "actor_initialization": "random weights, constant first-frame hold-target output bias",
        "reference_actions_as_supervised_labels": False,
        "reference_previous_action_used_as_reset_memory": True,
        "critic_clock": True,
        "real_state_reset": "uniform reference frame with explicit zero-start fraction; cold solver state",
        "wm_supervision": "multi-step open-loop real policy transitions; no reference/imagined transitions in replay",
        "wm_systems": [
            "rider",
            "bike_frame",
            "steer",
            "rear_wheel",
            "front_wheel",
            "crank",
            "both_pedals",
        ],
        "wm_analytic_context": "arm offset14, closure6, leg target12, waist offset3, previous action35",
        "actor_update": "pathwise gradients through frozen WM; discounted tracking + terminal critic",
        "reference_implementation": "/home/firedust/robotarm_research/subprojects/square_mimic/square_mimic",
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "motor_assistance": 0,
        "checkpoints_are_exact_resume": False,
        "resume_from": str(Path(resume).resolve()) if resume is not None else None,
        "resume_semantics": "networks/available optimizers/replay restored; fresh real episodes",
        "environment_mode": manifest.get("environment_mode", "source_physics"),
        "reference_motion_warning": manifest.get("reference_motion_warning"),
        "source_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
    }
    write_json(output / "run.json", meta)
    actor, critic, model = (
        Actor(ref, cfg["actor_width"]).to(device),
        Critic(ref, cfg["actor_width"]).to(device),
        WorldModel(ref, cfg["model_width"]).to(device),
    )
    actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg["actor_lr"])
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg["critic_lr"])
    model_opt = torch.optim.Adam(model.parameters(), lr=cfg["model_lr"])
    counts = {
        "vector_steps": 0,
        "real_control_steps": 0,
        "wm_optimizer_steps": 0,
        "actor_optimizer_steps": 0,
        "critic_optimizer_steps": 0,
        "imagined_control_steps": 0,
        "completed_episodes": 0,
    }
    replay = Replay(cfg["replay_capacity"], cfg["num_envs"], ref.spec.state_dim, device)
    best, last_metrics, update_credit = None, {}, 0.0
    optimizers = {"actor": actor_opt, "critic": critic_opt, "world_model": model_opt}
    if payload is not None:
        actor.load_state_dict(payload["actor"])
        critic.load_state_dict(payload["critic"])
        model.load_state_dict(payload["world_model"])
        counts.update(payload["counters"])
        if "optimizers" in payload:
            for key, optimizer in optimizers.items():
                optimizer.load_state_dict(payload["optimizers"][key])
        if payload.get("replay") is not None:
            replay.load_state_dict(payload["replay"])
        # A new output directory selects its own best evaluated checkpoint.
        meta["source_best_evaluation_score"] = payload.get("best_evaluation_score")
        update_credit = payload.get("update_credit", 0.0)
        if "rng" in payload:
            restore_rng(payload["rng"], generator, device)
        meta.update(
            actor_initialization="checkpoint actor/WM/critic",
            restored_optimizer_state="optimizers" in payload,
            restored_replay=payload.get("replay") is not None,
            starting_counters=copy.deepcopy(counts),
        )
        write_json(output / "run.json", meta)

    def save(name, *, include_replay=False):
        atomic_save(
            {
                "family": FAMILY,
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "world_model": model.state_dict(),
                "settings": cfg,
                "reference_sha256": manifest["reference_sha256"],
                "reference_manifest_sha256": meta["reference_manifest_sha256"],
                "counters": copy.deepcopy(counts),
                "optimizers": {key: opt.state_dict() for key, opt in optimizers.items()},
                "rng": rng_state(generator, device),
                "update_credit": update_credit,
                "best_evaluation_score": best,
                "replay": replay.state_dict() if include_replay else None,
            },
            output / name,
        )

    save("initial.pt")
    env = TrackingEnv(ref, manifest, cfg["num_envs"], device, cpu_diagnostic=cpu_diagnostic)
    evaluation_env = TrackingEnv(ref, manifest, 1, device, cpu_diagnostic=cpu_diagnostic)
    # Save the actual physical model used in this experiment.
    mujoco_save_model(env.m, output / "scene.xml")
    collector = Collector(env, actor, ref, cfg, generator)
    if replay.count:
        # Fresh simulation episodes must not connect to saved replay suffixes.
        collector.episode.copy_(replay.episode.max(0).values + 1)
    collector.completed = counts["completed_episodes"]
    initial_vector_steps = counts["vector_steps"]
    initial_real_steps = counts["real_control_steps"]
    status = "budget_exhausted"
    last_log_time = time.monotonic()
    print(
        json.dumps(
            dict(
                stage="training",
                **counts,
                state_dim=ref.spec.state_dim,
                future_frames=cfg["future_frames"],
                future_seconds=ref.dt * cfg["future_frames"],
                imagination_horizon=cfg["imagination_horizon"],
                imagination_seconds=ref.dt * cfg["imagination_horizon"],
                environment_mode=meta["environment_mode"],
                frame_fixed=env.m.neq > 0,
                lateral_support=env.cfg.get("d_curriculum") is not None
                and not env.cfg.get("d_stationary_trainer"),
                crank_motor_assistance=env.cfg.get("crank_assistance_override"),
                start_zero_fraction=cfg["start_zero_fraction"],
                reference_motion_warning=meta["reference_motion_warning"],
                resume_from=meta["resume_from"],
                restored_optimizer_state=meta.get("restored_optimizer_state", False),
                restored_replay=meta.get("restored_replay", False),
                action_execution_steps=1,
            )
        ),
        flush=True,
    )
    try:
        with (
            (output / "metrics.jsonl").open("w") as log,
            (output / "episodes.jsonl").open("w") as episode_log,
        ):
            for session_step in range(1, cfg["max_vector_steps"] + 1):
                step = initial_vector_steps + session_step
                episodes, collected_tracking = collector.collect(replay)
                for record in episodes:
                    episode_log.write(json.dumps(record) + "\n")
                counts.update(
                    vector_steps=step,
                    real_control_steps=initial_real_steps + session_step * cfg["num_envs"],
                    completed_episodes=collector.completed,
                )
                if replay.ready(cfg["model_window"]):
                    update_credit += cfg["updates_per_vector_step"]
                    while update_credit >= 1 - 1e-9:
                        for _ in range(cfg["wm_updates"]):
                            last_metrics.update(
                                update_world(model, model_opt, replay, ref, cfg, generator)
                            )
                            counts["wm_optimizer_steps"] += 1
                        m = update_actor(
                            actor, critic, model, actor_opt, critic_opt, replay, ref, cfg, generator
                        )
                        counts["actor_optimizer_steps"] += 1
                        counts["critic_optimizer_steps"] += m.pop("critic_optimizer_steps")
                        counts["imagined_control_steps"] += m.pop("imagined_control_steps")
                        last_metrics.update(m)
                        update_credit = max(0.0, update_credit - 1)
                if step % cfg["save_interval"] == 0:
                    save(f"checkpoint_{step:07d}.pt")
                    save("latest.pt", include_replay=True)
                if step % cfg["evaluation_interval"] == 0:
                    result = evaluate(
                        evaluation_env,
                        actor,
                        model,
                        ref,
                        cfg,
                        output / "evaluation" / f"step{step:07d}",
                        max_steps=8 if cpu_diagnostic else None,
                    )
                    score = (
                        result["coverage_adjusted_tracking"],
                        int(result["reference_completed"]),
                        result["mean_tracking"],
                    )
                    if best is None or score > best:
                        best = score
                        save("best.pt")
                    print(
                        json.dumps(
                            dict(stage="evaluation", vector_steps=step, score=score, **result)
                        ),
                        flush=True,
                    )
                if (
                    step % cfg["log_interval"] == 0
                    or session_step == 1
                    or time.monotonic() - last_log_time >= 15
                ):
                    report = dict(
                        stage="training",
                        **counts,
                        wall_seconds=time.monotonic() - started,
                        collected_tracking=collected_tracking,
                        **last_metrics,
                    )
                    log.write(json.dumps(report, allow_nan=False) + "\n")
                    log.flush()
                    episode_log.flush()
                    print(json.dumps(report, allow_nan=False), flush=True)
                    last_log_time = time.monotonic()
                if time.monotonic() - started >= cfg["budget_seconds"]:
                    break
            else:
                status = "max_vector_steps_reached"
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception:
        status = "failed"
        raise
    finally:
        save("final.pt", include_replay=True)
        write_json(
            output / "summary.json",
            dict(
                status=status,
                **counts,
                wall_seconds=time.monotonic() - started,
                best_evaluation_score=best,
                **last_metrics,
            ),
        )
    result = evaluate(
        evaluation_env,
        actor,
        model,
        ref,
        cfg,
        output / "evaluation" / "final",
        max_steps=8 if cpu_diagnostic else None,
    )
    score = (
        result["coverage_adjusted_tracking"],
        int(result["reference_completed"]),
        result["mean_tracking"],
    )
    if best is None or score > best:
        save("best.pt")
        best = score
    write_json(
        output / "summary.json",
        dict(
            status=status,
            **counts,
            wall_seconds=time.monotonic() - started,
            best_evaluation_score=best,
            final_evaluation=result,
            **last_metrics,
        ),
    )
    print(
        json.dumps(dict(stage="finished", status=status, **counts, output=str(output))), flush=True
    )


def mujoco_save_model(model, path):
    # Saving the compiled model avoids mj_saveLastXML's global last-parsed-model cache.
    import mujoco

    mujoco.mj_saveModel(model, str(Path(path).with_suffix(".mjb")))
