"""Train versioned road leg BC policies; labels never control a BC rollout."""

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

LEG_NAMES = [
    f"{side}_{part}_joint"
    for side in ("left", "right")
    for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def network(input_dim=27):
    return nn.Sequential(
        nn.Linear(input_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 12)
    )


def features(q, v, qids, vids, crank_q, crank_v, previous_target=None):
    """Absolute hinge angle, same before-action state convention in fitting and rollout."""
    angle = q[..., crank_q]
    raw = np.concatenate(
        (
            q[..., qids],
            v[..., vids],
            np.sin(angle)[..., None],
            np.cos(angle)[..., None],
            v[..., crank_v, None],
        ),
        axis=-1,
    )
    return raw if previous_target is None else np.concatenate((raw, previous_target), axis=-1)


def actor_features(env, meta):
    if meta.get("input_kind") == "simulator_207":
        return env.observe()
    angle = env.q[:, env.crank_q]
    values = [
        env.q[:, env.maps["leg_q"]],
        env.v[:, env.maps["leg_v"]],
        angle.sin()[:, None],
        angle.cos()[:, None],
        env.v[:, env.spins[0], None],
    ]
    if meta.get("uses_previous_leg_target", False):
        values.append(env.leg_target)
    return torch.cat(values, -1)


def decoded_target(env, policy, meta, mean, scale, ym, ys):
    prediction = policy((actor_features(env, meta) - mean) / scale) * ys + ym
    if meta.get("target_representation", "absolute") == "delta":
        prediction = env.leg_target + prediction
    return prediction


def accepted_source(output):
    manifest = json.loads((output / "collect/manifest.json").read_text())
    accepted = [a for a in manifest["attempts"] if a["result"]["qualified_demonstration"]]
    if not accepted:
        raise ValueError("No complete qualified road demonstrations; BC training is disabled")
    path = Path(accepted[0]["path"])
    return path if path.is_absolute() else output / path


def train(
    output,
    *,
    updates=10000,
    seed=42,
    fit_name="leg_bc",
    startup_weight=1.0,
    correction_runs=(),
    initial_fit=None,
    correction_fraction=0.2,
    learning_rate=3e-4,
    target_history=False,
    target_representation="absolute",
    full_observation=False,
):
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    source = accepted_source(output)
    config = json.loads((source / "run.json").read_text())["environment"]
    model, _, _, maps = build_rider_model(config)
    qids, vids = maps["leg_q"], maps["leg_v"]
    joint_names = [model.joint(int(model.dof_jntid[i])).name for i in vids]
    if joint_names != LEG_NAMES:
        raise ValueError("Leg joint order differs from the declared contract")
    cq = int(model.joint("crank_spin").qposadr[0])
    cv = int(model.joint("crank_spin").dofadr[0])
    data = np.load(source / "demonstrations.npz")
    if not bool(data["qualified_demonstration"].all()):
        raise ValueError("Unqualified labels cannot enter this first BC fit")
    upper = data["actions"][:, np.r_[0:20, 32:35]]
    if np.max(np.abs(upper)) > 1e-8:
        raise ValueError("Upper-body targets moved in this supposedly leg-only demonstration")
    previous_targets = data["leg_target_before"].astype(np.float32)
    x = features(
        data["qpos_before"],
        data["qvel_before"],
        qids,
        vids,
        cq,
        cv,
        previous_targets if target_history else None,
    ).astype(np.float32)
    if full_observation:
        x = data["observations"].astype(np.float32)
    y = data["leg_target_after"].astype(np.float32)
    actual_angles = data["qpos_before"][:, qids].astype(np.float32)
    original_count = len(x)
    correction_provenance = []
    seen_corrections = set()
    for folder in correction_runs:
        from road_leg_corrections import correction_arrays

        for raw, provenance in correction_arrays(folder, config):
            if provenance["sha256"] in seen_corrections:
                raise ValueError("Duplicate correction labels were supplied")
            seen_corrections.add(provenance["sha256"])
            x = np.concatenate(
                (
                    x,
                    (
                        raw["observations"]
                        if full_observation
                        else features(
                            raw["qpos_before"],
                            raw["qvel_before"],
                            qids,
                            vids,
                            cq,
                            cv,
                            raw["leg_target_before"] if target_history else None,
                        )
                    ).astype(np.float32),
                )
            )
            y = np.concatenate((y, raw["leg_target_after"].astype(np.float32)))
            actual_angles = np.concatenate(
                (actual_angles, raw["qpos_before"][:, qids].astype(np.float32))
            )
            previous_targets = np.concatenate(
                (previous_targets, raw["leg_target_before"].astype(np.float32))
            )
            correction_provenance.append(provenance)
    correction_count = len(x) - original_count
    if correction_runs and not correction_count:
        raise ValueError("Requested corrections contain no accepted training rows")
    if (
        x.shape != (len(y), 207 if full_observation else 39 if target_history else 27)
        or y.shape[1] != 12
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid state/target arrays")
    destination = output / fit_name
    destination.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-3)
    target_offset = previous_targets if target_representation == "delta" else np.zeros_like(y)
    labels = y - target_offset
    ym, ys = (
        labels.mean(0),
        np.maximum(labels.std(0), 0.005 if target_representation == "delta" else 0.05),
    )
    if initial_fit:
        previous = json.loads((output / initial_fit / "preprocessing.json").read_text())
        if (
            previous["physical_model_fingerprint"] != model_fingerprint(model)
            or previous["joint_names"] != LEG_NAMES
            or previous["architecture"] != [x.shape[1], 64, 64, 12]
            or previous.get("target_representation", "absolute") != target_representation
            or previous["crank_convention"]
            != "absolute crank_spin hinge angle; no initial-angle subtraction"
        ):
            raise ValueError("Initialization physical model or joint order differs")
        mean, scale, ym, ys = [
            np.array(previous[k], dtype=np.float32)
            for k in ("input_mean", "input_scale", "output_mean_rad", "output_scale_rad")
        ]
    nx = torch.tensor((x - mean) / scale)
    ny = torch.tensor((labels - ym) / ys)
    weights = torch.ones(len(nx))
    weights[:50] = startup_weight
    policy = network(x.shape[1])
    if initial_fit:
        policy.load_state_dict(
            torch.load(output / initial_fit / "model.pt", map_location="cpu", weights_only=True)
        )
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    history = []
    started = time.monotonic()

    def metrics(section=slice(None)):
        with torch.no_grad():
            prediction = policy(nx).numpy() * ys + ym + target_offset
        error = np.abs(prediction[section] - y[section])
        return {
            "mean_absolute_error_rad": float(error.mean()),
            "mean_absolute_error_deg": float(np.rad2deg(error).mean()),
            "joint_mae_deg": np.rad2deg(error.mean(0)).tolist(),
            "maximum_absolute_error_deg": float(np.rad2deg(error).max()),
            "p95_absolute_error_deg": float(np.rad2deg(np.quantile(error, 0.95))),
        }

    before = metrics()
    before_original = metrics(slice(0, original_count))
    before_correction = metrics(slice(original_count, None)) if correction_count else None
    for update in range(1, updates + 1):
        batch = min(256, len(nx))
        if correction_count:
            extra = max(1, min(batch - 1, round(batch * correction_fraction)))
            ids = torch.cat(
                (
                    torch.randint(original_count, (batch - extra,)),
                    original_count + torch.randint(correction_count, (extra,)),
                )
            )
        else:
            ids = torch.randint(len(nx), (batch,))
        loss = ((policy(nx[ids]) - ny[ids]).square().mean(-1) * weights[ids]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update % 1000 == 0 or update == updates:
            row = {
                "update": update,
                "training": metrics(),
                "wall_seconds": time.monotonic() - started,
            }
            history.append(row)
            print(json.dumps({"event": "BC_fit", **row}), flush=True)
            torch.save(policy.state_dict(), destination / "model.pt")
            torch.save(
                {
                    "model": policy.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                    "update": update,
                },
                destination / "training_state.pt",
            )
            write(destination / "history.json", history)
    feature_names = (
        [n + "/actual_rad" for n in LEG_NAMES]
        + [n + "/velocity_rad_s" for n in LEG_NAMES]
        + ["sin(absolute_crank_rad)", "cos(absolute_crank_rad)", "crank_speed_rad_s"]
    )
    if target_history:
        feature_names += [n + "/previous_target_rad" for n in LEG_NAMES]
    if full_observation:
        feature_names = [f"RiderGpuEnv.observe()[{i}]" for i in range(207)]
    preprocessing = {
        "architecture": [x.shape[1], 64, 64, 12],
        "uses_previous_leg_target": target_history,
        "target_representation": target_representation,
        "input_kind": "simulator_207"
        if full_observation
        else "proprioception_and_controller_state",
        "contains_simulation_privileged_features": full_observation,
        "activation": "tanh",
        "input_mean": mean.tolist(),
        "input_scale": scale.tolist(),
        "output_mean_rad": ym.tolist(),
        "output_scale_rad": ys.tolist(),
        "feature_order": feature_names,
        "joint_names": LEG_NAMES,
        "target": "same control step leg_target_after; actual slew-limited target sent to servos",
        "crank_convention": "absolute crank_spin hinge angle; no initial-angle subtraction",
        "leg_qpos_indices": qids.tolist(),
        "leg_qvel_indices": vids.tolist(),
        "crank_qpos_index": cq,
        "crank_qvel_index": cv,
        "leg_limits_rad": model.actuator_ctrlrange[maps["leg_act"]].tolist(),
        "physical_model_fingerprint": model_fingerprint(model),
    }
    write(destination / "preprocessing.json", preprocessing)
    baseline = np.abs(actual_angles - y)
    report = {
        "training_method": "behavior_cloning",
        "learning_rate": learning_rate,
        "initial_fit": initial_fit,
        "initial_weights_sha256": sha(output / initial_fit / "model.pt") if initial_fit else None,
        "optimizer_initialization": "new Adam; policy weights optionally initialized from existing fit",
        "normalization_frozen_from_initial_fit": bool(initial_fit),
        "original_rows": original_count,
        "correction_rows": correction_count,
        "correction_provenance": correction_provenance,
        "correction_batch_fraction": correction_fraction if correction_count else 0,
        "before_original": before_original,
        "after_original": metrics(slice(0, original_count)),
        "before_correction": before_correction,
        "after_correction": metrics(slice(original_count, None)) if correction_count else None,
        "startup_first_50_steps_loss_weight": startup_weight,
        "seed": seed,
        "updates": updates,
        "training_rows": len(x),
        "training_episodes": 1,
        "validation_mode": "training_fit_only; correction branches share source rollout; no independent validation episode",
        "source_run": str(source),
        "source_sha256": sha(source / "demonstrations.npz"),
        "before": before,
        "after": metrics(),
        "current_angle_baseline_mae_deg": float(np.rad2deg(baseline).mean()),
        "previous_target_baseline_mae_deg": float(np.rad2deg(np.abs(previous_targets - y)).mean()),
        "training_wall_seconds": time.monotonic() - started,
        "environment": config,
        "model_sha256": sha(destination / "model.pt"),
        "closed_loop_success": "not evaluated by this fit",
    }
    write(destination / "results.json", report)
    print(
        json.dumps(
            {
                "event": "BC_training_finished",
                **{
                    k: report[k]
                    for k in (
                        "before",
                        "after",
                        "current_angle_baseline_mae_deg",
                        "training_rows",
                        "training_wall_seconds",
                    )
                },
            }
        ),
        flush=True,
    )


def evaluate(
    output,
    *,
    device="cuda:0",
    seed=42,
    evaluation_name="bc_evaluation",
    fit_name="leg_bc",
    controllers=("hold", "current_angle", "bc"),
    seconds=20,
    repeats=1,
):
    from bicycle_sim.cli.collect_supported_road_mpc import collect_attempt
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_dataset import build_start
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    directory = output / fit_name
    meta = json.loads((directory / "preprocessing.json").read_text())
    fitted = json.loads((directory / "results.json").read_text())
    cfg = fitted["environment"] | {"num_envs": 1, "seed": seed}
    built = build_rider_model(cfg)
    if model_fingerprint(built[0]) != meta["physical_model_fingerprint"]:
        raise ValueError("BC evaluation physics differs from training data")
    settings = PedalingMpcSettings(
        **json.loads((output / "planner_h32_e12_legs_only.json").read_text())
    )
    policy = network(meta["architecture"][0]).to(device).eval()
    policy.load_state_dict(
        torch.load(directory / "model.pt", map_location=device, weights_only=True)
    )
    mean = torch.tensor(meta["input_mean"], device=device)
    scale = torch.tensor(meta["input_scale"], device=device)
    ym = torch.tensor(meta["output_mean_rad"], device=device)
    ys = torch.tensor(meta["output_scale_rad"], device=device)
    reference = (
        np.load(accepted_source(output) / "demonstrations.npz") if "replay" in controllers else None
    )

    class BcController:
        def __init__(self, env, kind):
            self.execution = env
            self.kind = kind
            self.settings = replace(settings, execute_steps=12)
            self.execution_contacts = PedalingContactMonitor(1, device, settings)
            self.last_clone_check = {
                "applicable": False,
                "reason": "one-world actor; no MPC cloning",
            }

        def reset_feedback(self):
            pass

        def check_clone_consistency(self):
            return self.last_clone_check

        def extra_execution_fields(self):
            return {}

        def plan(self, **kwargs):
            env = self.execution
            if self.kind == "replay":
                index = int(env.length[0])
                return torch.tensor(reference["actions"][index : index + 1], device=device), {
                    "controller": "reference_action_replay_diagnostic",
                    "teacher_labels_used": True,
                }
            a = torch.zeros((1, 35), device=device)
            target = (
                decoded_target(env, policy, meta, mean, scale, ym, ys)
                if self.kind == "bc"
                else (
                    env.q[:, env.maps["leg_q"]] if self.kind == "current_angle" else env.leg_target
                )
            )
            if self.kind == "phase_reference":
                from bicycle_sim.rl.rider_gpu_env import phase_reference

                target = phase_reference(env.q[:, env.crank_q] + 0.08, env.maps["leg_table"])
            a[:, LEG] = normalized_joint_targets(target, env.leg_limits)
            return a, {
                "controller": self.kind,
                "prediction_horizon": 1,
                "teacher_labels_used": False,
            }

        def execute(self, action):
            self.execution_contacts.begin_step()
            return self.execution.step(action, substep_callback=self.execution_contacts.sample_gpu)

    if Path(evaluation_name).name != evaluation_name:
        raise ValueError("Evaluation name must be a single directory name")
    destination = output / evaluation_name
    destination.mkdir(exist_ok=False)
    results = []
    with shared_cuda_stream(device), torch.no_grad():
        torch.set_num_threads(1)
        env = RiderGpuEnv(cfg, device=device)
        env._planning_pedal_halfsize = torch.tensor(
            env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=device
        )
        for repeat, kind in [(i, k) for i in range(repeats) for k in controllers]:
            controller = BcController(env, kind)
            q, ctrl, initialization = build_start(built, 0)
            result = collect_attempt(
                destination / (kind if repeats == 1 else f"{kind}_repeat{repeat:02d}"),
                env,
                controller,
                q,
                ctrl,
                {
                    "environment": cfg,
                    "phase_deg": 0,
                    "seed": seed,
                    "controller": kind,
                    "repeat": repeat,
                    "teacher_labels_used_in_control": kind == "replay",
                    "initialization": initialization,
                    "model_sha256": sha(directory / "model.pt"),
                },
                deadline=time.monotonic() + 600,
                requested_steps=round(seconds / env.dt),
            )
            results.append({"controller": kind, "repeat": repeat, **result})
            write(
                destination / "results.json",
                {
                    "episodes": results,
                    "support_enabled": True,
                    "free_riding_success": False,
                    "same_reset_as_training": True,
                    "repeat_count": repeats,
                    "repeat_scope": "identical reset; backend repeatability, not independent held-out seeds",
                    "evaluation_kind": "closed_loop_repeat_of_training_reset; no generalization claim",
                },
            )
    print(json.dumps({"event": "BC_evaluation_finished", "episodes": results}), flush=True)
