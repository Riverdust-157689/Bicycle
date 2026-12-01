"""Paired free-bike phase/residual screening with frozen BC and SAC weights."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from gymnasium.spaces import Box

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.pedaling_env import PedalingGpuEnv
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.skrl_agents import SquashedPolicy, deterministic_actions


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def summarize(rows):
    keys = [
        "seconds",
        "end_speed_mps",
        "crank_turns",
        "reverse_rad",
        "foot_work_J",
        "rear_work_J",
        "contact_fraction",
        "in_band_fraction",
        "support_positive_work_J",
    ]
    result = {
        "episodes": len(rows),
        "completed": sum(r["completed"] for r in rows),
        "qualified": sum(r["qualified"] for r in rows),
    }
    result.update({"mean_" + key: np.mean([r[key] for r in rows], axis=0).tolist() for key in keys})
    result["eligible_for_confirmation"] = (
        result["completed"] == len(rows)
        and min(result["mean_contact_fraction"]) >= 0.8
        and result["mean_reverse_rad"] <= 0.5
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("tmp/pedaling_sac_pilot/final"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--variants", type=Path, help="Explicit variants instead of the default grid"
    )
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    if args.output.exists() or args.repeats < 1 or args.seconds < 5:
        parser.error("Choose a new output directory, positive repeats, and at least five seconds")
    if not torch.cuda.is_available():
        parser.error("Host CUDA access is required")
    variants = (
        json.loads(args.variants.read_text())
        if args.variants
        else [
            {
                "name": f"{control}_lead{lead:g}_scale{scale:g}",
                "control": control,
                "phase_lead_rad": lead,
                "residual_scale_rad": scale,
            }
            for lead in [0.15, 0.35, 0.60, 0.90]
            for control, scale in [("bc", 0.05), ("sac", 0.025), ("sac", 0.05), ("sac", 0.10)]
        ]
    )
    if not variants or any(
        v["control"] not in ("bc", "sac") or v["phase_lead_rad"] <= 0 or v["residual_scale_rad"] < 0
        for v in variants
    ):
        parser.error("Invalid variant specification")
    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text())["task"]
    cfg.update(num_envs=len(variants) * args.repeats, episode_seconds=args.seconds)
    if cfg["num_envs"] > 128:
        parser.error("This screening script limits the batch to 128 worlds")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    sources = [
        Path(__file__),
        Path("src/bicycle_sim/rl/pedaling_env.py"),
        Path("src/bicycle_sim/rl/rider_gpu_env.py"),
        Path(cfg["model_config"]),
        args.checkpoint / "agent.pt",
        args.checkpoint / "checkpoint.json",
        Path(cfg["bc_model_dir"]) / "model.pt",
        Path(cfg["bc_model_dir"]) / "preprocessing.json",
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    write_json(
        args.output / "run.json",
        {
            "command": sys.argv,
            "task": cfg,
            "variants": variants,
            "repeats": args.repeats,
            "evaluation_seed": args.seed,
            "cuda_device": torch.cuda.get_device_name(),
            "weights_frozen": True,
            "sha256": hashes,
        },
    )
    start = time.monotonic()
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        env = PedalingGpuEnv(cfg)
        policy = SquashedPolicy(
            Box(-np.inf, np.inf, shape=(env.num_observations,), dtype=np.float32),
            Box(-1, 1, shape=(13,), dtype=np.float32),
            env.device,
            cfg["hidden_dims"],
        ).to(env.device)
        policy.load_state_dict(
            torch.load(args.checkpoint / "agent.pt", map_location=env.device, weights_only=False)[
                "policy"
            ]
        )
        policy.eval().requires_grad_(False)
        torch.manual_seed(args.seed)
        env.reset(torch.arange(env.num_envs, device=env.device))
        # Same qpos/qvel/ctrl for sample k in every variant, including random heading and roll.
        source_ids = torch.arange(env.num_envs, device=env.device) % args.repeats
        for data in (env.inner.q, env.inner.v, env.inner.sim.data.ctrl[:]):
            data.copy_(data[source_ids].clone())
        env.inner.sim.data.qacc_warmstart[:].zero_()
        env.inner.sim.forward()
        env.inner.update_finger_contacts()
        env.initial_crank.copy_(env.inner.q[:, env.inner.crank_q])
        env.initial_position.copy_(env.inner.q[:, :3])
        env.initial_forward.copy_(
            env.inner.sim.data.xmat[:, env.inner.frame].reshape(-1, 3, 3)[:, :, 0]
        )
        for data in (env.inner.q, env.inner.v, env.inner.sim.data.ctrl[:]):
            torch.testing.assert_close(data, data[source_ids], atol=0, rtol=0)
        initial = {
            "qpos": env.inner.q.cpu().numpy().copy(),
            "qvel": env.inner.v.cpu().numpy().copy(),
            "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
        }
        np.savez_compressed(args.output / "initial_states.npz", **initial)
        mujoco.mj_saveLastXML(str(args.output / "model.xml"), env.model)
        leads = torch.tensor(
            [v["phase_lead_rad"] for v in variants], device=env.device
        ).repeat_interleave(args.repeats)
        scales = torch.tensor(
            [v["residual_scale_rad"] for v in variants], device=env.device
        ).repeat_interleave(args.repeats)
        use_sac = torch.tensor(
            [v["control"] == "sac" for v in variants], device=env.device
        ).repeat_interleave(args.repeats)
        # Helpers accept broadcast parameters; all other physics/reward settings remain scalar.
        env.cfg["max_phase_lead_rad"] = leads
        env.cfg["residual_scale_rad"] = scales[:, None]
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        capped = torch.zeros(env.num_envs, device=env.device)
        action_sum = torch.zeros_like(capped)
        residual_sum = torch.zeros_like(capped)
        counts = torch.zeros_like(capped)
        representative = torch.arange(len(variants), device=env.device) * args.repeats
        rows, trace, state_trace = [], [], []
        obs = env.observe()
        failure = None
        try:
            for step in range(env.inner.max_steps):
                action = deterministic_actions(policy, obs, "sac")
                action[~use_sac] = 0
                alive_before = active.clone()
                obs, _, terminated, truncated, info = env.step(action)
                phase_error = env.phase - (env.inner.q[:, env.inner.crank_q] - env.origin_crank)
                counts += alive_before
                capped += ((phase_error >= leads - 1e-4) & alive_before).float()
                action_sum += action[:, :12].square().mean(-1) * alive_before
                residual_sum += (env.last_target - env.last_nominal).square().mean(
                    -1
                ) * alive_before
                assert env.inner.sim.data.xfrc_applied[:, :, :3].abs().max() == 0
                assert env.inner.sim.data.actuator_force[:, env.inner.crank_act].abs().max() <= 1e-6
                assert torch.isfinite(obs).all()
                trace.append(
                    {
                        "time_s": (step + 1) * env.dt,
                        "active": alive_before[representative].cpu().tolist(),
                        "speed_mps": info["forward_speed"][representative].cpu().tolist(),
                        "crank_turns": info["crank_net_turns"][representative].cpu().tolist(),
                        "foot_work_J": info["foot_net_work_J"][representative].cpu().tolist(),
                        "rear_work_J": info["rear_drive_work_J"][representative].cpu().tolist(),
                        "foot_force_N": info["foot_normal_force_N"][representative].cpu().tolist(),
                        "phase_error_rad": phase_error[representative].cpu().tolist(),
                    }
                )
                state_trace.append(
                    [
                        env.inner.q[representative].cpu().numpy().copy(),
                        env.inner.v[representative].cpu().numpy().copy(),
                        env.inner.sim.data.ctrl[representative].cpu().numpy().copy(),
                    ]
                )
                done = (terminated | truncated).flatten()
                for i in (done & active).nonzero().flatten().tolist():
                    rows.append(
                        {
                            "world": i,
                            "variant": i // args.repeats,
                            "sample": i % args.repeats,
                            "seconds": info["episode_seconds"][i].item(),
                            "completed": bool(truncated[i]),
                            "qualified": bool(info["pedaling_success"][i]),
                            "end_speed_mps": info["forward_speed"][i].item(),
                            "crank_turns": info["crank_net_turns"][i].item(),
                            "reverse_rad": info["crank_reverse_rad"][i].item(),
                            "foot_work_J": info["foot_net_work_J"][i].item(),
                            "rear_work_J": info["rear_drive_work_J"][i].item(),
                            "contact_fraction": info["foot_contact_fraction"][i].cpu().tolist(),
                            "in_band_fraction": info["speed_in_band_fraction"][i].item(),
                            "support_positive_work_J": info["support_positive_work_J"][i].item(),
                            "phase_capped_fraction": (capped[i] / counts[i]).item(),
                            "action_rms": (action_sum[i] / counts[i]).sqrt().item(),
                            "residual_rms_rad": (residual_sum[i] / counts[i]).sqrt().item(),
                            "failures": {
                                k: bool(info[k][i])
                                for k in [
                                    "tilt_failure",
                                    "ground_failure",
                                    "rider_failure",
                                    "penetration_failure",
                                ]
                            },
                        }
                    )
                active &= ~done
                if not active.any():
                    break
                if done.any():
                    obs = env.reset(done.nonzero().flatten())
                if (step + 1) % 100 == 0:
                    print(
                        json.dumps(
                            {
                                "step": step + 1,
                                "active": int(active.sum()),
                                "elapsed_s": time.monotonic() - start,
                            }
                        ),
                        flush=True,
                    )
        except (RiderPhysicsError, RuntimeError, ValueError, AssertionError) as exc:
            failure = {
                "type": type(exc).__name__,
                "message": str(exc),
                "time_s": (len(trace)) * env.dt,
            }
            if isinstance(exc, RiderPhysicsError):
                failure["physics_report"] = exc.report
                torch.save(exc.states, args.output / "physics_failure.pt")
            write_json(args.output / "interruption.json", failure)
        groups = []
        for i, variant in enumerate(variants):
            cohort = [r for r in rows if r["variant"] == i]
            if cohort:
                item = {**variant, **summarize(cohort), "episodes_detail": cohort}
                item.update(
                    {
                        "mean_" + key: float(np.mean([r[key] for r in cohort]))
                        for key in ["phase_capped_fraction", "action_rms", "residual_rms_rad"]
                    }
                )
                groups.append(item)
        eligible = sorted(
            [g for g in groups if g["eligible_for_confirmation"]],
            key=lambda g: min(g["mean_foot_work_J"], g["mean_rear_work_J"]),
            reverse=True,
        )
        baseline = next(v for v in variants if v["control"] == "bc" and v["phase_lead_rad"] == 0.35)
        candidates = [baseline]
        for group in eligible:
            variant = next(v for v in variants if v["name"] == group["name"])
            if variant["name"] not in [v["name"] for v in candidates]:
                candidates.append(variant)
            if len(candidates) >= 3:
                break
        summary = {
            "completed": failure is None and len(rows) == env.num_envs,
            "elapsed_s": time.monotonic() - start,
            "autonomous_balance": False,
            "training_performed": False,
            "groups": groups,
            "confirmation_candidates": candidates,
            "source_files_unchanged": all(
                hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items()
            ),
        }
        write_json(args.output / "summary.json", summary)
        write_json(args.output / "confirmation_variants.json", candidates)
        write_json(args.output / "traces.json", trace)
        if state_trace:
            np.savez_compressed(
                args.output / "representative_states.npz",
                qpos=np.stack([s[0] for s in state_trace]),
                qvel=np.stack([s[1] for s in state_trace]),
                ctrl=np.stack([s[2] for s in state_trace]),
            )
        print(json.dumps({k: v for k, v in summary.items() if k != "groups"}, indent=2), flush=True)
        for group in groups:
            print(
                json.dumps({k: v for k, v in group.items() if k != "episodes_detail"}), flush=True
            )
        if failure:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
