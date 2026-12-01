"""Check GPU task interfaces and reset isolation before learning."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.pedaling_env import PedalingGpuEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/rl/pedaling_residual_sac.json")
    )
    parser.add_argument("--output", type=Path, default=Path("tmp/pedaling_env_smoke"))
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if not torch.cuda.is_available():
        parser.error("CUDA is required; no CPU physics fallback")
    cfg = json.loads(args.config.read_text())
    cfg["num_envs"] = args.num_envs
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        env = PedalingGpuEnv(cfg)
        before = env.inner.q[1:].clone()
        env.reset(torch.tensor([0], device=env.device))
        torch.testing.assert_close(before, env.inner.q[1:], atol=0, rtol=0)
        trace = []
        for i in range(args.steps):
            action = torch.zeros(env.num_envs, 13, device=env.device)
            if i >= args.steps // 2:
                action = (torch.randn_like(action) * 0.1).clamp(-1, 1)
            obs, reward, term, trunc, info = env.step(action)
            assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
            assert obs.shape == (env.num_envs, env.num_observations)
            assert env.inner.sim.data.xfrc_applied[:, :, :3].abs().max() == 0
            assert env.inner.sim.data.actuator_force[:, env.inner.crank_act].abs().max() <= 1e-6
            assert (env.last_target - env.last_nominal).abs().max() <= cfg[
                "residual_scale_rad"
            ] + 1e-5
            phase_error = env.phase - (env.inner.q[:, env.inner.crank_q] - env.origin_crank)
            assert phase_error.max() <= cfg["max_phase_lead_rad"] + 1e-5
            assert phase_error.min() >= -cfg["max_phase_lag_rad"] - 1e-5
            trace.append(
                {
                    "step": i,
                    "mean_reward": reward.mean().item(),
                    "mean_speed_mps": info["forward_speed"].mean().item(),
                    "mean_crank_turns": info["crank_net_turns"].mean().item(),
                    "done": int((term | trunc).sum().item()),
                }
            )
            ids = (term | trunc).flatten().nonzero().flatten()
            env.reset(ids)
        np.savez_compressed(
            args.output / "final_states.npz",
            qpos=env.inner.q.cpu().numpy(),
            qvel=env.inner.v.cpu().numpy(),
            ctrl=env.inner.sim.data.ctrl.cpu().numpy(),
        )
        report = {
            "passed": True,
            "backend": "MuJoCo-Warp GPU",
            "num_envs": env.num_envs,
            "num_actions": env.num_actions,
            "num_observations": env.num_observations,
            "checks": [
                "partial reset isolation",
                "finite state/reward",
                "no support force",
                "zero crank torque",
                "bounded residuals",
                "bounded phase lead/lag",
            ],
            "trace": trace,
        }
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report | {"trace": "see results.json"}, indent=2))


if __name__ == "__main__":
    main()
