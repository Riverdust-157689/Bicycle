"""Read-only DPPO GPU likelihood audit, safe to run beside an existing training process."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.rl.dppo_precision import precision_mode, precision_settings
from bicycle_sim.rl.dppo_probability_audit import (
    capture,
    compare,
    density,
    layouts,
    recompute,
    state_digest,
    storage_replay,
)
from bicycle_sim.rl.pedaling_dppo import load_dppo
from bicycle_sim.rl.pedaling_mixed import digest


def load_histories(run, settings, history_path=None):
    path = history_path or run / "evaluation/iteration0000_ddim/first_decision.npz"
    with np.load(path) as data:
        history = np.array(data["history"], dtype=np.float32, copy=True)
    sources = [
        {
            "path": str(path.resolve()),
            "sha256": digest(path),
            "kind": "recorded_actual_history",
            "rows": len(history),
        }
    ]
    pools = [history]
    probe = run / "preflight_inputs.npz"
    if probe.exists():
        with np.load(probe) as data:
            observations = np.array(data["observations"], dtype=np.float32, copy=True)
        pools.append(np.repeat(observations[:, None], settings.observation_horizon, axis=1))
        sources.append(
            {
                "path": str(probe.resolve()),
                "sha256": digest(probe),
                "kind": "recorded_probe_observation_repeated_as_history",
                "rows": len(observations),
            }
        )
    pool = np.concatenate(pools)
    if (
        pool.shape[1:] != (settings.observation_horizon, settings.observation_dim)
        or not np.isfinite(pool).all()
        or not len(pool)
    ):
        raise ValueError("Expected finite recorded histories with the policy's observation shape")
    return torch.from_numpy(pool), sources


def save_report(output, report):
    temporary = output / "results.tmp.json"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output / "results.json")
    lines = [
        "# 冻结 DPPO 概率一致性诊断",
        "",
        "无物理仿真、无优化器更新；同一采样结果被重复计算密度。",
        "default 与 ieee 各自生成并保存采样；不拿不同精度下的两份样本直接比较概率。",
        "storage_replay 使用保存观测和人工回合边界，检查实际采集器的数据保存与索引，不是任务 rollout。",
        "",
        "|精度|采集批量|检查路径|clip@0.001|概率比均值|最大绝对log-ratio|",
        "|---|---:|---|---:|---:|---:|",
    ]
    for item in report["cases"]:
        for name, result in item["checks"].items():
            lines.append(
                f"|{item['precision']}|{item['capture_batch']}|{name}|"
                f"{result['clip_fraction']['0.001']:.2%}|{result['mean_ratio']:.8f}|"
                f"{result['max_abs_log_ratio']:.3g}|"
            )
    (output / "results.md").write_text("\n".join(lines) + "\n")


def run(args):
    source = args.run / args.checkpoint
    source_hash = digest(source)
    policy = load_dppo(source, args.device).requires_grad_(False).eval()
    history_pool, observation_sources = load_histories(args.run, policy.settings, args.history)
    history_pool = history_pool.to(args.device)
    original_state = state_digest(policy)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "finished": False,
        "source_checkpoint": str(source.resolve()),
        "source_sha256": source_hash,
        "actor_updates": 0,
        "critic_updates": 0,
        "physical_simulation": False,
        "live_training_modified": False,
        "cpu_diagnostic_only": args.cpu_diagnostic,
        "device": args.device,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "seed": args.seed,
        "threads": args.threads,
        "precisions": args.precisions,
        "gpu": torch.cuda.get_device_name(args.device) if not args.cpu_diagnostic else None,
        "stream": "warp_owned_torch_stream" if not args.cpu_diagnostic else "cpu",
        "original_precision": precision_settings(),
        "dppo": asdict(policy.dppo_settings),
        "diffusion": asdict(policy.settings),
        "observation_sources": observation_sources,
        "minibatch_size": args.minibatch_size,
        "capture_batches": args.capture_batches,
        "likelihood_reduction": "mean over executed prefix and action dimensions, matching training",
        "implementation_sha256": {
            str(path): digest(path)
            for path in [
                Path(__file__),
                Path("src/bicycle_sim/rl/dppo_probability_audit.py"),
                *Path("src/bicycle_sim/rl").glob("pedaling_dppo*.py"),
            ]
        },
        "cases": [],
    }
    try:
        for mode in args.precisions:
            with precision_mode(mode) as actual_precision:
                for count in args.capture_batches:
                    print(
                        f"[概率诊断] 精度={mode}；采集批量={count}；Actor/Critic 零更新；无物理仿真",
                        flush=True,
                    )
                    obs = history_pool[torch.arange(count, device=args.device) % len(history_pool)]
                    data = capture(policy, obs, args.seed + count)
                    sampled = density(
                        data["reference_mean"], data["reference_std"], data["following"]
                    )
                    checks = {
                        "sampler_vs_saved_logp": compare(
                            sampled, data["old_log_probs"], data["durations"]
                        )
                    }
                    variants = layouts(data["indices"], count, args.minibatch_size, args.seed)
                    for name, batches in variants.items():
                        checks[name] = recompute(policy, data, batches)
                    for name in ("same_batch_same_time", "large_batch_mixed_time"):
                        checks[name + "_grad_enabled"] = recompute(
                            policy, data, variants[name], grad_enabled=True
                        )
                    if not args.skip_storage_replay and count == max(args.capture_batches):
                        checks["collector_storage_replay"] = storage_replay(
                            policy, obs, args.seed, args.minibatch_size
                        )
                    item = {
                        "precision": mode,
                        "actual_precision": actual_precision,
                        "capture_batch": count,
                        "sampling_seed": args.seed + count,
                        "checks": checks,
                    }
                    np.savez_compressed(
                        args.output / f"capture_{mode}_batch{count:03d}.npz",
                        **{k: v.cpu().numpy() for k, v in data.items()},
                    )
                    report["cases"].append(item)
                    save_report(args.output, report)
                    for name, result in checks.items():
                        print(
                            f"[概率诊断结果] {mode}/{count}/{name}："
                            f"clip@0.001={result['clip_fraction']['0.001']:.2%}；"
                            f"ratio均值={result['mean_ratio']:.8f}；"
                            f"最大|log-ratio|={result['max_abs_log_ratio']:.3g}",
                            flush=True,
                        )
                    del data, sampled
        report["weights_unchanged"] = state_digest(policy) == original_state
        report["source_file_unchanged"] = digest(source) == source_hash
        if not report["weights_unchanged"] or not report["source_file_unchanged"]:
            raise RuntimeError("Frozen actor or source file changed during audit")
        report["finished"] = True
        report["zero_update_clipping_detected"] = any(
            result["clip_fraction"]["0.001"] > 0
            for case in report["cases"]
            for result in case["checks"].values()
        )
        if not args.cpu_diagnostic:
            report["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
        save_report(args.output, report)
    except Exception as exc:
        report["error"] = repr(exc)
        save_report(args.output, report)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        type=Path,
        default=Path(
            "runs/d_road_A_dppo_grouped_balance_v1_seed42/stages/stage00_road1000_attempt001"
        ),
    )
    p.add_argument("--checkpoint", default="initial.pt")
    p.add_argument(
        "--history", type=Path, help="Override recorded first_decision.npz (must contain history)"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--capture-batches", type=int, nargs="+", default=[1, 3, 24])
    p.add_argument("--minibatch-size", type=int, default=128)
    p.add_argument(
        "--precisions", nargs="+", choices=["default", "ieee"], default=["default", "ieee"]
    )
    p.add_argument("--skip-storage-replay", action="store_true")
    p.add_argument("--cpu-diagnostic", action="store_true")
    args = p.parse_args()
    if (
        args.output.exists()
        or Path(args.checkpoint).name != args.checkpoint
        or args.seed < 0
        or args.threads < 1
        or args.minibatch_size < 1
        or min(args.capture_batches) < 1
        or len(set(args.capture_batches)) != len(args.capture_batches)
        or len(set(args.precisions)) != len(args.precisions)
    ):
        p.error("Use a new output, filename checkpoint, unique cases and positive counts")
    if args.cpu_diagnostic:
        args.device = "cpu"
    elif not args.device.startswith("cuda") or not torch.cuda.is_available():
        p.error("Visible CUDA required; CPU checks need explicit --cpu-diagnostic")
    torch.set_num_threads(args.threads)
    if not args.cpu_diagnostic:
        from bicycle_sim.rl.cuda_context import shared_cuda_stream

        context = shared_cuda_stream(args.device)
    else:
        context = nullcontext()
    with context:
        run(args)


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.audit_dppo_probability")
    main()
