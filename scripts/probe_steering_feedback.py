"""Paired roll-feedback experiments through physical arm actuators; no learning."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.upper_balance_env import UpperBalanceGpuEnv


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/rl/upper_balance_sac.json"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--basis", type=Path, action="append", required=True)
    p.add_argument("--kp", type=float, nargs="+", default=[5, 15, 30])
    p.add_argument("--kd", type=float, nargs="+", default=[0.5, 2, 5])
    p.add_argument("--wrong-sign", action="store_true")
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--support", type=float, default=0.35)
    p.add_argument("--limit", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=2042)
    args = p.parse_args()
    if (args.output.exists() or args.pairs < 2 or args.seconds < 1
            or not 0 < args.limit <= 1 or not 0 <= args.support <= 1
            or any(v < 0 or not np.isfinite(v) for v in args.kp + args.kd)):
        p.error("Use a new directory, positive gains, pairs>=2, seconds>=1 and bounded limits")
    if not torch.cuda.is_available():
        p.error("Host CUDA access is required")
    variants = [dict(name="hold", basis=None, kp=0, kd=0, sign=0)]
    vectors = [np.zeros(17)]
    basis_names = None
    for path in args.basis:
        basis = json.loads(path.read_text())
        v = np.asarray(basis["steering_vector_normalized"])
        if v.shape != (17,) or not np.isfinite(v).all() or np.abs(v).max() > 1.000001:
            p.error("Invalid steering vector")
        if np.abs(v[14:]).max() != 0:
            p.error("This experiment keeps waist targets unchanged")
        if basis_names is not None and basis_names != basis["joint_names"]:
            p.error("Basis joint orders differ")
        basis_names = basis["joint_names"]
        settings = [(kp, kd, -1) for kp in args.kp for kd in args.kd]
        if args.wrong_sign:
            settings.append((15, 2, 1))
        for kp, kd, sign in settings:
            variants.append(dict(name=f"{path.stem}_p{kp:g}_d{kd:g}_s{sign:+d}",
                                 basis=str(path), kp=kp, kd=kd, sign=sign))
            vectors.append(v)
    cfg = json.loads(args.config.read_text())
    cfg.update(num_envs=len(variants) * args.pairs, seed=args.seed,
               episode_seconds=max(5., args.seconds + 0.04), support_strength=args.support)
    if cfg["num_envs"] > 128:
        p.error("Batch limited to 128 worlds")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    leg_task = json.loads((Path(cfg["leg_checkpoint"]) / "checkpoint.json").read_text())["task"]
    files = [Path(__file__), args.config, *args.basis,
             Path("src/bicycle_sim/rl/upper_balance_env.py"),
             Path("src/bicycle_sim/rl/pedaling_env.py"),
             Path("src/bicycle_sim/rl/rider_gpu_env.py"), Path(leg_task["model_config"]),
             Path(cfg["leg_checkpoint"]) / "agent.pt",
             Path(cfg["leg_checkpoint"]) / "checkpoint.json",
             Path(leg_task["bc_model_dir"]) / "model.pt",
             Path(leg_task["bc_model_dir"]) / "preprocessing.json"]
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (args.output / "sources").mkdir()
    for f in files:
        if f.suffix in (".py", ".json"):
            shutil.copyfile(f, args.output / "sources" / f.name)
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        env = UpperBalanceGpuEnv(cfg)
        assert env.joint_names == basis_names
        assert env.model.neq == 0
        torch.manual_seed(args.seed)
        env.reset(torch.arange(env.num_envs, device=env.device))
        source = torch.arange(env.num_envs, device=env.device) % args.pairs
        for value in (env.inner.q, env.inner.v, env.inner.sim.data.ctrl[:]):
            value.copy_(value[source].clone())
        env.inner.sim.data.qacc_warmstart[:].zero_()
        env.inner.sim.forward()
        env.inner.update_finger_contacts()
        env.leg_env.initial_position.copy_(env.inner.q[:, :3])
        env.leg_env.initial_crank.copy_(env.inner.q[:, env.inner.crank_q])
        env.leg_env.initial_forward.copy_(
            env.inner.sim.data.xmat[:, env.inner.frame].reshape(-1, 3, 3)[:, :, 0])
        initial = {"qpos": env.inner.q.cpu().numpy().copy(),
                   "qvel": env.inner.v.cpu().numpy().copy(),
                   "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy()}
        np.savez_compressed(args.output / "initial_states.npz", **initial)
        mujoco.mj_saveLastXML(str(args.output / "model.xml"), env.model)
        write_json(args.output / "run.json", dict(
            command=sys.argv, task=cfg, variants=variants, pairs=args.pairs,
            vectors=np.asarray(vectors).tolist(), limit=args.limit, seed=args.seed,
            seconds=args.seconds, dt=env.dt, joint_names=env.joint_names,
            control_law="u=clip(sign*(kp*roll+kd*roll_rate),-limit,+limit); upper=u*vector",
            gain_units="normalized upper command per radian and per radian/second",
            frozen_weights=True, sha256=hashes))
        vectors_t = torch.tensor(np.asarray(vectors), dtype=torch.float32,
                                 device=env.device).repeat_interleave(args.pairs, 0)
        def parameter(key):
            return torch.tensor([v[key] for v in variants], device=env.device,
                                dtype=torch.float32).repeat_interleave(args.pairs)
        kp, kd, sign = (parameter(k) for k in ("kp", "kd", "sign"))
        active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        frames, endings, failure = [], {}, None
        try:
            for step in range(round(args.seconds / env.dt)):
                R, _, omega = env.inner.state()
                roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
                rate = omega[:, 0]
                scalar = (sign * (kp * roll + kd * rate)).clamp(-args.limit, args.limit)
                action = scalar[:, None] * vectors_t
                alive = active.clone()
                before = dict(command_roll=roll.cpu().numpy().copy(),
                              command_roll_rate=rate.cpu().numpy().copy(),
                              scalar_command=scalar.cpu().numpy().copy())
                _, _, terminated, truncated, info = env.step(action)
                R, _, omega = env.inner.state()
                assert env.inner.sim.data.xfrc_applied[:, :, :3].abs().max() == 0
                frame = dict(
                    **before, qpos=env.inner.q.cpu().numpy().copy(),
                    qvel=env.inner.v.cpu().numpy().copy(),
                    ctrl=env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
                    action=action.cpu().numpy().copy(), active=alive.cpu().numpy().copy(),
                    roll_rad=torch.atan2(R[:, 2, 1], R[:, 2, 2]).cpu().numpy().copy(),
                    roll_rate=omega[:, 0].cpu().numpy().copy(),
                    steer_rad=info["steer_angle"].cpu().numpy().copy(),
                    speed_mps=info["forward_speed"].cpu().numpy().copy(),
                    foot_work_J=info["foot_net_work_J"].cpu().numpy().copy(),
                    rear_work_J=info["rear_drive_work_J"].cpu().numpy().copy(),
                    both_hands=info["both_hands_contact"].cpu().numpy().copy(),
                    support_torque_Nm=info["support_torque_Nm"].cpu().numpy().copy())
                frames.append(frame)
                done = (terminated | truncated).flatten()
                for i in (done & active).nonzero().flatten().tolist():
                    endings[i] = {k: bool(info[k][i]) for k in (
                        "tilt_failure", "ground_failure", "rider_failure", "penetration_failure")}
                active &= ~done
                if not active.any():
                    break
                if done.any():
                    env.reset(done.nonzero().flatten())
                if (step + 1) % 100 == 0:
                    print(f"t={(step+1)*env.dt:.2f}s alive={int(active.sum())}/{env.num_envs}", flush=True)
        except (RiderPhysicsError, RuntimeError, ValueError, AssertionError) as exc:
            failure = dict(type=type(exc).__name__, message=str(exc), last_valid_time_s=len(frames)*env.dt)
            if isinstance(exc, RiderPhysicsError):
                failure["physics_report"] = exc.report
                torch.save(exc.states, args.output / "physics_failure.pt")
            write_json(args.output / "interruption.json", failure)
        arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]} if frames else {}
        np.savez_compressed(args.output / "states.npz", **arrays,
                            time_s=np.arange(1, len(frames)+1)*env.dt)
        groups = []
        if arrays:
            for j, variant in enumerate(variants):
                rows = []
                for i in range(j*args.pairs, (j+1)*args.pairs):
                    ids = np.flatnonzero(arrays["active"][:, i])
                    last = ids[-1]
                    row = dict(world=i, seconds=float(len(ids)*env.dt),
                               completed=bool(active[i] and failure is None),
                               failures=endings.get(i, {}),
                               max_abs_roll_rad=float(np.abs(arrays["roll_rad"][ids, i]).max()),
                               both_hands_fraction=float(arrays["both_hands"][ids, i].mean()),
                               saturated_fraction=float((np.abs(arrays["scalar_command"][ids,i])>=args.limit-1e-6).mean()),
                               speed_in_band_fraction=float(((arrays["speed_mps"][ids,i]>=1.5)&(arrays["speed_mps"][ids,i]<=2.5)).mean()))
                    for key in ("foot_work_J", "rear_work_J", "speed_mps"):
                        row[key] = float(arrays[key][last, i])
                    rows.append(row)
                groups.append(dict(**variant, completed=sum(r["completed"] for r in rows),
                                   episodes_detail=rows, **{
                                       "mean_"+k: float(np.mean([r[k] for r in rows])) for k in (
                                           "seconds", "max_abs_roll_rad", "both_hands_fraction",
                                           "saturated_fraction", "foot_work_J", "rear_work_J", "speed_mps")}))
        summary = dict(completed=failure is None, expected_steps=round(args.seconds/env.dt),
                       steps=len(frames), groups=groups,
                       source_files_unchanged=all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
                                                  for f,h in hashes.items()))
        write_json(args.output / "summary.json", summary)
        print(json.dumps({k:v for k,v in summary.items() if k!="groups"}), flush=True)
        for g in groups:
            print(json.dumps({k:v for k,v in g.items() if k!="episodes_detail"}), flush=True)
        if failure:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
