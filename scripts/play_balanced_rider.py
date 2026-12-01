"""View recorded balance trajectories or run frozen leg policies with arm feedback."""

import argparse
import contextlib
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np


def read(path):
    return json.loads(path.read_text())


def select_world(run, controller, group, sample):
    if not 0 <= sample < run["pairs"]:
        raise ValueError(f"sample must be between 0 and {run['pairs']-1}")
    for j, variant in enumerate(run["variants"]):
        if group is not None:
            match = variant["name"] == group
        else:
            match = (variant["kp"] == controller["kp"]
                     and variant["kd"] == controller["kd"]
                     and variant["sign"] == controller["sign"])
        if match:
            return j * run["pairs"] + sample, variant["name"]
    raise ValueError("Requested controller/group is absent from the saved run")


def recorded_frames(folder, world, seconds):
    with np.load(folder / "initial_states.npz") as initial:
        yield dict(time=0., **{k: initial[k][world].copy() for k in ("qpos", "qvel", "ctrl")})
    with np.load(folder / "states.npz") as states:
        # Decompress each array once rather than once per display frame.
        q, v, ctrl = (states[k][:, world].copy() for k in ("qpos", "qvel", "ctrl"))
        active, times = states["active"][:, world], states["time_s"]
        for i, t in enumerate(times):
            if not active[i] or t > seconds + 1e-8:
                break
            yield dict(time=float(t), qpos=q[i], qvel=v[i], ctrl=ctrl[i])


@contextlib.contextmanager
def live_frames(folder, run, controller, world, seconds):
    import torch

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.upper_balance_env import UpperBalanceGpuEnv

    if not torch.cuda.is_available():
        raise RuntimeError("Policy mode requires host CUDA; trajectory mode runs on CPU")
    # The physical task is rebuilt from code, so reject changed inputs rather than
    # silently displaying a different experiment under the old validation label.
    for path, digest in run["sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Recorded experiment input changed: {path}")
    cfg = run["task"].copy()
    cfg.update(num_envs=1, episode_seconds=max(5., seconds + .04), support_strength=0.)
    if cfg["leg_checkpoint"] != controller["leg_checkpoint"]:
        raise ValueError("Controller and run reference different leg weights")
    torch.set_num_threads(1)
    torch.manual_seed(run["seed"])
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        env = UpperBalanceGpuEnv(cfg)
        assert env.joint_names == controller["joint_names"] and env.model.neq == 0
        np.testing.assert_allclose(.5 * cfg["arm_action_scale"],
                                   controller["arm_target_offset_scale_rad"])
        np.testing.assert_allclose(env.dt, controller["dt"])
        env.reset(torch.tensor([0], device=env.device))
        with np.load(folder / "initial_states.npz") as initial:
            for key, dst in (("qpos",env.inner.q), ("qvel",env.inner.v),
                             ("ctrl",env.inner.sim.data.ctrl[:])):
                dst[0] = torch.as_tensor(initial[key][world], device=env.device,
                                         dtype=dst.dtype)
        env.inner.sim.data.qacc_warmstart[:].zero_()
        env.inner.sim.forward()
        env.inner.update_finger_contacts()
        env.leg_env.initial_position.copy_(env.inner.q[:,:3])
        env.leg_env.initial_crank.copy_(env.inner.q[:,env.inner.crank_q])
        env.leg_env.initial_forward.copy_(
            env.inner.sim.data.xmat[:,env.inner.frame].reshape(-1,3,3)[:,:,0])
        vector = torch.tensor(controller["steering_vector_normalized"],
                              dtype=torch.float32, device=env.device)[None,:]
        assert vector[:,14:].abs().max() == 0

        def snapshot(t, done=False, failures=None):
            return dict(time=t, qpos=env.inner.q[0].cpu().numpy().copy(),
                        qvel=env.inner.v[0].cpu().numpy().copy(),
                        ctrl=env.inner.sim.data.ctrl[0].cpu().numpy().copy(),
                        done=done, failures=failures or {})

        def frames():
            yield snapshot(0.)
            for step in range(round(seconds/env.dt)):
                R, _, omega = env.inner.state()
                roll = torch.atan2(R[:,2,1],R[:,2,2])
                u = (controller["sign"]*(controller["kp"]*roll
                     + controller["kd"]*omega[:,0])).clamp(
                         -controller["limit"],controller["limit"])
                _, _, terminated, truncated, info = env.step(u[:,None]*vector)
                assert env.inner.sim.data.xfrc_applied[:,:,:3].abs().max() == 0
                assert info["support_torque_Nm"].abs().max() == 0
                done = bool((terminated | truncated).any())
                failures = {k:bool(info[k][0]) for k in (
                    "tilt_failure","ground_failure","rider_failure","penetration_failure")}
                yield snapshot((step+1)*env.dt, done, failures)
                if done:
                    break
        iterator = frames()
        try:
            yield iterator
        finally:
            iterator.close()


def show_pose(model, data, frame):
    for key in ("qpos", "qvel", "ctrl"):
        value = frame[key]
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key} at {frame['time']}s")
        getattr(data,key)[:] = value
    data.time = frame["time"]
    # Display geometry only. Policy mode integrates on GPU, trajectory mode does
    # not integrate dynamics. Neither path calls CPU mj_step.
    mujoco.mj_kinematics(model,data)
    mujoco.mj_comPos(model,data)
    mujoco.mj_camlight(model,data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("tmp/upper_feedback_zero_holdout30"))
    p.add_argument("--controller",type=Path)
    p.add_argument("--mode",choices=("trajectory","policy"),default="trajectory")
    p.add_argument("--group",help="Named recorded group, e.g. hold; trajectory mode only")
    p.add_argument("--sample",type=int,default=0)
    p.add_argument("--seconds",type=float,default=30.)
    p.add_argument("--speed",type=float,default=1.)
    p.add_argument("--loop",action="store_true",help="Loop the recorded trajectory")
    p.add_argument("--headless",action="store_true",help="Check/run without a GUI or pacing")
    p.add_argument("--report",type=Path,help="Optional new JSON report; existing files are preserved")
    args=p.parse_args()
    if (args.seconds<=0 or args.speed<=0 or not np.isfinite([args.seconds,args.speed]).all()
            or (args.report and args.report.exists())
            or (args.mode=="policy" and (args.loop or args.group))
            or (args.headless and args.loop)):
        p.error("Use positive seconds/speed, a new report, and loop/group only for GUI trajectories")
    controller=read(args.controller or args.run/"controller_p30_d2.json")
    run=read(args.run/"run.json")
    if run["task"]["support_strength"] != 0:
        p.error("This player expects a validated zero-support experiment")
    world,label=select_world(run,controller,args.group,args.sample)
    model=mujoco.MjModel.from_xml_path(str(args.run/"model.xml"))
    data=mujoco.MjData(model)
    frame_id=model.body("bike_frame").id
    crank=int(model.joint("crank_spin").qposadr[0])
    with np.load(args.run/"initial_states.npz") as initial:
        initial_crank=initial["qpos"][world,crank]
    # The plane is infinite physically; enlarge its finite display patch in memory.
    model.geom_size[model.geom("ground").id,:2]=100.
    if args.mode=="policy":
        manager=live_frames(args.run,run,controller,world,args.seconds)
    else:
        manager=contextlib.nullcontext(recorded_frames(args.run,world,args.seconds))
    count,last,viewer=0,None,None
    paused=[False]
    def key_callback(key):
        if key==32: paused[0]=not paused[0]
    with manager as frames, contextlib.ExitStack() as stack:
        if not args.headless:
            from mujoco import viewer as mj_viewer
            viewer=stack.enter_context(mj_viewer.launch_passive(
                model,data,key_callback=key_callback,show_left_ui=False,show_right_ui=False))
            with viewer.lock():
                viewer.cam.distance=3.5
                viewer.cam.azimuth=90
                viewer.cam.elevation=-15
        while True:
            if viewer and not viewer.is_running(): break
            if viewer and paused[0]:
                viewer.sync()
                time.sleep(.02)
                continue
            started=time.perf_counter()
            frame=next(frames,None)
            if frame is None:
                if args.loop:
                    frames=recorded_frames(args.run,world,args.seconds)
                    continue
                break
            if viewer:
                with viewer.lock():
                    show_pose(model,data,frame)
                    viewer.cam.lookat[:]=data.xpos[frame_id]+np.array([.35,0,.8])
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                                  mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  f"{args.mode} | {label} | sample {args.sample}\n"
                                  f"t={frame['time']:.2f}s | crank={(data.qpos[crank]-initial_crank)/(2*np.pi):.2f} turns\n"
                                  "support=0 | crank motor=0 | SPACE: pause",None))
                viewer.sync()
            else:
                show_pose(model,data,frame)
            last,count=frame,count+1
            if viewer:
                time.sleep(max(0, .02/args.speed-(time.perf_counter()-started)))
    result=dict(mode=args.mode,group=label,sample=args.sample,frames=count,
                last_time_s=last["time"] if last else None,
                policy_inference=args.mode=="policy",cpu_dynamics_steps=0,
                physics_backend="MuJoCo-Warp CUDA" if args.mode=="policy" else "saved states; no dynamics",
                terminated=bool(last and last.get("done",False)),
                failures=last.get("failures",{}) if last else {},headless=args.headless)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
