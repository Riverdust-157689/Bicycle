"""CPU audit of stored pulse/feedback trajectories without rerunning their controller."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def read(path):
    return json.loads(path.read_text())


def check(folder):
    run, summary = read(folder / "run.json"), read(folder / "summary.json")
    assert summary["completed"] and summary["source_files_unchanged"]
    assert not (folder / "interruption.json").exists()
    for path, digest in run["sha256"].items():
        snapshot = folder / "sources" / Path(path).name
        source = snapshot if snapshot.exists() else Path(path)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, str(source)
    model = mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
    assert model.neq == 0 and model.geom("ground").id >= 0
    assert model.joint("bike_root").type[0] == mujoco.mjtJoint.mjJNT_FREE
    steer_id = model.joint("steer").id
    assert not np.any(model.actuator_trnid[:, 0] == steer_id)
    aids = np.array([model.actuator(name).id for name in run["joint_names"]])
    hand_ids = np.array([i for i in range(model.nu) if "hand" in model.actuator(i).name])
    motor = model.actuator("crank_drive").id
    pairs, variants = run["pairs"], run["variants"]
    with np.load(folder / "initial_states.npz") as f:
        initial = {k: f[k].copy() for k in f.files}
    for key, value in initial.items():
        shaped = value.reshape(len(variants), pairs, -1)
        np.testing.assert_array_equal(shaped, np.broadcast_to(shaped[0], shaped.shape))
    with np.load(folder / "states.npz") as s:
        for key in s.files:
            assert np.isfinite(s[key]).all(), key
        time, alive = s["time_s"], s["active"]
        np.testing.assert_allclose(time, np.arange(1, len(time)+1)*0.02, atol=1e-9)
        assert len(time) == summary["steps"]
        assert s["action"].shape == (len(time), len(variants)*pairs, 17)
        assert s["action"][:, :pairs].max() == s["action"][:, :pairs].min() == 0
        if "pulse_start" not in run or run.get("basis"):
            np.testing.assert_array_equal(s["action"][:, :, 14:], 0)
        assert np.max(np.abs(s["ctrl"][:, :, motor])) == 0
        np.testing.assert_allclose(s["ctrl"][:, :, hand_ids],
                                  np.broadcast_to(initial["ctrl"][:, hand_ids], s["ctrl"][:, :, hand_ids].shape),
                                  atol=1e-6, rtol=0)
        limits = np.r_[np.full(14, .5*run["task"]["arm_action_scale"]),
                       np.array([.35,.25,.35])*run["task"]["waist_action_scale"]]
        offsets = s["ctrl"][:, :, aids] - initial["ctrl"][:, aids]
        assert np.max(np.abs(offsets)-limits) < 2e-6
        rate_limits = np.r_[np.full(14,.08),np.full(3,.04)]
        consecutive = alive[1:] & alive[:-1]
        differences = np.abs(np.diff(s["ctrl"][:,:,aids],axis=0))
        assert np.max(np.where(consecutive[:,:,None],differences,0)-rate_limits)<2e-6
        vectors = np.repeat(np.asarray(run["vectors"]), pairs, axis=0)
        if "pulse_start" in run:
            phase = (time-.02-run["pulse_start"])/run["pulse_duration"]
            pulse = np.where((phase>=0)&(phase<=1),.5*(1-np.cos(2*np.pi*phase)),0)
            expected = run["amplitude"]*pulse[:,None,None]*vectors[None,:,:]
            np.testing.assert_allclose(s["action"], expected, atol=1e-7)
            assert len(time) == summary["expected_steps"] and not summary["episodes_terminated"]
            assert alive.all()
            before = (time>=run["pulse_start"]-.2)&(time<run["pulse_start"]-1e-8)
            window = (time>=run["pulse_start"])&(time<=run["pulse_start"]+run["pulse_duration"]+.3+1e-8)
            for j, row in enumerate(summary["responses"]):
                ids = slice(j*pairs,(j+1)*pairs)
                assert row["response_valid"] and alive[window,ids].all()
                assert row["survived"] == pairs
                np.testing.assert_allclose(row["both_hands_fraction"],s["both_hands"][:,ids].mean(),atol=1e-6)
                for key,field in (("foot_work_J","end_foot_work_delta_J"),("speed_mps","end_speed_delta_mps")):
                    np.testing.assert_allclose(row[field],(s[key][-1,ids]-s[key][-1,:pairs]).mean(),atol=1e-6)
                for key in ("steer_rad","roll_rad","roll_rate"):
                    delta = s[key][:,ids]-s[key][:,:pairs]
                    delta -= delta[before].mean(0)
                    np.testing.assert_allclose(row[key+"_response_by_sample"],delta[window].mean(0),atol=1e-7)
                    np.testing.assert_allclose(row[key+"_response_rms"],np.sqrt(np.mean(delta[window]**2)),atol=1e-7)
        else:
            def param(key):
                return np.repeat([v[key] for v in variants],pairs)
            u = np.clip(param("sign")*(param("kp")*s["command_roll"]+param("kd")*s["command_roll_rate"]),
                        -run["limit"],run["limit"])
            np.testing.assert_allclose(s["scalar_command"], u, atol=2e-6)
            np.testing.assert_allclose(s["action"], u[:,:,None]*vectors[None,:,:], atol=2e-6)
            np.testing.assert_allclose(s["command_roll"][1:][consecutive],s["roll_rad"][:-1][consecutive],atol=1e-6)
            np.testing.assert_allclose(s["command_roll_rate"][1:][consecutive],s["roll_rate"][:-1][consecutive],atol=1e-6)
            if run["task"]["support_strength"] == 0:
                np.testing.assert_array_equal(s["support_torque_Nm"],0)
            for group in summary["groups"]:
                assert group["completed"] == sum(r["completed"] for r in group["episodes_detail"])
                for row in group["episodes_detail"]:
                    i = row["world"]
                    ids = np.flatnonzero(alive[:,i])
                    np.testing.assert_array_equal(ids,np.arange(len(ids)))
                    np.testing.assert_allclose(row["seconds"],len(ids)*.02,atol=1e-6)
                    np.testing.assert_allclose(row["max_abs_roll_rad"],np.abs(s["roll_rad"][ids,i]).max(),atol=1e-6)
                    np.testing.assert_allclose(row["both_hands_fraction"],s["both_hands"][ids,i].mean(),atol=1e-6)
                    np.testing.assert_allclose(row["saturated_fraction"],(np.abs(s["scalar_command"][ids,i])>=run["limit"]-1e-6).mean(),atol=1e-6)
                    np.testing.assert_allclose(row["speed_in_band_fraction"],((s["speed_mps"][ids,i]>=1.5)&(s["speed_mps"][ids,i]<=2.5)).mean(),atol=1e-6)
                    for key in ("foot_work_J","rear_work_J","speed_mps"):
                        np.testing.assert_allclose(row[key],s[key][ids[-1],i],atol=1e-5)
                    assert row["completed"] == (not row["failures"] and len(ids)==summary["expected_steps"])
                for key in ("seconds","max_abs_roll_rad","both_hands_fraction","saturated_fraction", "foot_work_J","rear_work_J","speed_mps"):
                    np.testing.assert_allclose(group["mean_"+key],np.mean([r[key] for r in group["episodes_detail"]]))
    validation = dict(passed=True, worlds=len(variants)*pairs, frames=len(time),
                      frozen_weights_hash_verified=True, identical_paired_initial_states=True,
                      free_frame=True, equality_constraints=0, direct_steering_actuator=False,
                      crank_motor_control=0, fingers_fixed=True, commands_recomputed=True,
                      actuator_offset_and_rate_bounds=True, first_episode_metrics_recomputed=True,
                      support_strength=run["task"]["support_strength"])
    (folder / "validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(str(folder),json.dumps(validation))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories",type=Path,nargs="+")
    for folder in p.parse_args().directories:
        check(folder)


if __name__=="__main__":
    main()
