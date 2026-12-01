"""Independently validate the upper-body task, paired cohorts and SAC continuation state."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    run, result = read(directory / "run.json"), read(directory / "results.json")
    interface = read(directory / "interface.json")
    cfg = read(directory / "final/checkpoint.json")["task"]

    def promotion_from_records(rows):
        count = sum(
            r["completed"]
            and r["speed_in_band_fraction"] >= 0.9
            and r["max_abs_roll_rad"] <= cfg["promotion_max_roll_rad"]
            and r["both_hands_fraction"] >= cfg["promotion_hands_fraction"]
            and min(r["foot_work_J"], r["rear_work_J"])
            >= cfg["promotion_min_power_W"] * r["seconds"]
            for r in rows
        )
        return (
            len(rows) == cfg["eval_pairs"]
            and count / len(rows) >= cfg["promotion_success_fraction"]
        )

    assert interface["passed"] and interface["actions"] == 17 and interface["observations"] == 249
    assert result["completed"] and result["policy_updated"]
    assert read(directory / "frozen_weights_check.json")["passed"]
    for path, digest in run["sha256"].items():
        p = Path(path)
        snapshot = directory / "sources" / p.name
        actual = snapshot if snapshot.exists() else p
        assert hashlib.sha256(actual.read_bytes()).hexdigest() == digest, str(actual)
    checkpoint = torch.load(directory / "final/agent.pt", map_location="cpu", weights_only=False)
    updates = int(next(iter(checkpoint["policy_optimizer"]["state"].values()))["step"])
    assert updates > 0 and checkpoint["entropy_optimizer"]["state"]
    for name in ["policy", "critic_1", "critic_2", "target_critic_1", "target_critic_2"]:
        assert all(torch.isfinite(v).all() for v in checkpoint[name].values())
    replay = torch.load(directory / "final/replay.pt", map_location="cpu", weights_only=True)
    assert replay["num_envs"] == cfg["num_envs"]
    if not replay["filled"]:
        assert replay["memory_index"] == result["vector_steps"]
    continuation = None
    if run["resume"]:
        parent = Path(run["resume"])
        previous = torch.load(parent / "agent.pt", map_location="cpu", weights_only=False)
        previous_updates = int(next(iter(previous["policy_optimizer"]["state"].values()))["step"])
        assert updates - previous_updates == result["new_transitions"] // cfg["num_envs"]
        old_replay = torch.load(parent / "replay.pt", map_location="cpu", weights_only=True)
        prefix_kept = None
        if not old_replay["filled"] and not replay["filled"]:
            for key, value in old_replay["tensors"].items():
                torch.testing.assert_close(
                    value, replay["tensors"][key][: len(value)], atol=0, rtol=0
                )
            prefix_kept = True
        continuation = {
            "policy_updates_before_after": [previous_updates, updates],
            "replay_prefix_preserved": prefix_kept,
        }
    evaluations, initial_reference, policy_interface = [], None, None
    for folder in sorted((directory / "final_eval").iterdir()):
        report, settings = read(folder / "evaluation.json"), read(folder / "run.json")
        pairs = settings["pairs"]
        model = mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
        assert model.neq == 0 and model.geom("ground").id >= 0
        assert model.joint("bike_root").type[0] == mujoco.mjtJoint.mjJNT_FREE
        aids = np.array([model.actuator(name).id for name in interface["joint_names"]])
        hand = np.array([a for a in range(model.nu) if "hand" in model.actuator(a).name])
        motor = model.actuator("crank_drive").id
        with np.load(folder / "initial_states.npz") as initial:
            nominal = initial["ctrl"][0, aids].copy()
            for key in ("qpos", "qvel", "ctrl"):
                np.testing.assert_array_equal(initial[key][:pairs], initial[key][pairs:])
            current = {key: initial[key].copy() for key in ("qpos", "qvel", "ctrl")}
            if initial_reference is None:
                initial_reference = current
            else:
                for key, value in current.items():
                    np.testing.assert_array_equal(initial_reference[key], value)
        with np.load(folder / "states.npz") as states:
            for key in states.files:
                assert np.isfinite(states[key]).all(), key
            assert states["upper_action"].shape[-1] == 17 and states["full_action"].shape[-1] == 35
            assert (
                states["upper_action"][:, :pairs].max()
                == states["upper_action"][:, :pairs].min()
                == 0
            )
            np.testing.assert_allclose(
                states["full_action"][:, :, :14],
                states["upper_action"][:, :, :14] * cfg["arm_action_scale"],
                atol=1e-7,
            )
            np.testing.assert_allclose(
                states["full_action"][:, :, 32:35],
                states["upper_action"][:, :, 14:] * cfg["waist_action_scale"],
                atol=1e-7,
            )
            assert (
                states["full_action"][:, :, 14:20].max()
                == states["full_action"][:, :, 14:20].min()
                == 0
            )
            assert np.max(np.abs(states["ctrl"][:, :, motor])) == 0
            np.testing.assert_allclose(
                states["ctrl"][:, :, hand],
                np.broadcast_to(
                    initial_reference["ctrl"][:, hand], states["ctrl"][:, :, hand].shape
                ),
                atol=1e-6,
                rtol=0,
            )
            arm_limit, waist_limit = (
                0.5 * cfg["arm_action_scale"],
                np.array([0.35, 0.25, 0.35]) * cfg["waist_action_scale"],
            )
            limits = np.r_[np.full(14, arm_limit), waist_limit]
            assert np.max(np.abs(states["ctrl"][:, :, aids] - nominal) - limits) <= 2e-6
            delta = np.diff(states["ctrl"][:, :, aids], axis=0)
            if delta.size:
                # Exclude reset boundaries: only consecutive points of the same first episode.
                mask = states["active"][1:] & states["active"][:-1]
                assert (
                    np.max(
                        np.where(mask[:, :, None], np.abs(delta), 0)
                        - np.r_[np.full(14, 0.08), np.full(3, 0.04)]
                    )
                    <= 2e-6
                )
            for group in report["groups"]:
                assert group["episodes"] == pairs
                assert group["promotion_passed"] == promotion_from_records(group["episodes_detail"])
                for row in group["episodes_detail"]:
                    i = row["world"]
                    alive = np.flatnonzero(states["active"][:, i])
                    assert np.array_equal(alive, np.arange(len(alive)))
                    np.testing.assert_allclose(row["seconds"], len(alive) * 0.02, atol=1e-5)
                    np.testing.assert_allclose(
                        row["both_hands_fraction"], states["both_hands"][alive, i].mean(), atol=1e-6
                    )
                    np.testing.assert_allclose(
                        row["max_abs_roll_rad"],
                        np.max(np.abs(states["roll_rad"][alive, i])),
                        atol=1e-6,
                    )
                    np.testing.assert_allclose(
                        row["foot_work_J"], states["foot_work_J"][alive[-1], i], atol=1e-5
                    )
                for key in [
                    "seconds",
                    "balance_return",
                    "end_speed_mps",
                    "both_hands_fraction",
                    "max_abs_roll_rad",
                ]:
                    np.testing.assert_allclose(
                        group["mean_" + key], np.mean([r[key] for r in group["episodes_detail"]])
                    )
        policy_interface = {
            "observation_dim": 249,
            "action_dim": 17,
            "observation_blocks": [
                {
                    "start": 0,
                    "size": 227,
                    "name": "frozen_leg_controller_observation",
                    "source": "sources/pedaling_env.py",
                },
                {"start": 227, "size": 17, "name": "previous_normalized_upper_action"},
                {
                    "start": 244,
                    "size": 5,
                    "name": "roll/.3, roll_rate/3, steer/.35, steer_rate/3, speed/4",
                },
            ],
            "joint_names": interface["joint_names"],
            "nominal_targets_rad": nominal.tolist(),
            "max_target_offsets_rad": limits.tolist(),
            "physical_target_ranges_rad": model.actuator_ctrlrange[aids].tolist(),
            "max_target_rates_rad_s": [4.0] * 14 + [2.0] * 3,
            "frozen_leg_checkpoint": cfg["leg_checkpoint"],
            "crank_motor": 0,
            "finger_control": "fixed nominal grasp; no learned finger action",
        }
        evaluations.append(
            {
                "support_strength": report["support_strength"],
                "groups": [
                    {k: v for k, v in g.items() if k != "episodes_detail"} for g in report["groups"]
                ],
            }
        )
    # Promotion is valid only when an independent evaluation qualified this stage.
    for event in result["curriculum_history"]:
        assessment_dir = Path(
            event.get(
                "evaluation_directory", str(directory / f"stage_eval_{event['vector_steps']}")
            )
        )
        assessment = read(assessment_dir / "evaluation.json")
        assert assessment["groups"][1]["promotion_passed"] == promotion_from_records(
            assessment["groups"][1]["episodes_detail"]
        )
        assert event["evaluation_passed"] == assessment["groups"][1]["promotion_passed"]
        assert not event["advanced"] or event["evaluation_passed"]
    write = lambda p, v: p.write_text(json.dumps(v, indent=2) + "\n")
    write(directory / "policy_interface.json", policy_interface)
    validation = {
        "training_and_data_passed": True,
        "policy_optimizer_updates": updates,
        "frozen_legs_verified": True,
        "paired_initial_states_all_support_levels": True,
        "arm_waist_mapping_and_limits_passed": True,
        "finger_targets_unchanged": True,
        "zero_crank_motor": True,
        "promotion_requires_independent_evaluation": True,
        "smoke_only": result["smoke_only"],
        "continuation": continuation,
        "evaluations": evaluations,
    }
    write(directory / "validation.json", validation)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
