"""Local arm coordination from the current contact-only model's hand Jacobians."""

import mujoco
import numpy as np


def differential_steering_direction(
    model,
    qpos,
    arm_dofs,
    hand_sites,
    steering_body,
    steering_dof,
    command_offsets,
    orientation_weight=0.08,
    damping=0.001,
):
    """Find arm commands that follow material points on a turning handlebar.

    Free roots remain in the model. Selecting arm Jacobian columns is a local planning
    calculation, not a physical weld or added actuator. Contact transmission needs rollout validation.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    matrices, targets = [], []
    for site in hand_sites:
        hand_p, hand_r = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        bar_p, bar_r = np.zeros_like(hand_p), np.zeros_like(hand_r)
        mujoco.mj_jacSite(model, data, hand_p, hand_r, int(site))
        # The current hand reference defines a local material point on the bar body.
        # No pre-existing ideal grasp anchor is used or connected.
        mujoco.mj_jac(model, data, bar_p, bar_r, data.site_xpos[site], steering_body)
        matrices.extend(
            [
                hand_p[:, arm_dofs] * command_offsets,
                orientation_weight * hand_r[:, arm_dofs] * command_offsets,
            ]
        )
        targets.extend([bar_p[:, steering_dof], orientation_weight * bar_r[:, steering_dof]])
    A, b = np.concatenate(matrices), np.concatenate(targets)
    augmented = np.vstack([A, damping * np.eye(len(arm_dofs))])
    raw = np.linalg.lstsq(augmented, np.r_[b, np.zeros(len(arm_dofs))], rcond=None)[0]
    maximum = np.max(np.abs(raw))
    if maximum < 1e-10:
        raise ValueError("Steering geometry produced a zero arm direction")
    vector = raw / maximum
    expected_steer = 1 / maximum
    error = A @ vector - b * expected_steer
    return vector, {
        "predicted_steering_rad_per_unit": float(expected_steer),
        "weighted_jacobian_residual": float(np.linalg.norm(error)),
        "orientation_weight_m": orientation_weight,
        "damping_m": damping,
        "singular_values": np.linalg.svd(A, compute_uv=False).tolist(),
    }
