"""Verify contact-review geometry and velocities against independent rigid-body calculations."""

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.contact_review import box_plane_metrics, point_velocity, tangent_speed


def test_point_velocity_matches_mujoco_jacobian_for_articulated_free_body():
    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><body pos="0 0 1"><freejoint/>
        <geom type="sphere" size="0.1"/><body name="child" pos="0.2 0 0">
        <joint axis="0 1 0"/><geom type="box" size="0.1 0.05 0.04"/>
        </body></body></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    d.qvel[:] = np.linspace(-0.4, 0.6, m.nv)
    d.qpos[-1] = 0.4
    mujoco.mj_forward(m, d)
    body, point = m.body("child").id, np.array([0.22, 0.07, 1.02])
    jac = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jac, None, point, body)
    actual = point_velocity(
        torch.from_numpy(d.cvel[body].copy()),
        torch.from_numpy(d.subtree_com[m.body_rootid[body]].copy()),
        torch.from_numpy(point),
    )
    np.testing.assert_allclose(actual.numpy(), jac @ d.qvel, atol=1e-12)


def test_plane_projection_is_rotation_invariant_and_detects_lateral_separation():
    sole, pedal = torch.tensor([[0.3, 0.0, 0.05]]), torch.zeros(1, 3)
    rotation = torch.eye(3)[None]
    sole_size, pedal_size = torch.tensor([[0.1, 0.04, 0.01]]), torch.tensor([[0.07, 0.045, 0.012]])
    gap, separation = box_plane_metrics(sole, rotation, sole_size, pedal, rotation, pedal_size)
    torch.testing.assert_close(gap, torch.tensor([0.028]))
    torch.testing.assert_close(separation, torch.tensor([0.13]))
    turn = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    rotated = box_plane_metrics(
        sole @ turn.T, turn[None], sole_size, pedal @ turn.T, turn[None], pedal_size
    )
    torch.testing.assert_close(rotated[0], gap)
    torch.testing.assert_close(rotated[1], separation)


def test_contact_tangent_speed_excludes_approach_and_separation():
    relative = torch.tensor([[0.03, 0.04, 2.0], [0.0, 0.0, -3.0]])
    normal = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    torch.testing.assert_close(tangent_speed(relative, normal), torch.tensor([0.05, 0.0]))
