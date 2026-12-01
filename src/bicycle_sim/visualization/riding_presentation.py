"""Bright presentation model; changes are confined to the display model."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


def load_white_model(path):
    path = Path(path).resolve()
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((path.parent / compiler.get("meshdir", ".")).resolve()))
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    # A white skybox gives the horizon an actual white background, rather than
    # depending on the renderer's default black clear color.
    ET.SubElement(
        asset,
        "texture",
        name="demo_white_sky",
        type="skybox",
        builtin="flat",
        rgb1="1 1 1",
        rgb2="1 1 1",
        width="512",
        height="3072",
    )
    ET.SubElement(
        asset,
        "texture",
        name="demo_floor_tiles",
        type="2d",
        builtin="checker",
        rgb1="0.86 0.89 0.93",
        rgb2="0.98 0.99 1",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="demo_white_floor",
        rgba="1 1 1 1",
        texture="demo_floor_tiles",
        texuniform="true",
        texrepeat="1 1",
        emission="0",
        specular="0",
        shininess="0",
    )
    root.find(".//geom[@name='ground']").set("material", "demo_white_floor")
    for light in root.findall("./worldbody/light"):
        light.set("directional", "false")
        light.set("pos", "0 -3 6")
        light.set("dir", "2 3 -6")
        light.set("cutoff", "55")
        light.set("ambient", "0.1 0.1 0.1")
        light.set("diffuse", "0.6 0.6 0.6")
        light.set("castshadow", "true")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    floor = model.geom("ground").id
    model.geom_rgba[floor] = [0.97, 0.98, 0.99, 1]
    model.geom_size[floor, :2] = 100
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.5
    model.vis.headlight.specular[:] = 0.12
    model.light_ambient[:] = 0.1
    model.light_diffuse[:] = 0.6
    model.light_bulbradius[:] = 0
    model.vis.quality.shadowsize = 4096
    model.stat.extent = 4.0
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 800
    # Compare physical properties after compilation. Sky, colors, light and
    # display extent of an infinite plane do not participate in the dynamics.
    original = mujoco.MjModel.from_xml_path(str(path))
    for field in (
        "body_mass",
        "body_inertia",
        "body_pos",
        "body_quat",
        "geom_friction",
        "geom_contype",
        "geom_conaffinity",
        "jnt_range",
        "dof_damping",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_gear",
        "pair_friction",
    ):
        np.testing.assert_array_equal(getattr(model, field), getattr(original, field))
    assert model.neq == original.neq == 0
    assert model.opt.timestep == original.opt.timestep
    return model


def floor_reference(scene, center):
    """World-fixed one-metre lines; added only to a visualization scene.

    The visible window follows the rider, but every line remains on integer
    world coordinates. Lines pass behind the bike as it travels.
    """
    cx, cy = np.floor(center[:2]).astype(int)
    for axis, value in [(a, k) for a, c in enumerate((cx, cy)) for k in range(c - 12, c + 13)]:
        major = value % 5 == 0
        start = np.array([cx - 12.0, cy - 12.0, 0.003])
        end = np.array([cx + 12.0, cy + 12.0, 0.003])
        start[axis] = end[axis] = value
        color = [0.52, 0.59, 0.67, 1] if major else [0.75, 0.80, 0.86, 1]
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("Visualization geometry capacity exceeded")
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_LINE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.asarray(color, dtype=np.float32),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2 if major else 1, start, end)
        geom.emission = 0.15
        scene.ngeom += 1


def follow_shadow(model, data):
    """Keep the display shadow-map bounds near the moving bike."""
    model.stat.center[:] = data.xpos[model.body("bike_frame").id] + [0.35, 0, 0.7]
    model.light_pos[0] = data.xpos[model.body("bike_frame").id] + [-2, -3, 6]
    mujoco.mj_camlight(model, data)
