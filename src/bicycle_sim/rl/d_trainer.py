"""Fixed-frame pedaling stand, preserving all free joints and policy dimensions."""

import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


def validate_trainer(cfg):
    settings = cfg.get("d_stationary_trainer")
    if settings is None:
        return
    if cfg.get("experiment") != "D" or cfg.get("d_reward_version") not in (2, 3):
        raise ValueError("Stationary trainer requires D reward version 2 or 3")
    if set(settings) != {"crank_damping_Nm_s_rad"}:
        raise ValueError("Unknown stationary trainer settings")
    damping = settings["crank_damping_Nm_s_rad"]
    if not isinstance(damping, (int, float)) or not math.isfinite(damping) or damping < 0:
        raise ValueError("Trainer crank damping must be finite and nonnegative")
    if cfg.get("d_curriculum_fixed_transitions") != 0:
        raise ValueError("Stationary trainer must hold the curriculum at zero")


def build_trainer(model, q0, cfg):
    """Transform only after validating the accepted, unchanged road reference."""
    validate_trainer(cfg)
    with tempfile.TemporaryDirectory(prefix="bicycle-trainer-", dir="/tmp") as tmp:
        xml = Path(tmp) / "scene.xml"
        mujoco.mj_saveLastXML(str(xml), model)
        root = ET.parse(xml).getroot()
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    floor = model.geom("ground").id
    tires = {model.geom(f"{side}_wheel_tire").id for side in ("rear", "front")}
    for pair in list(contact.findall("pair")):
        ids = {model.geom(pair.get(key)).id for key in ("geom1", "geom2")}
        if floor in ids and ids.intersection(tires):
            contact.remove(pair)
    # Ground is attached to world; explicit pairs above must also be removed.
    for side in ("rear", "front"):
        ET.SubElement(contact, "exclude", body1="world", body2=f"{side}_wheel")
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    data = mujoco.MjData(model)
    data.qpos[:] = q0
    mujoco.mj_kinematics(model, data)
    frame = model.body("bike_frame").id
    pose = np.r_[data.xpos[frame], data.xquat[frame]]
    ET.SubElement(
        equality,
        "weld",
        name="stationary_trainer_frame",
        body1="world",
        body2="bike_frame",
        relpose=" ".join(f"{x:.17g}" for x in pose),
        solref="0.004 1",
    )
    crank = root.find(".//joint[@name='crank_spin']")
    dof = model.joint("crank_spin").dofadr[0]
    crank.set(
        "damping",
        str(model.dof_damping[dof] + cfg["d_stationary_trainer"]["crank_damping_Nm_s_rad"]),
    )
    result = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (result.nq, result.nv, result.nu) != (model.nq, model.nv, model.nu):
        raise RuntimeError("Trainer changed policy joint/control dimensions")
    return result
