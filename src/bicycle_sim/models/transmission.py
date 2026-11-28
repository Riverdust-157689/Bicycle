"""Passive one-way velocity coupling, solved with the other MuJoCo constraints.

A fixed tendon has velocity G*w_crank - w_rear. An always-active UPPER
limit supplies only negative tendon force. Zero position stiffness removes
all dependence on accumulated shaft angles; damping targets zero relative
velocity in one physics step. The unilateral solver releases on overrun.
This is a velocity constraint, not a spring, a velocity servo, or a qvel edit.
"""

import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

MODEL = "one_way_constraint_freewheel"
# Activation guards, NOT angular travel stops: the position stiffness is zero.
# Keep the upper row available even after arbitrarily many normal pedal turns.
ACTIVATION_RANGE = (-2e12, -1e12)


def validate_transmission(settings):
    if not isinstance(settings, dict) or set(settings) != {
        "model",
        "rear_wheel_revolutions_per_crank_revolution",
        "impedance",
    }:
        raise ValueError("Transmission requires model, ratio and impedance")
    if settings["model"] != MODEL:
        raise ValueError(f"Explicit transmission override must use {MODEL}")
    ratio = settings["rear_wheel_revolutions_per_crank_revolution"]
    impedance = settings["impedance"]
    if not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Transmission ratio must be finite and positive")
    if not isinstance(impedance, (int, float)) or not 0.9 <= impedance <= 0.9999:
        raise ValueError("Transmission impedance must lie in [0.9, 0.9999]")


def configure_transmission(root, settings, timestep):
    """Replace only the legacy freewheel terms; preserve all state/control IDs."""
    validate_transmission(settings)
    if not math.isfinite(timestep) or timestep <= 0:
        raise ValueError("Transmission requires a positive physics timestep")
    tendon = root.find("./tendon/fixed[@name='chain_slip']")
    actuator = root.find("./actuator/general[@name='freewheel']")
    if tendon is None or actuator is None:
        raise ValueError("Expected the named bicycle chain tendon and freewheel actuator")
    ratio = settings["rear_wheel_revolutions_per_crank_revolution"]
    impedance = settings["impedance"]
    for joint in list(tendon):
        tendon.remove(joint)
    ET.SubElement(tendon, "joint", joint="crank_spin", coef=str(ratio))
    ET.SubElement(tendon, "joint", joint="rear_wheel_spin", coef="-1")
    tendon.attrib.update(
        limited="true",
        range=" ".join(map(str, ACTIVATION_RANGE)),
        margin="0",
        # Direct-format solref: k=0, b=1/dt after impedance normalization.
        solreflimit=f"0 {-impedance / timestep:.17g}",
        solimplimit=f"{impedance} {impedance} 0.001",
        damping="0",
        stiffness="0",
        frictionloss="0",
    )
    # Retain the old actuator slot to preserve controls/reference compatibility.
    # It now ALWAYS produces zero force. The tendon limit carries the reaction.
    actuator.attrib.update(gainprm="0", biasprm="0 0 0", biastype="affine")


def apply_transmission(model, cfg):
    """Apply an explicit physics revision AFTER validating the old pose source.

    The settled pose remains an initialization, not acceptance of new dynamics.
    Legacy configs without an override reproduce their original transmission.
    """
    settings = cfg.get("transmission")
    if settings is None:
        return model
    import mujoco

    validate_transmission(settings)
    with tempfile.TemporaryDirectory(prefix="bicycle-transmission-", dir="/tmp") as tmp:
        xml = Path(tmp) / "scene.xml"
        mujoco.mj_saveLastXML(str(xml), model)
        root = ET.parse(xml).getroot()
    configure_transmission(root, settings, model.opt.timestep)
    result = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (result.nq, result.nv, result.nu) != (model.nq, model.nv, model.nu):
        raise RuntimeError("Transmission changed state or action dimensions")
    return result


def freewheel_rear_torque(model, data):
    """Read the actual internal reaction, not the now-zero legacy actuator slot."""
    import mujoco

    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, "chain_slip")
    if tid < 0 or not model.tendon_limited[tid]:
        return -data.actuator_force[..., model.actuator("freewheel").id]
    kind = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON)
    if data.efc_force.ndim == 1:
        valid = (data.efc_type[: data.nefc] == kind) & (data.efc_id[: data.nefc] == tid)
        return data.efc_force[: data.nefc][valid].sum()
    import torch

    slots = torch.arange(data.efc_force.shape[1], device=data.efc_force.device)
    valid = (slots[None] < data.nefc[:, None]) & (data.efc_type == kind) & (data.efc_id == tid)
    return torch.where(valid, data.efc_force, 0).sum(-1)
