"""Keep configured contact options consistent between XML and mjlab runtime."""

import math
import xml.etree.ElementTree as ET

import mujoco

_CONES = {
    "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
    "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
}


def configure_contact_solver(root, cfg):
    """Apply optional solver settings before compiling the initialization model."""
    settings = cfg.get("contact_solver")
    if settings is None:
        return
    if not isinstance(settings, dict) or set(settings) - {"cone", "impratio"}:
        raise ValueError("contact_solver accepts only cone and impratio")
    option = root.find("option")
    default_cone = "pyramidal" if option is None else option.get("cone", "pyramidal")
    cone = settings.get("cone", default_cone)
    impratio = settings.get("impratio", 1.0)
    if cone not in _CONES:
        raise ValueError("contact_solver.cone must be pyramidal or elliptic")
    if not isinstance(impratio, (float, int)) or not math.isfinite(impratio) or impratio <= 0:
        raise ValueError("contact_solver.impratio must be finite and positive")
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("cone", cone)
    option.set("impratio", str(impratio))


def copy_contact_options(model, simulation_cfg):
    """mjlab defaults otherwise overwrite the compiled cone and impratio."""
    simulation_cfg.mujoco.timestep = model.opt.timestep
    simulation_cfg.mujoco.iterations = model.opt.iterations
    simulation_cfg.mujoco.cone = next(k for k, v in _CONES.items() if v == model.opt.cone)
    simulation_cfg.mujoco.impratio = float(model.opt.impratio)
