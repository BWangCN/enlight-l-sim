"""Single access point to the simulation parameters (datagen/configs/params.yaml) and to the cell's safety
limits (bridge/configs/safety_cell.yaml, through the bridge's own SafetyConfig)."""

from __future__ import annotations

import functools
import pathlib

import numpy as np
import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]

# ManiSkill's TableSceneBuilder table: its collision box (rotated by pi/2 in the builder), world frame, metres.
# Read off the built scene (ManiSkill 3.0.1); the table top is at world z = 0.
TABLE_HALF = (1.209 / 2, 2.418 / 2, 0.9196429 / 2)
TABLE_CENTER = (-0.12, 0.0, -0.9196429 / 2)


# Overrides of params.yaml by the selected robot cell (use_cell); empty = the pedestal cell.
_CELL: dict = {}


def use_cell(name: str | None) -> None:
    """Select the robot cell of this process. None or "pedestal": the pedestal cell (params.yaml: Enlight base on a 0.15 m pedestal). "table_pad": the arm-swap cell (datagen/configs/armswap_cell.yaml
    and alignment profile table_pad): the virtual Franka's base on the table top at franka_base_world, the Enlight
    base at franka_base_world + T_F_E (a pure translation) on a pad of pad_size_m, the safety envelope of
    safety_table_pad.yaml. Every reader of the cell geometry goes through params() and safety_config(), so the
    selection applies to the tasks, the planners and the generators alike; without a call, every process uses the
    pedestal cell."""
    global _CELL
    if name in (None, "pedestal"):
        _CELL = {}
    elif name == "table_pad":
        from bridge.adapters.alignment import Alignment

        cell = yaml.safe_load((REPO / "datagen/configs/armswap_cell.yaml").read_text())
        al = Alignment.load(profile=cell["alignment_profile"])
        assert np.allclose(al.T_F_E[:3, :3], np.eye(3)), "table_pad: the Enlight base is not rotated"
        fb = np.asarray(cell["franka_base_world"], dtype=float)
        _CELL = {"cell": "table_pad", "franka_base_world": fb.tolist(),
                 "enlight_base_world": (fb + al.T_F_E[:3, 3]).tolist(),
                 "pedestal_half_size": (np.asarray(cell["pad_size_m"], dtype=float) / 2).tolist(),
                 "safety_config": cell["safety_config"]}
    else:
        raise KeyError(name)
    params.cache_clear()
    safety_config.cache_clear()


def cell_name() -> str:
    return params().get("cell", "pedestal")


@functools.lru_cache(None)
def params() -> dict:
    d = yaml.safe_load((REPO / "datagen/configs/params.yaml").read_text())
    d.update(_CELL)
    return d


def control_hz() -> int:
    return int(params()["control_hz"])


def sim_freq() -> int:
    f = int(params()["sim_freq"])
    assert f % control_hz() == 0, "sim_freq must be a multiple of control_hz"
    return f


def solver_position_iterations() -> int:
    return int(params()["solver_position_iterations"])


def image_size() -> tuple[int, int]:
    s = params()["image_size"]
    return int(s["width"]), int(s["height"])


def episodes_per_set() -> int:
    return int(params()["episodes_per_set"])


def enlight_base_world() -> np.ndarray:
    return np.asarray(params()["enlight_base_world"], dtype=float)


def table_box_base() -> tuple[np.ndarray, np.ndarray]:
    """(min corner, max corner) of the table's collision box in the Enlight base frame."""
    c, h, b = np.asarray(TABLE_CENTER), np.asarray(TABLE_HALF), enlight_base_world()
    return c - h - b, c + h - b


@functools.lru_cache(None)
def safety_config():
    from bridge.core.safety import SafetyConfig

    d = yaml.safe_load((REPO / params()["safety_config"]).read_text())
    cfg = SafetyConfig.from_dict(d)
    return cfg


def safety_step_limits(dt: float | None = None) -> tuple[float, float]:
    """Per-command translation (m) and rotation (rad) limits at the control period (SafetyEnvelope.apply)."""
    c = safety_config()
    dt = 1.0 / control_hz() if dt is None else dt
    return min(c.max_translation_per_cmd, c.max_linear_vel * dt), min(c.max_rotation_per_cmd, c.max_angular_vel * dt)


def grav_command_params() -> tuple[float, float]:
    """Pad speed (m/s) and pad force (N) of the gripper commands: the simulated Grav moves its pads at 0.05 m/s and
    holds an object with 20 N per pad."""
    return 0.05, 20.0
