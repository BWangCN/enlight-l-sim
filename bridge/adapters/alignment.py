"""Alignment between the source robot of a policy (DROID: Franka Panda + Robotiq 2F-85) and the canonical
Enlight L + Grav action. All parameters come from one file, bridge/configs/alignment.yaml, each with its source.

    T_E_tcp = inv(T_F_E) @ T_F_link8 @ T_link8_gc @ T_gc_tcp          (canonical target)
    T_F_link8 = T_F_E @ T_E_tcp @ inv(T_link8_gc @ T_gc_tcp)            (measured Enlight TCP -> DROID frame)

The grasp centres are aligned, not the flanges.
"""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

from bridge.core.transforms import inv_T, make_T, matrix_to_euler6, matrix_to_pose7, pose7_to_matrix

DEFAULT_CONFIG = pathlib.Path(__file__).resolve().parents[1] / "configs" / "alignment.yaml"


def _T(entry: dict) -> np.ndarray:
    return make_T(R.from_euler("xyz", entry.get("rpy", [0, 0, 0])).as_matrix(), np.asarray(entry["xyz"], dtype=float))


def _merge(base: dict, over: dict) -> dict:
    """Recursive dict merge: values of ``over`` replace those of ``base``; nested dicts are merged."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


@dataclasses.dataclass
class Alignment:
    T_F_E: np.ndarray  # Enlight base in the virtual Franka base
    T_link8_gc: np.ndarray  # Franka flange -> source grasp centre
    T_gc_tcp: np.ndarray  # source grasp centre -> canonical TCP
    control_rate_hz: float
    open_width_m: float
    grav_range_m: tuple[float, float]
    virtual_franka: dict
    raw: dict

    profile: str = "pedestal"

    @classmethod
    def load(cls, path: str | pathlib.Path | None = None, profile: str | None = None) -> Alignment:
        """Load the alignment; ``profile`` names an entry of the file's ``profiles`` section, whose
        entries override the top-level values (the default profile). None = the file's ``default_profile``."""
        cfg = yaml.safe_load(pathlib.Path(path or DEFAULT_CONFIG).read_text())
        name = profile or cfg.get("default_profile", "pedestal")
        profiles = cfg.get("profiles") or {}
        if profile is not None and profile not in profiles:
            raise KeyError(f"alignment profile {profile!r} not in {sorted(profiles)}")
        cfg = _merge(cfg, {k: v for k, v in (profiles.get(name) or {}).items() if k != "description"})
        tip = cfg["tip_alignment"]
        vf = cfg["virtual_franka"]
        return cls(
            T_F_E=_T(cfg["base_alignment"]["enlight_base_in_franka_base"]),
            T_link8_gc=_T(tip["franka_flange_to_source_grasp_centre"]),
            T_gc_tcp=_T(tip["source_grasp_centre_to_canonical_tcp"]),
            control_rate_hz=float(cfg["control_rate_hz"]["value"]),
            open_width_m=float(cfg["gripper_mapping"]["open_width_m"]["value"]),
            grav_range_m=tuple(cfg["gripper_mapping"]["grav_width_range_m"]["value"]),
            virtual_franka={
                "state_update": vf["state_update"]["value"],
                "response_gain": np.asarray(vf["response_gain"]["value"], dtype=float),
                "resync_pos_m": float(vf["resync_pos_m"]["value"]),
                "resync_rot_rad": float(vf["resync_rot_rad"]["value"]),
            },
            raw=cfg,
            profile=name,
        )

    def with_base_offset(self, xyz) -> Alignment:
        """Same alignment with the Enlight base placed at ``xyz`` (m) in the virtual Franka base frame."""
        T = self.T_F_E.copy()
        T[:3, 3] = np.asarray(xyz, dtype=float)
        return dataclasses.replace(self, T_F_E=T)

    # ------------------------------------------------------------------ poses
    @property
    def T_link8_tcp(self) -> np.ndarray:
        return self.T_link8_gc @ self.T_gc_tcp

    def link8_to_canonical(self, T_F_link8: np.ndarray) -> np.ndarray:
        """DROID-frame flange pose(s) (..., 4, 4) -> canonical Enlight TCP pose(s) (..., 4, 4)."""
        return inv_T(self.T_F_E) @ np.asarray(T_F_link8, dtype=float) @ self.T_link8_tcp

    def canonical_to_link8(self, T_E_tcp: np.ndarray) -> np.ndarray:
        """Measured Enlight TCP pose(s) -> the virtual Franka flange pose in DROID's frame."""
        return self.T_F_E @ np.asarray(T_E_tcp, dtype=float) @ inv_T(self.T_link8_tcp)

    def droid_cart_to_pose7(self, cart6: np.ndarray) -> np.ndarray:
        """DROID cartesian_position [x, y, z, roll, pitch, yaw] -> canonical pose7 [x, y, z, qw, qx, qy, qz]."""
        from bridge.core.transforms import euler6_to_matrix

        return matrix_to_pose7(self.link8_to_canonical(euler6_to_matrix(cart6)))

    def pose7_to_droid_cart(self, pose7: np.ndarray) -> np.ndarray:
        return matrix_to_euler6(self.canonical_to_link8(pose7_to_matrix(pose7)))

    # ------------------------------------------------------------------ gripper
    def gripper_to_width(self, g) -> np.ndarray:
        w = self.open_width_m * (1.0 - np.clip(np.asarray(g, dtype=float), 0.0, 1.0))
        return np.clip(w, *self.grav_range_m)

    def width_to_gripper(self, width) -> np.ndarray:
        return np.clip(1.0 - np.asarray(width, dtype=float) / self.open_width_m, 0.0, 1.0)
