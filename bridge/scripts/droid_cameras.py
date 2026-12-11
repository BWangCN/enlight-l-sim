#!/usr/bin/env python3
"""DROID camera geometry for the simulated arm-swap cell: exterior camera 1, the wrist camera, the intrinsics.

    python -m bridge.scripts.droid_cameras

Exterior camera: the calibrated pose of exterior camera 1 (metadata key ext1_cam_extrinsics, [x y z, euler xyz],
OpenCV camera axes, in the robot base frame = the virtual Franka's frame) of every droid_100 episode whose raw
metadata is in the public DROID bucket (fetched with bridge/scripts/droid_raw_extrinsics.py fetch: the metadata
JSON and trajectory.h5 only, no videos; needs network access for the bucket listing, files already in
$DATA_ROOT/datasets/droid_raw_meta/ with the listed size are not downloaded again). The "median pose" is the
component-wise median of the positions with the rotation that minimises the summed angle to all others; the
chosen pose is that of the episode closest to it, with position and angle each divided by their median absolute
deviation over the episodes (a medoid: a recorded pose).
Wrist camera: the geometry from DROID's wrist-camera calibrations ($DATA_ROOT/eval/geometry/droid_raw_extrinsics.json,
bridge/scripts/droid_raw_extrinsics.py): median camera position in panda_link8, median viewing direction,
circular median of the image-x roll psi.
Intrinsics: those assumed by bridge/scripts/wrist_flow.py (ASSUMED_FX), a ZED Mini's nominal 102 deg horizontal
field of view at DROID's stored 320 x 180, principal point at the image centre; used for both cameras.
Writes $DATA_ROOT/eval/armswap/droid_cameras.json and prints the values for the cameras section of
datagen/configs/armswap_cell.yaml.
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np
from scipy.spatial.transform import Rotation as R

from bridge.adapters.franka import droid_cartesian_to_T
from bridge.policies import droid_data
from bridge.scripts.droid_raw_extrinsics import fetch, lab_of

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OUT = DATA_ROOT / "eval/armswap"
W, H, HFOV_DEG = 320, 180, 102.0


def rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    c = (np.einsum("...ij,...ij->...", Ra, Rb) - 1.0) / 2.0
    return np.arccos(np.clip(c, -1.0, 1.0))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in droid_data.all_episodes():
        r = {"index": int(ep.index), "lab": lab_of(ep)}
        try:
            f = fetch(ep)
            meta = json.loads(next(pathlib.Path(f["dir"]).glob("metadata_*.json")).read_text())
            r["ext1_cam_extrinsics"] = [float(x) for x in meta["ext1_cam_extrinsics"]]
            r["ext1_cam_serial"] = str(meta.get("ext1_cam_serial"))
        except Exception as e:  # noqa: BLE001 - recorded per episode
            r["error"] = f"{type(e).__name__}: {e}"
        rows.append(r)
    ok = [r for r in rows if "ext1_cam_extrinsics" in r]
    T = droid_cartesian_to_T(np.array([r["ext1_cam_extrinsics"] for r in ok]))
    P, Rm = T[:, :3, 3], T[:, :3, :3]
    p_med = np.median(P, 0)
    ang = rot_angle(Rm[:, None], Rm[None])  # (n, n)
    r_med = int(np.argmin(ang.sum(1)))
    dp = np.linalg.norm(P - p_med, axis=1)
    dr = rot_angle(Rm, Rm[r_med][None])
    score = dp / np.median(dp) + dr / np.median(dr)
    order = np.argsort(score)
    k = int(order[0])
    chosen = ok[k]
    # wrist camera, from DROID's calibration (droid_raw_extrinsics.json)
    cal = json.loads((DATA_ROOT / "eval/geometry/droid_raw_extrinsics.json").read_text())
    wr = [r for r in cal["rows"] if "camera_pos_in_link8_m" in r]
    pos = np.median(np.array([r["camera_pos_in_link8_m"] for r in wr]), 0)
    z = np.median(np.array([r["view_dir_in_link8"] for r in wr]), 0)
    z /= np.linalg.norm(z)
    psi = np.deg2rad(np.array([r["psi_deg"] for r in wr]))
    psi_med = float(np.arctan2(np.median(np.sin(psi)), np.median(np.cos(psi))))
    x = np.array([np.cos(psi_med), np.sin(psi_med), 0.0])
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T_l8_cam = np.eye(4)
    T_l8_cam[:3, :3] = np.stack([x, y, z], 1)
    T_l8_cam[:3, 3] = pos
    fx = 0.5 * W / np.tan(np.deg2rad(HFOV_DEG) / 2)
    res = {
        "definition": " ".join(__doc__.split("\n\n")[1].split()),
        "episodes": len(rows), "episodes_with_ext1": len(ok), "errors": {r["index"]: r["error"] for r in rows if "error" in r},
        "ext1": {"median_position_m": p_med.tolist(), "median_rotation_episode": ok[r_med]["index"],
                 "chosen_episode": chosen["index"], "chosen_lab": chosen["lab"], "chosen_extrinsics": chosen["ext1_cam_extrinsics"],
                 "T_base_cam_cv": T[k].tolist(), "chosen_distance_m": float(dp[k]), "chosen_angle_deg": float(np.rad2deg(dr[k])),
                 "runners_up": [{"index": ok[i]["index"], "score": float(score[i]), "dp_m": float(dp[i]),
                                 "dr_deg": float(np.rad2deg(dr[i]))} for i in order[1:4]],
                 "spread": {"position_mad_m": float(np.median(dp)), "angle_mad_deg": float(np.rad2deg(np.median(dr)))},
                 "all": [{"index": r["index"], "lab": r["lab"], "p": T[i, :3, 3].round(4).tolist()} for i, r in enumerate(ok)]},
        "wrist": {"episodes": len(wr), "T_link8_cam_cv": T_l8_cam.tolist(), "position_m": pos.tolist(),
                  "view_dir": z.tolist(), "psi_deg": float(np.rad2deg(psi_med)),
                  "tilt_deg": float(np.rad2deg(np.arccos(z[2])))},
        "intrinsics": {"width": W, "height": H, "hfov_deg": HFOV_DEG, "fx": fx, "fy": fx, "cx": W / 2, "cy": H / 2,
                       "vfov_deg": float(np.rad2deg(2 * np.arctan(0.5 * H / fx))),
                       "source": "bridge/scripts/wrist_flow.py ASSUMED_FX (ZED Mini nominal 102 deg horizontal FOV)"},
    }
    (OUT / "droid_cameras.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("episodes", "episodes_with_ext1", "errors")}, indent=1))
    print(json.dumps({k: v for k, v in res["ext1"].items() if k != "all"}, indent=1))
    print(json.dumps(res["wrist"], indent=1), json.dumps(res["intrinsics"], indent=1))


if __name__ == "__main__":
    main()
