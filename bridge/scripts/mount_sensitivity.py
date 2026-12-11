#!/usr/bin/env python3
"""Sensitivity of the retargeting numbers to the mount of DROID's gripper on the Franka flange.

    python -m bridge.scripts.mount_sensitivity

T_F_E stays at the configured (0.15, 0, 0.15) m (bridge/configs/alignment.yaml, pedestal profile). Only the tip
alignment T_link8_gc (Franka flange -> source grasp centre) changes:
  * rotation of the grasp-centre frame about the flange z axis: 0 (configured), 45, 90 and 135 deg, offset 0.1558 m;
  * grasp-centre offset along the flange z axis: 0.1408 and 0.1708 m, at 90 deg (0.1558 m: the 90 deg row).
For each variant, the retargeting numbers of bridge/scripts/droid_replay.py (same simulation, same summary
function, no lag): the recorded tip path (absolute) and the two adapters (delta_eef with oracle LAP chunks;
virtual_franka with franka_response) into the Enlight KinematicTwin. A target is reachable if IK within the
Enlight soft joint limits ends within 1 mm and 0.57 deg. Check: the configured row equals
$DATA_ROOT/eval/replay/droid_replay.json (retargeting.best_row and adapters_no_lag, computed with the same
alignment.yaml) to 1e-12; recorded as configured_matches_droid_replay.
Writes $DATA_ROOT/eval/geometry/mount_sensitivity.json.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from bridge.adapters import replay
from bridge.adapters.alignment import Alignment
from bridge.policies import droid_data
from bridge.scripts.droid_replay import summarize_retarget

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
CONFIGURED = (0.0, 0.1558)  # rotation (deg) and offset (m) of alignment.yaml's tip alignment
VARIANTS = [(0.0, 0.1558), (45.0, 0.1558), (90.0, 0.1558), (135.0, 0.1558), (90.0, 0.1408), (90.0, 0.1708)]
PATHS = {"absolute": {"path": "absolute"}, "delta_eef": {"path": "delta_eef"},
         "virtual_franka_franka_response": {"path": "virtual_franka", "state_update": "franka_response"}}


def tip_alignment(al: Alignment, angle_deg: float, offset_m: float) -> Alignment:
    if (angle_deg, offset_m) == CONFIGURED:
        return al  # the configured transform itself, so the configured row equals droid_replay.json bit for bit
    T = al.T_link8_gc.copy()
    T[:3, :3] = R.from_euler("z", angle_deg, degrees=True).as_matrix()
    T[:3, 3] = [0.0, 0.0, offset_m]
    return dataclasses.replace(al, T_link8_gc=T)


def main() -> None:
    t0 = time.time()
    al = Alignment.load()
    offset = np.asarray(al.T_F_E[:3, 3], dtype=float)
    cfg_T = al.T_link8_gc
    assert np.allclose(cfg_T[:3, 3], [0, 0, CONFIGURED[1]]) and np.allclose(
        cfg_T[:3, :3], R.from_euler("z", CONFIGURED[0], degrees=True).as_matrix(), atol=1e-9), \
        "the tip alignment in alignment.yaml differs from CONFIGURED"
    eps = droid_data.all_episodes()
    rec = replay.load_recorded(eps)
    rows = []
    for ang, off in VARIANTS:
        alv = tip_alignment(al, ang, off)
        row = {"rotation_deg": ang, "grasp_centre_offset_m": off, "configured": (ang, off) == CONFIGURED}
        for name, kw in PATHS.items():
            sim = replay.simulate(rec, alv, offset[None], log_positions=False, **kw)
            row[name] = summarize_retarget(sim, offset[None], rec.E)[0]
        rows.append(row)
        print(f"rot {ang:5.1f} deg, offset {off:.4f} m: " + ", ".join(
            f"{k} {100 * row[k]['reachable_fraction']:.1f}% / {100 * row[k]['episodes_fully_reachable']:.0f}%" for k in PATHS)
            + f" ({time.time() - t0:.0f} s)", flush=True)
    # check: the configured row equals droid_replay.json (best row, adapters without lag)
    dr = json.loads((DATA_ROOT / "eval/replay/droid_replay.json").read_text())["retargeting"]
    cur = next(r for r in rows if r["configured"])
    ref = {"absolute": dr["best_row"], "delta_eef": dr["adapters_no_lag"]["delta_eef"][0],
           "virtual_franka_franka_response": dr["adapters_no_lag"]["virtual_franka_franka_response"][0]}
    keys = ("reachable_fraction", "episodes_fully_reachable", "ik_err_mm_mean", "path_err_mm_mean")
    repro = {k: all(abs(cur[k][m] - ref[k][m]) < 1e-12 for m in keys) and np.allclose(ref[k]["offset"], offset) for k in PATHS}
    out = {"definition": " ".join(__doc__.split("\n\n")[1].split()), "offset_T_F_E": offset.tolist(),
           "episodes": rec.E, "rows": rows, "configured_matches_droid_replay": repro, "runtime_s": round(time.time() - t0, 1)}
    p = DATA_ROOT / "eval/geometry/mount_sensitivity.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({"configured_matches_droid_replay": repro, "runtime_s": out["runtime_s"]}))


if __name__ == "__main__":
    main()
