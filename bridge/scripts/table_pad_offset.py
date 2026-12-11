#!/usr/bin/env python3
"""X_OFF, the forward offset of the Enlight base in the alignment profile table_pad, from tip-target reachability.

    python -m bridge.scripts.table_pad_offset [--quick]

The retargeting analysis of bridge/scripts/droid_replay.py at the table_pad height: every recorded flange pose of
the 100 droid_100 episodes is mapped to a canonical TCP target, and the absolute tip path goes through the
KinematicTwin with no lag (IK warm-started from the previous solution, plus a robust first solve;
bridge/adapters/replay.py simulate(..., "absolute")). A target is reachable if IK within the Enlight soft joint
limits ends within 1 mm and 0.57 deg. Criterion (as in droid_replay.py): the highest fraction of reachable
targets, ties broken by the mean IK residual.

Grid: x = 0.00 .. 0.45 m in steps of 0.025 m, y = 0, z = 0.015 m (the Enlight base on the pad, 0.015 m above the
virtual Franka base). Tip alignment: the table_pad one (mount angle 0 deg; grasp centre 0.1564 m from the flange,
the pad centre of ManiSkill's Robotiq 2F-85 at a 40 mm pad gap, datagen/armswap/robotiq.py). For comparison, the
pedestal profile's offset (0.15, 0, 0.15) m is evaluated with the same tip alignment and with a 90 deg mount angle
at 0.1558 m. --quick: the first 10 episodes and x = 0.10, 0.15, 0.20 m.
Writes $DATA_ROOT/eval/armswap/table_pad_offset.json (table_pad_offset_quick.json with --quick) and
table_pad_offset.png.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from bridge.adapters import replay
from bridge.adapters.alignment import Alignment
from bridge.core.transforms import make_T
from bridge.policies import droid_data
from bridge.scripts.droid_replay import summarize_retarget

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OUT = DATA_ROOT / "eval/armswap"
Z = 0.015
GRASP_CENTRE_M = 0.1564  # datagen/armswap/robotiq.py centre_from_flange(0.040) = 0.15645 m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    eps = droid_data.all_episodes()
    if a.quick:
        eps = eps[:10]
    rec = replay.load_recorded(eps)
    base = Alignment.load(profile="pedestal")
    al_pad = dataclasses.replace(base, T_link8_gc=make_T(np.eye(3), [0.0, 0.0, GRASP_CENTRE_M]))
    al_90 = dataclasses.replace(base, T_link8_gc=make_T(R.from_euler("z", np.pi / 2).as_matrix(), [0.0, 0.0, 0.1558]))
    t0 = time.time()
    xs = [round(0.025 * i, 3) for i in range(0, 19)] if not a.quick else [0.1, 0.15, 0.2]
    grid = np.array([[x, 0.0, Z] for x in xs])
    rows = summarize_retarget(replay.simulate(rec, al_pad, grid, "absolute", log_positions=False), grid, rec.E)
    print(f"x sweep done ({time.time() - t0:.0f} s)", flush=True)
    best = max(rows, key=lambda r: (round(r["reachable_fraction"], 4), -r["ik_err_mm_mean"]))
    ped = np.array([[0.15, 0.0, 0.15]])  # the pedestal profile's offset
    ped_same_tip = summarize_retarget(replay.simulate(rec, al_pad, ped, "absolute", log_positions=False), ped, rec.E)[0]
    ped_tip_90 = summarize_retarget(replay.simulate(rec, al_90, ped, "absolute", log_positions=False), ped, rec.E)[0]
    res = {"definition": __doc__.strip().splitlines()[0], "episodes": len(eps), "z_m": Z, "grasp_centre_m": GRASP_CENTRE_M,
           "criterion": "max reachable fraction of tip targets (IK within Enlight soft joint limits, <1 mm / <0.57 deg), "
                        "ties broken by mean IK residual (as in droid_replay.py)",
           "x_sweep": rows, "best": best, "x_off": best["offset"][0],
           "pedestal_offset_same_tip": ped_same_tip, "pedestal_offset_tip_90deg": ped_tip_90, "runtime_s": time.time() - t0}
    (OUT / ("table_pad_offset_quick.json" if a.quick else "table_pad_offset.json")).write_text(json.dumps(res, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=130)
    ax.plot(xs, [100 * r["reachable_fraction"] for r in rows], "-o", ms=3, color="#2a6fb0", label="table_pad, z = 0.015 m")
    ax.axhline(100 * ped_same_tip["reachable_fraction"], color="#888", ls="--", lw=1,
               label="pedestal offset (0.15, 0, 0.15) m, same tip")
    ax.axvline(best["offset"][0], color="#e0662f", lw=1)
    ax.set_xlabel("X_OFF: Enlight base in front of the virtual Franka base (m)")
    ax.set_ylabel("DROID tip targets reachable (%)")
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "table_pad_offset.png")
    print(json.dumps({"x_off": res["x_off"], "best": best, "pedestal_same_tip": ped_same_tip["reachable_fraction"],
                      "pedestal_tip_90deg": ped_tip_90["reachable_fraction"]}, indent=1))


if __name__ == "__main__":
    main()
