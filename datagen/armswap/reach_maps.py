"""Reach maps of both robots in the arm-swap cell (table_pad).

    python -m datagen.armswap.reach_maps            # the maps (IK)
    python -m datagen.armswap.reach_maps regions    # the work area drawn on them (regions() below)

Grid in the virtual Franka's base frame (= the table_pad cell's reference frame; table top z = 0): x 0.20-0.85 m,
y -0.40..0.40 m in 2.5 cm steps; tool heights above the table 0.02, 0.05, 0.10, 0.20, 0.30 m; tool pointing straight
down; closing axis at 0, 45, 90 and 135 deg (yaw; the two-finger grippers are symmetric, so yaw + 180 deg counts as
the same grasp). A grid point counts as reached at a height when every yaw has an inverse-kinematics solution (bridge.core.kinematics.SerialChain.ik, 3 seeds, 1e-4 m / 1e-3 rad) inside the
robot's joint limits with a margin of MARGIN_RAD:
  - Franka: bridge.adapters.franka.panda_flange_chain + the table_pad grasp centre (0.1564 m), the Panda's limits;
  - Enlight: bridge.core.twin.enlight_chain (grav_tcp, the bridge's soft limits), base at (0.175, 0, 0.015) m (T_F_E of
    table_pad); the tool position must also lie inside bridge/configs/safety_table_pad.yaml's workspace box.
Collisions are not checked here (the analytical generator's planner checks them, expert.py).
Writes $DATA_ROOT/eval/armswap/reach_maps.json and reach_maps.png.
"""

from __future__ import annotations

import json
import os
import pathlib
import time

import numpy as np
import yaml

from bridge.adapters.alignment import Alignment
from bridge.adapters.franka import panda_flange_chain, panda_tool_chain
from bridge.core.twin import enlight_chain

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = DATA_ROOT / "eval/armswap"
XS = np.round(np.arange(0.20, 0.851, 0.025), 4)
YS = np.round(np.arange(-0.40, 0.401, 0.025), 4)
HEIGHTS = [0.02, 0.05, 0.10, 0.20, 0.25, 0.30]
YAWS_DEG = [0.0, 45.0, 90.0, 135.0]
MARGIN_RAD = 0.05
DROID_HOME_Q = np.array([0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, 0.0])


def down_pose(p: np.ndarray, yaw: float) -> np.ndarray:
    """Tool pointing down (z = -world z), closing axis (y) at `yaw` in the horizontal plane."""
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = p
    return T


def solve(chain, T: np.ndarray, seeds: list[np.ndarray]) -> np.ndarray:
    ok_any = np.zeros(len(T), dtype=bool)
    for s in seeds:
        todo = ~ok_any
        if not todo.any():
            break
        q, ok, pe, re = chain.ik(T[todo], np.repeat(s[None], int(todo.sum()), 0), max_iters=200, limit_margin=MARGIN_RAD)
        ok = ok & (pe < 1e-4) & (re < 1e-3)
        ok = ok & np.all((q >= chain.lower + MARGIN_RAD - 1e-9) & (q <= chain.upper - MARGIN_RAD + 1e-9), axis=1)
        idx = np.nonzero(todo)[0]
        ok_any[idx[ok]] = True
    return ok_any


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    al = Alignment.load(profile="table_pad")
    T_F_E = al.T_F_E
    franka = panda_tool_chain(al.T_link8_gc)
    enl = enlight_chain(True)
    safety = yaml.safe_load((REPO / "bridge/configs/safety_table_pad.yaml").read_text())
    ws_lo, ws_hi = np.array(safety["workspace_min"]), np.array(safety["workspace_max"])
    # seeds: Franka at DROID's home and two variants; Enlight at the IK of DROID's home tool pose and two variants
    f_seeds = [DROID_HOME_Q, DROID_HOME_Q + np.array([0, 0.3, 0, 0.3, 0, 0, 0]), DROID_HOME_Q + np.array([0, -0.2, 0, -0.4, 0, 0.3, 0])]
    e_seeds = [np.array([0.0, 0.2, 0.0, 1.3, 0.0, -1.5, 0.0]), np.array([0.0, 0.6, 0.0, 1.0, 0.0, -1.5, 0.0]),
               np.array([0.0, -0.2, 0.0, 1.6, 0.0, -1.2, 0.0])]
    res = {"definition": " ".join(__doc__.split("\n\n")[1].split()), "xs": XS.tolist(), "ys": YS.tolist(),
           "heights": HEIGHTS, "yaws_deg": YAWS_DEG, "margin_rad": MARGIN_RAD, "maps": {}}
    for robot in ("franka", "enlight"):
        res["maps"][robot] = {}
        for h in HEIGHTS:
            pts = [(x, y) for x in XS for y in YS]
            ok_all = np.ones(len(pts), dtype=bool)
            for yaw in YAWS_DEG:
                ok = np.zeros(len(pts), dtype=bool)
                for flip in (0.0, 180.0):
                    T = np.stack([down_pose(np.array([x, y, h]), np.deg2rad(yaw + flip)) for x, y in pts])
                    if robot == "franka":
                        ok |= solve(franka, T, f_seeds)
                    else:
                        TE = np.linalg.inv(T_F_E)[None] @ T
                        pe = TE[:, :3, 3]
                        inside = np.all((pe >= ws_lo - 1e-9) & (pe <= ws_hi + 1e-9), axis=1)
                        ok |= solve(enl, TE, e_seeds) & inside
                res["maps"].setdefault(f"{robot}_yaw{int(yaw)}", {})[str(h)] = ok.reshape(len(XS), len(YS)).astype(int).tolist()
                ok_all &= ok
            res["maps"][robot][str(h)] = ok_all.reshape(len(XS), len(YS)).astype(int).tolist()
            print(robot, h, round(float(ok_all.mean()), 3), round(time.time() - t0, 1), flush=True)
    both = {str(h): (np.array(res["maps"]["franka"][str(h)]) & np.array(res["maps"]["enlight"][str(h)])).tolist() for h in HEIGHTS}
    res["maps"]["both"] = both
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "reach_maps.json").write_text(json.dumps(res))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, len(HEIGHTS), figsize=(3.2 * len(HEIGHTS), 9.0), sharex=True, sharey=True)
    for r, robot in enumerate(("franka", "enlight", "both")):
        for c, h in enumerate(HEIGHTS):
            ax = axs[r, c]
            m = np.array(res["maps"][robot][str(h)])
            ax.imshow(m.T, origin="lower", extent=[XS[0] - 0.0125, XS[-1] + 0.0125, YS[0] - 0.0125, YS[-1] + 0.0125],
                      cmap="Greys", vmin=0, vmax=1.6)
            ax.plot([0], [0], "o", color="#2a6fdb", ms=5)
            ax.plot([T_F_E[0, 3]], [0], "s", color="#c0392b", ms=5)
            ax.set_title(f"{robot}, tool {100 * h:.0f} cm above table", fontsize=9)
            if c == 0:
                ax.set_ylabel("y in Franka frame (m)")
            if r == 2:
                ax.set_xlabel("x in Franka frame (m)")
    fig.suptitle("Reach maps (dark = every yaw reachable, tool down); circle = Franka base, square = Enlight base", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "reach_maps.png", dpi=110)
    print("written", OUT / "reach_maps.json", res["runtime_s"])


def regions() -> None:
    """The work area on both reach maps: reads reach_maps.json (no IK here) and draws, in every panel, the object
    and bowl regions of the bowl task (tasks.OBJECT_REGION_F, BOWL_REGION_F) and, as markers, where the scene of
    each of the first 50 EVAL_SEEDS put the object, the bowl and the drawer's push point (step 0 of the oracle's
    condition-A episodes; world - franka_base_world). Writes reach_maps_regions.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from datagen.armswap import cell
    from datagen.armswap.tasks import BOWL_REGION_F, OBJECT_REGION_F

    res = json.loads((OUT / "reach_maps.json").read_text())
    base = cell.franka_base_world()
    runs = DATA_ROOT / "eval/armswap/runs/oracle_velocity"
    pts = {"object": [], "bowl": [], "drawer push point": []}
    for s in range(30000000, 30000050):
        b = runs / "bowl/A" / f"seed{s}_steps.json"
        d = runs / "drawer/A" / f"seed{s}_steps.json"
        if b.exists():
            s0 = json.loads(b.read_text())[0]
            pts["object"].append(np.asarray(s0["obj_pos"]) - base)
            pts["bowl"].append(np.asarray(s0["bowl_pos"]) - base)
        if d.exists():
            pts["drawer push point"].append(np.asarray(json.loads(d.read_text())[0]["target_point"]) - base)
    pts = {k: np.array(v) for k, v in pts.items()}
    heights = [0.02, 0.05, 0.10, 0.20]
    style = {"object": dict(color="#d9822b", marker="o", ms=4, ls="none"),
             "bowl": dict(color="#7b4fc4", marker="s", ms=4, ls="none", mfc="none"),
             "drawer push point": dict(color="#1f8a5b", marker="x", ms=5, ls="none")}
    al = Alignment.load(profile="table_pad")
    fig, axs = plt.subplots(3, len(heights), figsize=(3.4 * len(heights), 9.4), sharex=True, sharey=True)
    for r, robot in enumerate(("franka", "enlight", "both")):
        for c, h in enumerate(heights):
            ax = axs[r, c]
            m = np.array(res["maps"][robot][str(h)])
            xs, ys = np.array(res["xs"]), np.array(res["ys"])
            ax.imshow(m.T, origin="lower", extent=[xs[0] - 0.0125, xs[-1] + 0.0125, ys[0] - 0.0125, ys[-1] + 0.0125],
                      cmap="Greys", vmin=0, vmax=2.2)
            for (x0, x1), (y0, y1), col, ls, lab in ((*OBJECT_REGION_F, "#d9822b", "-", "object region"),
                                                     (*BOWL_REGION_F, "#7b4fc4", "--", "bowl region")):
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, ls=ls, lw=1.6, label=lab))
            for k, v in pts.items():
                if len(v):
                    ax.plot(v[:, 0], v[:, 1], label=f"{k} (seeds 30000000-49)", **style[k])
            ax.plot([0], [0], "o", color="#2a6fdb", ms=6, label="Franka base")
            ax.plot([al.T_F_E[0, 3]], [0], "s", color="#c0392b", ms=6, label="Enlight base")
            ax.set_title(f"{robot}, tool {100 * h:.0f} cm above table", fontsize=9)
            if c == 0:
                ax.set_ylabel("y in Franka frame (m)")
            if r == 2:
                ax.set_xlabel("x in Franka frame (m)")
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=8, frameon=False)
    hz = {k: (round(float(v[:, 2].min()), 3), round(float(v[:, 2].max()), 3)) for k, v in pts.items() if len(v)}
    fig.suptitle("Work area on the reach maps (grey = every grasp yaw reachable, tool down). Heights of the markers "
                 f"above the table (m): {hz}", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "reach_maps_regions.png", dpi=110)
    print("written", OUT / "reach_maps_regions.png", {k: len(v) for k, v in pts.items()}, hz)


if __name__ == "__main__":
    import sys

    regions() if sys.argv[1:] == ["regions"] else main()
