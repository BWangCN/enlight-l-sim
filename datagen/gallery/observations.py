#!/usr/bin/env python3
"""For every run and class, how its episodes split by simple rules on the logged values (e.g. "still held at the last
step"). Counts only; nothing here changes a class. Reads $DG/gallery/data/<run>.npz and <run>_classes.json
(datagen/gallery/summary.py); writes $DG/gallery/observations.json and prints it.
For M1-M3 also: per class, how many episodes used the planner's RRTConnect fallback (the original generator log that
<run>.json names, $DG_LOGS/analytical/<name>.json).
Usage: $DG_PY datagen/gallery/observations.py
"""

from __future__ import annotations

import collections
import json

import numpy as np

from datagen.gallery.classify import (TOUCH_N, bowl_stages, broke, ep_view, fast_step, first, left_step, longest_run,
                                      touched_drawer)
from datagen.gallery.runs import RUN_ORDER, RUNS, data_dir, logs


def bowl_obs(e: dict, cls: str) -> list[str]:
    held, inb, inb_free, rest_free, now = bowl_stages(e)
    w = float(e["meta_obj_min_width"])
    closed_cmd = e["gap_cmd"] < w  # the command squeezes below the object's width
    out = []
    if cls in ("bowl-thrown", "object-thrown", "left-slowly"):
        lw = left_step(e)
        d_b = np.linalg.norm(e["bowl_p"][lw - 1, :2] - e["bowl_p0"][:2])
        d_o = np.linalg.norm(e["obj_p"][lw - 1, :2] - e["obj_p0"][:2])
        out.append("the bowl moved more than the object when leaving" if d_b > d_o else
                   "the object moved more than the bowl when leaving")
        out.append(f"object held when leaving: {bool(held[lw - 1])}")
        if cls in ("bowl-thrown", "object-thrown"):
            s, b, _ = fast_step(e)
            body = "bowl" if b == "bowl" else "obj"
            a = max(s - 2, 0)
            tips = (e[f"c_{body}_tips"][a:s] > TOUCH_N).any()
            gb = (e[f"c_{body}_gbase"][a:s] > TOUCH_N).any()
            links = (e[f"c_{body}_links"][a:s] > TOUCH_N).any()
            other = (e["c_obj_bowl"][a:s] > TOUCH_N).any()
            robot = "the robot (tips, gripper base or arm)" if (tips or gb or links) else "no robot part"
            out.append(f"first body faster than 1 m/s: {'bowl' if b == 'bowl' else 'object'}; touching it then: {robot}"
                       + ("; and the other body" if other else ""))
            out.append(f"held at the fast step: {bool(held[s - 1])}")
    elif cls == "no-grasp":
        out.append("tool came within 3 cm of the object's centre" if e["tcp_obj_dist"].min() < 0.03 else
                   "tool never within 3 cm of the object's centre")
    elif cls == "bad-grasp":
        pr = e["is_grasped"].astype(bool)
        sq = pr & (e["gap"] < 0.7 * w)
        out.append("pad gap below 0.7 x width at some pressing step (squeezed past the object's width)" if sq.any()
                   else "pad gap never below 0.7 x width while pressing (contact angle outside 45 deg)")
    elif cls in ("not-delivered", "dropped"):
        out.append(f"still held at the last step: {bool(held[-1])}")
        out.append("came within 10 cm of the bowl's centre" if e["obj_bowl_xy"].min() < 0.10 else
                   "never within 10 cm of the bowl's centre")
    elif cls == "not-released":
        out.append(f"still held at the last step: {bool(held[-1])}")
        out.append(f"gripper commanded closed (below the object's width) at the last step: {bool(closed_cmd[-1])}")
    elif cls == "not-resting":
        out.append(f"in the bowl at the last step: {bool(inb[-1])}")
    elif cls == "not-cleared":
        m = rest_free
        touch = (e["c_obj_tips"] + e["c_obj_gbase"]) > TOUCH_N
        out.append("gripper touched the resting object" if (touch & m).any() else
                   "never touched it, but the tool stayed less than 3 cm above it")
        out.append(f"gripper open at some resting step: {bool((e['gripper_open'].astype(bool) & m).any())}")
    elif cls == "not-finished":
        m = rest_free
        miss = [n for k, n in (("gripper_open", "open"), ("gripper_clear", "clear"), ("is_robot_static", "still"))
                if not (e[k].astype(bool) & m).any()]
        out.append("never " + " and never ".join(miss) + " while it rested" if miss else
                   "open, clear and still each at some resting step, never all three at once")
    elif cls == "not-held":
        n, start = longest_run(now)
        b = start + n
        if b <= e["L"]:
            names = [nm for k, nm in (("obj_rests_in_bowl", "rest"), ("gripper_open", "open"),
                                      ("gripper_clear", "clear"), ("is_robot_static", "still")) if not e[k][b - 1]]
            out.append("run ended by: " + ", ".join(names))
        else:
            out.append("run reached the last step")
    elif cls == "S-undone":
        out.append("broke: " + ", ".join(broke(e, "bowl")[1]))
        out.append(f"success again at the last 5 steps: {bool(e['success'][-5:].any())}")
    return out


def drawer_obs(e: dict, cls: str) -> list[str]:
    out = []
    closed = e["drawer_closed"].astype(bool)
    if cls == "S-undone":
        out.append("broke: " + ", ".join(broke(e, "drawer")[1]))
        out.append(f"drawer within 1 cm of closed at the last step: {bool(closed[-1])}")
        out.append(f"robot touching the drawer at the last step: {bool(touched_drawer(e)[-1])}")
    elif cls == "not-closed":
        m = float(e["opening"].min())
        out.append("smallest opening below 3 cm" if m < 0.03 else "smallest opening 3 cm or more")
    elif cls == "not-still":
        out.append("closed at the last step" if closed[-1] else "not closed at the last step")
    elif cls == "no-contact":
        cab = ((e["c_cabinet_tips"] + e["c_cabinet_gbase"] + e["c_cabinet_links"]) > TOUCH_N).any()
        out.append(f"touched the cabinet body: {bool(cab)}")
    return out


def main():
    res = {}
    for run in RUN_ORDER:
        if run == "X1" or not (data_dir() / f"{run}_classes.json").exists():
            continue
        task = RUNS[run]["task"]
        z = np.load(data_dir() / f"{run}.npz")
        arr = {k: z[k] for k in z.files}
        rows = json.loads((data_dir() / f"{run}_classes.json").read_text())
        cnt: dict = collections.defaultdict(collections.Counter)
        rrt = {}
        if RUNS[run].get("kind") == "analytical" or run.startswith("M"):
            # whether the generator's planner fell back to RRTConnect for this seed (the original generator log; whether
            # it does is decided by the deterministic planners before it, so it holds for this run's episode too)
            meta = json.loads((data_dir() / f"{run}.json").read_text())
            orig = json.loads((logs() / meta["original_json"]).read_text())
            rrt = {int(x["seed"]): int(x.get("rrt_segments") or 0) > 0 for x in orig["rows"]}
        for j, r in enumerate(rows):
            e = ep_view(arr, j)
            assert e["seed"] == r["seed"]
            for o in (bowl_obs if task == "bowl" else drawer_obs)(e, r["class"]):
                cnt[r["class"]][o] += 1
            if task == "bowl":
                cnt["(all)"]["bowl moved more than 5 cm" if "bowl pushed > 5 cm" in r["tags"] else
                             "bowl moved at most 5 cm"] += 1
            if rrt:
                cnt[r["class"]][f"planner used its RRTConnect fallback: {rrt[int(r['seed'])]}"] += 1
            if "late" in r["tags"]:
                cnt["(all)"]["late (failure reached its furthest stage in its last 20 steps)"] += 1
        res[run] = {c: dict(v) for c, v in cnt.items()}
    (data_dir().parent / "observations.json").write_text(json.dumps(res, indent=1))
    for run, d in res.items():
        print(f"== {run}")
        for c, v in d.items():
            print(f"  {c}: " + "; ".join(f"{k}: {n}" for k, n in sorted(v.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
