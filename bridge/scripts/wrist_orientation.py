#!/usr/bin/env python3
"""Which droid_100 episodes store the wrist image rotated by 180 deg.

    python -m bridge.scripts.wrist_orientation

The gripper is rigidly attached to the wrist camera, so it stays at the same place in every wrist frame while the
background moves with the arm. Per episode, N_FRAMES frames evenly spaced over the episode are decoded (PIL,
320x180, grayscale); a pixel is "gripper" when it is static (temporal standard deviation < STATIC_STD levels) and
dark (temporal mean < DARK_MEAN levels; the Robotiq 2F-85 is black). score = fraction of gripper pixels in the
bottom BAND of the rows minus the fraction in the top BAND. Upright (gripper at the bottom, the majority, see the
contact sheet of bridge/scripts/wrist_contact_sheet.py): score > +MARGIN; rotated by 180 deg: score < -MARGIN;
otherwise unclear (for example an arm that hardly moves, so the background is static too).
A left-right mirror cannot be told from a rotation-free image this way and is not tested.
When $DATA_ROOT/eval/geometry/wrist_flow.json exists, the episodes bridge/scripts/wrist_flow.py flagged as rotated
are compared with this classification (flow_* keys).
Writes $DATA_ROOT/eval/geometry/wrist_orientation.json.
"""

from __future__ import annotations

import json
import os
import pathlib
import time

import numpy as np

from bridge.policies import droid_data

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
N_FRAMES = 24
STATIC_STD = 6.0
DARK_MEAN = 70.0
BAND = 0.35
MARGIN = 0.02  # chosen by inspecting the wrist frames of episodes 0, 5, 9, 20, 37, 41, 49, 70, 87, 88 (contact sheet)


def lab_of(ep) -> str:
    return ep.meta["file_path"].split("/r2d2-data-full/")[1].split("/")[0]


def score(ep) -> dict:
    ts = np.unique(np.linspace(0, ep.length - 1, N_FRAMES).round().astype(int))
    g = np.stack([ep.image("wrist_image_left", int(t), decoder="pil").astype(np.float32).mean(-1) for t in ts])
    mask = (g.std(0) < STATIC_STD) & (g.mean(0) < DARK_MEAN)
    h = mask.shape[0]
    b = int(round(BAND * h))
    top, bottom = float(mask[:b].mean()), float(mask[-b:].mean())
    s = bottom - top
    verdict = "upright" if s > MARGIN else "rotated_180" if s < -MARGIN else "unclear"
    return {"frames": len(ts), "gripper_frac_top": top, "gripper_frac_bottom": bottom, "score": s, "verdict": verdict}


def main() -> None:
    t0 = time.time()
    rows = []
    for ep in droid_data.all_episodes():
        r = {"index": int(ep.index), "lab": lab_of(ep), **score(ep)}
        rows.append(r)
    flow_p = DATA_ROOT / "eval/geometry/wrist_flow.json"
    flow = json.loads(flow_p.read_text()) if flow_p.exists() else {}
    rot_flow = set(flow.get("rotated_180_candidates", []))
    by_lab = {}
    for r in rows:
        d = by_lab.setdefault(r["lab"], {"upright": [], "rotated_180": [], "unclear": []})
        d[r["verdict"]].append(r["index"])
    rotated = [r["index"] for r in rows if r["verdict"] == "rotated_180"]
    out = {"definition": " ".join(__doc__.split("\n\n")[1].split()),
           "constants": {"N_FRAMES": N_FRAMES, "STATIC_STD": STATIC_STD, "DARK_MEAN": DARK_MEAN, "BAND": BAND, "MARGIN": MARGIN},
           "counts": {v: sum(r["verdict"] == v for r in rows) for v in ("upright", "rotated_180", "unclear")},
           "rotated_180": rotated, "unclear": [r["index"] for r in rows if r["verdict"] == "unclear"],
           "flow_rotated_candidates": sorted(rot_flow),
           "flow_candidates_confirmed": sorted(rot_flow & set(rotated)),
           "flow_candidates_not_confirmed": sorted(rot_flow - set(rotated)),
           "rotated_not_flagged_by_flow": sorted(set(rotated) - rot_flow),
           "by_lab": {lab: {k: v for k, v in d.items()} for lab, d in sorted(by_lab.items())},
           "rows": rows, "runtime_s": round(time.time() - t0, 1)}
    p = DATA_ROOT / "eval/geometry/wrist_orientation.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("counts", "rotated_180", "unclear", "flow_candidates_confirmed",
                                          "flow_candidates_not_confirmed", "rotated_not_flagged_by_flow")}))
    for lab, d in out["by_lab"].items():
        print(lab, {k: len(v) for k, v in d.items()}, d["rotated_180"])


if __name__ == "__main__":
    main()
