#!/usr/bin/env python3
"""A contact sheet of droid_100 wrist frames, to check by eye whether the stored wrist images of the episodes
that bridge/scripts/wrist_flow.py flagged (rotated by 180 deg or mirrored) are oriented like the others.

    python -m bridge.scripts.wrist_contact_sheet

Tiles: every episode flagged by the flow (rotated or mirrored) or classified rotated or unclear by
bridge/scripts/wrist_orientation.py (when its output exists), then the first other episode of each lab (by index);
one wrist frame each, at the middle of the episode, PIL-decoded at 320x180, unmodified. The caption gives the
episode, the lab, the flow estimate of psi and, where bridge/scripts/droid_raw_extrinsics.py fetched it, DROID's
calibrated psi. Reads $DATA_ROOT/eval/geometry/wrist_flow.json (and wrist_orientation.json,
droid_raw_extrinsics.json when they exist).
Writes $DATA_ROOT/eval/geometry/figs/wrist_contact_sheet.png and the list of its tiles, wrist_contact_sheet.json, in
the same folder.
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np
from PIL import Image, ImageDraw

from bridge.policies import droid_data

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
COLS = 6
CAP = 16


def main() -> None:
    flow = json.loads((DATA_ROOT / "eval/geometry/wrist_flow.json").read_text())
    cal_path = DATA_ROOT / "eval/geometry/droid_raw_extrinsics.json"
    cal = {r["index"]: r["psi_deg"] for r in json.loads(cal_path.read_text())["rows"] if "psi_deg" in r} if cal_path.exists() else {}
    rows = {r["index"]: r for r in flow["episodes"]}
    rot, mir = set(flow["rotated_180_candidates"]), set(flow["mirrored_candidates"])
    ori_path = DATA_ROOT / "eval/geometry/wrist_orientation.json"
    ori = json.loads(ori_path.read_text()) if ori_path.exists() else {"rotated_180": [], "unclear": []}
    det_rot, det_unc = set(ori["rotated_180"]), set(ori["unclear"])
    eps = {int(e.index): e for e in droid_data.all_episodes()}
    flagged = sorted(rot | mir | det_rot | det_unc)
    seen, ref = set(), []
    for i in sorted(eps):
        lab = rows.get(i, {}).get("lab")
        if i not in flagged and lab and lab not in seen:
            seen.add(lab)
            ref.append(i)
    tiles, meta = [], []
    for i in flagged + ref:
        ep = eps[i]
        t = ep.length // 2
        img = Image.fromarray(ep.image("wrist_image_left", t, decoder="pil"))
        canvas = Image.new("RGB", (img.width, img.height + CAP), "white")
        canvas.paste(img, (0, CAP))
        psi_f = rows.get(i, {}).get("psi", {}).get("psi_deg")
        tag = ("flowROT " if i in rot else "") + ("flowMIR " if i in mir else "") + ("detROT " if i in det_rot else "") \
            + ("detUNCLEAR " if i in det_unc else "") + ("" if i in flagged else "ref ")
        txt = f"{tag}ep {i} {rows.get(i, {}).get('lab', '?')} t={t} flow {psi_f:.0f}" if psi_f is not None else f"{tag}ep {i} t={t}"
        if i in cal:
            txt += f" cal {cal[i]:.0f}"
        ImageDraw.Draw(canvas).text((3, 2), txt, fill="black")
        tiles.append(np.asarray(canvas))
        meta.append({"index": i, "t": t, "flagged_rotated": i in rot, "flagged_mirrored": i in mir,
                     "detector_rotated": i in det_rot, "detector_unclear": i in det_unc,
                     "flow_psi_deg": psi_f, "calibrated_psi_deg": cal.get(i)})
    h, w = tiles[0].shape[:2]
    n_rows = -(-len(tiles) // COLS)
    sheet = np.full((n_rows * h, COLS * w, 3), 255, np.uint8)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, COLS)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    out = DATA_ROOT / "eval/geometry/figs/wrist_contact_sheet.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out)
    out.with_suffix(".json").write_text(json.dumps({"tiles": meta, "columns": COLS}, indent=1))
    print(out, len(tiles), "tiles")


if __name__ == "__main__":
    main()
