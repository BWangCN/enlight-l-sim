#!/usr/bin/env python3
"""Gallery still-image sheets: one PNG per run (at most 2 MB), for readers that cannot play video.

One row per selected clip, each clip once (the order of gallery_index.json: the "first 4 in seed order" first, then by
class; a clip that is in both groups is shown once, at its first place, and its label names both); in
each row 4 frames spread evenly over the episode (steps 0, L/3, 2L/3, L, rounded) and 4 consecutive frames around the
event that defines the class (the event step of datagen/gallery/classify.py; for a time-out the last 4 steps). Every
frame is labelled with its step; the event frames are marked. The frames are the third-person view, saved by
datagen/gallery/render.py at these very steps. If a sheet is larger than 2 MB it is quantised to 256 colours, then its
frames are made smaller, until it fits; the size used is printed.
Usage: $DG_PY datagen/gallery/sheets.py --index $DG/gallery/gallery_index.json --out $DG/gallery/sheets
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib

import numpy as np
from PIL import Image, ImageDraw

from datagen.gallery.render import font, sheet_steps
from datagen.gallery.runs import dg

MAX_BYTES = 2_000_000
LABEL_W = 250


def rows_of(r: dict) -> list[tuple[str, int]]:
    """(groups, seed) per selected clip, each clip once, in the index's order."""
    groups: dict[int, list[str]] = {}
    for g in r["groups"]:
        for s in g["seeds"]:
            groups.setdefault(s, []).append("first 4 in seed order" if g["group"] != "class" else "class example")
    return [(" + ".join(dict.fromkeys(v)), s) for s, v in groups.items()]


def make_sheet(r: dict, tw: int) -> Image.Image:
    th = tw * 3 // 4
    eps = {e["seed"]: e for e in r["episodes"]}
    rows = rows_of(r)
    f_title, f_lab, f_small = font(16, True), font(12), font(11)
    rh = th + 18
    W = LABEL_W + 8 * (tw + 4) + 12
    H = 34 + len(rows) * (rh + 6)
    img = Image.new("RGB", (W, H), (250, 249, 246))
    d = ImageDraw.Draw(img)
    d.text((8, 8), f"{r['run']}: {r['behaviour']} ({r['task']} task, {r['n']} episodes). Third-person view; 4 frames "
                   f"spread over the episode | 4 consecutive frames around the class's event (marked).",
           fill=(20, 20, 20), font=f_title)
    y = 34
    for grp, seed in rows:
        e = eps[seed]
        L = e["length"]
        z = np.load(dg() / "gallery" / "frames" / f"{r['run']}_{seed}.npz")
        frames = {int(s): f for s, f in zip(z["steps"], z["frames"])}
        even, around = sheet_steps(L, int(e["event_step"]))
        label = [grp,
                 f"seed {seed} · {e['class']}", f"length {L} · first success {e['first_success'] or '-'}",
                 f"event: {e['event']} (step {e['event_step']})"]
        lines = []
        for k, line in enumerate(label):  # wrapped to the label column, nothing drawn under the frames
            words, cur = line.split(" "), ""
            for w in words:
                nxt = f"{cur} {w}".strip()
                if cur and d.textlength(nxt, font=f_lab if k == 1 else f_small) > LABEL_W - 14:
                    lines.append((k, cur))
                    cur = w
                else:
                    cur = nxt
            lines.append((k, cur))
        for i, (k, line) in enumerate(lines):
            d.text((8, y + 4 + 15 * i), line, fill=(20, 20, 20) if k == 1 else (80, 80, 80),
                   font=f_lab if k == 1 else f_small)
        x = LABEL_W
        for k, s in enumerate(even + around):
            fr = Image.fromarray(frames[s]).resize((tw, th), Image.BILINEAR)
            if k == 4:
                x += 8
            img.paste(fr, (x, y))
            ev = k >= 4
            d.rectangle([x, y + th, x + tw - 1, y + th + 16], fill=(200, 55, 30) if ev else (60, 60, 60))
            d.text((x + 4, y + th + 2), f"step {s}" + (" · event" if ev and s == e["event_step"] else ""),
                   fill=(255, 255, 255), font=f_small)
            x += tw + 4
        y += rh + 6
    return img


def save_fit(r: dict, path: pathlib.Path) -> dict:
    for tw in (192, 176, 160, 144, 128, 112, 96, 80):
        img = make_sheet(r, tw)
        for quant in (False, True):
            buf = io.BytesIO()
            (img.quantize(256, method=Image.Quantize.MEDIANCUT) if quant else img).save(buf, "PNG", optimize=True)
            if buf.tell() <= MAX_BYTES:
                path.write_bytes(buf.getvalue())
                return {"run": r["run"], "rows": len(rows_of(r)), "frame_width": tw, "quantised": quant,
                        "bytes": buf.tell(), "size": list(img.size)}
    raise SystemExit(f"{r['run']}: sheet does not fit in 2 MB even at 80 px frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    idx = json.loads(pathlib.Path(a.index).read_text())
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = [save_fit(r, out / f"{r['run']}.png") for r in idx["runs"] if not r.get("missing")]
    for x in res:
        print(json.dumps(x))


if __name__ == "__main__":
    main()
