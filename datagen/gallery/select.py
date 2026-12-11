#!/usr/bin/env python3
"""Gallery selection, by a fixed rule on the logged episodes:
- for every run and every class that has at least one episode: the 3 episodes with the lowest seeds
  (EXAMPLES_PER_CLASS = 3);
- for every run, also the first 4 episodes in seed order, whatever their class;
- X1: the 3 lowest-seed kept episodes and the 3 lowest-seed episodes that succeeded but were rejected by the
  smoothness filter (the six that datagen/gallery/collect_x1.py re-ran; the run has no other logged episode, so its
  "first 4 in seed order" are taken among these six and said so).
Classifies the logs of $DG/gallery/data/<run>.npz (datagen/gallery/classify.py) and writes gallery_index.json: per run
the class counts, and per group the rule text, the class count and the chosen seeds, plus the per-episode lines.
The default output, $DG/gallery/gallery_index.json, is the default input of datagen/gallery/page.py and checks.py;
render.py and sheets.py take it with --index.
Usage: $DG_PY datagen/gallery/select.py [--out $DG/gallery/gallery_index.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from datagen.gallery.classify import (BOWL_CLASSES, DRAWER_CLASSES, PLAIN, RULES, SUCCESS_CLASSES, X1_CLASSES,
                                      classify_run)
from datagen.gallery.runs import RUNS, RUN_ORDER, data_dir, dg


def default_index() -> pathlib.Path:
    return dg() / "gallery" / "gallery_index.json"


def classes_of(run: str) -> list[str]:
    return X1_CLASSES if run == "X1" else (BOWL_CLASSES if RUNS[run]["task"] == "bowl" else DRAWER_CLASSES)

EXAMPLES_PER_CLASS = 3
FIRST_N = 4
RULE_TEXT = ("For every run and every class that has at least one episode: the 3 episodes with the lowest seeds. For "
             "every run, also the first 4 episodes in seed order, whatever their class. X1: the 3 lowest-seed kept "
             "episodes and the 3 lowest-seed episodes that succeeded but were rejected by the smoothness filter.")
EP_KEYS = ("seed", "class", "tags", "length", "first_success", "success_once", "success_at_end", "event_step", "event",
           "what", "broke")


def select_run(run: str, rows: list[dict]) -> dict:
    rows = sorted(rows, key=lambda r: r["seed"])
    counts = {c: sum(r["class"] == c for r in rows) for c in classes_of(run)}
    first4 = [r["seed"] for r in rows[:FIRST_N]]
    groups = [{"group": "first 4 in seed order",
               "rule": "the 4 lowest seeds of the run, whatever their class" + (
                   " (X1: among the six re-run episodes, the run's only logged ones)" if run == "X1" else ""),
               "seeds": first4}]
    for c in classes_of(run):
        if counts[c] == 0:
            continue
        seeds = [r["seed"] for r in rows if r["class"] == c][:EXAMPLES_PER_CLASS]
        groups.append({"group": "class", "class": c, "failure": c not in SUCCESS_CLASSES, "rule": RULES[c],
                       "plain": PLAIN[c], "count": counts[c], "seeds": seeds})
    chosen = sorted({s for g in groups for s in g["seeds"]})
    by_seed = {r["seed"]: r for r in rows}
    return {"run": run, "task": RUNS[run]["task"], "behaviour": RUNS[run]["behaviour"], "n": len(rows),
            "class_counts": counts, "groups": groups,
            "episodes": [{k: by_seed[s][k] for k in EP_KEYS} for s in chosen]}


def build() -> dict:
    runs = []
    for run in RUN_ORDER:
        npz = data_dir() / f"{run}.npz"
        if not npz.exists():
            runs.append({"run": run, "missing": True})
            continue
        z = np.load(npz)
        arr = {k: z[k] for k in z.files}
        meta = json.loads((data_dir() / f"{run}.json").read_text())
        extra = ({r["seed"]: {"smoothness": r["smoothness"], "bound": meta["smoothness_bound"]} for r in meta["rows"]}
                 if run == "X1" else None)
        runs.append(select_run(run, classify_run(arr, RUNS[run]["task"], run, extra)))
    return {"rule": RULE_TEXT, "examples_per_class": EXAMPLES_PER_CLASS, "runs": runs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="default: $DG/gallery/gallery_index.json")
    a = ap.parse_args()
    idx = build()
    out = pathlib.Path(a.out) if a.out else default_index()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(idx, indent=1, ensure_ascii=False) + "\n")
    n = sum(len(r.get("episodes", [])) for r in idx["runs"])
    print(json.dumps({"index": str(out), "runs": len(idx["runs"]), "episodes_selected": n,
                      "missing": [r["run"] for r in idx["runs"] if r.get("missing")]}))
    for r in idx["runs"]:
        if r.get("missing"):
            continue
        print(r["run"], len(r["episodes"]), [(g.get("class", g["group"]), g["seeds"]) for g in r["groups"]])


if __name__ == "__main__":
    main()
