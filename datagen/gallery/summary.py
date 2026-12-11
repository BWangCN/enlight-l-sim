#!/usr/bin/env python3
"""The case gallery in numbers: classify every collected run, compare it with the original evaluation, count the
classes, and print the summary tables.

For every run of datagen/gallery/runs.py it reads the collector's output ($DG/gallery/data/<run>.npz and <run>.json):
- classifies every episode (datagen/gallery/classify.py) and writes $DG/gallery/data/<run>_classes.json;
- compares the run with the original evaluation of the same policy or generator, from what the collector stored of
  it in <run>.json (its success values and its per-episode comparison) and, for M1-M3, from the original generator log
  that <run>.json names: success_once and success at the end (policies), the kept count and the generator's failure
  labels (M1-M3), the six re-run episodes (X1). Status MATCH if success_once is within TOL = 0.02 of the original
  evaluation's (M1-M3: the kept count within TOL x the number of episodes; X1: all six episodes equal), NO MATCH
  otherwise, MISSING if the run's log is missing;
- counts: the class counts add up to the number of episodes; `other` as a share of the run's failures;
- writes $DG/gallery/summary.json and prints the tables (markdown).
Usage: source env.sh && $DG_PY datagen/gallery/summary.py
"""

from __future__ import annotations

import collections
import json

import numpy as np

from datagen.gallery.classify import SUCCESS_CLASSES, classify_run
from datagen.gallery.runs import RUN_ORDER, RUNS, data_dir, logs
from datagen.gallery.select import classes_of

TOL = 0.02


def run_summary(run: str) -> dict:
    R = RUNS[run]
    npz, js = data_dir() / f"{run}.npz", data_dir() / f"{run}.json"
    if not npz.exists() or not js.exists():
        return {"run": run, "status": "MISSING"}
    z = np.load(npz)
    arr = {k: z[k] for k in z.files}
    meta = json.loads(js.read_text())
    extra = None
    if run == "X1":
        extra = {r["seed"]: {"smoothness": r["smoothness"], "bound": meta["smoothness_bound"]} for r in meta["rows"]}
    rows = classify_run(arr, R["task"], run, extra)
    (data_dir() / f"{run}_classes.json").write_text(json.dumps(rows, indent=0))
    n = len(rows)
    once = float(np.mean([r["success_once"] for r in rows]))
    end = float(np.mean([r["success_at_end"] for r in rows]))
    counts = collections.Counter(r["class"] for r in rows)
    out = {"run": run, "task": R["task"], "behaviour": R["behaviour"], "n": n, "success_once": once,
           "success_at_end": end, "class_counts": {c: counts.get(c, 0) for c in classes_of(run)}}
    fails = sum(v for c, v in counts.items() if c not in SUCCESS_CLASSES)
    out["counts_add_up"] = sum(counts.values()) == n and all(c in classes_of(run) for c in counts)
    out["other_share_of_failures"] = (counts.get("other", 0) / fails) if fails else 0.0
    out["tags"] = dict(collections.Counter(t for r in rows for t in r["tags"]))
    out["broke"] = dict(collections.Counter(" + ".join(r["broke"]) or "(5-step hold only)" for r in rows
                                            if r["class"] == "S-undone"))
    cmp = meta.get("comparison", {})
    c = {"per_episode": cmp}
    if R["kind"] in ("ppo", "dp"):
        orig = meta["original"]
        c.update(original_success_once=orig["success_once"], original_success_at_end=orig["success_at_end"],
                 diff_once=once - orig["success_once"], diff_end=end - orig["success_at_end"],
                 episodes_equal=min(cmp["success_once_equal"], cmp["success_at_end_equal"]), episodes=cmp["n"])
        if run == "P2":
            c["object_left_work_area"] = float(np.mean(arr["left_work_area"].any(axis=1)))
        out["status"] = "MATCH" if abs(c["diff_once"]) <= TOL else "NO MATCH"
    elif R["kind"] == "analytical":
        kept = int(arr["gen_kept"].sum())
        gen = collections.Counter(str(x) for x in arr["gen_cls"] if str(x))
        orig_rows = {r["seed"]: r for r in json.loads((logs() / meta["original_json"]).read_text())["rows"]}
        orig = [orig_rows[int(s)] for s in arr["seed"]]
        orig_end = float(np.mean([bool(r["success"]) for r in orig]))
        orig_kept = sum(bool(r["kept"]) for r in orig)
        orig_gen = collections.Counter(r["cls"] for r in orig if r["cls"])
        # whether the original episode used the planner's RRTConnect fallback, which is not seeded
        mismatch = [dict(m, rrt_fallback=int(orig_rows[m["seed"]].get("rrt_segments") or 0) > 0)
                    for m in cmp.get("mismatch", [])]
        c.update(kept=kept, gen_classes=dict(gen), original_kept=orig_kept, original_gen_classes=dict(orig_gen),
                 original_success_at_end=orig_end, diff_end=end - orig_end, diff_kept=kept - orig_kept,
                 episodes_equal=cmp["equal"], episodes=cmp["n"], mismatch=mismatch)
        # the generator's log has success at the last step and the kept flag, not success_once: compare the kept counts
        out["status"] = "MATCH" if abs(kept - orig_kept) / n <= TOL else "NO MATCH"
    else:  # X1: six episodes re-run; the totals come from the original roll-out log
        s0 = meta["original_summary"]
        c.update(episodes_equal=cmp["equal"], episodes=cmp["n"], original_n=s0["n"], original_success=s0["success"],
                 original_kept=s0["kept"], bound=float(meta["smoothness_bound"]))
        out["status"] = "MATCH" if cmp["equal"] == cmp["n"] else "NO MATCH"
    out["comparison"] = c
    return out


def fmt(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".") if x != int(x) else f"{x:.3f}"


def main():
    res = [run_summary(r) for r in RUN_ORDER]
    out = {"runs": res, "tolerance": TOL,
           "all_match": all(r["status"] == "MATCH" for r in res),
           "counts_add_up": all(r.get("counts_add_up", False) for r in res),
           "other_max_share": max(r.get("other_share_of_failures", 0.0) for r in res)}
    p = data_dir().parent / "summary.json"
    p.write_text(json.dumps(out, indent=1))
    print("| run | episodes | success_once (this run / original) | at end (this run / original) | per-episode agreement "
          "with the original | status |")
    print("|---|---|---|---|---|---|")
    for r in res:
        if r["status"] == "MISSING":
            print(f"| {r['run']} | MISSING | | | | MISSING |")
            continue
        c = r["comparison"]
        if r["run"] == "X1":
            print(f"| X1 | 6 re-run (original log: {c['original_n']}) | original log: {c['original_success']} successes "
                  f"| kept {c['original_kept']}; bound {c['bound']:.3f} | {c['episodes_equal']}/{c['episodes']} | "
                  f"{r['status']} |")
        elif "kept" in c:
            print(f"| {r['run']} | {r['n']} | {fmt(r['success_once'])} / not in the generator's log | "
                  f"{fmt(r['success_at_end'])} / {fmt(c['original_success_at_end'])} | {c['episodes_equal']}/"
                  f"{c['episodes']} (kept {c['kept']} / {c['original_kept']}; labels {c['gen_classes']} / "
                  f"{c['original_gen_classes']}) | {r['status']} |")
        else:
            print(f"| {r['run']} | {r['n']} | {fmt(r['success_once'])} / {fmt(c['original_success_once'])} (diff "
                  f"{c['diff_once']:+.4f}) | {fmt(r['success_at_end'])} / {fmt(c['original_success_at_end'])} (diff "
                  f"{c['diff_end']:+.4f}) | {c['episodes_equal']}/{c['episodes']} | {r['status']} |")
    print()
    print("| run | class counts | sum = episodes | other / failures |")
    print("|---|---|---|---|")
    for r in res:
        if r["status"] == "MISSING":
            continue
        cc = ", ".join(f"{c} {v}" for c, v in r["class_counts"].items() if v)
        print(f"| {r['run']} | {cc} | {r['counts_add_up']} | {r['other_share_of_failures']:.3f} |")
    print()
    print(json.dumps({k: out[k] for k in ("all_match", "counts_add_up", "other_max_share")}))
    for r in res:
        if r.get("broke"):
            print(r["run"], "S-undone, conditions false at the first step after success at which one is false:", r["broke"])
        if r.get("tags"):
            print(r["run"], "tags:", r["tags"])
        if r["run"] == "P2" and "comparison" in r:
            print("P2 object_left_work_area:", r["comparison"]["object_left_work_area"])


if __name__ == "__main__":
    main()
