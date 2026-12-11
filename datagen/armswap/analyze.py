"""Measurements of the closed-loop runs of the arm-swap task, from the runner's
episode files ($DATA_ROOT/eval/armswap/runs/, datagen/armswap/batch.py).

    python -m datagen.armswap.analyze [--seeds 30000000:30000050] [--out results.json]

Per model, task and condition (A; B and C per sync):
  success     the task's own predicate (held 5 steps) at any step; count and Wilson 95% interval;
  ladder      episodes reaching each rung (bowl: reached, grasped, lifted, in_bowl, released_at_rest, success;
              drawer: touched, moved, closed, success), and the median step of each;
  E1 (bowl)   miss at the grasp attempt, 3-D and horizontal: median and p90 (mm); episodes without a grasp attempt
              within 10 cm (E1 then = the smallest distance) counted;
  E2 (B, C)   virtual-vs-actual grasp-centre distance (mm) and angle (deg), pooled over the steps of all episodes, for
              free motion (tool more than 10 cm from the target) and near the target (within 10 cm): median and p90;
  E3 (bowl)   horizontal object-to-bowl-centre distance at the step the object is let go: median and p90 (mm); "let go"
              = the first step at which the object stops being held while the gripper is commanded open (runner.py);
  E3, last let-go (bowl; informational): the same distance at the LAST such step
              of the episode, and the episodes with 0, 1 and 2 or more let-gos. The models often let go and grasp
              again (a re-grasp), so their first let-go is often not a placement; the oracle lets go once;
  counts      clipped commands, Enlight IK failures, joint-rate-limited steps, ghost-IK failures (per query, B),
              force-limit activations (steps),
              resyncs, episodes in which an object or a bowl left the work area.
Paired comparisons over seeds (episodes with the same seed; bootstrap 95% interval, 2000 resamples of seeds):
  B - C (what the swap changes) and A - B (what remains: bridge and body), for success (difference of rates) and, on
  the seeds where both episodes have the value, E1 3-D and E3 (mean of the per-seed differences, mm); also E3 at the
  last let-go, bootstrapped with its own random generator so that every other interval is unchanged by its addition.
Check: oracle_check (the oracle in A: >= 45 of 50 per task and form).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np

RUNS = pathlib.Path(os.environ.get("DATA_ROOT", "")) / "eval" / "armswap" / "runs"
OUT = pathlib.Path(os.environ.get("DATA_ROOT", "")) / "eval" / "armswap" / "results.json"
LADDER = {"bowl": ["reached", "grasped", "lifted", "in_bowl", "released_at_rest", "success"],
          "drawer": ["touched", "moved", "closed", "success"]}
NEAR_M = 0.10
BOOT = 2000


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def q(x, p):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return float(np.percentile(x, p)) if len(x) else None


def let_goes(steps: list[dict]) -> list[tuple[int, float]]:
    """Every let-go of a bowl episode: (step, horizontal object-to-bowl-centre distance in m), with runner.py's rule
    (held at t-1, not held at t, gripper commanded open at t)."""
    out = []
    for t in range(1, len(steps)):
        if steps[t - 1]["is_grasped"] and not steps[t]["is_grasped"] and steps[t]["grip_cmd"] <= 0.5:
            o, b = np.array(steps[t]["obj_pos"][:2]), np.array(steps[t]["bowl_pos"][:2])
            out.append((t, float(np.linalg.norm(o - b))))
    return out


def load(model: str, task: str, cond: str, seeds: range) -> dict[int, dict]:
    d = RUNS / model / task / cond
    out = {}
    for s in seeds:
        f = d / f"seed{s}.json"
        if f.exists():
            out[s] = json.loads(f.read_text())
            if task == "bowl":
                lg = let_goes(json.loads((d / f"seed{s}_steps.json").read_text()))
                out[s]["let_goes"] = len(lg)
                out[s]["e3_last"] = {"step": lg[-1][0], "dist_h_m": lg[-1][1]} if lg else None
    return out


def e2_pooled(model: str, task: str, cond: str, seeds) -> dict:
    """E2 pooled over the steps of the episodes, and (under "clip_kinds") how often each limit of the safety envelope
    clipped a command (one step can be clipped by more than one limit; bridge/core/safety.py names them)."""
    mm, deg, near = [], [], []
    kinds: dict[str, int] = {}
    for s in seeds:
        f = RUNS / model / task / cond / f"seed{s}_steps.json"
        if not f.exists():
            continue
        for r in json.loads(f.read_text()):
            mm.append(r["e2_mm"])
            deg.append(r["e2_deg"])
            near.append(r["tool_to_target_m"] <= NEAR_M)
            for k in (r.get("clip_kinds") or "").split(","):
                if k:
                    kinds[k] = kinds.get(k, 0) + 1
    mm, deg, near = np.array(mm), np.array(deg), np.array(near, dtype=bool)
    if not len(mm):
        return {}
    out = {"steps": int(len(mm)), "near_steps": int(near.sum()), "clip_kinds": dict(sorted(kinds.items()))}
    for name, m in (("all", np.ones_like(near)), ("free", ~near), ("near", near)):
        if m.any():
            out[name] = {"median_mm": float(np.median(mm[m])), "p90_mm": float(np.percentile(mm[m], 90)),
                         "median_deg": float(np.median(deg[m])), "p90_deg": float(np.percentile(deg[m], 90))}
    return out


def summarise(eps: dict[int, dict], task: str, cond: str, model: str, seeds) -> dict:
    n = len(eps)
    k = sum(e["success"] for e in eps.values())
    out = {"n": n, "success": k, "rate": k / n if n else None, "wilson": wilson(k, n)}
    out["ladder"] = {r: sum(e["ladder"].get(r) is not None for e in eps.values()) for r in LADDER[task]}
    out["ladder_median_step"] = {r: q([e["ladder"].get(r) for e in eps.values()], 50) for r in LADDER[task]}
    out["min_tool_to_target_mm_median"] = 1000 * q([e["min_tool_to_target_m"] for e in eps.values()], 50) if n else None
    if task == "bowl":
        e1 = [e["e1"] for e in eps.values()]
        out["e1"] = {"median_3d_mm": 1000 * q([x["dist_3d_m"] for x in e1], 50) if e1 else None,
                     "p90_3d_mm": 1000 * q([x["dist_3d_m"] for x in e1], 90) if e1 else None,
                     "median_h_mm": 1000 * q([x["dist_h_m"] for x in e1], 50) if e1 else None,
                     "p90_h_mm": 1000 * q([x["dist_h_m"] for x in e1], 90) if e1 else None,
                     "attempts": sum(not x["marked_min"] for x in e1), "no_attempt_min_used": sum(x["marked_min"] for x in e1)}
        e3 = [e["e3"]["dist_h_m"] for e in eps.values() if e.get("e3")]
        out["e3"] = {"n": len(e3), "median_mm": 1000 * q(e3, 50) if e3 else None, "p90_mm": 1000 * q(e3, 90) if e3 else None}
        e3l = [e["e3_last"]["dist_h_m"] for e in eps.values() if e.get("e3_last")]
        out["e3_last"] = {"n": len(e3l), "median_mm": 1000 * q(e3l, 50) if e3l else None,
                          "p90_mm": 1000 * q(e3l, 90) if e3l else None}
        ng = [e["let_goes"] for e in eps.values()]
        out["let_goes"] = {"0": sum(x == 0 for x in ng), "1": sum(x == 1 for x in ng), "2+": sum(x >= 2 for x in ng)}
    c = {"force_limit_steps": sum(e["counts"]["force_limit_steps"] for e in eps.values()),
         "force_limit_episodes": sum(e["counts"]["force_limit_steps"] > 0 for e in eps.values()),
         "left_work_area_object": sum(e["left_work_area"]["object"] for e in eps.values()),
         "left_work_area_bowl": sum(e["left_work_area"]["bowl"] for e in eps.values())}
    if cond != "A":
        for key in ("clipped_commands", "enlight_ik_failures", "joint_rate_limited", "resyncs", "ghost_ik_failures"):
            if any(key in e["counts"] for e in eps.values()):
                c[key] = sum(e["counts"].get(key, 0) for e in eps.values())
        c["steps"] = sum(e["steps"] for e in eps.values())
        out["e2"] = e2_pooled(model, task, cond, seeds)
        c["clip_kinds"] = out["e2"].pop("clip_kinds", {})
    out["counts"] = c
    return out


def paired(a: dict[int, dict], b: dict[int, dict], task: str, rng, rng_last=None) -> dict:
    common = sorted(set(a) & set(b))
    if not common:
        return {}
    s = np.array(common)

    def boot(vals: np.ndarray) -> list[float]:
        bs = [np.mean(vals[rng.integers(0, len(vals), len(vals))]) for _ in range(BOOT)]
        return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    out = {"n_pairs": len(s)}
    ds = np.array([float(a[i]["success"]) - float(b[i]["success"]) for i in common])
    out["success_diff"] = {"mean": float(ds.mean()), "ci": boot(ds)}
    if task == "bowl":
        e1 = np.array([1000 * (a[i]["e1"]["dist_3d_m"] - b[i]["e1"]["dist_3d_m"]) for i in common])
        out["e1_3d_diff_mm"] = {"mean": float(e1.mean()), "ci": boot(e1), "n": len(e1)}
        both = [i for i in common if a[i].get("e3") and b[i].get("e3")]
        if both:
            e3 = np.array([1000 * (a[i]["e3"]["dist_h_m"] - b[i]["e3"]["dist_h_m"]) for i in both])
            out["e3_diff_mm"] = {"mean": float(e3.mean()), "ci": boot(e3), "n": len(e3)}
    dm = np.array([1000 * (a[i]["min_tool_to_target_m"] - b[i]["min_tool_to_target_m"]) for i in common])
    out["min_tool_to_target_diff_mm"] = {"mean": float(dm.mean()), "ci": boot(dm)}
    if task == "bowl" and rng_last is not None:
        both = [i for i in common if a[i].get("e3_last") and b[i].get("e3_last")]
        if both:
            v = np.array([1000 * (a[i]["e3_last"]["dist_h_m"] - b[i]["e3_last"]["dist_h_m"]) for i in both])
            bs = [np.mean(v[rng_last.integers(0, len(v), len(v))]) for _ in range(BOOT)]
            out["e3_last_diff_mm"] = {"mean": float(v.mean()), "n": len(v),
                                      "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="30000000:30000050")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--runs", default=None, help="another runs folder; default: eval/armswap/runs")
    args = ap.parse_args()
    a0, a1 = (int(x) for x in args.seeds.split(":"))
    if args.runs:
        global RUNS
        RUNS = pathlib.Path(args.runs)
    seeds = range(a0, a1)
    rng = np.random.default_rng(0)
    rng_last = np.random.default_rng(1)  # E3 at the last let-go only (docstring)
    res = {"seeds": [a0, a1], "models": {}}
    for mdir in sorted(p for p in RUNS.iterdir() if p.is_dir()) if RUNS.exists() else []:
        model = mdir.name
        if model.startswith("dummy"):
            continue
        mres = {}
        for task in ("bowl", "drawer"):
            tdir = mdir / task
            if not tdir.exists():
                continue
            conds = sorted(p.name for p in tdir.iterdir() if p.is_dir())
            eps = {c: load(model, task, c, seeds) for c in conds}
            tres = {c: summarise(eps[c], task, c, model, seeds) for c in conds if eps[c]}
            comp = {}
            for sync in ("threshold", "replan"):
                B, C = eps.get(f"B_{sync}"), eps.get(f"C_{sync}")
                if B and C:
                    comp[f"B-C_{sync}"] = paired(B, C, task, rng, rng_last)
                if eps.get("A") and B:
                    comp[f"A-B_{sync}"] = paired(eps["A"], B, task, rng, rng_last)
            tres["paired"] = comp
            mres[task] = tres
        res["models"][model] = mres
    # the oracle check
    oracle_rows = {}
    for form in ("velocity", "position"):
        m = res["models"].get(f"oracle_{form}", {})
        for task in ("bowl", "drawer"):
            A = m.get(task, {}).get("A")
            if A:
                oracle_rows[f"{task}_{form}"] = {"success": A["success"], "n": A["n"], "pass": A["n"] >= 50 and A["success"] >= 45}
    if oracle_rows:
        res["oracle_check"] = {"rows": oracle_rows, "pass": len(oracle_rows) == 4 and all(r["pass"] for r in oracle_rows.values())}
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("oracle_check",) if k in res}, indent=1))


if __name__ == "__main__":
    main()
