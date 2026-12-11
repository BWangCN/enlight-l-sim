"""Response model of the simulated DROID Franka: momentum + dead band + offset.

    python -m datagen.armswap.fit_droid_response

Model, per joint j (transition timing: the action recorded at t drives q[t+1] -> q[t+2]):
    y[t] = a_j y[t-1] + b_j s(d_j[t]; w_j) + c_j,    y[t] = q[t+2] - q[t+1],  y[t-1] = q[t+1] - q[t],
    d[t] = DROID's joint_velocity_to_delta(v_t),     s(d; w) = sign(d) max(|d| - w, 0).
Fit: w_j from a grid of 26 values between 0 and the training
data's median |d_j|, (a_j, b_j, c_j) by least squares at each w, the w with the lowest squared error. Final parameters
from all 100 droid_100 episodes (as the momentum model and franka_response's gain).
Held-out evaluation, reported (5-fold by episode, shuffled with seed 0, and leave-one-lab-out): per joint mean
and RMS one-step residual; the fidelity table (grasp-centre error at 1, 8, 16, 45 steps and the whole episode,
median / p90, windows every 15th step as in check_droid_robot.py) of franka_response, the momentum model and this model, each
refitted without the held-out episodes.
Writes $DATA_ROOT/eval/armswap/droid_response_fit.json and prints the parameters for
datagen/configs/armswap_droid_response.yaml (section momentum_bias).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

import numpy as np

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OUT = DATA_ROOT / "eval/armswap/droid_response_fit.json"
HORIZONS = [1, 8, 16, 45]
STRIDE = 15
N_GRID = 26


def lab_of(ep) -> str:
    """The DROID lab that recorded an episode (from its file path)."""
    return ep.meta["file_path"].split("/r2d2-data-full/")[1].split("/")[0]


def data_hash(eps) -> str:
    """sha256 of the episodes' joint positions, joint-velocity actions, gripper actions and Cartesian positions."""
    h = hashlib.sha256()
    for ep in eps:
        for a in (ep.joint_position, ep.act_joint_velocity, ep.act_gripper_position, ep.cartesian_position):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def deadband(d, w):
    return np.sign(d) * np.maximum(np.abs(d) - w, 0.0)


def transitions(eps):
    from bridge.adapters.franka import droid_joint_velocity_to_delta

    Y, YP, D, E = [], [], [], []
    for i, e in enumerate(eps):
        q, v = e.joint_position.astype(float), e.act_joint_velocity.astype(float)
        if len(q) < 3:
            continue
        Y.append(q[2:] - q[1:-1])
        YP.append(q[1:-1] - q[:-2])
        D.append(droid_joint_velocity_to_delta(v[:-2]))
        E.append(np.full(len(q) - 2, i))
    return {k: np.concatenate(v) for k, v in zip(("Y", "YP", "D", "E"), (Y, YP, D, E))}


def fit_momentum(tr, m):
    a, b = np.zeros(7), np.zeros(7)
    for j in range(7):
        X = np.c_[tr["YP"][m, j], tr["D"][m, j]]
        a[j], b[j] = np.linalg.lstsq(X, tr["Y"][m, j], rcond=None)[0]
    return {"a": a, "b": b, "c": np.zeros(7), "w": np.zeros(7)}


def fit_momentum_bias(tr, m):
    p = {k: np.zeros(7) for k in "abcw"}
    for j in range(7):
        y, yp, d = tr["Y"][m, j], tr["YP"][m, j], tr["D"][m, j]
        best = None
        for w in np.linspace(0.0, float(np.median(np.abs(d))), N_GRID):
            X = np.c_[yp, deadband(d, w), np.ones_like(d)]
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            sse = float(np.sum((y - X @ coef) ** 2))
            if best is None or sse < best[0]:
                best = (sse, w, coef)
        p["w"][j] = best[1]
        p["a"][j], p["b"][j], p["c"][j] = best[2]
    return p


def predict_step(p, yp, d):
    return p["a"] * yp + p["b"] * deadband(d, p["w"]) + p["c"]


def rollout(p, q0, yp0, deltas, lo, hi):
    """Joint path of the response model from q0 with previous step yp0 under the commanded deltas (p None:
    franka_response handled by the caller)."""
    qs = [q0.copy()]
    yp = yp0.copy()
    for d in deltas:
        qn = np.clip(qs[-1] + predict_step(p, yp, d), lo, hi)
        yp = qn - qs[-1]
        qs.append(qn)
    return np.array(qs)


def fidelity(eps, models_by_episode, gain):
    """Fidelity table, windows every STRIDE steps from t0 = 1 plus the whole episode from t0 = 1 (as check_droid_robot.py)."""
    from bridge.adapters.franka import PANDA_Q_LOWER, PANDA_Q_UPPER, droid_joint_velocity_to_delta, panda_flange_chain

    from datagen.armswap.check_droid_robot import _T_gc

    ch, T_gc = panda_flange_chain(), _T_gc()

    def gc(q):
        return (ch.fk(np.atleast_2d(q)) @ T_gc)[:, :3, 3]

    names = ["franka_response"] + list(next(iter(models_by_episode.values())).keys())
    rows = {k: {str(h): [] for h in HORIZONS + ["episode"]} for k in names}
    for i, e in enumerate(eps):
        if i not in models_by_episode:
            continue
        q, v = e.joint_position.astype(float), e.act_joint_velocity.astype(float)
        n = len(q)
        rec = gc(q)
        delta = droid_joint_velocity_to_delta(v)
        starts = [(t0, min(max(HORIZONS), n - 1 - t0), False) for t0 in range(1, n - 1, STRIDE)] + [(1, n - 2, True)]
        for t0, H, whole in starts:
            if H < 1:
                continue
            paths = {}
            qf = [q[t0].copy()]
            for k in range(H):
                qf.append(np.clip(qf[-1] + gain * delta[t0 - 1 + k], PANDA_Q_LOWER, PANDA_Q_UPPER))
            paths["franka_response"] = np.array(qf)
            for name, p in models_by_episode[i].items():
                paths[name] = rollout(p, q[t0], q[t0] - q[t0 - 1], delta[t0 - 1:t0 - 1 + H], PANDA_Q_LOWER, PANDA_Q_UPPER)
            hs = ["episode"] if whole else [h for h in HORIZONS if h <= H]
            for h in hs:
                k = H if h == "episode" else h
                ref = rec[t0 + k]
                for name, path in paths.items():
                    rows[name][str(h)].append(float(np.linalg.norm(gc(path[k])[0] - ref)))

    def stats(x):
        x = 1000 * np.asarray(x)
        return {"n": int(len(x)), "median_mm": float(np.median(x)), "p90_mm": float(np.percentile(x, 90))}

    return {k: {h: stats(x) for h, x in r.items()} for k, r in rows.items()}


def main() -> None:
    from bridge.adapters.alignment import Alignment
    from bridge.policies import droid_data

    t_start = time.time()
    eps = droid_data.all_episodes()
    tr = transitions(eps)
    gain = np.asarray(Alignment.load(profile="table_pad").virtual_franka["response_gain"], dtype=float)
    labs_ep = {i: lab_of(e) for i, e in enumerate(eps)}
    ep_ids = np.unique(tr["E"])
    perm = np.random.default_rng(0).permutation(ep_ids)
    fold_of_ep = {int(e): k for k, f in enumerate(np.array_split(perm, 5)) for e in f}
    splits = {"5fold": fold_of_ep, "leave_one_lab_out": {int(e): labs_ep[int(e)] for e in ep_ids}}
    out = {"definition": " ".join(__doc__.split("\n\n")[2].split()), "n_episodes": len(eps),
           "n_transitions": int(len(tr["Y"])), "data_hash_sha256": data_hash(eps), "evaluation": {}}
    fitters = {"momentum": fit_momentum, "momentum_bias": fit_momentum_bias}
    for split, group_of in splits.items():
        groups = sorted(set(group_of.values()), key=str)
        res = {name: np.zeros_like(tr["Y"]) for name in fitters}
        models_by_episode = {}
        for g in groups:
            test_eps = [e for e, gg in group_of.items() if gg == g]
            mte = np.isin(tr["E"], test_eps)
            for name, fit in fitters.items():
                p = fit(tr, ~mte)
                res[name][mte] = tr["Y"][mte] - predict_step(p, tr["YP"][mte], tr["D"][mte])
                for e in test_eps:
                    models_by_episode.setdefault(e, {})[name] = p
        res["franka_response"] = tr["Y"] - gain * tr["D"]
        out["evaluation"][split] = {
            "residual_mean_mrad": {k: (1000 * r.mean(0)).tolist() for k, r in res.items()},
            "residual_rms_mrad": {k: (1000 * np.sqrt((r ** 2).mean(0))).tolist() for k, r in res.items()},
            "fidelity": fidelity(eps, models_by_episode, gain)}
        print(split, "done", round(time.time() - t_start, 1), flush=True)
    allm = np.ones(len(tr["Y"]), dtype=bool)
    final = {name: {k: v.tolist() for k, v in fit(tr, allm).items()} for name, fit in fitters.items()}
    out["final_all_100"] = final
    out["runtime_s"] = round(time.time() - t_start, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    for split in splits:
        print(split)
        for k, r in out["evaluation"][split]["fidelity"].items():
            print("  ", k, {h: (round(v["median_mm"], 1), round(v["p90_mm"], 1)) for h, v in r.items()})
    p = final["momentum_bias"]
    print("momentum (all 100):", {k: np.round(v, 6).tolist() for k, v in final["momentum"].items() if k in "ab"})
    print("momentum_bias:\n  a: %s\n  b: %s\n  c: %s\n  w: %s" % tuple(
        "[" + ", ".join(f"{x:.6g}" for x in p[k]) + "]" for k in "abcw"))


if __name__ == "__main__":
    main()
