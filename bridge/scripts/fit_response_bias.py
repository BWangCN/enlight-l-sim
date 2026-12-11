#!/usr/bin/env python3
"""Bias-corrected response models of the virtual Franka, fitted and evaluated on all 100 droid_100 episodes.

    python -m bridge.scripts.fit_response_bias [--fig_dir DIR]

Transition timing (the one-step relation of bridge/scripts/droid_replay.py): the action recorded at t, v_t, drives
q[t+1] -> q[t+2].
  y = q[t+2] - q[t+1]        per-step joint motion (target of every model)
  d = delta(v_t)             DROID's joint_velocity_to_delta (0.2 * v, scaled down if max|v| > 1)
  q = q[t+1]                 configuration at which the step starts (what the virtual Franka knows: q_v)
  gripper command            act_gripper_position[t] (DROID: 0 open, 1 closed; closed if >= 0.5)
Diagnostics (all episodes; residual r = y - gain * d with alignment.yaml's response_gain, the franka_response update):
   response curve per joint (y against d in 20 equal-count bins of d, with three shapes fitted to the raw data:
   a line through the origin, a line with an offset, a line through the origin with a dead band |d| <= w; BIC);
   mean residual per joint split by lab (from the episode's file path), gripper command, and q2, q4, q6 tertiles.
Models, per joint j, fitted on training episodes only, all predicting y_j from (q, d):
   gain_only            y = g d                   (the form of franka_response; g refitted on the training fold)
   gain_offset          y = g d + b               (constant offset)
   gain_gravity_offset  y = g d + c0 + c . [z.Jv_j(q), R_f(q)^T (z x a_j(q))]
                        (gravity-shaped: the terms a point payload fixed to panda_link8 adds to joint j's gravity
                        torque; Jv_j = column j of the flange's translational Jacobian, a_j = joint j's axis,
                        R_f = flange rotation, z = vertical, all in the base frame)
   gain_trig_offset     y = g d + ridge(sin q, cos q)
                        (generic, 14 features + intercept; the ridge penalty, not on g and the intercept, chosen by
                        4-fold inner cross-validation per fold)
   deadband_offset      y = g s(d; w) + b,  s(d; w) = sign(d) max(|d| - w, 0)
                        (a dead band of half-width w on the commanded delta plus a constant offset, 3 parameters per
                        joint; w from a grid of 26 values between 0 and the training fold's median |d_j|, g and b by
                        least squares at each w, the w with the lowest squared error)
   Splits: 5-fold by episode (fixed shuffle, seed 0) and leave-one-lab-out (13 labs). Every episode is evaluated
   with the model fitted without it.
Evaluation on held-out episodes only, with zero motion (y = 0) as reference:
   per joint mean residual (y - y_hat) and its t statistic;
   fidelity, the windows of the virtual Franka's fidelity table in bridge/scripts/droid_replay.py: q_v starts at
   q[t0], the h recorded actions that follow are applied as the virtual Franka's state update
   q_v <- clip(q_v + model(q_v, d)) (the action recorded at t-1 drives t -> t+1), grasp-centre error against the
   recording, median / p90, h = 1, 8, 16, 45 and the whole episode (from q[1]);
   whole-episode drift: final grasp-centre position minus the recorded one: median vertical offset, fraction of
   episodes ending above the recording, median vertical drift rate (mm per minute).
Criteria, each model against gain_only on the 5-fold split:
   (i) |mean residual| on J2 and on J6 reduced by at least 70%;
   (ii) fraction of episodes ending above the recording between 35% and 65%, and median |vertical offset| at
        least halved;
   (iii) 8-step median grasp-centre error not worse than gain_only's by more than 1 mm.
Final parameters of every model: fitted on all 100 episodes. One model is written to
bridge/configs/virtual_franka_bias.json with the fit script, the data hash and the cross-validation scores:
  if models meet all three criteria: among those, the fewest parameters, then the lowest 8-step median error;
  otherwise: among the models meeting (i) and (iii), the smallest held-out median |vertical offset|, then the
  fewest parameters; the file then records that no model met all three criteria.
The default state update (bridge/configs/alignment.yaml) is franka_response; this script does not change it.
Writes $DATA_ROOT/eval/response_bias/fit_response_bias.json and figs/response_curves.png.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import time

import numpy as np

from bridge.adapters.alignment import Alignment
from bridge.adapters.franka import PANDA_Q_LOWER, PANDA_Q_UPPER, droid_cartesian_to_T, droid_joint_velocity_to_delta, panda_flange_chain
from bridge.policies import droid_data

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_OUT = ROOT / "bridge/configs/virtual_franka_bias.json"
REFERENCE = "gain_only"
MODELS = (REFERENCE, "gain_offset", "gain_gravity_offset", "gain_trig_offset", "deadband_offset")
DEADBAND_GRID = 25  # deadband_offset: dead-band half-widths np.linspace(0, median |d_j| of the training fold, 26)
RIDGE_ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
HORIZONS = (1, 8, 16, 45)
CHAIN = panda_flange_chain()
Z = np.array([0.0, 0.0, 1.0])


# ----------------------------------------------------------------------------------------------- data
def lab_of(ep) -> str:
    return ep.meta["file_path"].split("/r2d2-data-full/")[1].split("/")[0]


def transitions(eps) -> dict:
    Y, D, Q, G, E = [], [], [], [], []
    for i, ep in enumerate(eps):
        q, v = ep.joint_position, ep.act_joint_velocity
        if len(q) < 3:
            continue
        Y.append(q[2:] - q[1:-1])
        D.append(droid_joint_velocity_to_delta(v[:-2]))
        Q.append(q[1:-1])
        G.append(ep.act_gripper_position[:-2] >= 0.5)
        E.append(np.full(len(q) - 2, i))
    return {k: np.concatenate(v) for k, v in zip("YDQGE", (Y, D, Q, G, E))}


def data_hash(eps) -> str:
    h = hashlib.sha256()
    for ep in eps:
        for a in (ep.joint_position, ep.act_joint_velocity, ep.act_gripper_position, ep.cartesian_position):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- features
def gravity_features(q: np.ndarray) -> np.ndarray:
    """(N, 7, 4): per joint j, [z . Jv_j(q), R_f(q)^T (z x a_j(q))] (base frame, flange = panda_link8)."""
    J, T = CHAIN.jacobian(np.atleast_2d(q))
    Jv, A, Rf = J[:, :3, :], J[:, 3:, :], T[:, :3, :3]
    zxa = np.stack([-A[:, 1, :], A[:, 0, :], np.zeros_like(A[:, 0, :])], axis=1)  # (N, 3, 7)
    f = np.einsum("nki,nkj->nij", Rf, zxa)  # R_f^T (z x a_j): (N, 3, 7)
    return np.concatenate([Jv[:, 2:3, :], f], axis=1).transpose(0, 2, 1)  # (N, 7, 4)


def trig_features(q: np.ndarray) -> np.ndarray:
    q = np.atleast_2d(q)
    return np.concatenate([np.sin(q), np.cos(q)], axis=1)  # (N, 14), the same for every joint


# --------------------------------------------------------------------------------------------- models
def deadband(d: np.ndarray, w: float) -> np.ndarray:
    return np.sign(d) * np.maximum(np.abs(d) - w, 0.0)


def design(model: str, q: np.ndarray, d: np.ndarray, j: int, gf: np.ndarray | None = None, w: float = 0.0) -> np.ndarray:
    """Design matrix for joint j: column 0 = d_j (gain; deadband_offset: the dead-band input s(d_j; w)), then the
    offset columns."""
    n = len(d)
    cols = [deadband(d[:, j:j + 1], w) if model == "deadband_offset" else d[:, j:j + 1]]
    if model in ("gain_offset", "gain_gravity_offset", "gain_trig_offset", "deadband_offset"):
        cols.append(np.ones((n, 1)))
    if model == "gain_gravity_offset":
        cols.append((gravity_features(q) if gf is None else gf)[:, j, :])
    if model == "gain_trig_offset":
        cols.append(trig_features(q))
    return np.concatenate(cols, axis=1)


def solve(X: np.ndarray, y: np.ndarray, ridge: float = 0.0, n_free: int = 2) -> np.ndarray:
    """Least squares; with ridge > 0 the penalty ridge * n on every coefficient after the first n_free (gain and
    intercept are not penalised)."""
    A = X.T @ X
    if ridge > 0:
        P = np.full(X.shape[1], ridge * len(y))
        P[:n_free] = 0.0
        A = A + np.diag(P)
    return np.linalg.solve(A, X.T @ y)


class Model:
    def __init__(self, name: str):
        if name not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        self.name = name
        self.coef: list[np.ndarray] = []
        self.ridge: list[float] = []

    def fit(self, tr: dict, gf: np.ndarray | None = None, inner_groups: np.ndarray | None = None) -> "Model":
        """Columns that are identically zero on the training data are dropped (coefficient 0, listed in
        ``dropped``): for gain_gravity_offset, J1's four gravity features (vertical axis: gravity has no torque
        about it) and two of J7's (the flange point lies on the J7 axis, so z . Jv_7 = 0 and the third component of
        R_f^T (z x a_7) is 0)."""
        self.coef, self.ridge, self.dropped, self.w = [], [], [], [0.0] * 7
        for j in range(7):
            y = tr["Y"][:, j]
            if self.name == "deadband_offset":
                best = None
                for w in np.linspace(0.0, float(np.median(np.abs(tr["D"][:, j]))), DEADBAND_GRID + 1):
                    X = design("deadband_offset", tr["Q"], tr["D"], j, w=w)
                    c = solve(X, y)
                    sse = float(((y - X @ c) ** 2).sum())
                    if best is None or sse < best[0]:
                        best = (sse, float(w), c)
                self.w[j] = best[1]
                self.coef.append(best[2])
                self.ridge.append(0.0)
                self.dropped.append([])
                continue
            X = design(self.name, tr["Q"], tr["D"], j, gf)
            active = np.abs(X).max(0) > 1e-9
            active[0] = True
            lam = 0.0
            if self.name == "gain_trig_offset":
                lam = self._choose_ridge(X[:, active], y, inner_groups)
            self.ridge.append(lam)
            c = np.zeros(X.shape[1])
            c[active] = solve(X[:, active], y, lam)
            self.coef.append(c)
            self.dropped.append(np.flatnonzero(~active).tolist())
        return self

    @staticmethod
    def _choose_ridge(X, y, groups) -> float:
        ug = np.unique(groups)
        rng = np.random.default_rng(1)
        folds = np.array_split(rng.permutation(ug), 4)
        best, best_lam = np.inf, RIDGE_ALPHAS[0]
        for lam in RIDGE_ALPHAS:
            sse = 0.0
            for f in folds:
                te = np.isin(groups, f)
                c = solve(X[~te], y[~te], lam)
                sse += float(((y[te] - X[te] @ c) ** 2).sum())
            if sse < best:
                best, best_lam = sse, lam
        return best_lam

    def predict(self, q: np.ndarray, d: np.ndarray, gf: np.ndarray | None = None) -> np.ndarray:
        q, d = np.atleast_2d(q), np.atleast_2d(d)
        if self.name == "gain_gravity_offset" and gf is None:
            gf = gravity_features(q)
        return np.stack([design(self.name, q, d, j, gf, self.w[j]) @ self.coef[j] for j in range(7)], axis=1)

    def offset(self, q: np.ndarray) -> np.ndarray:
        """The model's per-step motion at d = 0 (rad per step)."""
        q = np.atleast_2d(q)
        return self.predict(q, np.zeros_like(q))

    def n_params(self) -> int:
        return int(sum(len(c) - len(d) for c, d in zip(self.coef, self.dropped))) + (7 if self.name == "deadband_offset" else 0)

    def to_dict(self) -> dict:
        return {"name": self.name, "coef_per_joint": [c.tolist() for c in self.coef], "ridge_alpha": self.ridge,
                "dropped_columns_per_joint": self.dropped,
                "deadband_w_rad": self.w if self.name == "deadband_offset" else None, "n_params": self.n_params()}


# ------------------------------------------------------------------------------------------ diagnostics
def response_curves(tr: dict, gain: np.ndarray, nbins: int = 20) -> dict:
    out = {}
    for j in range(7):
        d, y = tr["D"][:, j], tr["Y"][:, j]
        edges = np.unique(np.quantile(d, np.linspace(0, 1, nbins + 1)))
        idx = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(edges) - 2)
        bins = []
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum() < 2:
                continue
            bins.append({"d_mean_mrad": float(1000 * d[m].mean()), "y_mean_mrad": float(1000 * y[m].mean()),
                         "y_se_mrad": float(1000 * y[m].std() / np.sqrt(m.sum())), "n": int(m.sum())})
        n = len(d)
        fits = {}
        g0 = float(d @ y / (d @ d))
        sse0 = float(((y - g0 * d) ** 2).sum())
        fits["origin"] = {"gain": g0, "sse": sse0, "k": 1}
        X = np.stack([d, np.ones(n)], 1)
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        fits["offset"] = {"gain": float(c[0]), "offset_mrad": float(1000 * c[1]), "sse": float(((y - X @ c) ** 2).sum()), "k": 2}
        best = None
        for w in np.linspace(0.0, np.quantile(np.abs(d), 0.5), 26)[1:]:
            dd = np.sign(d) * np.maximum(np.abs(d) - w, 0.0)
            g = float(dd @ y / max(dd @ dd, 1e-18))
            sse = float(((y - g * dd) ** 2).sum())
            if best is None or sse < best["sse"]:
                best = {"gain": g, "dead_band_mrad": float(1000 * w), "sse": sse, "k": 2}
        fits["dead_band"] = best
        for f in fits.values():
            f["bic"] = float(n * np.log(f["sse"] / n) + f["k"] * np.log(n))
        out[f"J{j + 1}"] = {"bins": bins, "fits": fits, "best_by_bic": min(fits, key=lambda k: fits[k]["bic"]),
                            "config_gain": float(gain[j])}
    return out


def residual_splits(eps, tr: dict, gain: np.ndarray) -> dict:
    r = tr["Y"] - gain * tr["D"]

    def stats(m):
        x = r[m]
        return {"n": int(m.sum()), "mean_mrad": (1000 * x.mean(0)).round(3).tolist(),
                "t": (x.mean(0) / (x.std(0) / np.sqrt(max(len(x), 2)))).round(2).tolist()}

    labs = np.array([lab_of(eps[i]) for i in tr["E"]])
    out = {"all": stats(np.ones(len(r), bool)),
           "by_lab": {lab: stats(labs == lab) for lab in sorted(set(labs))},
           "by_gripper": {"open": stats(~tr["G"]), "closed": stats(tr["G"])}}
    for j in (1, 3, 5):
        qs = tr["Q"][:, j]
        t1, t2 = np.quantile(qs, [1 / 3, 2 / 3])
        out[f"by_q{j + 1}_tertile"] = {f"[{lo:.2f}, {hi:.2f})": stats((qs >= lo) & (qs < hi))
                                       for lo, hi in ((-np.inf, t1), (t1, t2), (t2, np.inf))}
    return out


# ------------------------------------------------------------------------------------------- evaluation
def integrate(model: Model | None, q0: np.ndarray, D: np.ndarray) -> np.ndarray:
    """q_v after applying deltas D (N, h, 7) from q0 (N, 7) with model's state update (None = zero motion)."""
    qv = q0.copy()
    if model is None:
        return qv
    for k in range(D.shape[1]):
        qv = np.clip(qv + model.predict(qv, D[:, k]), PANDA_Q_LOWER, PANDA_Q_UPPER)
    return qv


def evaluate(eps, held_models: dict[int, dict[str, Model]], al: Alignment) -> dict:
    """held_models[episode index][model name] = the model fitted without that episode."""
    T_l8_tcp = al.T_link8_tcp
    names = list(next(iter(held_models.values())).keys())
    out = {}
    tr = transitions(eps)
    # per joint residuals on held-out transitions
    res = {m: np.zeros_like(tr["Y"]) for m in names}
    for i in np.unique(tr["E"]):
        sel = tr["E"] == i
        for m in names:
            res[m][sel] = tr["Y"][sel] - held_models[i][m].predict(tr["Q"][sel], tr["D"][sel])
    res["zero_motion"] = tr["Y"]
    out["residual"] = {m: {"mean_mrad": (1000 * r.mean(0)).tolist(), "rms_mrad": (1000 * np.sqrt((r**2).mean(0))).tolist(),
                           "t": (r.mean(0) / (r.std(0) / np.sqrt(len(r)))).tolist()} for m, r in res.items()}
    # fidelity at fixed horizons (all starts of every episode, model of the episode's fold)
    fid = {}
    for h in HORIZONS:
        errs = {m: [] for m in names + ["zero_motion"]}
        for i, ep in enumerate(eps):
            q, v = ep.joint_position, ep.act_joint_velocity
            L = len(q)
            starts = np.arange(1, L - h)
            if len(starts) == 0:
                continue
            tc = (droid_cartesian_to_T(ep.cartesian_position[starts + h]) @ T_l8_tcp)[:, :3, 3]
            D = np.stack([droid_joint_velocity_to_delta(v[starts + k - 1]) for k in range(h)], axis=1)
            for m in names + ["zero_motion"]:
                qv = integrate(None if m == "zero_motion" else held_models[i][m], q[starts], D)
                errs[m].append(np.linalg.norm((CHAIN.fk(qv) @ T_l8_tcp)[:, :3, 3] - tc, axis=1))
        fid[str(h)] = {m: {"median_mm": float(1000 * np.median(np.concatenate(e))),
                           "p90_mm": float(1000 * np.percentile(np.concatenate(e), 90)),
                           "n": int(sum(len(x) for x in e))} for m, e in errs.items()}
    # whole episode, from q[1]
    ep_err = {m: [] for m in names + ["zero_motion"]}
    drift = {m: [] for m in names + ["zero_motion"]}
    dur = []
    for i, ep in enumerate(eps):
        q, v = ep.joint_position, ep.act_joint_velocity
        L = len(q)
        if L < 3:
            continue
        tc = (droid_cartesian_to_T(ep.cartesian_position[-1]) @ T_l8_tcp)[:3, 3]
        D = droid_joint_velocity_to_delta(v[: L - 2])[None]
        for m in names + ["zero_motion"]:
            qv = integrate(None if m == "zero_motion" else held_models[i][m], q[1][None], D)
            p = (CHAIN.fk(qv) @ T_l8_tcp)[0, :3, 3]
            ep_err[m].append(float(np.linalg.norm(p - tc)))
            drift[m].append(p - tc)
        dur.append((L - 2) / al.control_rate_hz)
    fid["episode"] = {m: {"median_mm": float(1000 * np.median(e)), "p90_mm": float(1000 * np.percentile(e, 90)),
                          "n": len(e)} for m, e in ep_err.items()}
    out["fidelity"] = fid
    dur = np.array(dur)
    out["drift"] = {m: {"median_vertical_mm": float(1000 * np.median(np.array(d)[:, 2])),
                        "median_abs_vertical_mm": float(1000 * np.median(np.abs(np.array(d)[:, 2]))),
                        "fraction_above": float((np.array(d)[:, 2] > 0).mean()),
                        "median_rate_mm_per_min": float(1000 * np.median(np.array(d)[:, 2] / dur * 60)),
                        "mean_xyz_mm": (1000 * np.array(d).mean(0)).tolist()} for m, d in drift.items()}
    return out


def criteria(ev: dict, model: str) -> dict:
    r0, r = ev["residual"][REFERENCE]["mean_mrad"], ev["residual"][model]["mean_mrad"]
    red = {f"J{j + 1}": 1 - abs(r[j]) / abs(r0[j]) for j in (1, 5)}
    d0, d = ev["drift"][REFERENCE], ev["drift"][model]
    f8_0, f8 = ev["fidelity"]["8"][REFERENCE]["median_mm"], ev["fidelity"]["8"][model]["median_mm"]
    c = {"i_reduction_J2": red["J2"], "i_reduction_J6": red["J6"], "i": bool(red["J2"] >= 0.7 and red["J6"] >= 0.7),
         "ii_fraction_above": d["fraction_above"], "ii_median_abs_vertical_mm": d["median_abs_vertical_mm"],
         f"ii_{REFERENCE}_median_abs_vertical_mm": d0["median_abs_vertical_mm"],
         "ii": bool(0.35 <= d["fraction_above"] <= 0.65 and d["median_abs_vertical_mm"] <= 0.5 * d0["median_abs_vertical_mm"]),
         "iii_8step_median_mm": f8, f"iii_{REFERENCE}_8step_median_mm": f8_0, "iii": bool(f8 <= f8_0 + 1.0)}
    c["all"] = bool(c["i"] and c["ii"] and c["iii"])
    return c


def cross_validate(eps, tr: dict, groups: np.ndarray, gf: np.ndarray) -> dict[int, dict[str, Model]]:
    """groups: one label per transition (fold id); returns the held-out model of every episode."""
    held = {}
    for g in np.unique(groups):
        te = groups == g
        trn = {k: v[~te] for k, v in tr.items()}
        models = {m: Model(m).fit(trn, gf[~te], inner_groups=tr["E"][~te]) for m in MODELS}
        for i in np.unique(tr["E"][te]):
            held[int(i)] = models
    return held


# ----------------------------------------------------------------------------------------------- figures
def fig_response(curves: dict, path: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 7, figsize=(21, 3.4), sharey=False)
    for j, ax in enumerate(axes):
        c = curves[f"J{j + 1}"]
        x = [b["d_mean_mrad"] for b in c["bins"]]
        y = [b["y_mean_mrad"] for b in c["bins"]]
        e = [b["y_se_mrad"] for b in c["bins"]]
        ax.errorbar(x, y, yerr=e, fmt="o", ms=4, color="#2a6fdb", ecolor="#9db8e8", label="binned mean")
        xs = np.linspace(min(x), max(x), 50)
        ax.plot(xs, c["config_gain"] * xs, color="#888888", lw=1.5, label="config gain, no offset")
        f = c["fits"]["offset"]
        ax.plot(xs, f["gain"] * xs + f["offset_mrad"], color="#e0662f", lw=1.5, ls="--", label="fit with offset")
        ax.axhline(0, color="#cccccc", lw=0.8)
        ax.axvline(0, color="#cccccc", lw=0.8)
        ax.set_title(f"J{j + 1} (best by BIC: {c['best_by_bic']})", fontsize=9)
        ax.set_xlabel("commanded delta (mrad)")
        if j == 0:
            ax.set_ylabel("observed step q[t+2]-q[t+1] (mrad)")
            ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# -------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig_dir", default=str(DATA_ROOT / "eval/response_bias/figs"))
    args = ap.parse_args()
    t0 = time.time()
    al = Alignment.load()
    gain = np.asarray(al.virtual_franka["response_gain"], dtype=float)
    eps = droid_data.all_episodes()
    tr = transitions(eps)
    gf = gravity_features(tr["Q"])
    labs = np.array([lab_of(eps[i]) for i in tr["E"]])
    out = {"definition": " ".join(__doc__.split("\n\n")[1].split()), "n_episodes": len(eps), "n_transitions": int(len(tr["Y"])),
           "data_hash_sha256": data_hash(eps), "config_gain": gain.tolist(),
           "labs": {lab: int(len({int(e) for e in tr["E"][labs == lab]})) for lab in sorted(set(labs))}}
    # diagnostics
    out["response_curves"] = response_curves(tr, gain)
    out["residual_splits"] = residual_splits(eps, tr, gain)
    print("diagnostics done", round(time.time() - t0, 1), flush=True)
    # cross-validated models
    ep_ids = np.unique(tr["E"])
    perm = np.random.default_rng(0).permutation(ep_ids)
    fold_of_ep = {int(e): k for k, f in enumerate(np.array_split(perm, 5)) for e in f}
    splits = {"5fold": np.array([fold_of_ep[int(e)] for e in tr["E"]]), "leave_one_lab_out": labs}
    out["evaluation"] = {}
    for split, groups in splits.items():
        held = cross_validate(eps, tr, groups, gf)
        ev = evaluate(eps, held, al)
        ev["criteria"] = {m: criteria(ev, m) for m in MODELS if m != REFERENCE}
        out["evaluation"][split] = ev
        print(split, "done", round(time.time() - t0, 1), json.dumps({m: c["all"] for m, c in ev["criteria"].items()}), flush=True)
    # final fit on all episodes
    final = {m: Model(m).fit(tr, gf, inner_groups=tr["E"]) for m in MODELS}
    out["final_models"] = {m: f.to_dict() for m, f in final.items()}
    cv = out["evaluation"]["5fold"]
    ok = [m for m in MODELS if m != REFERENCE and cv["criteria"][m]["all"]]
    if ok:
        best = min(ok, key=lambda m: (final[m].n_params(), cv["fidelity"]["8"][m]["median_mm"]))
    else:
        cand = [m for m in MODELS if m != REFERENCE and cv["criteria"][m]["i"] and cv["criteria"][m]["iii"]]
        best = min(cand, key=lambda m: (cv["drift"][m]["median_abs_vertical_mm"], final[m].n_params())) if cand else None
    out["best_model"] = best
    out["best_model_meets_all_criteria"] = bool(ok)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = {"description": "Bias-corrected virtual Franka state update franka_response_bias, fitted on all 100 droid_100 "
                          "episodes by bridge/scripts/fit_response_bias.py and read by bridge/adapters/virtual_franka.py "
                          "(ResponseBias). Per joint j, with d_j = DROID joint_velocity_to_delta(v)_j (velocity form) or "
                          "q_target_j - q_v_j (absolute-target form): q_v[j] <- q_v[j] + coef[0] * u_j + "
                          "coef[1:] . features_j(q_v), u_j = d_j (gain_offset, gain_gravity_offset, gain_trig_offset) or "
                          "sign(d_j) max(|d_j| - w_j, 0) (deadband_offset, w_j = deadband_w_rad); features: gain_offset "
                          "and deadband_offset [1]; gain_gravity_offset [1, z.Jv_j(q), R_f(q)^T (z x a_j(q))] "
                          "(R_f = flange rotation); gain_trig_offset [1, sin q, cos q].",
           "model": best, "meets_all_criteria": bool(ok),
           "selection_rule": ("all three criteria met: the fewest parameters, then the lowest 8-step median error" if ok else
                              "no model met all three criteria: among the models meeting (i) and (iii), the smallest "
                              "held-out median |vertical offset| (5-fold), then the fewest parameters"),
           "parameters": final[best].to_dict() if best else None,
           "fit_script": "bridge/scripts/fit_response_bias.py", "fit_commit": commit,
           "data": "droid_100 (all 100 episodes), $DATA_ROOT/datasets/droid_100_npz",
           "data_hash_sha256": out["data_hash_sha256"],
           "cross_validation": {split: {"criteria": out["evaluation"][split]["criteria"].get(best) if best else None,
                                        "residual_mean_mrad": {m: out["evaluation"][split]["residual"][m]["mean_mrad"]
                                                               for m in (REFERENCE, best) if m},
                                        "fidelity_8_median_mm": {m: out["evaluation"][split]["fidelity"]["8"][m]["median_mm"]
                                                                 for m in (REFERENCE, best) if m}}
                                for split in splits},
           "note": None if ok else ("no model met all three criteria; the default state update "
                                    "(bridge/configs/alignment.yaml) is franka_response")}
    CONFIG_OUT.write_text(json.dumps(cfg, indent=1))
    fig_dir = pathlib.Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_response(out["response_curves"], fig_dir / "response_curves.png")
    out["wall_s"] = round(time.time() - t0, 1)
    p = DATA_ROOT / "eval/response_bias/fit_response_bias.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({"best_model": best, "criteria_5fold": cv["criteria"], "wall_s": out["wall_s"]}, indent=1))


if __name__ == "__main__":
    main()
