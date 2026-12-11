#!/usr/bin/env python3
"""Direction of the Robotiq closing axis in panda_link8 axes, from the droid_100 wrist images.

    python -m bridge.scripts.wrist_flow [--fig_dir DIR]

What alignment.yaml implies: the closing axis is the grasp-centre frame's y axis (tip_alignment, T_gc_tcp source),
so in panda_link8 axes it is T_link8_gc[:3, :3] @ e_y; its angle phi = atan2(y, x) about the flange z axis, modulo
180 deg. For a rotation theta of the grasp-centre frame about the flange z axis (the parametrisation of
bridge/scripts/mount_sensitivity.py), phi = theta + 90 deg (mod 180): theta = 0 puts the closing axis along the
flange y axis, theta = 90 deg along the flange x axis.

Measurement (no model, OpenCV Farneback dense flow on consecutive 320x180 wrist frames, decoded with PIL):
 1. Sign and axis convention check on synthetic pairs: a recorded wrist frame shifted by known (dx, dy) pixels
    (image y down) must give a background flow of (dx, dy) within 0.1 px.
 2. Camera axes in flange axes. Flange poses by FK of the recorded joint positions (panda_link8); per frame the
    translation v = R_f(t)^T (p(t+1) - p(t)) and the rotation vector w of R_f(t)^T R_f(t+1), both in flange axes
    (R_f = flange rotation). Background flow = per-component median of the flow over the upper part of the image
    (rows < BG_ROWS; the fingers occupy the lower part). For a static background the flow is -(f/Z) times the
    camera's lateral translation, so with camera axes x right, y down (the image axes) rotated by psi about the
    flange z axis from the flange axes, the lateral block is A = -(f/Z) Rz(-psi): psi is read from the rotation
    part of -A (polar decomposition; a negative determinant means a mirrored image and is recorded).
    Estimate (psi): per episode, all moving frames (|v| >= 1 mm or rotation >= 0.25 deg per frame, gripper not
    moving), least squares flow = A v_xy + a_z v_z + B w + c. The flange rotates 0.6 deg per frame (median) while
    it moves, and at these speeds the rotational flow is as large as the translational one, so the rotation and
    the axial motion are regressed out instead of selected away.
    Literal 2x2 check (psi_literal): frames with |v_xy| >= LAT_MIN, |v_z| <= 0.5 |v_xy|, rotation <= ROT_MAX per
    frame; per episode (>= MIN_FRAMES frames) the 2x2 map flow = A v_xy.
    The image/state lag (0 or +-1 frame) is chosen by the median R^2 of the estimate's fit and recorded.
 3. Closing axis in the image. Frames where the measured gripper position changes by >= GRIP_MIN per frame while
    the flange is nearly still (|v| <= STILL_V, rotation <= ROT_MAX). Flow vectors in the lower part of the image
    (rows >= BG_ROWS) above FLOW_MIN px; the fingers move in opposite directions, so their axis is the principal
    axis of the flow vectors (doubled-angle mean weighted by magnitude^2): beta, modulo 180 deg.
 4. Combination: phi = beta + psi (mod 180) per episode that has both; theta = phi - 90 deg. Circular means
    (doubled angles), 95% bootstrap intervals over episodes (2000 resamples, seed 0), pooled and per lab.
    Wrist images rotated by 180 deg appear as psi about 180 deg away from the others: per-episode psi listed.
 5. Classification (key "verdict") against the rotation theta of the tip alignment in alignment.yaml: "consistent
    with the configured angle" if theta is within 20 deg of it (mod 180); "inconsistent, closest candidate X deg"
    if within 20 deg of another multiple of 45 deg; else "inconclusive". theta is given in [-90, 90) (mod 180),
    its interval as theta plus the bootstrap deviations. Per lab, a classification needs at least
    MIN_LAB_EPISODES episodes; below that it reads "inconclusive (n < 3)".
 6. Camera notes: roll psi of the camera about the tool axis relative to the flange axes, and relative to the
    closing axis (beta); the focus of expansion (FOE) of the background flow in frames where the flange moves
    mostly along its z axis, converted to an angle with an assumed focal length. The FOE fit assumes one depth for
    the whole background, which a table seen at an angle violates, so it is marked unreliable; DROID's own
    calibration (bridge/scripts/droid_raw_extrinsics.py) gives the camera's tilt directly.
Writes $DATA_ROOT/eval/geometry/wrist_flow.json and figs/wrist_flow.png.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from bridge.adapters.alignment import Alignment
from bridge.adapters.franka import panda_flange_chain
from bridge.core.transforms import rotation_angle_between
from bridge.policies import droid_data

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
CAM = "wrist_image_left"
H, W = 180, 320
BG_ROWS = 80  # background: rows [0, 80); fingers and gripper body: rows [80, 180)
LAT_MIN = 0.0015  # m per frame (22.5 mm/s), literal selection
ROT_MAX = np.deg2rad(0.5)  # per frame, literal selection
MOVE_V = 0.001  # primary fit: frames with |v| >= 1 mm or rotation >= MOVE_ROT per frame
MOVE_ROT = np.deg2rad(0.25)
STILL_V = 0.001  # m per frame
GRIP_MIN = 0.03  # change of DROID's gripper position (0 open .. 1 closed) per frame
FLOW_MIN = 0.5  # px
MIN_FRAMES = 8
N_BOOT = 2000
MIN_LAB_EPISODES = 3
ASSUMED_FX = 0.5 * W / np.tan(np.deg2rad(102.0) / 2)  # ZED Mini nominal 102 deg horizontal FOV (assumption)
FARNEBACK = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dense flow (H, W, 2) from frame a to frame b: a(y, x) ~ b(y + f[..., 1], x + f[..., 0]) (OpenCV)."""
    return cv2.calcOpticalFlowFarneback(gray(a), gray(b), None, **FARNEBACK)


def bg_flow(f: np.ndarray) -> np.ndarray:
    return np.median(f[:BG_ROWS, 8:-8].reshape(-1, 2), axis=0)


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def wrap90(a):
    return (np.asarray(a) + 90.0) % 180.0 - 90.0


def axial_mean(deg: np.ndarray, w: np.ndarray | None = None) -> float:
    """Mean of axes (mod 180) via doubled angles."""
    d = np.deg2rad(2 * np.asarray(deg))
    w = np.ones_like(d) if w is None else np.asarray(w)
    return float(np.rad2deg(np.arctan2((w * np.sin(d)).sum(), (w * np.cos(d)).sum())) / 2)


def circ_mean(deg: np.ndarray) -> float:
    d = np.deg2rad(np.asarray(deg))
    return float(np.rad2deg(np.arctan2(np.sin(d).mean(), np.cos(d).mean())))


def synthetic_check(img: np.ndarray) -> dict:
    out = []
    for dx, dy in ((3.0, 0.0), (0.0, 3.0), (-2.5, 1.5), (4.0, -2.0)):
        M = np.float32([[1, 0, dx], [0, 1, dy]])  # content moves by (+dx, +dy): x right, y down
        b = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = bg_flow(flow(img, b))
        out.append({"shift_px": [dx, dy], "measured_px": [round(float(m[0]), 3), round(float(m[1]), 3)]})
    err = max(max(abs(o["measured_px"][0] - o["shift_px"][0]), abs(o["measured_px"][1] - o["shift_px"][1])) for o in out)
    return {"pairs": out, "max_abs_err_px": err, "pass": bool(err <= 0.1)}


def flange_motion(chain, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T = chain.fk(q)
    Rf, p = T[:, :3, :3], T[:, :3, 3]
    v = np.einsum("tji,tj->ti", Rf[:-1], p[1:] - p[:-1])  # R_f(t)^T (p(t+1) - p(t))
    rot = rotation_angle_between(Rf[:-1], Rf[1:])
    return v, rot, Rf


def episode_data(ep, chain, lags=(-1, 0, 1)) -> dict:
    q, g = ep.joint_position, ep.gripper_position
    v, rot, Rf = flange_motion(chain, q)
    w = Rot.from_matrix(np.einsum("tji,tjk->tik", Rf[:-1], Rf[1:])).as_rotvec()  # flange axes, rad per frame
    L = len(q)
    lat = np.linalg.norm(v[:, :2], axis=1)
    gmov = np.abs(np.diff(g)) >= GRIP_MIN
    sel = np.nonzero((lat >= LAT_MIN) & (np.abs(v[:, 2]) <= 0.5 * lat) & (rot <= ROT_MAX))[0]
    mov = np.nonzero(((np.linalg.norm(v, axis=1) >= MOVE_V) | (rot >= MOVE_ROT)) & ~gmov)[0]
    axial = np.nonzero((np.abs(v[:, 2]) >= LAT_MIN) & (lat <= 0.3 * np.abs(v[:, 2])) & (rot <= ROT_MAX))[0]
    grip = np.nonzero((np.abs(np.diff(g)) >= GRIP_MIN) & (np.linalg.norm(v, axis=1) <= STILL_V) & (rot <= ROT_MAX))[0]
    allt = np.concatenate([sel, mov, axial, grip])
    need = sorted({t + k for t in allt for k in lags} | {t + k + 1 for t in allt for k in lags})
    imgs = {t: ep.image(CAM, t, decoder="pil") for t in need if 0 <= t < L}
    out = {"lat": {}, "full": {}, "beta": None, "foe": None}
    cache = {}

    def bgf(a):
        if a not in cache:
            cache[a] = bg_flow(flow(imgs[a], imgs[a + 1]))
        return cache[a]

    for k in lags:  # image pair (t+k, t+k+1) against the flange motion t -> t+1
        out["lat"][k] = [(v[t, :2], bgf(t + k)) for t in sel if t + k >= 0 and t + k + 1 < L]
        out["full"][k] = [(v[t], bgf(t + k), w[t]) for t in mov if t + k >= 0 and t + k + 1 < L]
    # closing axis: flow vectors of the lower image part during gripper motion with the arm still
    angs, wts, n_used = [], [], 0
    for t in grip:
        f = flow(imgs[t], imgs[t + 1])[BG_ROWS:].reshape(-1, 2)
        m = np.linalg.norm(f, axis=1)
        keep = m >= FLOW_MIN
        if keep.sum() < 50:
            continue
        n_used += 1
        angs.append(np.rad2deg(np.arctan2(f[keep, 1], f[keep, 0])))
        wts.append(m[keep] ** 2)
    if n_used:
        out["beta"] = {"deg": axial_mean(np.concatenate(angs), np.concatenate(wts)), "frames": n_used}
    # focus of expansion from frames moving mostly along the flange z axis: background flow ~ s * (x - x0)
    if len(axial) >= 3:
        A_rows, b_rows = [], []
        ys, xs = np.mgrid[0:BG_ROWS:8, 8:W - 8:8]
        for t in axial:
            f = flow(imgs[t], imgs[t + 1])[ys, xs]  # sparse grid of the background
            # per frame: f = s (p - p0) -> f_x = s x - s x0, f_y = s y - s y0; solve [x 1 0; y 0 1] [s, -s x0, -s y0]
            X = np.zeros((2 * xs.size, 3))
            X[: xs.size, 0], X[: xs.size, 1] = xs.ravel(), 1
            X[xs.size:, 0], X[xs.size:, 2] = ys.ravel(), 1
            sol, *_ = np.linalg.lstsq(X, np.concatenate([f[..., 0].ravel(), f[..., 1].ravel()]), rcond=None)
            if abs(sol[0]) > 1e-3:
                A_rows.append([-sol[1] / sol[0], -sol[2] / sol[0], np.sign(v[t, 2]) * np.sign(sol[0])])
        if A_rows:
            a = np.array(A_rows)
            out["foe"] = {"x0_px": float(np.median(a[:, 0])), "y0_px": float(np.median(a[:, 1])), "frames": len(a),
                          "expansion_when_moving_forward_fraction": float(np.mean(a[:, 2] > 0))}
    return out


def fit_psi(rows, full: bool = False) -> dict | None:
    """full=False: rows (v_xy, flow), flow = A v_xy. full=True: rows (v, flow, w), flow = A v_xy + a_z v_z + B w + c."""
    if len(rows) < (3 * MIN_FRAMES if full else MIN_FRAMES):
        return None
    F = np.array([r[1] for r in rows])
    if full:
        X = np.concatenate([np.array([r[0] for r in rows]), np.array([r[2] for r in rows]), np.ones((len(rows), 1))], axis=1)
    else:
        X = np.array([r[0] for r in rows])
    C, *_ = np.linalg.lstsq(X, F, rcond=None)  # F = X C; the first two rows of C are A^T
    A = C[:2].T
    res = F - X @ C
    r2 = 1 - (res**2).sum() / ((F - F.mean(0)) ** 2).sum()
    U, S, Vt = np.linalg.svd(-A)
    Rm = U @ Vt
    det = float(np.linalg.det(Rm))
    # -A = k Rz(-psi): the rotation angle of -A is -psi
    psi = -np.rad2deg(np.arctan2(Rm[1, 0], Rm[0, 0]))
    return {"psi_deg": float(wrap180(psi)), "det": det, "r2": float(r2), "n": len(rows),
            "scale_px_per_m": [float(s) for s in S]}


def boot_interval(est_fn, groups: list, point: float, axial: bool, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(groups)
    bs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        bs.append(est_fn([groups[i] for i in idx]))
    dev = (wrap90 if axial else wrap180)(np.array(bs) - point)
    lo, hi = np.percentile(dev, [2.5, 97.5])
    return [float(point + lo), float(point + hi)]


def verdict(theta: float, lo: float, hi: float, configured: float, n: int | None = None) -> dict:
    """Classification of theta (deg, mod 180) against the configured rotation and the multiples of 45 deg."""
    cands = [0.0, 45.0, 90.0, 135.0]
    dist = {c: float(abs(wrap90(theta - c))) for c in cands}
    closest = min(dist, key=dist.get)
    if n is not None and n < MIN_LAB_EPISODES:
        v = f"inconclusive (n < {MIN_LAB_EPISODES})"
    elif abs(wrap90(theta - configured)) <= 20:
        v = f"consistent with the configured angle ({configured:.0f} deg)"
    elif dist[closest] <= 20:
        v = f"inconsistent, closest candidate {closest:.0f} deg"
    else:
        v = "inconclusive"
    return {"verdict": v, "distance_to_candidates_deg": dist, "interval_width_deg": float(hi - lo)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig_dir", default=str(DATA_ROOT / "eval/geometry/figs"))
    args = ap.parse_args()
    t0 = time.time()
    al = Alignment.load()
    ey = al.T_link8_gc[:3, :3] @ np.array([0.0, 1.0, 0.0])
    phi_cfg = float(wrap90(np.rad2deg(np.arctan2(ey[1], ey[0]))))
    theta_cfg = round(float(90.0 - (180.0 - phi_cfg) % 180.0), 6)  # theta = phi - 90 deg, in (-90, 90]
    eps = droid_data.all_episodes()
    chain = panda_flange_chain()
    syn = synthetic_check(eps[0].image(CAM, 0, decoder="pil"))
    print("synthetic check", syn["pass"], syn["max_abs_err_px"], flush=True)
    per_ep = []
    for i, ep in enumerate(eps):
        d = episode_data(ep, chain)
        lab = ep.meta["file_path"].split("/r2d2-data-full/")[1].split("/")[0]
        per_ep.append({"index": int(ep.index), "lab": lab, "data": d})
        if i % 20 == 0:
            print(f"episode {i} ({time.time() - t0:.0f} s)", flush=True)
    # image/state lag by pooled R^2 (one 2x2 map per episode, residuals pooled)
    lag_r2 = {}
    for k in (-1, 0, 1):
        fits = [fit_psi(e["data"]["full"][k], full=True) for e in per_ep]
        lag_r2[k] = float(np.median([f["r2"] for f in fits if f])) if any(fits) else float("nan")
    lag = max(lag_r2, key=lambda k: lag_r2[k])
    rows = []
    for e in per_ep:
        f = fit_psi(e["data"]["full"][lag], full=True)
        b = e["data"]["beta"]
        fl = fit_psi(e["data"]["lat"][lag])
        rows.append({"index": e["index"], "lab": e["lab"], "psi": f, "psi_literal": fl, "beta": b, "foe": e["data"]["foe"],
                     "phi_deg": None if (f is None or b is None) else float(wrap90(b["deg"] + f["psi_deg"])),
                     "phi_literal_deg": None if (fl is None or b is None) else float(wrap90(b["deg"] + fl["psi_deg"]))})
    psis = [r["psi"]["psi_deg"] for r in rows if r["psi"]]
    psi_pool = circ_mean(psis)
    rotated = [r["index"] for r in rows if r["psi"] and abs(wrap180(r["psi"]["psi_deg"] - psi_pool)) > 90]
    mirrored = [r["index"] for r in rows if r["psi"] and r["psi"]["det"] < 0]
    both = [r for r in rows if r["phi_deg"] is not None]

    def summarize(rs: list[dict], per_lab: bool = False) -> dict | None:
        rows_both = [r for r in rs if r["phi_deg"] is not None]
        ps = [r for r in rs if r["psi"]]
        bs = [r for r in rs if r["beta"]]
        if not rows_both:
            return {"episodes_psi": len(ps), "episodes_beta": len(bs), "episodes_both": 0}
        phi = axial_mean([r["phi_deg"] for r in rows_both])
        theta = float(wrap90(phi - 90.0))
        phi_ci = boot_interval(lambda g: axial_mean([r["phi_deg"] for r in g]), rows_both, phi, axial=True)
        theta_ci = [float(theta + (x - phi)) for x in phi_ci]
        out = {"episodes_psi": len(ps), "episodes_beta": len(bs), "episodes_both": len(rows_both),
               "psi_deg": circ_mean([r["psi"]["psi_deg"] for r in ps]),
               "psi_ci95": boot_interval(lambda g: circ_mean([r["psi"]["psi_deg"] for r in g]), ps,
                                         circ_mean([r["psi"]["psi_deg"] for r in ps]), axial=False),
               "beta_deg": axial_mean([r["beta"]["deg"] for r in bs]),
               "beta_ci95": boot_interval(lambda g: axial_mean([r["beta"]["deg"] for r in g]), bs,
                                          axial_mean([r["beta"]["deg"] for r in bs]), axial=True),
               "phi_deg": phi, "phi_ci95": phi_ci, "theta_deg": theta, "theta_ci95": theta_ci}
        out.update(verdict(theta, *theta_ci, configured=theta_cfg, n=len(rows_both) if per_lab else None))
        pr = [r for r in rs if r["psi_literal"]]
        rows_lit = [r for r in rs if r["phi_literal_deg"] is not None]
        if pr and rows_lit:
            phr = axial_mean([r["phi_literal_deg"] for r in rows_lit])
            thr = float(wrap90(phr - 90.0))
            out["literal_2x2_check"] = {
                "episodes": len(rows_lit), "psi_deg": circ_mean([r["psi_literal"]["psi_deg"] for r in pr]),
                "median_r2": float(np.median([r["psi_literal"]["r2"] for r in pr])),
                "theta_deg": thr,
                "theta_ci95": [float(thr + (x - phr)) for x in boot_interval(lambda g: axial_mean([r["phi_literal_deg"] for r in g]),
                                                                               rows_lit, phr, axial=True)]}
        return out

    labs = sorted({r["lab"] for r in rows})
    foes = [r["foe"] for r in rows if r["foe"]]
    foe = None
    if foes:
        x0, y0 = float(np.median([f["x0_px"] for f in foes])), float(np.median([f["y0_px"] for f in foes]))
        foe = {"x0_px": x0, "y0_px": y0, "episodes": len(foes), "image_centre_px": [W / 2, H / 2],
               "assumed_fx_px": ASSUMED_FX, "assumption": "ZED Mini nominal 102 deg horizontal FOV at 320 px, principal point at the image centre",
               "reliability": "unreliable: the fit assumes one depth for the whole background (a table seen at an angle is not); "
                              "the calibrated tilt is in droid_raw_extrinsics.json",
               "tool_axis_angle_from_optical_axis_deg": float(np.rad2deg(np.arctan(np.hypot(x0 - W / 2, y0 - H / 2) / ASSUMED_FX))),
               "tool_axis_direction_in_image_deg": float(np.rad2deg(np.arctan2(y0 - H / 2, x0 - W / 2)))}
    out = {"definition": " ".join(__doc__.split("\n\n")[1].split()),
           "configured": {"closing_axis_in_link8": ey.round(6).tolist(), "phi_deg": phi_cfg, "theta_deg": theta_cfg},
           "synthetic_check": syn, "lag_frames": lag, "lag_median_r2": lag_r2,
           "thresholds": {"BG_ROWS": BG_ROWS, "LAT_MIN_m": LAT_MIN, "ROT_MAX_deg": float(np.rad2deg(ROT_MAX)), "STILL_V_m": STILL_V,
                          "MOVE_V_m": MOVE_V, "MOVE_ROT_deg": float(np.rad2deg(MOVE_ROT)),
                          "GRIP_MIN": GRIP_MIN, "FLOW_MIN_px": FLOW_MIN, "MIN_FRAMES": MIN_FRAMES},
           "pooled": summarize(rows), "by_lab": {lab: summarize([r for r in rows if r["lab"] == lab], per_lab=True) for lab in labs},
           "rotated_180_candidates": rotated, "mirrored_candidates": mirrored, "focus_of_expansion": foe,
           "episodes": rows, "runtime_s": round(time.time() - t0, 1)}
    p = DATA_ROOT / "eval/geometry/wrist_flow.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    fig_dir = pathlib.Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_angles(out, fig_dir / "wrist_flow.png")
    print(json.dumps({k: out[k] for k in ("configured", "synthetic_check", "lag_frames", "lag_median_r2", "pooled",
                                          "rotated_180_candidates", "mirrored_candidates", "focus_of_expansion")}, indent=1))


def fig_angles(out: dict, path: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = out["episodes"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, key, title, axial in ((axes[0], "psi", "camera roll psi per episode (deg)", False),
                                  (axes[1], "beta", "closing axis in the image beta (deg, mod 180)", True),
                                  (axes[2], "phi", "closing axis in flange axes phi (deg, mod 180)", True)):
        if key == "phi":
            vals = [r["phi_deg"] for r in rows if r["phi_deg"] is not None]
        else:
            vals = [r[key]["psi_deg" if key == "psi" else "deg"] for r in rows if r[key]]
        rng = (-90, 90) if axial else (-180, 180)
        ax.hist(vals, bins=36, range=rng, color="#2a6fdb")
        if key == "phi":
            ax.axvline(out["configured"]["phi_deg"], color="#e0662f", lw=2, label="configured (alignment.yaml)")
            ax.legend(frameon=False, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("episodes")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
