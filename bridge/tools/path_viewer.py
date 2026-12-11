#!/usr/bin/env python3
"""Path viewer: one observation (images + state + prompt) and a model -> the predicted chunk, converted by the
adapter into a tip path, drawn in 3-D in the Enlight base frame, with the recorded tip path after t as ground truth.

    python -m bridge.tools.path_viewer --model lap_3b --frames 21:45 [--port 8002 | --cached] \
        [--calib calib.yaml] [--out_dir DIR]

Adapters (alignment from bridge/configs/alignment.yaml, so the base offset and the tip alignment apply):
  * lap_3b (delta_eef): DeltaEefAdapter.chunk_to_canonical relative to the current tip pose, all 16 elements;
    the reference client executes the first 8 (solid), the rest is drawn dashed;
  * pi05_droid (virtual_franka): q_v starts at the observed joint position; the 15 actions, post-processed as the
    reference client does (gripper binarised at 0.5, clip to [-1, 1]), go through VirtualFranka.apply; FK(q_v)
    gives the tip path. The client executes the first 8.
Element k of a path is compared with the recorded tip at t+k+1 (both adapters advance one control step per
element). The recorded path is DROID's observed flange pose mapped through the same alignment.

Projection into the exterior image needs the camera calibration: a YAML/JSON with K (3x3, pixels, for an image of
size image_wh) and T_base_cam (4x4, camera pose in the DROID robot base frame, OpenCV axes). droid_100 RLDS ships
no calibration, so the demo draws the image without projection and says so.

Input sources: a live policy server (--port) or the cached open-loop responses (--cached:
$DATA_ROOT/eval/openloop/<model>/none, frames at stride 15 of the 46 language episodes).
Writes path_<model>_ep<episode>_t<t>.png and path_viewer_<model>.json to --out_dir (default $DATA_ROOT/eval/tip_space).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np

from bridge.adapters.alignment import Alignment
from bridge.adapters.delta_eef import DeltaEefAdapter
from bridge.adapters.franka import droid_cartesian_to_T, droid_client_postprocess_joint_action
from bridge.adapters.virtual_franka import VirtualFranka
from bridge.core.transforms import inv_T, pose7_to_matrix

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
EXECUTED = 8  # both reference clients execute 8 steps per chunk
C_MODEL, C_MODEL_LIGHT, C_GT, C_INK = "#257de0", "#84b9f3", "#7a7a7a", "#191919"


# ----------------------------------------------------------------------------- paths
def tip_path(model: str, response: dict, obs, al: Alignment) -> dict:
    """Predicted tip path (canonical, Enlight base frame) and Grav widths for one response."""
    tcp0 = al.droid_cart_to_pose7(np.asarray(obs.cartesian_position, dtype=float))
    width0 = float(al.gripper_to_width(obs.gripper_position))
    raw = np.asarray(response["actions"], dtype=float)
    if model == "lap_3b":
        pose7, width = DeltaEefAdapter(al).chunk_to_canonical(response, tcp0, width0, chunk_steps=len(raw))
    elif model == "pi05_droid":
        vf = VirtualFranka(al, obs.joint_position)
        acts = droid_client_postprocess_joint_action(raw)
        out = [vf.apply(a[:7], a[7]) for a in acts]
        pose7, width = np.stack([o[0] for o in out]), np.array([o[1] for o in out])
    else:
        raise ValueError(model)
    return {"start": pose7_to_matrix(tcp0)[:3, 3], "positions": pose7_to_matrix(pose7)[:, :3, 3], "widths": width,
            "n_executed": EXECUTED, "raw": raw}


def recorded_future(ep, t: int, n: int, al: Alignment) -> np.ndarray:
    """Recorded tip positions at t+1 .. t+n (canonical; held at the episode end)."""
    idx = np.minimum(np.arange(t + 1, t + n + 1), ep.length - 1)
    return al.link8_to_canonical(droid_cartesian_to_T(ep.cartesian_position[idx]))[:, :3, 3]


def load_calibration(path: str | None) -> dict | None:
    if path is None:
        return None
    import yaml

    c = yaml.safe_load(pathlib.Path(path).read_text())
    return {"K": np.asarray(c["K"], dtype=float), "T_base_cam": np.asarray(c["T_base_cam"], dtype=float),
            "image_wh": tuple(c["image_wh"])}


def project(points_E: np.ndarray, al: Alignment, calib: dict, image_wh: tuple[int, int]) -> np.ndarray:
    """Canonical points (Enlight base frame) -> pixel coordinates in an image of size image_wh; NaN behind the camera."""
    p = np.c_[np.asarray(points_E, dtype=float), np.ones(len(points_E))]
    p_cam = (inv_T(calib["T_base_cam"]) @ al.T_F_E @ p.T).T[:, :3]
    uvw = (calib["K"] @ p_cam.T).T
    uv = uvw[:, :2] / uvw[:, 2:3]
    uv *= np.array(image_wh, dtype=float) / np.array(calib["image_wh"], dtype=float)
    uv[p_cam[:, 2] <= 1e-6] = np.nan
    return uv


# ----------------------------------------------------------------------------- figure
def draw(path: pathlib.Path, obs, pred: dict, gt: np.ndarray, title: str, al: Alignment, calib: dict | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P, n_ex = pred["positions"], pred["n_executed"]
    S = pred["start"]
    fig = plt.figure(figsize=(14, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.2, 0.9], hspace=0.6, wspace=0.3)

    # exterior image (+ projection)
    ax = fig.add_subplot(gs[:, 0])
    img = np.asarray(obs.exterior_rgb)
    ax.imshow(img)
    ax.set_axis_off()
    if calib is not None:
        wh = (img.shape[1], img.shape[0])
        for pts, col, lab in ((np.r_[S[None], gt], C_GT, "recorded"), (np.r_[S[None], P[:n_ex]], C_MODEL, "predicted")):
            uv = project(pts, al, calib, wh)
            ax.plot(uv[:, 0], uv[:, 1], "-o", color=col, markersize=3, linewidth=2, label=lab)
        ax.legend(frameon=False, fontsize=7, loc="lower right", labelcolor="white")
        ax.set_title(f'"{obs.prompt}"', fontsize=8)
    else:
        ax.set_title(f'"{obs.prompt}"\n(no camera calibration in droid_100: path not projected)', fontsize=8)

    # 3-D view
    ax3 = fig.add_subplot(gs[:, 1], projection="3d")
    ax3.plot(*np.r_[S[None], gt].T, "-o", color=C_GT, markersize=3, linewidth=2, label="recorded tip")
    ax3.plot(*np.r_[S[None], P[:n_ex]].T, "-o", color=C_MODEL, markersize=3, linewidth=2, label=f"predicted, executed ({n_ex})")
    if len(P) > n_ex:
        ax3.plot(*P[n_ex - 1:].T, "--o", color=C_MODEL_LIGHT, markersize=2, linewidth=1.2, label="predicted, rest of chunk")
    ax3.scatter(*S, color=C_INK, s=30, label="current tip")
    pts = np.r_[S[None], gt, P]
    c, r = pts.mean(0), max(np.ptp(pts, axis=0).max() / 2, 0.02) * 1.15
    ax3.set_xlim(c[0] - r, c[0] + r)
    ax3.set_ylim(c[1] - r, c[1] + r)
    ax3.set_zlim(c[2] - r, c[2] + r)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_xlabel("x (m)", fontsize=8)
    ax3.set_ylabel("y (m)", fontsize=8)
    ax3.set_zlabel("z (m)", fontsize=8)
    ax3.tick_params(labelsize=7)
    ax3.set_title("tip path, Enlight base frame", fontsize=9)
    ax3.legend(frameon=False, fontsize=7, loc="upper left")

    # top and side views
    for row, (i, j, name) in enumerate(((0, 1, "top view (x, y)"), (0, 2, "side view (x, z)"))):
        a2 = fig.add_subplot(gs[row, 2])
        a2.plot(*np.r_[S[None], gt][:, [i, j]].T, "-o", color=C_GT, markersize=3, linewidth=2)
        a2.plot(*np.r_[S[None], P[:n_ex]][:, [i, j]].T, "-o", color=C_MODEL, markersize=3, linewidth=2)
        if len(P) > n_ex:
            a2.plot(*P[n_ex - 1:][:, [i, j]].T, "--o", color=C_MODEL_LIGHT, markersize=2, linewidth=1.2)
        a2.scatter(*S[[i, j]], color=C_INK, s=25, zorder=3)
        a2.set_aspect("equal", adjustable="datalim")
        a2.set_title(name, fontsize=8)
        a2.set_xlabel(f"{'xyz'[i]} (m)", fontsize=7)
        a2.set_ylabel(f"{'xyz'[j]} (m)", fontsize=7)
        a2.tick_params(labelsize=7)
        a2.spines[["top", "right"]].set_visible(False)
        a2.grid(color="#e6e6e6", linewidth=0.8)
    fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- driver
def cached_response(model: str, episode: int, t: int) -> dict:
    d = np.load(DATA_ROOT / "eval/openloop" / model / "none/responses.npz")
    m = np.nonzero((d["episode"] == episode) & (d["t"] == t))[0]
    if len(m) == 0:
        raise KeyError(f"{model}: episode {episode} t={t} not in the open-loop cache (stride-15 windows of the language episodes)")
    return {"actions": d["actions"][m[0]]}


def view_frame(model: str, ep, t: int, al: Alignment, out_dir: pathlib.Path, client=None, calib=None) -> dict:
    from bridge.policies import lap_3b, pi05_droid

    obs = ep.obs(t, decoder="tf")
    if client is not None:
        wrapper = lap_3b if model == "lap_3b" else pi05_droid
        response = client.infer(wrapper.build_request(obs))
        source = "live server"
    else:
        response = cached_response(model, ep.index, t)
        source = "open-loop cache"
    pred = tip_path(model, response, obs, al)
    gt = recorded_future(ep, t, len(pred["positions"]), al)
    err = np.linalg.norm(pred["positions"] - gt, axis=1)
    zero = np.linalg.norm(gt - pred["start"], axis=1)
    k = pred["n_executed"] - 1
    title = (f"{model} ({source}), DROID episode {ep.index}, t = {t}; base offset {np.round(al.T_F_E[:3, 3], 3).tolist()} m. "
             f"Step {k + 1}: error {1000 * err[k]:.1f} mm (zero motion {1000 * zero[k]:.1f} mm)")
    png = out_dir / f"path_{model}_ep{ep.index}_t{t}.png"
    draw(png, obs, pred, gt, title, al, calib)
    return {"model": model, "episode": int(ep.index), "t": int(t), "source": source, "png": str(png),
            "prompt": obs.prompt, "start": pred["start"].tolist(), "predicted": pred["positions"].tolist(),
            "predicted_width_m": np.asarray(pred["widths"]).tolist(), "recorded": gt.tolist(),
            "err_mm": (1000 * err).tolist(), "zero_motion_err_mm": (1000 * zero).tolist(),
            "err_mm_at_executed_end": float(1000 * err[k]), "zero_mm_at_executed_end": float(1000 * zero[k]),
            "projected": calib is not None}


def pick_frames(n: int) -> list[tuple[int, int]]:
    """Deterministic demo frames: n language episodes evenly spaced through the list; in each, the open-loop window
    (stride 15) with the largest recorded 8-step tip displacement."""
    from bridge.policies import droid_data, metrics

    eps = droid_data.language_episodes()
    out = []
    for i in np.linspace(0, len(eps) - 1, n).round().astype(int):
        ep = eps[i]
        ts = metrics.windows(ep.length, 15)
        if not ts:
            continue
        disp = [np.linalg.norm(ep.cartesian_position[t + EXECUTED, :3] - ep.cartesian_position[t, :3]) for t in ts]
        out.append((int(ep.index), int(ts[int(np.argmax(disp))])))
    return out


def main() -> None:
    from bridge.policies import droid_data

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("lap_3b", "pi05_droid"), required=True)
    ap.add_argument("--frames", default=None, help="comma-separated episode:t pairs, e.g. 21:45,30:90")
    ap.add_argument("--pick", type=int, default=None, help="instead of --frames: pick_frames(N)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None, help="live policy server; omit with --cached")
    ap.add_argument("--cached", action="store_true", help="use the cached open-loop responses instead of a server")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--alignment", default=None, help="default bridge/configs/alignment.yaml")
    ap.add_argument("--out_dir", default=str(DATA_ROOT / "eval/tip_space"))
    a = ap.parse_args()
    if (a.port is None) == (not a.cached):
        ap.error("give exactly one of --port or --cached")
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    al = Alignment.load(a.alignment)
    client = None
    if a.port is not None:
        from bridge.policies.common import PolicyClient

        client = PolicyClient(a.host, a.port)
    eps = {e.index: e for e in droid_data.all_episodes()}
    results = []
    frames = pick_frames(a.pick) if a.pick else [tuple(int(x) for x in f.split(":")) for f in a.frames.split(",")]
    for e, t in frames:
        r = view_frame(a.model, eps[e], t, al, out_dir, client, load_calibration(a.calib))
        results.append(r)
        print(f"{a.model} ep {e} t {t}: step-8 error {r['err_mm_at_executed_end']:.1f} mm "
              f"(zero motion {r['zero_mm_at_executed_end']:.1f} mm) -> {r['png']}", flush=True)
    summary = {"model": a.model, "alignment": a.alignment or "bridge/configs/alignment.yaml",
               "server": f"{a.host}:{a.port}" if client else None,
               "server_metadata": client.metadata if client else None,
               "latency_s": client.latencies_s if client else None, "frames": results}
    (out_dir / f"path_viewer_{a.model}.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
