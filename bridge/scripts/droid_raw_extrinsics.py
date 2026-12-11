#!/usr/bin/env python3
"""The wrist camera's pose in the flange frame, from DROID's camera calibration in the raw episodes.

    python -m bridge.scripts.droid_raw_extrinsics [--per_lab 2] [--no_flagged]

For the first `per_lab` droid_100 episodes of each lab (by index), plus every episode that bridge/scripts/wrist_flow.py
flagged as rotated by 180 deg or mirrored (to test those flags against DROID's calibration), only the small files of
the raw episode are fetched from the public DROID bucket (gs://gresearch/robotics/droid_raw/1.0.1, over HTTPS; needs
network access): the metadata JSON (about 2 KB) and trajectory.h5 (about 1 MB, low-dimensional data only; no
videos; read with h5py). Each episode goes into its own directory under $DATA_ROOT/datasets/droid_raw_meta/ with
the SHA-256 of every file. Reads $DATA_ROOT/eval/geometry/wrist_flow.json (bridge/scripts/wrist_flow.py).
Per episode, from trajectory.h5:
  T_base_link8(t) from observation/robot_state/cartesian_position (DROID's frame is panda_link8, the frame fit of
  bridge/scripts/droid_replay.py), T_base_cam(t) from observation/camera_extrinsics/<wrist serial>_left (the wrist
  serial from the metadata); both [x y z, euler xyz] as DROID stores them (scipy "xyz", the convention of
  bridge.adapters.franka); T_link8_cam(t) = inv(T_base_link8(t)) T_base_cam(t), constant over the episode for a
  rigid mount (its spread is recorded).
Recorded per episode (with its lab): the camera position in the flange frame; its viewing direction (camera z axis)
in flange axes and its tilt from the flange z axis; the roll psi of the image x axis about the flange z axis (atan2
of its flange y and x components, the same angle as wrist_flow.py's psi); and, combined with the closing axis in
the image from wrist_flow.py (beta, pooled), the closing axis phi = beta + psi (mod 180) and the mount angle
theta = phi - 90 deg in [-90, 90) (mod 180), for comparison with wrist_flow.py's estimate and with the rotation of
the tip alignment in bridge/configs/alignment.yaml.
Writes $DATA_ROOT/eval/geometry/droid_raw_extrinsics.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import time
import urllib.parse
import urllib.request

import numpy as np

from bridge.adapters.franka import droid_cartesian_to_T
from bridge.core.transforms import inv_T
from bridge.policies import droid_data

DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
BUCKET = "gresearch"
PREFIX = "robotics/droid_raw/1.0.1/"
OUT = DATA_ROOT / "datasets/droid_raw_meta"
UA = {"User-Agent": "python-urllib"}


def lab_of(ep) -> str:
    return ep.meta["file_path"].split("/r2d2-data-full/")[1].split("/")[0]


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def fetch(ep) -> dict:
    rel = pathlib.PurePosixPath(ep.meta["file_path"].split("/r2d2-data-full/")[1]).parent
    prefix = PREFIX + str(rel) + "/"
    listing = json.loads(get("https://storage.googleapis.com/storage/v1/b/" + BUCKET + "/o?" + urllib.parse.urlencode(
        {"prefix": prefix, "fields": "items(name,size)"})))
    items = {i["name"].split("/")[-1]: int(i["size"]) for i in listing.get("items", []) if "/" not in i["name"][len(prefix):]}
    want = [n for n in items if n.startswith("metadata_") and n.endswith(".json")] + (["trajectory.h5"] if "trajectory.h5" in items else [])
    if len(want) < 2:
        raise FileNotFoundError(f"raw episode not in the bucket (no metadata json and trajectory.h5 under gs://{BUCKET}/{prefix})")
    d = OUT / rel
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for n in want:
        p = d / n
        if not p.exists() or p.stat().st_size != items[n]:
            p.write_bytes(get("https://storage.googleapis.com/" + BUCKET + "/" + urllib.parse.quote(prefix + n, safe="/")))
        files[n] = {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    return {"dir": str(d), "bucket_prefix": f"gs://{BUCKET}/{prefix}", "files": files}


def analyze(d: pathlib.Path, ep) -> dict:
    import h5py

    meta_file = next(d.glob("metadata_*.json"))
    meta = json.loads(meta_file.read_text())
    serial = str(meta["wrist_cam_serial"])
    with h5py.File(d / "trajectory.h5", "r") as f:
        cart = f["observation/robot_state/cartesian_position"][:].astype(float)
        ext = f[f"observation/camera_extrinsics/{serial}_left"][:].astype(float)
        keys = []
        f.visit(keys.append)
    T8 = droid_cartesian_to_T(cart)
    Tc = droid_cartesian_to_T(ext)
    T8c = inv_T(T8) @ Tc
    pos = T8c[:, :3, 3]
    med_pos = np.median(pos, 0)
    xc, zc = T8c[:, :3, 0], T8c[:, :3, 2]
    psi = np.rad2deg(np.arctan2(xc[:, 1], xc[:, 0]))
    psi_med = float(np.rad2deg(np.arctan2(np.median(np.sin(np.deg2rad(psi))), np.median(np.cos(np.deg2rad(psi))))))
    z_med = np.median(zc, 0)
    z_med /= np.linalg.norm(z_med)
    # the same episode as droid_100? its recorded flange path must appear in the raw one
    rl = droid_cartesian_to_T(ep.cartesian_position)[:, :3, 3]
    match = float(np.min([np.abs(T8[k:k + len(rl), :3, 3] - rl).max() for k in range(0, max(1, len(T8) - len(rl) + 1))])) \
        if len(T8) >= len(rl) else float("nan")
    return {"wrist_serial": serial, "raw_steps": int(len(cart)), "droid_100_steps": int(len(rl)),
            "droid_100_path_found_in_raw_max_abs_m": match,
            "camera_pos_in_link8_m": med_pos.tolist(),
            "camera_pos_spread_mm": float(1000 * np.abs(pos - med_pos).max()),
            "psi_deg": psi_med, "psi_spread_deg": float(np.abs((psi - psi_med + 180) % 360 - 180).max()),
            "view_dir_in_link8": z_med.tolist(), "tilt_from_link8_z_deg": float(np.rad2deg(np.arccos(np.clip(z_med[2], -1, 1)))),
            "metadata_keys": sorted(meta.keys()), "h5_has_wrist_extrinsics": True, "n_h5_keys": len(keys)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_lab", type=int, default=2)
    ap.add_argument("--no_flagged", action="store_true", help="skip the episodes that wrist_flow.py flagged")
    args = ap.parse_args()
    t0 = time.time()
    eps = droid_data.all_episodes()
    flow = json.loads((DATA_ROOT / "eval/geometry/wrist_flow.json").read_text())
    beta = flow["pooled"]["beta_deg"]
    flagged = set() if args.no_flagged else set(flow["rotated_180_candidates"]) | set(flow["mirrored_candidates"])
    chosen, count = [], {}
    for ep in eps:
        lab = lab_of(ep)
        if count.get(lab, 0) < args.per_lab or int(ep.index) in flagged:
            chosen.append(ep)
            count[lab] = count.get(lab, 0) + 1
    rows = []
    for ep in chosen:
        r = {"index": int(ep.index), "lab": lab_of(ep), "flagged_by_flow": int(ep.index) in flagged}
        try:
            r["fetch"] = fetch(ep)
            r.update(analyze(pathlib.Path(r["fetch"]["dir"]), ep))
            phi = (beta + r["psi_deg"] + 90.0) % 180.0 - 90.0
            r["phi_deg"] = float(phi)
            r["theta_deg"] = float((phi - 90.0 + 90.0) % 180.0 - 90.0)
        except Exception as e:  # noqa: BLE001 - recorded per episode
            r["error"] = f"{type(e).__name__}: {e}"
        rows.append(r)
        print(r["index"], r["lab"], {k: r.get(k) for k in ("psi_deg", "tilt_from_link8_z_deg", "theta_deg", "camera_pos_spread_mm",
                                                           "droid_100_path_found_in_raw_max_abs_m", "error")}, flush=True)
    ok = [r for r in rows if "error" not in r]
    psis = np.deg2rad([r["psi_deg"] for r in ok])
    out = {"definition": " ".join(__doc__.split("\n\n")[1].split()), "beta_from_wrist_flow_deg": beta,
           "episodes_requested": len(rows), "episodes_ok": len(ok),
           "psi_circular_mean_deg": float(np.rad2deg(np.arctan2(np.sin(psis).mean(), np.cos(psis).mean()))) if ok else None,
           "psi_range_deg": [float(min(r["psi_deg"] for r in ok)), float(max(r["psi_deg"] for r in ok))] if ok else None,
           "theta_values_deg": sorted(round(r["theta_deg"], 1) for r in ok),
           "rows": rows, "runtime_s": round(time.time() - t0, 1)}
    p = DATA_ROOT / "eval/geometry/droid_raw_extrinsics.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("episodes_ok", "psi_circular_mean_deg", "psi_range_deg", "theta_values_deg")}))


if __name__ == "__main__":
    main()
