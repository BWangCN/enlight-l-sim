#!/usr/bin/env python3
"""A small sample of BridgeData V2, openvla's training domain: the TFDS metadata and the first --shards validation
shards of bridge_dataset 1.0.0 from the official site rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/
bridge_dataset/ (with the default 3 shards: 161 episodes, 376 MB).

Downloads dataset_info.json, features.json and the shards into a new, empty directory (untrusted data: read only with
`python -I`, scripts stay in the repo), records size and sha256 of every file and the shards' episode counts from
dataset_info.json in manifest.json, and stops with an error once the total exceeds --max-gb (default 3).
Plain urllib, generic User-Agent.
Usage: source env.sh && $DATA_ROOT/envs/bridge/bin/python -I bridge/scripts/fetch_bridge_v2_sample.py \
           --out $DATA_ROOT/datasets/bridge_v2_sample [--shards 3]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time
import urllib.request

BASE = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"
UA = {"User-Agent": "python-urllib"}


def fetch(url: str, dst: pathlib.Path) -> dict:
    h = hashlib.sha256()
    n = 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(dst, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            h.update(b)
            n += len(b)
    return {"file": dst.name, "url": url, "bytes": n, "sha256": h.hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--max-gb", type=float, default=3.0)
    args = ap.parse_args()
    out = pathlib.Path(args.out) / "bridge_dataset" / "1.0.0"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = [fetch(BASE + name, out / name) for name in ("dataset_info.json", "features.json")]
    info = json.loads((out / "dataset_info.json").read_text())
    split = next(s for s in info["splits"] if s["name"] == "val")
    lengths = [int(x) for x in split["shardLengths"]]
    total = sum(f["bytes"] for f in files)
    shards = []
    for i in range(args.shards):
        name = f"bridge_dataset-val.tfrecord-{i:05d}-of-{len(lengths):05d}"
        rec = fetch(BASE + name, out / name)
        total += rec["bytes"]
        rec["episodes"] = lengths[i]
        files.append(rec)
        shards.append(name)
        print(json.dumps(rec), flush=True)
        if total > args.max_gb * 1e9:
            raise SystemExit(f"stopped: {total / 1e9:.2f} GB > {args.max_gb} GB")
    manifest = {"source": BASE, "dataset": "bridge_dataset", "version": info.get("version"), "split": "val",
                "val_shards_total": len(lengths), "val_episodes_total": sum(lengths), "shards": shards,
                "episodes": sum(lengths[: args.shards]), "bytes": total, "files": files,
                "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wall_s": round(time.time() - t0, 1)}
    (out.parent.parent / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
