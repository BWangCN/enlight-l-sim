#!/usr/bin/env python3
"""Download a public Google Cloud Storage prefix over HTTPS (no gsutil, no credentials).

Every object is verified against the MD5 that GCS reports, and a manifest (object name, size, md5,
generation, last update) is written beside the data so that the exact copy can be identified.

Usage:
    python bridge/scripts/fetch_gcs_public.py gs://gresearch/robotics/droid_100 $DATA_ROOT/datasets/droid_100
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

API = "https://storage.googleapis.com/storage/v1/b/{bucket}/o"
MEDIA = "https://storage.googleapis.com/{bucket}/{name}"


def list_objects(bucket: str, prefix: str) -> list[dict]:
    items, token = [], None
    while True:
        q = {"prefix": prefix, "fields": "items(name,size,md5Hash,generation,updated),nextPageToken"}
        if token:
            q["pageToken"] = token
        url = API.format(bucket=bucket) + "?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=60) as r:
            d = json.load(r)
        items += d.get("items", [])
        token = d.get("nextPageToken")
        if not token:
            return items


def md5_b64(path: pathlib.Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def fetch(bucket: str, obj: dict, dest: pathlib.Path, retries: int = 5) -> str:
    if dest.exists() and dest.stat().st_size == int(obj["size"]) and md5_b64(dest) == obj.get("md5Hash"):
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    url = MEDIA.format(bucket=bucket, name=urllib.parse.quote(obj["name"]))
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            if obj.get("md5Hash") and md5_b64(tmp) != obj["md5Hash"]:
                raise OSError(f"md5 mismatch for {obj['name']}")
            tmp.replace(dest)
            return "downloaded"
        except Exception as e:  # noqa: BLE001 - retry on any network error
            print(f"[retry {attempt + 1}/{retries}] {obj['name']}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed to download {obj['name']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="gs://bucket/prefix")
    ap.add_argument("dst", help="local destination directory")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    u = urllib.parse.urlparse(a.src)
    bucket, prefix = u.netloc, u.path.strip("/")
    dst = pathlib.Path(a.dst)
    objs = [o for o in list_objects(bucket, prefix + "/") if not o["name"].endswith("/")]
    total = sum(int(o["size"]) for o in objs)
    print(f"{len(objs)} objects, {total / 1e9:.3f} GB from {a.src}", flush=True)
    done = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, bucket, o, dst / o["name"][len(prefix) + 1 :]): o for o in objs}
        for fut in cf.as_completed(futs):
            o = futs[fut]
            status = fut.result()
            done += int(o["size"])
            print(f"{status:10s} {o['name']} ({done / total * 100:5.1f}%)", flush=True)
    manifest = {
        "source": a.src,
        "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "num_objects": len(objs),
        "total_bytes": total,
        "objects": objs,
    }
    (dst / "_gcs_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("manifest written", dst / "_gcs_manifest.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
