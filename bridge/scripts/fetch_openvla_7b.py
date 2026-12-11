#!/usr/bin/env python3
"""Fetches the openvla/openvla-7b checkpoint at a pinned revision from the Hugging Face hub (licence MIT, as the model
card states; downloads need no access request) into a new, empty directory $DATA_ROOT/checkpoints/openvla_7b/<REVISION>/.

Every file is checked against the hub's own hashes: the LFS sha256 for the weights, the git blob sha1 for the small
files. The three Python files of the repository (configuration_, modeling_, processing_prismatic.py) are fetched
as text only, to be compared with the same files of the GitHub repository openvla/openvla@c8f03f4: they are never
imported. The server loads the model with the GitHub copies registered under transformers' Auto classes, without
trust_remote_code (bridge/policies/servers/loopback_openvla.py).
manifest.json in that directory lists every file with its size, sha256, git blob sha1 and the result of the check.
Usage: source env.sh && $DATA_ROOT/envs/bridge/bin/python -I bridge/scripts/fetch_openvla_7b.py
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

from huggingface_hub import HfApi, hf_hub_download

REPO = "openvla/openvla-7b"
REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])
OUT = DATA_ROOT / "checkpoints" / "openvla_7b" / REVISION


def hashes(path: pathlib.Path) -> tuple[str, str]:
    sha256, n = hashlib.sha256(), path.stat().st_size
    blob = hashlib.sha1(b"blob %d\0" % n)
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            sha256.update(b)
            blob.update(b)
    return sha256.hexdigest(), blob.hexdigest()


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT} is not empty")
    OUT.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    assert info.sha == REVISION, info.sha
    t0 = time.time()
    files, bad = [], []
    for s in sorted(info.siblings, key=lambda s: s.size or 0):
        p = pathlib.Path(hf_hub_download(REPO, s.rfilename, revision=REVISION, local_dir=OUT))
        sha256, blob = hashes(p)
        want = s.lfs.sha256 if s.lfs else s.blob_id
        got = sha256 if s.lfs else blob
        rec = {"file": s.rfilename, "bytes": p.stat().st_size, "sha256": sha256, "git_blob_sha1": blob,
               "checked_against": "lfs.sha256" if s.lfs else "blob_id", "ok": got == want and p.stat().st_size == s.size}
        files.append(rec)
        if not rec["ok"]:
            bad.append(s.rfilename)
        print(json.dumps(rec), flush=True)
    manifest = {"repo": REPO, "revision": REVISION, "access_request": info.gated,  # False: none needed
                "license": (info.card_data or {}).get("license"), "files": files,
                "bytes": sum(f["bytes"] for f in files), "all_ok": not bad,
                "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wall_s": round(time.time() - t0, 1)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=1))
    if bad:
        raise SystemExit(f"hash mismatch: {bad}")


if __name__ == "__main__":
    main()
