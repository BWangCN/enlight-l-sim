#!/usr/bin/env python3
"""Generate the Enlight L URDFs in bridge/assets/ from flexiv_description.

Recipe: the xacro uses ``$(find flexiv_description)``, which needs ROS. So we
  1. copy ``urdf/`` and ``config/`` of the pinned clone into a build directory under DATA_ROOT,
  2. replace the token ``$(find flexiv_description)`` with the copy's absolute path,
  3. call xacro with robot_type=Enlight-L, a robot_sn of our choice and load_gripper true/false,
  4. replace ``package://flexiv_description`` with the absolute path of the pinned clone (meshes are
     third-party material and stay under DATA_ROOT, they are not committed).

Outputs: bridge/assets/enlight_l.urdf, bridge/assets/enlight_l_grav.urdf, bridge/assets/urdf_provenance.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess

import xacro

PINNED_COMMIT = "4345ffdffafdd09444564be620d6a577abf906f8"
TOKEN = "$(find flexiv_description)"


def main() -> None:
    data_root = pathlib.Path(os.environ["DATA_ROOT"])
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(data_root / "third_party/flexiv_description"))
    ap.add_argument("--build", default=str(data_root / f"build/flexiv_description_{PINNED_COMMIT[:7]}"))
    ap.add_argument("--out", default=str(repo_root / "bridge/assets"))
    ap.add_argument("--robot_sn", default="Enlight-L-SIM")
    a = ap.parse_args()

    src, build, out = pathlib.Path(a.src), pathlib.Path(a.build), pathlib.Path(a.out)
    commit = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    if commit != PINNED_COMMIT:
        raise SystemExit(f"flexiv_description is at {commit}, expected {PINNED_COMMIT}")

    # 1. copy urdf/ and config/
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    for sub in ("urdf", "config"):
        shutil.copytree(src / sub, build / sub)
    # 2. replace the ROS token with the copy's absolute path
    n_replaced = 0
    for f in list((build / "urdf").rglob("*.xacro")) + list((build / "config").rglob("*.yaml")):
        txt = f.read_text()
        if TOKEN in txt:
            n_replaced += txt.count(TOKEN)
            f.write_text(txt.replace(TOKEN, str(build)))

    out.mkdir(parents=True, exist_ok=True)
    provenance = {
        "source_repo": "https://github.com/flexivrobotics/flexiv_description",
        "commit": commit,
        "robot_type": "Enlight-L",
        "robot_sn": a.robot_sn,
        "xacro_version": __import__("importlib.metadata").metadata.version("xacro"),
        "find_token_replacements": n_replaced,
        "package_uri_replaced_with": str(src),
        "outputs": {},
    }
    for load_gripper, name in ((False, "enlight_l.urdf"), (True, "enlight_l_grav.urdf")):
        mappings = {"robot_type": "Enlight-L", "robot_sn": a.robot_sn, "load_gripper": str(load_gripper).lower()}
        if load_gripper:
            mappings["gripper_type"] = "Grav"
        doc = xacro.process_file(str(build / "urdf/flexiv.urdf.xacro"), mappings=mappings)
        urdf = doc.toprettyxml(indent="  ")
        # 4. replace package://flexiv_description (meshes stay in the pinned clone under DATA_ROOT)
        urdf = urdf.replace("package://flexiv_description", str(src))
        (out / name).write_text(urdf)
        provenance["outputs"][name] = {
            "mappings": mappings,
            "sha256": hashlib.sha256(urdf.encode()).hexdigest(),
        }
        print("wrote", out / name)
    (out / "urdf_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
