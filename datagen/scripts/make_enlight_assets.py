#!/usr/bin/env python3
"""Generate the Enlight L + Grav simulation assets for ManiSkill.

Source: https://github.com/flexivrobotics/flexiv_description at the pinned commit 4345ffd, cloned to
$DG/third_party/flexiv_description. Recipe as in bridge/scripts/make_enlight_urdf.py, with the gripper:

    xacro.process_file("urdf/flexiv.urdf.xacro", mappings={"robot_type": "Enlight-L",
        "robot_sn": <any>, "load_gripper": "true", "gripper_type": "Grav"})

Outputs under $DG_ASSETS/enlight_l_grav/ (third-party material, never committed):
  enlight_l_grav_raw.urdf  the xacro output; only names and mesh paths rewritten (used by
                           datagen/scripts/check_robot.py, part a, to compare the simulated robot with the
                           upstream URDF)
  enlight_l_grav.urdf      the simulation URDF, with the changes listed in SIM_CHANGES below
  enlight_l_grav.srdf      disabled collision pairs, read by SAPIEN (self-collision filter) and by mplib
  enlight_l_grav_plan.urdf the simulation URDF with the arm joint limits set to the bridge's soft limits
  enlight_l_grav_plan.srdf (config/Enlight-L/joint_limits.yaml soft_lower/upper): the motion planner (mplib)
                           plans with these, so it never produces a joint target that the bridge refuses
  meshes/                  copies of meshes/Enlight-L and meshes/Grav
  provenance.json          commit, mappings, changes, hashes, SRDF statistics

Run: source env.sh && $DG_PY datagen/scripts/make_enlight_assets.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess

import yaml
import xml.etree.ElementTree as ET

import numpy as np

PINNED_COMMIT = "4345ffdffafdd09444564be620d6a577abf906f8"
TOKEN = "$(find flexiv_description)"
ROBOT_SN = "DG"  # any serial number; the xacro prefixes every name with "<robot_sn>_", stripped below

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
# Grav linkage joints (grav_macro.xacro): all mimic left_outer_knuckle_joint with these multipliers.
GRAV_LINKAGE = {
    "left_outer_knuckle_joint": 1.0,
    "right_outer_knuckle_joint": 1.0,
    "left_inner_knuckle_joint": 1.0,
    "right_inner_knuckle_joint": 1.0,
    "left_inner_finger_joint": -1.0,
    "right_inner_finger_joint": -1.0,
}

# Masses given to the Grav linkage links in the simulation URDF (kg). Upstream: 1e-4 kg for the bars
# and finger mounts, 0 kg for the finger tips (placeholders; the Grav base is 1.186 kg). PhysX needs positive
# masses and is unstable with 1e-4 kg links in a contact chain. Not measured: chosen for the solver. The
# parallelograms are closed by point constraints (datagen/agents/enlight.py); with 10-20 g links the closure
# opened by 2.8 mm under the 20 N grip at 15 solver iterations, with these (x5) by 0.46 mm, and by 0.17 mm at
# 30 iterations. Total linkage 0.55 kg.
LINKAGE_MASS = {
    "left_outer_bar": 0.050,
    "right_outer_bar": 0.050,
    "left_inner_bar": 0.050,
    "right_inner_bar": 0.050,
    "left_finger_mount": 0.075,
    "right_finger_mount": 0.075,
    "left_finger_tip": 0.100,
    "right_finger_tip": 0.100,
}

SIM_CHANGES = [
    "Name prefix '<robot_sn>_' added by the xacro is stripped from every link and joint name.",
    "The 'world' link and the fixed 'base_joint' are removed: base_link is the root; ManiSkill places it.",
    "The virtual 'finger_width_joint' and its 'unused_finger_width_link' are removed, and the <mimic> tags of "
    "the six linkage joints are removed. The width-to-linkage mapping is done by the agent's gripper "
    "controller (datagen/agents/enlight.py) with the exact pad-gap relation of the linkage geometry.",
    "Masses of the eight linkage links set from 1e-4 kg (bars, mounts) and 0 kg (finger tips) to "
    f"{LINKAGE_MASS} kg, inertia of a solid box with the bounds of the visual mesh (PhysX stability).",
    "Mesh paths 'package://flexiv_description/meshes/...' rewritten to 'meshes/...' next to the URDF.",
    "Convex hulls '<collision mesh>.convex.stl' written next to every collision mesh (mplib 0.1.1 loads them).",
]


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_xacro(src: pathlib.Path, build: pathlib.Path) -> str:
    import xacro

    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    for sub in ("urdf", "config"):
        shutil.copytree(src / sub, build / sub)
    for f in list((build / "urdf").rglob("*.xacro")) + list((build / "config").rglob("*.yaml")):
        txt = f.read_text()
        if TOKEN in txt:
            f.write_text(txt.replace(TOKEN, str(build)))
    mappings = {"robot_type": "Enlight-L", "robot_sn": ROBOT_SN, "load_gripper": "true", "gripper_type": "Grav"}
    doc = xacro.process_file(str(build / "urdf/flexiv.urdf.xacro"), mappings=mappings)
    return doc.toprettyxml(indent="  ")


def strip_prefix(root: ET.Element, prefix: str) -> None:
    for el in root.iter():
        for attr in ("name", "link", "joint"):
            v = el.get(attr)
            if v and v.startswith(prefix) and el.tag in ("link", "joint", "parent", "child", "mimic"):
                el.set(attr, v[len(prefix):])


def box_inertia(m: float, ext: np.ndarray) -> tuple[float, float, float]:
    x, y, z = ext
    return m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12


def mesh_extent(path: pathlib.Path, rpy_z: float) -> np.ndarray:
    import trimesh

    m = trimesh.load(path, force="mesh")
    m.apply_scale(0.001)
    m.apply_transform(trimesh.transformations.rotation_matrix(rpy_z, [0, 0, 1]))
    return m.bounds[1] - m.bounds[0]


def make_sim_urdf(raw: ET.Element, out_dir: pathlib.Path) -> ET.Element:
    root = ET.fromstring(ET.tostring(raw))
    # remove world link + base_joint
    for j in list(root.findall("joint")):
        if j.get("name") == "base_joint" or j.find("parent").get("link") == "world":
            root.remove(j)
    for l in list(root.findall("link")):
        if l.get("name") == "world":
            root.remove(l)
    # remove the virtual width joint and its link, and every mimic tag
    for j in list(root.findall("joint")):
        if j.get("name") == "finger_width_joint":
            root.remove(j)
    for l in list(root.findall("link")):
        if l.get("name") == "unused_finger_width_link":
            root.remove(l)
    for j in root.findall("joint"):
        mim = j.find("mimic")
        if mim is not None:
            j.remove(mim)
    # linkage masses / inertias
    for l in root.findall("link"):
        name = l.get("name")
        if name not in LINKAGE_MASS:
            continue
        vis = l.find("visual")
        fn = vis.find("geometry/mesh").get("filename")
        ext = mesh_extent(out_dir / fn, np.pi / 2)
        ixx, iyy, izz = box_inertia(LINKAGE_MASS[name], ext)
        inert = l.find("inertial")
        inert.find("mass").set("value", f"{LINKAGE_MASS[name]}")
        i = inert.find("inertia")
        for k, v in (("ixx", ixx), ("iyy", iyy), ("izz", izz), ("ixy", 0.0), ("ixz", 0.0), ("iyz", 0.0)):
            i.set(k, f"{v:.6e}")
    return root


def collision_links(root: ET.Element) -> list[str]:
    return [l.get("name") for l in root.findall("link") if l.find("collision") is not None]


def parent_map(root: ET.Element) -> dict[str, str]:
    return {j.find("child").get("link"): j.find("parent").get("link") for j in root.findall("joint")}


def chain_adjacent_pairs(root: ET.Element, col: list[str]) -> set[frozenset]:
    """Pairs of collision links whose kinematic path contains no other collision link (the nearest
    collision-bearing ancestor of each collision link)."""
    par = parent_map(root)
    pairs = set()
    for l in col:
        p = par.get(l)
        while p is not None and p not in col:
            p = par.get(p)
        if p is not None:
            pairs.add(frozenset((l, p)))
    return pairs


def sample_self_collisions(urdf: pathlib.Path, root: ET.Element, n: int, seed: int) -> dict:
    """Self-collision statistics with mplib (FCL on the collision meshes), no SRDF."""
    import mplib

    joints = [j.get("name") for j in root.findall("joint") if j.get("type") in ("revolute", "prismatic", "continuous")]
    links = [l.get("name") for l in root.findall("link")]
    lim = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))) for j in root.findall("joint") if j.find("limit") is not None}
    # An empty SRDF: with srdf="" mplib 0.1.1 tries to generate pairs itself and fails (AttributeError
    # link_name_2_idx in Planner.generate_collision_pair).
    empty = urdf.parent / "_empty.srdf"
    empty.write_text('<?xml version="1.0" ?>\n<robot name="enlight_l_grav"></robot>\n')
    planner = mplib.Planner(urdf=str(urdf), srdf=str(empty), user_link_names=links, user_joint_names=joints, move_group="grav_tcp")
    empty.unlink()
    rng = np.random.default_rng(seed)
    soft = {"joint1": 6.2832, "joint2": 2.0944, "joint3": 6.2832, "joint4": 2.0944, "joint5": 6.2832, "joint6": 2.0944, "joint7": 6.2832}
    counts: dict[frozenset, int] = {}
    for _ in range(n):
        width = rng.uniform(0.0, 0.1)
        th = grav_theta_from_gap(width)
        q = []
        for jn in joints:
            if jn in soft:
                q.append(rng.uniform(-soft[jn], soft[jn]))
            else:
                q.append(np.clip(GRAV_LINKAGE[jn] * th, *lim[jn]))
        for c in planner.check_for_self_collision(qpos=np.array(q)):
            key = frozenset((c.link_name1, c.link_name2))
            counts[key] = counts.get(key, 0) + 1
    return {"n": n, "counts": counts, "joint_order": joints}


# Exact pad-gap relation of the Grav linkage (see datagen/agents/grav.py, which is the single source used
# at run time; duplicated here only to sample gripper widths for the SRDF statistics).
def grav_theta_from_gap(gap: float) -> float:
    from datagen.agents.grav import theta_from_gap

    return float(theta_from_gap(gap))


def write_srdf(path: pathlib.Path, pairs: list[tuple[str, str, str]]) -> None:
    lines = ['<?xml version="1.0" ?>', '<robot name="enlight_l_grav">']
    for a, b, reason in pairs:
        lines.append(f'  <disable_collisions link1="{a}" link2="{b}" reason="{reason}" />')
    lines.append("</robot>")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    dg = pathlib.Path(os.environ["DG"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(dg / "third_party/flexiv_description"))
    ap.add_argument("--out", default=str(pathlib.Path(os.environ["DG_ASSETS"]) / "enlight_l_grav"))
    ap.add_argument("--n_samples", type=int, default=4000)
    ap.add_argument("--always_frac", type=float, default=0.95)
    a = ap.parse_args()
    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    commit = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    if commit != PINNED_COMMIT:
        raise SystemExit(f"flexiv_description is at {commit}, expected {PINNED_COMMIT}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for sub in ("Enlight-L", "Grav"):
        shutil.copytree(src / "meshes" / sub, out / "meshes" / sub)

    urdf_txt = run_xacro(src, out.parent / f"build_flexiv_description_{PINNED_COMMIT[:7]}")
    urdf_txt = urdf_txt.replace("package://flexiv_description/", "")
    raw = ET.fromstring(urdf_txt)
    strip_prefix(raw, ROBOT_SN + "_")
    raw_path = out / "enlight_l_grav_raw.urdf"
    ET.ElementTree(raw).write(raw_path, encoding="unicode", xml_declaration=False)

    # mplib 0.1.1 builds its collision model with convex=True and loads '<mesh>.convex.stl' next to every
    # collision mesh; write the convex hulls (SAPIEN also collides with the convex hull of each mesh).
    import trimesh

    for c in raw.iter("collision"):
        fn = out / c.find("geometry/mesh").get("filename")
        hull = trimesh.load(fn, force="mesh").convex_hull
        hull.export(str(fn) + ".convex.stl")

    sim = make_sim_urdf(raw, out)
    sim.set("name", "enlight_l_grav")
    sim_path = out / "enlight_l_grav.urdf"
    ET.indent(sim)
    ET.ElementTree(sim).write(sim_path, encoding="unicode", xml_declaration=False)

    # SRDF: adjacent collision links along the chain, gripper-internal pairs, and pairs in collision in
    # at least always_frac of random configurations (mesh overlap at the joints).
    col = collision_links(sim)
    adjacent = chain_adjacent_pairs(sim, col)
    gripper_links = ["grav_base_link", "left_finger_tip", "right_finger_tip"]
    stats = sample_self_collisions(sim_path, sim, a.n_samples, seed=0)
    disabled: dict[frozenset, str] = {}
    for p in adjacent:
        disabled[p] = "Adjacent"
    for i, l1 in enumerate(gripper_links):
        for l2 in gripper_links[i + 1:]:
            disabled.setdefault(frozenset((l1, l2)), "Gripper")
    for p, c in stats["counts"].items():
        if c / stats["n"] >= a.always_frac:
            disabled.setdefault(p, "Always")
    pairs = sorted((tuple(sorted(p)) + (r,) for p, r in disabled.items()))
    write_srdf(out / "enlight_l_grav.srdf", pairs)
    par = parent_map(sim)
    sapien_groups = sum(1 for l1, l2, _ in pairs if par.get(l1) != l2 and par.get(l2) != l1)

    prov = {
        "source_repo": "https://github.com/flexivrobotics/flexiv_description",
        "commit": commit,
        "xacro_mappings": {"robot_type": "Enlight-L", "robot_sn": ROBOT_SN, "load_gripper": "true", "gripper_type": "Grav"},
        "xacro_version": __import__("importlib.metadata").metadata.version("xacro"),
        "sim_changes": SIM_CHANGES,
        "srdf": {
            "n_samples": stats["n"],
            "always_frac": a.always_frac,
            "pairs": [list(p) for p in pairs],
            "sapien_collision_groups_used": sapien_groups,
            "sampled_collision_fraction": {" / ".join(sorted(p)): c / stats["n"] for p, c in sorted(stats["counts"].items(), key=lambda kv: -kv[1])},
        },
        "sha256": {f.name: sha256(f) for f in (raw_path, sim_path, out / "enlight_l_grav.srdf")},
        "generator": "datagen/scripts/make_enlight_assets.py",
    }
    # planning copy: arm joint limits = the bridge's soft limits (bridge/core/twin.py reads the same file)
    lim_yaml = yaml.safe_load((src / "config/Enlight-L/joint_limits.yaml").read_text())
    plan = ET.fromstring(ET.tostring(sim))
    soft_used = {}
    for j in plan.findall("joint"):
        name = j.get("name")
        if name in lim_yaml["joint_limits"] and j.find("limit") is not None:
            lo, hi = float(lim_yaml["joint_limits"][name]["soft_lower"]), float(lim_yaml["joint_limits"][name]["soft_upper"])
            j.find("limit").set("lower", repr(lo))
            j.find("limit").set("upper", repr(hi))
            soft_used[name] = [lo, hi]
    ET.ElementTree(plan).write(out / "enlight_l_grav_plan.urdf", encoding="unicode", xml_declaration=False)
    shutil.copyfile(out / "enlight_l_grav.srdf", out / "enlight_l_grav_plan.srdf")
    prov["planning_urdf"] = {"file": "enlight_l_grav_plan.urdf", "arm_limits_soft": soft_used,
                             "sha256": sha256(out / "enlight_l_grav_plan.urdf")}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({k: v for k, v in prov.items() if k != "srdf"} | {"srdf_pairs": prov["srdf"]["pairs"], "sapien_groups": sapien_groups}, indent=1))
    if sapien_groups >= 32:
        raise SystemExit("too many SRDF pairs for SAPIEN collision groups")


if __name__ == "__main__":
    main()
