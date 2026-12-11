"""On synthetic flag sequences, the outcome rules of datagen/gallery/classify.py are exclusive and exhaustive.

- Exhaustive: every synthetic episode gets a class of its task's list, and every class of the list occurs.
- Exclusive: the rules are re-stated here independently, each as its own condition from the class definitions (the
  docstring of classify.py); under "the first rule that matches wins", exactly one rule claims each episode, and it is
  the class returned.
- Each class is also checked on a hand-built episode, and the event step and the one-line description exist for every
  synthetic episode.
Run: source env.sh && $DG_PY -m pytest datagen/tests/test_gallery_classify.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from datagen.gallery import classify as C

BOWL_BOOL = ["success", "success_now", "obj_in_bowl", "obj_rests_in_bowl", "is_grasped", "grasp_valid", "gripper_open",
             "gripper_clear", "is_robot_static", "left_work_area"]
DRAWER_BOOL = ["success", "success_now", "drawer_closed", "is_robot_static"]


def _bools(rng, L):
    m = rng.integers(5)
    if m == 0:
        return np.zeros(L, bool)
    if m == 1:
        return np.ones(L, bool)
    if m == 2:
        return rng.random(L) < rng.uniform(0.05, 0.6)
    x = np.zeros(L, bool)
    a = int(rng.integers(L))
    x[a:a + int(rng.integers(1, L + 1))] = True
    return x


def synth_bowl(rng) -> dict:
    L = int(rng.integers(5, 60))
    e = {"L": L, "seed": 0}
    for k in BOWL_BOOL:
        e[k] = _bools(rng, L)
    if rng.random() < 0.6:
        e["left_work_area"][:] = False
    for k in ("bowl_speed", "obj_speed"):
        e[k] = rng.exponential(0.3, L) * (rng.random(L) < 0.3)
    for k in ("c_obj_bowl", "c_obj_table", "c_obj_tips", "c_obj_gbase", "c_obj_links", "c_bowl_table", "c_bowl_tips",
              "c_bowl_gbase", "c_bowl_links"):
        e[k] = rng.exponential(1.0, L) * (rng.random(L) < 0.3)
    e["obj_p"], e["bowl_p"] = rng.normal(0, 0.2, (L, 3)), rng.normal(0, 0.2, (L, 3))
    e["obj_p0"], e["bowl_p0"] = rng.normal(0, 0.2, 3), rng.normal(0, 0.2, 3)
    e["gap"], e["gap_cmd"] = rng.uniform(0, 0.1, L), rng.uniform(0, 0.1, L)
    e["tcp_obj_dist"], e["obj_bowl_xy"] = rng.uniform(0, 0.5, L), rng.uniform(0, 0.5, L)
    e["qvel_max"], e["tcp_speed"] = rng.uniform(0, 1, L), rng.uniform(0, 1, L)
    e["meta_obj_min_width"], e["meta_obj_rest_z"] = 0.04, 0.02
    return e


def synth_drawer(rng) -> dict:
    L = int(rng.integers(5, 60))
    e = {"L": L, "seed": 0}
    for k in DRAWER_BOOL:
        e[k] = _bools(rng, L)
    for k in ("c_drawer_tips", "c_drawer_gbase", "c_drawer_links", "c_cabinet_tips", "c_cabinet_gbase",
              "c_cabinet_links"):
        e[k] = rng.exponential(1.0, L) * (rng.random(L) < rng.choice([0.0, 0.3]))
    e["opening"], e["tcp_push_dist"] = rng.uniform(0, 0.2, L), rng.uniform(0, 0.3, L)
    e["qvel_max"], e["tcp_speed"] = rng.uniform(0, 1, L), rng.uniform(0, 1, L)
    return e


# ------------------------------------------------------------------ the rules, re-stated from the class definitions
def _run5(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def bowl_rules(e):
    """(class, own condition) in the rule order, each condition read alone."""
    s, now = e["success"], e["success_now"]
    held, inb, rests, clear = e["grasp_valid"], e["obj_in_bowl"], e["obj_rests_in_bowl"], e["gripper_clear"]
    left = np.flatnonzero(e["left_work_area"])
    fast = np.flatnonzero((e["bowl_speed"] > 1.0) | (e["obj_speed"] > 1.0))
    fast_before = len(left) > 0 and len(fast) > 0 and fast[0] <= left[0]
    bowl_first = fast_before and e["bowl_speed"][fast[0]] > 1.0  # the bowl counts first when both pass at once
    return [
        ("S-kept", s.any() and s[-1]),
        ("S-undone", s.any() and not s[-1]),
        ("bowl-thrown", len(left) > 0 and fast_before and bowl_first),
        ("object-thrown", len(left) > 0 and fast_before and not bowl_first),
        ("left-slowly", len(left) > 0 and not fast_before),
        ("no-grasp", not held.any() and not e["is_grasped"].any()),
        ("bad-grasp", not held.any() and e["is_grasped"].any()),
        ("not-delivered", held.any() and not inb.any() and held[-1]),
        ("dropped", held.any() and not inb.any() and not held[-1]),
        ("not-released", inb.any() and not (inb & ~held).any()),
        ("not-resting", (inb & ~held).any() and not (rests & ~held).any()),
        ("not-cleared", (rests & ~held).any() and not (clear & rests & ~held).any()),
        ("not-finished", (clear & rests & ~held).any() and not now.any()),
        ("not-held", now.any() and _run5(now) < 5),
        ("other", True),
    ]


def drawer_rules(e):
    s, now, closed = e["success"], e["success_now"], e["drawer_closed"]
    touched = (e["c_drawer_tips"] + e["c_drawer_gbase"] + e["c_drawer_links"]) > 1e-3
    return [
        ("S-kept", s.any() and s[-1]),
        ("S-undone", s.any() and not s[-1]),
        ("no-contact", not touched.any()),
        ("not-closed", touched.any() and not closed.any()),
        ("not-still", closed.any() and _run5(now) < 5),
        ("other", True),
    ]


def first_match(rules):
    claimed = [name for name, cond in rules if cond]
    return claimed[0], claimed


@pytest.mark.parametrize("task", ["bowl", "drawer"])
def test_exclusive_and_exhaustive(task):
    rng = np.random.default_rng(0)
    classes = C.BOWL_CLASSES if task == "bowl" else C.DRAWER_CLASSES
    seen = {c: 0 for c in classes}
    for _ in range(20000):
        e = synth_bowl(rng) if task == "bowl" else synth_drawer(rng)
        got = C.classify(e, task)
        assert got in classes
        want, claimed = first_match(bowl_rules(e) if task == "bowl" else drawer_rules(e))
        assert got == want, (got, claimed)
        seen[got] += 1
        ev, why = C.event_step(e, got, task)
        assert 0 <= ev <= e["L"] and why
        assert isinstance(C.describe(e, got, task), str)
    missing = [c for c, n in seen.items() if n == 0]
    assert not missing, (missing, seen)


def _bowl_base(L=30):
    e = synth_bowl(np.random.default_rng(1))
    e["L"] = L
    for k, v in list(e.items()):
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) != 3:
            e[k] = np.zeros((L,) + v.shape[1:], v.dtype)
    e["obj_p0"], e["bowl_p0"] = np.zeros(3), np.zeros(3)
    return e


def test_bowl_hand_built():
    e = _bowl_base()
    assert C.classify(e, "bowl") == "no-grasp"
    e["is_grasped"][3:6] = True
    assert C.classify(e, "bowl") == "bad-grasp"
    e["grasp_valid"][5:20] = True
    assert C.classify(e, "bowl") == "dropped"
    assert C.event_step(e, "dropped", "bowl")[0] == 21  # held last at step 20 (index 19)
    e["grasp_valid"][5:30] = True
    assert C.classify(e, "bowl") == "not-delivered"
    e["grasp_valid"][20:30] = False
    e["obj_in_bowl"][15:20] = True  # in the bowl only while held
    assert C.classify(e, "bowl") == "not-released"
    e["obj_in_bowl"][20:30] = True  # released over the bowl, never at rest
    assert C.classify(e, "bowl") == "not-resting"
    e["obj_rests_in_bowl"][22:30] = True  # at rest, the gripper never clear
    assert C.classify(e, "bowl") == "not-cleared"
    e["gripper_clear"][25:30] = True
    assert C.classify(e, "bowl") == "not-finished"
    e["success_now"][25:29] = True  # 4 steps
    assert C.classify(e, "bowl") == "not-held"
    assert C.event_step(e, "not-held", "bowl")[0] == 30  # step 30 (index 29) is the first false step after the run
    e["success_now"][25:30] = True  # 5 steps but no success: inconsistent log
    assert C.classify(e, "bowl") == "other"
    e["success"][29] = True
    assert C.classify(e, "bowl") == "S-kept"
    e["success"][29], e["success"][28] = False, True
    assert C.classify(e, "bowl") == "S-undone"
    e["success"][:] = False
    e["left_work_area"][12:] = True
    assert C.classify(e, "bowl") == "left-slowly"
    e["bowl_speed"][10] = 2.0
    assert C.classify(e, "bowl") == "bowl-thrown"
    e["obj_speed"][10] = 2.0  # same step: the bowl counts first
    assert C.classify(e, "bowl") == "bowl-thrown"
    e["obj_speed"][10], e["obj_speed"][9] = 0.0, 2.0
    assert C.classify(e, "bowl") == "object-thrown"
    e["obj_speed"][9] = 0.0
    e["bowl_speed"][10], e["bowl_speed"][13] = 0.0, 2.0  # fast only after it left
    assert C.classify(e, "bowl") == "left-slowly"


def test_drawer_hand_built():
    e = synth_drawer(np.random.default_rng(2))
    L = e["L"]
    for k in DRAWER_BOOL:
        e[k] = np.zeros(L, bool)
    for k in ("c_drawer_tips", "c_drawer_gbase", "c_drawer_links"):
        e[k] = np.zeros(L)
    assert C.classify(e, "drawer") == "no-contact"
    e["c_drawer_tips"][2] = 1.0
    assert C.classify(e, "drawer") == "not-closed"
    e["drawer_closed"][4:] = True
    assert C.classify(e, "drawer") == "not-still"
    e["success_now"][4:8] = True
    assert C.classify(e, "drawer") == "not-still"
    e["success"][L - 1] = True
    assert C.classify(e, "drawer") == "S-kept"
    e["success"][L - 1], e["success"][L - 2] = False, True
    assert C.classify(e, "drawer") == "S-undone"
