"""Tests of the arm-swap cell (datagen/armswap/).

Importing datagen.armswap.tasks selects the table_pad cell for the process (datagen.config.use_cell); the module
fixture restores the pedestal cell afterwards, so that the other test files see their own cell.
"""

from __future__ import annotations

import numpy as np
import pytest

from datagen import config as C


@pytest.fixture(scope="module", autouse=True)
def _restore_cell():
    before = C.cell_name()
    yield
    C.use_cell(None if before == "pedestal" else before)


def _make(task: str, robot: str, **kw):
    import gymnasium as gym

    import datagen.armswap.tasks as T

    env_id = {"bowl": "ArmSwapPutInBowl-v1", "drawer": "ArmSwapCloseDrawer-v1"}[task]
    return T, gym.make(env_id, robot=robot, obs_mode="none", sim_backend="physx_cpu", **kw)


# ------------------------------------------------------------------------------------------------ Robotiq geometry
def test_robotiq_gap_and_pad_centre():
    from datagen.armswap import robotiq as R

    th = np.linspace(0.0, R.THETA_MAX, 50)
    gap = np.array([R.gap_from_theta(t) for t in th])
    assert np.all(np.diff(gap) < 0), "the gap closes monotonically with the knuckle angle"
    assert abs(R.GAP_OPEN - 0.0860) < 5e-4 and R.GAP_CLOSED < 1e-3
    for g in (0.0, 0.02, 0.04, 0.085):
        assert abs(R.gap_from_theta(R.theta_from_gap(g)) - max(g, R.GAP_CLOSED)) < 1e-6
    # pad centre from the flange: 144.2 mm open, 158.1 mm closed, 156.45 mm at a 40 mm gap (step 2)
    assert abs(R.centre_from_flange(R.GAP_OPEN) - 0.1442) < 5e-4
    assert abs(R.centre_from_flange(R.GAP_CLOSED) - 0.1581) < 5e-4
    assert abs(R.centre_from_flange(0.040) - 0.15645) < 5e-4


# ------------------------------------------------------------------------------------------------ cell profile
def test_cell_switch_and_restore():
    import datagen.armswap.tasks  # noqa: F401

    assert C.cell_name() == "table_pad"
    assert np.allclose(C.enlight_base_world(), [-0.44, 0.0, 0.015])
    assert abs(C.safety_config().workspace_min[2] - 0.005) < 1e-9  # table top + 0.02 m in the Enlight base frame
    C.use_cell(None)
    assert C.cell_name() == "pedestal"
    assert np.allclose(C.enlight_base_world(), [-0.465, 0.0, 0.15])
    C.use_cell("table_pad")


# ------------------------------------------------------------------------------------------------ same scene per seed
@pytest.mark.parametrize("task", ["bowl", "drawer"])
def test_same_scene_for_both_robots(task):
    _, env_e = _make(task, "enlight")
    _, env_f = _make(task, "franka")
    for seed in (30000000, 30000001, 30000002):
        env_e.reset(seed=seed)
        env_f.reset(seed=seed)
        ue, uf = env_e.unwrapped, env_f.unwrapped
        if task == "bowl":
            assert ue.model_ids[0] == uf.model_ids[0]
            for name in ("obj", "bowl"):
                pe = getattr(ue, name).pose.raw_pose[0].numpy()
                pf = getattr(uf, name).pose.raw_pose[0].numpy()
                assert np.allclose(pe, pf, atol=1e-6), (seed, name, pe, pf)
            assert ue.instructions() == uf.instructions()
        else:
            assert np.allclose(np.asarray(ue.unit_sizes[0]), np.asarray(uf.unit_sizes[0]))
            assert abs(float(ue.init_opening[0]) - float(uf.init_opening[0])) < 1e-6
            assert np.allclose(np.asarray(ue.cabinet_x_axis()[0]), np.asarray(uf.cabinet_x_axis()[0]), atol=1e-6)
            assert np.allclose(ue.unit.pose.raw_pose[0].numpy(), uf.unit.pose.raw_pose[0].numpy(), atol=1e-6)
        # the two tools start at the same pose (the bridge's alignment: grasp centres coincide)
        te = ue.agent.tcp_pose.p[0].numpy()
        tf = uf.agent.tcp_pose.p[0].numpy()
        assert np.linalg.norm(te - tf) < 1e-3, (seed, te, tf)
    env_e.close()
    env_f.close()


def test_oracle_grasp_drop_for_a_tall_object():
    """The oracle's `below` (how far the object reaches below the tool point; it sets the carry height) for the tomato
    soup can of seed 30000002, whose grasp point is raised to MAX_BELOW_TOP below its top (the first stage-2 run had
    the sign of that correction wrong)."""
    from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb

    from datagen.armswap import oracle

    _, env = _make("bowl", "franka")
    env.reset(seed=30000002)
    u = env.unwrapped
    assert "soup can" in u.instruction_text(0)
    g = oracle.grasp_target(u)
    v = np.asarray(get_actor_obb(u._objs[0]).vertices)
    assert abs(g["T"][2, 3] - (v[:, 2].max() - oracle.MAX_BELOW_TOP)) < 1e-6
    assert abs(g["below"] - (g["T"][2, 3] - v[:, 2].min())) < 1e-6
    env.close()


def test_bowl_regions():
    T, env = _make("bowl", "enlight")
    from datagen.armswap import cell

    fb = cell.franka_base_world()
    for seed in range(40000000, 40000060):
        env.reset(seed=seed)
        u = env.unwrapped
        o = u.obj.pose.p[0].numpy() - fb
        b = u.bowl.pose.p[0].numpy() - fb
        (ox0, ox1), (oy0, oy1) = T.OBJECT_REGION_F
        (bx0, bx1), (by0, by1) = T.BOWL_REGION_F
        assert ox0 - 1e-6 <= o[0] <= ox1 + 1e-6 and oy0 - 1e-6 <= o[1] <= oy1 + 1e-6, (seed, o)
        assert bx0 - 1e-6 <= b[0] <= bx1 + 1e-6 and by0 - 1e-6 <= b[1] <= by1 + 1e-6, (seed, b)
    env.close()


def test_drawer_fallback_layout_valid():
    """FALLBACK_PC_PAD (psi = 0) satisfies this cell's layout rules for every drawer size and opening in range, as
    close_drawer's FALLBACK_PC does in the pedestal cell; and the drawer env leaves close_drawer's functions as it found them."""
    import itertools

    import torch

    import datagen.armswap.tasks as T
    from datagen.tasks import close_drawer as CD

    grid = list(itertools.product(CD.WIDTH, CD.DEPTH, CD.OPEN))
    W, D, opening = (torch.tensor([g[k] for g in grid], dtype=torch.float32) for k in range(3))
    n = len(grid)
    ok = T.layout_ok_pad(torch.zeros(n), torch.tensor(T.FALLBACK_PC_PAD, dtype=torch.float32).repeat(n, 1), opening, W, D)
    assert bool(ok.all()), ok
    _, env = _make("drawer", "enlight")
    env.reset(seed=30000000)
    env.close()
    assert CD.layout_ok is T._LAYOUT_OK_V1 and CD.sample_layout is T._SAMPLE_LAYOUT_V1


# ------------------------------------------------------------------------------------------------ ghost
def test_ghost_matches_the_franka_articulation():
    """The ghost's link poses (ghost.py, kinematic copies of the Franka + Robotiq URDF) equal the simulated Franka's
    at the same joint configuration and gap."""
    import torch

    from datagen.armswap import cell, franka_robotiq as FR, ghost as G, robotiq

    _, env = _make("bowl", "franka")
    env.reset(seed=30000000)
    u = env.unwrapped
    gh = G.Ghost(u.scene, cell.franka_base_world(), name="ghost_test")
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = cell.start_q_franka() + rng.uniform(-0.3, 0.3, 7)
        gap = float(rng.uniform(robotiq.GAP_CLOSED, robotiq.GAP_OPEN))
        u.agent.robot.set_qpos(torch.tensor(np.r_[q, FR.gripper_joint_qpos(gap)], dtype=torch.float32)[None])
        poses = gh.link_poses(q, gap)
        for link in u.agent.robot.links:
            if link.name not in poses:
                continue
            T_sim = link.pose.to_transformation_matrix()[0].double().numpy()
            assert np.allclose(poses[link.name], T_sim, atol=2e-5), link.name
        pc = gh.pad_centre(q, gap)
        T8 = u.agent.robot.links_map["panda_link8"].pose.to_transformation_matrix()[0].double().numpy()
        expect = T8[:3, 3] + T8[:3, 2] * robotiq.centre_from_flange(gap)  # pad centre on the flange axis
        assert np.linalg.norm(pc[:3, 3] - expect) < 5e-4
    env.close()


# ------------------------------------------------------------------------------------------------ shadows (swap_views.py, check c)
def test_light_view_round_trip_and_robot_shadow():
    """Every surface point the light camera sees maps back to its own texel, and the Enlight casts a geometric shadow
    onto the table on the side away from the light."""
    import gymnasium as gym

    import datagen.armswap.tasks  # noqa: F401
    from datagen.armswap import shadows as SH

    env = gym.make("ArmSwapPutInBowl-v1", robot="enlight", obs_mode="none", sim_backend="physx_cpu",
                   sensor_configs=dict(shader_pack="default"))
    env.reset(seed=30000000)
    u = env.unwrapped
    lv = SH.LightView(u)
    u.scene.update_render(update_sensors=False, update_human_render_cameras=False)
    s, seg = lv.picture()
    hit = np.isfinite(s)
    assert hit.mean() > 0.3
    # world points of the hit texels from the picture itself, back to texels
    lv.cam.take_picture()
    if lv.shader == "minimal":
        pos = np.asarray(lv.cam.get_picture("PositionSegmentation"))[..., :3] / 1000.0
    else:
        pos = np.asarray(lv.cam.get_picture("Position"))[..., :3]
    M = np.asarray(lv.cam.get_model_matrix(), dtype=float)
    pw = pos @ M[:3, :3].T + M[:3, 3]
    r, c, inside = lv.texel(pw)
    R, Cc = np.indices(r.shape)
    assert np.all(((r == R) & (c == Cc) & inside)[hit])
    # depth along the light increases away from the light
    assert abs(float(np.median(pw[hit] @ SH.LIGHT_DIR)) - float(np.median(s[hit]))) < 1e-9
    # the Enlight's shadow: the light ray through a robot surface point the light sees, continued down to the table
    # top (z = 0), ends in the robot's shadow; a table point on the side away from the shadow does not
    rid = u.robot_seg_ids()
    cd = SH.caster_depth(s, seg, rid, neigh=0)
    robot_pts = pw[np.isin(seg, list(rid)) & hit]
    assert len(robot_pts) > 100
    src = robot_pts[np.argsort(robot_pts[:, 2])[len(robot_pts) // 2]]  # median height
    under = src + SH.LIGHT_DIR * (src[2] / -SH.LIGHT_DIR[2])
    away = np.array([0.1, -0.5, 0.0])  # the light comes from -x, -y: shadows fall towards +x, +y
    m = SH.shadow_mask(lv, cd, np.stack([under, away])[None], np.ones((1, 2), bool))
    assert m[0, 0] and not m[0, 1]
    env.close()


def test_swap_hides_the_enlight_after_reconfiguring_resets():
    """capture('swapped') and capture('absent') contain no Enlight, Grav or pad pixel in any episode, not only the
    first (regression: the render bodies of the first episode's robot were cached across reconfiguring resets)."""
    import gymnasium as gym

    import datagen.armswap.tasks  # noqa: F401

    env = gym.make("ArmSwapPutInBowl-v1", robot="enlight", obs_mode="none", sim_backend="physx_cpu",
                   sensor_configs=dict(shader_pack="default"))
    for seed in (30000000, 30000001, 30000002):
        env.reset(seed=seed, options={"reconfigure": True})
        u = env.unwrapped
        rid = list(u.robot_seg_ids())
        raw = u.capture("raw", segmentation=True)
        assert np.isin(raw["exterior"]["seg"], rid).sum() > 500
        for mode in ("swapped", "absent"):
            im = u.capture(mode, segmentation=True)
            for cam in ("exterior", "wrist"):
                assert np.isin(im[cam]["seg"], rid).sum() == 0, (seed, mode, cam)
    env.close()


# ------------------------------------------------------------------------------------------------ DROID gripper speed
def test_robotiq_free_stroke_speed_matches_droid():
    """The coupled Robotiq (feed-forward velocity) closes and opens freely at DROID's speed: the largest per-step
    change of DROID's gripper position (1 - width / 0.085) is 0.088 on droid_100 (check_droid_robot.json
    gripper_speed, median over 186 closings)."""
    from datagen.armswap.franka_robotiq import DROID_GRIPPER_MAX_WIDTH

    _, env = _make("bowl", "franka", control_mode="droid_joint_velocity")
    env.reset(seed=41000000, options={"reconfigure": True})
    u = env.unwrapped

    def g():
        return 1.0 - float(u.agent.gripper_width[0]) / DROID_GRIPPER_MAX_WIDTH

    for cmd in (1.0, 0.0):
        tr = [g()]
        for _ in range(20):
            env.step(np.r_[np.zeros(7), cmd].astype(np.float32))
            tr.append(g())
        d = np.diff(tr)
        peak = d.max() if cmd else -d.min()
        assert 0.075 <= peak <= 0.11, (cmd, peak)
        assert (tr[-1] > 0.95) if cmd else (tr[-1] < 0.05), (cmd, tr[-1])
    env.close()


# ------------------------------------------------------------------------------------------------ closed-loop runner
def test_enlight_joint_rate_limit():
    """The joint target sent to the Enlight moves at most its URDF velocity limit per control step (runner.rate_limit),
    with the limits read from the bridge's Enlight chain (bridge/assets/enlight_l.urdf)."""
    from bridge.core.twin import enlight_chain
    from datagen.armswap.runner import CONTROL_HZ, rate_limit

    vl = enlight_chain(with_gripper=True).vel_limit
    np.testing.assert_allclose(vl, [2.4958] * 4 + [5.8119] * 3)
    q0 = np.zeros(7)
    q, lim = rate_limit(q0, np.full(7, 0.01), vl)
    assert not lim and np.allclose(q, 0.01)
    q, lim = rate_limit(q0, np.array([1.0, -1.0, 0.0, 0.1, 2.0, -0.3, 0.0]), vl)
    assert lim
    np.testing.assert_allclose(q, [2.4958 / CONTROL_HZ, -2.4958 / CONTROL_HZ, 0.0, 0.1, 5.8119 / CONTROL_HZ, -0.3, 0.0])


@pytest.mark.parametrize("cond,sync", [("A", "threshold"), ("B", "threshold"), ("C", "replan")])
def test_runner_short_episode(tmp_path, cond, sync):
    """A short oracle episode through the runner in each condition logs what analyze.py needs."""
    import json

    from datagen.armswap import runner as R

    R.quiet_envelope()
    res = R.run_episode(R.EpisodeSpec("bowl", cond, "oracle_velocity", 42000000, sync=sync, steps=24), tmp_path)
    assert res["steps"] == 24 and res["queries"] == 3
    sub = "A" if cond == "A" else f"{cond}_{sync}"
    stem = tmp_path / "oracle_velocity" / "bowl" / sub / "seed42000000"
    steps = json.load(open(f"{stem}_steps.json"))
    queries = json.load(open(f"{stem}_queries.json"))
    arr = np.load(f"{stem}.npz")
    assert arr["img_exterior"].shape == (3, 224, 224, 3) and arr["img_wrist"].dtype == np.uint8
    assert arr["states"].shape[0] == 24
    for k in ("action", "tcp_world", "gap", "tool_to_target_m", "obj_pos", "bowl_pos", "force_max", "is_grasped"):
        assert k in steps[0], k
    assert all(len(q["sha256"]) == 5 for q in queries)
    if cond != "A":
        assert {"e2_mm", "e2_deg", "vf_q", "clipped", "ik_ok"} <= set(steps[0])
        assert "e2" in res and "clipped_commands" in res["counts"]
    if cond == "B":
        assert all(q["ghost_ik_ok"] for q in queries) and res["ghost_pad_pos_err_mm_max"] < 1.0
    if sync == "replan":
        assert all(q["resync"] for q in queries)


def test_let_goes_first_and_last():
    """analyze.let_goes finds every let-go with runner.py's rule (held, then not held, gripper commanded open); a
    re-grasp gives two, and E3 at the last let-go is the second."""
    from datagen.armswap.analyze import let_goes

    def st(held, cmd, x):
        return {"is_grasped": held, "grip_cmd": cmd, "obj_pos": [x, 0.0, 0.05], "bowl_pos": [0.0, 0.0, 0.0]}

    steps = [st(False, 0.0, 0.3), st(True, 1.0, 0.3), st(False, 0.0, 0.3),  # grasp, let go at 0.3 m (a re-grasp)
             st(True, 1.0, 0.3), st(True, 1.0, 0.1), st(False, 1.0, 0.05),  # slips while closed: not a let-go
             st(True, 1.0, 0.05), st(False, 0.0, 0.02)]                       # let go at 0.02 m
    lg = let_goes(steps)
    assert [t for t, _ in lg] == [2, 7]
    np.testing.assert_allclose([d for _, d in lg], [0.3, 0.02])


def test_clip_ladder_rows():
    """The clip timeline's rungs follow the ladder definitions of the runner (3 cm reach, 3 cm lift, 2 cm moved,
    1 cm closed)."""
    from datagen.armswap import clips

    base = {"tool_to_target_m": 0.05, "grasp_valid": False, "is_grasped": False, "obj_pos": [0, 0, 0.02],
            "obj_rest_z": 0.02, "obj_in_bowl": False, "obj_rests_in_bowl": False, "gripper_open": True,
            "success": False}
    steps = [dict(base), dict(base, tool_to_target_m=0.02, grasp_valid=True, is_grasped=True, obj_pos=[0, 0, 0.06]),
             dict(base, tool_to_target_m=0.2, obj_in_bowl=True, obj_rests_in_bowl=True, success=True)]
    f = clips.column_flags("bowl", steps, None)
    assert f.shape == (6, 3)
    assert f[:, 0].tolist() == [False] * 6
    assert f[:, 1].tolist() == [True, True, True, False, False, False]
    assert f[:, 2].tolist() == [False, False, False, True, True, True]
    d = [{"tool_to_target_m": 0.1, "drawer_contact": c, "opening": o, "success": s}
         for c, o, s in ((False, 0.15, False), (True, 0.12, False), (True, 0.005, True))]
    g = clips.column_flags("drawer", d, 0.15)
    assert g[:, 0].tolist() == [False] * 4 and g[:, 1].tolist() == [True, True, False, False]
    assert g[:, 2].tolist() == [True, True, True, True]
