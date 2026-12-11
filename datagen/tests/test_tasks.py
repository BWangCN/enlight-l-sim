"""Task predicates: put the simulation into success and near-miss states and check that the
success predicates of EnlightPutInBowl-v1 and EnlightCloseDrawer-v1 answer correctly, including the 5-step
hold. Also: the drawer work area holds its constraints, and a saved state (simulator + controller + success
streak) replays exactly. CPU backend."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import sapien
import torch

import mani_skill.envs  # noqa: F401
import datagen.tasks  # noqa: F401
from datagen.tasks import close_drawer as CD
from datagen.tasks import put_in_bowl as PB
from datagen.tasks.common import EnlightTaskBase

HOLD = EnlightTaskBase.SUCCESS_HOLD_STEPS


def hold_action(u, gap=0.1, dq=None):
    q = u.agent.arm_qpos[0].cpu().numpy().copy() if dq is None else dq
    return np.concatenate([q, [gap]]).astype(np.float32)


def run(env, action, n):
    infos = []
    for _ in range(n):
        _, _, _, _, info = env.step(action)
        infos.append({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in info.items()})
    return infos


# ------------------------------------------------------------------------------------------------ bowl
@pytest.fixture(scope="module")
def bowl_env():
    env = gym.make("EnlightPutInBowl-v1", level="L0", obs_mode="state", control_mode="pd_joint_pos", sim_backend="physx_cpu")
    yield env
    env.close()


def place_object(u, xy_world, z_world):
    u.obj.set_pose(sapien.Pose(p=[float(xy_world[0]), float(xy_world[1]), float(z_world)]))
    u.obj.set_linear_velocity(torch.zeros(1, 3))
    u.obj.set_angular_velocity(torch.zeros(1, 3))


def drop_in_bowl(env, seed=0):
    env.reset(seed=seed)
    u = env.unwrapped
    bp = u.bowl.pose.p[0]
    rim = float(bp[2] - u.bowl_rest_z + u.bowl_height)
    place_object(u, bp[:2], rim + float(u.obj_rest_z[0]) + 0.005)
    return u


def test_bowl_success_needs_five_steps(bowl_env):
    u = drop_in_bowl(bowl_env)
    infos = run(bowl_env, hold_action(u), 40)
    now = [bool(i["success_now"]) for i in infos]
    succ = [bool(i["success"]) for i in infos]
    assert now[-1] and succ[-1], infos[-1]
    first_now = now.index(True)
    assert all(now[first_now:]), "the object should stay in the bowl once settled"
    # success exactly from the 5th consecutive step on
    assert not any(succ[: first_now + HOLD - 1]) and all(succ[first_now + HOLD - 1:])


def test_bowl_reward_v2_letting_go_over_the_bowl_is_not_a_drop(bowl_env):
    """reward_version 2 (the default): an object let go at the carry target falls into the bowl without losing
    the grasp and carry credit (version 1 fell to about the reach term until the object landed); before the
    object is in the bowl the reward stays at most 5, and in the bowl it is at least 6 (minus the speed penalty)."""
    u = bowl_env.unwrapped
    assert u.reward_version == 2
    bowl_env.reset(seed=0)
    bp = u.bowl.pose.p[0]
    rim = float(bp[2] - u.bowl_rest_z + u.bowl_height)
    place_object(u, bp[:2], rim + float(u.obj_rest_z[0]) + 0.03)  # the carry target
    a = hold_action(u)
    v1, v2, landed = [], [], []
    for _ in range(20):
        bowl_env.step(a)
        info = u.evaluate()
        for version, out in ((1, v1), (2, v2)):
            u.reward_version = version
            out.append(float(u.compute_dense_reward(obs=None, action=None, info=info)[0]))
        u.reward_version = 2
        landed.append(bool(info["obj_in_bowl"][0]))
    k = landed.index(True)
    assert k >= 1, "the object should take at least one step to land"
    assert min(v2[:k]) >= 2.0, v2
    assert max(v2[:k]) <= 5.0 + 1e-6, v2
    assert min(v2[k:]) >= 5.5, v2
    assert max(v1[:k]) < 1.0 < min(v2[:k]), (v1, v2)  # the difference version 2 makes


def test_bowl_object_outside_is_not_success(bowl_env):
    bowl_env.reset(seed=1)
    u = bowl_env.unwrapped
    bp = u.bowl.pose.p[0]
    d = PB.BOWL_R + float(u.obj_radius[0]) + 0.01
    place_object(u, bp[:2] + torch.tensor([0.0, d if bp[1] < 0 else -d]), float(u.obj_rest_z[0]) + 0.001)
    infos = run(bowl_env, hold_action(u), 20)
    assert not any(bool(i["obj_in_bowl"]) or bool(i["success"]) for i in infos)
    assert bool(infos[-1]["is_robot_static"]) and bool(infos[-1]["gripper_open"])


def test_bowl_object_on_rim_is_not_success(bowl_env):
    """Centre just outside BOWL_IN_R of the axis (resting on the rim or the outer wall)."""
    bowl_env.reset(seed=2)
    u = bowl_env.unwrapped
    bp = u.bowl.pose.p[0]
    rim = float(bp[2] - u.bowl_rest_z + u.bowl_height)
    place_object(u, bp[:2] + torch.tensor([PB.BOWL_R, 0.0]), rim + float(u.obj_rest_z[0]) + 0.002)
    infos = run(bowl_env, hold_action(u), 30)
    horiz = float(torch.linalg.norm(u.obj.pose.p[0, :2] - u.bowl.pose.p[0, :2]))
    assert horiz > PB.BOWL_IN_R
    assert not any(bool(i["success"]) for i in infos)


def test_bowl_gripper_closed_is_not_success(bowl_env):
    bowl_env.reset(seed=3)
    u = bowl_env.unwrapped
    run(bowl_env, hold_action(u, gap=0.0), 35)  # the Grav ramps at 0.05 m/s: closed after 2 s
    bp = u.bowl.pose.p[0]
    rim = float(bp[2] - u.bowl_rest_z + u.bowl_height)
    place_object(u, bp[:2], rim + float(u.obj_rest_z[0]) + 0.005)
    infos = run(bowl_env, hold_action(u, gap=0.0), 40)
    assert bool(infos[-1]["obj_rests_in_bowl"]) and bool(infos[-1]["is_robot_static"])
    assert not bool(infos[-1]["gripper_open"])
    assert not any(bool(i["success"]) for i in infos)


def swing(env, u, steps=6, rate=0.05):
    """J1 target advancing `rate` rad per step (0.75 rad/s at 15 Hz): the arm keeps moving."""
    q = u.agent.arm_qpos[0].cpu().numpy().copy()
    infos = []
    for k in range(1, steps + 1):
        qk = q.copy()
        qk[0] += rate * k
        infos += run(env, hold_action(u, dq=qk), 1)
    return infos


def test_bowl_robot_moving_is_not_success(bowl_env):
    u = drop_in_bowl(bowl_env, seed=4)
    pre = run(bowl_env, hold_action(u), 30)
    assert bool(pre[-1]["success"])  # the same scene is a success while the robot is still
    infos = swing(bowl_env, u)
    assert not any(bool(i["is_robot_static"]) for i in infos[1:])
    assert not any(bool(i["success"]) for i in infos[1:])


def test_bowl_tool_close_above_object_is_not_clear(bowl_env):
    """Object in the bowl, tool 1.5 cm above the object's highest possible point: not clear (needs 3 cm);
    4.5 cm above: clear. The arm is placed by collision-free IK."""
    from datagen.motionplanning import task_poses as TP

    u = drop_in_bowl(bowl_env, seed=5)
    run(bowl_env, hold_action(u), 30)
    chk = TP.IKChecker(bowl_env)
    p_obj = u.obj.pose.p[0].cpu().numpy()
    top = float(p_obj[2] + u.obj_reach[0])
    results = {}
    for above in (0.015, 0.045):
        pose = TP.build_grasp_pose(TP.DOWN, np.array([0.0, 1.0, 0.0]), np.array([p_obj[0], p_obj[1], top + above]))
        ok, q = chk.ik(pose, TP.robot_qpos_with_gap(bowl_env, 0.1))
        assert ok
        qq = u.agent.robot.get_qpos()[0].cpu().numpy().copy()
        qq[:7] = q[:7]
        u.agent.robot.set_qpos(torch.as_tensor(qq)[None])
        u.agent.robot.set_qvel(torch.zeros(1, len(qq)))
        u.agent.controller.reset()
        infos = run(bowl_env, hold_action(u, dq=q[:7]), 12)
        results[above] = infos[-1]
        assert bool(infos[-1]["obj_rests_in_bowl"]) and bool(infos[-1]["is_robot_static"])
    assert not bool(results[0.015]["gripper_clear"]) and not bool(results[0.015]["success"])
    assert bool(results[0.045]["gripper_clear"]) and bool(results[0.045]["success_now"])


def test_bowl_four_steps_are_not_enough(bowl_env):
    u = drop_in_bowl(bowl_env, seed=6)
    infos = run(bowl_env, hold_action(u), 40)
    first = [bool(i["success_now"]) for i in infos].index(True)
    # replay: reset to the same seed, drop, stop the streak after HOLD-1 steps by lifting the object away
    u = drop_in_bowl(bowl_env, seed=6)
    pre = run(bowl_env, hold_action(u), first + HOLD - 1)
    assert [bool(i["success_now"]) for i in pre[first:]] == [True] * (HOLD - 1)
    assert not any(bool(i["success"]) for i in pre)
    place_object(u, u.obj.pose.p[0, :2] + torch.tensor([0.25, 0.0]), float(u.obj_rest_z[0]) + 0.05)
    post = run(bowl_env, hold_action(u), 3)
    assert not any(bool(i["success"]) for i in post)
    assert int(post[-1]["success_streak"][0]) == 0


# ------------------------------------------------------------------------------------------------ drawer
@pytest.fixture(scope="module")
def drawer_env():
    env = gym.make("EnlightCloseDrawer-v1", obs_mode="state", control_mode="pd_joint_pos", sim_backend="physx_cpu")
    yield env
    env.close()


def set_opening(u, q):
    u.unit.set_qpos(torch.tensor([[q]], dtype=torch.float32))
    u.unit.set_qvel(torch.zeros(1, 1))


def test_drawer_success_needs_five_steps(drawer_env):
    drawer_env.reset(seed=0)
    u = drawer_env.unwrapped
    set_opening(u, 0.005)
    infos = run(drawer_env, hold_action(u), 12)
    now = [bool(i["success_now"]) for i in infos]
    succ = [bool(i["success"]) for i in infos]
    assert all(now), [float(i["opening"][0]) for i in infos]
    assert not any(succ[: HOLD - 1]) and all(succ[HOLD - 1:])


@pytest.mark.parametrize("q", [0.012, 0.03, 0.15])
def test_drawer_not_closed_is_not_success(drawer_env, q):
    drawer_env.reset(seed=1)
    u = drawer_env.unwrapped
    set_opening(u, q)
    infos = run(drawer_env, hold_action(u), 10)
    assert all(float(i["opening"][0]) > CD.CLOSED_TOL for i in infos)
    assert not any(bool(i["drawer_closed"]) or bool(i["success"]) for i in infos)
    assert bool(infos[-1]["is_robot_static"])


def test_drawer_robot_moving_is_not_success(drawer_env):
    drawer_env.reset(seed=2)
    u = drawer_env.unwrapped
    set_opening(u, 0.0)
    pre = run(drawer_env, hold_action(u), 8)
    assert bool(pre[-1]["success"])  # the same scene is a success while the robot is still
    infos = swing(drawer_env, u)
    assert all(bool(i["drawer_closed"]) for i in infos)
    assert not any(bool(i["is_robot_static"]) or bool(i["success"]) for i in infos[1:])


def test_drawer_four_steps_are_not_enough(drawer_env):
    drawer_env.reset(seed=3)
    u = drawer_env.unwrapped
    set_opening(u, 0.005)
    pre = run(drawer_env, hold_action(u), HOLD - 1)
    assert all(bool(i["success_now"]) for i in pre) and not any(bool(i["success"]) for i in pre)
    set_opening(u, 0.05)
    post = run(drawer_env, hold_action(u), 3)
    assert not any(bool(i["success"]) for i in post)


def test_drawer_layout_constraints():
    torch.manual_seed(0)
    n = 5000
    opening = CD.OPEN[0] + torch.rand(n) * (CD.OPEN[1] - CD.OPEN[0])
    W = CD.WIDTH[0] + torch.rand(n) * (CD.WIDTH[1] - CD.WIDTH[0])
    D = CD.DEPTH[0] + torch.rand(n) * (CD.DEPTH[1] - CD.DEPTH[0])
    psi, pc, found = CD.sample_layout(opening, W, D)
    assert bool(found.all())
    assert bool(CD.layout_ok(psi, pc, opening, W, D).all())
    # the fallback layout satisfies the constraints at the extremes of the ranges
    for o in CD.OPEN:
        for w in CD.WIDTH:
            for d in CD.DEPTH:
                ok = CD.layout_ok(torch.zeros(1), torch.tensor([CD.FALLBACK_PC]), torch.tensor([o]), torch.tensor([w]), torch.tensor([d]))
                assert bool(ok[0]), (o, w, d)


# ------------------------------------------------------------------------------------------------ exact replay
def _rollout(env, acts):
    out = [env.step(a) for a in acts]
    return [o for o, *_ in out], [r for _, r, *_ in out], [bool(i["success"]) for *_, i in out]


@pytest.mark.parametrize("env_id", ["EnlightPutInBowl-v1", "EnlightCloseDrawer-v1"])
def test_state_dict_replay(env_id):
    """(1) reset with the same seed + the same actions: bit-identical observations and rewards;
    (2) set_state_dict (simulator + controller (Grav ramp) + task state) is reproducible: the same actions
    from the same restored state give bit-identical results;
    (3) a restored state continues the original run to float noise: PhysX keeps solver warm-start and
    contact caches (the Grav loop-closure drives, contacts) that no state API exposes; measured differences
    after one step are below 1e-6 rad in position and 1e-4 rad/s in velocity."""
    env = gym.make(env_id, obs_mode="state", control_mode="pd_joint_pos", sim_backend="physx_cpu")
    rng = np.random.default_rng(0)
    env.reset(seed=7, options=dict(reconfigure=True))
    q0 = env.unwrapped.agent.arm_qpos[0].cpu().numpy()
    acts = [np.concatenate([q0 + rng.normal(0, 0.02, 7), [rng.uniform(0, 0.1)]]).astype(np.float32) for _ in range(12)]
    runs = []
    for _ in range(2):  # (1)
        env.reset(seed=7, options=dict(reconfigure=True))
        runs.append(_rollout(env, acts))
    for a, b in zip(runs[0][0] + runs[0][1], runs[1][0] + runs[1][1]):
        assert torch.equal(a, b)
    u = env.unwrapped
    env.reset(seed=7, options=dict(reconfigure=True))
    _rollout(env, acts[:4])
    state = u.get_state_dict()
    live = _rollout(env, acts[4:])
    u.set_state_dict(state)
    r1 = _rollout(env, acts[4:])
    u.set_state_dict(state)
    r2 = _rollout(env, acts[4:])
    for a, b in zip(r1[0] + r1[1], r2[0] + r2[1]):  # (2)
        assert torch.equal(a, b)
    assert r1[2] == r2[2] == live[2]
    for a, b in zip(live[0], r1[0]):  # (3)
        assert float((a - b).abs().max()) < 1e-3
    for a, b in zip(live[1], r1[1]):
        assert float((a - b).abs().max()) < 1e-3
    env.close()
