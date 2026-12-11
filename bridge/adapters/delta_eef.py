"""delta_eef adapter for LAP-3B.

Implemented: the upstream conversion from a LAP response to absolute Cartesian targets in DROID's frame
(lap@3958d14 scripts/real_robot/helpers.py ``ActionChunkPostProcessor``, ``add_euler``, ``interpolate_rpy`` and
shared.py ``BaseEvalRunner.get_action_from_response`` / ``binarize_gripper``), used by the LAP-3B client
(bridge/policies/lap_3b.py) and the open-loop evaluation (bridge/policies/openloop_eval.py).
bridge/tests/test_policies.py checks it against the upstream helpers on random inputs.

Then the alignment (bridge/configs/alignment.yaml, bridge/adapters/alignment.py) maps the DROID-frame targets to
the canonical Enlight command. ``DeltaEefAdapter`` does both directions:
  * ``droid_observation``: measured Enlight TCP pose + Grav width -> the DROID-frame state LAP expects
    (panda_link8 cartesian_position, DROID gripper position);
  * ``chunk_to_canonical``: LAP response -> upstream absolute targets relative to that state -> canonical
    [x, y, z, qw, qx, qy, qz] + Grav width, one per executed step.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

CHUNK_STEPS = 8  # BaseEvalRunner.CHUNK_STEPS


def add_euler(curr: np.ndarray, delta: np.ndarray, seq: str = "xyz") -> np.ndarray:
    """helpers.add_euler: (R(curr) * R(delta)).as_euler -> the delta is a rotation in the *local* frame."""
    return (R.from_euler(seq, np.asarray(curr, dtype=float)) * R.from_euler(seq, np.asarray(delta, dtype=float))).as_euler(seq)


def interpolate_rpy(curr: np.ndarray, delta: np.ndarray, steps: int) -> np.ndarray:
    """helpers.interpolate_rpy (used only for single-action responses): SLERP from curr to curr + delta
    (note: Euler *addition*, not composition, exactly as upstream)."""
    curr = np.asarray(curr, dtype=float)
    delta = np.asarray(delta, dtype=float)
    target = curr + (delta if delta.ndim == 1 else (delta[0] if len(delta) > 0 else 0.0))
    slerp = Slerp(np.array([0, 1]), R.concatenate([R.from_euler("xyz", curr), R.from_euler("xyz", target)]))
    return slerp(np.linspace(0, 1, steps, endpoint=True)).as_euler("xyz", degrees=False)


def response_to_droid_targets(response: dict, curr_pos: np.ndarray, curr_rpy: np.ndarray,
                              curr_gripper_obs: float, chunk_steps: int = CHUNK_STEPS) -> np.ndarray:
    """LAP response -> (chunk_steps, 7) absolute targets [x, y, z, roll, pitch, yaw, gripper] in DROID's
    robot base frame / panda_link8 convention, as executed by RobotEnv(action_space="cartesian_position").

    Args:
        curr_pos, curr_rpy: current robot_state["cartesian_position"] split (the client uses the raw
            Euler angles from the robot state for ``curr_rpy``).
        curr_gripper_obs: the LAP observation's gripper value (binarised, inverted: 1 = open); only used by
            upstream for 6-dim single actions.
    """
    actions = np.asarray(response["actions"], dtype=float)
    gripper_fn = lambda a: 1 - curr_gripper_obs if len(a) == 6 else 1 - a[..., -1]  # noqa: E731
    if actions.ndim == 1:  # _single_action_to_chunk
        grip = float(np.asarray(gripper_fn(actions)).reshape(-1)[0])
        pos = np.linspace(curr_pos, curr_pos + actions[:3], chunk_steps, endpoint=True)
        rpy = interpolate_rpy(curr_rpy, actions[3:6], chunk_steps)
        out = np.concatenate([pos, rpy, np.full((chunk_steps, 1), grip)], axis=1)
    else:  # _chunk_actions
        a = actions.copy()
        if a.shape[-1] > 7:
            out = a
        else:
            a[:, :3] += curr_pos
            a[:, 3:6] = add_euler(curr_rpy, a[:, 3:6])
            a[:, -1] = gripper_fn(a)
            out = a
    out = out[: min(chunk_steps, len(out))]  # _rollout_once: chunk_length = min(refresh_horizon, len(chunk))
    # BaseEvalRunner.binarize_gripper, applied to every executed action
    out = out.copy()
    out[:, -1] = (out[:, -1] > 0.5).astype(float)
    return out


class DeltaEefAdapter:
    """LAP-3B (end-effector-space policy) -> canonical Enlight action: upstream conversion + alignment."""

    def __init__(self, alignment):
        self.al = alignment

    def droid_observation(self, tcp_pose7: np.ndarray, gripper_width: float) -> tuple[np.ndarray, float]:
        """Measured Enlight TCP pose (canonical, base frame) and Grav width -> (DROID cartesian_position (6,),
        DROID gripper position g in [0, 1]). This is what the LAP request's state is built from."""
        cart = self.al.pose7_to_droid_cart(np.asarray(tcp_pose7, dtype=float))
        return cart, float(self.al.width_to_gripper(gripper_width))

    def targets_to_canonical(self, droid_targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(n, 7) DROID-frame targets [xyz, euler xyz, gripper {0,1}] -> (pose7 (n, 7), width (n,))."""
        tg = np.asarray(droid_targets, dtype=float)
        return self.al.droid_cart_to_pose7(tg[:, :6]), self.al.gripper_to_width(tg[:, 6])

    def chunk_to_canonical(self, response: dict, tcp_pose7: np.ndarray, gripper_width: float,
                           chunk_steps: int = CHUNK_STEPS) -> tuple[np.ndarray, np.ndarray]:
        """The full path of the lap_3b client: targets relative to the CURRENT measured pose (mapped into DROID's
        frame), as the reference client does, then mapped to canonical commands."""
        from bridge.policies.lap_3b import lap_gripper_obs  # local import: policies depend on adapters

        cart, g = self.droid_observation(tcp_pose7, gripper_width)
        tg = response_to_droid_targets(response, cart[:3], cart[3:6], float(lap_gripper_obs(g)[0]), chunk_steps)
        return self.targets_to_canonical(tg)
