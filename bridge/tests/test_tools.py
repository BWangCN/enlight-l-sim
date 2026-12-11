"""Path viewer (bridge/tools/path_viewer.py): projection with a synthetic calibration and the adapter paths for
trivial responses."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from bridge.adapters.alignment import Alignment
from bridge.adapters.franka import panda_flange_chain
from bridge.core.transforms import make_T
from bridge.policies.common import DroidObs
from bridge.tools import path_viewer

Q = np.array([0.0, -0.4, 0.0, -2.2, 0.0, 1.9, 0.8])


def _obs(g=0.0):
    T = panda_flange_chain().fk(Q)
    cart = np.r_[T[:3, 3], R.from_matrix(T[:3, :3]).as_euler("xyz")]
    img = np.zeros((180, 320, 3), np.uint8)
    return DroidObs(img, img, Q.copy(), cart, g, "test")


def test_projection_synthetic_camera():
    al = Alignment.load().with_base_offset([0.15, 0.0, 0.15])
    # camera 1 m in front of the Franka base, looking back along -x (OpenCV: z forward, x right, y down)
    Rc = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)  # columns: camera x, y, z in the base frame
    calib = {"K": np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]), "T_base_cam": make_T(Rc, [1.0, 0, 0.15]),
             "image_wh": (640, 480)}
    # a point on the optical axis projects to the principal point; Enlight frame = Franka frame - offset
    uv = path_viewer.project(np.array([[0.5 - 0.15, 0.0, 0.0]]), al, calib, (640, 480))
    assert np.allclose(uv, [[320, 240]])
    # 0.1 m to the +y side, 0.5 m away from the camera: u = 320 + 500 * 0.1 / 0.5
    uv = path_viewer.project(np.array([[0.35, 0.1, 0.0]]), al, calib, (320, 240))
    assert np.allclose(uv, [[(320 + 100) / 2, 120]])
    # behind the camera -> NaN
    assert np.isnan(path_viewer.project(np.array([[2.0, 0, 0]]), al, calib, (640, 480))).all()


def test_paths_for_zero_responses():
    al = Alignment.load()
    obs = _obs()
    lap = path_viewer.tip_path("lap_3b", {"actions": np.zeros((16, 7))}, obs, al)
    assert lap["positions"].shape == (16, 3) and np.allclose(lap["positions"], lap["start"], atol=1e-9)
    pi = path_viewer.tip_path("pi05_droid", {"actions": np.zeros((15, 8))}, obs, al)
    assert pi["positions"].shape == (15, 3) and np.allclose(pi["positions"], pi["start"], atol=1e-9)
    # pi05: a constant joint velocity moves q_v by gain * 0.2 * v per element
    v = np.zeros((15, 8))
    v[:, 0] = 0.5
    pi = path_viewer.tip_path("pi05_droid", {"actions": v}, obs, al)
    step = np.linalg.norm(np.diff(np.r_[pi["start"][None], pi["positions"]], axis=0), axis=1)
    assert np.all(step > 0) and np.allclose(step, step[0], rtol=0.05)
