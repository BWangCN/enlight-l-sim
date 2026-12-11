"""Geometric shadow masks for check (c) of the swap (datagen/armswap/swap_views.py).

Which pixels of a scene camera lie in the shadow of a given set of bodies (the Enlight with its pad, or the ghost)?

Lighting of these tasks (ManiSkill 3.0.1, mani_skill/envs/sapien_env.py, BaseEnv._load_lighting; the arm-swap tasks
set enable_shadow=True): ambient 0.3, a directional light along (1, 1, -1) with shadow maps (shadow_scale 5,
shadow_map_size 2048), and a second directional light along (0, 0, -1) without shadows. Only the first casts shadows.

Method: a shadow-map test that is independent of the colour images it is used to compare. An orthographic camera
(SAPIEN RenderCameraComponent, not a ManiSkill sensor) looks along the light direction over the cell; its position and
segmentation pictures give, per texel, the first surface the light meets and the body it belongs to. A scene-camera
pixel whose surface point P (from that camera's position picture) projects onto a texel whose first surface belongs to
the casting set and lies closer to the light than P by more than EPS is in that set's shadow. A neighbourhood of NEIGH
texels on each side absorbs the renderer's shadow-map resolution (10 m over 2048 texels, 4.9 mm) and filtering.
"""

from __future__ import annotations

import numpy as np

LIGHT_DIR = np.array([1.0, 1.0, -1.0]) / np.sqrt(3.0)  # the shadow-casting light of _load_lighting
CENTRE = np.array([-0.25, 0.0, 0.25])  # world, middle of the two robots and the work area
HALF = 1.2  # m, half-width of the orthographic window
RES = 1024  # texels per side: 2.3 mm
BACK = 3.0  # m, camera distance from CENTRE against the light
EPS = 0.005  # m
NEIGH = 2  # texels


def _look_along(d: np.ndarray, centre: np.ndarray, back: float):
    """SAPIEN camera entity pose (x forward, y left, z up) looking along d from centre - back * d."""
    import sapien
    from transforms3d.quaternions import mat2quat

    x = d / np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0]) - x * x[2]
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    return sapien.Pose(p=(centre - back * x).tolist(), q=mat2quat(R).tolist())


class LightView:
    """The orthographic camera along the shadow-casting light, in sub-scene 0 of a ManiSkill env (CPU backend).
    Create it again after every reconfiguring reset (the sub-scene is rebuilt)."""

    def __init__(self, u, res: int = RES, half: float = HALF, centre: np.ndarray = CENTRE, back: float = BACK):
        import sapien

        self.u = u
        self.res, self.half = res, half
        # the global camera shader ManiSkill set for the env's sensors (mani_skill/render/shaders.py, set_shader_pack;
        # mani_skill/envs/scene.py creates its cameras the same way under SAPIEN's render system 3.0)
        self.cam = sapien.render.RenderCameraComponent(res, res)
        self.ent = sapien.Entity()
        self.ent.add_component(self.cam)
        self.ent.set_pose(_look_along(LIGHT_DIR, np.asarray(centre, float), back))
        u.scene.sub_scenes[0].add_entity(self.ent)
        self.cam.set_orthographic_parameters(0.05, 2 * back, -half, half, -half, half)
        # (get_picture_names() before the first take_picture() crashes SAPIEN 3.0: read the shader from its directory)
        import os

        self.shader = os.path.basename(os.path.normpath(sapien.render.get_camera_shader_dir()))
        assert self.shader in ("default", "minimal"), self.shader

    def picture(self) -> tuple[np.ndarray, np.ndarray]:
        """(depth along LIGHT_DIR of the first surface per texel (inf where none), its body's per-scene id), for
        the render state of the scene as it is now (call u.scene.update_render() first)."""
        self.cam.take_picture()
        if self.shader == "minimal":
            ps = np.asarray(self.cam.get_picture("PositionSegmentation"))
            pos, seg = ps[..., :3].astype(np.float64) / 1000.0, ps[..., 3].astype(np.int64)  # mm, int16
            hit = seg > 0
        else:
            pos = np.asarray(self.cam.get_picture("Position"))[..., :3].astype(np.float64)
            seg = np.asarray(self.cam.get_picture("Segmentation"))[..., 1].astype(np.int64)
            hit = seg > 0
        M = np.asarray(self.cam.get_model_matrix(), dtype=np.float64)
        pw = pos @ M[:3, :3].T + M[:3, 3]
        s = np.where(hit, pw @ LIGHT_DIR, np.inf)
        return s, seg

    def texel(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(row, col, inside) of world points P (..., 3) in the light camera's picture."""
        M = np.asarray(self.cam.get_model_matrix(), dtype=np.float64)
        Mi = np.linalg.inv(M)
        p = P @ Mi[:3, :3].T + Mi[:3, 3]  # OpenGL camera frame: x right, y up
        col = np.floor((p[..., 0] + self.half) / (2 * self.half) * self.res).astype(np.int64)
        row = np.floor((self.half - p[..., 1]) / (2 * self.half) * self.res).astype(np.int64)
        inside = (row >= 0) & (row < self.res) & (col >= 0) & (col < self.res)
        return np.clip(row, 0, self.res - 1), np.clip(col, 0, self.res - 1), inside


def caster_depth(s: np.ndarray, seg: np.ndarray, caster_ids, neigh: int = NEIGH) -> np.ndarray:
    """Per texel, the smallest depth along the light of a caster surface within `neigh` texels (inf where none)."""
    from scipy.ndimage import minimum_filter

    c = np.where(np.isin(seg, list(caster_ids)), s, np.inf)
    return minimum_filter(c, size=2 * neigh + 1, mode="constant", cval=np.inf) if neigh > 0 else c


def shadow_mask(lv: LightView, cdepth: np.ndarray, P_world: np.ndarray, valid: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Pixels (valid, with surface points P_world) lying in the shadow of the casters of cdepth."""
    row, col, inside = lv.texel(P_world)
    sP = P_world @ LIGHT_DIR
    return valid & inside & (cdepth[row, col] < sP - eps)


def camera_points(sensor, pos_mm: np.ndarray) -> np.ndarray:
    """World points of a ManiSkill camera's position picture (OpenGL camera frame, mm, int16)."""
    M = sensor.camera.get_model_matrix()
    M = np.asarray(M[0].cpu() if hasattr(M, "cpu") else M, dtype=np.float64).reshape(4, 4)
    p = pos_mm.astype(np.float64) / 1000.0
    return p @ M[:3, :3].T + M[:3, 3]
