"""Shared pieces of the policy wrappers: the DROID-domain observation and the websocket client."""

from __future__ import annotations

import dataclasses
import time

import numpy as np


@dataclasses.dataclass
class DroidObs:
    """One observation in the DROID domain, before any model-specific preprocessing.

    Images are RGB uint8 (H, W, 3) *as stored in DROID RLDS* (i.e. what a DROID ZED camera gives after
    the reference clients' ``[..., :3][..., ::-1]`` BGRA->RGB step). Use :func:`zed_bgra_to_rgb` for live frames.
    """

    exterior_rgb: np.ndarray
    wrist_rgb: np.ndarray
    joint_position: np.ndarray  # (7,) rad, Franka
    cartesian_position: np.ndarray  # (6,) [x, y, z, roll, pitch, yaw] extrinsic xyz, panda_link8 frame
    gripper_position: float  # DROID normalised: 0 = open, 1 = closed
    prompt: str


def zed_bgra_to_rgb(img: np.ndarray) -> np.ndarray:
    """What both reference clients do to a raw ZED frame: drop alpha, then BGR -> RGB."""
    return np.ascontiguousarray(np.asarray(img)[..., :3][..., ::-1])


class PolicyClient:
    """Thin wrapper around openpi_client's websocket client that records latency."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000):
        from openpi_client import websocket_client_policy

        self._client = websocket_client_policy.WebsocketClientPolicy(host, port)
        self.metadata = self._client.get_server_metadata()
        self.latencies_s: list[float] = []

    def infer(self, request: dict) -> dict:
        t0 = time.perf_counter()
        out = self._client.infer(request)
        self.latencies_s.append(time.perf_counter() - t0)
        return out
