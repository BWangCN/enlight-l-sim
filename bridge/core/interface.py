"""Canonical robot interface of the bridge.

Every policy wrapper + adapter produces one canonical command per arm:
    tcp_pose = [x, y, z, qw, qx, qy, qz]  (target TCP pose in that arm's base frame, metres)
    gripper_width                            (metres, Grav: 0 .. 0.100)
The canonical TCP is the grasp centre between the Grav fingertips (URDF fixed joint ``base_to_tcp``).

Every call is keyed by an ``arm_id`` string.
"""

from __future__ import annotations

import abc
import dataclasses
import logging
import time

import numpy as np

from bridge.core.safety import SafetyEnvelope

log = logging.getLogger(__name__)


@dataclasses.dataclass
class ArmState:
    arm_id: str
    tcp_pose: np.ndarray  # (7,) [x, y, z, qw, qx, qy, qz], base frame, metres
    q: np.ndarray  # (7,) rad
    gripper_width: float  # metres
    timestamp: float  # seconds (backend clock)
    extras: dict = dataclasses.field(default_factory=dict)  # e.g. flange_pose, tcp_wrench, tau_ext


class RobotInterface(abc.ABC):
    """Backend-independent interface. Implementation in this repository: KinematicTwin (bridge/core/twin.py)."""

    @property
    @abc.abstractmethod
    def arm_ids(self) -> tuple[str, ...]: ...

    @abc.abstractmethod
    def get_state(self, arm_id: str) -> ArmState: ...

    @abc.abstractmethod
    def get_images(self) -> dict[str, np.ndarray]:
        """Camera name -> RGB uint8 (H, W, 3). Backends without cameras return {}."""

    @abc.abstractmethod
    def send_target(self, arm_id: str, tcp_pose: np.ndarray, gripper_width: float) -> None: ...

    @abc.abstractmethod
    def stop(self, arm_id: str | None = None) -> None:
        """Stop one arm, or all arms when arm_id is None."""


class SafeRobot(RobotInterface):
    """Wraps any backend and applies the SafetyEnvelope before every ``send_target``."""

    def __init__(self, backend: RobotInterface, envelopes: dict[str, SafetyEnvelope]):
        missing = set(backend.arm_ids) - set(envelopes)
        if missing:
            raise ValueError(f"no safety envelope for arms {sorted(missing)}")
        self.backend = backend
        self.envelopes = envelopes
        self._last_cmd_time: dict[str, float] = {}

    @property
    def arm_ids(self) -> tuple[str, ...]:
        return self.backend.arm_ids

    def get_state(self, arm_id: str) -> ArmState:
        return self.backend.get_state(arm_id)

    def get_images(self) -> dict[str, np.ndarray]:
        return self.backend.get_images()

    def send_target(self, arm_id: str, tcp_pose: np.ndarray, gripper_width: float, dt: float | None = None) -> None:
        state = self.backend.get_state(arm_id)
        if dt is None:
            now = time.monotonic()
            dt = now - self._last_cmd_time.get(arm_id, now - self.envelopes[arm_id].cfg.nominal_dt)
            self._last_cmd_time[arm_id] = now
        pose, width, _ = self.envelopes[arm_id].apply(state.tcp_pose, tcp_pose, gripper_width, dt)
        self.backend.send_target(arm_id, pose, width)

    def stop(self, arm_id: str | None = None) -> None:
        self.backend.stop(arm_id)
