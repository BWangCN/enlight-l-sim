"""The Enlight L + Grav of the arm-swap experiment, uid ``enlight_l_grav_fl``: the agent of datagen/agents/enlight.py
(unchanged) with
  - the contact-force limit (force_limit.py) in its pd_joint_pos and pd_ee_pose arm controllers;
  - the wrist camera at DROID's camera-to-grasp-centre geometry, fixed to grav_tcp (cell.py), 320 x 180 with the
    nominal ZED Mini intrinsics.
Everything else (gains, Grav model, limits, the other control modes) is inherited.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from mani_skill.agents.registration import register_agent
from mani_skill.sensors.camera import CameraConfig

from datagen.agents.controllers import PDEEPoseQuatController, PDEEPoseQuatControllerConfig
from datagen.agents.enlight import EnlightLGrav
from datagen.armswap import cell
from datagen.armswap.force_limit import ContactForceLimiter
from mani_skill.agents.controllers.pd_joint_pos import PDJointPosController, PDJointPosControllerConfig

BASE_LINKS = ("base_link", "link1")


class _ForceLimitMixin:
    """Adds the contact-force limit to a joint-target controller: at every physics sub-step the joint offset of the
    admittance rule is added to the controller's joint target."""

    def _fl_setup(self):
        if getattr(self, "limiter", None) is None:
            from bridge.core.twin import enlight_chain

            self.limiter = ContactForceLimiter(self.articulation, self.scene, enlight_chain(True), BASE_LINKS,
                                               limit_n=self.config.contact_force_limit,
                                               enabled=self.config.contact_force_limit > 0)
            self._fl_applied = False

    def reset(self):
        super().reset()
        self._fl_setup()
        self.limiter.reset()
        self._fl_applied = False

    def set_action(self, action: torch.Tensor):
        self._fl_setup()
        super().set_action(action)
        self.limiter.reset_step_stats()
        self._fl_applied = False

    def before_simulation_step(self):
        super().before_simulation_step()
        self._fl_setup()
        dq = self.limiter.update(self.qpos[0].cpu().numpy(), 1.0 / (self._control_freq * self._sim_steps))
        if dq is not None:
            self.set_drive_targets(self._target_qpos + torch.as_tensor(dq, dtype=torch.float32, device=self.device)[None])
            self._fl_applied = True
        elif self._fl_applied:
            self.set_drive_targets(self._target_qpos)
            self._fl_applied = False

    def get_state(self) -> dict:
        self._fl_setup()
        s = dict(super().get_state())
        s["target_qpos"] = self._target_qpos.clone()
        s["force_offset"] = torch.as_tensor(self.limiter.get_state(), dtype=torch.float32, device=self.device)[None]
        return s

    def set_state(self, state: dict):
        self._fl_setup()
        if not state:
            return
        self._target_qpos = torch.as_tensor(state["target_qpos"], dtype=torch.float32, device=self.device).reshape(-1, 7).clone()
        self.limiter.set_state(np.asarray(torch.as_tensor(state["force_offset"]).cpu()).reshape(-1)[:3])
        self.set_drive_targets(self._target_qpos)


class FLPDJointPosController(_ForceLimitMixin, PDJointPosController):
    pass


@dataclass
class FLPDJointPosControllerConfig(PDJointPosControllerConfig):
    contact_force_limit: float = 20.0
    controller_cls = FLPDJointPosController


class FLPDEEPoseQuatController(_ForceLimitMixin, PDEEPoseQuatController):
    pass


@dataclass
class FLPDEEPoseQuatControllerConfig(PDEEPoseQuatControllerConfig):
    contact_force_limit: float = 20.0
    controller_cls = FLPDEEPoseQuatController


@register_agent()
class EnlightLGravFL(EnlightLGrav):
    uid = "enlight_l_grav_fl"
    contact_force_limit = 20.0

    @property
    def _sensor_configs(self):
        w, h = cell.image_wh()
        return [CameraConfig(uid="wrist", pose=cell.cv_to_sapien_pose(cell.wrist_cam_tcp_cv()), width=w, height=h,
                             intrinsic=cell.intrinsic(), near=0.01, far=10.0, mount=self.robot.links_map["grav_tcp"])]

    @property
    def _controller_configs(self):
        cfgs = super()._controller_configs
        for mode, cls in (("pd_joint_pos", FLPDJointPosControllerConfig), ("pd_ee_pose", FLPDEEPoseQuatControllerConfig)):
            old = cfgs[mode]["arm"]
            kw = {k: getattr(old, k) for k in old.__dataclass_fields__ if k != "controller_cls"}
            cfgs[mode]["arm"] = cls(**kw, contact_force_limit=self.contact_force_limit) if "contact_force_limit" not in kw \
                else cls(**kw)
        return cfgs
