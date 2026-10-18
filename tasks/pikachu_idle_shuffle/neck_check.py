"""Move only the neck, with the Pikachu head v1 on and K1 hanging from the crane, to check it before the policy
runs.

The other 20 joints hold the Idle frame 0 pose; the neck follows a fixed sequence with the idle-shuffle task's neck
gains (kp 30, kd 3, as trained), so the recorded /joint_ctrl and /low_state show:
- whether the neck turns the expected way and as far as commanded (yaw 15 deg left and right);
- whether it holds the heavy head where gravity loads it most (pitch level for 5 s), and stays clear of the Encos 2806
  stall protection (below 0.2 rad/s and above 8 A for 0.5 s puts the whole robot into damping);
- how it answers small fast steps (0.05 rad yaw), to compare with MuJoCo and see that kp 30 and kd 3 take effect.
Positive yaw turns the head left, positive pitch tips it down; the Idle pose looks up (pitch -0.2967 rad, the
firmware's lower limit). After the sequence the neck holds the Idle pose until the deploy is stopped.
"""
import math

import numpy as np
import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import PolicyCfg
from booster_deploy.utils.isaaclab.configclass import configclass

from .idle_shuffle import NECK_TARGET_CLIP, TILT_STOP_RAD, K1PikachuIdleShuffleControllerCfg, gravity_b

YAW_SWING = math.radians(15.0)
STEP = 0.05
PITCH_LEVEL = 0.0


def sequence(yaw0, pitch0):
    """[(label, seconds, yaw, pitch)]: each entry moves from the previous targets to its own over its seconds
    (minimum jerk) and keeps them; the targets of the first entry are where the neck starts."""
    steps = []
    for k in range(2):
        steps += [(f"yaw step {k + 1} +0.05 rad", 0.02, yaw0 + STEP, pitch0), ("hold", 1.0, yaw0 + STEP, pitch0),
                  (f"yaw step {k + 1} back", 0.02, yaw0, pitch0), ("hold", 1.0, yaw0, pitch0)]
    return [
        ("hold the Idle pose", 2.0, yaw0, pitch0),
        ("yaw left 15 deg", 2.0, yaw0 + YAW_SWING, pitch0), ("hold", 1.0, yaw0 + YAW_SWING, pitch0),
        ("yaw right 15 deg", 4.0, yaw0 - YAW_SWING, pitch0), ("hold", 1.0, yaw0 - YAW_SWING, pitch0),
        ("yaw back", 2.0, yaw0, pitch0), ("hold", 1.0, yaw0, pitch0),
        ("pitch down to level", 3.0, yaw0, PITCH_LEVEL), ("hold level (heaviest load)", 5.0, yaw0, PITCH_LEVEL),
        ("pitch back up", 3.0, yaw0, pitch0), ("hold", 3.0, yaw0, pitch0),
    ] + steps


class NeckCheckPolicy(Policy):
    def __init__(self, cfg: "NeckCheckPolicyCfg", controller: BaseController):
        super().__init__(cfg, controller)
        self.robot = controller.robot
        self.dt = controller.cfg.policy_dt
        names = list(self.robot.cfg.joint_names)
        self.yaw_i, self.pitch_i = names.index("AAHead_yaw"), names.index("Head_pitch")
        self.default = self.robot.default_joint_pos.clone()
        self.clip = {i: NECK_TARGET_CLIP[names[i]] for i in (self.yaw_i, self.pitch_i)}
        yaw0 = float(np.clip(self.default[self.yaw_i], *self.clip[self.yaw_i]))
        pitch0 = float(np.clip(self.default[self.pitch_i], *self.clip[self.pitch_i]))
        self.seq = sequence(yaw0, pitch0)
        self.total_s = sum(s for _, s, _, _ in self.seq)
        self.log = []

    def reset(self):
        self.t, self.k, self.seg_t = 0.0, 0, 0.0
        _, _, yaw, pitch = self.seq[0]
        self.start = self.end = (yaw, pitch)
        self.done = False
        print(f"[neck] {self.seq[0][0]} ({self.total_s:.0f} s in all)")

    def _neck(self):
        label, seconds, yaw, pitch = self.seq[self.k]
        u = min(self.seg_t / seconds, 1.0)
        w = u * u * u * (10 - 15 * u + 6 * u * u)
        return tuple(a + w * (b - a) for a, b in zip(self.start, (yaw, pitch)))

    def inference(self) -> torch.Tensor:
        self.t += self.dt
        self.seg_t += self.dt
        if not self.done and self.seg_t >= self.seq[self.k][1] - 1e-9:
            self.start = self.seq[self.k][2:]
            self.k += 1
            self.seg_t = 0.0
            if self.k == len(self.seq):
                self.done, self.k = True, len(self.seq) - 1
                print("[neck] done; the neck holds the Idle pose. Press L2 + Back: the deploy waits for X again")
            elif self.seq[self.k][0] != "hold":
                print(f"[neck] {self.seq[self.k][0]}")
        yaw, pitch = self.seq[-1][2:] if self.done else self._neck()
        targets = self.default.clone()
        targets[self.yaw_i], targets[self.pitch_i] = yaw, pitch
        for i, (lo, hi) in self.clip.items():
            targets[i] = targets[i].clamp(lo, hi)
        if self.cfg.record:
            self.log.append(dict(t=self.t, segment=self.k, targets=targets.numpy().copy()))
        if self.cfg.enable_safety_fallback and gravity_b(self.robot.data.root_quat_w)[2] > -math.cos(TILT_STOP_RAD):
            print(f"\nTorso tilt beyond {TILT_STOP_RAD} rad, stopping.")
            self.controller.stop()
        return targets


@configclass
class NeckCheckPolicyCfg(PolicyCfg):
    constructor = NeckCheckPolicy
    checkpoint_path: str = ""      # no network
    record: bool = False


@configclass
class K1PikachuNeckCheckControllerCfg(K1PikachuIdleShuffleControllerCfg):
    """The idle-shuffle controller (gains, Idle frame 0 pose as default and prepare pose, head v1 model) with the neck
    sequence instead of the policy. Run it while K1 hangs: X enters CUSTOM, A starts the sequence."""
    policy: NeckCheckPolicyCfg = NeckCheckPolicyCfg()
