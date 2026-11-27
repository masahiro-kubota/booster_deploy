"""The Pikachu react policy (booster_train Booster-K1-Pikachu-React-K10-HeadV1Sim-HeadOri-v0, model_5999 of the run
k1_pikachu_react_k10_head_v1sim_headori/2026-11-26_15-54-23_t215_k10_6000) on the robot and in MuJoCo, with the Pikachu
head v1 on. It plays the react clip (k1_pikachu_react_k10, 715 frames at 50 Hz, 14.3 s) once and then keeps tracking
its last frame, which is its first frame (the Idle stance), until the operator's L2 + Back.

The policy is BeyondMimicPolicy, as T215 ran it in MuJoCo (agent-system docs/inbox/T215/k10/sim2sim/sim2sim_k10.py).
What this task adds to it, each as the training or the Idle-and-shuffle task (tasks/pikachu_idle_shuffle) does:
- the neck targets are clipped to the training's action clip, which is the firmware's range (env.yaml
  actions.joint_pos.clip; idle_shuffle NECK_TARGET_CLIP);
- the policy stops beyond a torso tilt of TILT_STOP_RAD (idle_shuffle), besides BeyondMimicPolicy's own check against
  the motion's orientation (the react motion tilts the torso by 3.7 to 7.0 deg);
- the start signal (start_signal.py): one UDP datagram at the first step when PIKA_START_SIGNAL is set, for the watcher
  that starts the face clip; nothing otherwise.

Gains, torque limits and the action offset are the training's (env.yaml, scene.robot.actuators and init_state); see
the table in README.md for where they differ from the Idle tasks on K1 and why. Values not yet checked on K1 are marked
there.
"""
from __future__ import annotations

import math
import os
import time

import torch

from booster_deploy.controllers.base_controller import BaseController
from booster_deploy.controllers.controller_cfg import ControllerCfg, MujocoControllerCfg
from booster_deploy.robots.booster import K1_CFG
from booster_deploy.utils.isaaclab import math as lab_math
from booster_deploy.utils.isaaclab.configclass import configclass

from ...beyond_mimic.beyond_mimic import BeyondMimicPolicy, BeyondMimicPolicyCfg

from .start_signal import ENV as START_SIGNAL_ENV, StartSignal

TASK = "k1_pikachu_react"
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")   # tasks/pikachu_react/data
# booster_train logs/rsl_rl/k1_pikachu_react_k10_head_v1sim_headori/2026-11-26_15-54-23_t215_k10_6000/exported/
# k1_pikachu_react_k10_head_v1sim_headori_2026-11-26_15-54-23_t215_k10_6000.pt (TorchScript of model_5999.pt; the same
# weights as the k1_pikachu_t215_k10_... export that T215 ran)
CHECKPOINT = "k1_pikachu_react_k10_model_5999.pt"
CHECKPOINT_SHA256 = "7cd43dcb00a936757eeb7ae5ac4ca2cf2078adf6d39ae4384ee17205a9ed585c"
# booster_assets motions/K1/k1_pikachu_react_k10.npz (the training's motion_file k1_pikachu_t215_k10.npz is a symlink
# to it)
MOTION = "k1_pikachu_react_k10.npz"
MOTION_SHA256 = "440092dd1781be4433a817176e43772689a94550f1eabd9cbe1d6d91cc318108"
MJCF = "K1_22dof_react.xml"

# --- per joint in the real order (K1_CFG.joint_names): neck 2, left arm 4, right arm 4, left leg 6, right leg 6.
# The training's actuators (env.yaml scene.robot.actuators): head (HeadV1Sim) kp 30 / kd 3 / 6 N m; arms R14
# 3.9478 / 0.2513 / 14 N m; legs per joint (hip pitch E6408, hip roll E4315, hip yaw E4310, knee E6416, ankles the
# parallel E4310 pair, natural frequency 4 Hz with damping ratio 1.5, knee 1.0).
_LEG_KP = [30.200989465607023, 21.447961045805584, 17.846013389258083, 60.401978931214046,
           35.692026778516166, 35.692026778516166]
_LEG_KD = [3.60497756989125, 2.560161764834957, 2.1302109340993156, 4.806636759855,
           4.260421868198631, 4.260421868198631]
_LEG_EFFORT = [68.0, 76.0, 38.3, 112.0, 38.3, 38.3]
_ARM_KP, _ARM_KD, _ARM_EFFORT = 3.9478417602100686, 0.25132741228, 14.0
NECK_KP, NECK_KD, NECK_EFFORT = 30.0, 3.0, 6.0
JOINT_STIFFNESS = [NECK_KP] * 2 + [_ARM_KP] * 8 + _LEG_KP * 2
JOINT_DAMPING = [NECK_KD] * 2 + [_ARM_KD] * 8 + _LEG_KD * 2
# Torque limits: on the robot only the action scale 0.25 * limit / kp uses them (BoosterRobotController sends q, kp and
# kd, no torque limit); MuJoCo clips the PD torque to them.
EFFORT_LIMIT = [NECK_EFFORT] * 2 + [_ARM_EFFORT] * 8 + _LEG_EFFORT * 2
# The action offset: env.yaml init_state.joint_pos (only the shoulder rolls, -1.3 and 1.3), K1_CFG's default.
DEFAULT_JOINT_POS = list(K1_CFG.default_joint_pos)
# env.yaml actions.joint_pos.clip, the same as the firmware's range of the neck (robot_config.yaml) and idle_shuffle's
NECK_TARGET_CLIP = {"AAHead_yaw": (-1.0297, 1.0297), "Head_pitch": (-0.2967, 0.7505)}
TILT_STOP_RAD = 0.7    # idle_shuffle's tilt stop (40 deg)

# Frame 0 of the react motion (k1_pikachu_react_k10_50fps.csv row 0, real joint order): the Idle frame 0 stance of the
# legs (idle_shuffle IDLE_JOINT_POS, Right_Ankle_Roll 0.345 there 0.344), its own neck and arms, both elbow pitches at
# -1.80 (inside the firmware's +-1.9024).
REACT_JOINT_POS = [
    0.1121491864, -0.2713,
    -0.7965194305, -1.5658, -1.8, -0.7896166678,
    -0.7539855722, 1.5446, -1.8, 0.8534569409,
    -0.9794644713, 0.5074307323, 0.0805076137, 1.4218131304, -0.4299999774, -0.2233119309,
    -0.8286456466, -0.6064398885, -0.0774874315, 1.3378587961, -0.4390000403, 0.3449999988,
]
REACT_ROOT_POS = [0.0124468589, 0.0262690224, 0.4505000114]
REACT_ROOT_QUAT = [0.9991372228, -0.0011815322, 0.0324648693, 0.0258747861]   # w x y z

# The prepare pose (X, entered while K1 hangs) is frame 0 with idle_shuffle's two changes, for the same reasons
# (tasks/pikachu_idle_shuffle/idle_shuffle.py): Right_Ankle_Roll at 0.28 instead of 0.345 at its limit (the 26 Hz
# shake of 2026-10-17), and the ankles on kp 150 / kd 5 instead of K1's prepare 250 / 5. The elbow pitches are already
# at idle_shuffle's -1.80. The other prepare gains are K1's (K1_CFG.prepare_state), as idle_shuffle's.
PREPARE_ANKLE_KP, PREPARE_ANKLE_KD = 150.0, 5.0
PREPARE_ANKLES = ["Left_Ankle_Pitch", "Left_Ankle_Roll", "Right_Ankle_Pitch", "Right_Ankle_Roll"]
PREPARE_RIGHT_ANKLE_ROLL = 0.28


class ReactPolicy(BeyondMimicPolicy):
    def __init__(self, cfg: "ReactPolicyCfg", controller: BaseController):
        super().__init__(cfg, controller)
        names = list(self.robot.cfg.joint_names)
        self.neck_clip = [(names.index(j), lo, hi) for j, (lo, hi) in NECK_TARGET_CLIP.items()]
        self.start_signal = StartSignal.from_environment(cfg.start_signal_env)
        self.signalled: dict | None = None   # the datagram of this run, once sent
        self.first_step = True

    def reset(self) -> None:
        super().reset()
        self.signalled = None
        self.first_step = True

    def inference(self) -> torch.Tensor:
        frame0_ns = time.time_ns() if self.first_step else 0
        targets = super().inference()
        for i, lo, hi in self.neck_clip:
            targets[i] = targets[i].clamp(lo, hi)
        if self.cfg.enable_safety_fallback:
            gravity = lab_math.quat_apply_inverse(
                self.robot.data.root_quat_w, torch.tensor([0.0, 0.0, -1.0], device=self.cfg.device))
            if float(gravity[2]) > -math.cos(TILT_STOP_RAD):
                print(f"\nTorso tilt beyond {TILT_STOP_RAD} rad at frame {self.current_frame}, stopping the policy.")
                self.controller.stop()
        if self.first_step:
            # right before the controller publishes the first command
            self.first_step = False
            self.signalled = self.start_signal.send(
                frame0_ns, task=TASK, motion_frames=int(self.motion.time_step_total),
                policy_dt=float(self.controller.cfg.policy_dt))
        return targets


@configclass
class ReactPolicyCfg(BeyondMimicPolicyCfg):
    constructor = ReactPolicy
    checkpoint_path: str = os.path.join(DATA, CHECKPOINT)
    motion_path: str = os.path.join(DATA, MOTION)
    loop_motion: bool = False
    start_signal_env: str = START_SIGNAL_ENV


@configclass
class K1PikachuReactControllerCfg(ControllerCfg):
    """The training's gains, torque limits and action offset, the K1 model with the head v1 (r27) inertial, the
    training's armature and torque limits in MuJoCo, and the react frame 0 pose as the prepare pose (entered while K1
    hangs from the crane, as k1_pikachu_idle_shuffle: X, lower K1 so that it stands on the held joints, A)."""
    policy: ReactPolicyCfg = ReactPolicyCfg()
    mujoco: MujocoControllerCfg = MujocoControllerCfg(
        init_pos=REACT_ROOT_POS, init_quat=REACT_ROOT_QUAT, init_joint_pos=REACT_JOINT_POS)

    def __post_init__(self):
        names = list(K1_CFG.joint_names)
        prepare_pos = list(REACT_JOINT_POS)
        prepare_pos[names.index("Right_Ankle_Roll")] = PREPARE_RIGHT_ANKLE_ROLL
        prepare_kp, prepare_kd = list(K1_CFG.prepare_state.stiffness), list(K1_CFG.prepare_state.damping)
        for joint in PREPARE_ANKLES:
            i = names.index(joint)
            prepare_kp[i], prepare_kd[i] = PREPARE_ANKLE_KP, PREPARE_ANKLE_KD
        self.robot = K1_CFG.replace(
            joint_stiffness=list(JOINT_STIFFNESS), joint_damping=list(JOINT_DAMPING),
            effort_limit=list(EFFORT_LIMIT), default_joint_pos=list(DEFAULT_JOINT_POS),
            mjcf_path=os.path.join(DATA, MJCF),
            prepare_state=K1_CFG.prepare_state.replace(joint_pos=prepare_pos, stiffness=prepare_kp, damping=prepare_kd))
        super().__post_init__()
