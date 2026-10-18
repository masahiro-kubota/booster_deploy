"""The Pikachu idle-and-shuffle policy (booster_train Booster-K1-Pikachu-IdleShuffle-v0, model_7999 of the run
2026-10-16_23-15-32_train_10240env_idle_shuffle) on the robot and in MuJoCo, with the Pikachu head v1 on.

Each 20 ms step the policy rebuilds the training observations as the MuJoCo checks of the policy did
(outputs/shuffle_walk_20261016/mujoco/eval_idle_shuffle.py on masa-ubuntu): the smoothed velocity command, the
reference clock (gait phase, Idle cycle position, blend weight), the torso yaw relative to the reference, the reference
joint positions and velocities, and 5 steps of gyro, gravity, joint positions and velocities and actions. The reference
(reference.py, copied unchanged from booster_train) plays the Idle motion while the command is zero and the shuffle-walk
gait library while it is not.

Differences from the MuJoCo checks:
- the command is the controller's velocity command (on the robot the genuine controller's sticks, scaled by vel_command
  to the trained ranges). command_filter="second_order" follows it with a critically damped filter, so that a stick that
  keeps moving is followed without restarting a ramp; "ramp" keeps the checks' 1 s minimum-jerk ramp for each change;
- a fall is told from the torso tilt only (the robot has no torso position);
- the prepare pose is the Idle frame 0 pose the policy starts from, entered while K1 hangs (see the controller cfg).
"""
import math
import os

import numpy as np
import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import (
    ControllerCfg, MujocoControllerCfg, PolicyCfg, VelocityCommandCfg)
from booster_deploy.utils.isaaclab.configclass import configclass

from ..beyond_mimic import K1PikachuIdleScale0842ControllerCfg
from .reference import GaitLibrary, IdleMotion, IdleWalkReference

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NECK_KP, NECK_KD = 30.0, 3.0                       # the v1 neck (HeadV1Sim)
NECK_TARGET_CLIP = {"AAHead_yaw": (-1.0297, 1.0297), "Head_pitch": (-0.2967, 0.7505)}   # the firmware target clip
PATH_SLACK_YAW = 0.3   # the reference heading is pulled to within this of the torso yaw (rad)
RAMP_S = 1.0           # "ramp": minimum-jerk ramp per command change, as the training's command
FILTER_OMEGA = 5.0     # "second_order" (rad/s): the 1 s ramp's largest rate of change, 95 % of a step in 0.93 s
FILTER_SNAP = 0.03     # "second_order": a zero command is reached once each axis is within this share of its range
TILT_STOP_RAD = 0.7    # stop the policy beyond this torso tilt (the deploy then exits; K1 holds the last command)
ARMS = ["ALeft_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
        "ARight_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw"]
ARM_MARGIN = math.radians(3.0)
# On 2026-10-17 K1 reached the Idle frame 0 pose in the air on the prepare gains (ankles kp 250, kd 5) and the right
# ankle roll, at 0.344 of its 0.345 limit, shook at 26 Hz with both ankle motors saturated; the left ankle roll (at
# -0.22) stayed still. Whether the gain or the angle near the limit caused it is not known, so the prepare pose lowers
# both: the ankles hold on kp 150 and Right_Ankle_Roll at 0.28. K1 still stands on the pose (MuJoCo, --start crane,
# 10 s and 30 s holds); at kp 70 it no longer does, and below kp 250 the load pushes the right ankle roll outward (0.307
# on the floor here). The policy starts from here and takes the ankle back within 0.1 s.
PREPARE_ANKLE_KP, PREPARE_ANKLE_KD = 150.0, 5.0
PREPARE_ANKLES = ["Left_Ankle_Pitch", "Left_Ankle_Roll", "Right_Ankle_Pitch", "Right_Ankle_Roll"]
PREPARE_RIGHT_ANKLE_ROLL = 0.28
# The Idle frame 0 pose bends both elbow pitches to -2.2176, outside the firmware's range (+-1.9024, robot_config.yaml),
# and CUSTOM does not clip the arms. On 2026-10-18 the prepare pose (elbow kp 20) pressed both elbows against their
# stops: the left at -2.010 with -4.1 N·m went from 32 to 75 °C in 2 min 15 s; the right stopped at -1.859 with
# -7.2 N·m, went from 32 to 58 °C in 20 s and then its state read all zeros. The prepare pose holds them 0.1 rad inside
# the firmware's range. The policy's own elbow targets (the motion's -2.2176 plus its actions) are not changed: they
# still lie past the stops, but on the policy's kp 3.95 they press with about 1 N·m (after A on 2026-10-18 the left
# elbow cooled, 69 to 53 °C in 30 s).
PREPARE_ELBOW_PITCH = -1.80
PREPARE_ELBOWS = ["Left_Elbow_Pitch", "Right_Elbow_Pitch"]
# K1_22dof.urdf of booster_assets (sha256 9312ecc9dbd24242...)
ARM_LIMITS = {
    "ALeft_Shoulder_Pitch": (-3.316, 1.22), "Left_Shoulder_Roll": (-1.74, 1.57),
    "Left_Elbow_Pitch": (-2.27, 2.27), "Left_Elbow_Yaw": (-2.44, 0.0),
    "ARight_Shoulder_Pitch": (-3.316, 1.22), "Right_Shoulder_Roll": (-1.57, 1.74),
    "Right_Elbow_Pitch": (-2.27, 2.27), "Right_Elbow_Yaw": (0.0, 2.44),
}
# Idle frame 0 (booster_assets robots/K1/pikachu_scale0842/reset_pose.npz, sha256 e40d0601e34c3c0a...), 1 mrad inside
# the URDF limits and the arms 3 deg inside: the training's action offset and the pose the policy starts from (real
# joint order).
IDLE_JOINT_POS = [
    0.1121491864323616, -0.348,
    -1.109885811805725, -1.68764012244017, -2.2176401224401703, -1.261592149734497,
    -1.0596295595169067, 1.68764012244017, -2.2176401224401703, 1.3169950246810913,
    -0.9794644713401794, 0.5074307322502136, 0.08050761371850967,
    1.4218131303787231, -0.429999977350235, -0.22331193089485168,
    -0.828645646572113, -0.6064398884773254, -0.07748743146657944,
    1.33785879611969, -0.43900004029273987, 0.344,
]
IDLE_ROOT_POS = [0.0, 0.0, 0.4504999816417694 + 0.003]
IDLE_ROOT_QUAT = [0.9991373419761658, -0.0011815321631729603, 0.032464876770973206, 0.02587478794157505]


def yaw_of(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def gravity_b(q):
    w, x, y, z = (float(v) for v in q)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ np.array([0.0, 0.0, -1.0])


class IdleShufflePolicy(Policy):
    def __init__(self, cfg: "IdleShufflePolicyCfg", controller: BaseController):
        super().__init__(cfg, controller)
        if cfg.command_filter not in ("second_order", "ramp"):
            raise ValueError(f"unknown command_filter {cfg.command_filter!r}")
        self.robot = controller.robot
        self.dt = controller.cfg.policy_dt
        self.log = []
        self.model = torch.jit.load(self._path(cfg.checkpoint_path), map_location="cpu").eval()
        names = list(self.robot.cfg.joint_names)
        self.sim_names = list(self.robot.cfg.sim_joint_names)
        self.r2s = torch.tensor(self.robot.data.real2sim_joint_indexes)
        self.s2r = torch.tensor(self.robot.data.sim2real_joint_indexes)
        # real joint order: the training's action scale and offset
        self.scale = 0.25 * self.robot.effort_limit / self.robot.joint_stiffness
        self.default = self.robot.default_joint_pos.clone()
        self.clip = [(names.index(j), lo, hi) for j, (lo, hi) in NECK_TARGET_CLIP.items()]
        self.lib = GaitLibrary(self._path(cfg.gait_library_path), self.sim_names, "cpu")
        self.motion = IdleMotion(self._path(cfg.motion_path), self.sim_names, "cpu")
        self.ref = IdleWalkReference(self.lib, self.motion, 1, "cpu")
        self.arm_ids = [self.sim_names.index(n) for n in ARMS]
        self.arm_lo = torch.tensor([ARM_LIMITS[n][0] + ARM_MARGIN for n in ARMS])
        self.arm_hi = torch.tensor([ARM_LIMITS[n][1] - ARM_MARGIN for n in ARMS])
        self.lo = np.array([r[0] for r in self.lib.ranges])
        self.hi = np.array([r[1] for r in self.lib.ranges])
        self.span = np.maximum(-self.lo, self.hi)

    def _path(self, p):
        return p if os.path.isabs(p) else os.path.join(self.task_path, p)

    def _target(self):
        c = self.controller.vel_command
        return np.clip(np.array([c.lin_vel_x, c.lin_vel_y, c.ang_vel_yaw], float), self.lo, self.hi)

    def _smooth(self, target):
        if self.cfg.command_filter == "ramp":
            if np.any(target != self.target):
                self.start, self.target, self.ramp_time = self.current.copy(), target, 0.0
            self.ramp_time += self.dt
            u = min(max(self.ramp_time / RAMP_S, 0.0), 1.0)
            self.current = self.start + u * u * u * (10 - 15 * u + 6 * u * u) * (self.target - self.start)
            return
        w = FILTER_OMEGA
        self.rate = self.rate + self.dt * (w * w * (target - self.current) - 2 * w * self.rate)
        self.current = np.clip(self.current + self.dt * self.rate, self.lo, self.hi)
        if not target.any() and np.all(np.abs(self.current) < FILTER_SNAP * self.span):
            self.current, self.rate = np.zeros(3), np.zeros(3)

    def _cmd(self):
        return torch.tensor(self.current, dtype=torch.float32)[None]

    def _sample(self):
        r = self.ref.sample(self._cmd())
        arms = r["joint_pos"][0, self.arm_ids]
        r["joint_pos"][0, self.arm_ids] = torch.max(torch.min(arms, self.arm_hi), self.arm_lo)
        self.r = r

    def _ref_yaw(self):
        q_path = np.array([math.cos(self.path_yaw / 2), 0, 0, math.sin(self.path_yaw / 2)])
        return yaw_of(quat_mul(q_path, self.r["torso_quat"][0].numpy()))

    def reset(self):
        self.t, self.first = 0.0, True
        self.current, self.rate, self.start = np.zeros(3), np.zeros(3), np.zeros(3)
        self.target, self.ramp_time = self._target(), 0.0
        self.ref.reset(torch.tensor([0]), torch.tensor([False]), torch.zeros(1), torch.zeros(1, dtype=torch.long))
        self.path_yaw = 0.0
        self._sample()
        self.path_yaw = wrap(yaw_of(self.robot.data.root_quat_w) - self._ref_yaw())
        self.history = None
        self.last_action = torch.zeros(len(self.sim_names))

    def _advance(self):
        self.t += self.dt
        self._smooth(self._target())
        self.ref.step(self._cmd(), self.dt)
        self.path_yaw = wrap(self.path_yaw + self.current[2] * self.dt)
        self._sample()
        dyaw = wrap(yaw_of(self.robot.data.root_quat_w) - self._ref_yaw())
        self.path_yaw = wrap(self.path_yaw + dyaw - max(-PATH_SLACK_YAW, min(PATH_SLACK_YAW, dyaw)))
        self._sample()

    def inference(self) -> torch.Tensor:
        if not self.first:
            self._advance()
        self.first = False
        d = self.robot.data
        quat = d.root_quat_w
        heading = wrap(yaw_of(quat) - self._ref_yaw())
        gravity = gravity_b(quat)
        now = [torch.tensor(self.current, dtype=torch.float32), self.ref.clock()[0].float(),
               torch.tensor([math.sin(heading), math.cos(heading)], dtype=torch.float32),
               self.r["joint_pos"][0] - self.default[self.r2s], self.r["joint_vel"][0]]
        hist = [d.root_ang_vel_b.float(), torch.tensor(gravity, dtype=torch.float32),
                (d.joint_pos - self.default)[self.r2s].float(), d.joint_vel[self.r2s].float(), self.last_action]
        if self.history is None:
            self.history = [h[None].repeat(5, 1) for h in hist]
        else:
            self.history = [torch.cat((h[1:], x[None]), 0) for h, x in zip(self.history, hist)]
        obs = torch.cat(now + [h.flatten() for h in self.history])[None]
        with torch.no_grad():
            action = self.model(obs).flatten()
        self.last_action = action
        targets = self.default + self.scale * action[self.s2r]
        for i, lo, hi in self.clip:
            targets[i] = targets[i].clamp(lo, hi)
        if self.cfg.record:
            self.log.append(dict(
                t=self.t, cmd=self.current.copy(), walking=bool(self.ref.walking[0]), alpha=float(self.ref.alpha[0]),
                idle_k=int(self.ref.idle_k[0]), phase=float(self.ref.phase[0]),
                ref_joint_pos=self.r["joint_pos"][0].numpy().copy(), action=action.numpy().copy(),
                targets=targets.numpy().copy()))
        if self.cfg.enable_safety_fallback and gravity[2] > -math.cos(TILT_STOP_RAD):
            print(f"\nTorso tilt beyond {TILT_STOP_RAD} rad at {self.t:.2f} s, stopping the policy.")
            self.controller.stop()
        return targets


@configclass
class IdleShufflePolicyCfg(PolicyCfg):
    constructor = IdleShufflePolicy
    checkpoint_path: str = os.path.join(DATA, "k1_pikachu_idle_shuffle_model_7999.pt")
    motion_path: str = os.path.join(DATA, "k1_pikachu_idle_scale0842_pingpong_tile3_blender50_grounded_hold0p5.npz")
    gait_library_path: str = os.path.join(DATA, "gait_library_S3-12.npz")
    command_filter: str = "second_order"
    record: bool = False       # keep a per-step log in policy.log (MuJoCo checks)


@configclass
class K1PikachuIdleShuffleControllerCfg(ControllerCfg):
    """The gains of k1_pikachu_idle_scale0842 (the training's K1 actuators) with the v1 neck, the Idle frame 0 pose as
    the default, the trained command ranges at full stick, and the K1 model with the head v1 inertial in MuJoCo.

    The prepare pose is the Idle frame 0 pose, entered while K1 hangs from the crane: X moves the joints there in the
    air over 1 s, the crane is lowered while a person sets the robot down so that it stands on its own with the joints
    held (as a figure is stood up), and A starts the policy (scripts/check_idle_shuffle_mujoco.py --start crane).
    Moving to the pose on the floor tips the robot over, because the feet would have to spread on the ground
    (--start prepare); starting the policy from K1's generic prepare pose fell after a 2 s wait (--start prepare
    --prepare-pose generic). The prepare pose holds Right_Ankle_Roll at PREPARE_RIGHT_ANKLE_ROLL, inside its limit, the
    elbow pitches at PREPARE_ELBOW_PITCH, inside the firmware's range, and the ankles on PREPARE_ANKLE_KP and
    PREPARE_ANKLE_KD instead of K1's prepare gains."""
    vel_command: VelocityCommandCfg = VelocityCommandCfg(vx_max=0.06, vy_max=0.04, vyaw_max=0.2)
    policy: IdleShufflePolicyCfg = IdleShufflePolicyCfg()
    mujoco: MujocoControllerCfg = MujocoControllerCfg(
        init_pos=IDLE_ROOT_POS, init_quat=IDLE_ROOT_QUAT, init_joint_pos=IDLE_JOINT_POS)

    def __post_init__(self):
        base = K1PikachuIdleScale0842ControllerCfg().robot
        stiffness, damping = list(base.joint_stiffness), list(base.joint_damping)
        for joint in NECK_TARGET_CLIP:
            i = base.joint_names.index(joint)
            stiffness[i], damping[i] = NECK_KP, NECK_KD
        prepare_pos = list(IDLE_JOINT_POS)
        prepare_pos[base.joint_names.index("Right_Ankle_Roll")] = PREPARE_RIGHT_ANKLE_ROLL
        for joint in PREPARE_ELBOWS:
            prepare_pos[base.joint_names.index(joint)] = PREPARE_ELBOW_PITCH
        prepare_kp, prepare_kd = list(base.prepare_state.stiffness), list(base.prepare_state.damping)
        for joint in PREPARE_ANKLES:
            i = base.joint_names.index(joint)
            prepare_kp[i], prepare_kd[i] = PREPARE_ANKLE_KP, PREPARE_ANKLE_KD
        self.robot = base.replace(
            joint_stiffness=stiffness, joint_damping=damping, default_joint_pos=list(IDLE_JOINT_POS),
            mjcf_path=os.path.join(DATA, "K1_22dof_head_v1.xml"),
            prepare_state=base.prepare_state.replace(joint_pos=prepare_pos, stiffness=prepare_kp, damping=prepare_kd))
        super().__post_init__()
