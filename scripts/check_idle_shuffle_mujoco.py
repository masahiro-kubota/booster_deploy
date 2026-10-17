"""Run the k1_pikachu_idle_shuffle task in MuJoCo with a fixed command schedule, headless, and save what happened.

The output has the layout of the policy's earlier MuJoCo checks (run.npz and setup.json, as
outputs/shuffle_walk_20261016/mujoco/eval_idle_shuffle.py wrote them), so the same analysis reads both and a run with
--filter ramp can be compared with them step by step.

--start idle      the robot starts on the Idle frame 0 pose (as the earlier checks);
--start crane     the procedure on the robot: K1 hangs from a rope with its feet 5 cm above the floor on its
                  generic prepare pose (2 s), moves to the task's prepare pose (the Idle frame 0 pose) in the air over
                  1 s with the prepare gains as BoosterRobotPortal does, is lowered at 2 cm/s until the rope has been
                  slack for 0.3 s and then 3 cm more, holds the pose for --hold s (until A is pressed), and then the
                  policy starts. The rope is tied above the centre of mass of the Idle stance (--rope-offset moves
                  it), so that the robot comes down with the orientation it stands with; on the robot a person sets
                  it down that way by hand. The rope stays (slack) during the policy.
--start hang      as crane, but the robot stays hanging (for --task neck_check).
--start prepare   the robot stands on K1's generic prepare pose on the floor (2 s), moves to the task's prepare pose
                  over 1 s and holds it for --hold s before the policy; --prepare-pose generic keeps K1's pose. Both
                  are the ways that do not work (the first tips over, the second fell after a 2 s wait).
The prepare phase is saved with the prep_ prefix.

    MUJOCO_GL=egl python scripts/check_idle_shuffle_mujoco.py --schedule round --output-dir <dir> [--filter ramp]
    MUJOCO_GL=egl python scripts/check_idle_shuffle_mujoco.py --task neck_check --start hang --output-dir <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.append(".")

Z = (0.0, 0.0, 0.0)
SCHEDULES = {   # (start s, (vx m/s, vy m/s, wz rad/s)): the command from that time on
    "idle": [(0.0, Z)],
    "forward": [(0.0, Z), (2.0, (0.06, 0.0, 0.0)), (10.0, Z)],
    "backward": [(0.0, Z), (2.0, (-0.06, 0.0, 0.0)), (10.0, Z)],
    "left": [(0.0, Z), (2.0, (0.0, 0.04, 0.0)), (10.0, Z)],
    "right": [(0.0, Z), (2.0, (0.0, -0.04, 0.0)), (10.0, Z)],
    "turn_left": [(0.0, Z), (2.0, (0.0, 0.0, 0.2)), (10.0, Z)],
    "turn_right": [(0.0, Z), (2.0, (0.0, 0.0, -0.2)), (10.0, Z)],
    "corner": [(0.0, Z), (2.0, (0.06, -0.04, -0.2)), (10.0, Z)],
    "round": [(0.0, Z), (3.0, (0.06, 0.0, 0.0)), (9.0, (0.0, 0.04, 0.0)), (13.0, Z), (20.0, (0.0, 0.0, -0.2)),
              (26.0, Z)],
    "start_stop": [(0.0, Z), (2.0, (0.06, 0.0, 0.0)), (3.0, Z), (5.0, (0.03, 0.0, 0.0)), (5.5, Z),
                   (7.5, (0.0, -0.04, 0.0)), (9.0, Z), (9.4, (0.0, 0.0, 0.2)), (10.4, Z)],
    # stick-like inputs: pushed over 1 s and released over 1 s in 0.1 s steps, then reversed back and forth
    "stick_sweep": (
        [(0.0, Z)] + [(2.0 + 0.1 * k, (0.006 * (k + 1), 0.0, 0.0)) for k in range(10)]
        + [(6.0 + 0.1 * k, (0.006 * (9 - k), 0.0, 0.0)) for k in range(10)]
        + [(9.0 + 0.1 * k, (0.0, 0.004 * (k + 1), 0.0)) for k in range(10)]
        + [(11.0 + 0.1 * k, (0.0, 0.004 * (9 - 2 * k), 0.0)) for k in range(10)]
        + [(13.0 + 0.1 * k, (0.0, -0.004 * (9 - k), 0.0)) for k in range(10)]),
    "stick_flick": (
        [(0.0, Z)] + [(2.0 + 0.6 * k, (0.06 if k % 2 == 0 else 0.0, 0.0, 0.0)) for k in range(8)]
        + [(8.0, (0.0, 0.04, 0.0)), (8.3, (0.0, -0.04, 0.0)), (8.6, (0.0, 0.04, 0.0)), (8.9, Z),
           (10.0, (0.0, 0.0, 0.2)), (10.2, (0.0, 0.0, -0.2)), (10.4, Z)]),
}
DURATION = {"idle": 20.0, "round": 32.0, "start_stop": 14.0, "stick_sweep": 18.0, "stick_flick": 14.0}
PREP_SETTLE_S, PREP_MOVE_S = 2.0, 1.0
CRANE_GAP_M, CRANE_SPEED, CRANE_SLACK_S, CRANE_EXTRA_M = 0.05, 0.02, 0.3, 0.03
ROPE_ABOVE_COM_M = 0.3   # the rope is tied this far above the robot's centre of mass on the Idle stance


def rope_point(m, idle_qpos):
    """The point on the torso (Trunk frame) vertically above the whole robot's centre of mass when it stands on the
    Idle frame 0 pose: hanging from it, the robot keeps the orientation it stands with."""
    d = mujoco.MjData(m)
    d.qpos[:] = idle_qpos
    mujoco.mj_forward(m, d)
    trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "Trunk")
    R = d.xmat[trunk].reshape(3, 3)
    return R.T @ (d.subtree_com[trunk] + np.array([0.0, 0.0, ROPE_ABOVE_COM_M]) - d.xpos[trunk])


class Rope:
    """A rope from a fixed anchor down to a point on a body: it only pulls, when stretched beyond its length."""

    def __init__(self, m, d, body, local, length=0.5, k=2.0e4, c=4.0e2):
        self.m, self.d, self.body, self.local = m, d, body, np.array(local, float)
        self.length, self.k, self.c = length, k, c
        mujoco.mj_kinematics(m, d)
        self.anchor = self.point() + np.array([0.0, 0.0, length])
        self.tension = 0.0
        self.vel = np.zeros(6)

    def point(self):
        return self.d.xpos[self.body] + self.d.xmat[self.body].reshape(3, 3) @ self.local

    def apply(self):
        self.d.qfrc_applied[:] = 0.0
        p = self.point()
        r = self.anchor - p
        dist = np.linalg.norm(r)
        u = r / dist
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.body, self.vel, 0)
        v = self.vel[3:] + np.cross(self.vel[:3], p - self.d.xpos[self.body])
        self.tension = max(0.0, self.k * (dist - self.length) - self.c * float(v @ u)) if dist > self.length else 0.0
        mujoco.mj_applyFT(self.m, self.d, self.tension * u, np.zeros(3), p, self.body, self.d.qfrc_applied)


def command_at(schedule, t):
    cmd = schedule[0][1]
    for t0, c in schedule:
        if t >= t0 - 1e-9:
            cmd = c
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="idle_shuffle", choices=("idle_shuffle", "neck_check"))
    ap.add_argument("--schedule", default="round", choices=sorted(SCHEDULES))
    ap.add_argument("--duration-s", type=float)
    ap.add_argument("--filter", default="second_order", choices=("second_order", "ramp"))
    ap.add_argument("--start", default="idle", choices=("idle", "crane", "hang", "prepare"))
    ap.add_argument("--hold", type=float, default=2.0, help="seconds on the prepare pose before the policy")
    ap.add_argument("--prepare-pose", default="task", choices=("task", "generic"))
    ap.add_argument("--rope-offset", type=float, nargs=2, default=(0.0, 0.0), metavar=("X_MM", "Y_MM"),
                    help="move the rope's point on the torso forward and left of the one above the centre of mass")
    ap.add_argument("--mjcf", help="MuJoCo model instead of the task's")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    duration = args.duration_s or (36.0 if args.task == "neck_check" else DURATION.get(args.schedule, 14.0))

    import tasks.pikachu_idle_shuffle  # noqa: F401  (registers the task)
    from tasks.pikachu_idle_shuffle.idle_shuffle import IDLE_JOINT_POS, IDLE_ROOT_POS, IDLE_ROOT_QUAT
    from booster_deploy.controllers.mujoco_controller import MujocoController
    from booster_deploy.robots.booster import K1_CFG
    from booster_deploy.utils.registry import get_task

    cfg = get_task(f"k1_pikachu_{args.task}")
    cfg.policy.record = True
    if args.task == "idle_shuffle":
        cfg.policy.command_filter = args.filter
    robot = cfg.robot
    if args.mjcf:
        robot.mjcf_path = args.mjcf
    if args.start in ("prepare", "crane", "hang"):
        cfg.mujoco.init_pos, cfg.mujoco.init_quat = [0.0, 0.0, 0.6], [1.0, 0.0, 0.0, 0.0]
        cfg.mujoco.init_joint_pos = list(K1_CFG.prepare_state.joint_pos)
        if args.prepare_pose == "generic" and args.start == "prepare":
            robot.prepare_state = robot.prepare_state.replace(joint_pos=list(K1_CFG.prepare_state.joint_pos))
    schedule = SCHEDULES[args.schedule]
    names = list(robot.joint_names)

    phys = dict(ctrl=[], foot_force=[], foot_vel=[], foot_pos=[])
    step = mujoco.mj_step
    controller = MujocoController(cfg)
    m, d = controller.mj_model, controller.mj_data
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_foot_link", "right_foot_link")]
    head = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "Head_2")
    vel6, cf = np.zeros(6), np.zeros(6)

    rope = None
    if args.start in ("crane", "hang"):
        point = rope_point(m, np.concatenate([IDLE_ROOT_POS, IDLE_ROOT_QUAT, IDLE_JOINT_POS]))
        point[:2] += np.array(args.rope_offset) / 1000.0
        print(f"[check] rope tied at {np.round(point * 1000)} mm in the Trunk frame")
        d.qpos[2] += 0.549 + CRANE_GAP_M - 0.6       # the feet CRANE_GAP_M above the floor (0.549 m: standing height)
        rope = Rope(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "Trunk"), point)

    def logged_step(mm, dd):
        phys["ctrl"].append(np.array(dd.ctrl, dtype=np.float32))
        if rope is not None:
            rope.apply()
        step(mm, dd)
        force = np.zeros(2)
        for k in range(dd.ncon):
            c = dd.contact[k]
            b = (mm.geom_bodyid[c.geom1], mm.geom_bodyid[c.geom2])
            for i, f in enumerate(feet):
                if f in b:
                    mujoco.mj_contactForce(mm, dd, k, cf)
                    force[i] += cf[0]
        v = []
        for f in feet:
            mujoco.mj_objectVelocity(mm, dd, mujoco.mjtObj.mjOBJ_BODY, f, vel6, 0)
            v.append(vel6[3:].copy())
        phys["foot_force"].append(force.astype(np.float32))
        phys["foot_vel"].append(np.array(v, np.float32))
        phys["foot_pos"].append(dd.xpos[feet].astype(np.float32).copy())

    mujoco.mj_step = logged_step
    prep = {}
    if args.start != "idle":
        # BoosterRobotPortal.start_custom_mode_conditionally: PD on the prepare gains toward a linear interpolation from
        # the current joint positions to the prepare pose over 500 steps of 2 ms, then holding it until A.
        ps = robot.prepare_state
        kp, kd = np.array(ps.stiffness, float), np.array(ps.damping, float)
        effort = controller.robot.effort_limit.numpy()
        generic = np.array(K1_CFG.prepare_state.joint_pos, float)
        dt = cfg.mujoco.physics_dt
        n_settle, n_move, n_hold = (int(round(s / dt)) for s in (PREP_SETTLE_S, PREP_MOVE_S, args.hold))
        prep_qpos, prep_tension, events = [], [], {}
        k, stage, slack_since, lowered, extra = 0, "settle", None, 0.0, None
        while stage != "done":
            if stage == "settle" and k == n_settle:
                trans = np.linspace(d.qpos[7:].copy(), np.array(ps.joint_pos, float), num=n_move)
                stage, events["move_s"] = "move", k * dt
            elif stage == "move" and k == n_settle + n_move:
                stage = "lower" if args.start == "crane" else "hold"
                events[stage + "_s"], hold_from = k * dt, k
            elif stage == "lower":
                rope.anchor[2] -= CRANE_SPEED * dt
                lowered += CRANE_SPEED * dt
                if extra is None:
                    slack_since = (slack_since if slack_since is not None else k) if rope.tension == 0.0 else None
                    if slack_since is not None and (k - slack_since) * dt >= CRANE_SLACK_S:
                        extra, events["slack_s"] = lowered + CRANE_EXTRA_M, k * dt
                elif lowered >= extra:
                    stage, events["hold_s"], hold_from = "hold", k * dt, k
                if lowered > 0.5:
                    print("[check] prepare: the rope never went slack")
                    stage, events["no_slack_s"] = "done", k * dt
                    continue
            elif stage == "hold" and k == hold_from + n_hold:
                stage, events["policy_s"] = "done", k * dt
                continue
            target = generic if stage == "settle" else trans[min(k - n_settle, n_move - 1)]
            d.ctrl[:] = np.clip(kp * (target - d.qpos[7:]) - kd * d.qvel[6:], -effort, effort)
            mujoco.mj_step(m, d)
            if k % cfg.mujoco.decimation == 0:
                prep_qpos.append(d.qpos.copy())
                prep_tension.append(rope.tension if rope is not None else 0.0)
            k += 1
        prep = {"prep_qpos": np.array(prep_qpos), "prep_tension": np.array(prep_tension), "prep_wait_s": args.hold,
                **{"prep_" + key: v for key, v in events.items()}}
        print("[check] prepare: " + ", ".join(f"{key} {v:.2f} s" for key, v in events.items()))
        for key in phys:
            prep["prep_" + key] = np.array(phys[key])
            phys[key] = []

    vel = controller.vel_command
    vel.lin_vel_x, vel.lin_vel_y, vel.ang_vel_yaw = command_at(schedule, 0.0)
    controller.update_state()
    controller.start()
    total = int(round(duration / cfg.policy_dt))
    qpos, qvel, head_quat = [], [], []
    for k in range(total):
        vel.lin_vel_x, vel.lin_vel_y, vel.ang_vel_yaw = command_at(schedule, k * cfg.policy_dt)
        controller.update_state()
        targets = controller.policy_step()
        if not controller.is_running:
            break
        controller.ctrl_step(targets)
        qpos.append(d.qpos.copy())
        qvel.append(d.qvel.copy())
        head_quat.append(d.xquat[head].copy())
    mujoco.mj_step = step
    log = controller.policy.log[:len(qpos)]
    fields = log[0] if log else []
    np.savez_compressed(out / "run.npz", **{key: np.array([e[key] for e in log]) for key in fields},
                        qpos=np.array(qpos), qvel=np.array(qvel), head_quat=np.array(head_quat),
                        joint_names=np.array(names), sim_joint_names=np.array(robot.sim_joint_names),
                        policy_dt=cfg.policy_dt, physics_dt=cfg.mujoco.physics_dt,
                        **{key: np.array(v) for key, v in phys.items()}, **prep)
    (out / "setup.json").write_text(json.dumps(dict(
        task=f"k1_pikachu_{args.task}", mjcf=robot.mjcf_path, checkpoint=cfg.policy.checkpoint_path,
        filter=args.filter, start=args.start, hold_s=args.hold if args.start != "idle" else None,
        prepare_pose=list(robot.prepare_state.joint_pos) if args.start != "idle" else None,
        rope_point_m=point.tolist() if rope is not None else None,
        schedule=schedule, steps=len(qpos), total=total,
        default_joint_pos=dict(zip(names, robot.default_joint_pos)), kp=dict(zip(names, robot.joint_stiffness)),
        kd=dict(zip(names, robot.joint_damping)), effort=dict(zip(names, robot.effort_limit)),
        action_scale=(dict(zip(names, controller.policy.scale.tolist()))
                      if hasattr(controller.policy, "scale") else None)), indent=1) + "\n")
    what = args.task if args.task != "idle_shuffle" else f"{args.schedule} ({args.filter})"
    print(f"[check] {what}, start {args.start}: {len(qpos)}/{total} steps -> {out}")


if __name__ == "__main__":
    main()
