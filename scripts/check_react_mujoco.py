# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch", "mujoco", "scipy"]
# ///
"""Run the k1_pikachu_react task in MuJoCo headless with booster_deploy's MujocoController and save what happened.

--start ref     the robot starts on the reference's first frame (root and joints), as T215's sim2sim did
                (agent-system docs/inbox/T215/k10/sim2sim/sim2sim_k10.py); --compare names a CSV of such a run (T215
                runs/run_nodelay.csv) to compare with, step by step;
--start damp    the procedure of booster_experiments' README on K1, with the same rope and crane as
                scripts/check_idle_shuffle_mujoco.py: K1 hangs in DAMP (joints at 0, no joint torque, or
                --damp-kd x velocity) for --damp-s s, the feet of its straight legs --damp-gap above the floor; X moves
                the joints from where they hang to the task's prepare pose over 1 s on the prepare gains, it holds the
                pose in the air for --air-s s (10, the README's look), the crane lowers it until it stands on the held
                joints, it holds for --hold s, then A starts the policy;
--start crane   as check_idle_shuffle_mujoco.py --start crane: K1 hangs 5 cm above the floor held on K1's generic
                prepare pose by PD on the prepare gains (2 s, not DAMP), X, and the crane lowers it right after the
                move (no hold in the air), --hold s, A.

It runs the clip (715 frames) and --extra-s more (the policy then tracks the last frame). The PD is the controller's own
(kp, kd, clipped to the torque limits; the task's MJCF has the training's armature, torque limits and head), so a run
differs from T215's only in what T215 added at run time and the task does not: the torque-speed curve and the float64
PD (README.md). Writes run.csv (x y z qx qy qz qw + 22 joints, the state before each policy step, as T215's CSVs),
run.npz (qpos, qvel, targets, actuator torques of the last physics step of each policy step) and summary.json.

    cd booster_deploy && CUDA_VISIBLE_DEVICES= python scripts/check_react_mujoco.py --start ref --output-dir <dir> \\
        --ref-csv <k1_pikachu_react_k10_50fps.csv> [--compare <T215 run_nodelay.csv>]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.append(".")
sys.path.append(str(Path(__file__).resolve().parent))

NECK, ARMS, LEGS = slice(0, 2), slice(2, 10), slice(10, 22)
CRANE_GAP_M, CRANE_SPEED, CRANE_SLACK_S, CRANE_EXTRA_M = 0.05, 0.02, 0.3, 0.03   # check_idle_shuffle_mujoco.py
PREP_SETTLE_S, PREP_MOVE_S = 2.0, 1.0


def csv_rows(qpos):
    """MuJoCo qpos (x y z qw qx qy qz + joints) to the body CSV layout (x y z qx qy qz qw + joints)."""
    q = np.asarray(qpos)
    return np.concatenate([q[:, :3], q[:, [4, 5, 6, 3]], q[:, 7:]], axis=1)


def tilt_deg(rows):
    x, y = rows[:, 3], rows[:, 4]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1.0, 1.0)))


def errors(a, b, names):
    """Joint and root errors of CSV rows a against b (the same number of rows)."""
    d = np.degrees(a[:, 7:] - b[:, 7:])
    rms = np.sqrt((d ** 2).mean(axis=0))
    root = np.linalg.norm(a[:, :3] - b[:, :3], axis=1) * 100.0
    return dict(rms_deg=float(np.sqrt((d ** 2).mean())), max_deg=float(np.abs(d).max()),
                neck_rms_deg=float(np.sqrt((d[:, NECK] ** 2).mean())),
                arms_rms_deg=float(np.sqrt((d[:, ARMS] ** 2).mean())),
                legs_rms_deg=float(np.sqrt((d[:, LEGS] ** 2).mean())),
                root_mean_cm=float(root.mean()), root_max_cm=float(root.max()),
                per_joint_rms_deg=dict(zip(names, [round(float(v), 4) for v in rms])),
                per_joint_max_deg=dict(zip(names, [round(float(v), 4) for v in np.abs(d).max(axis=0)])))


def foot_lowest_z(m, qpos):
    """The lower of the two foot links' heights for this qpos (forward kinematics on a fresh MjData)."""
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    return min(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)][2]
               for n in ("left_foot_link", "right_foot_link"))


def prepare_on_crane(cfg, controller, hold_s, damp_s=None, air_s=0.0, damp_kd=0.0, damp_gap=0.10):
    """K1's X on the crane and what follows until A; returns the events (s, m, rad/s) and the rope.

    damp_s None (--start crane, as check_idle_shuffle_mujoco.py --start crane): K1 hangs on K1's generic prepare pose,
    held there by PD on the prepare gains for 2 s, X, and the crane lowers it right after the move.
    damp_s (--start damp, the procedure of booster_experiments' README): K1 hangs in DAMP with its joints at 0 for
    damp_s s with no joint torque (or only -damp_kd * velocity), its straight legs' feet damp_gap above the floor;
    X moves the joints from where they hang to the prepare pose over 1 s on the prepare gains, as BoosterRobotPortal
    does; it holds the pose in the air for air_s s; the crane lowers it until it stands, it holds for hold_s s, A."""
    from check_idle_shuffle_mujoco import Rope, rope_point
    from booster_deploy.robots.booster import K1_CFG
    from tasks.pikachu_react.lib.react import REACT_JOINT_POS, REACT_ROOT_POS, REACT_ROOT_QUAT

    m, d = controller.mj_model, controller.mj_data
    # the rope above the centre of mass of the react frame 0 stance (its legs are the Idle stance's)
    point = rope_point(m, np.concatenate([REACT_ROOT_POS, REACT_ROOT_QUAT, REACT_JOINT_POS]))
    generic = np.array(K1_CFG.prepare_state.joint_pos, float)
    if damp_s is None:
        d.qpos[2] += 0.549 + CRANE_GAP_M - 0.6   # 0.549 m: the root's height standing on the generic prepare pose
    else:
        # the feet's height standing on the generic pose, plus the gap, with the joints at 0
        upright = np.r_[0.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0]
        standing_foot = foot_lowest_z(m, np.r_[upright, generic]) - 0.6 + 0.549
        d.qpos[:] = np.r_[upright, np.zeros(22)]
        d.qvel[:] = 0.0
        d.qpos[2] = 0.6 + standing_foot + damp_gap - foot_lowest_z(m, d.qpos)
        mujoco.mj_forward(m, d)
    rope = Rope(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "Trunk"), point)
    ps = cfg.robot.prepare_state
    kp, kd = np.array(ps.stiffness, float), np.array(ps.damping, float)
    effort = controller.robot.effort_limit.numpy()
    dt = cfg.mujoco.physics_dt
    n_settle = int(round((PREP_SETTLE_S if damp_s is None else damp_s) / dt))
    n_move, n_air, n_hold = (int(round(s / dt)) for s in (PREP_MOVE_S, air_s, hold_s))
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_foot_link", "right_foot_link")}
    k, stage, slack_since, lowered, extra, hold_from, air_from = 0, "settle", None, 0.0, None, 0, None
    events = {"start": "generic prepare pose, PD" if damp_s is None else f"DAMP, joints at 0, kd {damp_kd}"}
    foot_contact_s, move_torque, air_speed = None, 0.0, 0.0
    while True:
        if stage == "settle" and k == n_settle:
            events["x_s"] = k * dt
            events["joint_speed_max_at_x"] = float(np.abs(d.qvel[6:]).max())
            events["foot_z_at_x"] = float(foot_lowest_z(m, d.qpos))
            trans = np.linspace(d.qpos[7:].copy(), np.array(ps.joint_pos, float), num=n_move)
            stage = "move"
        elif (stage == "move" and k == n_settle + n_move) or (stage == "air" and k == air_from + n_air):
            # the crane starts lowering on the next step (as check_idle_shuffle_mujoco.py)
            stage, air_from = ("air", k) if stage == "move" and n_air else ("lower", None)
            if stage == "lower":
                events["lower_s"] = k * dt
                events["foot_z_before_lowering"] = float(foot_lowest_z(m, d.qpos))
                events["joint_speed_max_end_of_air"] = float(np.abs(d.qvel[6:]).max())
                events["joint_fastest_end_of_air"] = cfg.robot.joint_names[int(np.abs(d.qvel[6:]).argmax())]
                events["trunk_ang_speed_end_of_air"] = float(np.linalg.norm(d.qvel[3:6]))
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
                raise RuntimeError("the rope never went slack")
        elif stage == "hold" and k == hold_from + n_hold:
            events["policy_s"] = k * dt
            break
        if stage == "settle":
            torque = (-damp_kd * d.qvel[6:] if damp_s is not None
                      else kp * (generic - d.qpos[7:]) - kd * d.qvel[6:])
        else:
            target = trans[min(k - n_settle, n_move - 1)]
            torque = kp * (target - d.qpos[7:]) - kd * d.qvel[6:]
        d.ctrl[:] = np.clip(torque, -effort, effort)
        if stage == "move":
            move_torque = max(move_torque, float(np.abs(d.ctrl).max()))
        rope.apply()
        mujoco.mj_step(m, d)
        if stage == "air":
            air_speed = max(air_speed, float(np.abs(d.qvel[6:]).max()))
        if foot_contact_s is None and stage in ("settle", "move", "air"):
            for c in d.contact[:d.ncon]:
                if m.geom_bodyid[c.geom1] in feet or m.geom_bodyid[c.geom2] in feet:
                    foot_contact_s = k * dt
                    break
        k += 1
    events["foot_contact_before_lowering_s"] = foot_contact_s
    events["move_torque_max"] = move_torque
    events["air_joint_speed_max"] = air_speed
    events["root_z_before_a"] = float(d.qpos[2])
    events["tilt_deg_before_a"] = float(tilt_deg(csv_rows(d.qpos[None]))[0])
    return events, rope


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", default="ref", choices=("ref", "damp", "crane"))
    ap.add_argument("--hold", type=float, default=2.0,
                    help="damp, crane: seconds standing on the prepare pose before A")
    ap.add_argument("--damp-s", type=float, default=3.0, help="damp: seconds hanging in DAMP before X")
    ap.add_argument("--damp-kd", type=float, default=0.0, help="damp: joint damping in DAMP (N m s/rad; 0 = no torque)")
    ap.add_argument("--air-s", type=float, default=10.0, help="damp: seconds holding the prepare pose in the air")
    ap.add_argument("--damp-gap", type=float, default=0.10,
                    help="damp: height (m) of the hanging feet above the floor at the start, joints at 0")
    ap.add_argument("--extra-s", type=float, default=0.0,
                    help="seconds after the clip (the policy tracks its last frame)")
    ap.add_argument("--steps", type=int, default=0,
                    help="stop after this many policy steps (0 = the clip and --extra-s)")
    ap.add_argument("--ref-csv", help="the reference body CSV (k1_pikachu_react_k10_50fps.csv) for the errors")
    ap.add_argument("--compare", help="a CSV of another run with the same rows (T215 runs/run_nodelay.csv)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = torch's default)")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    np.random.seed(0)
    import tasks.pikachu_react  # noqa: F401  (registers the task)
    from booster_deploy.controllers.mujoco_controller import MujocoController
    from booster_deploy.robots.booster import K1_CFG
    from booster_deploy.utils.registry import get_task

    cfg = get_task("k1_pikachu_react")
    cfg.policy.device = "cpu"
    cfg.mujoco.visualize_reference_ghost = False
    if args.start == "crane":   # hanging on K1's generic prepare pose, as check_idle_shuffle_mujoco.py
        cfg.mujoco.init_pos, cfg.mujoco.init_quat = [0.0, 0.0, 0.6], [1.0, 0.0, 0.0, 0.0]
        cfg.mujoco.init_joint_pos = list(K1_CFG.prepare_state.joint_pos)
    names = list(cfg.robot.joint_names)
    t_start = time.time()
    controller = MujocoController(cfg)
    d = controller.mj_data
    events, rope = ({}, None)
    if args.start in ("crane", "damp"):
        events, rope = (prepare_on_crane(cfg, controller, args.hold) if args.start == "crane" else
                        prepare_on_crane(cfg, controller, args.hold, args.damp_s, args.air_s, args.damp_kd,
                                         args.damp_gap))
        print("[check] prepare: " + json.dumps(events), flush=True)
    frames = controller.policy.motion.time_step_total
    ref = np.genfromtxt(args.ref_csv, delimiter=",") if args.ref_csv else None
    n_clip = len(ref) if ref is not None else frames + 1   # T215 ran one step per reference row (716)
    total = n_clip + int(round(args.extra_s / cfg.policy_dt))
    if args.steps:
        total = min(total, args.steps)

    step = mujoco.mj_step
    if rope is not None:   # the rope stays, slack, during the policy

        def roped_step(mm, dd):
            rope.apply()
            step(mm, dd)
        mujoco.mj_step = roped_step
    qpos, qvel, targets, torque = [], [], [], []
    controller.update_state()
    controller.start()
    stopped_at = None
    for k in range(total):
        controller.update_state()
        qpos.append(d.qpos.copy())
        qvel.append(d.qvel.copy())
        target = controller.policy_step()
        if not controller.is_running:
            stopped_at = k
            break
        controller.ctrl_step(target)
        targets.append(target.numpy().copy())
        torque.append(d.qfrc_actuator[6:].copy())
        if (k + 1) % 100 == 0:
            print(f"[check] {k + 1}/{total} steps {time.time() - t_start:.1f} s", file=sys.stderr, flush=True)
    mujoco.mj_step = step
    rows = csv_rows(qpos)
    np.savetxt(out / "run.csv", rows, delimiter=",", fmt="%.10f")
    targets, torque = np.array(targets).reshape(-1, len(names)), np.array(torque).reshape(-1, len(names))
    np.savez_compressed(out / "run.npz", qpos=np.array(qpos), qvel=np.array(qvel), target=targets, torque=torque,
                        joint_names=np.array(names))
    effort = np.array(cfg.robot.effort_limit)
    summary = dict(
        task="k1_pikachu_react", start=args.start, steps=len(rows), clip_rows=int(n_clip), extra_s=args.extra_s,
        stopped_by_policy_at=stopped_at, finite=bool(np.isfinite(rows).all()),
        root_z_min=float(rows[:, 2].min()), tilt_max_deg=float(tilt_deg(rows).max()),
        tilt_max_after_clip_deg=float(tilt_deg(rows[n_clip:]).max()) if len(rows) > n_clip else None,
        target_min=dict(zip(names, [round(float(v), 4) for v in targets.min(axis=0)])) if len(targets) else None,
        target_max=dict(zip(names, [round(float(v), 4) for v in targets.max(axis=0)])) if len(targets) else None,
        torque_peak_ratio=(dict(zip(names, [round(float(v), 4) for v in np.abs(torque).max(axis=0) / effort]))
                           if len(torque) else None),
        prepare=events, checkpoint=cfg.policy.checkpoint_path, motion=cfg.policy.motion_path, mjcf=cfg.robot.mjcf_path,
        physics_dt=cfg.mujoco.physics_dt, decimation=cfg.mujoco.decimation,
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                      mujoco=mujoco.__version__), torch_threads=torch.get_num_threads(),
        elapsed_s=round(time.time() - t_start, 2))
    n = min(len(rows), n_clip)
    if ref is not None and n:
        summary["vs_reference"] = errors(rows[:n], ref[:n], names)
    if args.compare:
        other = np.genfromtxt(args.compare, delimiter=",")
        k = min(n, len(other))
        summary["compare"] = dict(csv=args.compare, rows=int(k), vs_run=errors(rows[:k], other[:k], names))
        if ref is not None:
            summary["compare"]["its_vs_reference"] = errors(other[:k], ref[:k], names)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    brief = {k: summary[k] for k in
             ("start", "steps", "stopped_by_policy_at", "finite", "root_z_min", "tilt_max_deg", "elapsed_s")}
    if "vs_reference" in summary:
        brief["rms_deg"] = round(summary["vs_reference"]["rms_deg"], 3)
    if "compare" in summary:
        brief["vs_compare_rms_deg"] = round(summary["compare"]["vs_run"]["rms_deg"], 4)
    print(json.dumps(brief), flush=True)
    return 0 if summary["finite"] and stopped_at is None and summary["root_z_min"] > 0.3 else 1


if __name__ == "__main__":
    sys.exit(main())
