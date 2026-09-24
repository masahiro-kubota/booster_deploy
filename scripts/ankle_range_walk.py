"""実際にk1_costume_head2982g(直近追加されたlocomotion)をMuJoCoで動かし、
歩行中の足首pitch/rollの実際の可動範囲を記録する。

booster_deploy/scripts/evaluate_mujoco_velocity.py のrun_schedule()と同じ
呼び出し方を使うが、成功判定で打ち切らず、joint_posの履歴を全部残す。
"""
import copy
import math
import sys

import numpy as np
import torch

sys.path.append(".")


COMMAND_SCHEDULES = {
    "forward_slow": [(0.0, (0.25, 0.0, 0.0))],
    "forward": [(0.0, (0.5, 0.0, 0.0))],
    "stand": [(0.0, (0.0, 0.0, 0.0))],
}


def quat_to_roll_pitch(q):
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))
    return roll, pitch


def command_at(schedule, elapsed):
    current = schedule[0][1]
    for start_time, command in schedule:
        if elapsed >= start_time:
            current = command
        else:
            break
    return current


def set_command(controller, command):
    controller.vel_command.lin_vel_x = float(command[0])
    controller.vel_command.lin_vel_y = float(command[1])
    controller.vel_command.ang_vel_yaw = float(command[2])


def run(task_name, schedule_name, duration_s, min_root_z=0.32, max_roll_pitch_deg=55.0):
    import pkgutil

    import tasks as tasks_pkg
    for mod_info in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod_info.name)
    from booster_deploy.utils.registry import get_task
    from booster_deploy.controllers.mujoco_controller import MujocoController

    base_cfg = get_task(task_name)
    cfg = copy.deepcopy(base_cfg)
    cfg.policy.device = "cpu"
    controller = MujocoController(cfg)
    controller.update_state()
    controller.start()

    joint_names = list(controller.robot.cfg.joint_names)
    idx = {name: i for i, name in enumerate(joint_names)}
    ankle_joints = ["Left_Ankle_Pitch", "Left_Ankle_Roll", "Right_Ankle_Pitch", "Right_Ankle_Roll"]
    print("joint_names:", joint_names)
    ankle_idx = [idx[name] for name in ankle_joints]

    schedule = COMMAND_SCHEDULES[schedule_name]
    total_steps = int(round(duration_s / cfg.policy_dt))
    history = []
    failure = None
    step = 0
    for step in range(total_steps):
        elapsed = step * cfg.policy_dt
        command = command_at(schedule, elapsed)
        set_command(controller, command)
        controller.update_state()
        dof_targets = controller.policy_step()
        controller.ctrl_step(dof_targets)

        joint_pos = controller.robot.data.joint_pos.detach().cpu().numpy().reshape(-1)
        history.append(joint_pos[ankle_idx].copy())

        root_quat = controller.mj_data.qpos.astype(np.float32)[3:7]
        roll, pitch = quat_to_roll_pitch(root_quat)
        root_z = float(controller.mj_data.qpos[2])
        if root_z < min_root_z:
            failure = "root_height"
        if max(abs(math.degrees(roll)), abs(math.degrees(pitch))) > max_roll_pitch_deg:
            failure = "roll_pitch"
        if not controller.is_running:
            failure = "safety_fallback"
        if failure is not None:
            break

    history = np.array(history)
    print(f"task={task_name} schedule={schedule_name} steps_completed={step+1}/{total_steps} failure={failure}")
    for name, col in zip(ankle_joints, history.T):
        print(f"  {name:20s} min={col.min():+.4f} max={col.max():+.4f} rad"
              f"  (min={math.degrees(col.min()):+.1f} deg max={math.degrees(col.max()):+.1f} deg)")
    return history, ankle_joints, failure, step + 1


if __name__ == "__main__":
    all_histories = {}
    for task in ["k1_costume_head2982g", "k1_walk"]:
        for sched in ["stand", "forward_slow", "forward"]:
            try:
                history, ankle_joints, failure, steps = run(task, sched, duration_s=6.0)
                all_histories[f"{task}__{sched}"] = history
            except Exception as e:
                print(f"task={task} schedule={sched} ERROR: {e}")
            print()
    np.savez("/tmp/ankle_trajectories.npz", **all_histories, joint_order=np.array(
        ["Left_Ankle_Pitch", "Left_Ankle_Roll", "Right_Ankle_Pitch", "Right_Ankle_Roll"]))
    print("saved to /tmp/ankle_trajectories.npz")
