"""prepare_state(汎用直立姿勢)から実際にidle policyを起動したら何が起きるかを
MuJoCoで確認する。mujoco.init_joint_pos/init_pos/init_quatをprepare_stateの
値に上書きしてから、通常のstability checkと同じループを回す。
"""
import sys

import numpy as np

sys.path.append(".")

PREPARE_JOINT_POS = [
    0, 0,
    0.0, -1.3, 0, -0.,
    0.0, 1.3, 0, 0.,
    -0.0, 0, 0, 0.105, -0.10, 0.,
    -0.0, 0, 0, 0.105, -0.10, 0.,
]


def run(task_name, duration_s=15.0, min_root_z=0.30, use_prepare_start=True):
    import pkgutil

    import tasks as tasks_pkg
    for mod_info in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod_info.name)
    from booster_deploy.utils.registry import get_task
    from booster_deploy.controllers.mujoco_controller import MujocoController

    cfg = get_task(task_name)
    cfg.policy.device = "cpu"
    if use_prepare_start:
        cfg.mujoco.init_joint_pos = list(PREPARE_JOINT_POS)
        cfg.mujoco.init_pos = [0.0, 0.0, 0.6]
        cfg.mujoco.init_quat = [1.0, 0.0, 0.0, 0.0]

    controller = MujocoController(cfg)
    controller.update_state()
    controller.start()

    joint_names = list(controller.robot.cfg.joint_names)

    total_steps = int(round(duration_s / cfg.policy_dt))
    min_z_seen = float("inf")
    max_z_seen = float("-inf")
    failure = None
    step = 0
    max_joint_speed_seen = 0.0
    for step in range(total_steps):
        controller.update_state()
        dof_targets = controller.policy_step()
        controller.ctrl_step(dof_targets)

        root_z = float(controller.mj_data.qpos[2])
        min_z_seen = min(min_z_seen, root_z)
        max_z_seen = max(max_z_seen, root_z)
        joint_vel = controller.robot.data.joint_vel.detach().cpu().numpy().reshape(-1)
        max_joint_speed_seen = max(max_joint_speed_seen, float(np.max(np.abs(joint_vel))))
        if step < 50 and step % 5 == 0:
            jp = controller.robot.data.joint_pos.detach().cpu().numpy().reshape(-1)
            print(f"  t={step*cfg.policy_dt:.2f}s root_z={root_z:.3f} "
                  f"max|joint_vel|={float(np.max(np.abs(joint_vel))):.2f} "
                  f"Left_Elbow_Pitch={jp[joint_names.index('Left_Elbow_Pitch')]:+.3f}")
        if root_z < min_root_z:
            failure = "root_height"
        if not controller.is_running:
            failure = "safety_fallback"
        if failure is not None:
            break

    print(f"task={task_name} start={'prepare_state' if use_prepare_start else 'frame0'}: "
          f"steps={step+1}/{total_steps} ({(step+1)*cfg.policy_dt:.1f}s/{duration_s:.1f}s) "
          f"failure={failure} root_z_range=[{min_z_seen:.3f},{max_z_seen:.3f}] "
          f"max_joint_speed={max_joint_speed_seen:.2f} rad/s")
    return failure, step + 1, total_steps


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "k1_pikachu_idle"
    duration = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
    run(task, duration_s=duration, use_prepare_start=True)
