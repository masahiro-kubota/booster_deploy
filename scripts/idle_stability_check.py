"""booster_deployのMujocoControllerで、指定タスクを短時間動かして
安定性(転倒しないか)だけ確認する軽量チェック。deploy.py --mujocoの
ビューア無し版(SSH越しでもディスプレイ不要)。
"""
import sys

import numpy as np

sys.path.append(".")


def run(task_name, duration_s=15.0, min_root_z=0.30):
    import pkgutil

    import tasks as tasks_pkg
    for mod_info in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod_info.name)
    from booster_deploy.utils.registry import get_task
    from booster_deploy.controllers.mujoco_controller import MujocoController

    cfg = get_task(task_name)
    cfg.policy.device = "cpu"
    controller = MujocoController(cfg)
    controller.update_state()
    controller.start()

    total_steps = int(round(duration_s / cfg.policy_dt))
    min_z_seen = float("inf")
    max_z_seen = float("-inf")
    failure = None
    step = 0
    for step in range(total_steps):
        controller.update_state()
        dof_targets = controller.policy_step()
        controller.ctrl_step(dof_targets)

        root_z = float(controller.mj_data.qpos[2])
        min_z_seen = min(min_z_seen, root_z)
        max_z_seen = max(max_z_seen, root_z)
        if root_z < min_root_z:
            failure = "root_height"
        if not controller.is_running:
            failure = "safety_fallback"
        if failure is not None:
            break

    print(f"task={task_name}: steps={step+1}/{total_steps} "
          f"({(step+1)*cfg.policy_dt:.1f}s / {duration_s:.1f}s) "
          f"failure={failure} root_z_range=[{min_z_seen:.3f},{max_z_seen:.3f}]")
    return failure, step + 1, total_steps


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "k1_pikachu_idle"
    duration = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
    run(task, duration_s=duration)
