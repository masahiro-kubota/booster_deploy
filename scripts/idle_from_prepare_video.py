"""prepare_state(汎用直立姿勢)からidle policyへ切り替わった直後の動きを
MuJoCoでオフスクリーン録画してmp4化する。
"""
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco

sys.path.append(".")

PREPARE_JOINT_POS = [
    0, 0,
    0.0, -1.3, 0, -0.,
    0.0, 1.3, 0, 0.,
    -0.0, 0, 0, 0.105, -0.10, 0.,
    -0.0, 0, 0, 0.105, -0.10, 0.,
]


def encoder(path, width, height, fps):
    return subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ], stdin=subprocess.PIPE)


def run(task_name, output_path, duration_s=6.0, video_fps=25, width=640, height=480):
    import pkgutil

    import tasks as tasks_pkg
    for mod_info in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod_info.name)
    from booster_deploy.utils.registry import get_task
    from booster_deploy.controllers.mujoco_controller import MujocoController

    cfg = get_task(task_name)
    cfg.policy.device = "cpu"
    cfg.mujoco.init_joint_pos = list(PREPARE_JOINT_POS)
    cfg.mujoco.init_pos = [0.0, 0.0, 0.6]
    cfg.mujoco.init_quat = [1.0, 0.0, 0.0, 0.0]

    controller = MujocoController(cfg)
    controller.update_state()
    controller.start()

    renderer = mujoco.Renderer(controller.mj_model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.distance = 1.8
    cam.azimuth = 135
    cam.elevation = -10

    total_steps = int(round(duration_s / cfg.policy_dt))
    render_every = max(1, round(1.0 / cfg.policy_dt / video_fps))

    proc = encoder(output_path, width, height, video_fps)
    failure = None
    step = 0
    frames_written = 0
    for step in range(total_steps):
        controller.update_state()
        dof_targets = controller.policy_step()
        controller.ctrl_step(dof_targets)

        if step % render_every == 0:
            root = controller.mj_data.qpos[0:3].copy()
            cam.lookat[:] = [root[0], root[1], root[2] * 0.6]
            renderer.update_scene(controller.mj_data, camera=cam)
            pixels = renderer.render()
            proc.stdin.write(pixels.tobytes())
            frames_written += 1

        root_z = float(controller.mj_data.qpos[2])
        if root_z < 0.30:
            failure = "root_height"
        if not controller.is_running:
            failure = "safety_fallback"
        if failure is not None:
            break

    proc.stdin.close()
    proc.wait()
    renderer.close()
    print(f"task={task_name} steps={step+1}/{total_steps} failure={failure} "
          f"frames_written={frames_written} -> {output_path}")


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "k1_pikachu_idle"
    out = sys.argv[2] if len(sys.argv) > 2 else f"/tmp/{task}_from_prepare.mp4"
    duration = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
    run(task, out, duration_s=duration)
