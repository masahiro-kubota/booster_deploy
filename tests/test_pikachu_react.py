# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch", "scipy"]
# ///
"""Offline checks of the k1_pikachu_react task: it registers beside the other tasks (and a failure of its own leaves
them registered), its values are the training's (fixtures/pikachu_react/env_actuators.json, from params/env.yaml), the
policy loads and steps, and the start signal goes out once per run. With MuJoCo and booster_assets (masa-ubuntu), it
also runs the task in MuJoCo, compares the result with fixtures/pikachu_react/mujoco_ref.json (T215's sim2sim
result) and runs K1's procedure from DAMP on the crane; elsewhere those checks are skipped. Run from booster_deploy:

    uv run tests/test_pikachu_react.py                                   # without MuJoCo
    CUDA_VISIBLE_DEVICES= python tests/test_pikachu_react.py             # with the robot's or masa-ubuntu's python

pytest collects the same test_ functions. Exit code 0 when every check passed or was skipped.
"""
import hashlib
import json
import os
import pkgutil
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "pikachu_react"
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402


class Skip(Exception):
    pass


def skip(reason):
    try:
        import pytest
    except ImportError:
        raise Skip(reason)
    pytest.skip(reason)


def import_all_tasks():
    """What scripts/deploy.py does before it looks a task up."""
    import tasks as tasks_pkg
    names = []
    for mod_info in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod_info.name)
        names.append(mod_info.name)
    return names


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def by_pattern(table, name):
    hits = [v for pattern, v in table.items() if re.fullmatch(pattern, name)]
    assert len(hits) == 1, (name, hits)
    return hits[0]


def test_registered_beside_the_other_tasks():
    modules = import_all_tasks()
    from booster_deploy.utils.registry import list_tasks
    tasks = list_tasks()
    assert "k1_pikachu_react" in tasks
    for name in ("k1_pikachu_idle_shuffle", "k1_pikachu_neck_check", "k1_idle_real_kd100", "k1_idle0842_real_kd100"):
        assert name in tasks, name
    # deploy.py never imports the task's code on its own: only the guarded package
    assert [m for m in modules if m.startswith("tasks.pikachu_react")] == ["tasks.pikachu_react"]


def test_a_failure_of_the_task_leaves_the_other_tasks():
    code = (
        "import sys; sys.path.insert(0, '.'); sys.modules['tasks.pikachu_react.lib.react'] = None\n"
        "import pkgutil, tasks\n"
        "for m in pkgutil.walk_packages(tasks.__path__, prefix='tasks.'): __import__(m.name)\n"
        "from booster_deploy.utils.registry import list_tasks\n"
        "t = list_tasks(); assert 'k1_pikachu_react' not in t and 'k1_pikachu_idle_shuffle' in t, sorted(t)\n"
        "print(len(t))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "k1_pikachu_react is not registered: ModuleNotFoundError" in r.stderr, r.stderr


def test_values_are_the_trainings():
    import_all_tasks()
    from booster_deploy.robots.booster import K1_CFG
    from booster_deploy.utils.registry import get_task
    from tasks.pikachu_react.lib import react

    cfg = get_task("k1_pikachu_react")
    robot = cfg.robot
    env = json.loads((FIXTURES / "env_actuators.json").read_text())
    names = list(robot.joint_names)
    assert names == list(K1_CFG.joint_names) and list(robot.sim_joint_names) == list(K1_CFG.sim_joint_names)
    for i, name in enumerate(names):
        # env.yaml's actuator groups: head (.*Head.*), arms (shoulders, elbows), feet (ankles), legs (the rest)
        group = ("head" if "Head" in name else "arms" if re.search("Shoulder|Elbow", name) else
                 "feet" if "Ankle" in name else "legs")
        for key, field in (("joint_stiffness", "stiffness"), ("joint_damping", "damping"),
                           ("effort_limit", "effort_limit_sim")):
            table = env[group][field]
            want = by_pattern(table, name) if isinstance(table, dict) else table
            assert abs(getattr(robot, key)[i] - want) < 1e-9, (name, key, getattr(robot, key)[i], want)
    # the action offset: init_state.joint_pos (only the shoulder rolls)
    default = {n: 0.0 for n in names}
    default.update(env["init_state_joint_pos"])
    assert np.allclose(robot.default_joint_pos, [default[n] for n in names])
    # the action scale the policy will use is the training's (the manifest has env.yaml's)
    manifest = json.loads(Path(react.DATA, "k1_pikachu_react_k10_model_5999.manifest.json").read_text())
    for i, name in enumerate(names):
        scale = 0.25 * robot.effort_limit[i] / robot.joint_stiffness[i]
        assert abs(scale - by_pattern(manifest["action_scale"], name)) < 1e-6, name
    assert {k: tuple(v) for k, v in manifest["action_clip"].items()} == react.NECK_TARGET_CLIP
    # the files: the tracked ones, the MJCF with the head r27 inertial
    assert sha256(cfg.policy.checkpoint_path) == react.CHECKPOINT_SHA256
    assert sha256(cfg.policy.motion_path) == react.MOTION_SHA256
    assert cfg.policy.loop_motion is False and cfg.policy.enable_safety_fallback is True
    assert os.path.isfile(robot.mjcf_path) and "{BOOSTER_ASSETS_DIR}" in Path(robot.mjcf_path).read_text()
    with np.load(cfg.policy.motion_path) as motion:
        assert list(motion["joint_names"]) == list(K1_CFG.sim_joint_names)
        frame0 = motion["joint_pos"][0][[list(motion["joint_names"]).index(n) for n in names]]
    assert np.abs(frame0 - np.array(react.REACT_JOINT_POS)).max() < 1e-6
    # the prepare pose: frame 0 with idle_shuffle's right ankle roll and ankle gains; the elbows already at its -1.80
    from tasks.pikachu_idle_shuffle import idle_shuffle
    ps = robot.prepare_state
    for i, name in enumerate(names):
        want = idle_shuffle.PREPARE_RIGHT_ANKLE_ROLL if name == "Right_Ankle_Roll" else react.REACT_JOINT_POS[i]
        assert abs(ps.joint_pos[i] - want) < 1e-9, name
        if name in idle_shuffle.PREPARE_ANKLES:
            assert (ps.stiffness[i], ps.damping[i]) == (idle_shuffle.PREPARE_ANKLE_KP, idle_shuffle.PREPARE_ANKLE_KD)
        else:
            assert (ps.stiffness[i], ps.damping[i]) == (K1_CFG.prepare_state.stiffness[i],
                                                        K1_CFG.prepare_state.damping[i]), name
    for name in idle_shuffle.PREPARE_ELBOWS:
        assert ps.joint_pos[names.index(name)] == idle_shuffle.PREPARE_ELBOW_PITCH
    # what idle_shuffle (on K1 since 2026-10-18) has the same: the policy gains (its legs and arms are the training's
    # of the Idle policy, its neck the v1 head's), torque limits and the neck clip
    shuffle = get_task("k1_pikachu_idle_shuffle").robot
    assert list(robot.joint_stiffness) == list(shuffle.joint_stiffness)
    assert list(robot.joint_damping) == list(shuffle.joint_damping)
    assert list(robot.effort_limit) == list(shuffle.effort_limit)
    assert react.NECK_TARGET_CLIP == idle_shuffle.NECK_TARGET_CLIP and react.TILT_STOP_RAD == idle_shuffle.TILT_STOP_RAD


class FakeController:
    """What the policy reads of a controller: the robot, policy_dt and stop()."""

    def __init__(self, cfg):
        from booster_deploy.controllers.base_controller import BoosterRobot
        self.cfg = cfg
        self.robot = BoosterRobot(cfg.robot)
        self.stopped = False

    def stop(self):
        self.stopped = True


def make_policy(cfg):
    from tasks.pikachu_react.lib import react
    controller = FakeController(cfg)
    policy = cfg.policy.constructor(cfg.policy, controller)
    d = controller.robot.data
    d.joint_pos = torch.tensor(react.REACT_JOINT_POS, dtype=torch.float32)
    d.joint_vel = torch.zeros(22)
    d.root_quat_w = torch.tensor(react.REACT_ROOT_QUAT, dtype=torch.float32)
    d.root_pos_w = torch.tensor(react.REACT_ROOT_POS, dtype=torch.float32)
    return policy, controller


def listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.3)
    return sock


def received(sock):
    out = []
    while True:
        try:
            out.append(json.loads(sock.recv(65536)))
        except socket.timeout:
            return out


def test_policy_steps_and_signals_once_per_run():
    import_all_tasks()
    from booster_deploy.utils.registry import get_task
    cfg = get_task("k1_pikachu_react")
    sock = listener()
    os.environ["PIKA_START_SIGNAL"] = f"udp://127.0.0.1:{sock.getsockname()[1]}"
    try:
        policy, controller = make_policy(cfg)
    finally:
        del os.environ["PIKA_START_SIGNAL"]
    for run in range(2):
        policy.reset()
        before = time.time_ns()
        targets = [policy.inference() for _ in range(3)]
        assert all(t.shape == (22,) and torch.isfinite(t).all() for t in targets)
        assert not controller.stopped
        got = received(sock)
        assert len(got) == 1, got
        m = got[0]
        assert m["event"] == "pika_react_body_start" and m["task"] == "k1_pikachu_react"
        assert m["motion_frames"] == 715 and m["policy_dt"] == 0.02 and m["pid"] == os.getpid()
        assert before <= m["frame0_unix_ns"] <= m["sent_unix_ns"] <= time.time_ns()
        assert policy.signalled == m
        if run == 0:
            first = m["run"]
    assert m["run"] != first
    # the neck targets stay in the clip whatever the action
    policy.reset()
    policy._model = lambda obs: torch.full((1, 22), 100.0)
    t = policy.inference()
    names = list(cfg.robot.joint_names)
    assert abs(float(t[names.index("AAHead_yaw")]) - 1.0297) < 1e-6
    assert abs(float(t[names.index("Head_pitch")]) - 0.7505) < 1e-6
    sock.close()


def test_no_signal_without_the_variable_and_a_bad_value_only_warns():
    import_all_tasks()
    from booster_deploy.utils.registry import get_task
    from tasks.pikachu_react.lib.start_signal import StartSignal, parse_target
    cfg = get_task("k1_pikachu_react")
    sock = listener()
    os.environ.pop("PIKA_START_SIGNAL", None)
    policy, _ = make_policy(cfg)
    policy.reset()
    policy.inference()
    assert policy.signalled is None and not policy.start_signal.active and received(sock) == []
    for bad in ("127.0.0.1:47615", "udp://127.0.0.1", "udp://192.168.10.102:47615", "udp://k1:47615",
                "udp://127.0.0.1:0"):
        try:
            parse_target(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
        os.environ["PIKA_START_SIGNAL"] = bad
        try:
            assert not StartSignal.from_environment().active
        finally:
            del os.environ["PIKA_START_SIGNAL"]
    assert parse_target("udp://[::1]:9") == ("::1", 9)
    # nobody listening: the send does not raise
    s = StartSignal(("127.0.0.1", sock.getsockname()[1]))
    sock.close()
    for _ in range(3):
        s.send(time.time_ns(), task="k1_pikachu_react")
    s.close()


def booster_assets_dir():
    try:
        import mujoco  # noqa: F401
        from booster_assets import BOOSTER_ASSETS_DIR
    except ImportError as e:
        skip(f"no MuJoCo or booster_assets here ({e}); the MuJoCo comparison runs on masa-ubuntu")
    return BOOSTER_ASSETS_DIR


def test_mujoco_matches_t215():
    booster_assets_dir()
    fixture = json.loads((FIXTURES / "mujoco_ref.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        # the reference body CSV, from the tracked motion (its 715 frames and its last row, which is its first)
        from tasks.pikachu_react.lib import react
        from booster_deploy.robots.booster import K1_CFG
        with np.load(Path(react.DATA, react.MOTION)) as m:
            idx = [list(m["joint_names"]).index(n) for n in K1_CFG.joint_names]
            body = list(m["body_names"]).index("Trunk")
            q = m["body_quat_w"][:, body]
            rows = np.concatenate([m["body_pos_w"][:, body], q[:, 1:], q[:, :1], m["joint_pos"][:, idx]], axis=1)
        ref = np.concatenate([rows, rows[:1]])
        np.savetxt(Path(tmp, "ref.csv"), ref, delimiter=",", fmt="%.10f")
        r = subprocess.run([sys.executable, "scripts/check_react_mujoco.py", "--start", "ref", "--ref-csv",
                            str(Path(tmp, "ref.csv")), "--output-dir", tmp], cwd=ROOT, capture_output=True, text=True,
                           timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        assert r.returncode == 0, r.stdout + r.stderr[-3000:]
        summary = json.loads(Path(tmp, "summary.json").read_text())
        run = np.genfromtxt(Path(tmp, "run.csv"), delimiter=",")
    want = fixture["t215_run_nodelay_vs_reference"]
    got = summary["vs_reference"]
    same_versions = summary["versions"] == fixture["versions"]
    tol = 0.01 if same_versions else 0.3
    for key in ("rms_deg", "neck_rms_deg", "arms_rms_deg", "legs_rms_deg"):
        assert abs(got[key] - want[key]) < tol, (key, got[key], want[key], summary["versions"])
    traj = np.array(fixture["trajectory"]["joint_pos"])
    diff = np.degrees(run[fixture["trajectory"]["rows"], 7:] - traj)
    assert np.sqrt((diff ** 2).mean()) < (1e-3 if same_versions else 1.0), np.abs(diff).max()


def test_mujoco_from_damp_on_the_crane():
    """The procedure on K1 in MuJoCo: hanging in DAMP (no joint torque), X, 10 s in the air, lowered, 2 s, A, the clip
    and 10 s more. It stands throughout, and the hanging feet do not touch the floor before the crane lowers it."""
    booster_assets_dir()
    fixture = json.loads((FIXTURES / "mujoco_ref.json").read_text())["other_runs"]["damp_hold2"]
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, "scripts/check_react_mujoco.py", "--start", "damp", "--hold", "2",
                            "--extra-s", "10", "--output-dir", tmp], cwd=ROOT, capture_output=True, text=True,
                           timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        assert r.returncode == 0, r.stdout + r.stderr[-3000:]
        summary = json.loads(Path(tmp, "summary.json").read_text())
    prep = summary["prepare"]
    assert summary["steps"] == fixture["steps"] and summary["stopped_by_policy_at"] is None
    assert prep["foot_contact_before_lowering_s"] is None and prep["x_s"] == 3.0 and prep["lower_s"] == 14.0
    assert summary["root_z_min"] > 0.4 and summary["tilt_max_deg"] < 10.0
    assert abs(prep["root_z_before_a"] - fixture["prepare"]["root_z_before_a"]) < 0.01


if __name__ == "__main__":
    failed = 0
    for name, fn in [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]:
        try:
            fn()
            print(f"PASS {name}")
        except Skip as e:
            print(f"SKIP {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
