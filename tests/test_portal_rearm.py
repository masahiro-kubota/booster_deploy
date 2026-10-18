"""Offline check of BoosterRobotPortal's X -> A -> policy loop and its return to X when K1 leaves CUSTOM.

ROS, the Booster SDK and evdev are stubbed; the portal's own methods, the real neck-check task and a real forked
inference process run. Run from booster_deploy (needs torch and the tasks' dependencies):

    PYTHONPATH=../booster_assets/src python tests/test_portal_rearm.py

Each scenario runs in its own Python process (the portal's arrays are named shared memory).
"""
import logging
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import threading
import time
import types

# ---- stubs for what only exists on K1 ----
rclpy = types.ModuleType("rclpy")
rclpy.ok = lambda: True
rclpy.init = lambda: None
rclpy.shutdown = lambda: None
rclpy.create_node = lambda name: None
for sub, names in {"executors": ["SingleThreadedExecutor", "ExternalShutdownException"],
                   "qos": ["QoSProfile", "ReliabilityPolicy", "HistoryPolicy", "DurabilityPolicy"],
                   "publisher": ["Publisher"], "node": ["Node"]}.items():
    m = types.ModuleType(f"rclpy.{sub}")
    for n in names:
        setattr(m, n, type(n, (Exception,) if n.endswith("Exception") else (), {}))
    setattr(rclpy, sub, m)
    sys.modules[f"rclpy.{sub}"] = m
sys.modules["rclpy"] = rclpy
bi = types.ModuleType("booster_interface")
bim = types.ModuleType("booster_interface.msg")
for n in ("LowState", "LowCmd", "MotorCmd", "RobotStatesMsg", "RemoteControllerState"):
    setattr(bim, n, type(n, (), {}))
sys.modules["booster_interface"], sys.modules["booster_interface.msg"] = bi, bim
sdk = types.ModuleType("booster_robotics_sdk_python")
sdk.RobotMode = types.SimpleNamespace(kDamping=0, kPrepare=1, kCustom=3)
sdk.B1LocoClient = object
sdk.ChannelFactory = object
sys.modules["booster_robotics_sdk_python"] = sdk
if "evdev" not in sys.modules:
    ev = types.ModuleType("evdev")

    class _Codes:
        def __getattr__(self, name):
            return abs(hash(name)) % 1000

    ev.ecodes = _Codes()
    ev.InputDevice = object
    ev.list_devices = lambda: []
    sys.modules["evdev"] = ev
sys.path.insert(0, ".")

import tasks.pikachu_idle_shuffle  # noqa: E402,F401
from booster_deploy.utils.registry import get_task  # noqa: E402
from booster_deploy.controllers import booster_robot_controller as brc  # noqa: E402
from booster_deploy.controllers.base_controller import BoosterRobot  # noqa: E402


class Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class FakeRC:
    def __init__(self):
        self.x = self.a = False

    def start_custom_mode(self):
        v, self.x = self.x, False
        return v

    def start_rl_gait(self):
        v, self.a = self.a, False
        return v

    def get_custom_mode_operation_hint(self):
        return "Press X"

    def get_rl_gait_operation_hint(self):
        return "Press A"

    def get_operation_hint(self):
        return "sticks"

    def close(self):
        pass


class FakeK1:
    """K1's side: ChangeMode, and /robot_states at 2 Hz with the current mode until stopped."""

    def __init__(self, portal):
        self.portal, self.mode, self.accept, self.calls, self.sending = portal, None, True, [], True
        threading.Thread(target=self._publish, daemon=True).start()

    def _publish(self):
        while True:
            if self.sending and self.mode is not None:
                self.portal._robot_states_handler(types.SimpleNamespace(current_mode=self.mode))
            time.sleep(0.5)

    def ChangeMode(self, mode):
        self.calls.append(mode)
        if mode == 3 and self.accept:   # K1 reports CUSTOM at its next /robot_states
            threading.Timer(0.2, lambda: setattr(self, "mode", 3)).start()


class FakePub:
    def __init__(self, counter, readers):
        self.counter, self.count = counter, readers

    def get_subscription_count(self):
        return self.count

    def publish(self, msg):
        with self.counter.get_lock():
            self.counter.value += 1


class FakeNode:
    def __init__(self, counter):
        self.counter, self.created, self.destroyed, self.readers = counter, [], [], 1

    def create_publisher(self, kind, topic, qos):
        pub = FakePub(self.counter, self.readers)
        self.created.append(pub)
        return pub

    def destroy_publisher(self, pub):
        self.destroyed.append(pub)


def make_portal(sim=False):
    cfg = get_task("k1_pikachu_neck_check")
    p = object.__new__(brc.BoosterRobotPortal)
    p.cfg, p.robot = cfg, BoosterRobot(cfg.robot)
    p.logger = logging.getLogger("test_portal")
    p.exit_event, p.policy_run = mp.Event(), mp.RawValue("b", 0)
    p.robot_mode, p.robot_mode_time, p.is_running = None, None, True
    p.custom_reported, p.joint_ctrl_readers = False, 1
    p.timer = brc.CountTimer(cfg.booster.low_state_dt, use_sim_time=sim)   # sim False: the robot
    p.remoteControlService = FakeRC()
    p._init_synced_buffer()
    p._init_metrics()
    p._cleanup_done, p.inference_process, p.low_state_thread, p.low_cmd_process = False, None, None, None
    p.published = mp.Value("L", 0)
    p.publish_node, p._low_cmd_qos = FakeNode(p.published), None
    p.low_cmd_publisher = p.publish_node.create_publisher(None, "joint_ctrl", None)
    p.motor_cmd = [types.SimpleNamespace(q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, weight=0.0)
                   for _ in range(p.robot.num_joints)]
    p.low_cmd = types.SimpleNamespace(motor_cmd=p.motor_cmd)
    p.client = FakeK1(p)
    buf = p._state_buf
    buf[0]["joint_pos"][:] = 0.0
    p.synced_state.write(buf)
    return p


def wait_for(cond, timeout, what):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def stuck_run(self):
    """An inference process that stops stepping and ignores policy_run (as one did on 2026-10-18)."""
    while True:
        time.sleep(0.01)


def stuck_run_ignoring_sigterm(self):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    stuck_run(self)


ORIGINAL_POLICY_STEP = brc.BoosterRobotController.policy_step


def tilting_policy_step(self):
    """The policy's tilt stop after 20 steps: the tasks call controller.stop() inside the step."""
    targets = ORIGINAL_POLICY_STEP(self)
    if self._step_count >= 20:
        self.stop()
    return targets


def failing_policy_step(self):
    """An error inside the policy after 20 steps."""
    if self._step_count >= 20:
        raise RuntimeError("policy failed")
    return ORIGINAL_POLICY_STEP(self)


def stepping_then_stalled_run(self):
    """An inference process that steps for 1 s, then stops stepping but still ends when the portal ends the run."""
    end = time.time() + 1.0
    while time.time() < end:
        self.portal.metrics["policy_step"].mark()
        time.sleep(0.02)
    while self.portal.policy_run.value:
        time.sleep(0.01)


def start(sim=False):
    """A portal running in a thread, logs recorded; rclpy's SIGTERM handler (which only shuts ROS down) is mimicked
    so that the inference process inherits a SIGTERM that does not end it unless the deploy resets it. In a
    simulator, a thread ticks the sim clock as /low_state would, until exit (the /low_state handler stops then)."""
    logging.getLogger().setLevel(logging.INFO)
    rec = Records()
    logging.getLogger().addHandler(rec)
    signal.signal(signal.SIGTERM, lambda *args: None)
    p = make_portal(sim)
    if sim:
        def tick():
            while not p.exit_event.is_set():
                p.timer.tick_timer_if_sim()
                time.sleep(0.002)
        threading.Thread(target=tick, daemon=True).start()
    runner = threading.Thread(target=p.run, daemon=True)
    runner.start()
    has = lambda text: any(text in line for line in rec.lines)  # noqa: E731
    count = lambda text: sum(text in line for line in rec.lines)  # noqa: E731
    return p, runner, has, count


def enter_custom(p, has, count, n):
    p.remoteControlService.x = True
    wait_for(lambda: count("Custom mode started") == n, 5, f"CUSTOM number {n}")


def scenario_rearm():
    p, runner, has, count = start()
    rc, k1, node = p.remoteControlService, p.client, p.publish_node

    # 0. no /robot_states yet on the robot: X is refused without a mode change; then K1 reports DAMP at 2 Hz
    time.sleep(0.3)
    rc.x = True
    wait_for(lambda: has("no current /robot_states from K1"), 3, "refusal without a mode")
    assert k1.calls == [], k1.calls
    k1.mode = 0
    wait_for(lambda: p.robot_mode == 0 and has("K1 mode None -> 0"), 2, "mode from /robot_states")

    # 0b. no /joint_ctrl reader (booster-daemon restarting): the X is refused, and does not change the mode later
    p.low_cmd_publisher.count = 0
    rc.x = True
    wait_for(lambda: has("'/joint_ctrl' has 0 of the 1 readers"), 4, "refusal without a reader")
    p.low_cmd_publisher.count = node.readers = 2   # K1 and a recorder
    time.sleep(1.0)
    assert k1.calls == [], f"the refused X changes no mode later: {k1.calls}"

    # 1. X from DAMP: prepare pose, CUSTOM confirmed, then A starts the real neck-check policy in a forked process
    enter_custom(p, has, count, 1)
    assert k1.calls == [3], k1.calls
    rc.a = True
    wait_for(lambda: p.inference_process is not None and p.inference_process.is_alive(), 5, "inference process")
    n0 = p.published.value
    time.sleep(1.5)
    assert p.published.value > n0 + 40, "the policy publishes at 50 Hz"
    assert not has("the policy has not"), "no stall report while it steps"
    rc.x = True  # a stale X pressed during the policy must not restart a run by itself later
    first = p.inference_process

    # 2. the operator's L2 + Back during the policy: the policy ends by itself, a new writer, the deploy waits for X
    k1.mode = 0
    wait_for(lambda: has("stopping the policy, waiting for X again"), 3, "policy stop on DAMP")
    wait_for(lambda: p.inference_process is None, 5, "inference process ended")
    assert not has("did not stop") and first.exitcode == 0, f"a cooperative stop (exit code {first.exitcode})"
    wait_for(lambda: len(node.created) == 2, 2, "a new /joint_ctrl writer after the run")
    assert node.destroyed == [node.created[0]] and p.low_cmd_publisher is node.created[1]
    assert p.joint_ctrl_readers == 2, "the next X waits for the old writer's readers"
    assert not p.exit_event.is_set(), "the deploy keeps running"
    time.sleep(1.0)
    assert k1.calls == [3], f"no mode change and no restart by the stale X: {k1.calls}"

    # 3. the new writer has only the recorder: X is refused; with K1's reader, X again from DAMP, and an A pressed
    # before the prompt is dropped; then L2 + Back before A
    p.low_cmd_publisher.count = 1
    rc.x = True
    wait_for(lambda: has("'/joint_ctrl' has 1 of the 2 readers"), 4, "refusal with the recorder only")
    assert k1.calls == [3], k1.calls
    p.low_cmd_publisher.count = 2
    rc.a = True
    enter_custom(p, has, count, 2)
    time.sleep(1.0)
    assert p.inference_process is None, "the A pressed before the prompt did not start the policy"
    k1.mode = 0
    wait_for(lambda: has("before A; waiting for X again"), 3, "return before A")

    # 4. K1 refuses CUSTOM (low battery): the deploy says so and waits for X again; CUSTOM reported late is called out
    k1.accept = False
    rc.x = True
    wait_for(lambda: has("stayed in mode 0 after X"), 6, "refused CUSTOM")
    assert k1.calls == [3, 3, 3], k1.calls
    k1.mode = 3
    wait_for(lambda: has("K1 is in CUSTOM while the deploy waits for X"), 2, "late CUSTOM warning")
    k1.mode, k1.accept = 0, True
    time.sleep(0.6)

    # 5. /robot_states stops before A: reported, and A is ignored; once it comes again A starts a second run; it
    # stops during the run: reported, no mode change
    enter_custom(p, has, count, 3)
    k1.sending = False
    wait_for(lambda: count("/robot_states stopped coming") == 1, 3, "stale /robot_states report before A")
    rc.a = True
    wait_for(lambda: has("A ignored: no current /robot_states"), 2, "A ignored without a mode")
    assert p.inference_process is None
    k1.sending = True
    time.sleep(0.6)
    rc.a = True
    wait_for(lambda: p.inference_process is not None and p.inference_process.is_alive(), 5, "second run")
    k1.sending = False
    wait_for(lambda: count("/robot_states stopped coming") == 2, 3, "stale /robot_states report in the run")
    assert k1.calls == [3, 3, 3, 3], "no mode change on stale /robot_states"
    k1.sending, k1.mode = True, 0
    wait_for(lambda: p.inference_process is None, 6, "second run ended")

    # 6. exit (exit_event, which SIGINT sets) while waiting for X: the deploy ends without changing K1's mode
    time.sleep(0.5)
    p.exit_event.set()
    runner.join(timeout=5)
    assert not runner.is_alive(), "run() returns on exit"
    assert k1.calls == [3, 3, 3, 3], k1.calls
    assert has("Exiting controller; K1 stays in mode 0")
    p.cleanup()
    print("scenario rearm passed; ChangeMode calls:", k1.calls, "writers created:", len(node.created))


def scenario_stuck(ignore_sigterm):
    """A stuck inference process: reported as not started, then L2 + Back ends it by force and the deploy exits."""
    brc.BoosterRobotController.run = stuck_run_ignoring_sigterm if ignore_sigterm else stuck_run
    p, runner, has, count = start()
    rc, k1 = p.remoteControlService, p.client
    k1.mode = 0
    time.sleep(0.6)
    enter_custom(p, has, count, 1)
    rc.a = True
    wait_for(lambda: p.inference_process is not None and p.inference_process.is_alive(), 5, "stuck run")
    wait_for(lambda: has("the policy has not started for 5 s"), 7, "start report")
    assert k1.calls == [3], "a stall changes no mode"
    k1.mode = 0
    wait_for(lambda: has("stopped by force; exiting"), 15, "forced stop and exit")   # 4 s + 1 s + 1 s, and load
    assert has("did not stop, terminate")
    assert has("did not stop, kill") == ignore_sigterm, "kill only when terminate did not end it"
    runner.join(timeout=5)
    assert not runner.is_alive() and k1.calls == [3], k1.calls
    p.cleanup()
    print(f"scenario stuck (ignore SIGTERM {ignore_sigterm}) passed; ChangeMode calls:", k1.calls)


def scenario_sigint():
    """The deploy's own SIGINT handler during the policy, sent as pkill sends it to the portal and to the inference
    process, while the portal's main thread holds exit_event's lock (as inside is_set()): the run ends by itself, the
    deploy ends without changing K1's mode, and the lock is left free."""
    p, runner, has, count = start()
    signal.signal(signal.SIGINT, p._on_sigint)
    rc, k1 = p.remoteControlService, p.client
    k1.mode = 0
    time.sleep(0.6)
    enter_custom(p, has, count, 1)
    rc.a = True
    wait_for(lambda: p.inference_process is not None and p.inference_process.is_alive(), 5, "policy")
    time.sleep(1.0)
    first = p.inference_process
    with p.exit_event._cond:
        os.kill(first.pid, signal.SIGINT)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.2)   # the handler has run inside the lock
        assert p.policy_run.value == 0
    wait_for(p.exit_event.is_set, 2, "exit_event once the lock is released")
    runner.join(timeout=8)
    assert not runner.is_alive() and k1.calls == [3], k1.calls
    p.cleanup()
    assert first.exitcode == 0, f"the run ended by itself (exit code {first.exitcode})"
    assert p.exit_event._cond.acquire(timeout=1), "exit_event's lock is free"
    p.exit_event._cond.release()
    print("scenario sigint passed; ChangeMode calls:", k1.calls)


def scenario_stall():
    """A policy that stepped and then stops stepping is reported as such; L2 + Back still ends it."""
    brc.BoosterRobotController.run = stepping_then_stalled_run
    p, runner, has, count = start()
    rc, k1 = p.remoteControlService, p.client
    k1.mode = 0
    time.sleep(0.6)
    enter_custom(p, has, count, 1)
    rc.a = True
    wait_for(lambda: has("the policy has not stepped for 2 s"), 9, "stall report")
    assert not has("has not started") and k1.calls == [3], k1.calls
    k1.mode = 0
    wait_for(lambda: p.inference_process is None, 6, "run ended by the portal")
    assert not has("did not stop") and not p.exit_event.is_set()
    p.exit_event.set()
    runner.join(timeout=5)
    assert not runner.is_alive() and k1.calls == [3], k1.calls
    p.cleanup()
    print("scenario stall passed; ChangeMode calls:", k1.calls)


def scenario_sim():
    """In a simulator (use_sim_time): without /robot_states, X and A go on as before; /robot_states that do not
    follow ChangeMode (DAMP throughout) do not stop the policy until CUSTOM has been reported and left."""
    p, runner, has, count = start(sim=True)
    rc, k1 = p.remoteControlService, p.client
    k1.sending = False
    enter_custom(p, has, count, 1)
    rc.a = True
    wait_for(lambda: p.inference_process is not None and p.inference_process.is_alive(), 5, "policy without a mode")
    k1.accept, k1.mode, k1.sending = False, 0, True
    time.sleep(1.5)
    assert p.inference_process.is_alive() and not has("K1 left CUSTOM"), "DAMP never left does not stop it"
    k1.mode = 3
    time.sleep(0.8)
    k1.mode = 0
    wait_for(lambda: has("stopping the policy, waiting for X again"), 3, "stop after CUSTOM was left")
    wait_for(lambda: p.inference_process is None, 6, "run ended")
    enter_custom(p, has, count, 2)
    rc.a = True
    wait_for(lambda: p.inference_process is not None and p.inference_process.is_alive(), 5, "policy in DAMP reports")
    time.sleep(1.0)
    assert p.inference_process.is_alive()
    p.exit_event.set()
    runner.join(timeout=8)
    assert not runner.is_alive() and k1.calls == [3, 3], k1.calls
    p.cleanup()
    print("scenario sim passed; ChangeMode calls:", k1.calls)


def scenario_policy_ends(step):
    """A run that ends by itself (the policy's tilt stop, an error in the policy) ends the deploy instead of waiting
    for X, and leaves K1 in CUSTOM holding the last command."""
    brc.BoosterRobotController.policy_step = step
    p, runner, has, count = start()
    rc, k1 = p.remoteControlService, p.client
    k1.mode = 0
    time.sleep(0.6)
    enter_custom(p, has, count, 1)
    rc.a = True
    wait_for(lambda: p.inference_process is not None, 5, "policy")
    first = p.inference_process
    runner.join(timeout=10)
    assert not runner.is_alive() and k1.calls == [3], k1.calls
    assert not has("waiting for X again"), "the deploy does not wait for X"
    p.cleanup()
    expected = 0 if step is tilting_policy_step else 1
    assert first.exitcode == expected, (first.exitcode, expected)
    print(f"scenario {step.__name__} passed; ChangeMode calls:", k1.calls)


def scenario_sim_exit_in_move():
    """In a simulator, an exit during the move to the prepare pose (the sim clock stops with /low_state) still ends
    the deploy, without changing K1's mode."""
    p, runner, has, count = start(sim=True)
    rc, k1 = p.remoteControlService, p.client
    k1.sending = False
    rc.x = True
    wait_for(lambda: has("Subscriber found"), 3, "the move")
    time.sleep(0.2)
    p.exit_event.set()
    runner.join(timeout=5)
    assert not runner.is_alive() and k1.calls == [3], k1.calls
    assert not has("Custom mode started")
    p.cleanup()
    print("scenario sim exit in move passed; ChangeMode calls:", k1.calls)


def scenario_fork_fails():
    """An exception in the loop (here the fork of the inference process) ends the deploy without changing K1's
    mode: K1 holds the last command, and the exit says so."""
    errors = []
    threading.excepthook = lambda args: errors.append(args.exc_value)

    def no_fork(*args, **kwargs):
        raise OSError(12, "Cannot allocate memory")

    brc.mp.Process = no_fork
    p, runner, has, count = start()
    rc, k1 = p.remoteControlService, p.client
    k1.mode = 0
    time.sleep(0.6)
    enter_custom(p, has, count, 1)
    rc.a = True
    runner.join(timeout=5)
    assert not runner.is_alive() and k1.calls == [3], k1.calls
    assert len(errors) == 1 and isinstance(errors[0], OSError), errors
    assert has("Exiting controller without changing K1's mode (mode 3)"), "the exit tells the operator"
    p.cleanup()
    print("scenario fork fails passed; ChangeMode calls:", k1.calls)


def scenario_phase_trace():
    """A task that traces the motion phase from the inference process exits after one run instead of waiting for X."""
    from booster_deploy.utils import motion_trace
    os.environ["BOOSTER_MOTION_PHASE_MANIFEST"] = "/tmp/manifest.json"
    motion_trace.MotionTrace.from_environment = classmethod(lambda cls, controller: None)   # the neck task has none
    p, runner, has, count = start()
    rc, k1 = p.remoteControlService, p.client
    k1.mode = 0
    time.sleep(0.6)
    enter_custom(p, has, count, 1)
    rc.a = True
    wait_for(lambda: p.inference_process is not None and p.inference_process.is_alive(), 5, "traced run")
    time.sleep(1.0)
    first = p.inference_process
    k1.mode = 0
    wait_for(lambda: has("the deploy exits instead of waiting for X"), 6, "exit after one traced run")
    runner.join(timeout=5)
    assert not runner.is_alive() and first.exitcode == 0 and k1.calls == [3], (first.exitcode, k1.calls)
    p.cleanup()
    print("scenario phase trace passed; ChangeMode calls:", k1.calls)


SCENARIOS = {"rearm": scenario_rearm, "stuck": lambda: scenario_stuck(False),
             "stuck_ignoring_sigterm": lambda: scenario_stuck(True), "sigint": scenario_sigint,
             "stall": scenario_stall, "sim": scenario_sim, "sim_exit_in_move": scenario_sim_exit_in_move,
             "tilt_stop": lambda: scenario_policy_ends(tilting_policy_step),
             "policy_error": lambda: scenario_policy_ends(failing_policy_step), "fork_fails": scenario_fork_fails,
             "phase_trace": scenario_phase_trace}


def passes(name):
    """A scenario in its own process; one that hangs (as a SIGINT handler blocked on its own lock) fails."""
    try:
        return subprocess.run([sys.executable, "-W", "ignore", __file__, name], timeout=120).returncode == 0
    except subprocess.TimeoutExpired:
        print(f"scenario {name} timed out")
        return False


def main():
    if len(sys.argv) > 1:
        SCENARIOS[sys.argv[1]]()
        return 0
    failed = [name for name in SCENARIOS if not passes(name)]
    print("\nFAILED: " + ", ".join(failed) if failed else "\nALL SCENARIOS PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
