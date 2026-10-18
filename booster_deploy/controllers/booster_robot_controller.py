from __future__ import annotations
import logging
import os
import signal
import time
import threading
import multiprocessing as mp
from multiprocessing import synchronize

import numpy as np
import torch

import rclpy
from rclpy.executors import SingleThreadedExecutor, ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from booster_interface.msg import LowState, LowCmd, MotorCmd, RobotStatesMsg

from booster_robotics_sdk_python import (  # type: ignore
    B1LocoClient,
    RobotMode,
)

from .controller_cfg import ControllerCfg
from .base_controller import BaseController, BoosterRobot
from ..utils.synced_array import SyncedArray
from ..utils.metrics import SyncedMetrics
from ..utils.isaaclab import math as lab_math
from ..utils.remote_control_service import RemoteControlService


logger = logging.getLogger("booster_deploy")
logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")

MODE_CUSTOM = 3           # /robot_states current_mode in CUSTOM (0 DAMP, 1 PREP)
CUSTOM_CONFIRM_S = 2.0    # after the move to the prepare pose, how long to wait for K1 to report CUSTOM
POLICY_STALL_S = 2.0      # a running policy that has not stepped for this long is reported
POLICY_START_S = 5.0      # ... and one that has not made its first step this long after A (model loading)
ROBOT_STATES_STALE_S = 1.5  # /robot_states comes at 2 Hz; a mode older than this is not known any more
POLICY_JOIN_S = 4.0       # how long a stopped policy gets to end by itself (MotionTrace waits up to 2 s to close)
READERS_WAIT_S = 2.0      # how long an X waits for the /joint_ctrl readers before it is refused


class CountTimer:
    def __init__(self, dt: float = 0.002, use_sim_time: bool = False):
        self.dt = dt
        # Use multiprocessing.Value for inter-process communication
        self.counter = mp.Value('L', 0)
        self.use_sim_time = use_sim_time

    def tick_timer_if_sim(self):
        if self.use_sim_time:
            with self.counter.get_lock():
                self.counter.value += 1

    def get_time(self):
        if self.use_sim_time:
            with self.counter.get_lock():
                return self.counter.value * self.dt
        else:
            return time.perf_counter()


class BoosterRobotPortal:
    synced_state: SyncedArray
    synced_command: SyncedArray
    synced_action: SyncedArray
    exit_event: synchronize.Event

    def __init__(self, cfg: ControllerCfg, use_sim_time: bool = False) -> None:
        self.cfg = cfg

        self.robot = BoosterRobot(cfg.robot)

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        if not rclpy.ok():
            rclpy.init()
        self.remoteControlService = RemoteControlService()
        # Use multiprocessing.Event for inter-process communication
        self.exit_event = mp.Event()
        # A shared byte, 1 while the inference process should run; 0 ends the run (and the deploy waits for X again)
        # without exiting. Not an mp.Event: the inference process checks it every step, and one killed while
        # holding an Event's lock would leave the portal blocked on that lock.
        self.policy_run = mp.RawValue("b", 0)
        # K1's mode from /robot_states (2 Hz); None until the first message (and in simulators without the topic).
        self.robot_mode: int | None = None
        self.robot_mode_time: float | None = None   # time.monotonic() of the latest /robot_states
        self.custom_reported = False                # K1 reported CUSTOM since the latest X
        self.joint_ctrl_readers = 1                 # /joint_ctrl readers an X waits for (more with a recorder)
        self.is_running = True
        self.timer = CountTimer(
            self.cfg.booster.low_state_dt, use_sim_time=use_sim_time)

        # Register signal handler
        signal.signal(signal.SIGINT, self._on_sigint)

        self._init_synced_buffer()
        self._init_metrics()

        self._cleanup_done = False
        self.inference_process = None  # Inference process reference
        self.low_cmd_publisher: rclpy.publisher.Publisher = None
        self.low_state_thread = None
        self.low_cmd_process: mp.Process | None = None

        # Initialize communication. Callbacks may start immediately and
        # reference `is_running` and `exit_event`, so ensure those are set.
        self._init_communication()

    def _on_sigint(self, sig, frame):
        """Ctrl+C, or pkill -INT on the deploy, which reaches the forked inference process as well.

        In the inference process it only ends the run: that process exits right after, and a thread left there to
        set exit_event could die holding the Event's lock, which it shares with the portal. In the portal it runs in
        the main thread between two of its steps, maybe inside exit_event.is_set() holding that lock (not
        reentrant); so it writes the run flag and hands exit_event.set() to a thread, which takes the lock once the
        main thread lets it go. The message comes last and may fail: Ctrl+C in the terminal also stops the tee that
        reads the deploy's output, and a print() interrupted inside another print() raises."""
        self.policy_run.value = 0
        if mp.current_process().name != "MainProcess":
            return
        threading.Thread(target=self.exit_event.set, daemon=True).start()
        try:
            os.write(2, b"\nKeyboard interrupt received. Shutting down...\n")
        except OSError:
            pass

    def _init_synced_buffer(self):
        action_dtype = np.dtype(
            [
                ("dof_target", float, (self.robot.num_joints,)),
                ("stiffness", float, (self.robot.num_joints,)),
                ("damping", float, (self.robot.num_joints,)),
            ]
        )
        self.synced_action = SyncedArray(
            "action",
            shape=(1,),
            dtype=action_dtype,
        )
        self._action_buf = np.ndarray((1,), dtype=action_dtype)

        state_dtype = np.dtype(
            [
                ("root_rpy_w", float, (3,)),
                ("root_ang_vel_b", float, (3,)),
                ("root_pos_w", float, (3,)),
                ("root_lin_vel_w", float, (3,)),
                ("joint_pos", float, (self.robot.num_joints,)),
                ("joint_vel", float, (self.robot.num_joints,)),
                ("feedback_torque", float, (self.robot.num_joints,)),
            ]
        )
        self.synced_state = SyncedArray(
            "state",
            shape=(1,),
            dtype=state_dtype
        )
        self._state_buf = np.zeros((1,), dtype=state_dtype)

        command_dtype = np.dtype(
            [
                ("vx", float),
                ("vy", float),
                ("vyaw", float),
            ]
        )
        self.synced_command = SyncedArray(
            "command",
            shape=(1,),
            dtype=command_dtype,
        )

    def _init_metrics(self):
        # initialize cross-process synced metrics
        max_events = self.cfg.booster.metrics_max_events
        self.metrics = {
            "low_state_handler": SyncedMetrics(
                "low_state_handler", max_events=max_events
            ),
            "policy_step": SyncedMetrics(
                "policy_step", max_events=max_events
            ),
        }

    def _init_communication(self) -> None:
        try:
            self.client = B1LocoClient()
            self.create_low_cmd_publisher("booster_deploy_low_cmd_pub")
            self._start_low_state_subscription()
            self.client.Init()
        except Exception as e:
            self.logger.error(f"Failed to initialize communication: {e}")
            raise

    def _start_low_state_subscription(self) -> None:
        """Start ROS 2 subscription loop on a dedicated thread.

        The subscription is run on a dedicated thread and spins a
        SingleThreadedExecutor for the `/low_state` topic.
        """

        def low_state_service_executor():
            self.logger.info("Low state subscription started")
            low_state_node = rclpy.create_node("booster_deploy_low_state_sub")
            low_state_node.create_subscription(
                LowState,
                "/low_state",
                self._low_state_handler,
                QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                    history=HistoryPolicy.KEEP_LAST,
                ),
            )
            # K1 publishes /robot_states reliable and transient local, so the last mode arrives at once.
            low_state_node.create_subscription(
                RobotStatesMsg,
                "/robot_states",
                self._robot_states_handler,
                QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                    history=HistoryPolicy.KEEP_LAST,
                ),
            )

            executor = SingleThreadedExecutor()
            executor.add_node(low_state_node)

            try:
                # loop: check exit_event and rclpy.ok()
                while rclpy.ok() and not self.exit_event.is_set():
                    executor.spin_once(timeout_sec=0.1)
            except ExternalShutdownException:
                pass
            except Exception as exc:
                # Suppress RCLError if we are shutting down
                is_rcl_error = "RCLError" in type(exc).__name__
                is_shutting_down = self.exit_event.is_set() or not rclpy.ok()

                if is_rcl_error and is_shutting_down:
                    pass
                else:
                    self.logger.error(
                        "Low state subscription executor stopped: %s",
                        exc,
                        exc_info=True
                    )
            finally:
                executor.shutdown()
                low_state_node.destroy_node()
            self.logger.info("Low state subscription stopped")

        self.low_state_thread = threading.Thread(
            target=low_state_service_executor,
            name="low_state_executor",
            daemon=True,
        )
        self.low_state_thread.start()

    def _robot_states_handler(self, msg: RobotStatesMsg):
        mode = int(msg.current_mode)
        if mode != self.robot_mode:
            self.logger.info(f"K1 mode {self.robot_mode} -> {mode}")
        self.robot_mode, self.robot_mode_time = mode, time.monotonic()
        if mode == MODE_CUSTOM:
            self.custom_reported = True

    def _fresh_mode(self) -> int | None:
        """K1's mode, or None when /robot_states never came or stopped coming (older than ROBOT_STATES_STALE_S)."""
        if self.robot_mode_time is None or time.monotonic() - self.robot_mode_time > ROBOT_STATES_STALE_S:
            return None
        return self.robot_mode

    def _mode_stale(self) -> bool:
        """/robot_states came once and has stopped: the deploy can no longer notice L2 + Back."""
        return self.robot_mode_time is not None and self._fresh_mode() is None

    def _left_custom(self) -> bool:
        """K1 reports a mode other than CUSTOM after it reported CUSTOM since the latest X, as after the operator's
        L2 + Back. On the robot, X has already waited for that report; a simulator whose /robot_states does not
        follow ChangeMode never leaves. K1's protections can drop joints without changing the mode (2026-10-18), so
        this does not see those; booster_experiments' k1_motor_diag reports them."""
        mode = self._fresh_mode()
        return self.custom_reported and mode is not None and mode != MODE_CUSTOM

    def _low_state_handler(self, low_state_msg: LowState):
        self.metrics["low_state_handler"].mark()
        try:
            if not self.is_running or self.exit_event.is_set():
                return

            # simulator tick
            self.timer.tick_timer_if_sim()

            # collect state data
            rpy = np.array(low_state_msg.imu_state.rpy, dtype=np.float32)
            gyro = np.array(low_state_msg.imu_state.gyro, dtype=np.float32)
            dof_pos = np.zeros(self.robot.num_joints, dtype=np.float32)
            dof_vel = np.zeros(self.robot.num_joints, dtype=np.float32)
            fb_torque = np.zeros(self.robot.num_joints, dtype=np.float32)

            for i, motor in enumerate(low_state_msg.motor_state_serial):
                dof_pos[i] = motor.q
                dof_vel[i] = motor.dq
                fb_torque[i] = motor.tau_est

            self._state_buf[0]["root_rpy_w"][:] = rpy
            self._state_buf[0]["root_ang_vel_b"][:] = gyro
            self._state_buf[0]["root_pos_w"][:] = np.zeros(
                3, dtype=np.float32
            )
            self._state_buf[0]["root_lin_vel_w"][:] = np.zeros(
                3, dtype=np.float32
            )
            self._state_buf[0]["joint_pos"][:] = dof_pos
            self._state_buf[0]["joint_vel"][:] = dof_vel
            self._state_buf[0]["feedback_torque"][:] = fb_torque
            self.synced_state.write(self._state_buf)

            # update velocity commands to synced_command
            cmd = np.zeros((1,), dtype=self.synced_command.dtype)
            cmd[0]["vx"] = self.remoteControlService.get_vx_cmd()
            cmd[0]["vy"] = self.remoteControlService.get_vy_cmd()
            cmd[0]["vyaw"] = self.remoteControlService.get_vyaw_cmd()
            self.synced_command.write(cmd)

        except Exception as e:
            self.logger.error(f"Error in _low_state_handler: {e}")
            self.running = False
            self.exit_event.set()

    def create_low_cmd_publisher(self, name):
        self.publish_node = rclpy.create_node(name)
        self._low_cmd_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST
        )
        publisher = self.publish_node.create_publisher(LowCmd, "joint_ctrl", self._low_cmd_qos)
        self.low_cmd_publisher = publisher

        # construct low_cmd struct
        self.low_cmd = LowCmd()  # type: ignore
        self.low_cmd.cmd_type = LowCmd.CMD_TYPE_SERIAL   # type: ignore
        motor_cmd_buf = [
            MotorCmd() for _ in range(self.robot.num_joints)
        ]  # type: ignore
        for i in range(self.robot.num_joints):
            motor_cmd_buf[i].q = 0.0
            motor_cmd_buf[i].dq = 0.0
            motor_cmd_buf[i].tau = 0.0
            motor_cmd_buf[i].kp = 0.0
            motor_cmd_buf[i].kd = 0.0
            motor_cmd_buf[i].weight = 0.0
        self.low_cmd.motor_cmd.extend(motor_cmd_buf)
        self.motor_cmd = self.low_cmd.motor_cmd

        return publisher

    def _renew_low_cmd_publisher(self) -> None:
        """Give the portal a new /joint_ctrl writer after a policy run.

        The forked inference process published on its copy of the writer and moved that copy's sequence numbers on,
        while the portal's copy kept the old ones; readers drop samples numbered at or below what they already
        received from a writer, so K1 would drop the portal's next commands. A new writer starts its own numbers.
        The next X waits until the new writer has as many readers as the old one: a recorder on /joint_ctrl can
        match it before K1 does.
        """
        self.joint_ctrl_readers = max(1, self.low_cmd_publisher.get_subscription_count())
        self.publish_node.destroy_publisher(self.low_cmd_publisher)
        self.low_cmd_publisher = self.publish_node.create_publisher(LowCmd, "joint_ctrl", self._low_cmd_qos)

    def start_custom_mode_conditionally(self) -> bool | None:
        """Wait for X, move to the prepare pose and confirm CUSTOM.

        True once K1 is in CUSTOM on the prepare pose, False on exit, None when the X is refused: the caller waits
        for X again. X is refused on the robot without a current /robot_states, when /joint_ctrl does not get its
        readers within READERS_WAIT_S, and when K1 does not enter CUSTOM (K1 refuses it on a low battery). X works
        from DAMP as well as from PREP; from DAMP the joints move from where they hang.
        """
        # Drop X and A presses latched while the previous run was going, so that only a new X starts this one.
        self.remoteControlService.start_custom_mode()
        self.remoteControlService.start_rl_gait()
        print(f"{self.remoteControlService.get_custom_mode_operation_hint()}")
        warned = False
        while not self.exit_event.is_set():
            if self.remoteControlService.start_custom_mode():
                break
            if self._fresh_mode() == MODE_CUSTOM and not warned:
                warned = True
                self.logger.warning("K1 is in CUSTOM while the deploy waits for X (it entered CUSTOM late or was "
                                    "left there, with nothing commanding it); press L2 + Back, then X")
            time.sleep(0.1)

        if self.exit_event.is_set():
            return False

        if self._fresh_mode() is None and not self.timer.use_sim_time:
            # Without K1's mode the deploy can neither confirm CUSTOM nor notice L2 + Back.
            self.logger.warning("no current /robot_states from K1, so CUSTOM cannot be confirmed; press X again")
            return None

        # Wait for the readers only briefly, so that an X never changes the mode later by itself (K1's reader is
        # gone while booster-daemon restarts).
        deadline = time.monotonic() + READERS_WAIT_S
        while rclpy.ok() and (readers := self.low_cmd_publisher.get_subscription_count()) < self.joint_ctrl_readers:
            if self.exit_event.is_set():
                return False
            if time.monotonic() > deadline:
                self.logger.warning(f"'/joint_ctrl' has {readers} of the {self.joint_ctrl_readers} readers it had "
                                    "(K1's booster-daemon down, or a recorder or k1-motor-diag stopped); press X "
                                    "again, or restart the deploy if one of them was stopped for good")
                return None
            self.logger.info("Waiting for '/joint_ctrl' subscriber, retry in 0.5s")
            time.sleep(0.5)
        if self.exit_event.is_set():
            return False

        self.logger.info("Subscriber found, starting control loop")
        self.custom_reported = False

        prepare_state = self.robot.cfg.prepare_state
        init_joint_pos = self.synced_state.read()[0]['joint_pos']
        for i in range(self.robot.num_joints):
            self.motor_cmd[i].q = init_joint_pos[i]
            self.motor_cmd[i].kp = float(prepare_state.stiffness[i])
            self.motor_cmd[i].kd = float(prepare_state.damping[i])

        self.low_cmd_publisher.publish(self.low_cmd)
        time.sleep(0.1)

        # change to custom mode
        self.client.ChangeMode(RobotMode.kCustom)
        # for i in range(20):  # try multiple times to make sure mode is changed
        #     self.client.ChangeMode(RobotMode.kCustom)
        #     time.sleep(0.5)
        #     if (mode:= self.client.GetStatus().current_mode) == RobotMode.kCustom:
        #         break
        # else:
        #     self.logger.error("Failed to switch to custom mode")
        #     return False

        trans = np.linspace(init_joint_pos, prepare_state.joint_pos, num=500)
        start_time = self.timer.get_time()
        for i in range(500):
            for j in range(self.robot.num_joints):
                self.motor_cmd[j].q = trans[i][j]
            self.low_cmd_publisher.publish(self.low_cmd)
            while self.timer.get_time() < start_time + (i + 1) * 0.002:
                # On exit the /low_state handler stops, and with it a simulator's clock
                if self.exit_event.is_set():
                    return False
                time.sleep(0.0002)

        # On the robot, wait for K1 to report CUSTOM (simulators may have no /robot_states)
        deadline = time.monotonic() + CUSTOM_CONFIRM_S
        while not self.timer.use_sim_time and self._fresh_mode() != MODE_CUSTOM:
            if self.exit_event.is_set():
                return False
            if time.monotonic() > deadline:
                if (mode := self._fresh_mode()) is None:
                    self.logger.warning("/robot_states stopped coming after X, so CUSTOM cannot be confirmed (K1 "
                                        "may hold the prepare pose in CUSTOM); press L2 + Back. X works again once "
                                        "/robot_states comes")
                else:
                    self.logger.warning(f"K1 stayed in mode {mode} after X; press X again")
                return None
            self.low_cmd_publisher.publish(self.low_cmd)
            time.sleep(0.02)
        self.logger.info("Custom mode started, initialized with prepare pose")
        return True

    def start_rl_gait_conditionally(self) -> bool | None:
        """Wait for A on the prepare pose and spawn the inference process.

        True once the policy runs, False on exit, None when K1 leaves CUSTOM before A (the operator's L2 + Back): the
        caller waits for X again.
        """
        # Only an A pressed from here on starts the policy: drop one pressed while waiting for X or during the move.
        self.remoteControlService.start_rl_gait()
        print(f"{self.remoteControlService.get_rl_gait_operation_hint()}")
        # Keep publishing the prepare pose until A, so that what K1 holds is the latest command rather than whatever
        # it does without commands (on 2026-10-18 it held the last one for minutes; on 2026-10-17 all joints dropped
        # 0.95 s after the last command while the right ankle shook, by a protection not yet identified).
        stale_reported = False
        while not self.exit_event.is_set():
            if self._left_custom():
                self.logger.info(f"K1 left CUSTOM (mode {self.robot_mode}) before A; waiting for X again")
                return None
            if self.remoteControlService.start_rl_gait():
                # On the robot, a policy started without K1's mode could not be stopped by L2 + Back.
                if self.timer.use_sim_time or self._fresh_mode() == MODE_CUSTOM:
                    break
                self.logger.warning("A ignored: no current /robot_states from K1, so the deploy could not notice "
                                    "L2 + Back")
            if self._mode_stale() and not stale_reported:
                stale_reported = True
                self.logger.error("/robot_states stopped coming: the deploy cannot notice L2 + Back. Press L2 + "
                                  "Back, then stop the deploy")
            self.low_cmd_publisher.publish(self.low_cmd)
            time.sleep(0.02)

        if self.exit_event.is_set():
            return False

        # The previous run's process has ended (a forced stop ends the deploy instead), so the flag is set again.
        self.policy_run.value = 1
        # start inference process (separate process)
        self.inference_process = mp.Process(
            target=BoosterRobotPortal.inference_process_func,
            args=(
                self.cfg,
                self,
            ),
            daemon=True,
        )
        self.inference_process.start()
        self.logger.info("Inference process started")

        print(f"{self.remoteControlService.get_operation_hint()}")
        return True

    def cleanup(self) -> None:
        """Clean up resources (idempotent)."""
        if self._cleanup_done:
            return
        self._cleanup_done = True

        self.logger.info("Doing cleanup...")

        # stop threads and processes
        self.is_running = False
        self.policy_run.value = 0
        self.exit_event.set()

        # wait for inference process
        if (
            self.inference_process is not None
            and self.inference_process.is_alive()
        ):
            self.logger.info("Waiting for inference process...")
            self.inference_process.join(timeout=2.0)
            if self.inference_process.is_alive():
                self.logger.warning(
                    "Inference process did not stop, terminating...")
                self.inference_process.terminate()
                self.inference_process.join(timeout=1.0)

        # close communications
        try:
            self.remoteControlService.close()
        except Exception as e:
            self.logger.error(f"Error closing remote control: {e}")

        if self.low_cmd_process is not None and self.low_cmd_process.is_alive():
            self.logger.info("Waiting for low cmd publisher process...")
            self.low_cmd_process.join(timeout=2.0)
            if self.low_cmd_process.is_alive():
                self.logger.warning(
                    "Low cmd publisher process did not stop, terminating...")
                self.low_cmd_process.terminate()
                self.low_cmd_process.join(timeout=1.0)

        try:
            thread = self.low_state_thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

        except Exception as e:
            self.logger.error(f"Error waiting for low state thread: {e}")

        if rclpy.ok():
            rclpy.shutdown()

        self.logger.info("Cleanup complete")

        # Print synced metrics summary to stdout
        for name, metric in self.metrics.items():
            stats = metric.compute()
            print(
                f"METRICS {name}: count={stats['count']}, "
                f"freq={stats['freq_hz']:.3f}Hz, "
                f"mean_period={stats['mean_period_s']}, "
                f"min={stats['min_period_s']}, max={stats['max_period_s']}"
            )

    def run(self):
        """Main loop: X -> prepare pose -> A -> policy, back to X whenever K1 leaves CUSTOM. The deploy never
        switches K1 to DAMP, also not on exit: the operator does, with L2 + Back."""

        print("Initialization complete.")

        # X -> prepare pose -> A -> policy, and back to X whenever K1 leaves CUSTOM (the operator's L2 + Back, or
        # anything else that changes K1's mode), so that a run is restarted from the controller without restarting
        # the deploy. The tilt stop of a policy still ends the deploy; on the floor it can come before K1's report
        # of an L2 + Back (2 Hz), and then the deploy is started again.
        try:
            while not self.exit_event.is_set():
                entered = self.start_custom_mode_conditionally()
                if entered is None:
                    continue
                if not entered:
                    print("Custom mode initialization cancelled.")
                    break
                started = self.start_rl_gait_conditionally()
                if started is None:
                    continue
                if not started:
                    print("RL gait initialization cancelled.")
                    break
                if not self._monitor_policy():
                    break
                if os.environ.get("BOOSTER_MOTION_PHASE_MANIFEST"):
                    # The phase trace publishes from the inference process, on a writer it made in its forked copy
                    # of the portal's DDS participant; a writer the portal makes now could get the same identity.
                    self.logger.info("this task traces the motion phase from the inference process; the deploy "
                                     "exits instead of waiting for X. Start it again for another run")
                    break
                self._renew_low_cmd_publisher()
        finally:
            # Exit without changing K1's mode, also when the loop raised (a fork, a writer, a publish): in CUSTOM,
            # K1 holds the last command until the operator's L2 + Back. A DAMP from the deploy would drop the robot
            # on the crane without the operator's say.
            self.policy_run.value = 0
            if (mode := self._fresh_mode()) is None or mode == MODE_CUSTOM:
                self.logger.warning(f"Exiting controller without changing K1's mode (mode {mode}): in CUSTOM K1 "
                                    "holds the last command. Press L2 + Back for DAMP")
            else:
                self.logger.info(f"Exiting controller; K1 stays in mode {mode}")

    def _monitor_policy(self) -> bool:
        """Watch the running policy (10 Hz). True when K1 left CUSTOM and the policy stopped (wait for X again),
        False on exit. A policy that stops stepping, and /robot_states that stops coming, are reported loudly;
        neither changes the mode (K1 holds the last command, the operator decides)."""
        first_steps = self.metrics["policy_step"].count()
        steps, stepped_at, stalled, stale_reported = first_steps, time.monotonic(), False, False
        while self.is_running and not self.exit_event.is_set():
            if self.inference_process is not None and not self.inference_process.is_alive():
                self.logger.error("Inference process died unexpectedly")
                self.is_running = False
                self.exit_event.set()
                return False
            if self._left_custom():
                self.logger.info(f"K1 left CUSTOM (mode {self.robot_mode}); stopping the policy, waiting for X again")
                return self._stop_policy()
            if self._mode_stale() and not stale_reported:
                stale_reported = True
                self.logger.error("/robot_states stopped coming: the deploy cannot notice L2 + Back. Press L2 + "
                                  "Back, then stop the deploy")
            now_steps = self.metrics["policy_step"].count()
            started = steps != first_steps or now_steps != first_steps
            limit = POLICY_STALL_S if started else POLICY_START_S
            if now_steps != steps:
                steps, stepped_at, stalled = now_steps, time.monotonic(), False
            elif not stalled and time.monotonic() - stepped_at > limit:
                stalled = True
                what = "stepped" if started else "started"
                self.logger.error(f"the policy has not {what} for {limit:.0f} s (inference process "
                                  f"{self.inference_process.pid}); K1 holds the last command. Press L2 + Back")
            time.sleep(0.1)
        return False

    def _stop_policy(self) -> bool:
        """End this policy run. True when the inference process ended by itself (wait for X again). One that has
        to be terminated or killed may die inside a publish holding state it shares with the portal's DDS
        participant (forked), so the deploy then exits (K1 is already out of CUSTOM) and is started again."""
        self.policy_run.value = 0
        process = self.inference_process
        if process is None:
            return True
        process.join(timeout=POLICY_JOIN_S)
        if not process.is_alive():
            self.inference_process = None
            return True
        for stop in (process.terminate, process.kill):
            if not process.is_alive():
                break
            self.logger.warning(f"Inference process did not stop, {stop.__name__}...")
            stop()
            process.join(timeout=1.0)
        if process.is_alive():
            self.logger.error(f"Inference process {process.pid} survived kill")
        self.logger.error("the inference process had to be stopped by force; exiting. Start the deploy again")
        self.is_running = False
        self.exit_event.set()
        return False

    def __enter__(self) -> BoosterRobotPortal:
        return self

    def __exit__(self, *args) -> None:
        self.cleanup()

    @staticmethod
    def inference_process_func(
        cfg: ControllerCfg,
        portal: BoosterRobotPortal,
    ) -> None:
        # rclpy.init() in the portal installed a SIGTERM handler that only shuts ROS down; the forked process
        # inherits it. Restore the default so that terminate() ends a stuck run.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        BoosterRobotController(cfg, portal).run()
        portal.logger.info("Inference process stopped.")


class BoosterRobotController(BaseController):
    '''Controller for Booster robots. Note that this controller runs in a
    separate process forked by BoosterRobotPortal.
    '''
    def __init__(self, cfg: ControllerCfg, portal: BoosterRobotPortal) -> None:
        super().__init__(cfg)
        self.portal = portal

    def update_vel_command(self):
        cmd = self.portal.synced_command.read()[0]

        self.vel_command.lin_vel_x = cmd["vx"] * self.vel_command.vx_max
        self.vel_command.lin_vel_y = cmd["vy"] * self.vel_command.vy_max
        self.vel_command.ang_vel_yaw = cmd["vyaw"] * self.vel_command.vyaw_max

    def update_state(self) -> None:
        state = self.portal.synced_state.read()[0]

        self.robot.data.joint_pos = torch.from_numpy(
            state["joint_pos"]).to(dtype=torch.float32).to(
                self.robot.data.device)
        self.robot.data.joint_vel = torch.from_numpy(
            state["joint_vel"]).to(dtype=torch.float32).to(
                self.robot.data.device)
        self.robot.data.feedback_torque = torch.from_numpy(
            state["feedback_torque"]).to(dtype=torch.float32).to(
                self.robot.data.device)
        self.robot.data.root_pos_w = torch.from_numpy(
            state["root_pos_w"]).to(dtype=torch.float32).to(
                self.robot.data.device)
        rpy_t = torch.from_numpy(state["root_rpy_w"]).to(
            dtype=torch.float32).to(self.robot.data.device)
        self.robot.data.root_quat_w = lab_math.quat_from_euler_xyz(
            *rpy_t
        ).squeeze()
        self.robot.data.root_lin_vel_b = lab_math.quat_apply_inverse(
            self.robot.data.root_quat_w,
            torch.from_numpy(
                state["root_lin_vel_w"]).to(dtype=torch.float32).to(
                    self.robot.data.device)
        )
        self.robot.data.root_ang_vel_b = torch.from_numpy(
            state["root_ang_vel_b"]).to(dtype=torch.float32).to(
                self.robot.data.device)

    def ctrl_step(self, dof_targets: torch.Tensor) -> None:
        for i in range(self.robot.num_joints):
            self.portal.motor_cmd[i].q = float(dof_targets[i].item())
            kp_val = float(self.robot.joint_stiffness[i].item())
            kd_val = float(self.robot.joint_damping[i].item())
            self.portal.motor_cmd[i].kp = kp_val
            self.portal.motor_cmd[i].kd = kd_val
        self.portal.low_cmd_publisher.publish(self.portal.low_cmd)

    def stop(self):
        super().stop()
        self.portal.exit_event.set()

    def run(self):
        from ..utils.motion_trace import MotionTrace

        trace = None
        try:
            trace = MotionTrace.from_environment(self)
            self.update_state()
            if self.vel_command is not None:
                self.update_vel_command()
            self.start()
            next_inference_time = self.portal.timer.get_time()
            # the portal ends a run (and, on exit, every run) through policy_run; no lock is taken here
            while self.is_running and self.portal.policy_run.value:
                if self.portal.timer.get_time() < next_inference_time:
                    time.sleep(0.0002)
                    continue
                next_inference_time += self.cfg.policy_dt

                state_read_ns = time.time_ns() if trace else 0
                self.update_state()
                if self.vel_command is not None:
                    self.update_vel_command()
                frame = self.policy.current_frame if trace else 0
                self.portal.metrics["policy_step"].mark()
                dof_targets = self.policy_step()
                publish_begin_ns = time.time_ns() if trace else 0
                self.ctrl_step(dof_targets)
                if trace:
                    trace.record(frame, state_read_ns, publish_begin_ns, time.time_ns())
        finally:
            # A run the portal ended through policy_run (K1 left CUSTOM, or the deploy exits) leaves exit_event to
            # the portal; a run that ended by itself (an error, the tilt stop) ends the deploy as before.
            if self.portal.policy_run.value:
                self.portal.exit_event.set()
            if trace:
                trace.close()
