"""Dependency-free phase logger of the deploy control loop.

booster_deploy runs it as booster_deploy/utils/motion_trace.py (opt-in: BOOSTER_MOTION_PHASE_MANIFEST); booster_experiments
keeps the same file as booster_experiments/runtime_trace.py for the PC-side analysis, and its tests check that the two
stay identical.

The control loop enqueues small dictionaries. JSON encoding, disk IO and ROS
publication run on a bounded background queue. All control timestamps use Unix
nanoseconds, not the logger's local timezone or the later bag receive timestamp.
"""

import hashlib
import json
import math
import os
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

TOPIC = "/experiment/motion_phase"


class PhaseMap:
    def __init__(self, manifest):
        self.manifest = manifest
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported motion phase manifest")
        self.frames = int(manifest["frame_count"])
        self.fps = float(manifest["fps"])
        self.segments = manifest["segments"]
        self.cycles = sum(s["kind"] == "cycle" for s in self.segments)
        end, cycle = 0, 0
        for segment in self.segments:
            start, stop = segment["start_frame"], segment["end_frame_exclusive"]
            if (
                start != end
                or not isinstance(start, int)
                or not isinstance(stop, int)
                or stop <= start
            ):
                raise ValueError(
                    "Segments must cover the clip contiguously, using integer frame bounds"
                )
            if segment["kind"] not in ("cycle", "hold"):
                raise ValueError("Segments must be cycle or hold")
            if segment["kind"] == "cycle":
                if segment["cycle_index"] != cycle:
                    raise ValueError("Cycle indices must start at zero and increase")
                cycle += 1
            end = stop
        if (
            end != self.frames
            or not math.isfinite(self.fps)
            or self.fps <= 0
            or not self.cycles
        ):
            raise ValueError("Invalid clip coverage, fps or cycle count")

    def at(self, step, loop=True):
        if step < 0:
            raise ValueError("Negative policy frame")
        iteration, frame = (
            divmod(step, self.frames) if loop else (0, min(step, self.frames - 1))
        )
        segment = next(
            s
            for s in self.segments
            if s["start_frame"] <= frame < s["end_frame_exclusive"]
        )
        is_cycle = segment["kind"] == "cycle"
        cycle_frame = frame - segment["start_frame"] if is_cycle else None
        length = segment["end_frame_exclusive"] - segment["start_frame"]
        return {
            "policy_frame": step,
            "reference_frame": frame,
            "clip_iteration": iteration,
            "segment_kind": segment["kind"],
            "segment_name": segment["name"],
            "cycle_index": iteration * self.cycles + segment["cycle_index"]
            if is_cycle
            else None,
            "cycle_frame": cycle_frame,
            "cycle_frames": length if is_cycle else None,
            "cycle_phase": cycle_frame / length if is_cycle else None,
            "cycle_start": is_cycle and cycle_frame == 0,
            "segment_start_frame": segment["start_frame"],
            "segment_end_frame_exclusive": segment["end_frame_exclusive"],
        }


class MotionTrace:
    def __init__(
        self, manifest, output, *, loop=True, publish=None, run_id=None, queue_size=4096
    ):
        self.phase = PhaseMap(manifest)
        self.loop = loop
        self.publish = publish
        self.run_id = run_id or str(uuid.uuid4())
        self.dropped = 0
        self.error = None
        self.queue = queue.Queue(maxsize=queue_size)
        self.closing = threading.Event()
        self.stream = Path(output).open("x", buffering=1)  # noqa: SIM115 - worker owns and closes the stream; fail opening before control starts
        self.worker = threading.Thread(
            target=self._write, daemon=True, name="motion-trace"
        )
        self.worker.start()
        self._enqueue(
            {"event": "run_start", "time_unix_ns": time.time_ns(), "manifest": manifest}
        )

    @classmethod
    def from_environment(cls, controller):
        manifest_path = os.environ.get("BOOSTER_MOTION_PHASE_MANIFEST")
        if not manifest_path:
            return None
        manifest = json.loads(Path(manifest_path).read_text())
        phase = PhaseMap(manifest)
        policy = controller.policy
        if policy.__class__.__name__ != "BeyondMimicPolicy":
            raise ValueError(
                "Motion phase hook requires the audited BeyondMimic frame counter"
            )
        motion_path = Path(policy.cfg.motion_path)
        if not motion_path.is_absolute():
            motion_path = Path(policy.task_path) / motion_path
        digest = hashlib.sha256(motion_path.read_bytes()).hexdigest()
        if (
            digest != manifest["motion_sha256"]
            or phase.frames != policy.motion.time_step_total
        ):
            raise ValueError(
                "Motion phase manifest does not match the loaded animation"
            )
        if abs(controller.cfg.policy_dt * phase.fps - 1) > 1e-8:
            raise ValueError("Motion phase fps does not match policy_dt")
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        publisher = controller.portal.publish_node.create_publisher(
            String,
            TOPIC,
            QoSProfile(
                depth=100,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
            ),
        )
        # DDS discovery must complete before frame zero, otherwise the bag can
        # miss exactly the boundary this logger is meant to preserve.
        deadline = time.monotonic() + 3
        while publisher.get_subscription_count() == 0:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"No recorder subscribes to {TOPIC}; start the updated bag recorder first"
                )
            time.sleep(0.02)

        def publish(line):
            message = String()
            message.data = line
            publisher.publish(message)

        return cls(
            manifest,
            os.environ["BOOSTER_MOTION_TRACE_JSONL"],
            loop=policy.cfg.loop_motion,
            publish=publish,
        )

    def _enqueue(self, event):
        packet = {
            "schema_version": 1,
            "run_id": self.run_id,
            "motion_id": self.phase.manifest["motion_id"],
            "motion_sha256": self.phase.manifest["motion_sha256"],
            "frame_count": self.phase.frames,
            "fps": self.phase.fps,
            "clock": "system_unix_ns",
            "dropped_before": self.dropped,
            **event,
        }
        try:
            self.queue.put_nowait(packet)
        except queue.Full:
            self.dropped += 1

    def record(self, frame, state_read_ns, publish_begin_ns, publish_end_ns):
        self._enqueue(
            {
                "event": "frame",
                **self.phase.at(frame, self.loop),
                "state_read_begin_unix_ns": state_read_ns,
                "command_publish_begin_unix_ns": publish_begin_ns,
                "command_publish_end_unix_ns": publish_end_ns,
            }
        )

    def _write(self):
        try:
            while not self.closing.is_set() or not self.queue.empty():
                try:
                    packet = self.queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                line = json.dumps(packet, separators=(",", ":"))
                self.stream.write(line + "\n")
                if self.publish is not None:
                    try:
                        self.publish(line)
                    except Exception as error:  # noqa: BLE001 - ROS exception types vary; telemetry must preserve its file fallback
                        # Preserve the JSONL even if ROS telemetry fails.
                        self.error = str(error)
                        self.publish = None
                        print(
                            f"MOTION_TRACE ROS publication failed: {error}",
                            file=sys.stderr,
                            flush=True,
                        )
        except Exception as error:  # noqa: BLE001 - background IO must report failure without interrupting robot control
            self.error = str(error)
            print(f"MOTION_TRACE writer failed: {error}", file=sys.stderr, flush=True)
        finally:
            self.stream.close()

    def close(self):
        self._enqueue(
            {
                "event": "run_end",
                "time_unix_ns": time.time_ns(),
                "writer_error": self.error,
            }
        )
        self.closing.set()
        self.worker.join(timeout=2)
        if self.dropped or self.error or self.worker.is_alive():
            print(
                f"MOTION_TRACE incomplete: dropped={self.dropped}, error={self.error}, pending={self.queue.qsize()}",
                file=sys.stderr,
                flush=True,
            )
