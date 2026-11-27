"""The start signal of the react policy: one UDP datagram when the policy takes its first step, for the watcher that
starts the face clip on K1 (booster_experiments scripts/react_face_on_start.py). Without the environment variable
(PIKA_START_SIGNAL) it does nothing.

    PIKA_START_SIGNAL=udp://127.0.0.1:47615

The datagram is one JSON object (UTF-8):

    {"event": "pika_react_body_start", "task": "k1_pikachu_react", "run": "<32 hex>", "pid": 1234,
     "frame0_unix_ns": ..., "sent_unix_ns": ..., "motion_frames": 715, "policy_dt": 0.02}

frame0_unix_ns is when the policy began computing the command of motion frame 0 (time.time_ns(), CLOCK_REALTIME, the
clock ROS 2 nodes on K1 use too); the command is published right after. run is a new id for every policy run (A).

Only the loopback address is accepted, so that the signal stays on K1. A malformed value, or a send that fails, is
reported once on stderr and never stops the policy; UDP gives no acknowledgement, so a watcher that is not listening
misses the signal without the deploy noticing (see the watcher's log).
"""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import sys
import time
import uuid

EVENT = "pika_react_body_start"
ENV = "PIKA_START_SIGNAL"


def parse_target(value: str) -> tuple[str, int]:
    """udp://HOST:PORT with a loopback HOST, to (HOST, PORT); ValueError otherwise."""
    if not value.startswith("udp://"):
        raise ValueError(f"{ENV} must look like udp://127.0.0.1:47615, not {value!r}")
    host, sep, port = value[len("udp://"):].rpartition(":")
    if not sep or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"{ENV} needs a port: {value!r}")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise ValueError(f"{ENV} must name a loopback address (the watcher runs on K1): {value!r}")
    return host, int(port)


class StartSignal:
    """Sends the start datagram; inactive (send() does nothing) without a target."""

    def __init__(self, target: tuple[str, int] | None):
        self.target = target
        self.sock: socket.socket | None = None
        self.warned = False

    @classmethod
    def from_environment(cls, name: str = ENV) -> "StartSignal":
        value = os.environ.get(name, "").strip()
        if not value:
            return cls(None)
        try:
            return cls(parse_target(value))
        except ValueError as e:
            print(f"[WARN] start signal off: {e}", file=sys.stderr, flush=True)
            return cls(None)

    @property
    def active(self) -> bool:
        return self.target is not None

    def send(self, frame0_unix_ns: int, **fields) -> dict | None:
        """Send one datagram; returns what was sent, or None (inactive, or the send failed)."""
        if self.target is None:
            return None
        message = {"event": EVENT, **fields, "run": uuid.uuid4().hex, "pid": os.getpid(),
                   "frame0_unix_ns": int(frame0_unix_ns), "sent_unix_ns": time.time_ns()}
        try:
            if self.sock is None:
                family = socket.AF_INET6 if ":" in self.target[0] else socket.AF_INET
                self.sock = socket.socket(family, socket.SOCK_DGRAM)
                self.sock.setblocking(False)
            self.sock.sendto(json.dumps(message).encode(), self.target)
        except OSError as e:
            if not self.warned:
                self.warned = True
                print(f"[WARN] start signal to {self.target} not sent: {e}", file=sys.stderr, flush=True)
            return None
        return message

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None
