"""Real JetBot driver over the course agent's HTTP API (port 8100).

Stop layers: Guard -> zero command; this driver's TTL (main loop silent > ttl
-> zero); the agent's own watchdog (no request for ~1 s -> motors off).
"""

from typing import Optional, Tuple
import logging
import math
import threading
import time
from dataclasses import dataclass

import requests

from .controller import MotionCommand

LOG = logging.getLogger(__name__)
ZERO = (0.0, 0.0)


@dataclass(frozen=True)
class DriveConfig:
    forward_to_wheel: float = 2.0
    turn_to_wheel: float = 0.4
    wheel_deadzone: float = 0.15
    max_wheel: float = 0.50
    left_trim: float = 1.0
    right_trim: float = 1.0
    invert_left: bool = False
    invert_right: bool = False
    send_hz: float = 10.0
    command_ttl_s: float = 0.4
    http_timeout_s: float = 0.3
    max_step_per_tick: float = 0.15

    def __post_init__(self) -> None:
        if not 0 <= self.wheel_deadzone < self.max_wheel <= 1.0:
            raise ValueError("Need 0 <= wheel_deadzone < max_wheel <= 1")
        if self.send_hz < 2 or not 0.1 <= self.command_ttl_s < 1.0:
            raise ValueError("Need send_hz >= 2 and command_ttl_s in [0.1, 1.0)")


def mix(command: MotionCommand, cfg: DriveConfig) -> Tuple[float, float]:
    """(forward, turn) -> (left, right) in [-max_wheel, max_wheel]. Positive turn = left."""
    if command.forward == 0.0 and command.turn == 0.0:
        return ZERO
    f = cfg.forward_to_wheel * command.forward
    t = cfg.turn_to_wheel * command.turn

    def shape(x: float, trim: float, invert: bool) -> float:
        if abs(x) < 1e-3:
            return 0.0
        y = math.copysign(cfg.wheel_deadzone + abs(x), x) * trim
        y = max(-cfg.max_wheel, min(cfg.max_wheel, y))
        return -y if invert else y

    return shape(f - t, cfg.left_trim, cfg.invert_left), shape(f + t, cfg.right_trim, cfg.invert_right)


def _step(current: float, target: float, limit: float, floor: float) -> float:
    """Rate-limit acceleration only; braking and reversal apply at once.

    A limited brake/reversal kept the bot pivoting ~0.7 s after the turn
    command flipped (robot_04 frames 893-906) and it overshot the person.
    """
    if current * target <= 0:
        current = 0.0
    if abs(target) <= abs(current):
        return target
    # Below the deadzone the wheel does not move, so accelerate from its edge.
    return math.copysign(min(abs(target), max(abs(current), floor) + limit), target)


class JetBotHttpDriver:
    """Satisfies RobotDriver. send() only stores the target; a thread POSTs at send_hz."""

    def __init__(self, base_url: str, cfg: DriveConfig, *, post=None, get=None,
                 clock=time.monotonic, start_thread: bool = True,
                 rearm_after_s: Optional[float] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.cfg = cfg
        self._session = requests.Session()
        self._post = post or self._post_http
        self._get = get or (lambda path: self._session.get(
            self.base_url + path, timeout=max(1.0, cfg.http_timeout_s)))
        self._clock = clock
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._target = ZERO
        self._t_last_send: Optional[float] = None
        self._sent = ZERO
        self._errors = 0
        self._ack_at = self._clock()
        self._rearm_after_s = rearm_after_s
        self._rearm_required = False
        self._stop_id = 0
        self._pending_stop: Optional[Tuple[int, float]] = None
        self._stop_reason = None
        self._closed = False
        self.last_command = MotionCommand()
        self.commands_sent = 0
        # daemon: a crash before demo_pc's try/finally must not hang the process
        self._thread = threading.Thread(target=self._run, daemon=True) if start_thread else None
        if self._thread is not None:
            self._thread.start()

    def _post_http(self, path: str, payload: dict) -> None:
        response = self._session.post(self.base_url + path, json=payload, timeout=self.cfg.http_timeout_s)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or data.get("ok") is not True:
            raise requests.RequestException("Agent did not acknowledge " + path)
        if path == "/drive" and (payload["left"], payload["right"]) == ZERO:
            if (data.get("left"), data.get("right")) != ZERO or data.get("moving") is True:
                raise requests.RequestException("Agent did not confirm zero wheel commands")

    def _check_link_timeout(self, now: float) -> None:
        if self._rearm_after_s is not None and now - self._ack_at >= self._rearm_after_s:
            self._rearm_required = True
            self._target = ZERO

    @property
    def rearm_required(self) -> bool:
        with self._lock:
            self._check_link_timeout(self._clock())
            return self._rearm_required

    def try_rearm(self) -> bool:
        with self._lock:
            now = self._clock()
            if (self._errors or self._pending_stop is not None or
                    (self._rearm_after_s is not None and now - self._ack_at >= self._rearm_after_s)):
                return False
            self._target = ZERO
            self._rearm_required = False
            return True

    def _request_stop(self, reason: str, now: float) -> None:
        if self._pending_stop is None:
            self._stop_id += 1
            self._pending_stop = self._stop_id, now
        self._stop_reason = reason
        LOG.info("STOP_REQUEST id=%d reason=%s", self._pending_stop[0], reason)

    def _deliver(self, path: str, payload: dict, stop: Optional[Tuple[int, float]]) -> None:
        if stop is not None:
            LOG.info("STOP_SEND id=%d endpoint=%s", stop[0], path)
        try:
            self._post(path, payload)
        except requests.RequestException as exc:
            if stop is not None:
                LOG.warning("STOP_UNCONFIRMED id=%d endpoint=%s error=%s", stop[0], path, exc)
            raise
        if stop is not None:
            LOG.info("STOP_ACK id=%d endpoint=%s elapsed_ms=%.1f", stop[0], path,
                     1000 * (self._clock() - stop[1]))

    def preflight(self) -> dict:
        health, status = (self._get(path) for path in ("/health", "/status"))
        for resp in (health, status):
            getattr(resp, "raise_for_status", lambda: None)()
        health, status = health.json(), status.json()
        motor = status.get("motor") if isinstance(status, dict) else None
        if not (isinstance(health, dict) and health.get("ok") is True
                and isinstance(motor, dict) and motor.get("ok") is True):
            raise RuntimeError(f"JetBot not ready: /health={health} /status={status}")
        return status

    def send(self, command: MotionCommand, *, stop_reason: Optional[str] = None) -> None:
        wheels = mix(command, self.cfg)
        with self._lock:
            now = self._clock()
            if wheels == ZERO and (self._target != ZERO or
                                   (stop_reason is not None and stop_reason != self._stop_reason)):
                self._request_stop(stop_reason or "ZERO_COMMAND", now)
            elif wheels != ZERO:
                self._stop_reason = None
            self._target = wheels
            self._t_last_send = now
            self.last_command = command
            self.commands_sent += 1
        if wheels == ZERO:
            self._wake.set()

    def _tick(self) -> None:
        with self._lock:
            now = self._clock()
            self._check_link_timeout(now)
            target, t_last = self._target, self._t_last_send
            expired = t_last is not None and now - t_last > self.cfg.command_ttl_s
            if self._pending_stop is None and self._sent != ZERO:
                if self._rearm_required:
                    self._request_stop("LINK_TIMEOUT", now)
                elif expired:
                    self._request_stop("COMMAND_TTL", now)
            stop = self._pending_stop
            if expired or self._rearm_required or stop is not None:
                target = ZERO
        if target == ZERO:
            wheels = ZERO      # stopping is never rate-limited
        else:
            limit, floor = self.cfg.max_step_per_tick, self.cfg.wheel_deadzone
            wheels = (_step(self._sent[0], target[0], limit, floor),
                      _step(self._sent[1], target[1], limit, floor))
        try:
            self._deliver("/drive", {"left": wheels[0], "right": wheels[1]}, stop)
        except requests.RequestException as exc:
            with self._lock:
                self._errors += 1
                self._check_link_timeout(self._clock())
                if self._errors == 3:
                    LOG.warning("JetBot link DOWN (%s)", exc)
            return
        with self._lock:
            now = self._clock()
            self._check_link_timeout(now)
            self._ack_at = now
            self._errors = 0
            self._sent = wheels
            if self._pending_stop == stop:
                self._pending_stop = None

    def _run(self) -> None:
        period = 1.0 / self.cfg.send_hz
        while not self._stop.is_set():
            self._wake.clear()
            self._tick()
            self._wake.wait(period)

    @property
    def link_ok(self) -> bool:
        with self._lock:
            return self._errors < 3

    @property
    def last_wheels(self) -> Tuple[float, float]:
        return self._sent

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            self._target = ZERO
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        with self._lock:
            self._request_stop("SHUTDOWN", self._clock())
            stop = self._pending_stop
        for _ in range(2):
            try:
                self._deliver("/stop", {}, stop)
            except requests.RequestException:
                continue
            self._sent = ZERO
            break
        self._session.close()
