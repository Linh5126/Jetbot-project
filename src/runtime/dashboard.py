"""Read-only OpenCV dashboard for the PC person-following demo."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import cv2
import numpy as np

from src.following.controller import MotionCommand
from src.following.target_lock import FollowState, LockResult
from src.runtime.overlay import plan_box_labels, _fit_text


@dataclass
class DashboardTelemetry:
    """Small bounded read-only history; never participates in decision-making."""
    history: deque[FollowState] = field(default_factory=lambda: deque(maxlen=180))
    events: deque[tuple[int, str]] = field(default_factory=lambda: deque(maxlen=5))
    durations: deque[float] = field(default_factory=lambda: deque(maxlen=40))
    previous_state: FollowState | None = None
    frame_id: int = 0
    people: int = 0

    def observe(self, *, frame_id: int, result: LockResult, people: int,
                elapsed_s: float) -> None:
        self.frame_id = frame_id
        self.people = people
        self.history.append(result.state)
        if 0 < elapsed_s < 300:
            self.durations.append(elapsed_s)
        if result.state != self.previous_state:
            self.events.appendleft((frame_id, result.state.value))
            self.previous_state = result.state

    def add_event(self, frame_id: int, label: str) -> None:
        self.events.appendleft((frame_id, label))

    @property
    def processing_fps(self) -> float | None:
        return len(self.durations) / sum(self.durations) if self.durations else None

    @property
    def hold_fraction(self) -> float | None:
        active = [state for state in self.history if state != FollowState.IDLE]
        return (sum(state not in (FollowState.TRACKING, FollowState.REACQUIRED)
                    for state in active) / len(active)) if active else None

# Screen coordinates for a 16:9 presentation canvas, independent of camera resolution.
WIDTH, HEIGHT = 1440, 810
CAMERA = (36, 130, 950, 644)
SIDE_X, SIDE_RIGHT = 990, 1404

# OpenCV colors are BGR.
PAPER = (246, 245, 242)
WHITE = (255, 255, 255)
INK = (51, 39, 28)
MUTED = (106, 91, 74)
RULE = (222, 216, 207)
MAT = (44, 34, 25)
TEAL = (102, 101, 15)
AMBER = (30, 87, 143)
RED = (64, 46, 165)
BLUE = (153, 91, 37)
ACCENT = (206, 225, 103)
STATE_COLORS = {
    FollowState.TRACKING: TEAL, FollowState.REACQUIRED: TEAL,
    FollowState.LOST: AMBER, FollowState.VERIFYING: BLUE,
    FollowState.STOPPED: RED, FollowState.IDLE: MUTED,
}
STATE_LABELS = {
    FollowState.TRACKING: "Tracking", FollowState.REACQUIRED: "Target recovered",
    FollowState.LOST: "Target lost", FollowState.VERIFYING: "Verifying identity",
    FollowState.STOPPED: "Tracking stopped", FollowState.IDLE: "Awaiting selection",
}


@dataclass(frozen=True)
class MotorTelemetry:
    armed: bool
    link_ok: bool
    age_ms: float | None
    wheels: tuple[float, float]
    gate: str = ""


def _text(img, value, x, y, *, height=15, color=INK, weight=1, width=410):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = cv2.getFontScaleFromHeight(font, height, weight)
    label = _fit_text(str(value), width, scale, weight)
    cv2.putText(img, label, (x, y), font, scale, color, weight, cv2.LINE_AA)


def _line(img, x1, x2, y):
    cv2.line(img, (x1, y), (x2, y), RULE, 1)


def _contain(shape, bounds):
    h, w = shape[:2]
    x1, y1, x2, y2 = bounds
    scale = min((x2 - x1) / w, (y2 - y1) / h)
    fitted_w, fitted_h = max(1, round(w * scale)), max(1, round(h * scale))
    return x1 + (x2 - x1 - fitted_w) // 2, y1 + (y2 - y1 - fitted_h) // 2, fitted_w, fitted_h


def _camera(canvas, frame, detections, result, research):
    x1, y1, x2, y2 = CAMERA
    x, y, width, height = _contain(frame.shape, CAMERA)
    if width < x2 - x1 or height < y2 - y1:
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), MAT, -1)
    h, w = frame.shape[:2]
    camera = canvas[y:y + height, x:x + width]
    interpolation = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    cv2.resize(frame, (width, height), dst=camera, interpolation=interpolation)
    active = result.observation.track_id if result.may_follow else None
    boxes = [dict(det, bbox=[float(v) * ratio for v, ratio in
                            zip(det["bbox"], (width / w, height / h) * 2)])
             for det in detections]
    for det in sorted(boxes, key=lambda item: item["track_id"] == active):
        left, top, right, bottom = map(round, det["bbox"])
        chosen = det["track_id"] == active
        stroke = ACCENT if chosen else (218, 210, 194)
        cv2.rectangle(camera, (left, top), (right, bottom), MAT, 4 if chosen else 2)
        cv2.rectangle(camera, (left, top), (right, bottom), stroke, 2 if chosen else 1)
    labels = boxes if research else [box for box in boxes if box["track_id"] == active]
    for entry in plan_box_labels(labels, result.target_id if result.may_follow else None,
                                 width, height, active_track_id=active):
        left, top, right, bottom = entry.rect
        cv2.rectangle(camera, (left, top), (right, bottom), MAT, -1)
        _text(camera, entry.text, left + 5, bottom - 5, height=11,
              color=ACCENT if entry.target else WHITE, width=right - left - 9)


def _identity(canvas, result, reference):
    _text(canvas, "Identity", SIDE_X, 146, height=18, weight=2)
    _line(canvas, SIDE_X, SIDE_RIGHT, 161)
    color = STATE_COLORS[result.state]
    if reference is None or not reference.size:
        text_x = SIDE_X
    else:
        bounds = (SIDE_X, 181, SIDE_X + 96, 271)
        canvas[181:271, SIDE_X:SIDE_X + 96] = RULE
        x, y, w, h = _contain(reference.shape, bounds)
        canvas[y:y + h, x:x + w] = cv2.resize(reference, (w, h), interpolation=cv2.INTER_AREA)
        text_x = SIDE_X + 116
    target = "No target selected" if result.target_id is None else f"Target T{result.target_id}"
    _text(canvas, target, text_x, 208, height=26, weight=2, width=SIDE_RIGHT - text_x)
    cv2.circle(canvas, (text_x + 5, 237), 4, color, -1, cv2.LINE_AA)
    _text(canvas, STATE_LABELS[result.state], text_x + 19, 243, height=16,
          color=color, width=SIDE_RIGHT - text_x - 19)


def _motion_status(result, command, motor):
    if motor is None:
        return "Simulation", "Motion is simulated", MUTED
    if not motor.armed:
        return "Motors off", "Press M to arm", TEAL
    if not motor.link_ok:
        return "Link interrupted", "Check the robot connection", RED
    if motor.gate in ("NO_FRAME", "STALE_FRAME"):
        return "Motion paused", "Waiting for a fresh camera frame", AMBER
    if command != MotionCommand():
        if result.may_follow:
            return "Following", "Motion enabled", RED
        return "Motion enabled", "Target not verified", RED
    if motor.gate or not result.may_follow:
        return "Motion paused", "Waiting for a verified target", AMBER
    return "Armed, stationary", "Wheel command is zero", AMBER


def _history(canvas, info, y):
    width = SIDE_RIGHT - SIDE_X
    _text(canvas, "Tracking history", SIDE_X, y, height=16, weight=2)
    _text(canvas, "180 frames", SIDE_RIGHT - 95, y, height=12, color=MUTED, width=95)
    canvas[y + 13:y + 23, SIDE_X:SIDE_RIGHT] = RULE
    scale = width / info.history.maxlen
    start = info.history.maxlen - len(info.history)
    for i, state in enumerate(info.history, start):
        a, b = round(i * scale), round((i + 1) * scale)
        canvas[y + 13:y + 23, SIDE_X + a:SIDE_X + b] = STATE_COLORS[state]
    for dx, state in ((0, FollowState.TRACKING), (125, FollowState.VERIFYING),
                      (249, FollowState.LOST), (337, FollowState.STOPPED)):
        cv2.circle(canvas, (SIDE_X + dx + 4, y + 43), 3, STATE_COLORS[state], -1, cv2.LINE_AA)
        label = {FollowState.VERIFYING: "Verify", FollowState.LOST: "Lost",
                 FollowState.STOPPED: "Stop"}.get(state, STATE_LABELS[state])
        _text(canvas, label, SIDE_X + dx + 13, y + 48, height=12, color=MUTED)


def _sidebar(canvas, result, command, diagnostics, info, reference, guard_config, motor, research):
    _identity(canvas, result, reference)
    _line(canvas, SIDE_X, SIDE_RIGHT, 288)
    _text(canvas, "Robot motion", SIDE_X, 322, height=16, weight=2)
    label, hint, color = _motion_status(result, command, motor)
    _text(canvas, label, SIDE_X, 365, height=28, color=color, weight=2)
    _text(canvas, hint, SIDE_X, 396, height=15, color=MUTED)
    if motor is not None:
        left, right = motor.wheels
        _text(canvas, f"Left {left:+.2f}       Right {right:+.2f}", SIDE_X, 425, height=14)
    else:
        _text(canvas, f"Forward {command.forward:+.2f}     Turn {command.turn:+.2f}", SIDE_X, 425, height=14)
    _line(canvas, SIDE_X, SIDE_RIGHT, 449)

    if research:
        metrics = (
            ("Re-ID distance", "reference_distance", "track_distance"),
            ("Competitor margin", "competitor_margin", "ambiguity_margin"),
            ("Box overlap", "candidate_overlap", "max_overlap"),
        )
        for i, (name, field, threshold) in enumerate(metrics):
            value = getattr(diagnostics, field, None)
            limit = getattr(guard_config, threshold, None)
            value_text = "--" if value is None else f"{value:.3f}"
            limit_text = "" if limit is None else f"  /  {limit:.2f}"
            y = 481 + 33 * i
            _text(canvas, name, SIDE_X, y, height=14, color=MUTED)
            _text(canvas, value_text + limit_text, SIDE_X + 280, y, height=14, width=134)
    else:
        _text(canvas, "Identity decision", SIDE_X, 481, height=16, weight=2)
        _text(canvas, result.reason or "Click a person in the camera feed", SIDE_X, 513,
              height=14, color=MUTED)
    _history(canvas, info, 600)
    if research and info.events:
        frame_no, event = info.events[0]
        _text(canvas, f"Last event   #{frame_no}  {event}", SIDE_X, 695, height=13, color=MUTED)


def render_dashboard_frame(
    frame: np.ndarray,
    detections: Sequence[Mapping],
    result: LockResult,
    command: MotionCommand,
    model_label: str,
    *,
    diagnostics=None,
    telemetry: DashboardTelemetry | None = None,
    view_mode: str = "presentation",
    reference_crop: np.ndarray | None = None,
    guard_config=None,
    motor: MotorTelemetry | None = None,
) -> np.ndarray:
    """Render a 16:9 BGR dashboard without modifying the input frame."""
    if view_mode not in ("presentation", "research"):
        raise ValueError("view_mode must be 'presentation' or 'research'")
    info = telemetry if telemetry is not None else DashboardTelemetry()
    research = view_mode == "research"
    canvas = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (WIDTH - 1, HEIGHT - 1), PAPER, -1)
    cv2.rectangle(canvas, (0, 0), (WIDTH - 1, 90), WHITE, -1)
    _line(canvas, 0, WIDTH, 91)
    _text(canvas, "JetBot", 36, 57, height=33, weight=2)
    _text(canvas, "Person following", 198, 55, height=19, color=MUTED)
    session = "Robot connected" if motor and motor.link_ok else "Robot link down" if motor else "Simulation"
    circle_color = (TEAL if motor.link_ok else RED) if motor else BLUE
    cv2.circle(canvas, (1116, 48), 5, circle_color, -1, cv2.LINE_AA)
    _text(canvas, session, 1133, 54, height=15, width=177)
    _text(canvas, "Research" if research else "Presentation", 1288, 54, height=13, color=MUTED, width=116)

    _text(canvas, "Camera feed", 36, 114, height=15, weight=2)
    if motor and motor.gate == "NO_FRAME":
        x1, y1, x2, y2 = CAMERA
        canvas[y1:y2, x1:x2] = MAT
        _text(canvas, "Camera feed unavailable", x1 + 32, (y1 + y2) // 2, height=22, color=WHITE)
    else:
        _camera(canvas, frame, detections, result, research)
    fps = f"{info.processing_fps:.1f} FPS" if info.processing_fps is not None else "FPS --"
    age = f"  /  {motor.age_ms:.0f} ms frame age" if motor and motor.age_ms is not None else ""
    _text(canvas, f"{fps}  /  {info.people} in frame{age}", 36, 675, height=16, width=504)
    _text(canvas, f"Frame {info.frame_id:,}", 781, 674, height=14, color=MUTED, width=167)
    _text(canvas, model_label, 36, 706, height=13, color=MUTED, width=910)
    _sidebar(canvas, result, command, diagnostics, info, reference_crop, guard_config, motor, research)

    cv2.rectangle(canvas, (0, 742), (WIDTH - 1, HEIGHT - 1), WHITE, -1)
    _line(canvas, 0, WIDTH, 742)
    _text(canvas, "Click  Select person", 36, 781, height=16, weight=2, width=235)
    if motor is not None:
        _text(canvas, "M  Disarm" if motor.armed else "M  Arm motors", 288, 781, height=16, weight=2)
    _text(canvas, "Space  Stop", 510, 781, height=16, weight=2)
    _text(canvas, "R  Clear target", 720, 781, height=15)
    _text(canvas, "Tab  Presentation" if research else "Tab  Research", 938, 781, height=15)
    if research and guard_config is not None:
        _text(canvas, "A  Add view", 1150, 781, height=15, width=142)
    _text(canvas, "Q  Exit", 1309, 781, height=15, width=96)
    return canvas


def fit_display_frame(frame: np.ndarray, max_width: int, max_height: int) -> tuple[np.ndarray, float]:
    """Downscale a rendered dashboard for a monitor without changing recorded pixels."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_width / w, max_height / h)
    if scale >= 1:
        return frame, 1.0
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), scale


def map_display_click(x: int, y: int, scale: float, *,
                      dashboard_shape: tuple[int, ...] | None = None) -> tuple[int, int] | None:
    """Map a displayed click to camera pixels, rejecting dashboard and letterbox clicks."""
    if not 0 < scale <= 1:
        raise ValueError("display scale must be in (0,1]")
    if dashboard_shape is None:
        return int(x / scale), int(y / scale)
    left, top, width, height = _contain(dashboard_shape, CAMERA)
    pixel_x, pixel_y = x / scale - left, y / scale - top
    if not (0 <= pixel_x < width and 0 <= pixel_y < height):
        return None
    raw_h, raw_w = dashboard_shape[:2]
    return int(pixel_x * raw_w / width), int(pixel_y * raw_h / height)
