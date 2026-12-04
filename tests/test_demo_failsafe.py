"""Exercise the dashboard loop with a fake camera, clock and robot."""
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import demo_pc
from src.following.controller import MotionCommand
from src.following.target_lock import FollowState, LockResult, TargetObservation


@pytest.mark.parametrize("reason", ["LOST_TIMEOUT", "LINK_TIMEOUT", "CAMERA_TIMEOUT"])
def test_dashboard_requires_manual_rearm_after_timeout(reason, tmp_path, monkeypatch, caplog):
    frame = np.zeros((270, 480, 3), dtype=np.uint8)
    track = TargetObservation.from_detection(
        dict(track_id=1, target_id=1, bbox=(200, 75, 280, 210), confidence=0.9)
    )
    times = [0.05, 0.10, 0.15, 0.20, 1.30 if reason == "CAMERA_TIMEOUT" else 0.25,
             1.35, 1.40, 1.45, 1.50, 1.55, 1.60]
    keys = iter([ord("m"), -1, -1, -1, -1, -1, ord("m"), -1, -1, -1, ord("q")])
    sent = []
    state = SimpleNamespace(i=-1, now=0.0, rearmed=False)
    closed = []

    class Source:
        live = True
        ended = False

        def read(self, _timeout):
            state.i += 1
            state.now = times[state.i]
            if reason == "CAMERA_TIMEOUT" and state.i == 4:
                return None
            return SimpleNamespace(frame=frame, t_recv=state.now)

        def close(self):
            pass

    class Driver:
        last_command = MotionCommand()
        last_wheels = (0.0, 0.0)
        link_ok = True

        @property
        def rearm_required(self):
            return reason == "LINK_TIMEOUT" and state.i >= 4 and not state.rearmed

        def try_rearm(self):
            if state.i >= 4:
                state.rearmed = True
            return True

        def preflight(self):
            return {}

        def send(self, command, *, stop_reason=None):
            self.last_command = command
            sent.append((state.i, command, stop_reason))

        def close(self):
            closed.append(True)

    class Lock:
        def update(self, _frame_id, _detections):
            if reason == "LOST_TIMEOUT" and state.i == 4:
                return LockResult(FollowState.STOPPED, 1, None, "Target lost timeout")
            return LockResult(FollowState.TRACKING, 1, track, "Verified")

    class Writer:
        def isOpened(self):
            return True

        def write(self, _frame):
            pass

        def release(self):
            pass

    monkeypatch.setattr(demo_pc, "time", SimpleNamespace(
        monotonic=lambda: state.now, perf_counter=lambda: state.now, strftime=lambda _: "test"))
    monkeypatch.setattr(demo_pc, "open_source", lambda *_: Source())
    monkeypatch.setattr(demo_pc, "JetBotHttpDriver", lambda *_a, **_k: Driver())
    monkeypatch.setattr(demo_pc, "PersonIdentityPipeline", lambda *_a, **_k: SimpleNamespace(process=lambda *_: []))
    monkeypatch.setattr(demo_pc, "TargetLockManager", lambda **_k: Lock())
    monkeypatch.setattr(demo_pc, "draw_frame", lambda *args: args[0].copy())
    for name in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(demo_pc.cv2, name, lambda *_: None)
    monkeypatch.setattr(demo_pc.cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(demo_pc.cv2, "VideoWriter", lambda *_: Writer())
    monkeypatch.setattr(demo_pc, "select_reid_model", lambda cfg, _: cfg)

    logs = {name: str(tmp_path / name) for name in ("robot.csv", "trace.csv", "det.csv", "raw.mp4")}
    argv = ["demo_pc.py", "--source", "jetbot", "--driver", "jetbot", "--mode", "baseline", "--ui", "compact",
            "--robot-log", logs["robot.csv"], "--trace-csv", logs["trace.csv"],
            "--det-log", logs["det.csv"], "--record-raw", logs["raw.mp4"]]
    monkeypatch.setattr("sys.argv", argv)
    demo_pc.main()

    assert closed
    assert any(i == 3 and command.forward > 0 for i, command, _ in sent)
    assert (4, MotionCommand(), reason) in sent
    assert all(command == MotionCommand() for i, command, _ in sent if 4 <= i <= 6)
    assert any(i > 6 and command.forward > 0 for i, command, _ in sent)
    assert f"MOTORS SAFE reason={reason}" in caplog.text
    with Path(logs["robot.csv"]).open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    assert any(r["armed"] == "0" for r in records[4:7])
