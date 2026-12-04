"""Interactive JetBot person-following demo (AI runs on the PC).

Click a person to lock their persistent identity. With --driver mock (default)
commands go to a MOCK driver; with --driver jetbot they are sent to the real
robot over HTTP. The real robot always starts SAFE: press M to arm motors.

Examples:
  python demo_pc.py --mode baseline --source 0
  python demo_pc.py --mode v5_1 --source videos/crossing.mp4 --record-video demo.mp4
  python demo_pc.py --source jetbot --driver mock --device cuda:0
  python demo_pc.py --source jetbot --driver jetbot --device cuda:0
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.following.controller import (ControllerConfig, FollowController, MotionCommand,
                                      StagedControllerConfig, StagedFollowController)
from src.following.driver import MockRobotDriver
from onboard.models import reid_batch
from src.following.jetbot_driver import DriveConfig, JetBotHttpDriver
from src.following.target_lock import FollowState, TargetLockManager, TargetObservation
from src.following.guarded_lock import GuardConfig, GuardedTargetLock
from src.evaluation.follow_trace import FollowTraceWriter, GroundTruthIndex
from src.runtime.frame_source import build_stream_url, open_source
from src.runtime.person_pipeline import PersonIdentityPipeline
from src.runtime.overlay import render_demo_frame
from src.runtime.dashboard import (DashboardTelemetry, MotorTelemetry, render_dashboard_frame,
                                   fit_display_frame, map_display_click)
from src.identity.manager_v5 import IdentityManagerV5
from src.reid.model_config import REID_CHECKPOINTS, select_reid_model

LOG = logging.getLogger("jetbot-pc-demo")
REARM_AFTER_S = 1.0


def parse_source(raw: str):
    return int(raw) if raw.isdecimal() else raw


def select_at_point(detections: list[dict], x: int, y: int):
    """Select the smallest box under the cursor, ignoring nested large boxes."""
    candidates = [det for det in detections if
                  det["bbox"][0] <= x <= det["bbox"][2] and
                  det["bbox"][1] <= y <= det["bbox"][3]]
    return min(candidates, key=lambda d: (d["bbox"][2] - d["bbox"][0]) *
               (d["bbox"][3] - d["bbox"][1])) if candidates else None


def draw_frame(frame, detections, result, command: MotionCommand, mode: str, diagnostics=None):
    """Backward-compatible entrypoint for the PC overlay renderer."""
    return render_demo_frame(frame, detections, result, command, mode, diagnostics=diagnostics)


def run(args) -> None:
    with Path(args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg = select_reid_model(cfg, args.reid_model)
    if args.mode != "baseline":
        reid = cfg["reid"]["v5"]
        LOG.info("Re-ID: %s | checkpoint=%s", reid["model_name"], reid["checkpoint"])
    robot_cfg = None
    if args.driver == "jetbot" or args.source == "jetbot":
        robot_cfg = yaml.safe_load(Path(args.robot_config).read_text(encoding="utf-8"))
    raw_source = (build_stream_url(robot_cfg["robot"], robot_cfg["stream"])
                  if args.source == "jetbot" else args.source)
    source = open_source(raw_source, robot_cfg["stream"] if robot_cfg else None)
    writer = raw_writer = robot_log_file = robot_log = det_log_file = det_log = None
    collision = None  # cv2.dnn net of scripts/train_collision.py's ONNX, same check as onboard/run.py
    jetbot = args.driver == "jetbot"
    if jetbot:
        base = f"http://{robot_cfg['robot']['host']}:{robot_cfg['robot']['port']}"
        driver = JetBotHttpDriver(base, DriveConfig(**robot_cfg["drive"]), rearm_after_s=REARM_AFTER_S)
        try:
            LOG.info("JetBot status: %s", driver.preflight())
        except Exception:
            driver.close()
            source.close()
            raise
        driver.send(MotionCommand(), stop_reason="STARTUP_SAFE")
        # Same controller and settings as on the Nano (onboard/modes.py), checked by scripts/sim_follow.py.
        controller = StagedFollowController(StagedControllerConfig(**robot_cfg["onboard"]["follow"]))
        pc = robot_cfg.get("pc") or {}
        cfg["detector"]["weights"] = pc.get("detector_weights", cfg["detector"]["weights"])
        onnx = Path(pc.get("collision_onnx", "models/onboard/collision_resnet18.onnx"))
        if onnx.exists():
            collision = cv2.dnn.readNetFromONNX(str(onnx))
            LOG.info("Obstacle check ON: %s", onnx)
        else:
            LOG.warning("No %s: obstacle check OFF (collect + train: docs/ONBOARD.md)", onnx)
        stamp = time.strftime("%Y%m%d_%H%M%S")  # real robot: always keep logs for debugging
        args.robot_log = args.robot_log or f"logs/pc_{stamp}_robot.csv"
        args.trace_csv = args.trace_csv or f"logs/pc_{stamp}_trace.csv"
        args.det_log = args.det_log or f"logs/pc_{stamp}_dets.csv"
        args.record_raw = args.record_raw or f"logs/pc_{stamp}_raw.mp4"  # replay offline: --source <mp4>
        LOG.info("Logs: %s, %s, %s, video %s", args.robot_log, args.trace_csv, args.det_log, args.record_raw)
    else:
        driver = MockRobotDriver()
        controller = FollowController(ControllerConfig())
    armed = not jetbot  # the real robot always starts SAFE
    max_lost_seconds = (float(robot_cfg["runtime"]["max_lost_seconds"])
                        if robot_cfg else args.max_lost_seconds)
    window = "JetBot LIVE (REAL MOTORS, M = arm)" if jetbot else "JetBot PC dry run (MOCK, no motors)"
    runtime = {"detections": [], "frame_id": 0, "lock_result": None,
               "session": None, "session_count": 0, "gt_target_id": None,
               "pending_event": "", "frame": None, "reference_crop": None,
               "display_scale": 1.0}
    trace = FollowTraceWriter(args.trace_csv) if args.trace_csv else None
    gt = None
    if args.gt_sequence:
        seq_path = Path(args.gt_sequence)
        if not (seq_path / "gt" / "gt.txt").exists():
            seq_path = Path(args.gt_root) / args.gt_sequence
        gt = GroundTruthIndex(seq_path, min_visibility=args.gt_min_visibility)
    if source.live:
        fps = float(robot_cfg["runtime"]["expected_fps"]) if robot_cfg else 15.0
    else:
        fps = (source.nominal_fps if source.nominal_fps and 1.0 <= source.nominal_fps <= 120.0
               else 30.0)
    if gt is not None and 1 <= gt.frame_rate <= 120:
        fps = gt.frame_rate  # Image sequences otherwise default to arbitrary 25 FPS.
    guard_distances = {"track_distance": args.guard_track_distance,
                       "recovery_distance": args.guard_recovery_distance,
                       "same_track_recovery_distance": args.guard_same_track_recovery_distance}
    # JetBot camera (low, wide, close range) needs looser Re-ID thresholds than MOT17.
    guard_distances.update((robot_cfg or {}).get("guard") or {})
    guarded = args.identity_guard == "on" and args.mode != "baseline"
    lock = (
        GuardedTargetLock(GuardConfig(
            confirm_frames=args.confirm_frames,
            same_track_confirm_frames=args.same_track_confirm_frames,
            min_final_clear_frames=args.guard_final_clear_frames,
            candidate_grace_frames=args.guard_grace_frames,
            max_lost_frames=max(1, int(max_lost_seconds * fps)),
            min_confidence=args.min_target_confidence,
            min_crop_quality=args.guard_min_quality,
            ambiguity_margin=args.guard_margin,
            max_overlap=args.guard_overlap,
            **guard_distances,
        ))
        if guarded else TargetLockManager(
            recovery_confirm_frames=args.confirm_frames,
            max_lost_frames=max(1, int(max_lost_seconds * fps)),
            min_confidence=args.min_target_confidence,
        )
    )
    dashboard = DashboardTelemetry()
    view_mode = args.dashboard_view

    def disarm(reason: str) -> None:
        nonlocal armed
        if armed:
            armed = False
            controller.reset()
            LOG.warning("MOTORS SAFE reason=%s", reason)
            dashboard.add_event(runtime["frame_id"], "MOTORS SAFE " + reason)
        driver.send(MotionCommand(), stop_reason=reason)

    def click(event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # imshow receives a scaled copy; map clicks back to raw camera pixels.
        frame = runtime["frame"]
        if frame is None:
            return
        point = map_display_click(x, y, runtime["display_scale"],
                                  dashboard_shape=frame.shape if args.ui == "dashboard" else None)
        if point is None:
            return
        cam_x, cam_y = point
        selected = select_at_point(runtime["detections"], cam_x, cam_y)
        if selected is not None:
            try:
                obs = TargetObservation.from_detection(selected)
                runtime["lock_result"] = (
                    lock.select(obs, runtime["frame_id"], runtime["detections"])
                    if guarded else lock.select(obs, runtime["frame_id"])
                )
                runtime["session_count"] += 1
                runtime["session"] = runtime["session_count"]
                runtime["pending_event"] = "SELECT"
                runtime["gt_target_id"] = None
                # UI-only snapshot; the Identity Guard keeps its own immutable
                # embedding anchor. This crop is NEVER fed back to inference.
                current = runtime["frame"]
                if current is not None:
                    x1, y1, x2, y2 = (int(round(v)) for v in selected["bbox"])
                    hh, ww = current.shape[:2]
                    x1, x2 = max(0, x1), min(ww, x2)
                    y1, y2 = max(0, y1), min(hh, y2)
                    runtime["reference_crop"] = (current[y1:y2, x1:x2].copy()
                                                  if x2 > x1 and y2 > y1 else None)
                dashboard.add_event(runtime["frame_id"], "TARGET SELECTED")
                if gt is not None:
                    gt_identity, quality = gt.match_box(
                        runtime["frame_id"] + args.gt_frame_offset, selected["bbox"])
                    runtime["gt_target_id"] = gt_identity
                    if gt_identity is None:
                        LOG.warning("Selected box has no unique GT match (%s); "
                                    "this session cannot be GT-scored", quality)
                    else:
                        LOG.info("Selection matched to MOT17 GT person %s", gt_identity)
                LOG.info("Selected target_id=%s", selected["target_id"])
            except ValueError as exc:
                LOG.warning("Cannot select target: %s", exc)

    try:
        pipeline = PersonIdentityPipeline(
            cfg, mode=args.mode, strategy=args.ablation, fps=fps,
            device=args.device, detector_confidence=args.confidence,
            guard_features=guarded,
        )
        if trace is not None:
            # Keep model settings alongside the frame-wise trace for reproducible A/B runs.
            details = {
                "protocol": "JetBot PC target-follow dry run (not official MOTChallenge)",
                "source": args.source,
                "mode": args.mode,
                "strategy": args.ablation,
                "detector_weights": cfg["detector"]["weights"],
                "detector_confidence": args.confidence,
                "reid_model": cfg["reid"]["v5"]["model_name"] if args.mode != "baseline" else None,
                "reid_checkpoint": cfg["reid"]["v5"]["checkpoint"] if args.mode != "baseline" else None,
                "identity_guard": guarded,
                "guard_track_distance": guard_distances["track_distance"],
                "guard_recovery_distance": guard_distances["recovery_distance"],
                "guard_overlap": args.guard_overlap,
                "gt_sequence": args.gt_sequence,
                "gt_frame_offset": args.gt_frame_offset,
            }
            if robot_cfg is not None:  # keep mock+file run.json unchanged
                details.update(driver=args.driver, robot_config=robot_cfg)
            trace.path.with_suffix(".run.json").write_text(
                json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window, click)
        if args.det_log:  # every detection every frame: what the guard could choose from
            Path(args.det_log).parent.mkdir(parents=True, exist_ok=True)
            det_log_file = Path(args.det_log).open("w", newline="", encoding="utf-8")
            det_log = csv.writer(det_log_file)
            det_log.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "conf", "crop_quality",
                              "ref_dist", "usable", "chosen"])
        if args.robot_log:
            path = Path(args.robot_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            robot_log_file = path.open("w", newline="", encoding="utf-8")
            robot_log = csv.writer(robot_log_file)
            robot_log.writerow(["frame", "t_wall_s", "frame_age_ms", "loop_ms", "state", "gate",
                                "armed", "forward", "turn", "left", "right", "link_ok",
                                 "phase", "cx", "h", "p_blocked"])
        frame_timeout = (robot_cfg["runtime"]["no_frame_timeout_s"]
                         if (robot_cfg and source.live) else 5.0)
        stale_s = robot_cfg["runtime"]["stale_frame_s"] if robot_cfg else 0.35
        lost_since = None
        last_time = time.perf_counter()
        last_camera_at = time.monotonic()
        camera_missing = False
        model_label = args.mode
        processed = 0
        while True:
            frame_start = time.perf_counter()
            packet = source.read(frame_timeout)
            now = time.monotonic()
            gate = ""
            if jetbot and armed:
                if driver.rearm_required:
                    gate = "LINK_TIMEOUT"
                elif source.live and max(
                    (packet.t_recv if packet else now) - last_camera_at,
                    now - packet.t_recv if packet else 0.0,
                ) >= REARM_AFTER_S:
                    gate = "CAMERA_TIMEOUT"
                if gate:
                    disarm(gate)
            if packet is None:
                if source.ended or not source.live:
                    LOG.info("Video source ended/unavailable; requested STOP")
                    break
                if not camera_missing:
                    LOG.warning("CAMERA_NO_FRAME frame=%d", processed)
                    camera_missing = True
                if jetbot:
                    driver.send(MotionCommand(), stop_reason="NO_FRAME" if armed else None)
                else:
                    driver.send(MotionCommand())
                runtime["detections"] = []
                if jetbot and args.ui == "dashboard" and runtime["frame"] is not None:
                    motor = MotorTelemetry(armed, driver.link_ok, None, driver.last_wheels, "NO_FRAME")
                    unavailable = render_dashboard_frame(
                        runtime["frame"], (), runtime["lock_result"], MotionCommand(), model_label,
                        telemetry=dashboard, view_mode=view_mode, motor=motor,
                    )
                    shown, runtime["display_scale"] = fit_display_frame(
                        unavailable, args.display_width, args.display_height)
                    cv2.imshow(window, shown)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if jetbot and armed and key in (ord("m"), 32):
                    disarm("OPERATOR_STOP")
                continue
            if camera_missing:
                LOG.info("CAMERA_RESUMED frame=%d gap_ms=%.1f", processed + 1,
                         1000 * (packet.t_recv - last_camera_at))
                camera_missing = False
            last_camera_at = packet.t_recv
            frame = packet.frame
            if args.record_raw and raw_writer is None:
                path = Path(args.record_raw)
                path.parent.mkdir(parents=True, exist_ok=True)
                raw_writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (frame.shape[1], frame.shape[0]))
                if not raw_writer.isOpened():
                    raise RuntimeError(f"Cannot write video: {path}")
            if raw_writer is not None:
                raw_writer.write(frame)  # before any rendering touches the frame
            processed += 1
            runtime["frame_id"] = processed
            runtime["frame"] = frame
            if gt is not None and processed == 1:
                gt.validate_frame_size(frame.shape[1], frame.shape[0])
            detections = pipeline.process(frame, processed)
            runtime["detections"] = detections
            result = lock.update(processed, detections)
            if det_log is not None:
                chosen = result.observation.track_id if result.observation else None
                for det in detections:
                    dist = lock._distance(det) if guarded else float("inf")
                    det_log.writerow([processed, det["track_id"], *("%.1f" % v for v in det["bbox"]),
                                      "%.3f" % det["confidence"], "%.3f" % det.get("crop_quality", -1),
                                      "%.3f" % dist if dist < 9 else "",
                                      int(lock._usable(det)) if guarded else "",
                                      int(det["track_id"] == chosen)])
            old_result = runtime["lock_result"]
            if old_result is None or old_result.state != result.state:
                LOG.info("Target state=%s reason=%s", result.state.value, result.reason)
            runtime["lock_result"] = result
            command = controller.command(result, frame.shape[1], frame.shape[0])
            # Safety gate; the trace/dashboard below must see the gated command.
            now = time.monotonic()
            if source.live:
                holding = result.state in (FollowState.LOST, FollowState.VERIFYING)
                lost_since = (lost_since or now) if holding else None
                if lost_since is not None and now - lost_since > max_lost_seconds:
                    result = lock.stop("Target lost timeout (wall clock)")
                    runtime["lock_result"] = result
                    lost_since = None
                    gate = "LOST_TIMEOUT"
                    LOG.info("Target state=%s reason=%s", result.state.value, result.reason)
                if now - packet.t_recv > stale_s:
                    gate = gate or "STALE_FRAME"
            if jetbot and armed:
                if result.state == FollowState.STOPPED:
                    disarm("LOST_TIMEOUT")
                    gate = "LOST_TIMEOUT"
                elif driver.rearm_required:
                    disarm("LINK_TIMEOUT")
                    gate = "LINK_TIMEOUT"
                elif source.live and now - packet.t_recv >= REARM_AFTER_S:
                    disarm("CAMERA_TIMEOUT")
                    gate = "CAMERA_TIMEOUT"
            p_blocked = None
            if collision is not None and command.forward > 0:
                collision.setInput(reid_batch([frame], (224, 224)))
                logits = collision.forward()[0]
                e = np.exp(logits - logits.max())
                p_blocked = float(e[0] / e.sum())  # ImageFolder class order: blocked, free
                if p_blocked >= robot_cfg["onboard"]["collision_threshold"]:
                    command = MotionCommand(turn=command.turn)  # blocked: turning still allowed
                    controller.phase = "BLOCKED"
            if not armed:
                gate = gate or "SAFE"
            if gate:
                command = MotionCommand()
            if jetbot:
                reason = gate or result.state.value
                driver.send(command, stop_reason=reason if armed and command == MotionCommand() else None)
            else:
                driver.send(command)
            diagnostics = getattr(lock, "diagnostics", None)
            if trace is not None:
                trace.write(processed, fps, runtime["session"], runtime["gt_target_id"],
                            result, command, diagnostics,
                            event=runtime["pending_event"])
                runtime["pending_event"] = ""
            model_label = (args.mode if args.mode == "baseline" else
                           f"{args.mode} / {cfg['reid']['v5']['model_name']}")
            if args.ui == "dashboard" and args.mode != "baseline":
                model_label += f" / {args.ablation}"
            age_ms = 1000 * (time.monotonic() - packet.t_recv)
            motor = MotorTelemetry(armed, driver.link_ok, age_ms, driver.last_wheels, gate) if jetbot else None
            if args.ui == "dashboard":
                dashboard.observe(
                    frame_id=processed, result=result, people=len(detections),
                    elapsed_s=time.perf_counter() - frame_start,
                )
                rendered = render_dashboard_frame(
                    frame, detections, result, command, model_label,
                    diagnostics=diagnostics, telemetry=dashboard,
                    view_mode=view_mode, reference_crop=runtime["reference_crop"],
                    guard_config=lock.config if guarded else None, motor=motor,
                )
            else:
                rendered = draw_frame(frame, detections, result, command, model_label, diagnostics)
            if args.record_video and writer is None:
                path = Path(args.record_video)
                path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (rendered.shape[1], rendered.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot write video: {path}")
            if writer is not None:
                writer.write(rendered)
            shown, runtime["display_scale"] = fit_display_frame(
                rendered, args.display_width, args.display_height)
            if jetbot and args.ui == "compact":
                left, right = driver.last_wheels
                text = (f"{'ARMED' if armed else 'SAFE'} | link {'OK' if driver.link_ok else 'DOWN'} | "
                        f"age {age_ms:.0f} ms | L {left:+.2f} R {right:+.2f} | {gate}")
                color = (0, 0, 255) if armed else (0, 200, 0)
                cv2.rectangle(shown, (0, 0), (shown.shape[1], 26), (0, 0, 0), -1)
                cv2.putText(shown, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            if processed == 1 and args.ui == "dashboard":
                cv2.resizeWindow(window, shown.shape[1], shown.shape[0])
            cv2.imshow(window, shown)
            if robot_log is not None:
                wheels = driver.last_wheels if jetbot else ("", "")
                robot_log.writerow([
                    processed, f"{time.perf_counter() - last_time:.3f}", f"{age_ms:.1f}",
                    f"{1000 * (time.perf_counter() - frame_start):.1f}", result.state.value, gate,
                    int(armed), command.forward, command.turn, wheels[0], wheels[1],
                    int(driver.link_ok) if jetbot else "", getattr(controller, "phase", ""),
                    *(("%.3f" % ((box[0] + box[2]) / (2 * frame.shape[1])),
                       "%.3f" % ((box[3] - box[1]) / frame.shape[0]))
                      if (box := result.observation and result.observation.bbox) else ("", "")),
                    "" if p_blocked is None else "%.2f" % p_blocked])
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("m") and jetbot:
                if armed:
                    disarm("OPERATOR_DISARM")
                elif gate in ("LINK_TIMEOUT", "CAMERA_TIMEOUT", "LOST_TIMEOUT"):
                    LOG.warning("MOTORS SAFE: clear the safety condition before arming")
                elif source.live and time.monotonic() - packet.t_recv > stale_s:
                    LOG.warning("MOTORS SAFE: wait for fresh camera frames before arming")
                elif result.state == FollowState.STOPPED:
                    LOG.warning("MOTORS SAFE: select a target before arming")
                elif driver.try_rearm():
                    armed = True
                    LOG.warning("MOTORS ARMED")
                    dashboard.add_event(processed, "MOTORS ARMED")
                else:
                    LOG.warning("MOTORS SAFE: wait for the agent connection before arming")
            if key in (9, ord("d")) and args.ui == "dashboard":
                view_mode = "research" if view_mode == "presentation" else "presentation"
                dashboard.add_event(processed, "VIEW " + view_mode.upper())
            elif key == ord("a") and guarded:
                # Operator confirms the box is the right person; adds e.g. their back view.
                try:
                    views = lock.add_view(processed, detections)
                    dashboard.add_event(processed, f"VIEW ADDED ({views})")
                    runtime["pending_event"] = "ADD_VIEW"
                    LOG.info("Reference view added: %d views", views)
                except ValueError as exc:
                    LOG.warning("Cannot add view: %s", exc)
            elif key == ord("r"):
                lock.reset()
                runtime["reference_crop"] = None
                dashboard.add_event(processed, "RESET")
                runtime["session"] = runtime["gt_target_id"] = None
                runtime["pending_event"] = "RESET"
                if jetbot:
                    disarm("OPERATOR_RESET")
                else:
                    driver.send(MotionCommand())
            elif key == 32:
                lock.stop("Operator emergency stop (reset or click to reselect)")
                dashboard.add_event(processed, "MANUAL STOP")
                if jetbot:
                    disarm("OPERATOR_STOP")
                else:
                    driver.send(MotionCommand())
        elapsed = time.perf_counter() - last_time
        LOG.info("Frames: %d, mean pipeline FPS: %.1f, last command: %s",
                 processed, processed / elapsed if elapsed else 0, driver.last_command)
    finally:
        driver.close()  # Always request zero on normal exit / exception.
        if trace is not None:
            trace.close()
        source.close()
        if writer is not None:
            writer.release()
        if raw_writer is not None:
            raw_writer.release()
        if robot_log_file is not None:
            robot_log_file.close()
        if det_log_file is not None:
            det_log_file.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive JetBot follow demo (AI on PC; "
                                                 "--driver jetbot drives REAL motors)")
    parser.add_argument("--source", default="0",
                        help="Webcam index, local video path, http(s) MJPEG URL, or 'jetbot' "
                             "(stream URL built from --robot-config)")
    parser.add_argument("--driver", choices=("mock", "jetbot"), default="mock",
                        help="mock = no motors (default); jetbot = real robot over HTTP")
    parser.add_argument("--robot-config", default="configs/jetbot.yaml")
    parser.add_argument("--record-raw", default=None, metavar="PATH",
                        help="Record raw camera frames (no dashboard) for offline replay")
    parser.add_argument("--det-log", default=None, metavar="PATH",
                        help="Per-detection CSV (track, box, confidence, crop quality, Re-ID distance)")
    parser.add_argument("--robot-log", default=None, metavar="PATH",
                        help="Per-frame robot diagnostics CSV")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=("baseline", "v5", "v5_1"), default="v5")
    parser.add_argument("--ablation", choices=sorted(IdentityManagerV5.STRATEGIES),
                        default="adaptive_fusion")
    parser.add_argument("--device", default="cpu", help="e.g. cpu, cuda:0 (default CPU)")
    parser.add_argument("--reid-model", choices=tuple(REID_CHECKPOINTS), default=None,
                        help="V5/V5.1 only: choose a matching OSNet MSMT17 checkpoint; "
                             "omitted = use the configured baseline x0.5")
    parser.add_argument("--confidence", type=float, default=0.10,
                        help="YOLO confidence threshold; use >= tracker low threshold")
    parser.add_argument("--confirm-frames", type=int, default=5,
                        help="Clear confirmations required for a NEW track ID")
    parser.add_argument("--same-track-confirm-frames", type=int, default=2,
                        help="Clear confirmations to restore original trusted track")
    parser.add_argument("--guard-final-clear-frames", type=int, default=2,
                        help="Consecutive unambiguous frames required at completion")
    parser.add_argument("--guard-grace-frames", type=int, default=2,
                        help="Max uncertain frames allowed in pending confirmation")
    parser.add_argument("--max-lost-seconds", type=float, default=5.0)
    parser.add_argument("--min-target-confidence", type=float, default=0.35)
    parser.add_argument("--record-video", default=None, metavar="PATH")
    parser.add_argument("--ui", choices=("dashboard", "compact"), default="dashboard",
                        help="Dashboard visualization or original compact sidebar")
    parser.add_argument("--dashboard-view", choices=("presentation", "research"),
                        default="presentation", help="Initial dashboard view; TAB/D toggles live")
    parser.add_argument("--display-width", type=int, default=1600,
                        help="Limit displayed image width (recording stays full resolution)")
    parser.add_argument("--display-height", type=int, default=900,
                        help="Limit displayed image height (recording stays full resolution)")
    parser.add_argument("--identity-guard", choices=("on", "off"), default="on",
                        help="Frozen-reference Re-ID safety gate (default on for V5/V5.1)")
    parser.add_argument("--guard-track-distance", type=float, default=0.32)
    parser.add_argument("--guard-recovery-distance", type=float, default=0.26)
    parser.add_argument("--guard-same-track-recovery-distance", type=float, default=0.28)
    parser.add_argument("--guard-margin", type=float, default=0.08)
    parser.add_argument("--guard-overlap", type=float, default=0.35)
    parser.add_argument("--guard-min-quality", type=float, default=0.30)
    parser.add_argument("--trace-csv", default=None,
                        help="Write frame-wise safety/identity/controller diagnostics")
    parser.add_argument("--gt-sequence", default=None,
                        help="MOT17 sequence name/path for optional GT attribution")
    parser.add_argument("--gt-root", default="data/datasets/MOT17/train")
    parser.add_argument("--gt-min-visibility", type=float, default=0.20,
                        help="Minimum MOT17 GT visibility for evaluation/selection")
    parser.add_argument("--gt-frame-offset", type=int, default=0,
                        help="Shift video frame indices to GT indices (usually 0)")
    args = parser.parse_args()
    if args.mode == "baseline" and args.reid_model is not None:
        parser.error("--reid-model requires --mode v5 or v5_1")
    if args.driver == "jetbot" and args.gt_sequence:
        parser.error("--gt-sequence cannot be used with --driver jetbot")
    if args.gt_sequence and not args.trace_csv:
        parser.error("--gt-sequence requires --trace-csv")
    if args.display_width < 640 or args.display_height < 480:
        parser.error("--display-width >= 640 and --display-height >= 480 are required")
    if not 0 <= args.confidence <= 1 or args.max_lost_seconds <= 0:
        parser.error("--confidence must be in [0,1]; --max-lost-seconds must be > 0")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run(args)


if __name__ == "__main__":
    main()
