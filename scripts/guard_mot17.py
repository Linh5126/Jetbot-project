"""Measure the robot's follow decision on MOT17: how often it is allowed to drive while on the wrong person.

    python scripts/guard_mot17.py
    python scripts/guard_mot17.py --sequence MOT17-09-FRCNN --max-frames 200
    python scripts/guard_mot17.py --half first      # tune here ...
    python scripts/guard_mot17.py --half second     # ... report here

Detector + Re-ID output is shared with main.py through outputs/cache (src/evaluation/inference_cache.py),
so after the first run of a detector setting this takes about a minute.

The MOT17 benchmark (main.py) scores the identity manager alone. The robot adds the Identity Guard on
top, which may refuse to drive. Here every GT pedestrian is selected, like an operator click, at the first
frame where it matches a detection (IoU >= 0.5) that the Guard accepts. From then until the person's last
GT frame, each variant decides per frame whether to follow, and which box:
  bytetrack    follow the selected ByteTrack track ID whenever it exists
  v5           follow the selected V5 identity-manager ID (adaptive fusion)
  guard        GuardedTargetLock, robot thresholds, 27/11 robot features off
  guard_robot  GuardedTargetLock exactly as configs/jetbot.yaml (what the robot runs)
A followed box is scored against GT (IoU >= 0.5): correct person, wrong person, or no GT person.
  wrong rate  wrong / (correct + wrong)       risk of driving after someone else
  coverage    correct / frames the person is in GT after selection (includes fully occluded frames)
GT is used only for selection and scoring, never by the variants.
"""
import argparse
import configparser
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.mot17 import discover_sequences, read_mot_gt  # noqa: E402
from src.evaluation.inference_cache import frame_range, load_or_build  # noqa: E402
from src.following.guarded_lock import GuardConfig, GuardedTargetLock  # noqa: E402
from src.following.target_lock import TargetObservation  # noqa: E402
from src.identity.manager_v5 import IdentityManagerV5  # noqa: E402

VARIANTS = ("bytetrack", "v5", "guard", "guard_robot")
FROZEN = dict(continuity_distance=0.0, auto_views=0, blind_frames=0)  # same as scripts/replay_log.py


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.0


def score(box, gt_frame, target, min_iou=0.5):
    """-> 'correct' / 'wrong' / 'unmatched' for a followed box against {gt_id: box} of that frame."""
    best_id, best = None, min_iou
    for gid, gbox in gt_frame.items():
        v = iou(box, gbox)
        if v >= best:
            best_id, best = gid, v
    if best_id is None:
        return "unmatched"
    return "correct" if best_id == target else "wrong"


def detect(seq_dir, cfg, device, max_frames, half, use_cache=True):
    """-> fps, image height, {frame_id: detections with track_id, target_id (V5 adaptive), embedding}."""
    ini = configparser.ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    fps = float(ini["Sequence"].get("frameRate", 30))
    height = float(ini["Sequence"].get("imHeight", 1080))
    paths = sorted((seq_dir / "img1").glob("*.jpg"), key=lambda p: int(p.stem))[:max_frames]
    lo, hi = frame_range(len(paths), half)
    ident = cfg["identity"]["v5"]
    _, frames = load_or_build(paths, seq_dir.name, cfg, ROOT / "outputs" / "cache", lo, hi,
                              min_box_height=float(ident.get("min_box_height", 28)),
                              min_embedding_confidence=float(ident.get("min_embedding_confidence", 0.35)),
                              device=device, use_cache=use_cache)
    # V5 identity IDs, fed with the same cadence as live inference (PersonIdentityPipeline / main.py)
    manager = IdentityManagerV5(fps=fps, strategy="adaptive_fusion", **ident)
    interval = max(1, int(cfg["reid"]["v5"].get("embedding_interval", 3)))
    for fid, dets in frames.items():
        feats = {d["track_id"]: d["embedding"] for d in dets if "embedding" in d
                 and (fid % interval == 0 or not manager.has_track(d["track_id"]))}
        ids = manager.update(fid, dets, feats)
        for d in dets:
            d["target_id"] = int(ids[d["track_id"]])
    return fps, height, frames


def guard_config(robot, fps, variant):
    base = dict(confirm_frames=5, same_track_confirm_frames=2, min_final_clear_frames=2,
                candidate_grace_frames=2, max_lost_frames=max(1, int(robot["runtime"]["max_lost_seconds"] * fps)),
                min_confidence=0.35, min_crop_quality=0.30, ambiguity_margin=0.08, max_overlap=0.35)
    base.update(robot.get("guard") or {})
    return GuardConfig(**dict(base, **(FROZEN if variant == "guard" else {})))


def run_target(target, frames, gt, robot, fps, trace=None):
    """-> ({variant: Counter}, selected box) for one GT person, or None when it never becomes selectable.

    trace: optional list, gets (frame_id, {variant: followed box or None}, guard_robot state) per frame."""
    for start, dets in frames.items():
        if target not in gt.get(start, {}):
            continue
        best = max(dets, key=lambda d: iou(d["bbox"], gt[start][target]), default=None)
        if best is None or iou(best["bbox"], gt[start][target]) < 0.5:
            continue
        locks = {v: GuardedTargetLock(guard_config(robot, fps, v)) for v in ("guard", "guard_robot")}
        try:
            for lock in locks.values():
                lock.select(TargetObservation.from_detection(best), start, dets)
        except ValueError:
            continue  # weak crop / overlapping person: an operator could not lock here either
        break
    else:
        return None
    last = max(f for f in gt if target in gt[f])
    out = {v: Counter() for v in VARIANTS}
    for fid in (f for f in frames if start < f <= last):
        dets, gt_frame = frames[fid], gt.get(fid, {})
        present = target in gt_frame
        boxes = {
            "bytetrack": next((d["bbox"] for d in dets if d["track_id"] == best["track_id"]), None),
            "v5": next((d["bbox"] for d in dets if d["target_id"] == best["target_id"]), None),
        }
        for name, lock in locks.items():
            res = lock.update(fid, dets)
            boxes[name] = res.observation.bbox if res.may_follow and res.observation else None
        if trace is not None:
            trace.append((fid, dict(boxes), res.state.value))  # res: the last lock, guard_robot
        for name, box in boxes.items():
            out[name]["present"] += present
            if box is not None:
                out[name][score(box, gt_frame, target)] += 1
    return out, best["bbox"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--robot-config", default=str(ROOT / "configs" / "jetbot.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=1280, help="detector input; MOT17 is 1920x1080")
    parser.add_argument("--sequence", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--detector-confidence", type=float, default=0.10, help="same as main.py --detector-confidence")
    parser.add_argument("--weights", default=None, help="detector weights instead of configs/config.yaml's")
    parser.add_argument("--half", choices=("first", "second"), default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--csv", default=None, help="default outputs/guard_mot17[_<half>].csv")
    args = parser.parse_args()
    os.chdir(ROOT)  # config paths (weights, checkpoints, tracker) are relative to the project root
    args.csv = args.csv or str(ROOT / "outputs" / ("guard_mot17%s.csv" % ("_" + args.half if args.half else "")))
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg["detector"]["image_size"] = args.image_size
    cfg["detector"]["confidence"] = args.detector_confidence
    if args.weights:
        cfg["detector"]["weights"] = args.weights
    robot = yaml.safe_load(Path(args.robot_config).read_text(encoding="utf-8"))
    data = cfg["dataset"]
    seqs = discover_sequences(ROOT / data["root"], data["split"], data["sequence_suffix"])
    if args.sequence:
        seqs = [s for s in seqs if s.name == args.sequence]
    rows, skipped = [], 0
    for seq in seqs:
        fps, height, frames = detect(seq, cfg, args.device, args.max_frames, args.half, not args.no_cache)
        gt = {}
        for fid, gid, box in read_mot_gt(seq / "gt" / "gt.txt"):
            if fid in frames:  # only the evaluated half
                gt.setdefault(fid, {})[gid] = box
        targets = sorted({gid for f in gt.values() for gid in f})
        for target in targets:
            res = run_target(target, frames, gt, robot, fps)
            if res is None:
                skipped += 1
                continue
            res, box = res
            for name, c in res.items():
                rows.append(dict(sequence=seq.name, target=target, variant=name,
                                 select_height=round((box[3] - box[1]) / height, 3), present=c["present"],
                                 correct=c["correct"], wrong=c["wrong"], unmatched=c["unmatched"]))
        print("%s: %d frames, %d GT people" % (seq.name, len(frames), len(targets)), flush=True)
    df = pd.DataFrame(rows)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    print("selected %d people, %d never selectable (no detection / weak crop / overlapped)"
          % (df.target.groupby(df.sequence).nunique().sum(), skipped))
    for label, part in (("all people", df), ("people >= 1/3 frame height at selection (robot range)",
                                             df[df.select_height >= 1 / 3])):
        print("--", label)
        summarize(part)


def summarize(df):
    for name in VARIANTS:
        d = df[df.variant == name]
        s = d[["present", "correct", "wrong", "unmatched"]].sum()
        print("%-12s wrong rate %5.1f%%  coverage %5.1f%%  people ever followed wrongly %3d/%d  no-GT box %d" % (
            name, 100 * s.wrong / max(1, s.correct + s.wrong), 100 * s.correct / max(1, s.present),
            (d.wrong > 0).sum(), len(d), s.unmatched))


if __name__ == "__main__":
    main()
