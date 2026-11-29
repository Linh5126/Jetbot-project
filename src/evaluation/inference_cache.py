"""Cache of the expensive MOT17 inference: YOLO + ByteTrack boxes and OSNet embeddings per frame.

Identity managers, the Identity Guard and the metrics take seconds; detection and Re-ID take minutes.
One cache file holds, for one sequence and frame range, every tracked box plus an embedding and crop
quality for every box eligible for Re-ID (tall and confident enough). Consumers pick the subset they
need (the V5 benchmark embeds a track only every `embedding_interval` frames, the Guard every frame),
so V5, V5.1 and scripts/guard_mot17.py share one cache per detector setting.

The key covers everything that changes the cached numbers: detector weights (file hash), confidence,
IoU, image size, classes, tracker YAML, Re-ID model and checkpoint hash, Re-ID input size, and the
eligibility thresholds. Change any of them and a new cache is built. Files are written atomically,
so an interrupted build never leaves a half-written cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from src.reid.crop_quality import score_person_crop_quality

CACHE_VERSION = 1


def frame_range(n_frames: int, half: str | None) -> tuple[int, int]:
    """-> 0-based [lo, hi) slice of a sequence: whole, first half or second half (ByteTrack val-half style)."""
    mid = n_frames // 2
    return {None: (0, n_frames), "first": (0, mid), "second": (mid, n_frames)}[half]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(cfg: dict, min_box_height: float, min_embedding_confidence: float) -> dict:
    det, reid = cfg["detector"], cfg["reid"]["v5"]
    weights, checkpoint = Path(det["weights"]), Path(reid["checkpoint"])
    return {
        "version": CACHE_VERSION,
        "weights": weights.name,
        "weights_sha256": _sha256(weights) if weights.is_file() else None,
        "confidence": float(det["confidence"]),
        "iou": float(det["iou"]),
        "image_size": int(det["image_size"]),
        "classes": list(det["classes"]),
        "tracker": Path(det["tracker"]).read_text(encoding="utf-8"),
        "reid_model": reid["model_name"],
        "reid_checkpoint_sha256": _sha256(checkpoint) if checkpoint.is_file() else None,
        "reid_image_size": list(reid.get("image_size", [256, 128])),
        "min_box_height": float(min_box_height),
        "min_embedding_confidence": float(min_embedding_confidence),
    }


def cache_path(root: Path, key: dict, seq_name: str, lo: int, hi: int) -> Path:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    stem = Path(key["weights"]).stem
    return Path(root) / f"{stem}_c{key['confidence']:g}_s{key['image_size']}_{digest}" / f"{seq_name}_{lo + 1}-{hi}.npz"


def _build(frame_paths, cfg, key, device):
    from ultralytics import YOLO

    from src.reid.osnet_embedder import OSNetEmbedder
    from src.runtime.person_pipeline import extract_tracks

    det_cfg, reid = cfg["detector"], cfg["reid"]["v5"]
    model = YOLO(det_cfg["weights"])
    embedder = OSNetEmbedder(model_name=reid["model_name"], model_path=Path(reid["checkpoint"]),
                             require_checkpoint=True, device=reid.get("device", device),
                             image_size=tuple(key["reid_image_size"]))
    tracker = str(Path(det_cfg["tracker"]).resolve())
    rows, embeddings, width, height = [], [], 0, 0
    started = time.perf_counter()
    for path in frame_paths:
        frame_id, frame = int(path.stem), cv2.imread(str(path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        result = model.track(source=frame, persist=True, tracker=tracker, classes=det_cfg["classes"],
                             conf=key["confidence"], iou=key["iou"], imgsz=key["image_size"],
                             device=det_cfg["device"], verbose=False)[0]
        crops, crop_rows = [], []
        for det in extract_tracks(result):
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            row = [frame_id, det["track_id"], *det["bbox"], det["confidence"], np.nan, -1]
            crop = frame[y1:y2, x1:x2]
            if (y2 - y1) >= key["min_box_height"] and det["confidence"] >= key["min_embedding_confidence"] and crop.size:
                row[7] = score_person_crop_quality(crop, det["bbox"], frame.shape, det["confidence"])["score"]
                crops.append(crop)
                crop_rows.append(row)
            rows.append(row)
        if crops:
            for row, vector in zip(crop_rows, embedder(crops)):
                row[8] = len(embeddings)
                embeddings.append(np.asarray(vector, dtype=np.float32))
    elapsed = time.perf_counter() - started
    return {
        "rows": np.asarray(rows, dtype=np.float64).reshape(-1, 9),
        "embeddings": np.asarray(embeddings, dtype=np.float32).reshape(len(embeddings), -1),
        "meta": json.dumps({"key": key, "width": width, "height": height, "frames": len(frame_paths),
                            "build_seconds": round(elapsed, 3)}),
    }


def load_or_build(frame_paths, seq_name, cfg, root, lo, hi, min_box_height, min_embedding_confidence,
                  device="cuda:0", use_cache=True):
    """-> (meta, {frame_id: [detection dict]}) for frame_paths[lo:hi].

    Each detection: track_id, bbox, confidence, and, when eligible for Re-ID, embedding + crop_quality.
    meta: width, height, frames, build_seconds (inference time when the cache was built), cached (bool).
    """
    key = cache_key(cfg, min_box_height, min_embedding_confidence)
    path = cache_path(root, key, seq_name, lo, hi)
    cached = use_cache and path.is_file()
    if cached:
        with np.load(path, allow_pickle=False) as data:
            data = {k: data[k] for k in data.files}
    else:
        data = _build(frame_paths[lo:hi], cfg, key, device)
        if use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez(tmp, **data)
            os.replace(tmp, path)
    meta = dict(json.loads(str(data["meta"])), cached=cached, path=str(path))
    frames = {int(p.stem): [] for p in frame_paths[lo:hi]}
    for row in data["rows"]:
        det = {"track_id": int(row[1]), "bbox": [float(v) for v in row[2:6]], "confidence": float(row[6])}
        if row[8] >= 0:
            det["embedding"] = data["embeddings"][int(row[8])]
            det["crop_quality"] = float(row[7])
        frames[int(row[0])].append(det)
    return meta, frames
