import json
from pathlib import Path

import numpy as np

from src.evaluation import inference_cache as ic


def test_frame_range_halves_cover_sequence_without_overlap():
    assert ic.frame_range(600, None) == (0, 600)
    assert ic.frame_range(600, "first") == (0, 300)
    assert ic.frame_range(525, "second") == (262, 525)


def _cfg(tmp_path):
    tracker = tmp_path / "bt.yaml"
    tracker.write_text("tracker_type: bytetrack\n", encoding="utf-8")
    return {"detector": {"weights": "w.pt", "confidence": 0.1, "iou": 0.5, "image_size": 640,
                         "classes": [0], "tracker": str(tracker), "device": 0},
            "reid": {"v5": {"model_name": "osnet_x0_5", "checkpoint": "none.pth", "image_size": [256, 128]}}}


def test_cache_roundtrip_and_hit(tmp_path, monkeypatch):
    calls = []

    def fake_build(paths, cfg, key, device):
        calls.append(len(paths))
        rows = [[2, 7, 0, 0, 10, 20, 0.9, 0.8, 0], [2, 8, 5, 5, 9, 9, 0.2, np.nan, -1]]
        return {"rows": np.asarray(rows, float), "embeddings": np.ones((1, 4), np.float32),
                "meta": json.dumps({"key": key, "width": 10, "height": 20, "frames": 2, "build_seconds": 1.0})}

    monkeypatch.setattr(ic, "_build", fake_build)
    paths = [Path("000001.jpg"), Path("000002.jpg"), Path("000003.jpg")]
    cfg = _cfg(tmp_path)
    for expect_cached in (False, True):
        meta, frames = ic.load_or_build(paths, "SEQ", cfg, tmp_path / "cache", 0, 2, 28, 0.35)
        assert meta["cached"] is expect_cached
        assert sorted(frames) == [1, 2] and frames[1] == []
        with_emb, without = frames[2]
        assert with_emb["track_id"] == 7 and with_emb["crop_quality"] == 0.8
        assert with_emb["embedding"].shape == (4,)
        assert "embedding" not in without
    assert calls == [2]  # second call read the file, no inference
    cfg["detector"]["confidence"] = 0.35  # any setting change -> different cache file
    assert ic.load_or_build(paths, "SEQ", cfg, tmp_path / "cache", 0, 2, 28, 0.35)[0]["cached"] is False
