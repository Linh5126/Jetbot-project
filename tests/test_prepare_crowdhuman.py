import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_crowdhuman import yolo_lines  # noqa: E402


def test_full_body_boxes_clipped_and_ignored_regions_dropped():
    boxes = [
        {"tag": "person", "fbox": [-10, 20, 60, 80], "extra": {}},       # clipped at the left edge
        {"tag": "person", "fbox": [10, 10, 20, 40], "extra": {"ignore": 1}},
        {"tag": "mask", "fbox": [0, 0, 50, 50]},
        {"tag": "person", "fbox": [99, 50, 30, 30]},                     # only 1 px inside -> dropped
    ]
    lines = yolo_lines(boxes, width=100, height=200)
    assert lines == ["0 0.250000 0.300000 0.500000 0.400000"]
