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


def test_coco_rehearsal_keeps_only_person_boxes():
    from prepare_coco_person import person_lines
    text = "0 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.1 0.1\n10 0.3 0.3 0.1 0.1\n0 0.2 0.2 0.1 0.3\n"
    assert person_lines(text) == ["0 0.5 0.5 0.2 0.4", "0 0.2 0.2 0.1 0.3"]
