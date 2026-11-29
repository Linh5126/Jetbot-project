import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from guard_mot17 import score  # noqa: E402


def test_followed_box_is_scored_against_gt():
    gt = {7: [0, 0, 10, 20], 9: [50, 0, 60, 20]}
    assert score([0, 0, 10, 20], gt, target=7) == "correct"
    assert score([51, 0, 61, 20], gt, target=7) == "wrong"
    assert score([100, 100, 110, 120], gt, target=7) == "unmatched"
    assert score([0, 0, 10, 20], {}, target=7) == "unmatched"
