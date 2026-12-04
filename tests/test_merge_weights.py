import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_weights import interpolate  # noqa: E402


def test_interpolate_blends_and_keeps_person_row_of_class_head():
    base = {"conv": torch.zeros(2, 2), "head": torch.arange(80.0).reshape(80, 1), "n": torch.tensor(5)}
    tuned = {"conv": torch.ones(2, 2), "head": torch.full((1, 1), 10.0), "n": torch.tensor(7)}
    out = interpolate(base, tuned, 0.25)
    assert torch.allclose(out["conv"], torch.full((2, 2), 0.25))
    assert out["head"].shape == (1, 1) and out["head"].item() == 2.5  # 0.75 * row 0 (= 0) + 0.25 * 10
    assert out["n"].item() == 7
