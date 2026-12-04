"""Blend the COCO detector with its CrowdHuman fine-tune (WiSE-FT, Wortsman et al., CVPR 2022).

    python scripts/merge_weights.py --alpha 0.5    # -> runs/crowdhuman/yolo26s/weights/wise_a50.pt

Why: fine-tuning only on CrowdHuman (eye-level street scenes) made YOLO26s forget views it handled
before, e.g. the robot camera looking up at a close, tilted, bottom-cut person (replay 27/11, frames
699-828: COCO finds the target, the fine-tune finds nobody). Averaging the two weight sets keeps
most of the fine-tune's gain while restoring the original model's robustness, at no training cost.
weights = (1 - alpha) * COCO + alpha * fine-tune. The COCO class head has 80 outputs; only its
'person' row (class 0) is used, so the result is a one-class person detector like the fine-tune.
Averaged weights no longer match the averaged BatchNorm statistics (the blend detects nothing without
this step), so the BatchNorm running mean/var are re-estimated on --calib-images CrowdHuman train images.
"""
import argparse
import copy
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def interpolate(base, tuned, alpha):
    """State dicts -> (1 - alpha) * base + alpha * tuned; base tensors with more rows (class heads) keep row 0."""
    out = {}
    for key, value in tuned.items():
        old = base[key]
        if old.shape != value.shape:
            old = old[:value.shape[0]]  # 80-class COCO head -> its person row
        if not value.is_floating_point():
            out[key] = value  # e.g. BatchNorm num_batches_tracked
        else:
            out[key] = ((1 - alpha) * old.float() + alpha * value.float()).to(value.dtype)
    return out


@torch.no_grad()
def recalibrate_bn(model, images, imgsz=640, batch=16, device="cuda:0"):
    """Re-estimate BatchNorm running stats with a cumulative average over images (letterboxed, RGB, 0-1)."""
    model = model.float().to(device).eval()
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average over all batches
        bn.train()
    for i in range(0, len(images), batch):
        x = np.stack([letterbox(cv2.imread(str(p)), imgsz) for p in images[i:i + batch]])
        model(torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float().div(255))
    for bn in bns:
        bn.momentum = 0.03
        bn.eval()
    return model.cpu().half()


def letterbox(img, size):
    scale = size / max(img.shape[:2])
    img = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)))
    out = np.full((size, size, 3), 114, np.uint8)
    out[:img.shape[0], :img.shape[1]] = img
    return out[:, :, ::-1].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", default=str(ROOT / "yolo26s.pt"))
    parser.add_argument("--tuned", default=str(ROOT / "runs" / "crowdhuman" / "yolo26s" / "weights" / "best.pt"))
    parser.add_argument("--alpha", type=float, default=0.5, help="0 = COCO model, 1 = fine-tune")
    parser.add_argument("--out", default=None)
    parser.add_argument("--calib-images", type=int, default=512, help="CrowdHuman train images for BatchNorm stats")
    parser.add_argument("--calib-dir", default=str(ROOT / "data" / "datasets" / "crowdhuman_640" / "images" / "train"))
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be in [0, 1]")
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    tuned = torch.load(args.tuned, map_location="cpu", weights_only=False)
    ckpt = copy.deepcopy(tuned)
    model = ckpt["model"]
    model.load_state_dict(interpolate(base["model"].state_dict(), tuned["model"].state_dict(), args.alpha))
    if args.calib_images:
        images = sorted(Path(args.calib_dir).glob("*.jpg"))
        images = [images[i] for i in np.random.default_rng(0).choice(len(images), args.calib_images, replace=False)]
        model = ckpt["model"] = recalibrate_bn(model, images)
    model.names = {0: "person"}
    ckpt.update(ema=None, optimizer=None, wise_ft=dict(alpha=args.alpha, base=args.base, tuned=args.tuned))
    out = Path(args.out or Path(args.tuned).with_name("wise_a%02d.pt" % round(args.alpha * 100)))
    torch.save(ckpt, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
