"""Draw the README figures from MOT17 frames (real pedestrians) and the cached detector + Re-ID output.

    python scripts/make_readme_figures.py      # -> docs/figures/{hero,guard-example,detector-compare}.jpg

Reads the inference cache written by the second-half runs, so run these first (about 13 min each when uncached):
    python main.py --mode v5_1 --all-sequences --detector-confidence 0.10 --image-size 1280 --half second ...
        once with configs/config.yaml's weights and once with --weights runs/crowdhuman/yolo26s/weights/best.pt
MOT17 images are CC BY-NC-SA 3.0 (motchallenge.net); the README credits them.
"""
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from guard_mot17 import detect, iou, run_target, score  # noqa: E402
from src.data.mot17 import read_mot_gt  # noqa: E402

FINE_TUNED = "runs/crowdhuman/yolo26s/weights/best.pt"
OUT = ROOT / "docs" / "figures"
FONT = "C:/Windows/Fonts/arialbd.ttf"  # shortcut: Windows font with Vietnamese glyphs, pass another path on Linux
GREEN, ORANGE, RED, GREY = (40, 190, 90), (255, 150, 30), (230, 50, 50), (200, 200, 200)


def config(weights=None):
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg["detector"].update(image_size=1280, confidence=0.10)
    if weights:
        cfg["detector"]["weights"] = weights
    return cfg


def load(seq, weights=None):
    seq_dir = ROOT / "data" / "datasets" / "MOT17" / "train" / seq
    fps, _, frames = detect(seq_dir, config(weights), "cuda:0", None, "second")
    gt = {}
    for fid, gid, box in read_mot_gt(seq_dir / "gt" / "gt.txt"):
        if fid in frames:
            gt.setdefault(fid, {})[gid] = box
    return seq_dir, fps, frames, gt


def image(seq_dir, fid):
    return Image.open(seq_dir / "img1" / ("%06d.jpg" % fid)).convert("RGB")


def box(draw, b, color, width, label=None, font=None):
    draw.rectangle([float(v) for v in b], outline=color, width=width)
    if label:
        x, y = float(b[0]), max(0.0, float(b[1]) - font.size - 8)
        draw.rectangle(draw.textbbox((x, y), label, font=font, anchor="lt"), fill=color)
        draw.text((x, y), label, font=font, fill=(0, 0, 0) if color == (255, 255, 255) else (255, 255, 255), anchor="lt")


def banner(img, text, color, font):
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, font.size + 16], fill=color)
    draw.text((10, 8), text, font=font, fill=(255, 255, 255))


def pick_example(robot):
    """Person at robot-like size where ByteTrack drifts onto someone else and the Guard stops instead."""
    best = None
    for seq in ("MOT17-09-FRCNN", "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-04-FRCNN", "MOT17-02-FRCNN"):
        seq_dir, fps, frames, gt = load(seq, FINE_TUNED)
        frame_h = image(seq_dir, next(iter(frames))).height
        for target in sorted({g for f in gt.values() for g in f}):
            trace = []
            res = run_target(target, frames, gt, robot, fps, trace)
            if res is None or not trace:
                continue
            counts, sel = res
            height = (sel[3] - sel[1]) / frame_h
            bt, gr = counts["bytetrack"], counts["guard_robot"]
            if height < 0.1 or bt["wrong"] < 15 or gr["wrong"] > 0 or gr["correct"] < 40:
                continue
            key = bt["wrong"] + gr["correct"] / 10
            if best is None or key > best[0]:
                best = (key, seq_dir, frames, gt, target, trace)
    if best is None:
        raise SystemExit("no example found: run the second-half benchmarks first")
    return best[1:]


def guard_example(robot, font, small):
    seq_dir, frames, gt, target, trace = pick_example(robot)
    gtf = lambda fid: gt.get(fid, {})  # noqa: E731
    kind = lambda t, v: score(t[1][v], gtf(t[0]), target) if t[1][v] is not None else None  # noqa: E731
    tracking = [t for t in trace if kind(t, "guard_robot") == "correct"]
    first_wrong = next(i for i, t in enumerate(trace) if kind(t, "bytetrack") == "wrong" and t[1]["guard_robot"] is None)
    lost = [t for t in trace[:first_wrong] if t[1]["guard_robot"] is None and t[0] > tracking[0][0]]
    wrong = [t for t in trace[first_wrong:] if kind(t, "bytetrack") == "wrong" and t[1]["guard_robot"] is None]
    shots = [(tracking[len(tracking) // 2], "1 · Đã xác minh: được chạy", GREEN),
             (lost[len(lost) // 2] if lost else wrong[0], "2 · Bị che: Guard cho dừng", RED),
             (wrong[len(wrong) // 2], "3 · ByteTrack nhảy ID, xe vẫn dừng", RED)]
    # one crop window for all panels: around the target and the boxes being drawn
    boxes = [gtf(t[0])[target] for t, _, _ in shots if target in gtf(t[0])]
    boxes += [b for t, _, _ in shots for b in t[1].values() if b is not None]
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w0, h0 = image(seq_dir, trace[0][0]).size
    pad = 0.25 * (y2 - y1)
    crop = [max(0, x1 - pad), max(0, y1 - pad), min(w0, x2 + pad), min(h0, y2 + pad)]
    panels = []
    for t, title, color in shots:
        fid = t[0]
        img = image(seq_dir, fid)
        draw = ImageDraw.Draw(img)
        for d in frames[fid]:
            box(draw, d["bbox"], GREY, 2)
        if target in gtf(fid) and t[1]["guard_robot"] is None:
            box(draw, gtf(fid)[target], (255, 255, 255), 3, "người đã chọn", small)
        if kind(t, "bytetrack") == "wrong" and t[1]["guard_robot"] is None:
            box(draw, t[1]["bytetrack"], ORANGE, 5, "ID ByteTrack", small)
        if t[1]["guard_robot"] is not None:
            box(draw, t[1]["guard_robot"], GREEN, 6, "Guard: %s" % t[2], small)
        img = img.crop(tuple(int(v) for v in crop))
        img = img.resize((round(img.width * 520 / img.height), 520))
        banner(img, title, color, small)
        panels.append(img)
    strip = Image.new("RGB", (sum(p.width for p in panels) + 12 * (len(panels) - 1), 520), (255, 255, 255))
    x = 0
    for p in panels:
        strip.paste(p, (x, 0))
        x += p.width + 12
    strip.save(OUT / "guard-example.jpg", quality=88)
    print("guard-example.jpg: %s target %d, frames %s" % (seq_dir.name, target, [t[0] for t, _, _ in shots]))
    return seq_dir, frames, shots[0][0]


def hero(seq_dir, frames, shot, font, small):
    fid, t = shot[0], shot[1]
    img = image(seq_dir, fid)
    draw = ImageDraw.Draw(img)
    for d in frames[fid]:
        if t["guard_robot"] is None or iou(d["bbox"], t["guard_robot"]) < 0.9:
            box(draw, d["bbox"], GREY, 3)
    box(draw, t["guard_robot"], GREEN, 8, "Mục tiêu · được phép chạy", font)
    img = img.resize((1280, round(img.height * 1280 / img.width)))
    img.save(OUT / "hero.jpg", quality=88)
    print("hero.jpg: %s frame %d" % (seq_dir.name, fid))


def detector_compare(font, small, seq="MOT17-04-FRCNN"):
    runs = [("YOLO26s gốc (COCO)", None), ("YOLO26s fine-tune CrowdHuman", FINE_TUNED)]
    loaded = [load(seq, w) for _, w in runs]
    gt = loaded[0][3]

    def found(frames, fid):
        return sum(any(iou(d["bbox"], g) >= 0.5 for d in frames[fid]) for g in gt[fid].values())

    # the frame where fine-tuning finds the most extra people
    fid = max(gt, key=lambda f: found(loaded[1][2], f) - found(loaded[0][2], f))
    panels = []
    for (name, _), (seq_dir, _, frames, _) in zip(runs, loaded):
        img = image(seq_dir, fid)
        draw = ImageDraw.Draw(img)
        for g in gt[fid].values():
            if not any(iou(d["bbox"], g) >= 0.5 for d in frames[fid]):
                draw.rectangle([float(v) for v in g], outline=RED, width=4)
        for d in frames[fid]:
            draw.rectangle([float(v) for v in d["bbox"]], outline=GREEN, width=4)
        img = img.resize((960, round(img.height * 960 / img.width)))
        banner(img, "%s: thấy %d/%d người" % (name, found(frames, fid), len(gt[fid])), (40, 40, 40), font)
        panels.append(img)
    out = Image.new("RGB", (960 * 2 + 12, panels[0].height), (255, 255, 255))
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (972, 0))
    out.save(OUT / "detector-compare.jpg", quality=88)
    print("detector-compare.jpg: %s frame %d" % (seq, fid))


def main():
    import os
    os.chdir(ROOT)  # config paths are relative to the project root
    OUT.mkdir(parents=True, exist_ok=True)
    font, small = ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT, 22)
    robot = yaml.safe_load((ROOT / "configs" / "jetbot.yaml").read_text(encoding="utf-8"))
    hero(*guard_example(robot, font, small), font, small)
    detector_compare(font, small)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
