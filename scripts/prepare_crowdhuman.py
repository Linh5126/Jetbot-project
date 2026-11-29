"""Convert CrowdHuman to an Ultralytics YOLO dataset: one class (person), full-body boxes, images pre-resized.

    python scripts/prepare_crowdhuman.py                    # -> data/datasets/crowdhuman_640
    python scripts/prepare_crowdhuman.py --max-side 960     # for training at imgsz 960

Input (data/downloads/crowdhuman/, from https://www.crowdhuman.org or the authors' Hugging Face mirror
sshao0516/CrowdHuman): CrowdHuman_train01-03.zip, CrowdHuman_val.zip, annotation_train.odgt,
annotation_val.odgt. Output: data/datasets/crowdhuman_<max-side>/
  images/{train,val}, labels/{train,val}
  crowdhuman.yaml       val = fixed 1000-image subset (fast per-epoch validation / best.pt selection)
  crowdhuman_full.yaml  val = all 4370 images (final score)

Images: long side shrunk to --max-side once here. Ultralytics resizes every image to the training imgsz
anyway, so with --max-side = imgsz nothing is lost, and the data loader no longer decodes 1000-1500 px
JPEGs four times per mosaic sample (the bottleneck on Windows). Labels are normalized, so unchanged.
Boxes: `fbox` (full body, also the occluded part), like MOT17 ground truth, clipped to the image.
`mask` boxes and boxes marked extra.ignore = 1 (crowds, reflections, posters) are dropped.
CrowdHuman terms: non-commercial research and education only; do not redistribute the images.
"""
import argparse
import json
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": ["CrowdHuman_train01.zip", "CrowdHuman_train02.zip", "CrowdHuman_train03.zip"],
          "val": ["CrowdHuman_val.zip"]}
VAL_SUBSET = 1000


def yolo_lines(gtboxes, width, height, min_size=2.0):
    """odgt gtboxes of one image -> YOLO label lines 'cls cx cy w h' (normalized to the original size)."""
    lines = []
    for box in gtboxes:
        if box.get("tag") != "person" or box.get("extra", {}).get("ignore", 0) == 1:
            continue
        x, y, w, h = box["fbox"]
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(width), x + w), min(float(height), y + h)
        if x2 - x1 < min_size or y2 - y1 < min_size:
            continue
        lines.append("0 %.6f %.6f %.6f %.6f" % ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
                                                 (x2 - x1) / width, (y2 - y1) / height))
    return lines


def shrink(data, max_side):
    """JPEG bytes -> (JPEG bytes with long side <= max_side, original width, original height)."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    return data, width, height


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", default=str(ROOT / "data" / "downloads" / "crowdhuman"))
    parser.add_argument("--max-side", type=int, default=640, help="= training imgsz")
    parser.add_argument("--out", default=None, help="default data/datasets/crowdhuman_<max-side>")
    args = parser.parse_args()
    src = Path(args.src)
    out = Path(args.out or ROOT / "data" / "datasets" / ("crowdhuman_%d" % args.max_side))
    for split, zips in SPLITS.items():
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        dims = {}

        def write(stem, data):
            small, width, height = shrink(data, args.max_side)
            (img_dir / (stem + ".jpg")).write_bytes(small)
            return stem, (width, height)

        for name in zips:
            # one zip handle is not thread-safe: read serially, decode/resize/encode in 8 threads, 256 at a time
            with zipfile.ZipFile(src / name) as archive, ThreadPoolExecutor(8) as pool:
                members = [m for m in archive.infolist() if m.filename.lower().endswith(".jpg")]
                for i in range(0, len(members), 256):
                    jobs = [pool.submit(write, Path(m.filename).stem, archive.read(m)) for m in members[i:i + 256]]
                    dims.update(job.result() for job in jobs)
            print("%s: %s done" % (split, name), flush=True)
        boxes = 0
        with (src / ("annotation_%s.odgt" % split)).open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle]
        for record in records:
            width, height = dims[record["ID"]]
            lines = yolo_lines(record.get("gtboxes", []), width, height)
            (lbl_dir / (record["ID"] + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            boxes += len(lines)
        print("%s: %d images, %d person boxes" % (split, len(records), boxes), flush=True)
    val = sorted(p.name for p in (out / "images" / "val").glob("*.jpg"))
    random.Random(0).shuffle(val)
    (out / ("val_%d.txt" % VAL_SUBSET)).write_text("".join("./images/val/%s\n" % n for n in sorted(val[:VAL_SUBSET])))
    head = "# Generated by scripts/prepare_crowdhuman.py\npath: %s\ntrain: images/train\n" % out.resolve().as_posix()
    (out / "crowdhuman.yaml").write_text(head + "val: val_%d.txt\nnames:\n  0: person\n" % VAL_SUBSET)
    (out / "crowdhuman_full.yaml").write_text(head + "val: images/val\nnames:\n  0: person\n")
    print("wrote", out / "crowdhuman.yaml", "and crowdhuman_full.yaml")


if __name__ == "__main__":
    main()
