"""Fine-tune YOLO26s on CrowdHuman with checkpoints you can stop and resume at any time.

    python scripts/train_crowdhuman.py            # start, or resume the run if it exists
    python scripts/train_crowdhuman.py --stop     # ask a running training to stop after the current epoch
    python scripts/train_crowdhuman.py --status   # epochs done, best mAP, where the weights are

Stopping safely:
  --stop (or create the file runs/crowdhuman/<name>/STOP): the current epoch finishes, its checkpoint
         is saved, then the process exits. Nothing is lost.
  Ctrl+C / closing the window / power loss: only the unfinished epoch is lost.
Resuming: run the same command again. It continues from weights/resume.pt (optimizer, EMA, LR schedule).

Why resume.pt: Ultralytics overwrites last.pt in place (an interrupted write corrupts it) and, when a
run ends, strips the optimizer from last.pt and best.pt (which makes them non-resumable). After every
epoch this script copies the fresh last.pt to resume.pt atomically, so resume.pt is always complete.
Prepare the data first: python scripts/prepare_crowdhuman.py

4 GB GPU settings (RTX 3050 Laptop): batch 8 with AMP; Ultralytics accumulates gradients up to its nominal
batch 64 (nbs) and scales weight decay to it, so the optimization matches batch-64 training. Images are
pre-resized to 640 by prepare_crowdhuman.py (no loss at imgsz 640, much less JPEG decoding). Each epoch
validates on a fixed 1000-image val subset (picks best.pt); the full 4370-image val runs once at the end.
Anti-forgetting defaults (29/11): the first run (run name yolo26s: optimizer auto = AdamW lr 0.002, nothing
frozen, CrowdHuman only) changed backbone layers 3/5/7 by 100-138 % and forgot views CrowdHuman lacks: on the
robot replay 27/11 it followed the target 87.2 % of frames vs 96.9 % for plain COCO YOLO26s. Now: backbone
frozen (--freeze 10), AdamW lr 0.0002, COCO person images mixed in (scripts/prepare_coco_person.py), 10 epochs.
Measured (28/11, 5% trial): 2.2 it/s with mosaic and 8 workers, 2.8 GB VRAM -> ~14 min per epoch, ~5 h for 20.
Close GPU-heavy apps (e.g. animated wallpapers, browsers with video) to free VRAM before training.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def run_dir(args):
    return ROOT / "runs" / "crowdhuman" / args.name


def checkpoint_state(path):
    """-> (epochs done, total epochs, resumable) of an Ultralytics checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    total = int((ckpt.get("train_args") or {}).get("epochs", 0))
    return int(ckpt.get("epoch", -1)) + 1, total, ckpt.get("optimizer") is not None


def make_safe_copy(stop_file):
    def on_model_save(trainer):
        tmp = trainer.wdir / "resume.pt.tmp"
        shutil.copyfile(trainer.last, tmp)
        os.replace(tmp, trainer.wdir / "resume.pt")  # atomic: resume.pt is the old or the new epoch, never half
        if stop_file.exists():
            stop_file.unlink()
            print("\nSTOP requested: epoch %d saved to %s. Run the same command to resume."
                  % (trainer.epoch + 1, trainer.wdir / "resume.pt"), flush=True)
            sys.exit(0)  # before Ultralytics' end-of-run step, which would strip the optimizer
    return on_model_save


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=str(ROOT / "data" / "datasets" / "crowdhuman_640" / "crowdhuman_coco.yaml"),
                        help="crowdhuman.yaml = CrowdHuman only (first run)")
    parser.add_argument("--model", default="yolo26s.pt", help="starting weights (COCO pretrained)")
    parser.add_argument("--name", default="yolo26s_v2", help="first run: yolo26s")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--freeze", type=int, default=10, help="first N layers kept at COCO weights (0-9 = backbone)")
    parser.add_argument("--optimizer", default="AdamW", help="first run: auto (became AdamW lr 0.002)")
    parser.add_argument("--lr0", type=float, default=0.0002)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8, help="RTX 3050 4 GB: 8; Ultralytics halves it on OOM")
    parser.add_argument("--workers", type=int, default=8, help="8 keeps the GPU at 85-99%% with mosaic")
    parser.add_argument("--fraction", type=float, default=1.0, help="share of train images (quick trials)")
    parser.add_argument("--stop", action="store_true", help="stop the running training after this epoch")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    out = run_dir(args)
    stop_file, resume = out / "STOP", out / "weights" / "resume.pt"

    if args.stop:
        out.mkdir(parents=True, exist_ok=True)
        stop_file.touch()
        print("Requested stop: training exits after the current epoch is saved (%s)." % stop_file)
        return
    if args.status:
        if not resume.exists():
            print("No run yet at", out)
            return
        done, total, ok = checkpoint_state(resume)
        print("%d/%d epochs done, resumable=%s\n  resume: %s\n  best:   %s"
              % (done, total, ok, resume, out / "weights" / "best.pt"))
        return

    from ultralytics import YOLO

    if stop_file.exists():
        stop_file.unlink()  # a stale request from a finished run must not stop the new one
    if resume.exists():
        done, total, ok = checkpoint_state(resume)
        if done >= total or not ok:
            print("Run finished: %d/%d epochs." % (done, total))
            final_val(out, args)
            return
        print("Resuming from epoch %d/%d: %s" % (done, total, resume))
        model = YOLO(str(resume))
        model.add_callback("on_model_save", make_safe_copy(stop_file))
        model.train(resume=True, batch=args.batch, workers=args.workers)
    else:
        model = YOLO(args.model)
        model.add_callback("on_model_save", make_safe_copy(stop_file))
        model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    workers=args.workers, project=str(out.parent), name=out.name, exist_ok=True,
                    save_period=5, single_cls=True, plots=False, fraction=args.fraction,
                    close_mosaic=5,  # default 10 is meant for 100+ epoch runs
                    freeze=args.freeze or None, optimizer=args.optimizer, lr0=args.lr0)
    final_val(out, args)


def final_val(out, args):
    """Score best.pt once on the full CrowdHuman val set (per-epoch validation used a 1000-image subset)."""
    from ultralytics import YOLO

    best = out / "weights" / "best.pt"
    full = Path(args.data).with_name("crowdhuman_full.yaml")  # CrowdHuman val either way
    metrics = YOLO(str(best)).val(data=str(full), imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                                  project=str(out), name="val_full", exist_ok=True, plots=False)
    print("Full val (4370 images): mAP50 %.3f  mAP50-95 %.3f  precision %.3f  recall %.3f  weights %s"
          % (metrics.box.map50, metrics.box.map, metrics.box.mp, metrics.box.mr, best))


if __name__ == "__main__":
    main()
