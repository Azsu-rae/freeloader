"""A1: fine-tune YOLO11n on DocLayNet, without (clean) or with (hand) handwriting pasted on half of the pages.

Both variants have the same pages, the same settings and the same seed: only the pasted handwriting differs.
Continues an interrupted training. Then predicts all evaluation pages.

Run:  python -m layout.train clean
      python -m layout.train hand
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from layout import DATA, PAGES, REGIONS, SEED
from layout.data import link_missing
from layout.evaluate import images, save_predictions
from runtime import SMOKE, heavy, workers

WEIGHTS = DATA / "weights"  # pre-trained weights
RUNS = DATA / "runs"


def best_weights(variant: str, size: int = 640):
    return RUNS / (variant if size == 640 else f"{variant}_{size}") / "weights" / "best.pt"


def dataset(variant: str):
    """Absolute paths: the file is written again on each machine."""
    file = DATA / f"{variant}.yaml"
    file.write_text(f"path: {PAGES}\ntrain: {variant}/images/train\nval: clean/images/val\ntest: clean/images/test\n"
                    "names:\n" + "".join(f"  {i}: {r}\n" for i, r in enumerate(REGIONS)))
    return file


def to_rows(result) -> list[list[float]]:
    b = result.boxes
    return [[c, p, *xy] for c, p, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxyn.tolist())]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["clean", "hand"])
    parser.add_argument("--size", type=int, default=640, help="1024 only if the targets of APPROACH.md are missed")
    parser.add_argument("--epochs", type=int, default=1 if SMOKE else 20)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    heavy()

    import torch
    from ultralytics import YOLO, settings
    settings.update({"sync": False})  # no usage statistics sent
    if not torch.cuda.is_available() and not SMOKE:
        raise SystemExit("Training needs a GPU.")
    loaders = 0 if SMOKE else workers(1.5, most=4)  # 0: no helper process, the least memory
    batch = 8 if SMOKE else args.batch
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    link_missing()
    os.chdir(WEIGHTS)  # anything the library downloads lands here
    data, best = dataset(args.variant), best_weights(args.variant, args.size)
    run, last = best.parents[1], best.with_name("last.pt")
    table = run / "results.csv"
    finished = best.exists() and table.exists() and len(pd.read_csv(table)) >= args.epochs
    if finished:
        print("already trained")
    elif last.exists():
        YOLO(str(last)).train(resume=True, data=str(data), workers=loaders)
    else:
        YOLO(str(WEIGHTS / "yolo11n.pt")).train(
            data=str(data), imgsz=args.size, epochs=args.epochs, batch=batch, seed=SEED, cache=False,
            workers=loaders, project=str(RUNS), name=run.name, exist_ok=True,
            fraction=0.02 if SMOKE else 1.0, close_mosaic=0 if SMOKE else 5,
            fliplr=0.0,  # mirrored writing does not exist
            mosaic=0.5, degrees=3, translate=0.1, scale=0.3, perspective=0.0003, hsv_h=0.01, hsv_s=0.3, hsv_v=0.4)

    model = YOLO(str(best))
    name = args.variant if args.size == 640 else f"{args.variant}_{args.size}"
    for where in ("val", "test", "mixed_val", "mixed_test"):
        out = {}
        files = [str(f) for f in images(where)]
        for a in range(0, len(files), 32):
            for f, r in zip(files[a:a + 32], model.predict(files[a:a + 32], imgsz=args.size, conf=0.001, iou=0.7,
                                                           max_det=300, batch=32, verbose=False)):
                out[os.path.splitext(os.path.basename(f))[0]] = to_rows(r)
        save_predictions(name, where, out)
        print(f"{where}: {len(out):,} pages", flush=True)


if __name__ == "__main__":
    main()
