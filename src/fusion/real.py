"""Our own course pages: the only measure of the real problem.

Folders (never in Git: they show people's notes):

  data/real/dev/images/*.jpg     10 pages, to find bugs. Look at them as much as you like
  data/real/final/images/*.jpg   40 pages, scored ONCE, at the very end
  data/real/*/labels/*.txt       one file per page, YOLO format: "class x_center y_center width height", between 0 and 1
                                 0 printed_latin  1 printed_arabic  2 handwritten_latin  3 handwritten_arabic
                                 4 table  5 figure  6 formula
  data/real/final/labels_b/      the same pages annotated by a second person (10 pages are enough)

Start file names with photo_ or scan_ to get a score for each.

Run:  python -m fusion.real dev
      python -m fusion.real final      (refuses to run twice)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from fusion import LABELS, REAL, RESULTS
from fusion.evaluate import confusion, with_intervals
from fusion.system import System, draw
from writing.pages import ink_of


def load(file: Path, long: int = 1600) -> np.ndarray:
    """OpenCV applies the rotation written by phones. Very large photos are reduced."""
    bgr = cv2.imread(str(file), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"cannot read {file}")
    s = long / max(bgr.shape)
    return cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr


def paint(labels: Path, shape: tuple[int, int]) -> np.ndarray:
    """Boxes -> label of each pixel. Small boxes are painted over large ones: a note inside a table stays a note."""
    H, W = shape
    out = np.zeros((H, W), np.uint8)
    rows = [[float(v) for v in line.split()] for line in labels.read_text().splitlines() if line.strip()]
    for c, x, y, w, h in sorted(rows, key=lambda r: -r[3] * r[4]):
        if not 0 <= int(c) < len(LABELS):
            raise SystemExit(f"{labels}: class {c} does not exist")
        out[max(0, round((y - h / 2) * H)):round((y + h / 2) * H), max(0, round((x - w / 2) * W)):round((x + w / 2) * W)] = int(c) + 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=["dev", "final"])
    args = parser.parse_args()
    folder, report = REAL / args.set, RESULTS / f"real_{args.set}.json"
    if args.set == "final" and report.exists():
        raise SystemExit(f"{report} exists: the final pages were already used. Scoring them again after a change would "
                         "turn them into validation pages.")
    files = sorted(f for f in (folder / "images").iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    missing = [f.name for f in files if not (folder / "labels" / f"{f.stem}.txt").exists()]
    if missing or not files:
        raise SystemExit(f"{len(files)} pages, without annotation: {missing}")
    system, per_page, seconds, people = System.load(), [], [], []
    (folder / "answers").mkdir(exist_ok=True)
    for f in files:
        bgr = load(f)
        t0 = time.perf_counter()
        regions, label = system.read(bgr)
        seconds.append(time.perf_counter() - t0)
        truth = paint(folder / "labels" / f"{f.stem}.txt", bgr.shape[:2])
        ink = ink_of(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) > 0.4
        per_page.append(confusion(truth[ink], label[ink]))
        second = folder / "labels_b" / f"{f.stem}.txt"
        if second.exists():
            people.append(confusion(truth[ink], paint(second, bgr.shape[:2])[ink]))
        cv2.imwrite(str(folder / "answers" / f"{f.stem}.jpg"), draw(bgr, regions))
    per_page = np.array(per_page)
    out = {"pages": len(files), "system": system.names, "seconds_per_page": float(np.median(seconds)),
           **with_intervals(per_page)}
    for kind in ("photo", "scan"):
        i = [k for k, f in enumerate(files) if f.name.lower().startswith(kind)]
        if i:
            out[kind] = with_intervals(per_page[i])
    if people:
        out["second_person"] = {"pages": len(people), **with_intervals(np.array(people))}
    RESULTS.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(out, indent=1))
    print(f"mean IoU {out['mean_iou']:.3f} {out['mean_iou_ci95']}  right reader {out['right_reader']:.3f}  ->  {report}")


if __name__ == "__main__":
    main()
