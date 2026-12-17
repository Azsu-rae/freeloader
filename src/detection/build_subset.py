"""Build a small DocLayNet subset, in YOLO format, to upload to Kaggle.

Pages are read straight from the zip (never extracted), shrunk to --size pixels and saved as JPEG.
Labels use our four regions: text, table, figure, formula.

  train  --train pages: half drawn at random, half drawn from pages that contain a formula, a table
         or a figure (equal quotas), because text boxes far outnumber the other three.
  val    --val pages drawn at random, so that val keeps DocLayNet's natural proportions.
  test   every test page, unless --test says otherwise.

Splits, duplicates and class names come from data/manifests/ (made by `python -m rfvi.manifests`).
Nothing here imports rfvi.

Output:  OUT/images/SPLIT/*.jpg, OUT/labels/SPLIT/*.txt, OUT/data.yaml, OUT/pages.csv

Run:  python src/detection/build_subset.py                 (8,000 / 2,000 / all test pages, 640 px)
      python src/detection/build_subset.py --train 200 --val 50 --test 50 --out /some/folder
"""
from __future__ import annotations

import argparse
import io
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "data" / "manifests"
ZIP = Path("~/datasets/DocLayNet/DocLayNet_core.zip").expanduser()

REGIONS = ["text", "table", "figure", "formula"]  # position = class number in the label files
RARE = ["formula", "table", "figure"]
PAGE_SIZE = 1025  # side of every DocLayNet page image, in pixels
SMALL = 8  # boxes thinner than this after shrinking are reported: they are hard to detect


def choose_train(pages: pd.DataFrame, has: dict[str, set], n: int, seed: int) -> pd.DataFrame:
    """Half at random, half from pages with a rare region. `why` records how a page was drawn."""
    n = min(n, len(pages))
    picked = [pages.sample(n - n // 2, random_state=seed).assign(why="random")]
    left = pages.drop(picked[0].index)
    for i, region in enumerate(RARE):
        quota = n // 2 // len(RARE) + (i < n // 2 % len(RARE))
        candidates = left[left["file"].isin(has[region])]
        chosen = candidates.sample(min(quota, len(candidates)), random_state=seed)
        picked.append(chosen.assign(why=region))
        left = left.drop(chosen.index)
    missing = n - sum(len(p) for p in picked)  # a rare region ran out of pages
    if missing:
        picked.append(left.sample(missing, random_state=seed).assign(why="random"))
    return pd.concat(picked)


def choose(pages: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if n is None or n >= len(pages):
        return pages.assign(why="all")
    return pages.sample(n, random_state=seed).assign(why="random")


def yolo_lines(boxes: pd.DataFrame) -> str:
    """One line per box: class x_center y_center width height, as shares of the page."""
    return "".join(
        f"{REGIONS.index(b.region)} {(b.x + b.w / 2) / PAGE_SIZE:.6f} {(b.y + b.h / 2) / PAGE_SIZE:.6f} "
        f"{b.w / PAGE_SIZE:.6f} {b.h / PAGE_SIZE:.6f}\n"
        for b in boxes.itertuples(index=False))


_archive = None  # one open zip per worker process


def _open_zip(path: Path) -> None:
    global _archive
    _archive = zipfile.ZipFile(path)


def _save_page(job: tuple[str, Path, int, int]) -> int:
    """Write one shrunk page; return its size in bytes."""
    file, target, size, quality = job
    with Image.open(io.BytesIO(_archive.read(f"PNG/{file}"))) as im:
        if im.size != (PAGE_SIZE, PAGE_SIZE):
            raise ValueError(f"{file}: unexpected page size {im.size}")
        im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(target, quality=quality)
    return target.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=int, default=8000, help="number of training pages")
    parser.add_argument("--val", type=int, default=2000, help="number of validation pages")
    parser.add_argument("--test", type=int, default=None, help="number of test pages (default: all)")
    parser.add_argument("--size", type=int, default=640, help="side of the saved pages, in pixels")
    parser.add_argument("--quality", type=int, default=90, help="JPEG quality")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--zip", type=Path, default=ZIP, help="DocLayNet_core.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "doclaynet_subset")
    args = parser.parse_args()

    # Refuse to mix two subsets in one folder: leftover pages would silently join the new one.
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty: delete it or choose another --out")

    pages = pd.read_parquet(MANIFESTS / "doclaynet_pages.parquet")
    boxes = pd.read_parquet(MANIFESTS / "doclaynet_boxes.parquet")
    has = {r: set(boxes.loc[boxes["region"] == r, "file"]) for r in RARE}
    of = {s: pages[pages["split"] == s] for s in ["train", "val", "test"]}
    subset = pd.concat([choose_train(of["train"], has, args.train, args.seed),
                        choose(of["val"], args.val, args.seed),
                        choose(of["test"], args.test, args.seed)], ignore_index=True)
    assert subset["file"].is_unique
    boxes = boxes[boxes["file"].isin(set(subset["file"]))]
    boxes_of = dict(tuple(boxes.groupby("file")))

    jobs = []
    for split in of:
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for p in subset.itertuples(index=False):
        stem = Path(p.file).stem
        # A page without boxes gets an empty file: it teaches the detector what "nothing" is.
        text = yolo_lines(boxes_of[p.file]) if p.file in boxes_of else ""
        (args.out / "labels" / p.split / f"{stem}.txt").write_text(text)
        jobs.append((p.file, args.out / "images" / p.split / f"{stem}.jpg", args.size, args.quality))

    total = 0
    with ProcessPoolExecutor(args.workers, initializer=_open_zip, initargs=(args.zip,)) as pool:
        for i, n_bytes in enumerate(pool.map(_save_page, jobs, chunksize=16), 1):
            total += n_bytes
            if i % 1000 == 0:
                print(f"  {i:,} / {len(jobs):,} pages", flush=True)

    # No `path:` key: Ultralytics then looks next to this file, so the folder can be moved.
    names = "".join(f"  {i}: {r}\n" for i, r in enumerate(REGIONS))
    (args.out / "data.yaml").write_text(
        f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}")
    subset.to_csv(args.out / "pages.csv", index=False)

    order = ["train", "val", "test"]
    print("\npages:", subset["split"].value_counts().reindex(order).to_dict())
    print("\nboxes:\n" + pd.crosstab(boxes["region"], boxes["split"])
          .reindex(index=REGIONS, columns=order, fill_value=0).to_string())
    thin = boxes[["w", "h"]].min(axis=1) * args.size / PAGE_SIZE < SMALL
    print(f"\nboxes thinner than {SMALL} px at {args.size} px:")
    for r in REGIONS:
        m = boxes["region"] == r
        if m.any():
            print(f"  {r:<8} {thin[m].mean():.1%}")
    print(f"\n{total / 1e6:,.0f} MB of images written to {args.out}")


if __name__ == "__main__":
    main()
