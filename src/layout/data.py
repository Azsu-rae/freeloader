"""Pages for problem A, from DocLayNet (read from the zip), and mixed pages for testing the whole system.

  clean/  train 8,000 (half random, half with a table, figure or formula), val 1,500, test: every page
  hand/   the same training pages; half of them received handwriting, labelled `text`
  mixed/  val 150, test 400: text boxes replaced by the four kinds of writing, with exact labels for every pixel.
          Val uses validation pages and lines, test uses test pages and lines.

Pages get their true proportions back (DocLayNet stores squares); the longest side is --size.
An interrupted run continues where it stopped: delete data/layout/ to start again.

Run:  python -m layout.data [--workers 2]     (after rfvi.manifests, writing.sizes and writing.bank)
"""
from __future__ import annotations

import argparse
import itertools
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from layout import PAGES, REGIONS, SEED
from rfvi.manifests import DOCLAYNET_ZIP, OUT_DIR as MANIFESTS
from runtime import workers
from writing import CLASS_OF, CLASSES, SOURCES
from writing.bank import load
from writing.compose import Bank

COUNT = {"train": 8000, "val": 1500, "test": None}
MIXED = {"val": 150, "test": 400}
HAND = {"handwritten_latin", "handwritten_arabic"}
LONG = 1000  # longest side while writing is pasted: the scale of problem B

_zip, _banks = None, {}


def _open(zip_path) -> None:
    global _zip
    _zip = zipfile.ZipFile(zip_path)


def _bank(split: str, classes: set) -> list[Bank]:
    key = (split, tuple(sorted(classes)))
    if key not in _banks:
        _banks[key] = [Bank({c: s for c, s in SOURCES[g].items() if c in classes}, split) for g in ("g1", "g2")]
    return _banks[key]


def read_page(file: str, w: float, h: float, size: int) -> np.ndarray:
    page = cv2.imdecode(np.frombuffer(_zip.read(f"PNG/{file}"), np.uint8), cv2.IMREAD_COLOR)
    s = size / max(w, h)
    return cv2.resize(page, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def add_writing(page: np.ndarray, boxes: list, split: str, classes: set, share: float, notes: int, rng):
    """Replace a share of the text boxes by writing, and add notes in blank places.

    boxes: [region, x, y, w, h] in pixels. Returns the boxes, the kind of each one, and a map of the pasted ink."""
    H, W = page.shape[:2]
    kinds = [None] * len(boxes)
    pasted = np.zeros((H, W), np.uint8)
    boxes = [list(b) for b in boxes]

    def paste(x, y, w, h, replace):
        bank = _bank(split, classes)[rng.integers(2)]
        cls = list(bank.groups)[rng.integers(len(bank.groups))]
        height = min(rng.uniform(14, 28), h)
        ink, _, _, _ = bank.block(cls, rng, max(1, int(h / (1.6 * height))), height, w)
        ink = ink[:h]
        if (ink > 0.4).sum() < 30:
            return None
        area = page[y:y + ink.shape[0], x:x + w]
        if replace:
            whole = page[y:y + h, x:x + w]
            whole[:] = np.percentile(whole.reshape(-1, 3), 85, axis=0)
        color = rng.uniform(0, 70, 3) + np.array([rng.choice([0, 100]), 0, 0])  # black or blue pen
        area[:] = (area * (1 - ink[..., None]) + np.minimum(area, color) * ink[..., None]).astype(np.uint8)
        pasted[y:y + ink.shape[0], x:x + w][ink > 0.4] = CLASSES.index(cls) + 1
        ys, xs = np.nonzero(ink > 0.4)
        return cls, [x + int(xs.min()), y + int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1]

    for i, (region, x, y, w, h) in enumerate(boxes):
        x, y, w, h = int(x), int(y), int(w), int(h)
        if region == "text" and w > 90 and h > 18 and rng.random() < share:
            others = [b for j, b in enumerate(boxes) if j != i and b[0] != "text"
                      and b[1] < x + w and x < b[1] + b[3] and b[2] < y + h and y < b[2] + b[4]]
            if others:  # overlaps a table, a figure or a formula
                continue
            done = paste(x, y, min(w, W - x), min(h, H - y), True)
            if done:
                kinds[i], boxes[i][1:] = done[0], done[1]
    busy = np.zeros((H + 1, W + 1), np.float64)
    if notes:
        dark = cv2.Canny(page, 40, 120) > 0
        for _, x, y, w, h in boxes:
            dark[int(y):int(y + h), int(x):int(x + w)] = True
        busy = cv2.integral(dark.astype(np.uint8)).astype(np.float64)
    for _ in range(25 * notes):
        if notes == 0:
            break
        w, h = int(rng.uniform(90, 420)), int(rng.uniform(24, 150))
        if w >= W - 10 or h >= H - 10:
            continue
        x, y = int(rng.integers(5, W - w - 4)), int(rng.integers(5, H - h - 4))
        if busy[y + h, x + w] - busy[y, x + w] - busy[y + h, x] + busy[y, x] == 0:
            done = paste(x, y, w, h, False)
            if done:
                boxes.append(["text", *done[1]])
                kinds.append(done[0])
                dark[y:y + h, x:x + w] = True
                busy = cv2.integral(dark.astype(np.uint8)).astype(np.float64)
                notes -= 1
    return boxes, kinds, pasted


def labels(boxes: list, W: int, H: int) -> str:
    return "".join(f"{REGIONS.index(r)} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n"
                   for r, x, y, w, h in boxes if w > 0 and h > 0)


def save(folder, split: str, stem: str, page: np.ndarray, boxes: list, size: int) -> None:
    H, W = page.shape[:2]
    label = folder / "labels" / split / f"{stem}.txt"
    label.unlink(missing_ok=True)  # it may be a link shared with the other version of the page
    label.write_text(labels(boxes, W, H))
    s = size / max(H, W)
    small = cv2.resize(page, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s != 1 else page
    image = folder / "images" / split / f"{stem}.jpg"
    part = folder / f"{split}_{stem}.part.jpg"
    cv2.imwrite(str(part), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    os.replace(part, image)  # last: an image that exists is complete


def finished(kind: str, split: str, stem: str) -> bool:
    if kind == "mixed":
        return (PAGES / "mixed" / split / f"{stem}.csv").exists()
    return all((PAGES / k / "images" / split / f"{stem}.jpg").exists()
               for k in (["clean", "hand"] if split == "train" else ["clean"]))


def link_missing() -> None:
    """Pages without pasted handwriting are the same in clean/ and hand/: complete hand/ from clean/."""
    for part in ("labels", "images"):
        (PAGES / "hand" / part / "train").mkdir(parents=True, exist_ok=True)
        for f in (PAGES / "clean" / part / "train").iterdir():
            target = PAGES / "hand" / part / "train" / f.name
            if not target.exists():
                os.link(f, target)


def work(job) -> None:
    file, w, h, split, boxes, kind, size, i = job
    if finished(kind, split, file[:-4]):
        return
    cv2.setNumThreads(1)
    stem, rng = file[:-4], np.random.default_rng([SEED, i])
    page = read_page(file, w, h, LONG)
    H, W = page.shape[:2]
    boxes = [[r, x / 1025 * W, y / 1025 * H, bw / 1025 * W, bh / 1025 * H] for r, x, y, bw, bh in boxes]
    if kind == "clean":
        save(PAGES / "clean", split, stem, page, boxes, size)
        if split == "train":
            if rng.random() < 0.5:
                new, _, _ = add_writing(page, boxes, "train", HAND, 0.3, int(rng.integers(1, 4)), rng)
                save(PAGES / "hand", split, stem, page, new, size)
            else:
                for part, ext in (("labels", "txt"), ("images", "jpg")):
                    target = PAGES / "hand" / part / split / f"{stem}.{ext}"
                    target.unlink(missing_ok=True)
                    os.link(PAGES / "clean" / part / split / f"{stem}.{ext}", target)
        return
    new, kinds, pasted = add_writing(page, boxes, split, set(CLASSES), 0.7, int(rng.integers(0, 4)), rng)
    out = PAGES / "mixed" / split
    cv2.imwrite(str(out / f"{stem}.png"), page)
    # 0 nothing known, 1-4 kinds of writing, 5 table, 6 figure, 7 formula; original text boxes are printed Latin
    truth = np.zeros((H, W), np.uint8)
    order = sorted(zip(new, kinds), key=lambda b: b[0][0] != "text")
    for (r, x, y, bw, bh), k in order:
        area = truth[max(int(y), 0):int(y + bh) + 1, max(int(x), 0):int(x + bw) + 1]
        if r != "text":
            area[:] = 4 + REGIONS.index(r)
        elif k is None:
            area[:] = 1
    truth = np.where(pasted > 0, pasted, truth)
    cv2.imwrite(str(out / f"{stem}_truth.png"), truth)
    table = pd.DataFrame([[r, k, *b] for (r, *b), k in zip(new, kinds)], columns=["region", "kind", "x", "y", "w", "h"])
    table.to_csv(out / f"{stem}.part", index=False)
    os.replace(out / f"{stem}.part", out / f"{stem}.csv")  # last: a page with a .csv is complete


def choose(pages: pd.DataFrame, boxes: pd.DataFrame, n: int) -> pd.DataFrame:
    """Half at random, half from pages with a formula, a table or a figure."""
    picked = [pages.sample(n - n // 2, random_state=SEED)]
    left = pages.drop(picked[0].index)
    for region in ["formula", "table", "figure"]:
        have = left[left["file"].isin(boxes.loc[boxes["region"] == region, "file"])]
        picked.append(have.sample(min(n // 6, len(have)), random_state=SEED))
        left = left.drop(picked[-1].index)
    return pd.concat(picked)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0, help="0: as many as the free memory allows, at most 4")
    args = parser.parse_args()
    pages = pd.read_parquet(MANIFESTS / "doclaynet_pages.parquet")
    boxes = pd.read_parquet(MANIFESTS / "doclaynet_boxes.parquet")
    size = pd.read_parquet(MANIFESTS / "doclaynet_sizes.parquet").set_index("page")
    pages["w0"], pages["h0"] = (size.loc[pages["file"].str[:-4], c].to_numpy() for c in "wh")
    chosen = []  # (pages, split, kind)
    for split, n in COUNT.items():
        for kind in ["clean"] + (["hand"] if split == "train" else []):
            for part in ("images", "labels"):
                (PAGES / kind / part / split).mkdir(parents=True, exist_ok=True)
        d = pages[pages["split"] == split]
        d = choose(d, boxes, n) if split == "train" else d if n is None else d.sample(n, random_state=SEED)
        chosen.append((d, split, "clean"))
    any_box, rich = set(boxes["file"]), set(boxes.loc[boxes["region"] != "text", "file"])
    for split, n in MIXED.items():  # no patents (Korean, Japanese); two pages in three have a non-text region
        (PAGES / "mixed" / split).mkdir(parents=True, exist_ok=True)
        d = pages[(pages["split"] == split) & (pages["category"] != "patents") & pages["file"].isin(any_box)]
        m = d["file"].isin(rich)
        d = pd.concat([d[m].sample(2 * n // 3, random_state=SEED + 1), d[~m].sample(n - 2 * n // 3, random_state=SEED + 1)])
        chosen.append((d, split, "mixed"))
    todo = [(p.file, p.w0, p.h0, split, kind, i) for d, split, kind in chosen for i, p in enumerate(d.itertuples())
            if not finished(kind, split, p.file[:-4])]
    boxes = boxes[boxes["file"].isin({t[0] for t in todo})]  # the boxes of 80,000 pages would fill the memory
    of = {f: g.values.tolist() for f, g in boxes.groupby("file")[["region", "x", "y", "w", "h"]]}
    jobs = [(f, w, h, split, of.get(f, []), kind, args.size, i) for f, w, h, split, kind, i in todo]
    del pages, boxes, of, chosen
    print(f"{len(jobs):,} pages to make", flush=True)
    for source in CLASS_OF:
        load(source)  # unpack the lines once, before the processes start
    n = args.workers or workers(1.2, most=4)
    with ProcessPoolExecutor(n, initializer=_open, initargs=(DOCLAYNET_ZIP,)) as pool:
        done = 0
        for chunk in itertools.batched(jobs, 400):  # a short queue: the boxes of all pages are not sent at once
            for _ in pool.map(work, chunk, chunksize=20):
                done += 1
            print(f"{done:,} / {len(jobs):,}", flush=True)


if __name__ == "__main__":
    main()
