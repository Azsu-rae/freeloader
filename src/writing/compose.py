"""Compose pages from the line bank: exact labels for pages that mix print and handwriting, Arabic and Latin.

Printed and handwritten lines are pasted in exactly the same way (ink only, same size range, same degradations), so
neither pasting, nor size, nor sharpness tells the class. Ruled and squared paper lie under every class alike.

Run:  python -m writing.compose     (after writing.bank; writes data/writing/pages/SET/)
"""
from __future__ import annotations

import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from runtime import SMOKE, workers
from writing import BANK, CLASS_OF, CLASSES, DATA, SEED, SOURCES
from writing.bank import load

PAGES = DATA / "pages"
H, W = 1000, 760
SETS = {"g1": {"train": 350, "val": 80, "test": 200},
        "g2": {"train": 350, "val": 80, "test": 200},
        "extra": {"train": 220, "val": 40, "test": 120}}
if SMOKE:
    SETS = {name: {"train": 12, "val": 6, "test": 6} for name in SETS}


class Bank:
    """Lines of some sources and one split, drawn block by block from a single document or writer."""

    def __init__(self, sources: dict[str, str], split: str, keep=None) -> None:
        self.split, self.lines, self.groups = split, {}, {}
        for cls, src in sources.items():
            meta, ink = load(src)
            rows = meta.index[meta["split"] == split]
            if keep is not None and src in keep:
                rows = rows[keep[src][rows]]
            self.lines[cls] = {i: ink[i] for i in rows}
            by = meta.loc[rows].groupby("group").indices
            self.groups[cls] = [(src, g, rows[i]) for g, i in by.items()]

    def block(self, cls: str, rng: np.random.Generator, n: int, height: float, width: int):
        """(ink, line number map, source, group) for n lines of one writer; line numbers start at 1."""
        src, group, rows = self.groups[cls][rng.integers(len(self.groups[cls]))]
        pool = [self.lines[cls][i] for i in rng.permutation(rows)]
        scale = height / np.median([a.shape[0] for a in pool])
        coarse = rng.uniform(11, 22) / height  # resolution of the scan, the same range for every source
        pitch = round(height * rng.uniform(1.25, 1.8))
        ink = np.zeros((pitch * n + round(height), width), np.float32)
        number = np.zeros(ink.shape, np.int16)
        right, used, bottom = "arabic" in cls, 0, 0
        for k in range(n):
            x = 0
            while x < 0.5 * width and used < len(pool):  # words are put side by side until they make a line
                a = pool[used].astype(np.float32) / 255
                used += 1
                h, w = max(5, round(a.shape[0] * scale)), max(5, round(a.shape[1] * scale))
                if h > 1.5 * height:  # two touching lines cut as one: it would cover its neighbors
                    continue
                if coarse < 1:
                    a = cv2.resize(a, (max(3, round(w * coarse)), max(3, round(h * coarse))), interpolation=cv2.INTER_AREA)
                a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if h < a.shape[0] else cv2.INTER_LINEAR)
                if w > width - x:  # too long: cut at random
                    if x:
                        break
                    s = int(rng.integers(0, w - width + 1))
                    a = a[:, s:s + width]
                y = k * pitch + max(0, round((height - a.shape[0]) / 2))
                a = a[:ink.shape[0] - y]
                x0 = width - x - a.shape[1] if right else x
                view = ink[y:y + a.shape[0], x0:x0 + a.shape[1]]
                number[y:y + a.shape[0], x0:x0 + a.shape[1]][a > np.maximum(view, 0.3)] = k + 1
                np.maximum(view, a, out=view)
                bottom = max(bottom, y + a.shape[0])
                x += a.shape[1] + round(height * rng.uniform(0.4, 0.8))
        angle = float(rng.normal(0, 1.2))
        m = cv2.getRotationMatrix2D((width / 2, bottom / 2), angle, 1)
        ink = cv2.warpAffine(ink[:bottom], m, (width, bottom))
        number = cv2.warpAffine(number[:bottom], m, (width, bottom), flags=cv2.INTER_NEAREST)
        return ink, number, src, str(group)


def paper(rng: np.random.Generator, h: int = H, w: int = W) -> np.ndarray:
    """Paper with uneven light, sometimes ruled or squared. Gray levels, float."""
    level = rng.uniform(200, 255)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a, b = rng.uniform(-35, 35, 2)
    page = level + a * (yy / h - 0.5) + b * (xx / w - 0.5)
    kind = rng.choice(["blank", "ruled", "squared"], p=[0.55, 0.28, 0.17])
    if kind != "blank":
        step, dark = int(rng.integers(20, 40)), rng.uniform(30, 120)
        page[int(rng.integers(step))::step] -= dark
        if kind == "squared":
            page[:, int(rng.integers(step))::step] -= dark
    return page


def photograph(page: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.5:
        page = cv2.GaussianBlur(page.astype(np.float32), (0, 0), rng.uniform(0.3, 0.9))
    return np.clip(page + rng.normal(0, rng.uniform(0, 6), page.shape), 0, 255).astype(np.uint8)


def compose(bank: Bank, rng: np.random.Generator):
    page = paper(rng)
    number = np.zeros((H, W), np.int16)
    rows = []
    columns = [(40, W - 80)] if rng.random() < 0.6 else [(30, W // 2 - 45), (W // 2 + 15, W // 2 - 45)]
    classes = list(bank.groups)
    for left, full in columns:
        y = int(rng.integers(25, 80))
        while y < H - 60:
            cls = classes[rng.integers(len(classes))]
            width = int(full * rng.uniform(0.55, 1))
            ink, num, src, group = bank.block(cls, rng, int(rng.integers(1, 7)), rng.uniform(14, 30), width)
            ink, num = ink[:H - 20 - y], num[:H - 20 - y]
            x = left + (full - width if "arabic" in cls else int(rng.integers(0, full - width + 1)))
            dark = rng.uniform(0, 90)
            area = page[y:y + ink.shape[0], x:x + width]
            area[:] = area * (1 - ink) + np.minimum(area, dark) * ink
            for k in np.unique(num[num > 0]):
                rows.append((len(rows) + 1, cls, src, group))
                number[y:y + ink.shape[0], x:x + width][num == k] = len(rows)
            y += ink.shape[0] + int(rng.integers(14, 45))
    lines = pd.DataFrame(rows, columns=["line", "cls", "source", "group"])
    return photograph(page, rng), number, lines


def build(job) -> str:
    name, split, count, keep = job
    out = PAGES / f"{name}_{split}"
    out.mkdir(parents=True, exist_ok=True)
    bank = Bank(SOURCES[name], split, keep)
    tables = []
    for i in range(count):
        rng = np.random.default_rng([SEED, zlib.crc32(f"{name}_{split}".encode()), i])
        page, number, lines = compose(bank, rng)
        cv2.imwrite(str(out / f"{i:04d}.png"), page)
        cv2.imwrite(str(out / f"{i:04d}_lines.png"), number.astype(np.uint16))
        tables.append(lines.assign(page=i))
    t = pd.concat(tables, ignore_index=True)
    t.to_parquet(out / "lines.parquet", index=False)
    return f"{name}_{split}: {count} pages, {len(t):,} lines, {t['cls'].value_counts().reindex(CLASSES).to_dict()}"


def main() -> None:
    keep = None
    clean = BANK / "rvl_hand_keep.npy"  # written by writing.clean
    if clean.exists():
        keep = {"rvl_hand": np.load(clean)}
    jobs = [(n, s, c, keep) for n, splits in SETS.items() for s, c in splits.items()]
    for source in CLASS_OF:
        load(source)  # unpack once, before the processes start
    with ProcessPoolExecutor(workers(1.0)) as pool:
        for message in pool.map(build, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    main()
