"""B0: LBP + HOG descriptors of the same composed lines.

Each line is cut out of the cleaned page, scaled to 48 px and sliced into 48 x 96 windows, as in rfvi.patches.

Run:  python -m writing.handcrafted     (after writing.compose; writes data/writing/features/handcrafted/)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from rfvi.baseline import hog_features, lbp_features
from runtime import heavy, workers
from writing.compose import PAGES, SETS
from writing.features import Writer, is_done
from writing.pages import clean_page

HEIGHT, WIDTH, MAX_WINDOWS = 48, 96, 6


def windows(ink: np.ndarray) -> list[np.ndarray]:
    """Binary windows with enough ink, spread over a line (an ink map cropped to the line)."""
    mask = ink > 0.4
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if len(rows) < 4:
        return []
    a = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    a = cv2.resize(a, (max(1, round(a.shape[1] * HEIGHT / a.shape[0])), HEIGHT), interpolation=cv2.INTER_LINEAR)
    b = (a > 0.4).astype(np.uint8)
    if b.shape[1] < WIDTH:
        b = np.pad(b, ((0, 0), (0, WIDTH - b.shape[1])))
    starts = np.arange(0, b.shape[1] - WIDTH + 1, WIDTH // 2)
    good = [s for s in starts if b[:, s:s + WIDTH].mean() > 0.04]
    good = good or [starts[int(np.argmax([b[:, s:s + WIDTH].mean() for s in starts]))]]
    return [b[:, s:s + WIDTH] for s in np.array(good)[np.linspace(0, len(good) - 1, min(MAX_WINDOWS, len(good))).astype(int)]]


def describe_line(ink: np.ndarray) -> list[np.ndarray]:
    return [np.r_[lbp_features(w), hog_features(w)].astype(np.float16) for w in windows(ink)]


def page_features(job):
    folder, i, count, offset = job
    ink = clean_page(cv2.imread(str(folder / f"{i:04d}.png"), 0))
    number = cv2.imread(str(folder / f"{i:04d}_lines.png"), cv2.IMREAD_UNCHANGED)
    F, L = [], []
    for k in range(1, count + 1):
        ys, xs = np.nonzero(number == k)
        if not len(ys):
            continue
        box = slice(max(ys.min() - 1, 0), ys.max() + 2), slice(max(xs.min() - 1, 0), xs.max() + 2)
        mine = cv2.dilate((number[box] == k).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        found = describe_line(ink[box] * mine)
        F += found
        L += [offset + k - 1] * len(found)
    return np.array(F, np.float16), np.array(L, np.int64)


def main() -> None:
    heavy()
    with ProcessPoolExecutor(workers(0.6)) as pool:
        for name, splits in SETS.items():
            for split, count in splits.items():
                full = f"{name}_{split}"
                if is_done("handcrafted", full):
                    print(f"{full}: already done")
                    continue
                n = pd.read_parquet(PAGES / full / "lines.parquet").groupby("page").size().reindex(range(count), fill_value=0)
                offsets = np.r_[0, np.cumsum(n)[:-1]]
                jobs = [(PAGES / full, i, int(n[i]), int(offsets[i])) for i in range(count)]
                out = Writer("handcrafted", full)
                for F, L in pool.map(page_features, jobs, chunksize=4):
                    out.add(F, L, np.ones(len(L), bool))
                print(f"{full}: {out.close():,} windows", flush=True)


if __name__ == "__main__":
    main()
