"""Describe the cells of cleaned pages with a frozen encoder (DINOv2, or its distilled student).

A cell is a 14 px square of the page enlarged 1.5 times, averaged with its neighbors (3 x 3): about two small lines.

Features go to disk page by page, and are read back as memory maps: a whole set never sits in memory.

Run:  python -m writing.features [--encoder dinov2|student]     (writes data/writing/features/ENCODER/SET.f16 and SET.index.npz)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from novelty.heatmap import CELL, TILE, ZOOM
from runtime import heavy
from writing import CLASSES, DATA
from writing.compose import PAGES, SETS
from writing.pages import clean_page

FEATURES = DATA / "features"
SIDE = CELL / ZOOM  # side of a cell in page pixels
PURE = 0.8  # share of the ink of the 3 x 3 neighborhood that must come from one class, for training cells


class Writer:
    """SET.f16: the vectors, one after the other. SET.index.npz: line of each vector, written last (= complete)."""

    def __init__(self, encoder: str, name: str) -> None:
        folder = FEATURES / encoder
        folder.mkdir(parents=True, exist_ok=True)
        self.index = folder / f"{name}.index.npz"
        self.index.unlink(missing_ok=True)
        self.file = open(folder / f"{name}.f16", "wb")
        self.line, self.pure, self.dim = [], [], 0

    def add(self, X: np.ndarray, line: np.ndarray, pure: np.ndarray) -> None:
        if len(X):
            self.file.write(np.ascontiguousarray(X, np.float16).tobytes())
            self.line.append(np.asarray(line))
            self.pure.append(np.asarray(pure, bool))
            self.dim = X.shape[1]

    def close(self) -> int:
        self.file.close()
        line = np.concatenate(self.line)
        np.savez(self.index, line=line, pure=np.concatenate(self.pure), dim=self.dim)
        return len(line)


def is_done(encoder: str, name: str) -> bool:
    index, pages = FEATURES / encoder / f"{name}.index.npz", PAGES / name / "lines.parquet"
    return index.exists() and index.stat().st_mtime > pages.stat().st_mtime


def read_features(encoder: str, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vectors, row of lines.parquet of each vector, is it usable for training)"""
    folder: Path = FEATURES / encoder
    with np.load(folder / f"{name}.index.npz") as d:
        line, pure, dim = d["line"], d["pure"], int(d["dim"])
    return np.memmap(folder / f"{name}.f16", np.float16, "r", shape=(len(line), dim)), line, pure


def grid_size(shape: tuple[int, int]) -> tuple[int, int]:
    return tuple(max(TILE, round(s / SIDE)) for s in shape)


def to_grid(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Mean of a page-sized map over each cell."""
    return cv2.resize(a.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)


def white_page(ink: np.ndarray) -> np.ndarray:
    """What the encoder sees: the ink alone on white paper, at the size of the cell grid."""
    rows, cols = grid_size(ink.shape)
    a = cv2.resize(ink, (cols * CELL, rows * CELL), interpolation=cv2.INTER_CUBIC)
    return (255 * (1 - np.clip(a, 0, 1))).astype(np.uint8)


def describe(encoder, ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(features of every cell, which cells contain ink)."""
    rows, cols = grid_size(ink.shape)
    has = to_grid(ink > 0.4, rows, cols) > 0.01
    raw = encoder.cells(white_page(ink))
    weight = ndi.uniform_filter(has.astype(np.float32), 3, mode="constant")[..., None]
    feats = ndi.uniform_filter(raw * has[..., None], (3, 3, 1), mode="constant") / np.maximum(weight, 1e-6)
    return feats, has


def label_cells(number: np.ndarray, lines: pd.DataFrame, has: np.ndarray):
    """For each inked cell: its line (0 = none) and whether its surroundings belong to a single class."""
    rows, cols = has.shape
    cls = np.r_[-1, [CLASSES.index(c) for c in lines["cls"]]][number]
    per = np.stack([to_grid(cls == c, rows, cols) for c in range(len(CLASSES))])
    near = ndi.uniform_filter(per, (0, 3, 3), mode="constant")
    pure = near.max(0) > PURE * np.maximum(near.sum(0), 1e-6)
    line = np.zeros((rows, cols), np.int32)
    ys, xs = np.linspace(0, number.shape[0], rows + 1).round().astype(int), np.linspace(0, number.shape[1], cols + 1).round().astype(int)
    for r, c in np.argwhere(has):
        v = number[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
        v = v[v > 0]
        if len(v):
            line[r, c] = np.bincount(v).argmax()
    return line, pure


def make_encoder(name: str, device: str | None = None):
    if name == "dinov2":
        from novelty.heatmap import Encoder
        return Encoder(device)
    from writing.distill import Student
    return Student(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="dinov2", choices=["dinov2", "student"])
    args = parser.parse_args()
    heavy()
    encoder = None
    for name, splits in SETS.items():
        for split, count in splits.items():
            t0, folder, full = time.time(), PAGES / f"{name}_{split}", f"{name}_{split}"
            if is_done(args.encoder, full):
                print(f"{full}: already done")
                continue
            encoder = encoder or make_encoder(args.encoder)
            lines = pd.read_parquet(folder / "lines.parquet")
            out, offset = Writer(args.encoder, full), 0
            for i in range(count):
                ink = clean_page(cv2.imread(str(folder / f"{i:04d}.png"), 0))
                number = cv2.imread(str(folder / f"{i:04d}_lines.png"), cv2.IMREAD_UNCHANGED)
                here = lines[lines["page"] == i]
                feats, has = describe(encoder, ink)
                line, pure = label_cells(number, here, has)
                keep = line > 0
                out.add(feats[keep], line[keep] - 1 + offset, pure[keep])  # row of lines.parquet
                offset += len(here)
            print(f"{full}: {out.close():,} cells, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
