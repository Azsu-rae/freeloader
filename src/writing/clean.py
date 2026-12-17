"""Remove from the RVL-CDIP "handwritten" lines those that look printed.

The page label covers letterheads, stamps and typed names too. The one-class model of printed text (novelty.heatmap:
fitted on printed pages only, so it never saw a handwriting label) scores each line; a line is kept when its cells
are further from "printed" than 95% of the cells of unseen printed RVL-CDIP lines. Lines that are too short to be
judged are dropped. Only training and validation lines are cleaned: test lines keep their noisy labels.

Run:  python -m writing.clean     (after writing.bank; writes data/writing/bank/rvl_hand_keep.npy)
"""
from __future__ import annotations

import cv2
import numpy as np

from novelty.heatmap import CELL, TILE, ZOOM, Encoder, Printed
from scipy import ndimage as ndi
from writing import BANK, SEED
from writing.bank import load

HEIGHT = 20  # text height at which lines are compared


def sheets(lines: list[np.ndarray], encoder: Encoder):
    """Lines are stacked on white sheets and described; yields (line index, its cells)."""
    side, pitch = TILE * CELL * 2, round(HEIGHT * 2.2 * ZOOM)
    per = side // pitch
    for start in range(0, len(lines), per):
        sheet = np.zeros((side, side), np.float32)
        spans = []
        for k, a in enumerate(lines[start:start + per]):
            h = round(HEIGHT * ZOOM)
            a = cv2.resize(a, (max(8, round(a.shape[1] * h / a.shape[0])), h), interpolation=cv2.INTER_AREA)
            a = a[:, :side - 28].astype(np.float32) / 255
            y = k * pitch + pitch // 4
            sheet[y:y + h, 14:14 + a.shape[1]] = a
            spans.append((start + k, y, y + h))
        feats = encoder.cells((255 * (1 - sheet)).astype(np.uint8))
        n = side // CELL
        has = (sheet.reshape(n, CELL, n, CELL).mean((1, 3)) > 0.01).astype(np.float32)
        weight = ndi.uniform_filter(has, 3, mode="constant")[..., None]
        feats = ndi.uniform_filter(feats * has[..., None], (3, 3, 1), mode="constant") / np.maximum(weight, 1e-6)
        for i, y0, y1 in spans:
            r = slice(y0 // CELL, y1 // CELL + 1)
            yield i, feats[r][has[r] > 0]


def main() -> None:
    encoder, rng = Encoder(), np.random.default_rng(SEED)
    meta, ink = load("rvl_print")
    cells = dict(sheets([ink[i] for i in meta.index[meta["split"] == "train"][:1500]], encoder))
    model = Printed(np.concatenate([c[rng.permutation(len(c))[:15]] for c in cells.values()]))
    held = dict(sheets([ink[i] for i in meta.index[meta["split"] == "val"]], encoder))
    held = np.array([model.distance(c).mean() for c in held.values() if len(c) >= 8])
    limit = np.quantile(held, 0.95)
    meta, ink = load("rvl_hand")
    keep = np.ones(len(meta), bool)
    for i, c in sheets(ink, encoder):
        keep[i] = len(c) >= 8 and model.distance(c).mean() > limit
    share = meta.assign(keep=keep).groupby("split")["keep"].mean()
    print(f"lines kept (limit {limit:.1f}): " + ", ".join(f"{k} {v:.1%}" for k, v in share.items()))
    np.save(BANK / "rvl_hand_looks_handwritten.npy", keep)
    keep[(meta["split"] == "test").to_numpy()] = True
    np.save(BANK / "rvl_hand_keep.npy", keep)


if __name__ == "__main__":
    main()
