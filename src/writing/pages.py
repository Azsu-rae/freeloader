"""From a page image to its ink: paper, shadows, page borders, ruled lines and specks removed; then to text lines.

The same function prepares training lines and, later, real pages.
"""
from __future__ import annotations

import cv2
import numpy as np


def ink_of(gray: np.ndarray) -> np.ndarray:
    """Ink map of a page or a line: float 0 (paper) to 1 (full ink), whatever the paper and the lighting."""
    g = cv2.medianBlur(gray, 3) if min(gray.shape) > 40 else gray
    k = max(15, min(gray.shape) // 16) | 1
    paper = cv2.GaussianBlur(cv2.dilate(g, np.ones((k, k), np.uint8)), (0, 0), k / 3)
    depth = cv2.subtract(paper, gray)
    t, _ = cv2.threshold(depth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(0.6 * t, 12)  # below Otsu: faint dots matter, above all in Arabic
    mask = depth > t
    if not mask.any():
        return np.zeros(gray.shape, np.float32)
    full = max(float(np.percentile(depth[mask], 75)), 25.0)
    a = np.clip(depth.astype(np.float32) / full, 0, 1)
    a[(a < 0.2) | (cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)] = 0  # noise of the paper
    return a


def remove_rules(ink: np.ndarray) -> np.ndarray:
    """Erase long straight lines. They must be THIN: a dense row of small print is long too, but thicker."""
    out = ink.copy()
    for horizontal in (True, False):
        mask = (out > 0.3).astype(np.uint8)
        size = (lambda along, across: np.ones((across, along) if horizontal else (along, across), np.uint8))
        run = max(60, mask.shape[1 if horizontal else 0] // 8)
        strokes = cv2.morphologyEx(mask, cv2.MORPH_OPEN, size(1, 5))  # what crosses a rule
        # Gaps up to 2 px are closed: enough for a worn rule, too little to bridge the space between two words.
        long = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, size(3, 1)), cv2.MORPH_OPEN, size(run, 1))
        seeds = long & (1 - cv2.morphologyEx(long, cv2.MORPH_OPEN, size(1, 6)))  # at most 5 px thick
        if seeds.any():  # follow each rule on both sides, through the text it crosses
            near = cv2.dilate(seeds, size(4 * run + 1, 3))
            thin = mask & (1 - strokes) & near
            out[_long_in(thin, horizontal) > 0] = 0
            out[(cv2.dilate(seeds, size(1, 3)) > 0) & (strokes == 0)] = 0
    return out


def _long_in(m: np.ndarray, horizontal: bool) -> np.ndarray:
    """Pieces at least 8 px long in the direction of the rule: dots of letters are kept."""
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, 8) if horizontal else (8, 1), np.uint8))


def remove_borders(ink: np.ndarray) -> np.ndarray:
    """Erase what cannot be writing: scan borders, big solid areas, and specks."""
    mask = (ink > 0.4).astype(np.uint8)
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x, y, bw, bh, area = stats.T
    on_edge = (x <= 2) | (y <= 2) | (x + bw >= w - 2) | (y + bh >= h - 2)
    large = (bh > 0.05 * h) | (bw > 0.1 * w)
    long = np.maximum(bw, bh) > 15 * np.minimum(bw, bh)
    solid = area > 0.5 * bw * bh
    bad = on_edge & large & (solid | long)  # never a sparse component: it may be a grid holding the text
    thickness = np.zeros(n, np.float32)  # half the width of the thickest part: letters are thin, even bold ones
    np.maximum.at(thickness, labels.ravel(), cv2.distanceTransform(mask, cv2.DIST_L2, 3).ravel())
    bad |= thickness > 0.011 * h
    bad |= (bh > 0.25 * h) & (bw < 0.02 * w)
    bad[0] = False
    small = area < 5
    small[0] = False
    writing = (mask > 0) & ~small[labels] & ~bad[labels]
    near = cv2.dilate(writing.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    has_neighbor = np.zeros(n, bool)
    has_neighbor[np.unique(labels[near])] = True
    bad |= small & ~has_neighbor  # a lone speck; next to writing it is a dot
    kill = cv2.dilate(bad[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.where(kill & ~((labels > 0) & ~bad[labels]), 0, ink)


def clean_page(gray: np.ndarray) -> np.ndarray:
    return remove_borders(remove_rules(ink_of(gray)))


def text_lines(ink: np.ndarray, min_h: int = 8, max_h: int = 60, min_aspect: float = 6) -> list[np.ndarray]:
    """Cut a page into lines at empty rows, then cut each line at wide gaps (columns)."""
    mask = ink > 0.4
    out = []
    for y0, y1 in _runs(mask.mean(1) > 0.004):
        if not min_h <= y1 - y0 <= max_h:
            continue
        band = mask[y0:y1]
        filled = cv2.morphologyEx(band.any(0).astype(np.uint8)[None], cv2.MORPH_CLOSE,
                                  np.ones((1, int(2.5 * (y1 - y0)) | 1), np.uint8))[0]
        for x0, x1 in _runs(filled > 0):
            rows = np.flatnonzero(band[:, x0:x1].any(1))
            if len(rows) < min_h or x1 - x0 < min_aspect * len(rows):
                continue
            share = band[rows[0]:rows[-1] + 1, x0:x1].mean()
            if 0.03 < share < 0.5:
                out.append(ink[y0 + rows[0]:y0 + rows[-1] + 1, x0:x1])
    return out


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    edge = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    return list(zip(edge[::2], edge[1::2]))
