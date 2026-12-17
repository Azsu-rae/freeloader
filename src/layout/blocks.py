"""A0: layout without deep learning.

  1. RLSA: smear the ink along rows and along columns, keep what both fill: paragraphs, tables and figures become blocks
  2. describe each block with about 20 numbers that a person can check (rules, crossings, line spacing, ...)
  3. random forest, with its out-of-bag (OOB) error and the importance of each number

Run:  python -m layout.blocks     (after layout.data; writes data/layout/forest.joblib and the predictions)
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from layout import DATA, PAGES, REGIONS, RESULTS, SEED
from layout.evaluate import images, iou, save_predictions, truth
from runtime import SMOKE, heavy, workers
from writing.pages import ink_of

TRAIN_PAGES, TUNING_PAGES = (60, 30) if SMOKE else (3000, 200)
SMEARS = [(x, y) for x in (0.02, 0.04, 0.08) for y in (0.01, 0.02, 0.035)]  # share of the page width, height
OTHER = len(REGIONS)  # a block that matches no region
NAMES = ["width", "height", "aspect", "center_x", "center_y", "filled_by_block", "ink_density", "gray_tones",
         "horizontal_rules", "longest_horizontal_rule", "vertical_rules", "longest_vertical_rule", "rule_crossings",
         "text_rows", "row_height", "row_height_spread", "row_spacing_spread", "blank_columns", "component_height",
         "component_height_spread", "components_per_area", "largest_component"]


def _close(m: np.ndarray, along_x: int, along_y: int) -> np.ndarray:
    pad = max(along_x, along_y)  # OpenCV treats the outside as ink-free only with a margin
    big = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    big = cv2.morphologyEx(big, cv2.MORPH_CLOSE, np.ones((max(1, along_y), max(1, along_x)), np.uint8))
    return big[pad:-pad, pad:-pad]


def segment(mask: np.ndarray, smear: tuple[float, float]):
    """RLSA. Returns (labels of the blocks, boxes x y w h area)."""
    H, W = mask.shape
    both = _close(mask, round(smear[0] * W), 1) & _close(mask, 1, round(smear[1] * H))
    both = _close(both, max(3, round(0.012 * W)), 3)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(both, connectivity=8)
    return labels, stats


def _runs(on: np.ndarray) -> np.ndarray:
    edge = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    return edge.reshape(-1, 2)


def _rules(m: np.ndarray, horizontal: bool) -> tuple[int, float, np.ndarray]:
    """Thin straight lines: how many, the longest (share of the side), and where."""
    side = m.shape[1 if horizontal else 0]
    n = max(15, side // 4)
    if side < n:
        return 0, 0.0, np.zeros_like(m)
    long = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, n) if horizontal else (n, 1), np.uint8))
    thick = cv2.morphologyEx(long, cv2.MORPH_OPEN, np.ones((5, 1) if horizontal else (1, 5), np.uint8))
    long = long & (1 - thick)
    count, _, stats, _ = cv2.connectedComponentsWithStats(long, connectivity=8)
    if count < 2:
        return 0, 0.0, long
    return count - 1, float(stats[1:, 2 if horizontal else 3].max() / side), long


def _spread(v: np.ndarray) -> float:
    return float(np.std(v) / max(np.mean(v), 1e-6)) if len(v) > 1 else 0.0


def measure(gray: np.ndarray, mask: np.ndarray, block: np.ndarray, x: int, y: int) -> list[float]:
    """gray, mask, block: the rectangle of one block; x, y: its corner divided by the size of the page is added later."""
    h, w = mask.shape
    nh, longest_h, rules_h = _rules(mask, True)
    nv, longest_v, rules_v = _rules(mask, False)
    crossings = 0
    if nh and nv:
        wide = np.ones((3, 3), np.uint8)
        crossings = cv2.connectedComponents(cv2.dilate(rules_h, wide) & cv2.dilate(rules_v, wide))[0] - 1
    text = mask & (1 - (rules_h | rules_v))
    rows = _runs(text.mean(1) > 0.01)
    rows = rows[(rows[:, 1] - rows[:, 0]) > 2] if len(rows) else rows
    heights = rows[:, 1] - rows[:, 0] if len(rows) else np.array([0])
    blank = _runs(text.mean(0) < 0.01)
    blank = int(((blank[:, 1] - blank[:, 0]) > max(4, 0.02 * w)).sum()) if len(blank) else 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(text, connectivity=8)
    parts = stats[1:] if n > 1 else np.zeros((1, 5), int)
    return [w, h, np.log(w / h), x + w / 2, y + h / 2, float((block > 0).mean()), float(mask.mean()),
            float(((gray > 60) & (gray < 200)).mean()), nh, longest_h, nv, longest_v, crossings, len(rows),
            float(np.median(heights)), _spread(heights), _spread(np.diff(rows[:, 0])) if len(rows) > 2 else 0.0, blank,
            float(np.median(parts[:, 3])), _spread(parts[:, 3]), len(parts) / (w * h) * 1000,
            float(parts[:, 4].max() / max(mask.sum(), 1))]


def blocks(gray: np.ndarray, smear: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """(boxes x1 y1 x2 y2 between 0 and 1, measurements)"""
    H, W = gray.shape
    mask = (ink_of(gray) > 0.4).astype(np.uint8)
    labels, stats = segment(mask, smear)
    boxes, values = [], []
    for k in range(1, len(stats)):
        x, y, w, h, _ = stats[k]
        if w < 8 or h < 5:
            continue
        area = slice(y, y + h), slice(x, x + w)
        v = measure(gray[area], mask[area], labels[area] == k, x, y)
        for i, size in ((0, W), (1, H), (3, W), (4, H), (14, H), (18, H)):  # lengths become shares of the page
            v[i] = v[i] / size
        boxes.append([x / W, y / H, (x + w) / W, (y + h) / H])
        values.append(v)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(values, np.float32).reshape(-1, len(NAMES))


def read(file, long: int = 640) -> np.ndarray:
    """Gray page at the size the detector sees."""
    gray = cv2.imread(str(file), 0)
    s = long / max(gray.shape)
    if abs(s - 1) > 0.01:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return gray


def training_blocks(file, smear):
    """Blocks of a page with the region each one matches (IoU of at least 0.5)."""
    cv2.setNumThreads(1)
    boxes, values = blocks(read(file), smear)
    t = truth(file)
    y = np.full(len(boxes), OTHER)
    if len(t) and len(boxes):
        m = iou(boxes, t[:, 1:])
        best = m.argmax(1)
        y = np.where(m.max(1) >= 0.5, t[best, 0].astype(int), OTHER)
    return values, y


def found(file, smear) -> list[tuple[int, float]]:
    """For each true region: its class, and the IoU of the block that covers it best."""
    cv2.setNumThreads(1)
    boxes, _ = blocks(read(file), smear)
    t = truth(file)
    best = iou(t[:, 1:], boxes).max(1) if len(boxes) and len(t) else np.zeros(len(t))
    return list(zip(t[:, 0].astype(int).tolist(), best.tolist()))


def classify(boxes: np.ndarray, values: np.ndarray, forest) -> np.ndarray:
    """n x 6 (class, confidence, x1, y1, x2, y2); blocks taken for "other" are dropped."""
    if not len(boxes):
        return np.zeros((0, 6), np.float32)
    p = forest.predict_proba(values)
    best = forest.classes_[p.argmax(1)]
    keep = best != OTHER
    return np.c_[best, p.max(1), boxes][keep].astype(np.float32)


def job(file, smear):
    cv2.setNumThreads(1)
    return file.stem, *blocks(read(file), smear)


def main() -> None:
    heavy()
    rng = np.random.default_rng(SEED)
    files = sorted((PAGES / "clean" / "images" / "train").glob("*.jpg"))
    files = [files[i] for i in rng.permutation(len(files))[:TUNING_PAGES + TRAIN_PAGES]]
    tuning, training = files[:TUNING_PAGES], files[TUNING_PAGES:]
    with ProcessPoolExecutor(workers(0.5)) as pool:
        scores = {}
        for smear in SMEARS:  # the smearing that finds most regions, each class counting the same
            f = [v for page in pool.map(partial(found, smear=smear), tuning, chunksize=10) for v in page]
            c, v = np.array([a for a, _ in f]), np.array([b for _, b in f])
            scores[smear] = float(np.mean([(v[c == k] >= 0.5).mean() for k in np.unique(c)]))
        smear = max(scores, key=scores.get)
        print(f"smearing {smear}: {scores[smear]:.1%} of the regions have a block (mean of the classes)", flush=True)
        parts = list(pool.map(partial(training_blocks, smear=smear), training, chunksize=20))
        X, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        forest = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample", oob_score=True,
                                        n_jobs=workers(1.0), random_state=SEED).fit(X, y)
        oob = forest.classes_[np.nan_to_num(forest.oob_decision_function_).argmax(1)]
        info = {"smear": smear, "regions_with_a_block": scores[smear], "blocks": len(y), "oob_accuracy": forest.oob_score_,
                "oob_recall": {(REGIONS + ["other"])[c]: float((oob[y == c] == c).mean()) for c in np.unique(y)},
                "importance": dict(sorted(zip(NAMES, forest.feature_importances_.tolist()), key=lambda v: -v[1]))}
        print(json.dumps(info, indent=1), flush=True)
        DATA.mkdir(parents=True, exist_ok=True)
        joblib.dump({"forest": forest, "smear": smear}, DATA / "forest.joblib")
        forest.n_jobs = 1  # one page at a time
        for where in ("val", "test", "mixed_val", "mixed_test"):
            out = {name: classify(b, v, forest) for name, b, v in
                   pool.map(partial(job, smear=smear), images(where), chunksize=20)}
            save_predictions("forest", where, out)
            print(f"{where}: {len(out):,} pages", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "forest.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
