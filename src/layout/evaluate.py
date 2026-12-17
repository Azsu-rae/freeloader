"""Problem A: the same evaluator for the random forest (A0) and both detectors (A1).

  1. AP50 and AP50-95 per class on DocLayNet (COCO definition: 101 recall points, IoU 0.50 to 0.95)
  2. handwriting errors: share of the ink of pasted handwriting that falls in a predicted table, figure or formula

95% intervals come from resampling pages. The detector kept for the whole system is chosen on VALIDATION pages, with
the rule written in APPROACH.md, section 7.

Run:  python -m layout.evaluate     (after layout.blocks and layout.train; writes results/layout/)
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from layout import DATA, PAGES, REGIONS, RESULTS, SEED
from runtime import SMOKE, heavy
from writing import CLASSES

PREDICTIONS = DATA / "predictions"
IOUS = np.linspace(0.5, 0.95, 10)
RESAMPLES = 20 if SMOKE else 100
SHOWN = 0.25  # confidence above which a box counts as "predicted" in the handwriting test
MODELS = ["forest", "clean", "hand"]
NON_TEXT = [1, 2, 3]


def images(where: str) -> list:
    """where: val, test (DocLayNet) or mixed_val, mixed_test."""
    if where.startswith("mixed"):
        files = sorted(f.with_suffix(".png") for f in (PAGES / "mixed" / where.split("_")[1]).glob("*.csv"))
    else:
        files = sorted((PAGES / "clean" / "images" / where).glob("*.jpg"))
    return files[:40] if SMOKE else files


def save_predictions(model: str, where: str, boxes: dict[str, np.ndarray]) -> None:
    """boxes: page -> n x 6 array (class, confidence, x1, y1, x2, y2), coordinates between 0 and 1."""
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    names = list(boxes)
    rows = [np.asarray(boxes[n], np.float32).reshape(-1, 6) for n in names]
    np.savez(PREDICTIONS / f"{model}_{where}.npz", names=np.array(names), n=[len(r) for r in rows],
             boxes=np.concatenate(rows))


def read_predictions(model: str, where: str) -> dict[str, np.ndarray]:
    with np.load(PREDICTIONS / f"{model}_{where}.npz") as d:
        return dict(zip(d["names"].tolist(), np.split(d["boxes"], np.cumsum(d["n"])[:-1])))


def truth(image) -> np.ndarray:
    """n x 5: class, x1, y1, x2, y2"""
    text = (image.parents[2] / "labels" / image.parent.name / f"{image.stem}.txt").read_text()
    t = np.array([[float(v) for v in line.split()] for line in text.splitlines()]).reshape(-1, 5)
    return np.c_[t[:, 0], t[:, 1:3] - t[:, 3:5] / 2, t[:, 1:3] + t[:, 3:5] / 2]


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    area = [(x[:, 2:] - x[:, :2]).prod(1) for x in (a, b)]
    return inter / np.maximum(area[0][:, None] + area[1][None] - inter, 1e-12)


def match(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """pred sorted by decreasing confidence. For each prediction and IoU level: does it find a new true box?"""
    hit = np.zeros((len(pred), len(IOUS)), bool)
    for c in np.unique(pred[:, 0]):
        p, t = np.flatnonzero(pred[:, 0] == c), np.flatnonzero(true[:, 0] == c)
        if not len(t):
            continue
        m = iou(pred[p, 2:], true[t, 1:])
        for k, level in enumerate(IOUS):
            free = np.ones(len(t), bool)
            for i in np.flatnonzero(m.max(1) >= level):
                j = int(np.argmax(m[i] * free))
                if free[j] and m[i, j] >= level:
                    free[j], hit[p[i], k] = False, True
    return hit


def average_precision(hit: np.ndarray, weight: np.ndarray, n_true: float) -> np.ndarray:
    """AP at each IoU level. hit: predictions by decreasing confidence; weight: how often their page was drawn."""
    if n_true == 0:
        return np.full(len(IOUS), np.nan)
    if not len(hit):
        return np.zeros(len(IOUS))
    tp = np.cumsum(hit * weight[:, None], 0)
    recall, precision = tp / n_true, tp / np.maximum(np.cumsum(weight)[:, None], 1e-12)
    precision = np.maximum.accumulate(precision[::-1], 0)[::-1]
    out = []
    for k in range(len(IOUS)):
        i = np.searchsorted(recall[:, k], np.linspace(0, 1, 101))
        out.append(np.where(i < len(hit), precision[np.minimum(i, len(hit) - 1), k], 0).mean())
    return np.array(out)


def detection_scores(model: str, where: str) -> dict:
    pred = read_predictions(model, where)
    files = [f for f in images(where) if f.stem in pred]
    P, T = [], []
    for i, f in enumerate(files):
        p, t = pred[f.stem], truth(f)
        p = p[np.argsort(-p[:, 1], kind="stable")]
        P.append((p[:, :2], np.full(len(p), i), match(p, t)))
        T.append(np.bincount(t[:, 0].astype(int), minlength=len(REGIONS)))
    box, page, hit = (np.concatenate([p[k] for p in P]) for k in range(3))
    T = np.array(T)
    order = np.argsort(-box[:, 1], kind="stable")
    box, page, hit = box[order], page[order], hit[order]
    of = [np.flatnonzero(box[:, 0] == c) for c in range(len(REGIONS))]

    def ap(times: np.ndarray) -> np.ndarray:
        return np.array([average_precision(hit[i], times[page[i]], float(times @ T[:, c])) for c, i in enumerate(of)])

    value = ap(np.ones(len(files)))
    rng = np.random.default_rng(SEED)
    boot = np.array([ap(rng.multinomial(len(files), np.full(len(files), 1 / len(files))).astype(float)).mean(1)
                     for _ in range(RESAMPLES)])
    out = {r: {"AP50": float(value[c, 0]), "AP50-95": float(value[c].mean()), "boxes": int(T[:, c].sum()),
               "ci95": [float(v) for v in np.nanquantile(boot[:, c], [0.025, 0.975])]} for c, r in enumerate(REGIONS)}
    out["non_text_mean_AP50-95"] = float(np.nanmean([value[c].mean() for c in NON_TEXT]))
    return out


def handwriting_errors(model: str, where: str) -> dict:
    """Per kind of pasted writing: share of its ink, and share of its blocks, taken for a table, figure or formula."""
    pred = read_predictions(model, where)
    ink, blocks = [], {k: [] for k in range(1, len(CLASSES) + 1)}
    for f in images(where):
        kinds = cv2.imread(str(f.with_name(f"{f.stem}_truth.png")), 0)
        H, W = kinds.shape
        taken = np.zeros((H, W), bool)
        for c, conf, x1, y1, x2, y2 in pred.get(f.stem, np.zeros((0, 6))):
            if c in NON_TEXT and conf >= SHOWN:
                taken[int(y1 * H):int(np.ceil(y2 * H)), int(x1 * W):int(np.ceil(x2 * W))] = True
        row = []
        for b in pd.read_csv(f.with_suffix(".csv")).itertuples():
            if isinstance(b.kind, str):  # pasted
                k = CLASSES.index(b.kind) + 1
                area = slice(int(b.y), int(b.y + b.h) + 1), slice(int(b.x), int(b.x + b.w) + 1)
                mine = kinds[area] == k
                if mine.any():
                    blocks[k].append((taken[area] & mine).sum() / mine.sum() > 0.5)
                    row.append((k, (taken[area] & mine).sum(), mine.sum()))
        ink.append([[sum(r[j] for r in row if r[0] == k) for j in (1, 2)] for k in blocks])
    ink = np.array(ink, float)  # pages x kinds x (wrong, all)
    rng = np.random.default_rng(SEED)
    draws = [ink[rng.integers(len(ink), size=len(ink))].sum(0) for _ in range(500)]
    hand = [i for i, c in enumerate(CLASSES) if c.startswith("handwritten")]
    share = lambda s, i: float(s[i, 0].sum() / max(s[i, 1].sum(), 1))  # noqa: E731
    total = ink.sum(0)
    return {"handwriting_ink": share(total, hand),
            "ci95": [float(v) for v in np.quantile([share(d, hand) for d in draws], [0.025, 0.975])],
            "by_kind": {c: {"ink": share(total, [i]), "blocks": float(np.mean(blocks[i + 1])) if blocks[i + 1] else None,
                            "n_blocks": len(blocks[i + 1])} for i, c in enumerate(CLASSES)}}


def main() -> None:
    heavy()
    results: dict = {}
    for model in MODELS:
        results[model] = {}
        for where in ("val", "test", "mixed_val", "mixed_test"):
            if (PREDICTIONS / f"{model}_{where}.npz").exists():
                f = handwriting_errors if where.startswith("mixed") else detection_scores
                results[model][where] = f(model, where)
        if "test" in results[model]:
            print(f"{model:<7}", {r: round(results[model]["test"][r]["AP50-95"], 3) for r in REGIONS},
                  "handwriting taken for something else:",
                  round(results[model].get("mixed_test", {}).get("handwriting_ink", float("nan")), 3), flush=True)
    a, b = results.get("clean", {}), results.get("hand", {})
    if "mixed_val" in a and "mixed_val" in b:
        lost = a["val"]["non_text_mean_AP50-95"] - b["val"]["non_text_mean_AP50-95"]
        gained = a["mixed_val"]["handwriting_ink"] - b["mixed_val"]["handwriting_ink"]
        results["chosen"] = "hand" if gained > 0 and lost <= 0.01 else "clean"
        results["choice"] = {"validation_AP_lost": lost, "validation_handwriting_errors_removed": gained}
        print("kept for the system:", results["chosen"], results["choice"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
