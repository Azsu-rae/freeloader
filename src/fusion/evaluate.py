"""Tune the rules on mixed validation pages, then score whole systems once on mixed test pages.

Score: for each label, Jaccard index (IoU) ON INK PIXELS; and the share of the ink sent to the right reader.
Mixed pages are DocLayNet pages whose text was partly replaced by lines of the four kinds of writing: they have exact
labels, but they are NOT real course pages (see fusion.real).

Run:  python -m fusion.evaluate     (after writing.classify, layout.evaluate and writing.distill; writes results/fusion/)
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import cv2
import numpy as np

from fusion import LABELS, RESULTS, UNKNOWN
from fusion.system import Detector, Page, Params, Writer, combine, draw, gather, merge
from layout import RESULTS as LAYOUT_RESULTS, SEED
from layout.evaluate import images
from runtime import heavy
from writing import DATA as WRITING, RESULTS as WRITING_RESULTS

GRID = {"table": [0.15, 0.25, 0.35, 0.5, 0.65], "figure": [0.15, 0.25, 0.35, 0.5, 0.65],
        "formula": [0.15, 0.25, 0.35, 0.5, 0.65], "handwriting": [0.5, 0.65, 0.8, 0.9, 1.1],
        "unknown": ["off", "0.999", "0.99", "0.95"]}


def confusion(truth: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Rows: true label; columns: answer (0 = no answer, last = unknown). Pixels without a true label are ignored."""
    n = UNKNOWN + 1
    ok = truth > 0
    return np.bincount(truth[ok].astype(int) * n + label[ok], minlength=n * n).reshape(n, n)


def scores(m: np.ndarray) -> dict:
    inter, true, said = np.diag(m)[1:-1], m.sum(1)[1:-1], m.sum(0)[1:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(true > 0, inter / np.maximum(true + said - inter, 1), np.nan)
    return {"iou": dict(zip(LABELS, [None if np.isnan(v) else float(v) for v in iou])), "mean_iou": float(np.nanmean(iou)),
            "right_reader": float(inter.sum() / max(m.sum(), 1)), "unknown": float(m[:, UNKNOWN].sum() / max(m.sum(), 1)),
            "no_answer": float(m[:, 0].sum() / max(m.sum(), 1))}


def with_intervals(per_page: np.ndarray) -> dict:
    out = scores(per_page.sum(0))
    rng = np.random.default_rng(SEED)
    boot = [scores(per_page[rng.integers(len(per_page), size=len(per_page))].sum(0)) for _ in range(500)]
    for k in ("mean_iou", "right_reader"):
        out[f"{k}_ci95"] = [float(v) for v in np.quantile([b[k] for b in boot], [0.025, 0.975])]
    out["iou_ci95"] = {c: [float(v) for v in np.nanquantile([np.nan if b["iou"][c] is None else b["iou"][c] for b in boot],
                                                            [0.025, 0.975])] for c in LABELS if out["iou"][c] is not None}
    out["confusion"] = per_page.sum(0).tolist()
    return out


def collect(split: str, detectors: dict[str, Detector], writer: Writer) -> list[tuple]:
    """(file, page, boxes of each detector, true label of the ink pixels). The writer runs once per page."""
    out, names = [], list(detectors)
    for f in images(f"mixed_{split}"):
        bgr = cv2.imread(str(f))
        page = gather(bgr, detectors[names[0]], writer)
        boxes = {names[0]: page.boxes, **{n: detectors[n](bgr) for n in names[1:]}}
        truth = cv2.imread(str(f.with_name(f"{f.stem}_truth.png")), 0)
        out.append((f, page, boxes, truth[page.y, page.x]))
    return out


def use(page: Page, boxes: np.ndarray) -> Page:
    return replace(page, boxes=boxes)


def tune(pages: list[tuple], detector: str, reject: dict, fixed: dict | None = None) -> tuple[Params, float]:
    """One threshold at a time, twice over; fixed: thresholds that must not move."""
    fixed = fixed or {}

    def value(p: Params) -> float:
        m = sum(confusion(t, combine(use(g, b[detector]), p, reject)[0]) for _, g, b, t in pages)
        return scores(m)["mean_iou"]

    best = Params(**fixed)
    top = value(best)
    for _ in range(2):
        for name, values in GRID.items():
            if name in fixed or (name == "unknown" and not any(g.far.any() for _, g, _, _ in pages)):
                continue
            for v in values:
                p = replace(best, **{name: v})
                s = value(p)
                if s > top + 1e-6:
                    best, top = p, s
    return best, top


def choose_writer() -> tuple[str, dict]:
    """The rules of APPROACH.md, section 7, on cross-source macro-F1."""
    def cross(file: str, method: str) -> float:
        r = json.loads((WRITING_RESULTS / f"{file}.json").read_text())
        return float(np.mean([r[d][method]["other"]["macro_f1"] for d in ("g1_to_g2", "g2_to_g1")]))

    b0, b1, b2 = cross("dinov2", "boosting"), cross("dinov2", "gaussian"), cross("dinov2", "stacking")
    facts = {"B0_boosting": b0, "B1_gaussian": b1, "B2_stacking": b2}
    if (WRITING_RESULTS / "student.json").exists():
        facts["B3_student"] = cross("student", "gaussian")
    if b1 - b0 < 0.05:
        return "handcrafted:boosting", facts
    if facts.get("B3_student", -1) >= b1 - 0.02:
        return "student:gaussian", facts  # the light version keeps the quality
    return ("dinov2:stacking" if b2 >= max(b0, b1) + 0.01 else "dinov2:gaussian"), facts


def main() -> None:
    heavy()
    RESULTS.mkdir(parents=True, exist_ok=True)
    layout = json.loads((LAYOUT_RESULTS / "results.json").read_text())
    kept = layout["chosen"]
    other = "clean" if kept == "hand" else "hand"
    writer_name, facts = choose_writer()
    print(f"chosen before looking at mixed pages: {kept} + {writer_name}", facts, flush=True)
    off = {"handwriting": 1.1}
    # name: (detector, writer, thresholds that do not move)
    systems = {"chosen": (kept, writer_name, {}), "chosen, no handwriting rule": (kept, writer_name, off),
               f"detector {other}": (other, writer_name, {}), "no deep learning": ("forest", "handcrafted:boosting", {}),
               "DINOv2": (kept, "dinov2:gaussian", {}), "student": (kept, "student:gaussian", {})}
    if not (WRITING / "models" / "student" / "gaussian.joblib").exists():
        systems.pop("student")
    seen, results = set(), {}
    detectors = {n: Detector(n) for n in dict.fromkeys(d for d, _, _ in systems.values())}
    for name_w in dict.fromkeys(w for _, w, _ in systems.values()):
        writer = Writer(name_w)
        val, test = collect("val", detectors, writer), None
        for name, (d, w, fixed) in systems.items():
            if w != name_w or (d, w, str(fixed)) in seen:
                continue
            seen.add((d, w, str(fixed)))
            params, top = tune(val, d, writer.reject, fixed)
            test = test or collect("test", detectors, writer)
            per_page = np.array([confusion(t, combine(use(g, b[d]), params, writer.reject)[0]) for _, g, b, t in test])
            results[name] = {"detector": d, "writer": w, "params": asdict(params), "validation_mean_iou": top,
                             **with_intervals(per_page)}
            print(f"{name:<30} mean IoU {results[name]['mean_iou']:.3f}  right reader {results[name]['right_reader']:.3f}",
                  flush=True)
            if name == "chosen":
                (RESULTS / "system.json").write_text(json.dumps(
                    {"detector": d, "writer": w, "params": asdict(params), "why": facts}, indent=1))
                gallery(test, per_page, d, params, writer.reject)
        del val, test
    (RESULTS / "results.json").write_text(json.dumps(results, indent=1))


def gallery(pages: list[tuple], per_page: np.ndarray, detector: str, params: Params, reject: dict, n: int = 12) -> None:
    """The worst pages, for the error analysis. They show dataset pages: written to data/, not to results/."""
    folder = WRITING.parent / "fusion" / "worst"
    folder.mkdir(parents=True, exist_ok=True)
    right = np.array([np.trace(m) / max(m.sum(), 1) for m in per_page])
    for rank, i in enumerate(np.argsort(right)[:n]):
        f, g, b, _ = pages[i]
        g = use(g, b[detector])
        regions = merge(g, *combine(g, params, reject))
        cv2.imwrite(str(folder / f"{rank:02d}_{right[i]:.2f}_{f.stem[:12]}.jpg"), draw(cv2.imread(str(f)), regions))


if __name__ == "__main__":
    main()
