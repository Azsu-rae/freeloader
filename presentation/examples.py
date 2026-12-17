"""Pictures for the slots of the slides whose code has not run yet.

  examples (default)  drawn from the TRUE labels of pages we own, with a few mistakes added by hand, and a yellow band
                      "EXAMPLE" that is part of the picture. No model is used
  --real              once the models are back from Kaggle: the same pictures, from the models, without the band.
                      One page at a time, on the processor; nothing is trained. Never run so far

Run:  .venv/bin/python presentation/examples.py            -> data/slides/examples/
      .venv/bin/python presentation/examples.py --real     -> data/slides/incoming/, which the slides prefer
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from palette import COLORS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SLIDES = ROOT / "data" / "slides"
ASSETS = SLIDES / "assets"
MIXED = ROOT / "data" / "layout" / "mixed" / "val"
PAGE_NOTES, PAGE_FUSION = "f3ca457e497a", "7a3b60cf396e"  # mixed pages: start of the names
WRITING = ["printed_latin", "printed_arabic", "handwritten_latin", "handwritten_arabic"]
REGIONS = ["text", "table", "figure", "formula"]


def bgr(label: str) -> tuple[int, int, int]:
    return tuple(int(COLORS[label][i:i + 2], 16) for i in (5, 3, 1))


def boxes(page: np.ndarray, found: list, named: bool = True) -> np.ndarray:
    """found: (label, confidence or None, x1, y1, x2, y2) in pixels"""
    s = 1600 / page.shape[0]
    out = cv2.resize(page, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for label, conf, *box in sorted(found, key=lambda b: b[0] != "text"):
        x1, y1, x2, y2 = (round(v * s) for v in box)
        y1, x1 = max(y1, 0), max(x1, 0)
        area = out[y1:y2, x1:x2]
        area[:] = (0.82 * area + 0.18 * np.array(bgr(label))).astype(np.uint8)
        cv2.rectangle(out, (x1, y1), (x2, y2), bgr(label), 4)
        if named and label != "text":
            name = label.replace("_", " ") + (f" {conf:.2f}" if conf else "")
            (w, h), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
            y = max(y1, h + 14)
            cv2.rectangle(out, (x1 - 2, y - h - 14), (x1 + w + 8, y), bgr(label), -1)
            white = (40, 30, 25) if label == "handwritten_latin" else (255, 255, 255)
            cv2.putText(out, name, (x1 + 3, y - 7), cv2.FONT_HERSHEY_DUPLEX, 0.9, white, 2, cv2.LINE_AA)
    return out


def ink(shape: tuple[int, int], label: np.ndarray) -> np.ndarray:
    """label: 0 = paper, 1 to 4 = kind of writing"""
    out = np.full((*shape, 3), 255, np.uint8)
    for k, c in enumerate(WRITING, 1):
        out[label == k] = bgr(c)
    return cv2.resize(out, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)


def beside(*images: np.ndarray, titles: list[str]) -> np.ndarray:
    """Pictures side by side, each under its title."""
    h = max(i.shape[0] for i in images)
    cols = []
    for im, title in zip(images, titles):
        c = cv2.copyMakeBorder(im, 70, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(247, 250, 251))
        cv2.putText(c, title, (6, 46), cv2.FONT_HERSHEY_DUPLEX, 1.15, (48, 36, 28), 2, cv2.LINE_AA)
        cols += [c, np.full((c.shape[0], 40, 3), (247, 250, 251), np.uint8)]
    return np.hstack(cols[:-1])


def mark(im: np.ndarray) -> np.ndarray:
    """The band is added to the picture itself: the picture cannot travel without it."""
    w = im.shape[1]
    say, scale = "EXAMPLE, NOT A MODEL OUTPUT", 1.0
    (tw, th), _ = cv2.getTextSize(say, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
    scale = min(2.4, 0.9 * w / tw)
    (tw, th), _ = cv2.getTextSize(say, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
    band = np.full((int(2 * th), w, 3), (48, 194, 242), np.uint8)
    cv2.putText(band, say, ((w - tw) // 2, int(1.5 * th)), cv2.FONT_HERSHEY_DUPLEX, scale, (48, 36, 28), 2, cv2.LINE_AA)
    return np.vstack([band, im])


def mixed(start: str):
    """(page, table of the true boxes)"""
    csv = next(MIXED.glob(f"{start}*.csv"))
    return cv2.imread(str(csv.with_suffix(".png"))), pd.read_csv(csv)


def corners(b) -> list[float]:
    return [b.x, b.y, b.x + b.w, b.y + b.h]


# ---- examples: true labels, with mistakes added by hand

def examples() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    facts = json.loads((ASSETS / "facts.json").read_text())
    page = cv2.imread(str(ASSETS / "layout_page.png"))
    H, W = page.shape[:2]
    truth = [(b["region"], b["box"][0] * W, b["box"][1] * H, (b["box"][0] + b["box"][2]) * W, (b["box"][1] + b["box"][3]) * H)
             for b in facts["layout_boxes"]]
    out = {}

    def moved(box, by):
        return [v + rng.uniform(-by, by) for v in box]

    out["a1_output"] = boxes(page, [(r, 0.9 if r != "text" else None, *moved(b, 6)) for r, *b in truth])

    blocks = []  # the blocks are really computed (RLSA); only their labels come from the truth
    for x, y, w, h in facts["a0_blocks"]:
        cx, cy = (x + w / 2) * W, (y + h / 2) * H
        inside = [r for r, x1, y1, x2, y2 in truth if x1 <= cx <= x2 and y1 <= cy <= y2]
        blocks.append((inside[-1] if inside else "text", None, x * W, y * H, (x + w) * W, (y + h) * H))
    out["a0_output"] = boxes(page, blocks)

    notes, t = mixed(PAGE_NOTES)
    regions = [(b.region, None, *corners(b)) for b in t.itertuples()]
    hand = [i for i, b in enumerate(t.itertuples()) if isinstance(b.kind, str) and b.kind.startswith("handwritten")]
    wrong = [("figure" if i in hand[::2] else r, c, *b) for i, (r, c, *b) in enumerate(regions)]
    out["a1_without_handwriting"] = boxes(notes, wrong)
    out["a1_with_handwriting"] = boxes(notes, regions)

    folder = ROOT / "data" / "writing" / "pages" / "g2_val"
    number = cv2.imread(str(folder / "0001_lines.png"), cv2.IMREAD_UNCHANGED).astype(int)
    lines = pd.read_parquet(folder / "lines.parquet")
    kinds = [WRITING.index(c) + 1 for c in lines[lines["page"] == 1].sort_values("line")["cls"]]
    true, page_b = np.array([0, *kinds]), cv2.imread(str(folder / "0001.png"))
    page_b = cv2.resize(page_b, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)

    def said(errors: list[int]) -> np.ndarray:
        v = true.copy()
        for k in errors:  # print taken for handwriting, or the reverse, in the same script
            v[k] = (v[k] + 1) % 4 + 1
        return ink(number.shape, v[number])

    out["b1_output"] = beside(page_b, said([3]), titles=["page", "kind of writing"])
    out["b3_output"] = beside(said([3]), said([3, 9]), titles=["teacher", "student"])

    page_f, t = mixed(PAGE_FUSION)
    out["fusion_output"] = boxes(page_f, [(b.kind if isinstance(b.kind, str) else "printed_latin" if b.region == "text"
                                           else b.region, None, *corners(b)) for b in t.itertuples()], named=False)
    return {k: mark(v) for k, v in out.items()}


# ---- real outputs, once the models exist

def real():
    """Yields (name, picture) so that one missing model does not stop the others."""
    from fusion.system import Detector, System, Writer, gather
    page, (notes, _), (last, _) = cv2.imread(str(ASSETS / "layout_page.png")), mixed(PAGE_NOTES), mixed(PAGE_FUSION)
    written = cv2.imread(str(ROOT / "data" / "writing" / "pages" / "g2_val" / "0001.png"))

    def detect(model: str, im: np.ndarray) -> np.ndarray:
        h, w = im.shape[:2]
        return boxes(im, [(REGIONS[int(c)], p, x1 * w, y1 * h, x2 * w, y2 * h)
                          for c, p, x1, y1, x2, y2 in Detector(model, "cpu")(im) if p >= 0.25])

    def kind(writer: str) -> np.ndarray:
        g = gather(written, lambda _: np.zeros((0, 6)), Writer(writer, "cpu"))
        label = np.zeros(g.shape, int)
        label[g.y, g.x] = np.where(g.piece > 0, g.logp.argmax(1)[g.piece] + 1, 0)
        return ink(g.shape, label)

    def whole() -> np.ndarray:
        photos = sorted((ROOT / "data" / "real" / "dev" / "images").glob("*.jpg"))  # one of our own pages if there is one
        if photos:
            from fusion.real import load
            im = load(photos[0])
        else:
            im = last
        regions, _ = System.load("cpu").read(im)
        return boxes(im, [(r["label"], None, *r["box"]) for r in regions if r["label"] in COLORS], named=False)

    big = cv2.resize(written, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    jobs = {"a0_output": lambda: detect("forest", page), "a1_output": lambda: detect("hand", page),
            "a1_without_handwriting": lambda: detect("clean", notes), "a1_with_handwriting": lambda: detect("hand", notes),
            "b1_output": lambda: beside(big, kind("dinov2:gaussian"), titles=["page", "kind of writing"]),
            "b3_output": lambda: beside(kind("dinov2:gaussian"), kind("student:gaussian"), titles=["teacher", "student"]),
            "fusion_output": whole}
    for name, job in jobs.items():
        try:
            yield name, job()
        except (OSError, KeyError, ImportError) as e:
            print(f"SKIPPED  {name}: {type(e).__name__}: {e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="from the trained models")
    args = parser.parse_args()
    folder = SLIDES / ("incoming" if args.real else "examples")
    folder.mkdir(parents=True, exist_ok=True)
    for name, im in real() if args.real else examples().items():
        cv2.imwrite(str(folder / f"{name}.png"), im)
        print(f"ok       {name}  {im.shape[1]}x{im.shape[0]}")


if __name__ == "__main__":
    main()
