"""The whole first stage. Nothing is trained here.

  detector  (A) proposes tables, figures and formulas
  writer    (B) labels every piece of line
  combine       readable rules, applied to the ink pixels only

    system = System.load()          # the configuration chosen by fusion.evaluate
    regions, labels = system.read(page)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import joblib
import numpy as np

from fusion import LABELS, RESULTS, UNKNOWN
from layout import DATA as LAYOUT
from layout.evaluate import NON_TEXT
from writing import CLASSES, DATA as WRITING
from writing.features import describe, make_encoder
from writing.handcrafted import describe_line
from writing.pages import clean_page, ink_of

LONG = 1000  # longest side of a page for problem B, as in the composed pages
LINE = (14, 30)  # height of the text lines the models have learned, in pixels
HAND = [i for i, c in enumerate(CLASSES) if c.startswith("handwritten")]
TABLE, FIGURE, FORMULA = NON_TEXT
COLORS = {"printed_latin": (224, 125, 37), "printed_arabic": (148, 184, 0), "handwritten_latin": (48, 114, 244),
          "handwritten_arabic": (71, 70, 236), "table": (226, 76, 106), "figure": (23, 138, 0),
          "formula": (172, 127, 238), "unknown": (120, 120, 120)}  # BGR


@dataclass
class Params:
    """Thresholds of the rules, set on composed validation pages by fusion.evaluate."""
    table: float = 0.3  # minimal confidence of the detector
    figure: float = 0.3
    formula: float = 0.3
    handwriting: float = 0.8  # a figure this surely handwritten is handwriting; above 1: rule off
    unknown: str = "off"  # share of validation lines accepted as writing: "0.95", "0.99", "0.999" or "off"


@dataclass
class Page:
    """Everything A and B say about a page, before the rules: the rules can be tried again without the models."""
    shape: tuple[int, int]
    y: np.ndarray  # the ink pixels
    x: np.ndarray
    piece: np.ndarray  # piece of line of each ink pixel, 0 = none
    logp: np.ndarray  # pieces x 4 classes; row 0 unused
    far: np.ndarray  # distance of each piece to the nearest class; 0 when the writer has no distance
    boxes: np.ndarray  # n x 6: class, confidence, x1, y1, x2, y2 between 0 and 1
    line: float = 20.0  # height of the text lines
    extra: dict = field(default_factory=dict)


# ---- A

class Detector:
    """name: clean or hand (YOLO11n), or forest (random forest on blocks)."""

    def __init__(self, name: str, device: str | None = None) -> None:
        self.name, self.device = name, device
        if name == "forest":
            self.model = joblib.load(LAYOUT / "forest.joblib")
        else:
            from ultralytics import YOLO
            from layout.train import best_weights
            variant, _, size = name.partition("_")
            self.size = int(size or 640)
            self.model = YOLO(str(best_weights(variant, self.size)))

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        if self.name == "forest":
            from layout.blocks import blocks, classify
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            s = 640 / max(gray.shape)
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            found = classify(*blocks(gray, self.model["smear"]), self.model["forest"])
        else:
            from layout.train import to_rows
            options = {"device": self.device} if self.device else {}
            found = to_rows(self.model.predict(bgr, imgsz=self.size, conf=0.05, iou=0.7, verbose=False, **options)[0])
        return np.asarray(found, np.float32).reshape(-1, 6)


# ---- B

def line_height(ink: np.ndarray) -> float:
    """Height of the text lines, from the height of the letters (connected components)."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((ink > 0.4).astype(np.uint8), connectivity=8)
    h = stats[1:, 3]
    h = h[(h >= 5) & (h <= 80)]
    return 1.7 * float(np.median(h)) if len(h) >= 20 else 20.0


def pieces(ink: np.ndarray, height: float) -> np.ndarray:
    """Ink closer than about one line height along a row belongs to the same piece of line."""
    mask = (ink > 0.4).astype(np.uint8)
    pad = round(1.5 * height) + 1
    m = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, round(1.2 * height)), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((max(1, round(0.3 * height)), 1), np.uint8))  # dots
    labels = cv2.connectedComponents(m[pad:-pad, pad:-pad], connectivity=8)[1]
    return labels * mask


class Writer:
    """name: ENCODER:METHOD, for example student:gaussian, dinov2:gaussian, handcrafted:boosting, dinov2:stacking."""

    def __init__(self, name: str, device: str | None = None) -> None:
        self.source, self.method = name.split(":")
        folder = WRITING / "models" / ("student" if self.source == "student" else "dinov2")
        needed = ["boosting", "gaussian", "stacking"] if self.method == "stacking" else [self.method]
        saved = {m: joblib.load(folder / f"{m}.joblib") for m in needed}
        self.models = {m: s["model"] for m, s in saved.items()}
        self.reject = saved["gaussian"]["reject"] if "gaussian" in saved else {}
        self.encoder = None if self.source == "handcrafted" else make_encoder(self.source, device)

    def _deep(self, ink: np.ndarray, piece: np.ndarray, n: int, method: str):
        feats, has = describe(self.encoder, ink)
        model, (rows, cols) = self.models[method], has.shape
        cell_logp, cell_far = np.zeros((rows, cols, len(CLASSES))), np.zeros((rows, cols))
        v = feats[has].astype(np.float32)
        if len(v):
            cell_logp[has] = model.log_proba(v)
            if method == "gaussian":
                cell_far[has] = model.distances(v).min(1)
        y, x = np.nonzero(piece)
        r, c = y * rows // ink.shape[0], x * cols // ink.shape[1]
        ok = has[r, c]
        p, r, c = piece[y, x][ok], r[ok], c[ok]
        count = np.bincount(p, minlength=n)
        logp = np.stack([np.bincount(p, cell_logp[r, c, k], n) for k in range(len(CLASSES))], 1)
        far = np.bincount(p, cell_far[r, c], n) / np.maximum(count, 1)
        return np.where(count[:, None] > 0, logp / np.maximum(count, 1)[:, None], np.log(1 / len(CLASSES))), far

    def _handcrafted(self, ink: np.ndarray, piece: np.ndarray, n: int) -> np.ndarray:
        logp = np.full((n, len(CLASSES)), np.log(1 / len(CLASSES)))
        V, owner = [], []
        order = np.argsort(piece, axis=None, kind="stable")
        ends = np.searchsorted(piece.ravel()[order], np.arange(n + 1))
        for k in range(1, n):
            at = order[ends[k]:ends[k + 1]]
            if not len(at):
                continue
            ys, xs = np.divmod(at, piece.shape[1])
            area = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
            found = describe_line(ink[area] * (piece[area] == k))
            V += found
            owner += [k] * len(found)
        if V:
            scores, owner = self.models["boosting"].log_proba(np.stack(V).astype(np.float32)), np.array(owner)
            count = np.bincount(owner, minlength=n)
            total = np.stack([np.bincount(owner, scores[:, c], n) for c in range(len(CLASSES))], 1)
            logp[count > 0] = total[count > 0] / count[count > 0][:, None]
        return logp

    def __call__(self, gray: np.ndarray):
        """(piece of each pixel at the size used, log-probabilities, distances, line height)"""
        s = LONG / max(gray.shape)
        how = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        page = cv2.resize(gray, None, fx=s, fy=s, interpolation=how)
        ink = clean_page(page)
        height = line_height(ink)
        if not 0.8 * LINE[0] <= height <= 1.2 * LINE[1]:  # text far too small or too large: change the scale
            z = float(np.clip(np.mean(LINE) / height, 0.4, 2.0)) * s
            how = cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR
            ink = clean_page(cv2.resize(gray, None, fx=z, fy=z, interpolation=how))
            height = line_height(ink)
        piece = pieces(ink, height)
        n = int(piece.max()) + 1
        far = np.zeros(n)
        if self.method == "boosting":
            logp = self._handcrafted(ink, piece, n)
        elif self.method == "stacking":
            deep, far = self._deep(ink, piece, n, "gaussian")
            logp = self.models["stacking"].predict_log_proba(np.hstack([self._handcrafted(ink, piece, n), deep]))
        else:
            logp, far = self._deep(ink, piece, n, self.method)
        return piece, logp, far, height


# ---- rules

def gather(bgr: np.ndarray, detector: Detector, writer: Writer) -> Page:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    y, x = np.nonzero(ink_of(gray) > 0.4)
    piece, logp, far, height = writer(gray)
    h, w = piece.shape
    near = cv2.dilate(piece.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
    piece = np.where(piece > 0, piece, near)  # one pixel of margin: sizes differ by rounding
    return Page((H, W), y.astype(np.int16), x.astype(np.int16), piece[y.astype(np.int64) * h // H, x.astype(np.int64) * w // W],
                logp, far, detector(bgr), height * H / h)


def combine(page: Page, params: Params, reject: dict) -> tuple[np.ndarray, list[dict]]:
    """(label of each ink pixel, boxes kept from the detector)"""
    logp = page.logp
    label = logp.argmax(1) + 1
    if params.unknown != "off" and params.unknown in reject:
        label = np.where(page.far > reject[params.unknown], UNKNOWN, label)
    label[0] = 0
    out = label[page.piece].astype(np.uint8)
    hand = np.exp(logp)[:, HAND].sum(1) / np.exp(logp).sum(1)
    hand[0] = 0
    H, W = page.shape
    kept = []
    least = {TABLE: params.table, FIGURE: params.figure, FORMULA: params.formula}
    for c, p, x1, y1, x2, y2 in page.boxes[np.argsort(page.boxes[:, 1])]:  # the surest box is painted last
        c = int(c)
        if c not in least or p < least[c]:
            continue
        inside = (page.x >= x1 * W) & (page.x < x2 * W) & (page.y >= y1 * H) & (page.y < y2 * H)
        if not inside.any():
            continue
        # Ink erased by the cleaner (solid areas) counts as "not handwriting": drawings stay figures.
        share = float(hand[page.piece[inside]].mean())
        if c == FIGURE and share >= params.handwriting:
            continue
        out[inside] = len(CLASSES) + c
        kept.append({"label": LABELS[len(CLASSES) + c - 1], "confidence": float(p), "content":
                     ("handwritten" if share > 0.5 else "printed") if c == TABLE else None,
                     "box": [int(x1 * W), int(y1 * H), int(np.ceil(x2 * W)), int(np.ceil(y2 * H))]})
    return out, kept


def merge(page: Page, label: np.ndarray, kept: list[dict]) -> list[dict]:
    """Neighboring pieces with the same label become one region; regions are listed from top to bottom."""
    H, W = page.shape
    regions = list(kept)
    prob = np.exp(page.logp).max(1) / np.exp(page.logp).sum(1)
    gap = max(3, round(1.3 * page.line))
    for k in [*range(1, len(CLASSES) + 1), UNKNOWN]:
        mine = label == k
        if not mine.any():
            continue
        m = np.zeros((H, W), np.uint8)
        m[page.y[mine], page.x[mine]] = 1
        m = cv2.dilate(m, np.ones((gap, gap), np.uint8))  # joins ink closer than `gap`
        _, blocks = cv2.connectedComponents(m, connectivity=8)
        of = blocks[page.y[mine], page.x[mine]]
        for b in np.unique(of):
            i = np.flatnonzero(mine)[of == b]
            if len(i) < 25:  # a speck
                continue
            y, x = page.y[i], page.x[i]
            regions.append({"label": (LABELS + ["unknown"])[k - 1], "confidence": float(prob[page.piece[i]].mean()),
                            "content": None, "box": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]})
    return sorted(regions, key=lambda r: (r["box"][1], r["box"][0]))


class System:
    def __init__(self, detector: str, writer: str, params: Params, device: str | None = None) -> None:
        self.names = (detector, writer)
        self.detector, self.writer, self.params = Detector(detector, device), Writer(writer, device), params

    @classmethod
    def load(cls, device: str | None = None) -> "System":
        s = json.loads((RESULTS / "system.json").read_text())
        return cls(s["detector"], s["writer"], Params(**s["params"]), device)

    def read(self, bgr: np.ndarray) -> tuple[list[dict], np.ndarray]:
        """(regions, label of every pixel: 0 = no ink, else position in LABELS + 1, or UNKNOWN)"""
        page = gather(bgr, self.detector, self.writer)
        label, kept = combine(page, self.params, self.writer.reject)
        full = np.zeros(page.shape, np.uint8)
        full[page.y, page.x] = label
        return merge(page, label, kept), full


def draw(bgr: np.ndarray, regions: list[dict]) -> np.ndarray:
    """The page with its regions. The name is written on each box: color is never the only clue."""
    out = cv2.addWeighted(bgr, 0.75, np.full_like(bgr, 255), 0.25, 0)
    t = max(1, round(max(bgr.shape) / 700))
    for r in regions:
        (x1, y1, x2, y2), color = r["box"], COLORS[r["label"]]
        out[y1:y2, x1:x2] = cv2.addWeighted(out[y1:y2, x1:x2], 0.85, np.full_like(out[y1:y2, x1:x2], color), 0.15, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, t)
        name = r["label"].replace("_", " ") + (f" ({r['content']})" if r["content"] else "")
        (w, h), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, t)
        y = max(h + 4, y1)
        cv2.rectangle(out, (x1, y - h - 4), (x1 + w + 4, y), color, -1)
        cv2.putText(out, name, (x1 + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (255, 255, 255), t, cv2.LINE_AA)
    return out
