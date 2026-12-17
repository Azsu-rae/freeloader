"""Heat map of "how unlike printed text is this?", from frozen DINOv2 features.

  1. Cut each page into overlapping tiles; a frozen, pre-trained DINOv2 describes every 14 x 14
     pixel cell of a tile. Nothing is trained.
  2. Average the cells over 3 x 3 neighbourhoods, counting only cells that contain ink. One
     neighbourhood covers about 28 x 28 pixels of the original page (two lines of small text).
  3. On printed pages only, estimate the mean and covariance of these vectors.
  4. On any page, the score of a cell is its Mahalanobis distance to "printed".

Pages rejected in notebooks/Check-Printed.ipynb are not used. One printed page in five is kept out of
step 3: the alarm threshold is the distance that only 5% of *their* cells exceed.

Run, with the environment that has PyTorch:
    PYTHONPATH=src ~/projects/asura-mlkit/.venv/bin/python -m novelty.heatmap
Writes page images to data/novelty/heatmaps/ and numbers to results/novelty/results.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from transformers import AutoModel

from rfvi.patches import ink_mask, load_gray

ROOT = Path(__file__).resolve().parents[2]
PRINTED_CSV = ROOT / "labels" / "printed_pages.csv"
HANDWRITTEN_CSV = ROOT / "data" / "novelty" / "handwritten.csv"
MAP_DIR = ROOT / "data" / "novelty" / "heatmaps"
RESULTS = ROOT / "results" / "novelty" / "results.json"

MODEL = "facebook/dinov2-with-registers-small"
CELL = 14  # pixels per cell: fixed by the model
TILE = 37  # cells per tile side: 518 px, the size DINOv2 was trained at
STRIDE = 18
ZOOM = 1.5  # pages are enlarged first: their text is only 10-15 px high
INK = (0.03, 0.6)  # share of ink for a neighbourhood to count as writing (not paper, not a black border)
PER_PAGE = 300  # cells per printed page used to fit, so that dense pages do not dominate
FALSE_ALARMS = 0.05
SEED = 0


class Encoder:
    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(MODEL).to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def cells(self, page: np.ndarray) -> np.ndarray:
        """Features of every cell of a page whose sides are multiples of CELL: rows x cols x dim."""
        rows, cols = page.shape[0] // CELL, page.shape[1] // CELL
        corners = [(r, c) for r in _starts(rows) for c in _starts(cols)]
        tiles = np.stack([page[r * CELL:(r + TILE) * CELL, c * CELL:(c + TILE) * CELL] for r, c in corners])
        x = torch.from_numpy(tiles).to(self.device).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
        total = torch.zeros(rows, cols, self.model.config.hidden_size, device=self.device)
        seen = torch.zeros(rows, cols, 1, device=self.device)
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            out = torch.cat([self.model((b - self.mean) / self.std).last_hidden_state for b in x.split(16)])
        out = out[:, 1 + self.model.config.num_register_tokens:].float()  # drop [CLS] and registers
        for (r, c), f in zip(corners, out):
            total[r:r + TILE, c:c + TILE] += f.view(TILE, TILE, -1)
            seen[r:r + TILE, c:c + TILE] += 1
        return (total / seen).cpu().numpy()


def _starts(n: int) -> list[int]:
    """Tile positions that cover n cells, the last one flush with the edge."""
    return sorted({*range(0, n - TILE, STRIDE), n - TILE})


def load_page(path: str) -> np.ndarray:
    gray = load_gray(path)
    h, w = (max(TILE, round(s * ZOOM / CELL)) * CELL for s in gray.shape)
    return np.asarray(Image.fromarray(gray).resize((w, h), Image.Resampling.BICUBIC))


def describe(encoder: Encoder, path: str) -> tuple[np.ndarray, np.ndarray]:
    """(features, is_writing) for every cell, both averaged over 3 x 3 neighbourhoods."""
    page = load_page(path)
    ink = ink_mask(page).reshape(page.shape[0] // CELL, CELL, page.shape[1] // CELL, CELL).mean((1, 3))
    has_ink = (ink > 0.01).astype(np.float32)
    share = ndi.uniform_filter(ink, 3, mode="constant")
    weight = ndi.uniform_filter(has_ink, 3, mode="constant")[..., None]
    feats = ndi.uniform_filter(encoder.cells(page) * has_ink[..., None], (3, 3, 1), mode="constant")
    writing = (has_ink > 0) & (share >= INK[0]) & (share <= INK[1])
    return feats / np.maximum(weight, 1e-6), writing


class Printed:
    """Mean and covariance of printed text; distance = Mahalanobis."""

    def __init__(self, vectors: np.ndarray) -> None:
        fit = LedoitWolf().fit(vectors)  # shrinkage keeps the 384 x 384 covariance invertible
        self.mean, self.precision = fit.location_, fit.precision_

    def distance(self, vectors: np.ndarray) -> np.ndarray:
        d = vectors - self.mean
        return np.sqrt(np.maximum(((d @ self.precision) * d).sum(-1), 0))


def overlay(path: str, score: np.ndarray, writing: np.ndarray, threshold: float) -> Image.Image:
    """The page next to its heat map: red = unlike printed, blue = like printed, plain = not judged."""
    page = Image.fromarray(load_page(path))
    page = page.resize((page.width // 2, page.height // 2), Image.Resampling.LANCZOS).convert("RGB")
    red = np.clip((score / threshold - 0.7) / 0.6, 0, 1)  # purple at the threshold
    color = np.stack([red, np.zeros_like(red), 1 - red], -1) * 255
    size = page.size
    heat = Image.fromarray(color.astype(np.uint8)).resize(size, Image.Resampling.NEAREST)
    alpha = Image.fromarray((writing * 110).astype(np.uint8)).resize(size, Image.Resampling.NEAREST)
    out = Image.new("RGB", (2 * size[0] + 10, size[1]), "gray")
    out.paste(page, (0, 0))
    out.paste(Image.composite(heat, page, alpha), (size[0] + 10, 0))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maps", type=int, default=12, help="heat maps saved per group of pages")
    args = parser.parse_args()

    listed = pd.read_csv(PRINTED_CSV, dtype=str, keep_default_na=False)
    checked = int((listed["handwriting"] != "").sum())
    printed = listed[listed["handwriting"] != "yes"].sample(frac=1, random_state=SEED)
    print(f"printed pages: {len(printed)} used, {len(listed) - len(printed)} rejected, "
          f"{len(listed) - checked} not checked yet")
    n_fit = round(0.8 * len(printed))
    groups = {"fit": printed[:n_fit], "printed": printed[n_fit:], "handwritten": pd.read_csv(HANDWRITTEN_CSV)}

    encoder, rng = Encoder(), np.random.default_rng(SEED)
    sample = []
    for path in groups["fit"]["path"]:
        feats, writing = describe(encoder, path)
        v = feats[writing]
        sample.append(v[rng.permutation(len(v))[:PER_PAGE]])
    model = Printed(np.concatenate(sample))
    print(f"fitted on {sum(map(len, sample)):,} cells of {n_fit} pages")

    scores = {}
    for name in ["printed", "handwritten"]:
        scores[name] = []
        for path in groups[name]["path"]:
            feats, writing = describe(encoder, path)
            scores[name].append((model.distance(feats).astype(np.float32), writing))
    threshold = float(np.quantile(np.concatenate([s[w] for s, w in scores["printed"]]), 1 - FALSE_ALARMS))

    # Share of each page's writing that is flagged. Page labels are noisy, so this is only a first check.
    share = {k: np.array([(s[w] > threshold).mean() if w.any() else np.nan for s, w in v])
             for k, v in scores.items()}
    ok = {k: v[~np.isnan(v)] for k, v in share.items()}
    auc = roc_auc_score(np.r_[np.zeros(len(ok["printed"])), np.ones(len(ok["handwritten"]))],
                        np.r_[ok["printed"], ok["handwritten"]])
    by_class = groups["printed"].assign(s=share["printed"]).groupby("rvl_class")["s"].mean()
    results = {"model": MODEL, "pages_fit": n_fit, "pages_checked_by_hand": checked, "threshold": threshold,
               "pages": {k: len(v) for k, v in ok.items()},
               "median_flagged_share": {k: float(np.median(v)) for k, v in ok.items()},
               "mean_flagged_share_by_printed_class": by_class.to_dict(), "page_auc": float(auc)}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))

    MAP_DIR.mkdir(parents=True, exist_ok=True)
    for old in MAP_DIR.glob("*.png"):
        old.unlink()
    for name in scores:
        for i in range(min(args.maps, len(scores[name]))):
            s, w = scores[name][i]
            overlay(groups[name]["path"].iloc[i], s, w, threshold).save(MAP_DIR / f"{name}_{i:02d}.png")
    print(f"heat maps in {MAP_DIR}")


if __name__ == "__main__":
    main()
