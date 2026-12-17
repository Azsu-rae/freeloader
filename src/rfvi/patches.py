"""Cut fixed-size text patches from every text source, with the same normalization for all.

The four text classes are style × script:

    printed_latin       RVL-CDIP text-dense pages + rendered French lines
    printed_arabic      rendered Arabic lines
    handwritten_latin   RVL-CDIP `handwritten` pages (page-level labels: some patches are printed)
    handwritten_arabic  KHATT lines + IFN/ENIT words

Every source is reduced to text *lines* first (RVL-CDIP pages are cut into lines by a horizontal
projection profile; the other sources already are lines or words). Each line is then:
  1. cropped tightly to its ink, so margins do not differ between sources;
  2. rescaled to a text height of HEIGHT px, so the scale does not differ between sources;
  3. cut into HEIGHT × WIDTH windows; windows with too little ink are skipped.
Patches keep their grayscale values; binarization is left to the feature extractor.

Run:  python -m rfvi.patches [--degrade P --name NAME]   (writes data/patches/NAME/{train,val,test}.npz)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects

from rfvi.manifests import OUT_DIR as MANIFEST_DIR, SEED

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "patches"
HEIGHT, WIDTH = 48, 96
MIN_INK = 0.06  # share of dark pixels for a window to count as text
MAX_INK = 0.5  # ... but not more: solid blocks are scan borders or bars, not text
MIN_STROKE = 25  # ... and at least one connected stroke this large (px): dust is not text
CLASSES = ["printed_latin", "printed_arabic", "handwritten_latin", "handwritten_arabic"]

# Where each class's patches come from, and in what proportion.
RECIPE = {
    "printed_latin": {"rvl_cdip": 0.5, "rendered": 0.5},
    "printed_arabic": {"rendered": 1.0},
    "handwritten_latin": {"rvl_cdip": 1.0},
    "handwritten_arabic": {"khatt": 0.5, "ifnenit": 0.5},
}
PER_IMAGE = {"rvl_cdip": 6, "rendered": 2, "khatt": 3, "ifnenit": 1}  # max patches per image


def load_gray(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def ink_mask(gray: np.ndarray) -> np.ndarray:
    if gray.min() == gray.max():
        return np.zeros(gray.shape, bool)
    return gray <= threshold_otsu(gray)  # <=: on a 0/255 image Otsu returns 0


def tight_crop(gray: np.ndarray, ink: np.ndarray, pad: int = 1):
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    if len(rows) == 0:
        return None
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, gray.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, gray.shape[1])
    return gray[r0:r1, c0:c1]


def degrade(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate a low-resolution scan: shrink the text to 10–24 px high, then add sensor noise.

    RVL-CDIP pages are 72 dpi scans with text about 10–15 px high; every other source is sharper.
    Applied with the same probability to every source, this keeps "low resolution" from being a
    clue to RVL-CDIP's classes. Lines already smaller than the target are left at their size.
    """
    target = int(rng.integers(10, 25))
    if crop.shape[0] > target:
        w = max(1, round(crop.shape[1] * target / crop.shape[0]))
        crop = np.asarray(Image.fromarray(crop).resize((w, target), Image.Resampling.BILINEAR))
    noise = rng.normal(0, rng.uniform(0, 12), crop.shape)
    return np.clip(crop + noise, 0, 255).astype(np.uint8)


def normalize_line(gray: np.ndarray, rng: np.random.Generator | None = None,
                   p_degrade: float = 0.0) -> np.ndarray | None:
    crop = tight_crop(gray, ink_mask(gray))
    if crop is None or crop.shape[0] < 6:
        return None
    if rng is not None and rng.random() < p_degrade:
        crop = degrade(crop, rng)
    w = max(1, round(crop.shape[1] * HEIGHT / crop.shape[0]))
    return np.asarray(Image.fromarray(crop).resize((w, HEIGHT), Image.Resampling.LANCZOS))


def clean_page(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Erase ruling lines and specks from a scanned page; return (clean gray page, ink mask).

    Ruled paper is printed as dotted lines at 72 dpi: close the gaps, then keep horizontal runs
    longer than a quarter of the page width. Handwriting almost never has such runs (underlines
    go too, which is fine). Both rules and specks are painted with the paper's gray level, so
    that ruled paper cannot become a clue to the handwritten Latin class.
    """
    ink = ink_mask(gray)
    run = max(40, gray.shape[1] // 4)
    rules = ndi.binary_opening(ndi.binary_closing(ink, np.ones((1, 7))), np.ones((1, run))) & ink
    rules = ndi.binary_dilation(rules, np.ones((3, 1))) & ink  # the rule's antialiased edge
    kept = remove_small_objects(ink & ~rules, max_size=4)
    erased = ink & ~kept
    if erased.any() and (~ink).any():
        gray = gray.copy()
        gray[erased] = int(np.median(gray[~ink]))
    return gray, kept


def page_lines(gray: np.ndarray, min_h: int = 7, max_h: int = 60) -> list[np.ndarray]:
    """Cut a (cleaned) page into text lines with a horizontal projection profile."""
    gray, ink = clean_page(gray)
    profile = ink.mean(1)
    on = profile > 0.01
    lines, start = [], None
    for y, v in enumerate(np.r_[on, False]):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if min_h <= y - start <= max_h:
                band = gray[max(start - 1, 0):y + 1]
                cols = np.flatnonzero(ink[start:y].any(0))
                if len(cols) and cols[-1] - cols[0] > 3 * (y - start):  # wide enough to be text
                    lines.append(band[:, max(cols[0] - 1, 0):cols[-1] + 2])
            start = None
    return lines


def _largest_stroke(ink: np.ndarray) -> int:
    labels, n = ndi.label(ink)
    return int(np.bincount(labels.ravel())[1:].max()) if n else 0


def _is_bar(ink: np.ndarray) -> bool:
    """Ink concentrated in a narrow vertical band: a scan's page edge or a rule, not text."""
    cols = np.sort(ink.sum(0))[::-1]
    return cols[:12].sum() > 0.8 * max(cols.sum(), 1)


def windows(line: np.ndarray, rng: np.random.Generator, k: int,
            reject_bars: bool = False) -> list[np.ndarray]:
    if line.shape[1] < WIDTH:
        return []
    # Ink is judged with the whole line's threshold: a threshold computed inside a blank window
    # would separate dust from paper and let the window through.
    ink = remove_small_objects(ink_mask(line), max_size=8)
    starts = np.arange(0, line.shape[1] - WIDTH + 1, WIDTH // 2)
    out = []
    for x in rng.permutation(starts):
        win = ink[:, x:x + WIDTH]
        if (MIN_INK <= win.mean() <= MAX_INK and _largest_stroke(win) >= MIN_STROKE
                and not (reject_bars and _is_bar(win))):
            out.append(line[:, x:x + WIDTH])
            if len(out) == k:
                break
    return out


def patches_from(args) -> list[np.ndarray]:
    path, source, k, seed, p_degrade, reject_bars = args
    rng = np.random.default_rng(seed)
    try:
        gray = load_gray(path)
    except OSError:
        return []
    raw_lines = page_lines(gray) if source == "rvl_cdip" else [gray]
    out = []
    for raw in rng.permutation(len(raw_lines)) if raw_lines else []:
        line = normalize_line(raw_lines[raw], rng, p_degrade)
        if line is not None:
            out += windows(line, rng, k - len(out), reject_bars)
        if len(out) >= k:
            break
    return out


def text_manifest() -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(MANIFEST_DIR / f"{n}.parquet")
                    for n in ["rvl_cdip", "khatt", "ifnenit", "rendered"]], ignore_index=True)
    df = df[df["style"].notna() & df["note"].fillna("").str.contains("several lines").eq(False)]
    df["cls"] = df["style"] + "_" + df["script"]
    return df


def build_split(df: pd.DataFrame, split: str, per_class: int, rng: np.random.Generator,
                pool: ProcessPoolExecutor, p_degrade: float = 0.0,
                reject_bars: bool = False) -> dict:
    X, y, src, ids = [], [], [], []
    for c, cls in enumerate(CLASSES):
        for source, share in RECIPE[cls].items():
            want = round(per_class * share)
            cand = df[(df["split"] == split) & (df["cls"] == cls) & (df["source"] == source)]
            k = PER_IMAGE[source]
            # draw images in random order until enough patches are collected
            order = cand.sample(frac=1, random_state=int(rng.integers(1 << 31)))
            got, i, batch = 0, 0, max(64, 2 * want // k)
            while got < want and i < len(order):
                chunk = order.iloc[i:i + batch]
                i += batch
                jobs = [(p, source, k, int(rng.integers(1 << 31)), p_degrade, reject_bars)
                        for p in chunk["path"]]
                for pid, ps in zip(chunk["id"], pool.map(patches_from, jobs, chunksize=8)):
                    for p in ps[:want - got]:
                        X.append(p); y.append(c); src.append(source); ids.append(pid)
                        got += 1
            print(f"  {split:>5} {cls:<19} {source:<9} {got:>6,} patches from {min(i, len(order)):,} images")
    return {"X": np.stack(X).astype(np.uint8), "y": np.array(y, np.int8),
            "source": np.array(src), "id": np.array(ids), "classes": np.array(CLASSES)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=int, default=6000, help="patches per class, train")
    parser.add_argument("--eval", type=int, default=1500, help="patches per class, val and test")
    parser.add_argument("--degrade", type=float, default=0.0,
                        help="probability of simulating a low-resolution scan, for every source")
    parser.add_argument("--name", default="default", help="output folder under data/patches/")
    parser.add_argument("--reject-bars", action="store_true",
                        help="drop windows whose ink is one narrow vertical band (scan page edges)")
    args = parser.parse_args()
    out_dir = OUT_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    df = text_manifest()
    rng = np.random.default_rng(SEED)
    with ProcessPoolExecutor() as pool:
        for split, n in [("train", args.train), ("val", args.eval), ("test", args.eval)]:
            data = build_split(df, split, n, rng, pool, args.degrade, args.reject_bars)
            np.savez_compressed(out_dir / f"{split}.npz", **data)
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
