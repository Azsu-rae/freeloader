"""Collect the real images and numbers shown in the slides.

Everything comes from the project's own outputs; nothing is drawn by hand. Writes to data/slides/assets/ (git-ignored:
the pages belong to the datasets, which we do not redistribute).

Run:  .venv/bin/python presentation/prepare.py            (keeps the heat maps already collected)
      .venv/bin/python presentation/prepare.py --refresh  (takes them again from data/novelty/heatmaps/)
      .venv/bin/python presentation/prepare.py --only cleaning,composed

Each step is independent: one whose inputs do not exist yet is reported and skipped.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from palette import COLORS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ASSETS = ROOT / "data" / "slides" / "assets"
MANIFESTS = ROOT / "data" / "manifests"
SEED = 0
PATCHES = "degraded"  # the patch set every model so far was compared on

LAYOUT_PAGE = "1564471060eb"  # start of the name of a DocLayNet page with text, table, figure and formula
HEATMAPS = {  # name in the slides -> heat map; chosen to hold no private address or telephone number
    "handwritten": "handwritten_00",
    "printed": "printed_06",
    "mixed": "printed_02",
    "fail_rules": "handwritten_01",
    "fail_table": "printed_11",
}
CLEANED_PAGE = "imagesc/c/i/w/ciw06d00/50531017-1017"  # printed RVL-CDIP page whose small print the first cleaner erased
COMPOSED_PAGE = ("g2_val", 1)  # ruled paper, the four kinds of writing
DOCLAYNET_PAGES = {"doclaynet_finance": "0ae274a3ee", "doclaynet_tender": "1726001485", "doclaynet_patent": "3e76f461e6"}
SQUARES_LINE = 223  # rendered Arabic test line that still holds missing glyphs
BANK_SOURCES = ["rvl_print", "openiti", "rimes", "khatt", "doclaynet", "freococo", "iam", "ifnenit"]

facts: dict = {}


def save(array: np.ndarray, name: str, scale: int = 1) -> None:
    im = Image.fromarray(np.asarray(array, np.uint8))
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST)
    im.save(ASSETS / f"{name}.png")


def layout() -> None:
    """A DocLayNet page, its true boxes, and steps 1 and 2 of baseline A0 on it."""
    from rfvi.manifests import DOCLAYNET_ZIP
    from rfvi.patches import ink_mask

    boxes = pd.read_parquet(MANIFESTS / "doclaynet_boxes.parquet")
    boxes = boxes[boxes["file"].str.startswith(LAYOUT_PAGE)]
    file = boxes["file"].iloc[0]
    size = pd.read_parquet(MANIFESTS / "doclaynet_sizes.parquet").set_index("page").loc[file.removesuffix(".png")]
    with zipfile.ZipFile(DOCLAYNET_ZIP) as z:
        square = Image.open(io.BytesIO(z.read(f"PNG/{file}"))).convert("RGB")
    side = square.width  # DocLayNet stores every page as a square: give it its proportions back
    page = square.resize((round(1400 * size["w"] / size["h"]), 1400), Image.Resampling.LANCZOS)
    page.save(ASSETS / "layout_page.png")
    facts["layout_boxes"] = [{"region": b.region, "box": [b.x / side, b.y / side, b.w / side, b.h / side]}
                             for b in boxes.itertuples()]
    facts["layout_split"] = boxes["split"].iloc[0]

    ink = ink_mask(np.asarray(page.convert("L")))
    save(~ink * 255, "a0_ink")
    smeared = _close_gaps(ink, 30, axis=1) & _close_gaps(ink, 40, axis=0)  # RLSA
    smeared = _close_gaps(smeared, 12, axis=1)
    save(~smeared * 255, "a0_smeared")
    labels, n = ndi.label(smeared, np.ones((3, 3)))
    found = [(s, (labels[s] > 0).sum()) for s in ndi.find_objects(labels)]
    h, w = ink.shape
    facts["a0_blocks"] = [[s[1].start / w, s[0].start / h, (s[1].stop - s[1].start) / w, (s[0].stop - s[0].start) / h]
                          for s, area in found if area > 400]


def _close_gaps(ink: np.ndarray, gap: int, axis: int) -> np.ndarray:
    """Run-length smearing: paint the white runs of at most `gap` pixels that lie between two inked pixels."""
    a = ink if axis == 1 else ink.T
    pos = np.arange(a.shape[1])
    before = np.maximum.accumulate(np.where(a, pos, -10**6), axis=1)
    after = np.minimum.accumulate(np.where(a, pos, 10**6)[:, ::-1], axis=1)[:, ::-1]
    out = a | (after - before - 1 <= gap)
    return out if axis == 1 else out.T


def patches() -> None:
    """Examples of the four classes, the descriptors of one patch, and typical errors."""
    from skimage.feature import hog, local_binary_pattern

    from rfvi.baseline import binarize

    d = np.load(ROOT / "data" / "patches" / PATCHES / "test.npz")
    X, y, source, classes = d["X"], d["y"], d["source"], [str(c) for c in d["classes"]]
    pred = np.load(ROOT / "results" / "baseline" / PATCHES / "test_predictions.npz")["lbp+hog"]
    rng = np.random.default_rng(SEED)
    readable = np.array([_readable(binarize(p)) for p in X])
    for c, name in enumerate(classes):  # examples the baseline gets right, so that label noise is not shown as truth
        ok = np.flatnonzero((y == c) & (pred == c) & readable)
        srcs = np.unique(source[ok])
        picks = [rng.choice(ok[source[ok] == srcs[i % len(srcs)]]) for i in range(6)]
        for i, k in enumerate(picks):
            save(X[k], f"patch_{name}_{i}", 4)
    wrong = np.flatnonzero((y != pred) & readable)
    facts["errors"] = []
    for i, k in enumerate(rng.permutation(wrong)[:8]):
        save(X[k], f"error_{i}", 4)
        facts["errors"].append({"true": classes[y[k]], "pred": classes[pred[k]], "source": str(source[k])})

    k = np.flatnonzero((y == 3) & (pred == 3) & (source == "khatt") & readable)[5]
    b = binarize(X[k])
    np.save(ASSETS / "tutorial_patch.npy", X[k])
    codes = local_binary_pattern(b * 255, 8, 1, method="uniform")
    _, lines = hog(b.astype(float), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    save(X[k], "b0_patch", 6)
    save(255 - b * 255, "b0_binary", 6)
    save(codes / codes.max() * 255, "b0_lbp", 6)
    save(255 - np.clip(lines / np.percentile(lines, 99.5), 0, 1) * 255, "b0_hog", 6)


def _readable(ink: np.ndarray) -> bool:
    """Good enough for a slide: several strokes spread over the patch, not a bar, a rule or a blot."""
    return 0.08 < ink.mean() < 0.35 and ink.any(0).mean() > 0.75 and 3 <= ndi.label(ink)[1] <= 12


def autoencoder() -> None:
    """Reconstructions, and the 128-d codes reduced to two dimensions by PCA."""
    import torch
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from rfvi.autoencoder import AE, encode, load, to_tensor

    torch.set_num_threads(4)
    d = load("test", PATCHES)
    model = AE()
    state = torch.load(ROOT / "results" / "autoencoder" / PATCHES / "autoencoder.pt", map_location="cpu",
                       weights_only=True)
    model.load_state_dict(state)
    model.eval()
    X = to_tensor(d["X"])
    codes = StandardScaler().fit_transform(encode(model, X, "cpu"))
    pca = PCA(2, random_state=SEED).fit(codes)
    rng = np.random.default_rng(SEED)
    keep = np.concatenate([rng.permutation(np.flatnonzero(d["y"] == c))[:150] for c in range(4)])
    xy = pca.transform(codes[keep])
    facts["ae_pca"] = {"x": xy[:, 0].round(3).tolist(), "y": xy[:, 1].round(3).tolist(),
                       "cls": [str(d["classes"][c]) for c in d["y"][keep]], "source": d["source"][keep].tolist(),
                       "explained": pca.explained_variance_ratio_.tolist()}
    readable = np.array([_readable(p < 128) for p in d["X"]])
    for c in range(4):
        k = rng.choice(np.flatnonzero((d["y"] == c) & readable))
        with torch.no_grad():
            out = torch.sigmoid(model(X[k:k + 1])[0])[0, 0].numpy()
        save(d["X"][k], f"ae_in_{c}", 4)
        save((1 - out) * 255, f"ae_out_{c}", 4)


def heatmaps(refresh: bool) -> None:
    """Split each heat map in two: the page, and the page under its map.

    heatmap.py deletes and redraws its folder at each run, so what is shown here is a copy.
    """
    for name, file in HEATMAPS.items():
        if (ASSETS / f"b1_{name}_map.png").exists() and not refresh:
            continue
        with Image.open(ROOT / "data" / "novelty" / "heatmaps" / f"{file}.png") as im:
            w = (im.width - 10) // 2
            im.crop((0, 0, w, im.height)).save(ASSETS / f"b1_{name}_page.png")
            im.crop((w + 10, 0, im.width, im.height)).save(ASSETS / f"b1_{name}_map.png")


def _one_line(ink: np.ndarray) -> bool:
    """False when an almost empty row crosses the middle of the image: two lines of text were cut as one."""
    rows = ink.sum(1, dtype=float)
    return rows[len(rows) // 4: 3 * len(rows) // 4].min() > 0.1 * rows.max()


def lines() -> None:
    """One line per source, as ink only, from the line bank of problem B."""
    from writing.bank import load

    missing = []
    for source in BANK_SOURCES:
        try:
            meta, ink = load(source)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as e:  # not built yet, or being written
            missing.append(f"{source} ({type(e).__name__})")
            continue
        ratio = meta["w"] / meta["h"]
        want = 4 if source == "ifnenit" else 15  # IFN/ENIT holds words, the others lines
        usable = (meta["split"] == "test") & (meta["h"].between(16, 34) if source == "rvl_print" else meta["h"] >= 20)
        order = (ratio - want).abs().where(usable, np.inf).to_numpy().argsort()
        k = next(k for k in order[:200] if _one_line(ink[k]))
        save(255 - ink[k], f"line_{source}", 3)
    if missing:
        raise FileNotFoundError("no line for " + ", ".join(missing))


def cleaning() -> None:
    """The same part of a page after the first cleaner (rfvi.patches) and after the new one (writing.pages)."""
    from rfvi.manifests import RVL_DIR
    from rfvi.patches import clean_page as first, ink_mask, load_gray
    from writing.pages import clean_page as new

    gray = load_gray(str(RVL_DIR / "images" / f"{CLEANED_PAGE}.tif"))
    ink = ink_mask(gray)
    after = {"first": first(gray)[1], "new": new(gray) > 0.4}
    facts["cleaning"] = {k: float(1 - (v & ink).sum() / ink.sum()) for k, v in after.items()}  # share of ink erased
    h, w = gray.shape
    part = slice(int(0.28 * h), int(0.62 * h)), slice(int(0.06 * w), int(0.97 * w))
    for name, mask in (("before", ink), *after.items()):
        save(~mask[part] * 255, f"clean_{name}", 2)


def composed() -> None:
    """A composed page, and the same page with the exact label of its ink."""
    import cv2

    name, i = COMPOSED_PAGE
    folder = ROOT / "data" / "writing" / "pages" / name
    page = cv2.imread(str(folder / f"{i:04d}.png"), 0)
    number = cv2.imread(str(folder / f"{i:04d}_lines.png"), cv2.IMREAD_UNCHANGED)
    lines = pd.read_parquet(folder / "lines.parquet")
    lines = lines[lines["page"] == i].set_index("line")["cls"]
    save(page, "composed_page")
    color = np.full((*page.shape, 3), 255, np.uint8)
    for k, cls in lines.items():
        color[number == k] = [int(COLORS[cls][j:j + 2], 16) for j in (1, 3, 5)]
    save(color, "composed_labels")


def _shrink(im: Image.Image, height: int) -> np.ndarray:
    im = im.convert("RGB")
    return np.asarray(im.resize((round(im.width * height / im.height), height), Image.Resampling.LANCZOS))


def samples() -> None:
    """Every dataset as it was received: whole pages, or a few lines."""
    import pyarrow.parquet as pq

    from rfvi.manifests import DATASETS, DOCLAYNET_ZIP

    sizes = pd.read_parquet(MANIFESTS / "doclaynet_sizes.parquet").set_index("page")
    with zipfile.ZipFile(DOCLAYNET_ZIP) as z:
        for name, start in DOCLAYNET_PAGES.items():
            page = next(p for p in sizes.index if p.startswith(start))
            im = Image.open(io.BytesIO(z.read(f"PNG/{page}.png")))
            s = sizes.loc[page]
            save(_shrink(im.resize((round(1025 * s["w"] / s["h"]), 1025)), 1000), name)
    for name, face in [("openiti_algerian", "arabic_algerian_pseudo_maghribi"), ("openiti_bulaq", "arabic_bulaq_ii_typeface")]:
        pages = sorted((DATASETS / "openiti-arabic-print" / "typefaces" / face).glob("*.png"))
        save(_shrink(Image.open(pages[len(pages) // 2]), 1000), name)
    book = next((DATASETS / "freococo-arabic-books" / "sharh_al_sunnah").glob("*.parquet"))
    save(_shrink(Image.open(io.BytesIO(pq.read_table(book, columns=["image"])["image"][40].as_py()["bytes"])), 1000), "freococo_page")

    for name, folder, rows in [("rimes", "teklia-rimes-2011-line", (403, 503, 603)), ("iam", "teklia-iam-line", (3, 203, 303))]:
        images = pq.read_table(DATASETS / folder / "data" / "test.parquet", columns=["image"])["image"]
        for i, k in enumerate(rows):
            save(_shrink(Image.open(io.BytesIO(images[k].as_py()["bytes"])), 128), f"raw_{name}_{i}")
    for name, rows in [("khatt", (5, 525, 785)), ("ifnenit", (5, 265, 525, 785, 1305, 1565))]:
        d = pd.read_parquet(MANIFESTS / f"{name}.parquet")
        paths = d.loc[d["split"] == "test", "path"]
        for i, k in enumerate(rows):
            save(_shrink(Image.open(paths.iloc[k]), 128), f"raw_{name}_{i}")
    d = pd.read_parquet(MANIFESTS / "rendered.parquet")
    for script, rows in [("arabic", (3, 663)), ("latin", (3, 883))]:
        paths = d.loc[(d["split"] == "test") & (d["script"] == script), "path"]
        for i, k in enumerate(rows):
            save(_shrink(Image.open(paths.iloc[k]), 128), f"raw_rendered_{script}_{i}")


def tutorial() -> None:
    """Numbers behind the LBP and HOG slides: one real patch, the same library and settings as rfvi.baseline."""
    from skimage.feature import hog, local_binary_pattern

    from rfvi.baseline import GRID, binarize
    from rfvi.patches import MAX_INK, MIN_INK, WIDTH, _largest_stroke, ink_mask, load_gray, normalize_line

    gray = np.load(ASSETS / "tutorial_patch.npy")
    ink = 255 - gray.astype(int)  # high = ink, so that "at least as much ink as the center" reads naturally

    # LBP: a pixel whose 8 neighbors give a uniform code, and for which the simple 3 x 3 rule agrees with the library
    codes = local_binary_pattern(ink.astype(np.uint8), 8, 1, method="uniform")
    ring = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    best = None
    for y in range(6, 42):
        for x in range(6, 90):
            near = [int(ink[y + a, x + b]) for a, b in ring]
            bits = [int(v >= ink[y, x]) for v in near]
            turns = sum(bits[i] != bits[i - 1] for i in range(8))
            gap = min(abs(v - ink[y, x]) for v in near)  # clear differences are easier to read
            if turns == 2 and sum(bits) == 4 == codes[y, x] and 60 < ink[y, x] < 200 and (best is None or gap > best[0]):
                best = gap, y, x, bits
    _, y, x, bits = best
    facts["lbp"] = {"y": y, "x": x, "values": ink[y - 1:y + 2, x - 1:x + 2].tolist(), "bits": bits, "code": int(sum(bits))}
    b = binarize(gray)
    codes = local_binary_pattern((b * 255).astype(np.uint8), 8, 1, method="uniform").astype(int)
    facts["lbp"]["cells"] = [(np.bincount(codes[np.ix_(r, c)].ravel(), minlength=10) / (len(r) * len(c))).tolist()
                             for r in np.array_split(np.arange(48), GRID[0]) for c in np.array_split(np.arange(96), GRID[1])]

    # HOG: the cell with the clearest direction
    f = b.astype(float)
    gy, gx = np.zeros_like(f), np.zeros_like(f)
    gy[1:-1], gx[:, 1:-1] = f[2:] - f[:-2], f[:, 2:] - f[:, :-2]
    cells = hog(f, 9, (8, 8), (1, 1), block_norm="L1", feature_vector=False)[:, :, 0, 0]
    inked = f.reshape(6, 8, 12, 8).mean((1, 3))
    ok = (inked > 0.25) & (inked < 0.65)
    r, c = np.unravel_index(np.where(ok, cells.max(-1) - cells.min(-1), 0).argmax(), ok.shape)
    part = slice(r * 8, r * 8 + 8), slice(c * 8, c * 8 + 8)
    facts["hog"] = {"row": int(r), "col": int(c), "ink": b[part].tolist(), "gx": gx[part].tolist(), "gy": gy[part].tolist(),
                    "hist": cells[r, c].tolist()}
    d = np.load(ROOT / "data" / "patches" / PATCHES / "test.npz")
    X, y, rng = d["X"], d["y"], np.random.default_rng(SEED)
    facts["hog"]["classes"] = {
        str(name): np.mean([hog(binarize(p).astype(float), 9, (8, 8), (1, 1), block_norm="L1", feature_vector=False).mean((0, 1, 2, 3))
                            for p in X[rng.permutation(np.flatnonzero(y == i))[:500]]], axis=0).tolist()
        for i, name in enumerate(d["classes"])}

    # a line, and the windows cut from it
    k = pd.read_parquet(MANIFESTS / "khatt.parquet").query("split == 'test'")["path"].iloc[525]
    line = normalize_line(load_gray(k))[:, :96 * 8]
    save(line, "cut_line", 2)
    mask = ink_mask(line)
    starts = range(0, line.shape[1] - WIDTH + 1, WIDTH // 2)
    keep = [bool(MIN_INK <= mask[:, s:s + WIDTH].mean() <= MAX_INK and _largest_stroke(mask[:, s:s + WIDTH]) >= 25) for s in starts]
    facts["windows"] = {"width": line.shape[1], "start": list(starts), "keep": keep}


def bugs() -> None:
    """The faults that were found by looking at images, made again on purpose."""
    from skimage.filters import threshold_otsu

    from rfvi.manifests import RVL_DIR
    from rfvi.patches import _is_bar, clean_page, ink_mask, load_gray

    d = pd.read_parquet(MANIFESTS / "ifnenit.parquet")
    word = load_gray(d.loc[d["split"] == "test", "path"].iloc[5])
    level = threshold_otsu(word)
    facts["bugs"] = {"otsu": int(level)}
    save(np.where(word < level, 0, 255), "bug_otsu_before")
    save(np.where(word <= level, 0, 255), "bug_otsu_after")

    d = np.load(ROOT / "data" / "patches" / "default" / "test.npz")
    latin = np.flatnonzero((d["y"] == 2))
    bars = [k for k in latin if _is_bar(ink_mask(d["X"][k]))]
    facts["bugs"]["bars"] = len(bars) / len(latin)
    for i, k in enumerate(bars[:2]):
        save(d["X"][k], f"bug_bar_{i}", 4)

    d = pd.read_parquet(MANIFESTS / "rvl_cdip.parquet")
    pages = d[(d["rvl_class"] == "handwritten") & (d["split"] == "test")]["path"].iloc[:150]
    best = (0, None)
    for p in pages:  # the page with the most ruled lines
        gray = load_gray(p)
        wide = (ink_mask(gray) & ~clean_page(gray)[1]).mean(1) > 0.4
        if 8 <= ndi.label(wide)[1] <= 40 and ndi.label(wide)[1] > best[0]:
            best = ndi.label(wide)[1], p
    gray = load_gray(best[1])
    h, w = gray.shape
    part = slice(int(0.3 * h), int(0.5 * h)), slice(int(0.1 * w), int(0.8 * w))
    save(gray[part], "bug_rules_before", 2)
    save(clean_page(gray)[0][part], "bug_rules_after", 2)
    facts["bugs"]["rules_page"] = str(Path(best[1]).relative_to(RVL_DIR))

    d = pd.read_parquet(MANIFESTS / "rendered.parquet")
    d = d[(d["split"] == "test") & (d["script"] == "arabic")]
    save(load_gray(d["path"].iloc[SQUARES_LINE]), "bug_squares")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="take the heat maps again")
    parser.add_argument("--only", default="", help="comma-separated steps")
    args = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / "facts.json"
    if path.exists():
        facts.update(json.loads(path.read_text()))
    skipped = 0
    for step in [layout, patches, autoencoder, lambda: heatmaps(args.refresh), lines, cleaning, composed, samples, tutorial, bugs]:
        name = step.__name__.replace("<lambda>", "heatmaps")
        if args.only and name not in args.only.split(","):
            continue
        try:
            step()
            print(f"ok       {name}")
        except (OSError, ImportError, KeyError, IndexError, RuntimeError, StopIteration) as e:
            skipped += 1
            print(f"SKIPPED  {name}: {type(e).__name__}: {e}")
    path.write_text(json.dumps(facts))
    print(f"{len(list(ASSETS.glob('*.png')))} images in {ASSETS}" + (f", {skipped} step(s) incomplete" if skipped else ""))


if __name__ == "__main__":
    main()
