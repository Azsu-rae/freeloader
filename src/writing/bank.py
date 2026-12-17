"""Line bank: text lines of every source, reduced to their ink in exactly the same way.

A line is stored as an ink map (0 = paper, 255 = full ink), at most 64 px high: paper color, scanner contrast and
resolution above 64 px are gone. Splits are by document, writer or book (IAM and RIMES: the published splits).

Run:  python -m writing.bank     (after rfvi.manifests, rfvi.render and writing.sizes; writes data/writing/bank/)
"""
from __future__ import annotations

import io
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from rfvi.manifests import DATASETS, DOCLAYNET_ZIP, OUT_DIR as MANIFESTS
from rfvi.patches import load_gray
from runtime import workers
from writing import BANK, CLASS_OF, ROOT, SEED
from writing.pages import clean_page, ink_of, text_lines

WANT = {"train": 2500, "val": 400, "test": 800}  # lines per source
MAX_H = 64
OPENITI = DATASETS / "openiti-arabic-print" / "typefaces"
FREOCOCO = DATASETS / "freococo-arabic-books"


def ink_map(ink: np.ndarray) -> np.ndarray | None:
    """Ink of a line -> stored ink map, tightly cropped. None when it does not look like a line of text."""
    mask = ink > 0.4
    if not 0.01 < mask.mean() < 0.5:
        return None
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    a = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    if a.shape[0] < 6 or a.shape[1] < 1.2 * a.shape[0]:
        return None
    a = (a * 255).astype(np.uint8)
    if a.shape[0] > MAX_H:
        w = max(1, round(a.shape[1] * MAX_H / a.shape[0]))
        a = cv2.resize(a, (w, MAX_H), interpolation=cv2.INTER_AREA)
    return a


# ---- one reader per kind of source: job -> list of ink maps

def _page(gray: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    lines = text_lines(clean_page(gray))
    rng = np.random.default_rng(seed)
    return [lines[i] for i in rng.permutation(len(lines))[:k]]


def read(job) -> list[np.ndarray]:
    kind, where, k, seed = job
    try:
        if kind == "line":
            lines = [ink_of(load_gray(where))]
        elif kind == "page":
            lines = _page(load_gray(where), k, seed)
        elif kind == "bytes_line":
            lines = [ink_of(np.asarray(Image.open(io.BytesIO(where)).convert("L")))]
        elif kind == "bytes_page":
            lines = _page(np.asarray(Image.open(io.BytesIO(where)).convert("L")), k, seed)
        elif kind == "alto":
            lines = _alto(Path(where), k, seed)
        elif kind == "doclaynet":
            lines = _doclaynet(*where, k, seed)
    except (OSError, ET.ParseError):
        return []
    return [a for a in map(ink_map, lines) if a is not None]


def _alto(xml: Path, k: int, seed: int) -> list[np.ndarray]:
    """OpenITI: lines are given as polygons; what is outside the polygon is painted with the paper level."""
    gray = load_gray(str(xml.with_suffix(".png")))
    found = []
    for line in ET.parse(xml).getroot().findall(".//{*}TextLine"):
        poly = line.find(".//{*}Polygon")
        if poly is None or float(line.get("WIDTH")) < 6 * float(line.get("HEIGHT")):
            continue
        xy = np.array(poly.get("POINTS").replace(",", " ").split(), float).reshape(-1, 2)
        (x0, y0), (x1, y1) = np.maximum(xy.min(0), 0).astype(int), xy.max(0).astype(int) + 1
        crop = gray[y0:y1, x0:x1].copy()
        if min(crop.shape) < 6:
            continue
        m = Image.new("1", crop.shape[::-1])
        ImageDraw.Draw(m).polygon([(a - x0, b - y0) for a, b in xy], fill=1)
        crop[~np.asarray(m)] = np.percentile(crop, 80)
        found.append(ink_of(crop))
    rng = np.random.default_rng(seed)
    return [found[i] for i in rng.permutation(len(found))[:k]]


_zip = None


def _doclaynet(file: str, boxes: list, ratio: float, k: int, seed: int) -> list[np.ndarray]:
    """ratio = true width / height of the page: DocLayNet stores every page as a square."""
    global _zip
    _zip = _zip or zipfile.ZipFile(DOCLAYNET_ZIP)
    page = Image.open(io.BytesIO(_zip.read(f"PNG/{file}"))).convert("L")
    page = np.asarray(page.resize((round(page.height * ratio), page.height), Image.Resampling.LANCZOS))
    lines = []
    for x, y, w, h in boxes:
        crop = page[int(y):int(y + h) + 1, int(x * ratio):int((x + w) * ratio) + 1]
        if crop.size and np.median(crop) > 128:  # dark text on light paper only
            crop = np.pad(crop, 6, constant_values=int(np.percentile(crop, 80)))
            lines += text_lines(ink_of(crop))
    rng = np.random.default_rng(seed)
    return [lines[i] for i in rng.permutation(len(lines))[:k]]


# ---- candidates: source -> table (split, group, job)

def _by_book(books: list[str]) -> dict[str, str]:
    """About 60 / 15 / 25 % of the books."""
    books = list(np.random.default_rng(SEED).permutation(sorted(books)))
    n_val, n_test = max(1, round(0.15 * len(books))), max(2, round(0.25 * len(books)))
    return {b: "val" if i < n_val else "test" if i < n_val + n_test else "train" for i, b in enumerate(books)}


def candidates(source: str) -> pd.DataFrame:
    if source in ("rvl_print", "rvl_hand"):
        d = pd.read_parquet(MANIFESTS / "rvl_cdip.parquet")
        keep = ["handwritten"] if source == "rvl_hand" else ["email", "resume", "scientific_publication"]
        d = d[d["rvl_class"].isin(keep)].drop_duplicates("group")
        if source == "rvl_print":  # pages rejected by hand in notebooks/Check-Printed.ipynb
            checked = pd.read_csv(ROOT / "labels" / "printed_pages.csv", dtype=str, keep_default_na=False)
            d = d[~d["id"].isin(checked.loc[checked["handwriting"] == "yes", "id"])]
        d = d.groupby("split").sample(1500, random_state=SEED)
        return pd.DataFrame({"split": d["split"], "group": d["group"], "kind": "page", "where": d["path"], "k": 3})
    if source in ("khatt", "ifnenit"):
        d = pd.read_parquet(MANIFESTS / f"{source}.parquet")
        d = d[~d["note"].fillna("").str.contains("several lines")]
        return pd.DataFrame({"split": d["split"], "group": d["group"], "kind": "line", "where": d["path"], "k": 1})
    if source in ("rendered_fr", "rendered_ar"):
        d = pd.read_parquet(MANIFESTS / "rendered.parquet")
        d = d[d["script"] == ("latin" if source == "rendered_fr" else "arabic")]
        return pd.DataFrame({"split": d["split"], "group": d["group"], "kind": "line", "where": d["path"], "k": 1})
    if source in ("rimes", "iam"):
        folder = DATASETS / ("teklia-rimes-2011-line" if source == "rimes" else "teklia-iam-line") / "data"
        rows = []
        for file, split in [("train", "train"), ("validation", "val"), ("test", "test")]:
            images = pq.read_table(folder / f"{file}.parquet", columns=["image"])["image"].to_pylist()
            # No writer is given. Neighboring lines come from the same letter or form: they form a group.
            rows += [(split, f"{split}{i // 6}", "bytes_line", im["bytes"], 1) for i, im in enumerate(images)]
        return pd.DataFrame(rows, columns=["split", "group", "kind", "where", "k"])
    if source == "openiti":
        rows = []
        for xml in sorted(OPENITI.glob("*/*.xml")):
            book = re.sub(r"(Wasiti_Qawaid).*", r"\1", re.sub(r"[_-]?(page|Page|image)?[_-]?\d+$", "", xml.stem))
            rows.append((f"{xml.parent.name}/{book}", str(xml)))
        d = pd.DataFrame(rows, columns=["group", "where"])
        split = _by_book(d["group"].unique())
        return d.assign(split=d["group"].map(split), kind="alto", k=8)
    if source == "freococo":
        rows = []
        for f in sorted(FREOCOCO.glob("*/*.parquet")):
            images = pq.read_table(f, columns=["image"])["image"].to_pylist()
            rows += [(f.parent.name, im["bytes"]) for im in images]
        d = pd.DataFrame(rows, columns=["group", "where"])
        split = _by_book(d["group"].unique())
        return d.assign(split=d["group"].map(split), kind="bytes_page", k=4)
    if source == "doclaynet":
        boxes = pd.read_parquet(MANIFESTS / "doclaynet_boxes.parquet")
        boxes = boxes[(boxes["doclaynet_class"] == "Text") & (boxes["h"] > 24) & (boxes["w"] > 150)]
        pages = pd.read_parquet(MANIFESTS / "doclaynet_pages.parquet").set_index("file")
        size = pd.read_parquet(MANIFESTS / "doclaynet_sizes.parquet").set_index("page")  # writing.sizes
        ratio = (size["w"] / size["h"]).to_dict()
        # patents are partly in Korean or Japanese
        boxes = boxes[boxes["file"].isin(pages.index[pages["category"] != "patents"])]
        d = boxes[["file", "split"]].drop_duplicates().groupby("split").sample(1300, random_state=SEED)
        of = dict(tuple(boxes[boxes["file"].isin(d["file"])].groupby("file")))
        where = [(f, of[f][["x", "y", "w", "h"]].values.tolist()[:6], ratio[f[:-4]]) for f in d["file"]]
        return pd.DataFrame({"split": d["split"].values, "group": pages.loc[d["file"], "doc"].values, "kind": "doclaynet",
                             "where": where, "k": 3})
    raise ValueError(source)


def build(source: str, pool: ProcessPoolExecutor) -> None:
    table = candidates(source)
    maps, rows = [], []
    for split, want in WANT.items():
        d = table[table["split"] == split].sample(frac=1, random_state=SEED)
        got = 0
        for start in range(0, len(d), 400):
            chunk = d.iloc[start:start + 400]
            jobs = [(r.kind, r.where, r.k, SEED + start + i) for i, r in enumerate(chunk.itertuples())]
            for r, lines in zip(chunk.itertuples(), pool.map(read, jobs, chunksize=10)):
                for a in lines:
                    if got < want:
                        maps.append(a)
                        rows.append((source, CLASS_OF[source], split, str(r.group),
                                     r.where if r.kind == "page" else "", *a.shape))
                        got += 1
            if got >= want:
                break
    meta = pd.DataFrame(rows, columns=["source", "cls", "split", "group", "page", "h", "w"])
    ends = np.cumsum([a.size for a in maps])
    np.savez_compressed(BANK / f"{source}.npz", ink=np.concatenate([a.ravel() for a in maps]), ends=ends)
    meta.to_parquet(BANK / f"{source}.parquet", index=False)
    assert (meta.groupby("group")["split"].nunique() == 1).all(), source
    print(f"{source:<12} {meta['split'].value_counts().reindex(list(WANT)).to_dict()}  groups "
          f"{meta.groupby('split')['group'].nunique().reindex(list(WANT)).to_dict()}  median size "
          f"{meta['h'].median():.0f}x{meta['w'].median():.0f}", flush=True)


def load(source: str) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """The ink stays on disk (memory-mapped), so that all processes share one copy of it."""
    meta = pd.read_parquet(BANK / f"{source}.parquet")
    packed, flat = BANK / f"{source}.npz", BANK / f"{source}_ink.npy"
    with np.load(packed) as d:
        ends = d["ends"]
        if not flat.exists() or flat.stat().st_mtime < packed.stat().st_mtime:
            tmp = BANK / f"{source}_ink.{os.getpid()}.tmp.npy"
            np.save(tmp, d["ink"])
            os.replace(tmp, flat)
    ink = np.asarray(np.load(flat, mmap_mode="r"))
    starts = np.r_[0, ends[:-1]]
    return meta, [ink[s:e].reshape(h, w) for s, e, h, w in zip(starts, ends, meta["h"], meta["w"])]


def main() -> None:
    BANK.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers(1.2)) as pool:
        for source in sys.argv[1:] or CLASS_OF:
            build(source, pool)


if __name__ == "__main__":
    main()
