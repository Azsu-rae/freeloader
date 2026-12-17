"""Build one manifest per dataset: the single place where splits, labels and cleaning are decided.

Every later step (patch cutting, baselines, page compositing) reads these manifests instead of the
raw datasets, so the train/validation/test split is defined once and never drifts.

Text sources (RVL-CDIP, KHATT, IFN/ENIT) share one schema, one row per image:

    source         dataset name
    id             unique within the source
    split          train / val / test
    path           image file on disk
    group          document, form or writer: the unit that never crosses splits
    style          printed / handwritten / None (page used only without labels, e.g. pretraining)
    script         latin / arabic
    label_quality  "exact" (label holds for every pixel of text) or "page" (page-level label,
                   parts of the page may differ: RVL-CDIP)
    text           transcription when the source has one, else None
    note           why a row is flagged, else None

DocLayNet gets two tables: pages (one row per page) and boxes (one row per layout box).

Run:  python -m rfvi.manifests            (writes data/manifests/*.parquet)
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DATASETS = Path("~/datasets").expanduser()
RVL_DIR = DATASETS / "RVL-CDIP-full"
KHATT_DIR = DATASETS / "khatt"
IFN_DIR = DATASETS / "ifnenit" / "full-sets-a-e"
DOCLAYNET_ZIP = DATASETS / "DocLayNet" / "DocLayNet_core.zip"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "manifests"

SEED = 0
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}  # when deduplicating, keep the earliest split

TEXT_COLUMNS = ["source", "id", "split", "path", "group", "style", "script",
                "label_quality", "text", "note"]


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- RVL-CDIP

RVL_CLASSES = [
    "letter", "form", "email", "handwritten", "advertisement",
    "scientific_report", "scientific_publication", "specification",
    "file_folder", "news_article", "budget", "invoice",
    "presentation", "questionnaire", "resume", "memo",
]
# Classes whose pages are mostly running printed text: the source of printed Latin patches.
RVL_PRINTED = {"letter", "memo", "email", "scientific_report", "scientific_publication",
               "news_article", "resume"}


def rvl_cdip() -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        with open(RVL_DIR / "labels" / f"{split}.txt") as f:
            for line in f:
                rel, label = line.split()
                rows.append((split, rel, RVL_CLASSES[int(label)]))
    df = pd.DataFrame(rows, columns=["split", "rel", "rvl_class"])

    # The same Bates number under two document folders: hash those files, keep one copy of each
    # byte-identical group (earliest split), and drop groups whose copies disagree on the label.
    df["bates"] = df["rel"].str.rsplit("/", n=1).str[1]
    shared = df[df.duplicated("bates", keep=False)].copy()
    shared["md5"] = [_md5(RVL_DIR / "images" / r) for r in shared["rel"]]
    drop = set()
    for _, g in shared.groupby("md5"):
        if len(g) < 2:
            continue
        if g["rvl_class"].nunique() > 1:
            drop |= set(g.index)
        else:
            keep = g["split"].map(SPLIT_ORDER).idxmin()
            drop |= set(g.index) - {keep}
    df = df.drop(index=sorted(drop))

    style = np.where(df["rvl_class"].isin(RVL_PRINTED), "printed",
                     np.where(df["rvl_class"] == "handwritten", "handwritten", None))
    out = pd.DataFrame({
        "source": "rvl_cdip",
        "id": df["rel"].str.removesuffix(".tif"),
        "split": df["split"],
        "path": [str(RVL_DIR / "images" / r) for r in df["rel"]],
        "group": df["rel"].str.rsplit("/", n=2).str[1],  # document folder
        "style": style,
        "script": "latin",
        "label_quality": "page",
        "text": None,
        "note": np.where(style == None, "unlabeled: pretraining only", None),  # noqa: E711
        "rvl_class": df["rvl_class"],
    })
    out.attrs["dropped"] = len(drop)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- KHATT

KHATT_NAME = re.compile(r"(AHTD3A\d{4})_Para(\d)_(\d+)?")
KHATT_VAL_SHARE = 0.15


def khatt() -> pd.DataFrame:
    rows = []
    for given, folder in [("train", "train_deskewed"), ("validation", "validation_deskewed")]:
        labels = {}
        with open(KHATT_DIR / f"{given}.csv", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)  # header row: column numbers
            for row in reader:
                labels[Path(row[0]).stem] = " ".join(t for t in row[1:] if t and t != ";")
        for img in sorted((KHATT_DIR / folder).glob("*.jpg")):
            m = KHATT_NAME.match(img.stem)
            with Image.open(img) as im:
                w, h = im.size
            note = []
            if not re.fullmatch(r"AHTD3A\d{4}_Para\d_\d+", img.stem):
                note.append("odd file name")
            if img.stem not in labels:
                note.append("no transcription")
            rows.append({"given": given, "id": img.stem, "path": str(img), "group": m.group(1),
                         "para": int(m.group(2)), "text": labels.get(img.stem), "w": w, "h": h,
                         "note": "; ".join(note) or None})
    df = pd.DataFrame(rows)

    # Our copy has no test split: the given validation set becomes the test set, and the given
    # training set is split by form (one form = one writer) into train and validation.
    tall = df["h"] > 3 * df["h"].median()
    df.loc[tall, "note"] = df.loc[tall, "note"].fillna("").str.cat(
        ["several lines in one image"] * tall.sum(), sep="; ").str.strip("; ")
    train_forms = np.array(sorted(df.loc[df["given"] == "train", "group"].unique()))
    rng = np.random.default_rng(SEED)
    val_forms = set(rng.choice(train_forms, round(KHATT_VAL_SHARE * len(train_forms)), replace=False))
    df["split"] = np.where(df["given"] == "validation", "test",
                           np.where(df["group"].isin(val_forms), "val", "train"))

    out = df.assign(source="khatt", style="handwritten", script="arabic", label_quality="exact")
    return out[TEXT_COLUMNS + ["para", "w", "h"]]


# --------------------------------------------------------------------------- IFN/ENIT

IFN_SPLIT = {"a": "train", "b": "train", "c": "train", "d": "val", "e": "test"}


def ifnenit() -> pd.DataFrame:
    rows = []
    for s in "abcde":
        for tru in sorted((IFN_DIR / f"set_{s}" / "tru").glob("*.tru")):
            fields = {}
            for line in tru.read_text(encoding="cp1256").splitlines():
                key, _, value = line.partition(":")
                fields[key.strip()] = value.strip()
            lbl = dict(item.split(":", 1) for item in fields["LBL"].split(";") if ":" in item)
            bmp = IFN_DIR / f"set_{s}" / "bmp" / f"{tru.stem}.bmp"
            rows.append({
                "id": tru.stem, "set": s, "path": str(bmp),
                # writer for sets a–d, scanned form page for set e (which has no writer ids)
                "group": tru.stem[1:4] if s != "e" else tru.stem.split("_")[0],
                "text": lbl["AW1"], "zip": int(lbl["ZIP"]),
            })
    df = pd.DataFrame(rows)

    # Form page pf001 (set e) is a pixel copy of pe001 with wrong labels: drop the pf001 copies.
    df["md5"] = [_md5(Path(p)) for p in df["path"]]
    conflict = df.groupby("md5")["zip"].transform("nunique") > 1
    mislabeled = conflict & df["id"].str.startswith("pf001_")
    df = df[~mislabeled]

    out = df.assign(source="ifnenit", split=df["set"].map(IFN_SPLIT), style="handwritten",
                    script="arabic", label_quality="exact", note=None)
    out.attrs["dropped"] = int(mislabeled.sum())
    return out[TEXT_COLUMNS + ["set", "zip"]].reset_index(drop=True)


# --------------------------------------------------------------------------- DocLayNet

DOCLAYNET_TO_OURS = {
    "Text": "text", "List-item": "text", "Caption": "text", "Footnote": "text",
    "Page-header": "text", "Page-footer": "text", "Title": "text", "Section-header": "text",
    "Table": "table", "Picture": "figure", "Formula": "formula",
}
PAGE_SIZE = 1025


def doclaynet() -> tuple[pd.DataFrame, pd.DataFrame]:
    archive = zipfile.ZipFile(DOCLAYNET_ZIP)
    crc = {Path(i.filename).name: (i.CRC, i.file_size) for i in archive.infolist()
           if i.filename.startswith("PNG/") and i.filename.endswith(".png")}

    pages, boxes = [], []
    for split in ["train", "val", "test"]:
        coco = json.load(archive.open(f"COCO/{split}.json"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        file_of = {}
        for im in coco["images"]:
            file_of[im["id"]] = im["file_name"]
            pages.append({"file": im["file_name"], "split": split,
                          "category": im["doc_category"], "collection": im["collection"],
                          "doc": im["doc_name"], "page_no": im["page_no"]})
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            x0, y0 = max(x, 0.0), max(y, 0.0)  # clip the few boxes that leave the page
            x1, y1 = min(x + w, PAGE_SIZE), min(y + h, PAGE_SIZE)
            cls = names[a["category_id"]]
            boxes.append({"file": file_of[a["image_id"]], "split": split, "doclaynet_class": cls,
                          "region": DOCLAYNET_TO_OURS[cls], "heading": cls in ("Title", "Section-header"),
                          "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0})
    pages = pd.DataFrame(pages)
    boxes = pd.DataFrame(boxes)

    # Byte-identical pages (same CRC-32 and size in the zip): keep one copy, in the earliest split.
    groups = defaultdict(list)
    for i, f in enumerate(pages["file"]):
        groups[crc[f]].append(i)
    drop = set()
    for idx in groups.values():
        if len(idx) > 1:
            keep = min(idx, key=lambda i: SPLIT_ORDER[pages.at[i, "split"]])
            drop |= set(idx) - {keep}
    dropped_files = set(pages.loc[sorted(drop), "file"])
    pages = pages.drop(index=sorted(drop)).reset_index(drop=True)
    boxes = boxes[~boxes["file"].isin(dropped_files) & (boxes["w"] > 0) & (boxes["h"] > 0)]
    pages["n_boxes"] = pages["file"].map(boxes["file"].value_counts()).fillna(0).astype(int)
    pages.attrs["dropped"] = len(drop)
    return pages, boxes.reset_index(drop=True)


# --------------------------------------------------------------------------- main

def _summary(name: str, df: pd.DataFrame) -> None:
    print(f"\n{name}: {len(df):,} rows" + (f"  ({df.attrs['dropped']} dropped while cleaning)"
                                           if "dropped" in df.attrs else ""))
    cols = [c for c in ["style", "region"] if c in df.columns]
    if cols:
        print(pd.crosstab([df[c].fillna("-") for c in cols], df["split"])
              .reindex(columns=["train", "val", "test"]).to_string())
    if "group" in df.columns:
        per_split = df.groupby("group")["split"].nunique()
        print(f"groups in more than one split: {(per_split > 1).sum()}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = []
    for name, build in [("rvl_cdip", rvl_cdip), ("khatt", khatt), ("ifnenit", ifnenit)]:
        df = build()
        _summary(name, df)
        df.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
        text.append(df[TEXT_COLUMNS])
    pages, boxes = doclaynet()
    _summary("doclaynet pages", pages)
    _summary("doclaynet boxes", boxes)
    pages.to_parquet(OUT_DIR / "doclaynet_pages.parquet", index=False)
    boxes.to_parquet(OUT_DIR / "doclaynet_boxes.parquet", index=False)
    pd.concat(text, ignore_index=True).to_parquet(OUT_DIR / "text_sources.parquet", index=False)
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
