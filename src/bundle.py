"""Pack the code and the prepared data into one file for Kaggle: data/kaggle/rfvi.zip (about 1.5 GB).

Light: one process, files are copied one by one, nothing is recompressed.
Upload it as a PRIVATE Kaggle dataset: the sources may not be redistributed.

Run:  python -m bundle     (after layout.data)
"""
from __future__ import annotations

import zipfile

from layout import PAGES
from layout.data import MIXED
from runtime import ROOT
from writing import BANK, CLASS_OF


def files():
    for f in sorted((ROOT / "src").rglob("*.py")):
        if ".ipynb_checkpoints" not in f.parts:
            yield f
    for source in CLASS_OF:
        yield BANK / f"{source}.npz"
        yield BANK / f"{source}.parquet"
    yield BANK / "rvl_hand_keep.npy"
    yield ROOT / "labels" / "printed_pages.csv"
    for kind in ("clean", "hand"):
        for part in ("labels", "images"):
            for f in sorted((PAGES / kind / part).rglob("*.*")):
                # identical to the page of clean/ (same file on disk): layout.train links it again
                if f.suffix in (".jpg", ".txt") and not (kind == "hand" and f.stat().st_nlink > 1):
                    yield f
    for f in sorted((PAGES / "mixed").rglob("*.*")):
        if f.suffix in (".png", ".csv"):
            yield f


def main() -> None:
    for split, n in MIXED.items():
        have = len(list((PAGES / "mixed" / split).glob("*.csv")))
        if have < n:
            raise SystemExit(f"mixed/{split}: {have} pages of {n}. Run python -m layout.data --workers 2 first.")
    out = ROOT / "data" / "kaggle" / "rfvi.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    part, n = out.with_suffix(".part"), 0
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for f in files():
            z.write(f, f.relative_to(ROOT))
            n += 1
    part.replace(out)
    print(f"{out}: {n:,} files, {out.stat().st_size / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
