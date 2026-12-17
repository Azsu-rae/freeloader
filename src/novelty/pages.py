"""Choose the pages for the "what does printed look like?" model.

  labels/printed_pages.csv         candidate printed pages, to be checked by hand in
                                   notebooks/Check-Printed.ipynb (column `handwriting`:
                                   empty = not checked yet, no = clean, yes = rejected)
  data/novelty/handwritten.csv     handwritten pages on which the model is tried

Candidates come from the RVL-CDIP classes where handwriting is rare. Letters and memos are left
out: many are signed. Both lists use CSV, because the PyTorch environment cannot read parquet.
Only train pages are used for printed, and val pages for handwritten: the test split stays unseen.

Run:  python -m novelty.pages     (after rfvi.manifests; never overwrites a list being checked)
"""
from __future__ import annotations

import pandas as pd

from rfvi.manifests import OUT_DIR as MANIFEST_DIR, SEED

ROOT = MANIFEST_DIR.parents[1]
PRINTED_CSV = ROOT / "labels" / "printed_pages.csv"
HANDWRITTEN_CSV = ROOT / "data" / "novelty" / "handwritten.csv"
CLASSES = ["email", "resume", "scientific_publication"]
PER_CLASS = 100
HANDWRITTEN = 100


def main() -> None:
    df = pd.read_parquet(MANIFEST_DIR / "rvl_cdip.parquet").drop_duplicates("group")
    columns = ["id", "rvl_class", "path"]
    if PRINTED_CSV.exists():
        print(f"{PRINTED_CSV} already exists: kept")
    else:
        train = df[df["split"] == "train"]
        pages = pd.concat([train[train["rvl_class"] == c].sample(PER_CLASS, random_state=SEED)
                           for c in CLASSES]).sample(frac=1, random_state=SEED)
        PRINTED_CSV.parent.mkdir(exist_ok=True)
        pages[columns].assign(handwriting="").to_csv(PRINTED_CSV, index=False)
        print(f"{len(pages)} candidate pages written to {PRINTED_CSV}")
    HANDWRITTEN_CSV.parent.mkdir(parents=True, exist_ok=True)
    hand = df[(df["split"] == "val") & (df["rvl_class"] == "handwritten")]
    hand.sample(HANDWRITTEN, random_state=SEED)[columns].to_csv(HANDWRITTEN_CSV, index=False)
    print(f"{HANDWRITTEN} handwritten pages written to {HANDWRITTEN_CSV}")


if __name__ == "__main__":
    main()
