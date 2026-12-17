"""Cross-evaluation of the handcrafted baseline: train on one patch set, test on the other.

Each baseline run is tested on its own patch set, so `default` and `degraded` accuracies are not
directly comparable (the degraded test set is harder). Training on each set and testing on both
answers the useful question: does training with simulated low-resolution scans make the model
more robust to them, and what does it cost on clean patches?

Run:  python -m rfvi.cross_eval   (after rfvi.baseline for both sets; writes results/baseline/cross_eval.json)
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from rfvi.baseline import RESULTS_DIR, features, load, svm

SETS = ["default", "degraded"]


def main() -> None:
    feats, ys = {}, {}
    for name in SETS:
        for split in ["train", "test"]:
            d = load(split, name)
            feats[name, split] = features(d["X"])["lbp+hog"]
            ys[name, split] = d["y"]
    out = {}
    for train in SETS:
        C = json.load(open(RESULTS_DIR / train / "results.json"))["runs"]["lbp+hog"]["C"]
        model = svm(C).fit(feats[train, "train"], ys[train, "train"])
        for test in SETS:
            pred = model.predict(feats[test, "test"])
            out[f"train {train} / test {test}"] = {
                "C": C,
                "accuracy": float(accuracy_score(ys[test, "test"], pred)),
                "macro_f1": float(f1_score(ys[test, "test"], pred, average="macro")),
            }
            print(f"train {train:<9} test {test:<9} accuracy {out[f'train {train} / test {test}']['accuracy']:.3f}")
    with open(RESULTS_DIR / "cross_eval.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
