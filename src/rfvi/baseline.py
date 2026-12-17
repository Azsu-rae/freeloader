"""Handcrafted baseline for the four text classes: LBP + HOG features, linear SVM.

Features are computed on binarized patches (Otsu per patch): IFN/ENIT is 1-bit, so gray levels
would otherwise tell its patches apart from every other source.

Reports, on the test split:
  - accuracy and per-class precision / recall / F1, confusion matrix;
  - style accuracy (printed vs handwritten) *within each script*, and script accuracy within
    each style: a model that learned only one of the two labels shows up here;
  - accuracy per source;
  - a source-identification check: inside one class, can the same features tell which dataset a
    patch comes from? If they can, a model has a shortcut available.

Run:  python -m rfvi.baseline [--patches NAME]   (after rfvi.patches; writes results/baseline/NAME/)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog, local_binary_pattern
from skimage.filters import threshold_otsu
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from rfvi.manifests import SEED
from rfvi.patches import OUT_DIR as PATCH_DIR

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "baseline"
GRID = (2, 4)  # LBP histograms per cell of a 2 × 4 grid over the 48 × 96 patch


def binarize(p: np.ndarray) -> np.ndarray:
    if p.min() == p.max():
        return np.zeros(p.shape, np.uint8)
    return (p <= threshold_otsu(p)).astype(np.uint8)  # 1 = ink


def lbp_features(b: np.ndarray) -> np.ndarray:
    img = (b * 255).astype(np.uint8)
    feats = []
    for P, R in [(8, 1), (16, 2)]:
        codes = local_binary_pattern(img, P, R, method="uniform")
        n_bins = P + 2
        for rows in np.array_split(np.arange(b.shape[0]), GRID[0]):
            for cols in np.array_split(np.arange(b.shape[1]), GRID[1]):
                h = np.bincount(codes[np.ix_(rows, cols)].astype(int).ravel(), minlength=n_bins)
                feats.append(h / h.sum())
    return np.concatenate(feats)


def hog_features(b: np.ndarray) -> np.ndarray:
    return hog(b.astype(float), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
               feature_vector=True)


def _features_one(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = binarize(p)
    return lbp_features(b), hog_features(b)


def features(X: np.ndarray) -> dict[str, np.ndarray]:
    out = Parallel(n_jobs=-1, batch_size=256)(delayed(_features_one)(p) for p in X)
    lbp = np.stack([o[0] for o in out]).astype(np.float32)
    hg = np.stack([o[1] for o in out]).astype(np.float32)
    return {"lbp": lbp, "hog": hg, "lbp+hog": np.hstack([lbp, hg])}


def svm(C: float):
    return make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=5000, random_state=SEED))


def load(split: str, name: str = "default") -> dict:
    d = np.load(PATCH_DIR / name / f"{split}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def sub_accuracy(y_true, y_pred, classes, by: str) -> dict:
    """Accuracy on one label (style or script) within each value of the other."""
    style = np.array([c.split("_")[0] for c in classes])
    script = np.array([c.split("_")[1] for c in classes])
    target, given = (style, script) if by == "style" else (script, style)
    out = {}
    for g in np.unique(given):
        m = given[y_true] == g
        out[f"{by} accuracy within {g}"] = float((target[y_true[m]] == target[y_pred[m]]).mean())
    return out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patches", default="default", help="patch set under data/patches/")
    args = parser.parse_args()
    results_dir = RESULTS_DIR / args.patches
    results_dir.mkdir(parents=True, exist_ok=True)
    data = {s: load(s, args.patches) for s in ["train", "val", "test"]}
    classes = [str(c) for c in data["train"]["classes"]]
    t0 = time.time()
    feats = {s: features(d["X"]) for s, d in data.items()}
    print(f"features: {time.time() - t0:.0f} s; dims " +
          ", ".join(f"{k} {v.shape[1]}" for k, v in feats["train"].items()))

    results = {"classes": classes, "n": {s: int(len(d["y"])) for s, d in data.items()}, "runs": {}}
    predictions = {}
    for name in ["lbp", "hog", "lbp+hog"]:
        Xtr, Xva, Xte = (feats[s][name] for s in ["train", "val", "test"])
        ytr, yva, yte = (data[s]["y"] for s in ["train", "val", "test"])
        val_scores = {}
        for C in [0.0001, 0.001, 0.01, 0.1]:
            val_scores[C] = accuracy_score(yva, svm(C).fit(Xtr, ytr).predict(Xva))
        C = max(val_scores, key=val_scores.get)
        model = svm(C).fit(Xtr, ytr)
        pred = model.predict(Xte)
        predictions[name] = pred
        run = {
            "C": C, "val_accuracy_by_C": {str(k): v for k, v in val_scores.items()},
            "test_accuracy": float(accuracy_score(yte, pred)),
            "test_macro_f1": float(f1_score(yte, pred, average="macro")),
            "per_class": classification_report(yte, pred, target_names=classes, output_dict=True),
            "confusion": confusion_matrix(yte, pred).tolist(),
            **sub_accuracy(yte, pred, classes, "style"),
            **sub_accuracy(yte, pred, classes, "script"),
            "accuracy_by_source": {
                f"{classes[c]} / {s}": float((pred[m] == yte[m]).mean())
                for c in range(len(classes)) for s in np.unique(data["test"]["source"])
                if (m := (yte == c) & (data["test"]["source"] == s)).any()
            },
        }
        results["runs"][name] = run
        print(f"\n{name}: C={C}  test accuracy {run['test_accuracy']:.3f}  macro-F1 {run['test_macro_f1']:.3f}")
        for k, v in run.items():
            if k.endswith(("within printed", "within handwritten", "within latin", "within arabic")):
                print(f"  {k}: {v:.3f}")
        for k, v in run["accuracy_by_source"].items():
            print(f"  {k}: {v:.3f}")
        print("  confusion (rows = true):", classes)
        for row in run["confusion"]:
            print("   ", row)

    # Source identification inside one class, on the training split (5-fold CV).
    print("\nsource identification inside a class (lbp+hog, 5-fold CV on train):")
    results["source_identification"] = {}
    tr = data["train"]
    for c, cls in enumerate(classes):
        m = tr["y"] == c
        sources = np.unique(tr["source"][m])
        if len(sources) < 2:
            continue
        Xc, sc = feats["train"]["lbp+hog"][m], tr["source"][m]
        acc = cross_val_score(svm(0.01), Xc, sc, cv=5).mean()
        chance = max(np.mean(sc == s) for s in sources)
        results["source_identification"][cls] = {"sources": sources.tolist(),
                                                 "cv_accuracy": float(acc), "chance": float(chance)}
        print(f"  {cls}: {' vs '.join(sources)}  accuracy {acc:.3f} (chance {chance:.3f})")

    np.savez_compressed(results_dir / "test_predictions.npz", **predictions)
    with open(results_dir / "results.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nwritten to {results_dir / 'results.json'}")


if __name__ == "__main__":
    main()
