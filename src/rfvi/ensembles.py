"""Ensemble methods on the handcrafted features: bagging (with OOB error), boosting, stacking.

Same patches and features as rfvi.baseline (LBP, HOG, binarized patches).

- Bagging: linear SVMs on bootstrap samples of the training patches, with the out-of-bag (OOB)
  accuracy. Caveat: several patches come from the same image, so a patch's out-of-bag estimate can
  be helped by its neighbours from the same image that were in the bag: OOB is optimistic here,
  which is why the test score is reported next to it.
- Boosting: histogram gradient boosting, early stopping on a held-out 10% of the training set.
- Stacking: base models are an SVM on LBP, an SVM on HOG and gradient boosting on LBP; their
  out-of-fold decision scores (5 folds grouped by source image, so that patches from one image are
  never on both sides of a fold) train a logistic-regression meta-model.

Run:  python -m rfvi.ensembles [--patches degraded]   (writes results/ensembles/NAME/results.json)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from rfvi.baseline import RESULTS_DIR as BASELINE_DIR, features, load, sub_accuracy, svm
from rfvi.manifests import SEED

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "ensembles"


def scores(model, X) -> np.ndarray:
    return model.decision_function(X) if hasattr(model, "decision_function") else np.log(
        np.clip(model.predict_proba(X), 1e-9, 1))


def by_source(y, pred, source, classes) -> dict:
    return {f"{classes[c]} / {s}": float((pred[m] == y[m]).mean())
            for c in range(len(classes)) for s in np.unique(source)
            if (m := (y == c) & (source == s)).any()}


def report(name, y, pred, classes, extra=None, source=None) -> dict:
    out = {"test_accuracy": float(accuracy_score(y, pred)),
           "test_macro_f1": float(f1_score(y, pred, average="macro")),
           **sub_accuracy(y, pred, classes, "style"), **sub_accuracy(y, pred, classes, "script"),
           **(extra or {})}
    if source is not None:
        out["accuracy_by_source"] = by_source(y, pred, source, classes)
    print(f"{name:<34} accuracy {out['test_accuracy']:.3f}  macro-F1 {out['test_macro_f1']:.3f}"
          + "".join(f"  {k} {v:.3f}" for k, v in (extra or {}).items()), flush=True)
    return out


def hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=True,
                                          validation_fraction=0.1, random_state=SEED)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patches", default="degraded")
    args = parser.parse_args()
    out_dir = RESULTS_DIR / args.patches
    out_dir.mkdir(parents=True, exist_ok=True)

    tr, te = load("train", args.patches), load("test", args.patches)
    classes = [str(c) for c in tr["classes"]]
    Ftr, Fte = features(tr["X"]), features(te["X"])
    ytr, yte = tr["y"], te["y"]
    groups = np.array([f"{s}:{i}" for s, i in zip(tr["source"], tr["id"])])  # source image
    C = json.load(open(BASELINE_DIR / args.patches / "results.json"))["runs"]
    results = {"patches": args.patches, "runs": {}}

    # Reference: the single linear SVM of the baseline.
    ref = C["lbp+hog"]
    results["runs"]["single linear SVM (LBP+HOG)"] = {
        k: ref[k] for k in ref if k.startswith(("test_", "style", "script", "accuracy_by"))}
    print(f"{'single linear SVM (LBP+HOG)':<34} accuracy {ref['test_accuracy']:.3f}  "
          f"macro-F1 {ref['test_macro_f1']:.3f}  (from rfvi.baseline)", flush=True)

    # 1. Bagging with OOB error.
    t0 = time.time()
    base = make_pipeline(StandardScaler(), LinearSVC(C=ref["C"], max_iter=5000, random_state=SEED))
    bag = BaggingClassifier(base, n_estimators=15, max_samples=0.5, oob_score=True,
                            random_state=SEED, n_jobs=-1).fit(Ftr["lbp+hog"], ytr)
    results["runs"]["bagging, 15 linear SVMs (LBP+HOG)"] = report(
        "bagging, 15 linear SVMs (LBP+HOG)", yte, bag.predict(Fte["lbp+hog"]), classes,
        {"oob_accuracy": float(bag.oob_score_), "seconds": round(time.time() - t0)}, te["source"])

    # 2. Boosting.
    for feat in ["lbp", "lbp+hog"]:
        t0 = time.time()
        model = hgb().fit(Ftr[feat], ytr)
        name = f"gradient boosting ({feat.upper()})"
        results["runs"][name] = report(name, yte, model.predict(Fte[feat]), classes,
                                       {"iterations": int(model.n_iter_),
                                        "seconds": round(time.time() - t0)}, te["source"])

    # 3. Stacking with out-of-fold predictions.
    t0 = time.time()
    bases = {
        "svm_lbp": (lambda: svm(C["lbp"]["C"]), "lbp"),
        "svm_hog": (lambda: svm(C["hog"]["C"]), "hog"),
        "hgb_lbp": (hgb, "lbp"),
    }
    folds = list(GroupKFold(n_splits=5).split(Ftr["lbp"], ytr, groups))
    oof = {k: np.zeros((len(ytr), len(classes))) for k in bases}
    test_scores = {}
    for k, (make, feat) in bases.items():
        for fit_idx, held_idx in folds:
            m = make().fit(Ftr[feat][fit_idx], ytr[fit_idx])
            oof[k][held_idx] = scores(m, Ftr[feat][held_idx])
        test_scores[k] = scores(make().fit(Ftr[feat], ytr), Fte[feat])
        print(f"  base {k}: out-of-fold accuracy {accuracy_score(ytr, oof[k].argmax(1)):.3f}", flush=True)
    meta_X = np.hstack([oof[k] for k in bases])
    meta_te = np.hstack([test_scores[k] for k in bases])
    meta = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(meta_X, ytr)
    results["runs"]["stacking (SVM-LBP, SVM-HOG, GB-LBP)"] = report(
        "stacking (SVM-LBP, SVM-HOG, GB-LBP)", yte, meta.predict(meta_te), classes,
        {"seconds": round(time.time() - t0),
         **{f"oof_accuracy_{k}": float(accuracy_score(ytr, oof[k].argmax(1))) for k in bases}},
        te["source"])

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"written to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
