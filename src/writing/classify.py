"""The ladder of problem B, every method on the same lines.

  svm       LBP + HOG, linear SVM                              (B0)
  boosting  LBP + HOG, gradient boosting                       (B0)
  gaussian  frozen features, PCA, one Gaussian per class       (B1: nearest class mean in Mahalanobis distance)
  probe     frozen features, logistic regression               (B1')
  stacking  boosting + gaussian, out-of-fold, grouped folds    (B2)

A line is decided by the average log-probability of its cells (or windows). Settings are chosen on validation lines
of the TRAINING sources: the sources of the test never influence them.

Run:  python -m writing.classify [--encoder dinov2|student]     (writes results/writing/ENCODER.json)
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from runtime import heavy
from writing import CLASSES, DATA, RESULTS, SEED
from writing.compose import PAGES
from writing.features import read_features
from writing.models import GRIDS, stacker

MODELS = DATA / "models"
PER_SOURCE = {"deep": 12000, "handcrafted": 5000}  # vectors used to fit, per source: no source dominates
PARTS = ["boosting", "gaussian"]  # what stacking combines
REJECT = [0.95, 0.99, 0.999]  # "unknown": further from every class than this share of validation lines


class Set:
    """Vectors of one or several composed sets, left on disk, with their lines."""

    def __init__(self, names: list[str], features: str) -> None:
        self.parts, tables, offset = [], [], 0
        for n in names:
            X, line, pure = read_features(features, n)
            table = pd.read_parquet(PAGES / n / "lines.parquet").assign(set=n)
            self.parts.append((X, line + offset, pure))
            tables.append(table)
            offset += len(table)
        self.lines = pd.concat(tables, ignore_index=True)
        self.y = self.lines["cls"].map(CLASSES.index).to_numpy()
        self.dim = self.parts[0][0].shape[1]

    def sample(self, per_source: int, lines: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Training vectors, as many from each source; lines: which lines may be used (default: all)."""
        rng, source = np.random.default_rng(SEED), self.lines["source"].to_numpy()
        X, y = [], []
        for V, line, pure in self.parts:
            ok = pure if lines is None else pure & lines[line]
            src = source[line]
            for s in np.unique(src[ok]):
                i = np.sort(rng.permutation(np.flatnonzero(ok & (src == s)))[:per_source])
                X.append(np.asarray(V[i], np.float32))
                y.append(self.y[line[i]])
        return np.concatenate(X), np.concatenate(y)

    def line_means(self, function, width: int, lines: np.ndarray | None = None, empty: float = 0.0) -> np.ndarray:
        """Mean over each line of function(vectors); lines without any vector get `empty`."""
        total, n = np.zeros((len(self.lines), width)), np.zeros((len(self.lines), 1))
        for V, line, _ in self.parts:
            for a in range(0, len(V), 50000):
                i = np.arange(a, min(a + 50000, len(V)))
                if lines is not None:
                    i = i[lines[line[i]]]
                if len(i):
                    np.add.at(total, line[i], function(np.asarray(V[i], np.float32)).reshape(len(i), width))
                    np.add.at(n, line[i], 1)
        return np.where(n > 0, total / np.maximum(n, 1), empty)

    def scores(self, model, lines: np.ndarray | None = None) -> np.ndarray:
        return self.line_means(model.log_proba, len(CLASSES), lines, np.log(1 / len(CLASSES)))


def macro_f1(y, p) -> float:
    return float(f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0))


def report(lines: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> dict:
    """Scores with a 95% interval from resampling pages."""
    codes, _ = pd.factorize(lines["set"] + "/" + lines["page"].astype(str))
    where = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(200):
        i = np.concatenate([where[k] for k in rng.integers(0, len(where), len(where))])
        boot.append(macro_f1(y[i], p[i]))
    hand, arab = (np.array([w in c for c in CLASSES]) for w in ("handwritten", "arabic"))
    return {"macro_f1": macro_f1(y, p), "ci95": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
            "accuracy": float((y == p).mean()), "printed_vs_handwritten": float((hand[y] == hand[p]).mean()),
            "latin_vs_arabic": float((arab[y] == arab[p]).mean()),
            "by_source": {s: float((y[i] == p[i]).mean()) for s, i in lines.groupby("source").indices.items()},
            "confusion": confusion_matrix(y, p, labels=range(len(CLASSES))).tolist()}


def run(train: list[str], val: list[str], tests: dict[str, list[str]], encoder: str, methods: list[str]):
    """Returns (results, fitted models, limits of "unknown")."""
    data: dict = {}

    def get(names: list[str], kind: str) -> Set:
        key = (*names, kind)
        if key not in data:
            data[key] = Set(names, encoder if kind == "deep" else kind)
        return data[key]

    out, models, scores, reject = {}, {}, {}, {}
    for m in [m for m in methods if m != "stacking"]:
        kind, make, grid = GRIDS[m]
        t0, V, best = time.time(), get(val, kind), None
        X, y = get(train, kind).sample(PER_SOURCE[kind])
        grid = [g for g in grid if m != "gaussian" or g <= X.shape[1]]
        for g in grid:
            model = make(g).fit(X, y)
            f = macro_f1(V.y, V.scores(model).argmax(1)) if len(grid) > 1 else 0.0
            if best is None or f > best[0]:
                best = (f, g, model)
        del X
        models[m], out[m] = best[2], {"setting": best[1]}
        if m == "gaussian":
            far = V.line_means(lambda X: best[2].distances(X).min(1), 1, empty=np.nan)[:, 0]
            reject = {str(q): float(np.nanquantile(far, q)) for q in REJECT}
        for t, names in tests.items():
            T = get(names, kind)
            scores[m, t] = T.scores(best[2])
            out[m][t] = report(T.lines, T.y, scores[m, t].argmax(1))
        print(f"  {m:<9} {str(best[1]):<6} " + "  ".join(f"{t} {out[m][t]['macro_f1']:.3f}" for t in tests)
              + f"   ({time.time() - t0:.0f} s)", flush=True)
    if "stacking" in methods:
        t0, A = time.time(), {m: get(train, GRIDS[m][0]) for m in PARTS}
        lines, y = A["gaussian"].lines, A["gaussian"].y
        groups = (lines["source"] + "/" + lines["group"].astype(str)).to_numpy()
        C = len(CLASSES)
        oof = np.zeros((len(lines), len(PARTS) * C))
        for fit, held in GroupKFold(5).split(lines, groups=groups):  # a document is never on both sides
            used = np.zeros(len(lines), bool)
            used[fit] = True
            for j, m in enumerate(PARTS):
                kind, make, _ = GRIDS[m]
                model = make(out[m]["setting"]).fit(*A[m].sample(PER_SOURCE[kind], used))
                oof[held, j * C:(j + 1) * C] = A[m].scores(model, ~used)[held]
        models["stacking"] = stacker().fit(oof, y)
        out["stacking"] = {"out_of_fold_macro_f1": {m: macro_f1(y, oof[:, j * C:(j + 1) * C].argmax(1))
                                                    for j, m in enumerate(PARTS)}}
        for t, names in tests.items():
            T = get(names, "deep")
            p = models["stacking"].predict(np.hstack([scores[m, t] for m in PARTS]))
            out["stacking"][t] = report(T.lines, T.y, p)
        print("  stacking         " + "  ".join(f"{t} {out['stacking'][t]['macro_f1']:.3f}" for t in tests)
              + f"   ({time.time() - t0:.0f} s)", flush=True)
    return out, models, reject


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="dinov2", choices=["dinov2", "student"])
    args = parser.parse_args()
    heavy()
    methods = ["gaussian", "probe"]
    if args.encoder == "dinov2":  # the student is only compared with its teacher
        methods = ["svm", "boosting", *methods, "stacking"]
    results = {}
    for a, b in (("g1", "g2"), ("g2", "g1")):
        print(f"cross-source: learn on {a}, test on {b}", flush=True)
        results[f"{a}_to_{b}"], _, _ = run([f"{a}_train"], [f"{a}_val"], {"own": [f"{a}_test"], "other": [f"{b}_test"]},
                                           args.encoder, methods)
    print("all sources", flush=True)
    every = ["g1", "g2", "extra"]
    results["all"], models, reject = run([f"{g}_train" for g in every], [f"{g}_val" for g in every],
                                         {"g1+g2": ["g1_test", "g2_test"], "extra": ["extra_test"]}, args.encoder, methods)
    results["reject"] = reject
    RESULTS.mkdir(parents=True, exist_ok=True)
    (MODELS / args.encoder).mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{args.encoder}.json").write_text(json.dumps(results, indent=1))
    for m, model in models.items():  # one file each: opening one does not depend on the others
        joblib.dump({"model": model, "reject": reject if m == "gaussian" else {}}, MODELS / args.encoder / f"{m}.joblib")


if __name__ == "__main__":
    main()
