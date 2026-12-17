"""Do the features recognize the dataset instead of the writing?

Inside one class, a linear classifier tries to name the source of each line from its mean vector (learned on training
lines, scored on test lines, balanced accuracy). Chance level = no shortcut. Also draws the PCA of the lines.

Run:  python -m writing.source_check     (after writing.features; writes results/writing/source_check.json and pca_*.png)
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from runtime import heavy
from writing import CLASSES, RESULTS, SEED, SOURCES
from writing.classify import Set
from writing.features import FEATURES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"g1": "#257de0", "g2": "#f47230", "extra": "#00b894"}  # one color per group of sources


def mean_vectors(split: str, features: str):
    s = Set([f"{g}_{split}" for g in SOURCES], features)
    X = s.line_means(lambda v: v, s.dim, empty=np.nan)
    ok = ~np.isnan(X[:, 0])
    return X[ok], s.y[ok], s.lines["source"].to_numpy()[ok]


def main() -> None:
    heavy()
    group_of = {src: g for g, d in SOURCES.items() for src in d.values()}
    out = {}
    for features in ("handcrafted", "dinov2", "student"):
        if not (FEATURES / features / "extra_test.index.npz").exists():
            continue
        (X, y, src), (Xt, yt, srct) = mean_vectors("train", features), mean_vectors("test", features)
        out[features] = {}
        for c, name in enumerate(CLASSES):
            a, b = y == c, yt == c
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500, class_weight="balanced"))
            model.fit(X[a], src[a])
            out[features][name] = {"balanced_accuracy": float(balanced_accuracy_score(srct[b], model.predict(Xt[b]))),
                                   "chance": 1 / len(np.unique(src[a]))}
        print(features, {k: round(v["balanced_accuracy"], 3) for k, v in out[features].items()}, flush=True)

        Z = PCA(2, random_state=SEED).fit(X).transform(Xt)
        pick = np.random.default_rng(SEED).permutation(len(Z))[:4000]
        low, high = np.quantile(Z, [0.005, 0.995], axis=0)
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharex=True, sharey=True)
        for c, (ax, name) in enumerate(zip(axes, CLASSES)):
            ax.scatter(*Z[pick[yt[pick] != c]].T, s=5, color="#e4e4e4", linewidths=0)
            for s in np.unique(srct[yt == c]):
                i = pick[(srct[pick] == s) & (yt[pick] == c)]
                ax.scatter(*Z[i].T, s=9, alpha=0.6, color=COLORS[group_of[s]], linewidths=0, label=s)
            ax.set_title(name.replace("_", " "), color="#191919", fontsize=11, loc="left")
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xticks=[], yticks=[])
            ax.spines[:].set_color("#d8d8d8")
            ax.legend(frameon=False, fontsize=9, markerscale=2, labelcolor="#666666", loc="best")
        fig.suptitle(f"Test lines in the first two principal components of the {features} features "
                     "(gray: the other classes)", x=0.01, ha="left", fontsize=12, color="#191919")
        fig.tight_layout()
        RESULTS.mkdir(parents=True, exist_ok=True)
        fig.savefig(RESULTS / f"pca_{features}.png", dpi=150)
        plt.close(fig)
    (RESULTS / "source_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
