"""The classifiers of problem B. They live here, not in writing.classify, so that saved models can be opened elsewhere."""
from __future__ import annotations

import numpy as np
from scipy.special import log_softmax
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from runtime import SMOKE
from writing import CLASSES, SEED


class Gaussian:
    """One mean per class, one covariance for all: linear discriminant analysis, plus a distance for "unknown".

    Once fitted it only holds NumPy arrays, so a model saved on Kaggle opens with any version of scikit-learn."""

    def __init__(self, dims: int) -> None:
        self.dims = dims

    def fit(self, X, y):
        pca = PCA(self.dims, random_state=SEED).fit(X)
        self.center, self.axes = np.asarray(pca.mean_), np.asarray(pca.components_)
        Z = self._project(X)
        self.means = np.stack([Z[y == c].mean(0) for c in range(len(CLASSES))])
        self.precision = LedoitWolf(assume_centered=True).fit(Z - self.means[y]).precision_
        return self

    def _project(self, X) -> np.ndarray:
        return (X - self.center) @ self.axes.T

    def distances(self, X) -> np.ndarray:
        """Squared Mahalanobis distance to each class mean."""
        Z = self._project(X)
        out = []
        for m in self.means:
            d = Z - m
            out.append(((d @ self.precision) * d).sum(1))
        return np.stack(out, 1)

    def log_proba(self, X) -> np.ndarray:
        return log_softmax(-0.5 * self.distances(X), axis=1)


class Wrapped:
    """Gives every scikit-learn model the same method."""

    def __init__(self, model) -> None:
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def log_proba(self, X) -> np.ndarray:
        if hasattr(self.model, "predict_log_proba"):
            return np.maximum(self.model.predict_log_proba(X), -12)
        return log_softmax(self.model.decision_function(X), axis=1)


def svm(C: float) -> Wrapped:
    return Wrapped(make_pipeline(StandardScaler(), LinearSVC(C=C, random_state=SEED)))


def probe(C: float) -> Wrapped:
    return Wrapped(make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=300)))


def boosting(_=None) -> Wrapped:
    return Wrapped(HistGradientBoostingClassifier(max_iter=5 if SMOKE else 150, learning_rate=0.1, max_features=0.1,
                                                  early_stopping=False, random_state=SEED))


def stacker():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))


# method: (which features, how to make it, settings tried on validation lines)
GRIDS = {"svm": ("handcrafted", svm, [1e-4, 1e-3]), "boosting": ("handcrafted", boosting, [None]),
         "gaussian": ("deep", Gaussian, [32, 64, 128, 256]), "probe": ("deep", probe, [1e-3, 1e-2])}
