"""Small models written in NumPy that exercise the shared model plumbing."""

import numpy as np

from kittenlearn.base import ClassifierMixin, Model, RegressorMixin


class MeanRegressor(RegressorMixin, Model):
    supports_nan = True

    def __init__(self, shift=0.0):
        self.shift = shift

    def fit(self, X, y=None):
        data = self._fit_input(X, y)
        self.mean_ = float(np.mean(data.y)) + self.shift
        self.trained_rows_ = len(data.X)
        return self

    def predict(self, X):
        return np.full(len(self._predict_input(X)), self.mean_, dtype=np.float32)


class NearestMeanClassifier(ClassifierMixin, Model):
    def fit(self, X, y=None):
        data = self._fit_input(X, y)
        self.means_ = np.stack(
            [data.X[data.y == k].mean(axis=0) for k in range(len(self.classes_))]
        )
        return self

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def predict_proba(self, X):
        features = self._predict_input(X)
        distances = ((features[:, None, :] - self.means_[None]) ** 2).sum(axis=2)
        weights = np.exp(-(distances - distances.min(axis=1, keepdims=True)))
        return weights / weights.sum(axis=1, keepdims=True)


class ValWatcher(RegressorMixin, Model):
    _uses_val = True

    def fit(self, X, y=None):
        data = self._fit_input(X, y)
        self.val_rows_ = 0 if data.val is None else len(data.val)
        return self


class ColumnMeans(Model):
    def fit(self, X, y=None):
        data = self._fit_input(X, y)
        self.means_ = data.X.mean(axis=0)
        return self
