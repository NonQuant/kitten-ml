from typing import Any, Self

import numpy as np

from kittenlearn import _core
from kittenlearn.preprocessing.step import Step


class StandardScaler(Step):
    """Centre each column on its mean and divide by its standard deviation.

    The standard deviation is the population one. Columns with zero variance
    are only centred. Missing values are ignored by the statistics and stay
    missing.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
    scale_ : ndarray of shape (n_features,)
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def fit(self, X: Any, y: Any = None) -> Self:
        """Compute the column statistics.

        Parameters
        ----------
        X : array-like, DataFrame or Split
            Training rows; a validation or test split is refused.
        y : ignored
        """
        table, names = self._fit_input(X)
        values = self._numeric(table, names)
        self.mean_ = _core.nan_mean(values)
        self.scale_ = _nonzero(_core.nan_std(values))
        self._remember_input(table, names)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Standardise ``X`` with the fitted statistics.

        Returns
        -------
        ndarray of float32
        """
        table = self._transform_input(X)
        values = self._numeric(table, tuple(self.feature_names_in_))
        return _core.scale_columns(values, self.mean_, self.scale_)


class MinMaxScaler(Step):
    """Rescale each column linearly onto ``feature_range``.

    Missing values are ignored by the statistics and stay missing. A constant
    column maps to the lower end of the range.

    Parameters
    ----------
    feature_range : tuple of two floats, default=(0, 1)

    Attributes
    ----------
    data_min_, data_max_ : ndarray of shape (n_features,)
    scale_, min_ : ndarray of shape (n_features,)
        A value ``x`` becomes ``x * scale_ + min_``.
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def __init__(self, feature_range: tuple[float, float] = (0, 1)) -> None:
        self.feature_range = feature_range

    def fit(self, X: Any, y: Any = None) -> Self:
        """Compute the column minimum and maximum.

        Parameters
        ----------
        X : array-like, DataFrame or Split
            Training rows; a validation or test split is refused.
        y : ignored
        """
        low, high = self._range()
        table, names = self._fit_input(X)
        values = self._numeric(table, names)
        self.data_min_ = _core.nan_min(values)
        self.data_max_ = _core.nan_max(values)
        self.scale_ = (high - low) / _nonzero(self.data_max_ - self.data_min_)
        self.min_ = low - self.data_min_ * self.scale_
        self._remember_input(table, names)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Rescale ``X`` with the fitted minimum and maximum.

        Returns
        -------
        ndarray of float32
        """
        table = self._transform_input(X)
        values = self._numeric(table, tuple(self.feature_names_in_))
        return _core.scale_columns(values, -self.min_ / self.scale_, 1 / self.scale_)

    def _range(self) -> tuple[float, float]:
        try:
            low, high = (float(value) for value in self.feature_range)
        except (TypeError, ValueError):
            low, high = np.nan, np.nan
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError(
                "feature_range must be two finite numbers (low, high) with "
                f"low < high, got {self.feature_range!r}"
            )
        return low, high


def _nonzero(scale: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(scale) & (scale != 0), scale, 1.0)
