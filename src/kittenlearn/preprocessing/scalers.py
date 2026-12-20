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


def _nonzero(scale: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(scale) & (scale != 0), scale, 1.0)
