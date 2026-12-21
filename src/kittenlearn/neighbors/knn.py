from typing import Any, Self

import numpy as np

from kittenlearn import _core
from kittenlearn.base import ClassifierMixin, Model, RegressorMixin
from kittenlearn.utils.validation import check_number


class KNeighborsClassifier(ClassifierMixin, Model):
    """Classify each row by a vote of its nearest training rows.

    Distances are Euclidean. Rows at equal distance are taken in training
    order, and a tied vote goes to the class that comes first in
    ``classes_``. Missing values are supported with
    ``Dataset(..., allow_nan=True)``: the squared differences are summed over
    the coordinates both rows have and scaled up by ``n_features`` over that
    count; two rows without a shared coordinate are infinitely far apart.

    Parameters
    ----------
    n_neighbors : int, default=5

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    supports_nan = True

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, X: Any, y: Any = None) -> Self:
        """Store the training split of a Dataset, or ``(X, y)``.

        Raises
        ------
        ValueError
            If there are fewer training rows than ``n_neighbors``.
        """
        data = self._fit_input(X, y)
        _check_enough_rows(self.n_neighbors, len(data.X))
        self._fit_core(data.X, data.y, len(self.classes_))
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels for raw rows (preprocessed as at fit) or a Split.

        Returns
        -------
        ndarray of shape (n_samples,), holding values of ``classes_``
        """
        codes = self._fitted_core().predict(self._predict_input(X))
        return self.classes_[codes]

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return the share of neighbours in each class, in ``classes_`` order.

        Returns
        -------
        ndarray of float32, shape (n_samples, n_classes)
        """
        return self._fitted_core().predict_proba(self._predict_input(X))

    def _make_core(self) -> Any:
        check_number("n_neighbors", self.n_neighbors, integer=True, positive=True)
        return _core.KNNClassifier(self.n_neighbors)


def _check_enough_rows(n_neighbors: int, n_rows: int) -> None:
    check_number("n_neighbors", n_neighbors, integer=True, positive=True)
    if n_neighbors > n_rows:
        raise ValueError(
            f"n_neighbors={n_neighbors} is more than the {n_rows} training rows; "
            "lower n_neighbors"
        )


class KNeighborsRegressor(RegressorMixin, Model):
    """Predict the mean target of the nearest training rows.

    Distances and missing values are handled as in ``KNeighborsClassifier``.

    Parameters
    ----------
    n_neighbors : int, default=5

    Attributes
    ----------
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    supports_nan = True

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, X: Any, y: Any = None) -> Self:
        """Store the training split of a Dataset, or ``(X, y)``.

        Raises
        ------
        ValueError
            If there are fewer training rows than ``n_neighbors``.
        """
        data = self._fit_input(X, y)
        _check_enough_rows(self.n_neighbors, len(data.X))
        self._fit_core(data.X, data.y.reshape(-1, 1))
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict targets for raw rows (preprocessed as at fit) or a Split.

        Returns
        -------
        ndarray of float32, shape (n_samples,)
        """
        return self._fitted_core().predict(self._predict_input(X))[:, 0]

    def _make_core(self) -> Any:
        check_number("n_neighbors", self.n_neighbors, integer=True, positive=True)
        return _core.KNNRegressor(self.n_neighbors)
