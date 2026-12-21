from typing import Any, Self

import numpy as np

from kittenlearn import _core
from kittenlearn.base import Model, TransformerMixin
from kittenlearn.datasets import Dataset
from kittenlearn.utils.validation import check_array, check_number


class PCA(TransformerMixin, Model):
    """Project rows onto the directions of largest variance.

    The covariance is accumulated in double precision and decomposed exactly.
    Given a Dataset, only its training rows are used and the target is
    ignored.

    Parameters
    ----------
    n_components : int, default=None
        Components to keep; ``None`` keeps ``min(n_samples, n_features)``.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Principal axes, ordered by decreasing variance.
    explained_variance_ : ndarray of shape (n_components,)
    explained_variance_ratio_ : ndarray of shape (n_components,)
    mean_ : ndarray of shape (n_features,)
    n_components_ : int
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components

    def fit(self, X: Any, y: Any = None) -> Self:
        """Find the principal axes of the training split of a Dataset, or of X.

        Raises
        ------
        ValueError
            If ``n_components`` is more than the number of features or rows.
        """
        data = self._fit_input(X)
        n_rows, n_features = data.X.shape
        limit = min(n_rows, n_features)
        if self.n_components is None:
            self.n_components_ = limit
        else:
            check_number("n_components", self.n_components, integer=True, positive=True)
            if self.n_components > limit:
                raise ValueError(
                    f"n_components={self.n_components} is more than "
                    f"min(n_samples, n_features) = {limit}"
                )
            self.n_components_ = self.n_components
        self._fit_core(data.X)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Project raw rows (preprocessed as at fit) or a Split.

        Returns
        -------
        ndarray of float32, shape (n_samples, n_components_)
        """
        return self._core_model.transform(self._predict_input(X))

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        """Fit, then project the rows that were fitted on."""
        self.fit(X, y)
        return self.transform(X.train if isinstance(X, Dataset) else X)

    def inverse_transform(self, Z: Any) -> np.ndarray:
        """Map projected rows back to the feature space.

        Returns
        -------
        ndarray of float32, shape (n_samples, n_features_in_)
        """
        self._core_state()
        return self._core_model.inverse_transform(check_array(Z, name="Z"))

    @property
    def components_(self) -> np.ndarray:
        return self._core_state()["components"]

    @property
    def explained_variance_(self) -> np.ndarray:
        return self._core_state()["explained_variance"][:, 0]

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        return self._core_state()["explained_variance_ratio"][:, 0]

    @property
    def mean_(self) -> np.ndarray:
        return self._core_state()["mean"][0]

    def _make_core(self) -> Any:
        return _core.PCA(self.n_components_)
