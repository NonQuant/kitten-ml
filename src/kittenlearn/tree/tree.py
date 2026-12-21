from typing import Any, Self

import numpy as np

from kittenlearn import _core
from kittenlearn.base import ClassifierMixin, Model, RegressorMixin
from kittenlearn.utils.validation import check_number

UNLIMITED_DEPTH = 2**31 - 1


class _Tree(Model):
    supports_nan = True

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int = 0,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _core_arguments(self) -> tuple[int, int, int]:
        if self.max_depth is not None:
            check_number("max_depth", self.max_depth, integer=True, minimum=0)
        check_number(
            "min_samples_split", self.min_samples_split, integer=True, minimum=2
        )
        check_number("min_samples_leaf", self.min_samples_leaf, integer=True, minimum=1)
        check_number("random_state", self.random_state, integer=True)
        depth = UNLIMITED_DEPTH if self.max_depth is None else self.max_depth
        return depth, self.min_samples_split, self.min_samples_leaf

    @property
    def tree_(self) -> dict[str, np.ndarray]:
        """Fitted nodes as arrays: feature, threshold, left, right, value and
        missing_left; a leaf has feature -1."""
        return self._core_state()


class DecisionTreeClassifier(ClassifierMixin, _Tree):
    """Decision tree splitting on Gini impurity.

    Splits are chosen exhaustively over every feature and threshold, so the
    tree is deterministic: equally good splits go to the lowest feature
    index, and ``random_state`` is kept only so that scikit-learn code runs
    unchanged. Missing values are supported with
    ``Dataset(..., allow_nan=True)``: they are left out when a split is
    scored and then follow the child that received more training rows, a
    rule stored per node and reused at predict time.

    Parameters
    ----------
    max_depth : int, default=None
        Grow until the leaves are pure or too small when ``None``.
    min_samples_split : int, default=2
        Fewest rows a node needs to be split.
    min_samples_leaf : int, default=1
        Fewest rows each child of a split must receive.
    random_state : int, default=0

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    tree_ : dict of ndarray
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def fit(self, X: Any, y: Any = None) -> Self:
        """Grow the tree on the training split of a Dataset, or on ``(X, y)``."""
        data = self._fit_input(X, y)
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
        """Return the class shares of the leaf each row falls in.

        Returns
        -------
        ndarray of float32, shape (n_samples, n_classes)
        """
        return self._fitted_core().predict_proba(self._predict_input(X))

    def _make_core(self) -> Any:
        return _core.DecisionTreeClassifier(*self._core_arguments())


class DecisionTreeRegressor(RegressorMixin, _Tree):
    """Decision tree splitting on variance reduction; leaves predict the mean.

    Split search, ``random_state`` and missing values work as in
    ``DecisionTreeClassifier``.

    Parameters
    ----------
    max_depth : int, default=None
    min_samples_split : int, default=2
    min_samples_leaf : int, default=1
    random_state : int, default=0

    Attributes
    ----------
    tree_ : dict of ndarray
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def fit(self, X: Any, y: Any = None) -> Self:
        """Grow the tree on the training split of a Dataset, or on ``(X, y)``."""
        data = self._fit_input(X, y)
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
        return _core.DecisionTreeRegressor(*self._core_arguments())
