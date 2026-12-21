from typing import Any, Self

import numpy as np

from kittenlearn import _core
from kittenlearn.base import Model, RegressorMixin
from kittenlearn.utils.validation import check_number


class LinearRegression(RegressorMixin, Model):
    """Least-squares linear regression fitted by gradient descent.

    Unlike scikit-learn's closed-form solver, the result depends on
    ``learning_rate`` and ``max_iter``; standardise the features (for example
    with ``StandardScaler``) so that the default settings converge.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Step size of full-batch gradient descent on the mean squared error.
    max_iter : int, default=1000
        Number of gradient steps.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def __init__(self, learning_rate: float = 0.1, max_iter: int = 1000) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter

    def fit(self, X: Any, y: Any = None) -> Self:
        """Fit on the training split of a Dataset, or on ``(X, y)``.

        Raises
        ------
        DivergenceError
            If the weights become infinite; lower ``learning_rate``.
        """
        data = self._fit_input(X, y)
        self._fit_core(data.X, data.y.reshape(-1, 1))
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict targets for raw rows (preprocessed as at fit) or a Split.

        Returns
        -------
        ndarray of float32, shape (n_samples,)
        """
        return self._core_model.predict(self._predict_input(X))[:, 0]

    @property
    def coef_(self) -> np.ndarray:
        return self._core_state()["coef"][:, 0]

    @property
    def intercept_(self) -> float:
        return float(self._core_state()["intercept"][0, 0])

    def _make_core(self) -> Any:
        check_number("learning_rate", self.learning_rate, positive=True)
        check_number("max_iter", self.max_iter, integer=True, positive=True)
        return _core.LinearRegression(self.learning_rate, self.max_iter)
