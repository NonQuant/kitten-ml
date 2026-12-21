from typing import Any, Self

import numpy as np

from kittenlearn import _core
from kittenlearn.base import ClassifierMixin, Model
from kittenlearn.utils.validation import check_number


class LogisticRegression(ClassifierMixin, Model):
    """Multinomial logistic regression fitted by gradient descent.

    Two classes are the special case of a softmax over two outputs. The loss
    is the mean cross-entropy plus an L2 penalty on the weights with strength
    ``1 / (C * n_samples)``: scikit-learn's objective divided by
    ``C * n_samples``, so both have the same minimiser. The intercept is not
    penalised. Standardise the features so that gradient descent converges;
    raise ``learning_rate`` or ``max_iter`` if the fit stops short.

    Parameters
    ----------
    C : float, default=1.0
        Inverse penalty strength; larger values penalise less.
    learning_rate : float, default=0.1
    max_iter : int, default=1000

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    coef_ : ndarray of shape (1, n_features) for two classes, otherwise
        (n_classes, n_features), laid out as in scikit-learn
    intercept_ : ndarray of shape (1,) or (n_classes,)
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def __init__(
        self, C: float = 1.0, learning_rate: float = 0.1, max_iter: int = 1000
    ) -> None:
        self.C = C
        self.learning_rate = learning_rate
        self.max_iter = max_iter

    def fit(self, X: Any, y: Any = None) -> Self:
        """Fit on the training split of a Dataset, or on ``(X, y)``.

        Raises
        ------
        DivergenceError
            If the weights become infinite; lower ``learning_rate``.
        """
        check_number("C", self.C, positive=True)
        data = self._fit_input(X, y)
        # The core adds l2 / 2 * ||coef||^2 to the mean cross-entropy. With two
        # classes the optimum has opposite weights w and -w, whose difference
        # 2w is scikit-learn's single weight vector; doubling l2 makes the
        # penalties agree.
        n_classes = len(self.classes_)
        l2 = (2 if n_classes == 2 else 1) / (self.C * len(data.X))
        self._fit_core(data.X, data.y, n_classes, l2=l2)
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
        """Predict class probabilities, one column per class in ``classes_``.

        Returns
        -------
        ndarray of float32, shape (n_samples, n_classes)
        """
        return self._fitted_core().predict_proba(self._predict_input(X))

    @property
    def coef_(self) -> np.ndarray:
        return _sklearn_layout(self._core_state()["coef"].T)

    @property
    def intercept_(self) -> np.ndarray:
        return _sklearn_layout(self._core_state()["intercept"].T)[:, 0]

    def _make_core(self, l2: float = 0.0) -> Any:
        check_number("learning_rate", self.learning_rate, positive=True)
        check_number("max_iter", self.max_iter, integer=True, positive=True)
        return _core.LogisticRegression(self.learning_rate, self.max_iter, l2)


def _sklearn_layout(per_class: np.ndarray) -> np.ndarray:
    # Two softmax outputs are equivalent to one logit: their difference.
    if len(per_class) == 2:
        return per_class[1:] - per_class[:1]
    return per_class
