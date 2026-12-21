import numpy as np
from numpy.typing import ArrayLike

from kittenlearn import _core
from kittenlearn.exceptions import DataError, ShapeError
from kittenlearn.utils.validation import _as_numpy


def mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean of the squared errors, averaged uniformly over outputs.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)

    Returns
    -------
    float
    """
    return _core.mean_squared_error(*_targets(y_true, y_pred))


def root_mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Square root of the mean squared error of each output, averaged.

    Parameters are as in ``mean_squared_error``.
    """
    return _core.root_mean_squared_error(*_targets(y_true, y_pred))


def mean_absolute_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean of the absolute errors, averaged uniformly over outputs.

    Parameters are as in ``mean_squared_error``.
    """
    return _core.mean_absolute_error(*_targets(y_true, y_pred))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Coefficient of determination, averaged uniformly over outputs.

    A constant target scores 1 for exact predictions and 0 otherwise. The
    score is negative for predictions worse than the mean.

    Parameters are as in ``mean_squared_error``.

    Raises
    ------
    DataError
        If there are fewer than two samples.
    """
    truth, prediction = _targets(y_true, y_pred)
    if len(truth) < 2:
        raise DataError("r2_score needs at least two samples")
    return _core.r2_score(truth, prediction)


def _targets(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    truth, prediction = _numeric(y_true, "y_true"), _numeric(y_pred, "y_pred")
    if truth.shape != prediction.shape:
        raise ShapeError(
            f"y_true and y_pred must have the same shape, got {truth.shape} and "
            f"{prediction.shape}"
        )
    return truth, prediction


def _numeric(values: ArrayLike, name: str) -> np.ndarray:
    array = _as_numpy(values, name)
    if array.dtype.kind not in "biuf":
        raise DataError(f"{name} must be numeric, got dtype {array.dtype}")
    if array.ndim not in (1, 2) or array.size == 0:
        raise DataError(f"{name} must be a non-empty 1-D or 2-D array")
    if not np.isfinite(array).all():
        raise DataError(f"{name} must hold finite numbers")
    return array.reshape(len(array), -1).astype(np.float64)
