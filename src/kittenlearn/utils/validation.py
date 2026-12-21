import numpy as np
from numpy.typing import ArrayLike, NDArray

from kittenlearn.exceptions import DataError, NaNError, NotFittedError, ShapeError


def check_array(
    data: ArrayLike, *, name: str = "X", ndim: int = 2, copy: bool = False
) -> NDArray[np.float32]:
    """Convert input to a C-contiguous float32 array.

    A float32 C-contiguous array is returned as it is, unless ``copy`` is set.
    Missing values are kept: each model applies its own policy at ``fit``.

    Parameters
    ----------
    data : array-like
        NumPy array, nested list, pandas object or torch tensor.
    name : str, default="X"
        Argument name used in error messages.
    ndim : int, default=2
        Required number of dimensions.
    copy : bool, default=False
        Guarantee that the result does not share memory with ``data``. Set it
        when the result is stored on an object.

    Returns
    -------
    ndarray of float32

    Raises
    ------
    DataError
        If the input is ragged, non-numeric, empty, of the wrong rank or holds
        infinities.
    """
    array = _as_numpy(data, name)
    _check_layout(array, name, ndim)
    # A list was already turned into a new array, so copying again is wasted.
    needs_copy = copy and not isinstance(data, (list, tuple))
    convert = np.array if needs_copy else np.asarray
    with np.errstate(over="ignore"):
        result = convert(array, dtype=np.float32, order="C")
    if np.isinf(result).any():
        raise DataError(
            f"{name} holds infinity or a value too large for float32; "
            "expected finite numbers or NaN"
        )
    return result


def check_X_y(
    X: ArrayLike, y: ArrayLike, *, copy: bool = False
) -> tuple[NDArray[np.float32], np.ndarray]:
    """Validate features together with their targets.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Features, converted as described in ``check_array``.
    y : array-like of shape (n_samples,)
        Labels or numeric targets. The dtype is kept.
    copy : bool, default=False
        Guarantee that neither result shares memory with the inputs.

    Returns
    -------
    X : ndarray of float32
    y : ndarray

    Raises
    ------
    DataError
        If either input is malformed.
    NaNError
        If ``y`` has missing values.
    ShapeError
        If ``X`` and ``y`` differ in length.
    """
    features = check_array(X, copy=copy)
    target = _as_numpy(y, "y")
    _check_target(target)
    if len(features) != len(target):
        raise ShapeError(
            f"X and y must have the same number of rows, got {len(features)} "
            f"and {len(target)}"
        )
    return features, target.copy() if copy else target


def check_number(
    name: str,
    value: object,
    *,
    integer: bool = False,
    minimum: float | None = None,
    positive: bool = False,
) -> None:
    """Require a finite real (or integer) parameter within bounds.

    Raises
    ------
    ValueError
        Naming the parameter, the value received and what was expected.
    """
    kinds = (int, np.integer) if integer else (int, float, np.integer, np.floating)
    valid = isinstance(value, kinds) and not isinstance(value, bool)
    valid = valid and bool(np.isfinite(value))
    if valid and positive:
        valid = value > 0
    if valid and minimum is not None:
        valid = value >= minimum
    if not valid:
        kind = "an integer" if integer else "a number"
        bound = " > 0" if positive else ""
        if minimum is not None:
            bound += f" >= {minimum}"
        raise ValueError(f"{name} must be {kind}{bound}, got {value!r}")


def check_is_fitted(estimator: object) -> None:
    """Require that ``fit`` has set at least one attribute ending in ``_``.

    Parameters
    ----------
    estimator : object
        Model or preprocessing step.

    Raises
    ------
    NotFittedError
        If there is no fitted attribute.
    """
    if not any(n.endswith("_") and not n.endswith("__") for n in vars(estimator)):
        raise NotFittedError(
            f"{type(estimator).__name__} is not fitted yet; call fit first"
        )


def _check_target(target: np.ndarray) -> None:
    if target.ndim != 1:
        raise DataError(f"y must be 1-D, got {target.ndim}-D with shape {target.shape}")
    if target.size == 0:
        raise DataError("y must not be empty")
    if target.dtype.kind == "f" and np.isinf(target).any():
        raise DataError("y must not contain infinity")
    if _has_missing(target):
        raise NaNError("y has missing values; drop those rows before fitting")


def _has_missing(target: np.ndarray) -> bool:
    if target.dtype.kind == "f":
        return bool(np.isnan(target).any())
    if target.dtype.kind in "mM":
        return bool(np.isnat(target).any())
    if target.dtype.kind != "O":
        return False
    # pandas.NA cannot be compared, so it is recognised by its type name.
    return any(
        v is None
        or type(v).__name__ == "NAType"
        or (isinstance(v, float) and np.isnan(v))
        for v in target
    )


def _as_numpy(data: ArrayLike, name: str) -> np.ndarray:
    try:
        if all(hasattr(data, method) for method in ("detach", "cpu", "numpy")):
            data = data.detach().cpu().numpy()
        return np.asarray(data)
    except (TypeError, ValueError) as error:
        raise DataError(f"{name} must be a rectangular array: {error}") from error


def _check_layout(array: np.ndarray, name: str, ndim: int) -> None:
    if array.dtype.kind not in "biuf":
        raise DataError(f"{name} must be numeric, got dtype {array.dtype}")
    if array.ndim != ndim:
        raise DataError(
            f"{name} must be {ndim}-D, got {array.ndim}-D with shape {array.shape}"
            + _reshape_advice(array, name, ndim)
        )
    if array.size == 0:
        raise DataError(f"{name} must not be empty, got shape {array.shape}")


def _reshape_advice(array: np.ndarray, name: str, ndim: int) -> str:
    if (array.ndim, ndim) != (1, 2):
        return ""
    return (
        f". Reshape with {name}.reshape(-1, 1) for a single feature or "
        f"{name}.reshape(1, -1) for a single sample"
    )
