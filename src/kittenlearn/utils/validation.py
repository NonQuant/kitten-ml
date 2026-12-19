import numpy as np
from numpy.typing import ArrayLike, NDArray

from kittenlearn.exceptions import DataError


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
        )
    if array.size == 0:
        raise DataError(f"{name} must not be empty, got shape {array.shape}")
