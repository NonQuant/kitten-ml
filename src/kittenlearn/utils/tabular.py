import numbers

import numpy as np
from numpy.typing import ArrayLike

from kittenlearn.exceptions import DataError
from kittenlearn.utils.validation import _as_numpy, check_array


def is_missing(value: object) -> bool:
    # pandas.NA cannot be compared, so it is recognised by its type name.
    return (
        value is None
        or type(value).__name__ == "NAType"
        or (isinstance(value, float) and np.isnan(value))
    )


def is_number(value: object) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, str)


def normalize_missing(array: np.ndarray) -> np.ndarray:
    """Replace None and pandas.NA in an object array with NaN, in place."""
    for index, value in np.ndenumerate(array):
        if is_missing(value):
            array[index] = np.nan
    return array


def numeric_columns(array: np.ndarray) -> list[bool]:
    """Tell for each column of a 2-D array whether it holds only numbers or NaN."""
    if array.dtype != object:
        return [array.dtype.kind in "biuf"] * array.shape[1]
    return [all(is_number(value) for value in column) for column in array.T]


def as_table(X: ArrayLike) -> np.ndarray:
    """Copy 2-D input into a float32 array, or an object array if it holds text."""
    array = _as_array(X)
    if array.dtype.kind in "biuf":
        return check_array(array, copy=True)
    if array.dtype.kind not in "USO":
        raise DataError(f"X must be numeric or text, got dtype {array.dtype}")
    if array.ndim != 2 or array.size == 0:
        raise DataError(f"X must be a non-empty 2-D table, got shape {array.shape}")
    table = normalize_missing(array.astype(object))
    if all(numeric_columns(table)):
        return check_array(table.astype(np.float64))
    return table


def _as_array(X: ArrayLike) -> np.ndarray:
    array = _as_numpy(X, "X")
    if isinstance(X, (list, tuple)) and array.dtype.kind in "US":
        # Building the array from text would turn numbers into strings.
        array = np.array(X, dtype=object)
    return array
