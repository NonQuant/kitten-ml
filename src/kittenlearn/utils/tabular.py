import numbers

import numpy as np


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
