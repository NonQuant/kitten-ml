from collections.abc import Sequence
from typing import Any, Self

import numpy as np

from kittenlearn.exceptions import DataError, NaNError
from kittenlearn.preprocessing.step import Step
from kittenlearn.utils.tabular import is_missing, numeric_columns
from kittenlearn.utils.validation import check_is_fitted


class OneHotEncoder(Step):
    """Replace categorical columns with one indicator column per category.

    Encoded columns are replaced in place by their indicators, named
    ``column=value``; other columns pass through and must be numeric.

    Parameters
    ----------
    columns : sequence of str or int, default=None
        Columns to encode, by name or position. ``None`` encodes every column
        that holds text.
    handle_unknown : {"error", "ignore"}, default="error"
        What to do with a category not seen at ``fit``: raise, or encode it as
        all zeros.

    Attributes
    ----------
    columns_ : list of int
        Positions of the encoded columns.
    categories_ : list of ndarray
        Sorted categories of each encoded column, fixed at ``fit``.
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def __init__(
        self,
        columns: Sequence[str | int] | None = None,
        handle_unknown: str = "error",
    ) -> None:
        self.columns = columns
        self.handle_unknown = handle_unknown

    def fit(self, X: Any, y: Any = None) -> Self:
        """Learn the categories of the encoded columns.

        Parameters
        ----------
        X : array-like, DataFrame or Split
            Training rows; a validation or test split is refused.
        y : ignored

        Raises
        ------
        NaNError
            If an encoded column has missing values.
        """
        if self.handle_unknown not in ("error", "ignore"):
            raise ValueError(
                "handle_unknown must be 'error' or 'ignore', got "
                f"{self.handle_unknown!r}"
            )
        table, names = self._fit_input(X)
        positions = self._positions(table, names)
        categories = [_categories(table[:, j], names[j]) for j in positions]
        self.columns_ = positions
        self.categories_ = categories
        self._remember_input(table, names)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Encode ``X``.

        Returns
        -------
        ndarray of float32

        Raises
        ------
        DataError
            If an encoded column holds an unseen category and
            ``handle_unknown="error"``, or a column left alone holds text.
        """
        table = self._transform_input(X)
        names = tuple(self.feature_names_in_)
        encoded = dict(zip(self.columns_, self.categories_))
        blocks = [
            self._indicators(table[:, j], names[j], encoded[j])
            if j in encoded
            else self._passthrough(table[:, j : j + 1], names[j])
            for j in range(table.shape[1])
        ]
        return np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)

    def get_feature_names_out(self) -> np.ndarray:
        """Return the output column names, ``column=value`` for indicators."""
        check_is_fitted(self)
        encoded = dict(zip(self.columns_, self.categories_))
        names = []
        for j, name in enumerate(self.feature_names_in_):
            if j in encoded:
                names.extend(f"{name}={value}" for value in encoded[j])
            else:
                names.append(name)
        return np.array(names, dtype=object)

    def _positions(self, table: np.ndarray, names: tuple[str, ...]) -> list[int]:
        if self.columns is None:
            return [j for j, ok in enumerate(numeric_columns(table)) if not ok]
        positions = []
        for column in self.columns:
            if isinstance(column, str) and column in names:
                positions.append(names.index(column))
            elif isinstance(column, int) and 0 <= column < len(names):
                positions.append(column)
            else:
                raise DataError(
                    f"columns contains {column!r}, which is not a column; columns "
                    f"are {list(names)}"
                )
        if len(set(positions)) != len(positions):
            raise DataError(f"columns lists a column twice: {list(self.columns)}")
        return sorted(positions)

    def _indicators(
        self, values: np.ndarray, name: str, categories: np.ndarray
    ) -> np.ndarray:
        index = {category: k for k, category in enumerate(categories)}
        result = np.zeros((len(values), len(categories)), dtype=np.float32)
        for row, value in enumerate(values):
            if is_missing(value):
                raise NaNError(_missing_message(name))
            k = index.get(value)
            if k is not None:
                result[row, k] = 1
            elif self.handle_unknown == "error":
                raise DataError(
                    f"column {name!r} has category {value!r}, which was not seen "
                    f"at fit; known categories are {categories.tolist()}. Pass "
                    "handle_unknown='ignore' to encode it as all zeros"
                )
        return result

    def _passthrough(self, column: np.ndarray, name: str) -> np.ndarray:
        if not numeric_columns(column)[0]:
            raise DataError(
                f"column {name!r} holds text but is not encoded; add it to columns"
            )
        return column.astype(np.float32)


def _categories(values: np.ndarray, name: str) -> np.ndarray:
    if any(is_missing(value) for value in values):
        raise NaNError(_missing_message(name))
    unique = set(values.tolist())
    try:
        ordered = sorted(unique)
    except TypeError:
        ordered = sorted(unique, key=repr)
    categories = np.empty(len(ordered), dtype=object)
    categories[:] = ordered
    return categories


def _missing_message(name: str) -> str:
    return (
        f"column {name!r} has missing values; put "
        "SimpleImputer(strategy='most_frequent') before OneHotEncoder"
    )
