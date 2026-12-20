from collections import Counter
from typing import Any, Self

import numpy as np

from kittenlearn import _core
from kittenlearn.exceptions import DataError
from kittenlearn.preprocessing.step import Step
from kittenlearn.utils.tabular import as_table, is_missing, is_number, numeric_columns

STRATEGIES = ("mean", "median", "most_frequent", "constant")
KERNELS = {
    "mean": _core.nan_mean,
    "median": _core.nan_median,
    "most_frequent": _core.nan_most_frequent,
}


class SimpleImputer(Step):
    """Fill missing values with a per-column statistic of the training rows.

    ``mean`` and ``median`` apply to numeric columns; a text column under these
    strategies must not have missing values. ``most_frequent`` breaks ties
    toward the smallest value, as scikit-learn does.

    Parameters
    ----------
    strategy : {"mean", "median", "most_frequent", "constant"}, default="mean"
    fill_value : number or str, default=None
        Value for ``strategy="constant"``; defaults to 0 for numeric columns and
        ``"missing_value"`` for text columns.

    Attributes
    ----------
    statistics_ : ndarray of shape (n_features,)
        Fill value per column; ``None`` for a text column that cannot be filled.
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def __init__(self, strategy: str = "mean", fill_value: Any = None) -> None:
        self.strategy = strategy
        self.fill_value = fill_value

    def fit(self, X: Any, y: Any = None) -> Self:
        """Compute the fill value of every column.

        Parameters
        ----------
        X : array-like, DataFrame or Split
            Training rows; a validation or test split is refused.
        y : ignored

        Raises
        ------
        DataError
            If a column has no value at all, or a text column with missing values
            cannot be filled by the strategy.
        """
        if self.strategy not in STRATEGIES:
            raise ValueError(
                f"strategy must be one of {STRATEGIES}, got {self.strategy!r}"
            )
        table, names = self._fit_input(X)
        _check_no_empty_column(table, names)
        if table.dtype == object:
            self.statistics_ = self._object_statistics(table, names)
        else:
            self.statistics_ = self._numeric_statistics(table)
        self._remember_input(table, names)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Fill the missing values of ``X``.

        Returns
        -------
        ndarray
            float32, or an object array while text columns remain.
        """
        table = self._transform_input(X)
        if table.dtype != object and self.statistics_.dtype != object:
            return _core.fill_nan(table, self.statistics_)
        filled = table.astype(object)
        for column, value in enumerate(self.statistics_):
            missing = [is_missing(cell) for cell in filled[:, column]]
            if not any(missing):
                continue
            if value is None:
                raise DataError(self._cannot_fill(self.feature_names_in_[column]))
            filled[missing, column] = value
        return as_table(filled)

    def _numeric_statistics(self, table: np.ndarray) -> np.ndarray:
        if self.strategy == "constant":
            return np.full(table.shape[1], self._constant(numeric=True), np.float64)
        return KERNELS[self.strategy](table)

    def _object_statistics(
        self, table: np.ndarray, names: tuple[str, ...]
    ) -> np.ndarray:
        statistics = np.empty(table.shape[1], dtype=object)
        for column, numeric in enumerate(numeric_columns(table)):
            values = table[:, column]
            if self.strategy == "constant":
                statistics[column] = self._constant(numeric)
            elif numeric:
                column_values = values.astype(np.float32).reshape(-1, 1)
                statistics[column] = float(KERNELS[self.strategy](column_values)[0])
            elif self.strategy == "most_frequent":
                statistics[column] = _most_frequent(values)
            elif any(is_missing(value) for value in values):
                raise DataError(self._cannot_fill(names[column]))
        return statistics

    def _constant(self, numeric: bool) -> Any:
        if self.fill_value is None:
            return 0.0 if numeric else "missing_value"
        if numeric and not is_number(self.fill_value):
            raise ValueError(
                f"fill_value must be a number for numeric columns, got "
                f"{self.fill_value!r}"
            )
        return self.fill_value

    def _cannot_fill(self, name: str) -> str:
        return (
            f"text column {name!r} has missing values that "
            f"strategy={self.strategy!r} cannot fill; use a SimpleImputer with "
            "strategy='most_frequent' or 'constant' for it"
        )


def _check_no_empty_column(table: np.ndarray, names: tuple[str, ...]) -> None:
    if table.dtype == object:
        empty = [all(is_missing(value) for value in column) for column in table.T]
    else:
        empty = np.isnan(table).all(axis=0).tolist()
    if any(empty):
        columns = [name for name, flag in zip(names, empty) if flag]
        raise DataError(
            f"columns {columns} have no values in the training rows, so there is "
            "nothing to impute from; drop them"
        )


def _most_frequent(values: np.ndarray) -> Any:
    counts = Counter(value for value in values if not is_missing(value))
    best = max(counts.values())
    return min(value for value, count in counts.items() if count == best)
