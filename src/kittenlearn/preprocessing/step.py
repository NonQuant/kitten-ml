import os
from typing import Any

import numpy as np

from kittenlearn.base import BaseEstimator, TransformerMixin
from kittenlearn.datasets import Split
from kittenlearn.exceptions import (
    DataError,
    DataLeakageError,
    FeatureMismatchError,
    ShapeError,
)
from kittenlearn.utils.tabular import as_table, numeric_columns
from kittenlearn.utils.validation import check_is_fitted


class Step(BaseEstimator, TransformerMixin):
    """Input handling shared by the preprocessing steps.

    ``fit`` and ``transform`` accept array-likes, DataFrames and ``Split``s.
    Fitting on a validation or test split raises ``DataLeakageError``.
    """

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the fitted step to ``path``; read it with ``kittenlearn.load``."""
        from kittenlearn.persistence import save

        save(self, path)

    def get_feature_names_out(self) -> np.ndarray:
        """Return the names of the columns that ``transform`` produces."""
        check_is_fitted(self)
        return np.array(self.feature_names_in_, dtype=object)

    def _fit_input(self, X: Any) -> tuple[np.ndarray, tuple[str, ...]]:
        if isinstance(X, Split) and X.name != "train":
            raise DataLeakageError(
                f"{type(self).__name__} was asked to fit on the {X.name} split; "
                "fit preprocessing on train only, for example with ds.preprocess"
            )
        table, names, _ = _table(X)
        return table, names

    def _remember_input(self, table: np.ndarray, names: tuple[str, ...]) -> None:
        self.n_features_in_ = table.shape[1]
        self.feature_names_in_ = np.array(names, dtype=object)

    def _transform_input(self, X: Any) -> np.ndarray:
        check_is_fitted(self)
        table, names, named = _table(X)
        if table.shape[1] != self.n_features_in_:
            raise ShapeError(
                f"{type(self).__name__} was fitted on {self.n_features_in_} "
                f"columns but X has {table.shape[1]}"
            )
        expected = tuple(self.feature_names_in_)
        if named and names != expected:
            order = " in a different order" if set(names) == set(expected) else ""
            raise FeatureMismatchError(
                f"X has columns {list(names)}{order}, but "
                f"{type(self).__name__} was fitted on {list(expected)}"
            )
        return table

    def _numeric(self, table: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
        if table.dtype != object:
            return table
        text = [name for name, ok in zip(names, numeric_columns(table)) if not ok]
        if text:
            raise DataError(
                f"{type(self).__name__} needs numeric columns, but {text} hold "
                f"text; put OneHotEncoder before {type(self).__name__}"
            )
        return table.astype(np.float32)


def _table(X: Any) -> tuple[np.ndarray, tuple[str, ...], bool]:
    if isinstance(X, Split):
        return X.X, X.feature_names, True
    table = as_table(X)
    columns = getattr(X, "columns", None)
    if columns is not None:
        return table, tuple(str(column) for column in columns), True
    return table, tuple(f"x{index}" for index in range(table.shape[1])), False
