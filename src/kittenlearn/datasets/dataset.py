from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kittenlearn.datasets.split import Split
from kittenlearn.exceptions import DataError, ShapeError, SplitError
from kittenlearn.utils.tabular import normalize_missing, numeric_columns
from kittenlearn.utils.validation import _check_target, check_array


class Dataset:
    """Features and target in one place, split and preprocessed without leakage.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        NumPy array, nested list, pandas DataFrame or torch tensor. It is
        copied, so later edits to the caller's array never reach the dataset.
        Numeric data becomes float32; data with string columns is kept as an
        object array until ``OneHotEncoder`` has run.
    y : array-like of shape (n_samples,), default=None
        Labels or a numeric target; ``None`` for unsupervised use.
    task : {"binary", "multiclass", "regression", "unsupervised"}, default=None
        Inferred from ``y`` when omitted.
    feature_names : sequence of str, default=None
        Defaults to the DataFrame columns, or ``x0, x1, ...``.
    allow_nan : bool, default=False
        Let models that support missing values train on them.

    Raises
    ------
    DataError
        If ``X`` or ``y`` is malformed.
    ShapeError
        If ``X``, ``y`` and ``feature_names`` disagree in size.
    """

    def __init__(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        *,
        task: str | None = None,
        feature_names: Sequence[str] | None = None,
        allow_nan: bool = False,
    ) -> None:
        features = _features(X)
        names = _feature_names(feature_names, X, features.shape[1])
        target = None if y is None else _target(y, len(features))
        self._task = task
        self._allow_nan = bool(allow_nan)
        self._preprocessing: tuple[Any, ...] = ()
        self._splits = {
            "train": Split(features, target, feature_names=names, name="train")
        }

    @property
    def task(self) -> str | None:
        return self._task

    @property
    def allow_nan(self) -> bool:
        return self._allow_nan

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.train.feature_names

    @property
    def n_samples(self) -> int:
        return sum(len(split) for split in self._splits.values())

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def is_split(self) -> bool:
        return "test" in self._splits

    @property
    def preprocessing(self) -> tuple[Any, ...]:
        return self._preprocessing

    @property
    def train(self) -> Split:
        return self._splits["train"]

    @property
    def val(self) -> Split:
        return self._get_split("val")

    @property
    def test(self) -> Split:
        return self._get_split("test")

    def _get_split(self, name: str) -> Split:
        if not self.is_split:
            raise SplitError(
                f"the dataset is not split, so it has no {name} split; "
                "call ds = ds.split() first"
            )
        if name not in self._splits:
            raise SplitError(
                f"the dataset was split with val=0, so it has no {name} split"
            )
        return self._splits[name]


def _features(X: ArrayLike) -> np.ndarray:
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
    try:
        array = np.asarray(X)
        if isinstance(X, (list, tuple)) and array.dtype.kind in "US":
            # Building the array from text would turn numbers into strings.
            array = np.array(X, dtype=object)
    except (TypeError, ValueError) as error:
        raise DataError(f"X must be a rectangular array: {error}") from error
    return array


def _feature_names(
    names: Sequence[str] | None, X: ArrayLike, n_features: int
) -> tuple[str, ...]:
    if names is None:
        columns = getattr(X, "columns", None)
        if columns is None:
            return tuple(f"x{index}" for index in range(n_features))
        names = [str(column) for column in columns]
    names = tuple(names)
    if len(names) != n_features:
        raise ShapeError(
            f"feature_names has {len(names)} names but X has {n_features} columns"
        )
    if not all(isinstance(name, str) for name in names):
        raise DataError("feature_names must be strings")
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise DataError(f"feature_names must be unique, got duplicates {duplicates}")
    return names


def _target(y: ArrayLike, n_samples: int) -> np.ndarray:
    try:
        target = np.array(y, copy=True)
    except (TypeError, ValueError) as error:
        raise DataError(f"y must be a 1-D array: {error}") from error
    _check_target(target)
    if len(target) != n_samples:
        raise ShapeError(
            f"X and y must have the same number of rows, got {n_samples} "
            f"and {len(target)}"
        )
    return target
