import copy
import os
import warnings
from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from kittenlearn import _core
from kittenlearn.datasets.split import Split
from kittenlearn.exceptions import (
    DataError,
    DuplicateRowsWarning,
    ShapeError,
    SplitError,
    TaskMismatchError,
)
from kittenlearn.utils.tabular import as_table, is_number, numeric_columns
from kittenlearn.utils.validation import _as_numpy, _check_target

TASKS = ("binary", "multiclass", "regression", "unsupervised")
MAX_INTEGER_CLASSES = 20
MAX_AMBIGUOUS_FLOAT_VALUES = 10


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
        features = as_table(X)
        names = _feature_names(feature_names, X, features.shape[1])
        target = None if y is None else _target(y, len(features))
        self._task = _resolve_task(task, target)
        self._classes = None
        y_encoded = None
        if self._task in ("binary", "multiclass"):
            self._classes, y_encoded = _encode(target)
        elif self._task == "regression":
            target = target.astype(np.float32)
        self._allow_nan = bool(allow_nan)
        self._preprocessing: tuple[Any, ...] = ()
        self._splits = {
            "train": Split(
                features,
                target,
                y_encoded=y_encoded,
                feature_names=names,
                name="train",
            )
        }

    @classmethod
    def from_pandas(
        cls,
        df: Any,
        target: str,
        *,
        task: str | None = None,
        allow_nan: bool = False,
    ) -> Self:
        """Build a dataset from a DataFrame, keeping its column names.

        Parameters
        ----------
        df : pandas.DataFrame
        target : str
            Name of the target column; every other column is a feature.
        task, allow_nan
            As in ``Dataset``.

        Raises
        ------
        DataError
            If ``df`` is not a DataFrame or has no column ``target``.
        """
        columns = getattr(df, "columns", None)
        if columns is None:
            raise DataError(f"df must be a pandas DataFrame, got {type(df).__name__}")
        if target not in columns:
            raise DataError(
                f"target {target!r} is not a column; columns are {list(columns)}"
            )
        return cls(
            df.drop(columns=[target]),
            df[target].to_numpy(),
            task=task,
            allow_nan=allow_nan,
        )

    @classmethod
    def from_csv(
        cls,
        path: str | os.PathLike[str],
        target: str,
        *,
        task: str | None = None,
        allow_nan: bool = False,
        **read_csv_options: Any,
    ) -> Self:
        """Read a CSV file with ``pandas.read_csv`` and build a dataset.

        Parameters
        ----------
        path : str or path-like
        target : str
            Name of the target column.
        task, allow_nan
            As in ``Dataset``.
        **read_csv_options
            Passed to ``pandas.read_csv``.

        Raises
        ------
        ImportError
            If pandas is not installed.
        """
        try:
            import pandas as pd
        except ImportError as error:
            raise ImportError(
                "Dataset.from_csv needs pandas; install it with "
                "pip install 'kitten-learn[pandas]'"
            ) from error
        frame = pd.read_csv(path, **read_csv_options)
        return cls.from_pandas(frame, target, task=task, allow_nan=allow_nan)

    @property
    def task(self) -> str:
        return self._task

    @property
    def classes_(self) -> np.ndarray:
        if self._classes is None:
            raise AttributeError(
                f"a {self._task} dataset has no classes_; it exists for "
                "classification only"
            )
        return self._classes

    @property
    def n_outputs(self) -> int:
        if self._task == "unsupervised":
            raise TaskMismatchError("an unsupervised dataset has no outputs")
        return 1 if self._classes is None else len(self._classes)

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

    def decode(self, indices: ArrayLike) -> np.ndarray:
        """Map class indices back to the original labels.

        Parameters
        ----------
        indices : array-like of int
            Values in ``0 .. n_outputs - 1``.

        Returns
        -------
        ndarray
            Labels from ``classes_``.
        """
        codes = np.asarray(indices)
        if codes.dtype.kind not in "iu":
            raise DataError(f"indices must be integers, got dtype {codes.dtype}")
        if codes.size and (codes.min() < 0 or codes.max() >= len(self.classes_)):
            raise DataError(
                f"indices must be in [0, {len(self.classes_)}), got values from "
                f"{codes.min()} to {codes.max()}"
            )
        return self.classes_[codes]

    def split(
        self,
        test: float = 0.2,
        val: float = 0.1,
        stratify: bool | None = None,
        seed: int = 0,
    ) -> Self:
        """Return a new dataset split into train, validation and test rows.

        Parameters
        ----------
        test : float, default=0.2
            Fraction of all rows held out for testing, rounded up.
        val : float, default=0.1
            Fraction of all rows held out for validation, rounded up; 0 turns
            validation off.
        stratify : bool, default=None
            Keep class proportions in every split. ``None`` means stratified for
            classification and plain otherwise.
        seed : int, default=0

        Raises
        ------
        SplitError
            If the dataset is already split or a split would be empty.
        """
        if self.is_split:
            raise SplitError(
                "the dataset is already split; call split on the original, "
                "unsplit dataset to change the fractions"
            )
        _check_fraction("test", test, low_open=True)
        _check_fraction("val", val, low_open=False)
        if stratify is None:
            stratify = self._classes is not None
        if stratify and self._classes is None:
            raise TaskMismatchError(
                f"stratify=True needs a classification dataset, not {self._task}"
            )
        if stratify:
            self._check_class_sizes(needed=3 if val > 0 else 2)
        try:
            parts = (
                _core.stratified_split_indices(
                    self.train.y_encoded, len(self._classes), test, val, seed
                )
                if stratify
                else _core.split_indices(len(self.train), test, val, seed)
            )
        except ValueError as error:
            raise SplitError(f"cannot split {len(self.train)} rows: {error}") from error
        result = self._with_splits(dict(zip(("train", "val", "test"), parts)))
        result._check_every_split_has_every_class()
        result._warn_about_duplicate_rows()
        return result

    def _warn_about_duplicate_rows(self) -> None:
        train_rows = {_row_key(row) for row in self.train.X}
        reports, total = [], 0
        for name in ("test", "val"):
            if name not in self._splits:
                continue
            count = sum(_row_key(row) in train_rows for row in self._splits[name].X)
            if count:
                reports.append(f"{count} {name} row{'s' * (count != 1)}")
                total += count
        if reports:
            verb = "appears" if total == 1 else "appear"
            warnings.warn(
                f"{' and '.join(reports)} also {verb} in train, so scores on them "
                "reward memorising; drop duplicate rows before splitting",
                DuplicateRowsWarning,
                stacklevel=3,
            )

    def _check_class_sizes(self, needed: int) -> None:
        counts = np.bincount(self.train.y_encoded, minlength=len(self._classes))
        for label, count in zip(self._classes.tolist(), counts):
            if count < needed:
                splits = "train, val and test" if needed == 3 else "train and test"
                raise SplitError(
                    f"class {label!r} has {count} rows but needs at least {needed} "
                    f"to appear in {splits}; collect more rows or merge it with "
                    "another class"
                )

    def _check_every_split_has_every_class(self) -> None:
        if self._classes is None:
            return
        for split in self._splits.values():
            missing = np.setdiff1d(np.arange(len(self._classes)), split.y_encoded)
            if len(missing):
                labels = self._classes[missing].tolist()
                raise SplitError(
                    f"the {split.name} split has no rows of class {labels}; use "
                    "stratify=True or a different seed"
                )

    def preprocess(self, *steps: Any) -> Self:
        """Return a new dataset transformed by steps fitted on train only.

        Each step is copied, fitted on the training rows, and then used to
        transform train, validation and test. The fitted copies are kept on
        ``preprocessing``; the steps passed in are not changed.

        Parameters
        ----------
        *steps : preprocessing steps
            Applied in order, for example ``SimpleImputer()``,
            ``OneHotEncoder()``, ``StandardScaler()``.

        Raises
        ------
        SplitError
            If the dataset is not split.
        DataError
            If text columns remain after the last step.
        """
        if not self.is_split:
            raise SplitError(
                "preprocess needs a split dataset, so that the steps are fitted on "
                "train only; call ds = ds.split() first"
            )
        if not steps:
            raise ValueError("preprocess needs at least one step")
        splits, fitted = dict(self._splits), []
        for step in steps:
            step = _fresh_copy(step)
            step.fit(splits["train"])
            names = tuple(str(name) for name in step.get_feature_names_out())
            splits = {
                name: Split(
                    step.transform(split),
                    split.y,
                    y_encoded=split.y_encoded,
                    feature_names=names,
                    name=name,
                )
                for name, split in splits.items()
            }
            fitted.append(step)
        _check_numeric(splits["train"])
        result = copy.copy(self)
        result._splits = splits
        result._preprocessing = self._preprocessing + tuple(fitted)
        return result

    def __repr__(self) -> str:
        features = str(self.n_features)
        if self._preprocessing:
            features = f"{self._preprocessing[0].n_features_in_} -> {features}"
        lines = [
            f"Dataset(task={self._task!r}, rows={self.n_samples}, features={features})"
        ]
        if self._classes is not None:
            lines.append(f"  classes: {_short_list(self._classes.tolist())}")
        splits = ", ".join(
            f"{name}={len(split)}" for name, split in self._splits.items()
        )
        lines.append(f"  splits: {splits if self.is_split else 'none, call split()'}")
        steps = " -> ".join(repr(step) for step in self._preprocessing)
        lines.append(f"  preprocessing: {steps or 'none'}")
        return "\n".join(lines)

    def _with_splits(self, indices: dict[str, np.ndarray]) -> Self:
        rows = self.train
        result = copy.copy(self)
        result._splits = {
            name: rows._take(part, name)
            for name, part in indices.items()
            if len(part) or name != "val"
        }
        return result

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
    target = np.array(_as_numpy(y, "y"), copy=True)
    _check_target(target)
    if len(target) != n_samples:
        raise ShapeError(
            f"X and y must have the same number of rows, got {n_samples} "
            f"and {len(target)}"
        )
    return target


def _short_list(values: list[Any], limit: int = 10) -> str:
    if len(values) <= limit:
        return repr(values)
    shown = ", ".join(repr(value) for value in values[:limit])
    return f"[{shown}, ... {len(values) - limit} more]"


def _fresh_copy(step: Any) -> Any:
    required = ("fit", "transform", "get_feature_names_out", "clone")
    if not all(callable(getattr(step, method, None)) for method in required):
        raise TypeError(
            f"preprocess steps need fit, transform, get_feature_names_out and "
            f"clone methods, got {type(step).__name__}"
        )
    return step.clone()


def _check_numeric(split: Split) -> None:
    if split.X.dtype != object:
        return
    text = [
        name
        for name, numeric in zip(split.feature_names, numeric_columns(split.X))
        if not numeric
    ]
    raise DataError(
        f"after preprocessing, columns {text} still hold text; add OneHotEncoder() "
        "to the steps"
    )


def _row_key(row: np.ndarray) -> bytes | str:
    return repr(row.tolist()) if row.dtype == object else row.tobytes()


def _check_fraction(name: str, value: float, *, low_open: bool) -> None:
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not (numeric and (value > 0 if low_open else value >= 0) and value < 1):
        interval = "(0, 1)" if low_open else "[0, 1)"
        raise ValueError(f"{name} must be a fraction in {interval}, got {value!r}")


def _resolve_task(task: str | None, target: np.ndarray | None) -> str:
    if task is not None and task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    if target is None:
        if task not in (None, "unsupervised"):
            raise TaskMismatchError(f"task={task!r} needs a target y")
        return "unsupervised"
    if task == "unsupervised":
        raise TaskMismatchError("task='unsupervised' takes no y; leave y out")
    resolved = task or _infer_task(target)
    _check_task(resolved, target)
    return resolved


def _infer_task(target: np.ndarray) -> str:
    values = _as_numbers(target)
    if values.dtype.kind in "OUSb":
        return _classification_task(values)
    n_distinct = len(np.unique(values))
    if values.dtype.kind in "iu":
        if n_distinct <= MAX_INTEGER_CLASSES:
            return _classification_task(values)
        raise TaskMismatchError(
            f"y holds {n_distinct} distinct integers, which could be class labels "
            "or a numeric target; pass task='multiclass' or task='regression'"
        )
    if n_distinct <= MAX_AMBIGUOUS_FLOAT_VALUES:
        raise TaskMismatchError(
            f"y holds only {n_distinct} distinct float values, which could be class "
            "labels or a numeric target; pass task='binary', 'multiclass' or "
            "'regression'"
        )
    return "regression"


def _as_numbers(target: np.ndarray) -> np.ndarray:
    if target.dtype == object and all(is_number(value) for value in target):
        return np.array(target.tolist())
    return target


def _classification_task(target: np.ndarray) -> str:
    return "binary" if len(_encode(target)[0]) == 2 else "multiclass"


def _check_task(task: str, target: np.ndarray) -> None:
    if task == "regression":
        if _as_numbers(target).dtype.kind not in "iuf":
            raise TaskMismatchError(
                f"task='regression' needs a numeric y, got dtype {target.dtype}"
            )
        return
    n_classes = len(_encode(target)[0])
    if task == "binary" and n_classes != 2:
        raise TaskMismatchError(
            f"task='binary' needs exactly 2 classes, got {n_classes}"
        )
    if task == "multiclass" and n_classes < 3:
        raise TaskMismatchError(
            f"task='multiclass' needs at least 3 classes, got {n_classes}; "
            "use task='binary' for two"
        )


def _encode(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        classes, codes = np.unique(target, return_inverse=True)
    except TypeError as error:
        raise DataError(
            f"class labels must be of one comparable type: {error}"
        ) from error
    if len(classes) < 2:
        raise DataError(
            f"y holds a single class {classes.tolist()[0]!r}; need at least 2"
        )
    return classes, codes.astype(np.int32).reshape(-1)
