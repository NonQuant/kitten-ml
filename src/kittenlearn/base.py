"""Base classes shared by every model and preprocessing step."""

import copy
import inspect
from dataclasses import dataclass
from typing import Any, Self

import numpy as np

from kittenlearn.datasets import Dataset, Split
from kittenlearn.exceptions import (
    DataError,
    FeatureMismatchError,
    NaNError,
    NaNNotSupportedError,
    ShapeError,
    SplitError,
    TaskMismatchError,
)
from kittenlearn.utils.tabular import as_table
from kittenlearn.utils.validation import check_array, check_is_fitted


class BaseEstimator:
    """Parameter handling shared by all models and preprocessing steps.

    Subclasses list every parameter as a keyword of ``__init__`` and store it
    unchanged under the same name; fitted state goes in attributes ending in
    ``_``.
    """

    @classmethod
    def _param_names(cls) -> list[str]:
        signature = inspect.signature(cls.__init__)
        return sorted(
            name
            for name, parameter in signature.parameters.items()
            if name != "self"
            and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the constructor parameters.

        Parameters
        ----------
        deep : bool, default=True
            Also return the parameters of nested estimators as
            ``name__parameter``.
        """
        params = {}
        for name in self._param_names():
            value = getattr(self, name)
            params[name] = value
            if deep and isinstance(value, BaseEstimator):
                for key, nested in value.get_params(deep=True).items():
                    params[f"{name}__{key}"] = nested
        return params

    def set_params(self, **params: Any) -> Self:
        """Set constructor parameters, including ``name__parameter`` keys.

        Raises
        ------
        ValueError
            If a name is not a parameter of this estimator.
        """
        valid = self._param_names()
        nested: dict[str, dict[str, Any]] = {}
        for key, value in params.items():
            name, _, rest = key.partition("__")
            if name not in valid:
                raise ValueError(
                    f"{type(self).__name__} has no parameter {name!r}; "
                    f"valid parameters are {valid}"
                )
            if rest:
                nested.setdefault(name, {})[rest] = value
            else:
                setattr(self, name, value)
        for name, values in nested.items():
            getattr(self, name).set_params(**values)
        return self

    def clone(self) -> Self:
        """Return an unfitted copy with the same parameters."""
        params = {
            name: value.clone()
            if isinstance(value, BaseEstimator)
            else copy.deepcopy(value)
            for name, value in self.get_params(deep=False).items()
        }
        return type(self)(**params)

    def __repr__(self) -> str:
        defaults = inspect.signature(type(self).__init__).parameters
        changed = [
            f"{name}={value!r}"
            for name, value in self.get_params(deep=False).items()
            if not _same(value, defaults[name].default)
        ]
        return f"{type(self).__name__}({', '.join(changed)})"


def _same(value: Any, default: Any) -> bool:
    if value is default:
        return True
    try:
        return type(value) is type(default) and bool(value == default)
    except (TypeError, ValueError):
        return False


class ClassifierMixin:
    """Marks a model that predicts class labels."""

    _estimator_type = "classifier"


class RegressorMixin:
    """Marks a model that predicts numeric targets."""

    _estimator_type = "regressor"


class TransformerMixin:
    """Adds ``fit_transform`` to a preprocessing step."""

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        """Fit on ``X`` and return ``X`` transformed."""
        return self.fit(X, y).transform(X)


class ClusterMixin:
    """Adds ``fit_predict`` to a clustering model."""

    _estimator_type = "clusterer"

    def fit_predict(self, X: Any, y: Any = None) -> Any:
        """Fit on ``X`` and return the cluster label of each row."""
        return self.fit(X, y).labels_


@dataclass(frozen=True)
class TrainingData:
    """What a model trains on, resolved from a ``Dataset`` or ``(X, y)``."""

    X: np.ndarray
    y: np.ndarray | None
    val: Split | None
    task: str


class Model(BaseEstimator):
    """Input handling shared by every model.

    ``fit`` takes a ``Dataset`` or array-likes ``(X, y)``. A model trains on the
    training split only; a model that sets ``_uses_val`` also receives the
    validation split. The test split is never read.
    """

    supports_nan = False
    _uses_val = False

    def _fit_input(self, X: Any, y: Any = None) -> TrainingData:
        dataset = self._as_dataset(X, y)
        self._check_task(dataset.task)
        train = dataset.train
        features = self._training_features(train, dataset.allow_nan)
        val = None
        if self._uses_val and _has_val(dataset):
            val = dataset.val
            self._training_features(val, dataset.allow_nan)
        self.n_features_in_ = features.shape[1]
        self.feature_names_in_ = np.array(train.feature_names, dtype=object)
        self.preprocessing_ = dataset.preprocessing
        if _kind(self) == "classifier":
            self.classes_ = dataset.classes_
        self._allow_nan = dataset.allow_nan
        self._train_fingerprint = train.fingerprint
        targets = None if self._is_unsupervised() else train.y_encoded
        return TrainingData(features, targets, val, dataset.task)

    def _as_dataset(self, X: Any, y: Any) -> Dataset:
        if isinstance(X, Dataset):
            if y is not None:
                raise DataError(
                    "y must be None when X is a Dataset, which holds its own target"
                )
            return X
        if isinstance(X, Split):
            raise DataError(
                f"fit takes the Dataset, not its {X.name} split, so that the model "
                f"keeps the preprocessing; call {type(self).__name__}().fit(ds)"
            )
        if self._is_unsupervised():
            return Dataset(X)
        if y is None:
            raise DataError(
                f"{type(self).__name__}.fit needs y with X, or a Dataset holding both"
            )
        return Dataset(X, y, task=self._raw_task(y))

    def _raw_task(self, y: Any) -> str:
        if _kind(self) == "regressor":
            return "regression"
        try:
            n_classes = len(np.unique(np.asarray(y)))
        except TypeError:
            n_classes = 0  # Dataset reports labels of mixed types.
        return "binary" if n_classes == 2 else "multiclass"

    def _check_task(self, task: str) -> None:
        kind = _kind(self)
        expected = {
            "classifier": ("binary", "multiclass"),
            "regressor": ("regression",),
        }.get(kind)
        if expected is None or task in expected:
            return
        other = "regressor" if kind == "classifier" else "classifier"
        raise TaskMismatchError(
            f"{type(self).__name__} is a {kind} but the dataset task is {task!r}; "
            f"use a {other}, or build the Dataset with the right task="
        )

    def _training_features(self, split: Split, allow_nan: bool) -> np.ndarray:
        if split.X.dtype == object:
            raise DataError(
                f"the {split.name} split has text columns; encode them with "
                "ds.preprocess(OneHotEncoder())"
            )
        self._check_nan(split.X, split.feature_names, allow_nan)
        return split.X

    def _check_nan(
        self, X: np.ndarray, names: tuple[str, ...], allow_nan: bool
    ) -> None:
        missing = np.flatnonzero(np.isnan(X).any(axis=0))
        if not len(missing):
            return
        column = names[missing[0]]
        if not allow_nan:
            raise NaNError(
                f"column {column!r} has missing values; fill them with "
                "SimpleImputer in ds.preprocess(...), or build the Dataset with "
                "allow_nan=True for a model that supports them"
            )
        if not self.supports_nan:
            raise NaNNotSupportedError(
                f"{type(self).__name__} cannot handle missing values (column "
                f"{column!r}); fill them with SimpleImputer, or use a model that "
                "supports them, such as a decision tree or nearest neighbours"
            )

    def _predict_input(self, X: Any) -> np.ndarray:
        check_is_fitted(self)
        if isinstance(X, Dataset):
            raise DataError(
                "predict takes rows, not a whole Dataset; pass one of its splits, "
                "such as ds.test"
            )
        if isinstance(X, Split):
            features, names, named = X.X, X.feature_names, True
        else:
            features, names, named = self._preprocess(X)
        self._check_columns(features, names, named)
        if features.dtype == object:
            raise DataError(
                "X has text columns; encode them with OneHotEncoder in "
                "ds.preprocess(...) before fitting"
            )
        features = check_array(features)
        self._check_nan(features, names, self._allow_nan)
        return features

    def _preprocess(self, X: Any) -> tuple[np.ndarray, tuple[str, ...], bool]:
        if not self.preprocessing_:
            columns = getattr(X, "columns", None)
            table = as_table(X)
            if columns is None:
                return table, tuple(f"x{i}" for i in range(table.shape[1])), False
            return table, tuple(str(column) for column in columns), True
        values = X
        for step in self.preprocessing_:
            values = step.transform(values)
        names = self.preprocessing_[-1].get_feature_names_out()
        return values, tuple(str(name) for name in names), True

    def _check_columns(
        self, features: np.ndarray, names: tuple[str, ...], named: bool
    ) -> None:
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ShapeError(
                f"{type(self).__name__} was fitted on {self.n_features_in_} "
                f"columns but X has shape {features.shape}"
            )
        expected = tuple(self.feature_names_in_)
        if named and names != expected:
            order = " in a different order" if set(names) == set(expected) else ""
            raise FeatureMismatchError(
                f"X has columns {list(names)}{order}, but {type(self).__name__} "
                f"was fitted on {list(expected)}"
            )

    def _is_unsupervised(self) -> bool:
        return _kind(self) not in ("classifier", "regressor")


def _kind(model: Model) -> str | None:
    return getattr(model, "_estimator_type", None)


def _has_val(dataset: Dataset) -> bool:
    try:
        dataset.val
    except SplitError:
        return False
    return True
