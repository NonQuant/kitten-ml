"""Base classes shared by every model and preprocessing step."""

import copy
import functools
import inspect
import os
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np

from kittenlearn.datasets import Dataset, Split
from kittenlearn.exceptions import (
    DataError,
    DataLeakageError,
    DivergenceError,
    FeatureMismatchError,
    NaNError,
    NaNNotSupportedError,
    RepeatedTestEvaluationWarning,
    ShapeError,
    SplitError,
    TaskMismatchError,
)
from kittenlearn.metrics import (
    Report,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from kittenlearn.utils.tabular import as_table
from kittenlearn.utils.validation import check_array, check_is_fitted

_REGISTRY: dict[str, type] = {}


def registered_class(name: str) -> type | None:
    """Return the estimator class with this ``module.qualname``, if defined."""
    return _REGISTRY.get(name)


class BaseEstimator:
    """Parameter handling shared by all models and preprocessing steps.

    Subclasses list every parameter as a keyword of ``__init__`` and store it
    unchanged under the same name; fitted state goes in attributes ending in
    ``_``.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _REGISTRY[f"{cls.__module__}.{cls.__qualname__}"] = cls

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

    def _saved_state(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return the parameters and the other attributes, as ``save`` keeps them."""
        params = self.get_params(deep=False)
        attributes = {
            name: value for name, value in vars(self).items() if name not in params
        }
        return params, attributes

    @classmethod
    def _from_saved(
        cls, params: dict[str, Any], attributes: dict[str, Any], module: Any = None
    ) -> Self:
        if module is not None:
            raise ValueError(
                f"module= loads a saved NeuralNet, but the file holds a {cls.__name__}"
            )
        estimator = cls(**params)
        for name, value in attributes.items():
            setattr(estimator, name, value)
        return estimator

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

    def score(self, X: Any, y: Any) -> float:
        """Return the accuracy of ``predict(X)``, for scikit-learn interop."""
        return accuracy_score(y, self.predict(X))


class RegressorMixin:
    """Marks a model that predicts numeric targets."""

    _estimator_type = "regressor"

    def score(self, X: Any, y: Any) -> float:
        """Return the R² of ``predict(X)``, for scikit-learn interop."""
        return r2_score(y, self.predict(X))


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

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "fit" in vars(cls):
            cls.fit = _timed(cls.fit)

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
        self._test_evaluations: dict[str, int] = {}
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

    def _raw_task(self, y: Any) -> str | None:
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

    def _make_core(self, **options: Any) -> Any:
        raise NotImplementedError

    def _fit_core(self, *arrays: np.ndarray, **options: Any) -> None:
        core = self._make_core(**options)
        try:
            core.fit(*arrays)
        except RuntimeError as error:
            if "diverged" not in str(error):
                raise
            raise DivergenceError(
                f"{type(self).__name__} diverged during training; lower "
                "learning_rate or standardise the features with StandardScaler"
            ) from error
        self._core_model = core

    def _fitted_core(self) -> Any:
        check_is_fitted(self)
        return self._core_model

    def _core_state(self) -> dict[str, Any]:
        return self._fitted_core().get_state()

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the fitted model, with its preprocessing, to ``path``.

        Read it back with ``kittenlearn.load``; the file holds no pickle.
        """
        from kittenlearn.persistence import save

        save(self, path)

    def evaluate(
        self,
        split: Split,
        metrics: Sequence[str] | None = None,
        *,
        allow_train_data: bool = False,
    ) -> Report:
        """Score the model on a split with the default metrics of its task.

        Binary classification reports accuracy, precision, recall, F1 and ROC
        AUC with ``classes_[1]`` as the positive class; multiclass reports
        accuracy, macro-averaged precision, recall and F1, and one-vs-rest
        ROC AUC; regression reports MSE, RMSE, MAE and R².

        Parameters
        ----------
        split : Split
            Usually ``ds.val`` or ``ds.test``.
        metrics : sequence of str, default=None
            Names to report instead of the defaults, from ``accuracy``,
            ``precision``, ``recall``, ``f1``, ``roc_auc``, ``mse``, ``rmse``,
            ``mae`` and ``r2``.
        allow_train_data : bool, default=False
            Allow evaluating on the rows the model was trained on.

        Returns
        -------
        Report

        Raises
        ------
        DataLeakageError
            If ``split`` holds the training rows and ``allow_train_data`` is
            not set.

        Warns
        -----
        RepeatedTestEvaluationWarning
            From the second evaluation on the same test split.
        """
        return self._evaluate(split, metrics, allow_train_data, stacklevel=3)

    def _evaluate(
        self,
        split: Split,
        metrics: Sequence[str] | None,
        allow_train_data: bool,
        stacklevel: int,
    ) -> Report:
        check_is_fitted(self)
        task = self._evaluation_task()
        names = list(metrics) if metrics is not None else DEFAULT_METRICS[task]
        scorers = [_scorer(name, task) for name in names]
        self._check_evaluation_split(split, allow_train_data, stacklevel + 1)
        outputs = _Outputs(self, split)
        values = {name: scorer(outputs) for name, scorer in zip(names, scorers)}
        return Report({type(self).__name__: values})

    def _evaluation_task(self) -> str:
        if _kind(self) == "regressor":
            return "regression"
        if _kind(self) == "classifier":
            return "binary" if len(self.classes_) == 2 else "multiclass"
        raise TaskMismatchError(
            f"{type(self).__name__} has no target to evaluate against; evaluate "
            "takes classifiers and regressors"
        )

    def _check_evaluation_split(
        self, split: Any, allow_train_data: bool, stacklevel: int
    ) -> None:
        if isinstance(split, Dataset):
            raise DataError(
                "evaluate takes one split, not a whole Dataset; pass ds.val or ds.test"
            )
        if not isinstance(split, Split):
            raise TypeError(
                f"evaluate takes a Split such as ds.val, got {type(split).__name__}; "
                "use score(X, y) for arrays"
            )
        if split.fingerprint == self._train_fingerprint and not allow_train_data:
            raise DataLeakageError(
                f"{type(self).__name__} was trained on these rows, so scores on them "
                "say nothing about new data; evaluate on ds.val or ds.test, or pass "
                "allow_train_data=True"
            )
        if split.name != "test":
            return
        count = self._test_evaluations.get(split.fingerprint, 0) + 1
        self._test_evaluations[split.fingerprint] = count
        if count > 1:
            warnings.warn(
                f"this is evaluation {count} of {type(self).__name__} on the same "
                "test split; choosing models by test score overfits the test set, so "
                "compare them on ds.val and keep test for the final check",
                RepeatedTestEvaluationWarning,
                stacklevel=stacklevel,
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


def _timed(fit: Callable[..., Any]) -> Callable[..., Any]:
    # Every model records how long fit took, for compare.
    @functools.wraps(fit)
    def timed_fit(self: Model, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = fit(self, *args, **kwargs)
        self.fit_seconds_ = time.perf_counter() - start
        return result

    return timed_fit


def _kind(model: Model) -> str | None:
    return getattr(model, "_estimator_type", None)


def _has_val(dataset: Dataset) -> bool:
    try:
        dataset.val
    except SplitError:
        return False
    return True


class _Outputs:
    """Predictions for one split, computed once and only when a metric asks."""

    def __init__(
        self,
        model: Model,
        split: Split,
        predicted: np.ndarray | None = None,
        probabilities: np.ndarray | None = None,
    ) -> None:
        self.model, self.split = model, split
        self.y = split.y
        self._predicted = predicted
        self._probabilities = probabilities

    @property
    def predicted(self) -> np.ndarray:
        if self._predicted is None:
            self._predicted = self.model.predict(self.split)
        return self._predicted

    @property
    def probabilities(self) -> np.ndarray:
        if self._probabilities is None:
            self._probabilities = self.model.predict_proba(self.split)
        return self._probabilities


Scorer = Callable[[_Outputs], float]

CLASSIFICATION_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
REGRESSION_METRICS = ("mse", "rmse", "mae", "r2")
DEFAULT_METRICS = {
    "binary": list(CLASSIFICATION_METRICS),
    "multiclass": list(CLASSIFICATION_METRICS),
    "regression": list(REGRESSION_METRICS),
}


def _scorer(name: str, task: str) -> Scorer:
    if name in REGRESSION_METRICS and task == "regression":
        function = {
            "mse": mean_squared_error,
            "rmse": root_mean_squared_error,
            "mae": mean_absolute_error,
            "r2": r2_score,
        }[name]
        return lambda out: function(out.y, out.predicted)
    if name in CLASSIFICATION_METRICS and task != "regression":
        return _classification_scorer(name, task == "binary")
    known = CLASSIFICATION_METRICS + REGRESSION_METRICS
    if name not in known:
        raise ValueError(f"unknown metric {name!r}; choose from {list(known)}")
    raise TaskMismatchError(f"metric {name!r} does not apply to a {task} model")


def _classification_scorer(name: str, binary: bool) -> Scorer:
    if name == "accuracy":
        return lambda out: accuracy_score(out.y, out.predicted)
    if name == "roc_auc":
        if binary:
            return lambda out: roc_auc_score(
                out.y, out.probabilities[:, 1], labels=out.model.classes_
            )
        return lambda out: roc_auc_score(
            out.y, out.probabilities, multi_class="ovr", labels=out.model.classes_
        )
    function = {"precision": precision_score, "recall": recall_score}.get(
        name, f1_score
    )
    if binary:
        return lambda out: function(
            out.y, out.predicted, pos_label=out.model.classes_[1]
        )
    return lambda out: function(out.y, out.predicted, average="macro")
