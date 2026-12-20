"""Base classes shared by every model and preprocessing step."""

import copy
import inspect
from typing import Any, Self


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
