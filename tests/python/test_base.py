import numpy as np
import pytest

from kittenlearn.base import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    RegressorMixin,
    TransformerMixin,
)


class Scaler(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.0, columns=None):
        self.factor = factor
        self.columns = columns

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        return np.asarray(X) * self.factor


class Model(BaseEstimator, ClassifierMixin):
    def __init__(self, step=None, alpha=0.5):
        self.step = step
        self.alpha = alpha


def test_init_stores_arguments_unchanged():
    columns = ["a", "b"]
    assert Scaler(columns=columns).columns is columns


def test_get_params_lists_constructor_arguments():
    assert Scaler(factor=2).get_params() == {"columns": None, "factor": 2}


def test_estimator_without_init_has_no_parameters():
    class Plain(BaseEstimator):
        pass

    assert Plain().get_params() == {}
    assert repr(Plain().clone()) == "Plain()"


def test_get_params_deep_includes_nested_parameters():
    params = Model(step=Scaler(factor=3)).get_params()
    assert params["step__factor"] == 3
    assert "step__factor" not in Model(step=Scaler()).get_params(deep=False)


def test_set_params_reaches_nested_estimators():
    model = Model(step=Scaler())
    assert model.set_params(alpha=1.0, step__factor=4) is model
    assert (model.alpha, model.step.factor) == (1.0, 4)


def test_set_params_refuses_unknown_names():
    with pytest.raises(ValueError, match="Scaler has no parameter 'scale'"):
        Scaler().set_params(scale=2)


def test_clone_copies_parameters_without_fitted_state():
    original = Model(step=Scaler(columns=["a"]).fit(None))
    copy = original.clone()
    assert copy.get_params(deep=True).keys() == original.get_params().keys()
    assert copy.step is not original.step
    assert copy.step.columns == ["a"]
    assert copy.step.columns is not original.step.columns
    assert not hasattr(copy.step, "fitted_")


def test_repr_shows_only_changed_parameters():
    assert repr(Scaler()) == "Scaler()"
    assert repr(Model(step=Scaler(factor=2))) == "Model(step=Scaler(factor=2))"


def test_repr_handles_array_parameters():
    assert repr(Scaler(columns=np.array([1, 2]))) == ("Scaler(columns=array([1, 2]))")


def test_transformer_mixin_fits_then_transforms():
    np.testing.assert_array_equal(Scaler(factor=2).fit_transform([[1, 2]]), [[2, 4]])


def test_mixins_declare_the_estimator_type():
    assert ClassifierMixin._estimator_type == "classifier"
    assert RegressorMixin._estimator_type == "regressor"
    assert ClusterMixin._estimator_type == "clusterer"


def test_cluster_mixin_returns_fitted_labels():
    class Clusterer(BaseEstimator, ClusterMixin):
        def fit(self, X, y=None):
            self.labels_ = np.zeros(len(X), dtype=np.int32)
            return self

    np.testing.assert_array_equal(Clusterer().fit_predict([[1], [2]]), [0, 0])
