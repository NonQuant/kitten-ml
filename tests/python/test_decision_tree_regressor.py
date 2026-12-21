import numpy as np
import pytest
from sklearn import tree as sk
from tree_parity import assert_same_training_leaves

import kittenlearn as kl
from kittenlearn import Dataset
from kittenlearn.datasets import make_regression
from kittenlearn.tree import DecisionTreeRegressor


def regression():
    return make_regression(300, n_features=3, noise=5.0, seed=10).split(seed=10)


@pytest.mark.parametrize(
    "params", [{"max_depth": 4}, {"min_samples_leaf": 6}, {"min_samples_split": 15}]
)
def test_tree_matches_sklearn_on_training_rows(params):
    ds = regression()
    ours = DecisionTreeRegressor(**params).fit(ds)
    reference = sk.DecisionTreeRegressor(random_state=0, **params).fit(
        ds.train.X, ds.train.y
    )
    assert_same_training_leaves(ours, reference, ds.train.X)
    np.testing.assert_allclose(
        ours.predict(ds.train.X), reference.predict(ds.train.X), rtol=1e-5, atol=1e-4
    )


def test_full_depth_predictions_equal_sklearn_on_one_feature():
    # Ties between features cannot happen with a single feature, so held-out
    # predictions must agree exactly (see tree_parity.py).
    rng = np.random.default_rng(11)
    X = rng.uniform(-3, 3, (200, 1))
    y = np.sin(X[:, 0]) + rng.normal(scale=0.2, size=200)
    ds = Dataset(X, y).split(seed=11)
    ours = DecisionTreeRegressor().fit(ds)
    reference = sk.DecisionTreeRegressor(random_state=0).fit(ds.train.X, ds.train.y)
    np.testing.assert_allclose(
        ours.predict(ds.test), reference.predict(ds.test.X), rtol=1e-5, atol=1e-5
    )


def test_full_depth_tree_reproduces_distinct_training_targets():
    ds = regression()
    model = DecisionTreeRegressor().fit(ds)
    np.testing.assert_allclose(model.predict(ds.train.X), ds.train.y, rtol=1e-6)


def test_missing_values_are_used_with_allow_nan():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(150, 2))
    y = 3 * X[:, 0]
    X[::3, 1] = np.nan
    ds = Dataset(X, y, allow_nan=True).split(seed=10)
    assert DecisionTreeRegressor(max_depth=5).fit(ds).evaluate(ds.test)["r2"] > 0.8


def test_save_and_load_predicts_identically(tmp_path):
    ds = regression()
    model = DecisionTreeRegressor(min_samples_leaf=3).fit(ds)
    model.save(tmp_path / "tree.kl")
    np.testing.assert_array_equal(
        kl.load(tmp_path / "tree.kl").predict(ds.test), model.predict(ds.test)
    )
