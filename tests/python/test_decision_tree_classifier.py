import numpy as np
import pytest
from sklearn import tree as sk
from tree_parity import assert_mostly_same_predictions

import kittenlearn as kl
from kittenlearn import Dataset
from kittenlearn.datasets import make_blobs, make_moons
from kittenlearn.exceptions import NaNError
from kittenlearn.tree import DecisionTreeClassifier


def moons():
    return make_moons(300, noise=0.25, seed=8).split(seed=8)


def test_full_depth_predictions_match_sklearn_on_one_feature():
    # With one feature no two features can tie, so held-out predictions must
    # agree exactly (see tree_parity.py).
    rng = np.random.default_rng(12)
    X = rng.uniform(-3, 3, (300, 1))
    y = (np.sin(2 * X[:, 0]) + rng.normal(scale=0.4, size=300) > 0).astype(int)
    ds = Dataset(X, y).split(seed=12)
    ours = DecisionTreeClassifier().fit(ds)
    reference = sk.DecisionTreeClassifier(random_state=0).fit(ds.train.X, ds.train.y)
    np.testing.assert_array_equal(ours.predict(ds.test), reference.predict(ds.test.X))


@pytest.mark.parametrize(
    "make",
    [moons, lambda: make_blobs(300, centers=4, cluster_std=1.0, seed=9).split(seed=9)],
)
def test_full_depth_predictions_mostly_match_sklearn(make):
    ds = make()
    ours = DecisionTreeClassifier().fit(ds)
    reference = sk.DecisionTreeClassifier(random_state=0).fit(ds.train.X, ds.train.y)
    np.testing.assert_array_equal(
        ours.predict(ds.train.X), reference.predict(ds.train.X)
    )
    assert_mostly_same_predictions(ours, reference, ds.test)


@pytest.mark.parametrize(
    "params",
    [{"max_depth": 3}, {"min_samples_leaf": 5}, {"min_samples_split": 20}],
)
def test_stopping_parameters_match_sklearn(params):
    ds = moons()
    ours = DecisionTreeClassifier(**params).fit(ds)
    reference = sk.DecisionTreeClassifier(random_state=0, **params).fit(
        ds.train.X, ds.train.y
    )
    assert_mostly_same_predictions(ours, reference, ds.test)


def test_depth_limit_is_respected():
    ds = moons()
    tree = DecisionTreeClassifier(max_depth=2).fit(ds).tree_
    assert (tree["feature"] >= 0).sum() <= 3


def test_missing_values_follow_the_larger_child():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(200, 2))
    y = np.where(X[:, 0] > 0, "pos", "neg")
    X[::4, 0] = np.nan
    ds = Dataset(X, y, allow_nan=True).split(seed=9)
    model = DecisionTreeClassifier(max_depth=3).fit(ds)
    assert model.evaluate(ds.test)["accuracy"] > 0.7
    assert model.predict([[np.nan, 0.0]]).shape == (1,)


def test_missing_values_are_refused_without_allow_nan():
    X = np.array([[np.nan], [1.0], [2.0], [3.0]])
    with pytest.raises(NaNError):
        DecisionTreeClassifier().fit(X, [0, 0, 1, 1])


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"max_depth": -1}, "max_depth must be an integer >= 0"),
        ({"min_samples_split": 1}, "min_samples_split must be an integer >= 2"),
        ({"min_samples_leaf": 0}, "min_samples_leaf must be an integer >= 1"),
    ],
)
def test_invalid_parameters_are_named(params, message):
    with pytest.raises(ValueError, match=message):
        DecisionTreeClassifier(**params).fit(np.eye(4), [0, 1, 0, 1])


def test_save_and_load_predicts_identically(tmp_path):
    ds = moons()
    model = DecisionTreeClassifier(max_depth=6).fit(ds)
    model.save(tmp_path / "tree.kl")
    loaded = kl.load(tmp_path / "tree.kl")
    np.testing.assert_array_equal(
        loaded.predict_proba(ds.test), model.predict_proba(ds.test)
    )
    assert loaded.max_depth == 6
