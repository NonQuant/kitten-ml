import numpy as np
import pytest
from sklearn import neighbors as sk

import kittenlearn as kl
from kittenlearn import Dataset
from kittenlearn.datasets import make_blobs
from kittenlearn.exceptions import NaNError
from kittenlearn.neighbors import KNeighborsClassifier
from kittenlearn.preprocessing import StandardScaler


def blobs(centers=3):
    return (
        make_blobs(300, centers=centers, n_features=3, cluster_std=3.0, seed=5)
        .split(seed=5)
        .preprocess(StandardScaler())
    )


@pytest.mark.parametrize("n_neighbors", [1, 4, 5, 15])
def test_predictions_match_sklearn(n_neighbors):
    ds = blobs()
    ours = KNeighborsClassifier(n_neighbors).fit(ds)
    reference = sk.KNeighborsClassifier(n_neighbors).fit(ds.train.X, ds.train.y)
    np.testing.assert_array_equal(ours.predict(ds.test), reference.predict(ds.test.X))


def test_probabilities_are_vote_fractions_matching_sklearn():
    ds = blobs()
    ours = KNeighborsClassifier(5).fit(ds)
    reference = sk.KNeighborsClassifier(5).fit(ds.train.X, ds.train.y)
    np.testing.assert_allclose(
        ours.predict_proba(ds.test), reference.predict_proba(ds.test.X), rtol=1e-6
    )


def test_tied_vote_goes_to_the_first_class():
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    model = KNeighborsClassifier(2).fit(X, ["b", "a", "b", "a"])
    assert model.predict([[0.5]])[0] == "a"


def test_missing_values_are_used_with_allow_nan():
    rng = np.random.default_rng(6)
    X = np.vstack([rng.normal(0, 1, (40, 2)), rng.normal(6, 1, (40, 2))])
    y = np.repeat(["low", "high"], 40)
    X[::5, 0] = np.nan
    ds = Dataset(X, y, allow_nan=True).split(seed=6)
    model = KNeighborsClassifier(3).fit(ds)
    assert model.supports_nan
    assert model.evaluate(ds.test)["accuracy"] > 0.9
    assert model.predict([[np.nan, 6.0]])[0] == "high"


def test_missing_values_are_refused_without_allow_nan():
    X = np.array([[0.0, np.nan], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    with pytest.raises(NaNError):
        KNeighborsClassifier(1).fit(X, [0, 0, 1, 1])


def test_more_neighbors_than_rows_is_refused():
    with pytest.raises(ValueError, match="n_neighbors=5 is more than the 4"):
        KNeighborsClassifier().fit(np.eye(4), [0, 1, 0, 1])


def test_save_and_load_predicts_identically(tmp_path):
    ds = blobs()
    model = KNeighborsClassifier(7).fit(ds)
    model.save(tmp_path / "knn.kl")
    loaded = kl.load(tmp_path / "knn.kl")
    np.testing.assert_array_equal(
        loaded.predict_proba(ds.test), model.predict_proba(ds.test)
    )
