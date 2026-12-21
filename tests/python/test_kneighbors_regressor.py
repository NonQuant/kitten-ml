import numpy as np
import pytest
from sklearn import neighbors as sk

import kittenlearn as kl
from kittenlearn import Dataset
from kittenlearn.datasets import make_regression
from kittenlearn.neighbors import KNeighborsRegressor
from kittenlearn.preprocessing import StandardScaler


def regression():
    return (
        make_regression(250, n_features=3, noise=2.0, seed=7)
        .split(seed=7)
        .preprocess(StandardScaler())
    )


@pytest.mark.parametrize("n_neighbors", [1, 5, 12])
def test_predictions_equal_sklearn(n_neighbors):
    ds = regression()
    ours = KNeighborsRegressor(n_neighbors).fit(ds)
    reference = sk.KNeighborsRegressor(n_neighbors).fit(ds.train.X, ds.train.y)
    np.testing.assert_allclose(
        ours.predict(ds.test), reference.predict(ds.test.X), rtol=1e-5, atol=1e-5
    )


def test_missing_values_are_used_with_allow_nan():
    X = np.array([[0.0, np.nan], [0.0, 1.0], [10.0, 10.0], [11.0, np.nan]])
    y = np.array([1.0, 1.0, 5.0, 5.0])
    model = KNeighborsRegressor(2).fit(Dataset(X, y, task="regression", allow_nan=True))
    np.testing.assert_allclose(model.predict([[0.0, np.nan], [10.5, np.nan]]), [1, 5])


def test_more_neighbors_than_rows_is_refused():
    with pytest.raises(ValueError, match="lower n_neighbors"):
        KNeighborsRegressor(10).fit(np.eye(3), np.arange(3.0))


def test_save_and_load_predicts_identically(tmp_path):
    ds = regression()
    model = KNeighborsRegressor(3).fit(ds)
    model.save(tmp_path / "knn.kl")
    np.testing.assert_array_equal(
        kl.load(tmp_path / "knn.kl").predict(ds.test), model.predict(ds.test)
    )
