import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import DataLeakageError, NotFittedError
from kittenlearn.preprocessing import MinMaxScaler

RNG = np.random.default_rng(1)
X = RNG.normal(0, 5, size=(40, 3)).astype(np.float32)
X[::5, 2] = np.nan


@pytest.mark.parametrize("feature_range", [(0, 1), (-1, 1), (2, 7)])
def test_scaler_matches_scikit_learn(feature_range):
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    reference = preprocessing.MinMaxScaler(feature_range=feature_range).fit(X)
    ours = MinMaxScaler(feature_range=feature_range).fit(X)
    np.testing.assert_allclose(ours.data_min_, reference.data_min_)
    np.testing.assert_allclose(ours.data_max_, reference.data_max_)
    np.testing.assert_allclose(
        ours.transform(X), reference.transform(X), rtol=1e-5, atol=1e-5
    )


def test_training_columns_span_the_range():
    scaled = MinMaxScaler(feature_range=(-1, 1)).fit_transform(X)
    np.testing.assert_allclose(np.nanmin(scaled, axis=0), -1, atol=1e-6)
    np.testing.assert_allclose(np.nanmax(scaled, axis=0), 1, atol=1e-6)
    assert scaled.dtype == np.float32


def test_missing_values_stay_in_place():
    scaled = MinMaxScaler().fit_transform(X)
    np.testing.assert_array_equal(np.isnan(scaled), np.isnan(X))


def test_constant_column_maps_to_the_range_minimum():
    data = np.array([[4.0, 0.0], [4.0, 1.0]])
    scaled = MinMaxScaler(feature_range=(2, 3)).fit_transform(data)
    np.testing.assert_array_equal(scaled[:, 0], [2, 2])


@pytest.mark.parametrize("feature_range", [(1, 0), (0, 0), (0, np.inf), ("a", 1), 5])
def test_invalid_feature_range_is_refused(feature_range):
    with pytest.raises(ValueError, match="feature_range must be two finite"):
        MinMaxScaler(feature_range=feature_range).fit(X)


@pytest.mark.guard("G9")
def test_unfitted_scaler_raises():
    with pytest.raises(NotFittedError, match="MinMaxScaler is not fitted"):
        MinMaxScaler().transform(X)


@pytest.mark.guard("G1")
def test_fitting_on_the_test_split_is_refused():
    ds = kl.Dataset(X, np.linspace(0, 1, 40)).split()
    with pytest.raises(DataLeakageError):
        MinMaxScaler().fit(ds.test)
