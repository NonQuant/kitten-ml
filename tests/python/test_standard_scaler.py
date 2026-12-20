import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import (
    DataError,
    DataLeakageError,
    FeatureMismatchError,
    NotFittedError,
    ShapeError,
)
from kittenlearn.preprocessing import StandardScaler

RNG = np.random.default_rng(0)
X = RNG.normal(3, 2, size=(50, 3)).astype(np.float32)
X[::7, 1] = np.nan


def test_scaler_matches_scikit_learn():
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    reference = preprocessing.StandardScaler().fit(X)
    ours = StandardScaler().fit(X)
    np.testing.assert_allclose(ours.mean_, reference.mean_, rtol=1e-6)
    np.testing.assert_allclose(ours.scale_, reference.scale_, rtol=1e-5)
    np.testing.assert_allclose(
        ours.transform(X), reference.transform(X), rtol=1e-5, atol=1e-6
    )


def test_scaled_columns_have_zero_mean_and_unit_variance():
    scaled = StandardScaler().fit_transform(X)
    np.testing.assert_allclose(np.nanmean(scaled, axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(np.nanstd(scaled, axis=0), 1, rtol=1e-5)
    assert scaled.dtype == np.float32


def test_missing_values_stay_in_place():
    scaled = StandardScaler().fit_transform(X)
    np.testing.assert_array_equal(np.isnan(scaled), np.isnan(X))


def test_constant_column_is_only_centred():
    data = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
    scaler = StandardScaler().fit(data)
    assert scaler.scale_[0] == 1.0
    np.testing.assert_array_equal(scaler.transform(data)[:, 0], 0)


def test_fitted_on_a_split_it_records_feature_names():
    split = kl.Dataset(X, feature_names=["a", "b", "c"]).train
    scaler = StandardScaler().fit(split)
    np.testing.assert_array_equal(scaler.get_feature_names_out(), ["a", "b", "c"])
    assert scaler.n_features_in_ == 3


def test_default_feature_names_for_plain_arrays():
    names = StandardScaler().fit(X).get_feature_names_out()
    np.testing.assert_array_equal(names, ["x0", "x1", "x2"])


@pytest.mark.guard("G9")
@pytest.mark.parametrize(
    "call",
    [lambda s: s.transform(X), lambda s: s.get_feature_names_out()],
    ids=["transform", "names"],
)
def test_unfitted_scaler_raises(call):
    with pytest.raises(NotFittedError, match="StandardScaler is not fitted"):
        call(StandardScaler())


@pytest.mark.guard("G1")
@pytest.mark.parametrize("name", ["val", "test"])
def test_fitting_on_a_held_out_split_is_refused(name):
    ds = kl.Dataset(X, np.linspace(0, 1, 50)).split()
    with pytest.raises(DataLeakageError, match=f"fit on the {name} split"):
        StandardScaler().fit(getattr(ds, name))


def test_wrong_column_count_is_refused():
    with pytest.raises(ShapeError, match="fitted on 3 columns but X has 2"):
        StandardScaler().fit(X).transform(X[:, :2])


def test_reordered_columns_are_refused():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    scaler = StandardScaler().fit(frame)
    with pytest.raises(FeatureMismatchError, match="different order"):
        scaler.transform(frame[["c", "a", "b"]])


def test_text_columns_are_refused_with_advice():
    data = np.array([["a", 1.0], ["b", 2.0]], dtype=object)
    with pytest.raises(DataError, match=r"\['x0'\] hold text.*OneHotEncoder"):
        StandardScaler().fit(data)
