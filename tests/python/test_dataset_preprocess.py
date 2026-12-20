import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import DataError, SplitError
from kittenlearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    SimpleImputer,
    StandardScaler,
)

N = 100


def numeric_rows():
    X = np.random.default_rng(7).normal(5, 3, size=(N, 3)).astype(np.float32)
    X[:, 0] = np.arange(N)
    return X


def numeric_dataset(X=None):
    X = numeric_rows() if X is None else X
    return kl.Dataset(X, np.linspace(0, 1, N)).split()


def mixed_rows():
    rows = np.empty((N, 3), dtype=object)
    rows[:, 0] = np.arange(N, dtype=float)
    rows[:, 1] = np.where(np.arange(N) % 3 == 0, "red", "blue")
    rows[:, 2] = np.where(np.arange(N) % 10 == 0, np.nan, np.arange(N) / 10)
    return rows


@pytest.mark.guard("G1")
def test_statistics_come_from_training_rows_only():
    ds = numeric_dataset()
    scaler = ds.preprocess(StandardScaler()).preprocessing[0]
    np.testing.assert_allclose(scaler.mean_, ds.train.X.mean(axis=0), rtol=1e-6)


@pytest.mark.guard("G1")
def test_altering_held_out_rows_leaves_fitted_statistics_unchanged():
    X = numeric_rows()
    ds = numeric_dataset(X)
    held_out = np.concatenate([ds.val.X[:, 0], ds.test.X[:, 0]]).astype(int)
    altered = X.copy()
    altered[held_out, 1:] = 1e6
    first = ds.preprocess(StandardScaler()).preprocessing[0]
    second = numeric_dataset(altered).preprocess(StandardScaler()).preprocessing[0]
    np.testing.assert_array_equal(first.mean_, second.mean_)
    np.testing.assert_array_equal(first.scale_, second.scale_)


def test_every_split_is_transformed_with_the_fitted_steps():
    ds = numeric_dataset()
    result = ds.preprocess(StandardScaler())
    scaler = result.preprocessing[0]
    np.testing.assert_allclose(result.test.X, scaler.transform(ds.test.X))
    np.testing.assert_array_equal(result.test.y, ds.test.y)
    assert result.test.name == "test"


def test_steps_run_in_order_and_are_kept():
    rows = mixed_rows()
    ds = kl.Dataset(rows, np.linspace(0, 1, N), feature_names=["id", "colour", "v"])
    result = ds.split().preprocess(
        SimpleImputer(strategy="median"), OneHotEncoder(), MinMaxScaler()
    )
    assert [type(step).__name__ for step in result.preprocessing] == [
        "SimpleImputer",
        "OneHotEncoder",
        "MinMaxScaler",
    ]
    assert result.feature_names == ("id", "colour=blue", "colour=red", "v")
    assert result.n_features == 4
    assert result.train.X.dtype == np.float32
    assert not np.isnan(result.test.X).any()


def test_the_steps_passed_in_are_not_fitted():
    scaler = StandardScaler()
    numeric_dataset().preprocess(scaler)
    assert not hasattr(scaler, "mean_")


def test_preprocess_returns_a_new_dataset():
    ds = numeric_dataset()
    result = ds.preprocess(StandardScaler())
    assert ds.preprocessing == ()
    assert result is not ds
    assert result.n_samples == ds.n_samples


def test_preprocessing_can_be_chained():
    result = numeric_dataset().preprocess(SimpleImputer()).preprocess(MinMaxScaler())
    assert len(result.preprocessing) == 2


@pytest.mark.guard("G2")
def test_preprocess_before_split_is_refused():
    with pytest.raises(SplitError, match="call ds = ds.split"):
        kl.Dataset(np.zeros((10, 2))).preprocess(StandardScaler())


def test_remaining_text_columns_are_refused():
    ds = kl.Dataset(mixed_rows(), np.linspace(0, 1, N)).split()
    with pytest.raises(DataError, match=r"\['x1'\] still hold text.*OneHotEncoder"):
        ds.preprocess(SimpleImputer(strategy="most_frequent"))


def test_preprocess_needs_steps():
    with pytest.raises(ValueError, match="at least one step"):
        numeric_dataset().preprocess()


def test_objects_that_are_not_steps_are_refused():
    with pytest.raises(TypeError, match="got str"):
        numeric_dataset().preprocess("scale")
