import numpy as np
import pytest

from kittenlearn import _core

NAN = np.nan
X = np.array(
    [[1, NAN, 5], [2, 4, NAN], [NAN, 4, 5], [6, 1, 7], [3, 9, 5]], dtype=np.float32
)


def test_shuffled_indices_is_a_seeded_permutation():
    first = _core.shuffled_indices(20, 4)
    np.testing.assert_array_equal(np.sort(first), np.arange(20))
    np.testing.assert_array_equal(first, _core.shuffled_indices(20, 4))
    assert first.dtype == np.int64


def test_split_indices_returns_disjoint_train_val_test():
    train, val, test = _core.split_indices(50, 0.2, 0.1, 0)
    assert (len(train), len(val), len(test)) == (35, 5, 10)
    np.testing.assert_array_equal(
        np.sort(np.concatenate([train, val, test])), np.arange(50)
    )


def test_stratified_split_indices_keeps_every_class():
    y = np.repeat(np.arange(3, dtype=np.int32), [30, 15, 5])
    for part in _core.stratified_split_indices(y, 3, 0.2, 0.1, 0):
        assert set(y[part]) == {0, 1, 2}


def test_stratified_split_refuses_a_tiny_class():
    y = np.array([0] * 10 + [1, 1], dtype=np.int32)
    with pytest.raises(ValueError, match="class 1 has 2 rows"):
        _core.stratified_split_indices(y, 2, 0.2, 0.1, 0)


@pytest.mark.parametrize(
    "kernel, reference",
    [
        (_core.nan_mean, np.nanmean),
        (_core.nan_std, np.nanstd),
        (_core.nan_min, np.nanmin),
        (_core.nan_max, np.nanmax),
        (_core.nan_median, np.nanmedian),
    ],
)
def test_statistics_match_numpy(kernel, reference):
    np.testing.assert_allclose(
        kernel(X), reference(X.astype(np.float64), axis=0), rtol=1e-6
    )


def test_most_frequent_ignores_missing_values():
    np.testing.assert_array_equal(_core.nan_most_frequent(X), [1, 4, 5])


def test_statistics_of_an_all_missing_column_are_nan():
    data = np.array([[1, NAN], [2, NAN]], dtype=np.float32)
    assert np.isnan(_core.nan_mean(data)[1])
    assert np.isnan(_core.nan_median(data)[1])


def test_scale_columns_and_fill_nan_keep_float32():
    scaled = _core.scale_columns(X, np.array([1.0, 0, 5]), np.array([1.0, 2, 1]))
    np.testing.assert_allclose(scaled, (X - [1, 0, 5]) / [1, 2, 1])
    filled = _core.fill_nan(X, np.array([0.0, -1, -2]))
    np.testing.assert_array_equal(filled, np.where(np.isnan(X), [0, -1, -2], X))
    assert scaled.dtype == filled.dtype == np.float32
