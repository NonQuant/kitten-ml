import warnings

import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import DuplicateRowsWarning

Y = np.linspace(0, 1, 100)


def unique_rows():
    return np.arange(200, dtype=np.float32).reshape(100, 2)


@pytest.mark.guard("G4")
def test_rows_copied_across_train_and_test_are_counted():
    X = unique_rows()
    X[50:60] = X[0]
    with pytest.warns(DuplicateRowsWarning) as record:
        ds = kl.Dataset(X, Y).split(val=0)
    in_test = sum((row == X[0]).all() for row in ds.test.X)
    assert in_test
    assert str(record[0].message).startswith(f"{in_test} test row")


@pytest.mark.guard("G4")
def test_validation_duplicates_are_reported_too():
    X = np.zeros((100, 2), dtype=np.float32)
    with pytest.warns(DuplicateRowsWarning, match="20 test rows and 10 val rows"):
        kl.Dataset(X, Y).split()


@pytest.mark.guard("G4")
def test_no_warning_without_duplicates():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kl.Dataset(unique_rows(), Y).split()


def test_a_single_duplicate_is_reported_in_the_singular():
    X = np.arange(200, dtype=np.float32).reshape(100, 2)
    ds = kl.Dataset(X, Y).split(val=0)
    X[int(ds.test.X[0, 0]) // 2] = ds.train.X[0]
    with pytest.warns(DuplicateRowsWarning, match="^1 test row also appears"):
        kl.Dataset(X, Y).split(val=0)


def test_duplicate_text_rows_are_detected():
    X = np.array([["a", 1.0]] * 10, dtype=object)
    labels = np.array(["x", "y"] * 5)
    with pytest.warns(DuplicateRowsWarning, match="2 test rows and 2 val rows"):
        kl.Dataset(X, labels).split(test=0.2, val=0.1)


def test_warning_points_at_the_callers_line():
    X = np.zeros((10, 2), dtype=np.float32)
    with pytest.warns(DuplicateRowsWarning) as record:
        kl.Dataset(X, Y[:10], task="regression").split()
    assert record[0].filename == __file__
