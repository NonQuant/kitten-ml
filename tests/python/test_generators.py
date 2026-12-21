import numpy as np
import pytest

from kittenlearn.datasets import (
    Dataset,
    make_blobs,
    make_moons,
    make_regression,
    make_xor,
)

GENERATORS = [make_blobs, make_moons, make_xor, make_regression]


@pytest.mark.parametrize("make", GENERATORS)
def test_generators_return_datasets_with_the_requested_rows(make):
    ds = make(60)
    assert isinstance(ds, Dataset)
    assert ds.n_samples == 60
    assert ds.train.X.dtype == np.float32


@pytest.mark.guard("G11")
@pytest.mark.parametrize("make", GENERATORS)
def test_same_seed_gives_the_same_data(make):
    first, second = make(seed=4), make(seed=4)
    np.testing.assert_array_equal(first.train.X, second.train.X)
    np.testing.assert_array_equal(first.train.y, second.train.y)


@pytest.mark.parametrize("make", GENERATORS)
def test_different_seeds_give_different_data(make):
    assert not np.array_equal(make(seed=1).train.X, make(seed=2).train.X)


def test_blobs_have_balanced_classes_and_chosen_shape():
    ds = make_blobs(90, centers=3, n_features=5)
    assert ds.task == "multiclass"
    assert ds.n_features == 5
    np.testing.assert_array_equal(np.bincount(ds.train.y_encoded), [30, 30, 30])


def test_two_blobs_are_binary():
    assert make_blobs(centers=2).task == "binary"


@pytest.mark.parametrize("make", [make_moons, make_xor])
def test_binary_generators_are_balanced(make):
    ds = make(100)
    assert ds.task == "binary"
    np.testing.assert_array_equal(np.bincount(ds.train.y_encoded), [50, 50])


def test_xor_labels_follow_the_rounded_corners():
    ds = make_xor(40, noise=0.05)
    corners = np.rint(ds.train.X).astype(int)
    np.testing.assert_array_equal(ds.train.y, corners[:, 0] ^ corners[:, 1])


def test_regression_target_is_linear_in_the_features():
    ds = make_regression(50, n_features=3)
    X, y = ds.train.X.astype(np.float64), ds.train.y.astype(np.float64)
    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    np.testing.assert_allclose(X @ coefficients, y, atol=1e-5)
    assert ds.task == "regression"


def test_generated_data_can_be_split():
    assert make_moons(seed=0).split().is_split


def test_invalid_arguments_are_refused():
    with pytest.raises(ValueError, match="noise must be finite"):
        make_moons(noise=-1)
    with pytest.raises(ValueError, match="n_samples must be positive"):
        make_xor(0)
