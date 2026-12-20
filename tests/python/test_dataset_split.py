import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import SplitError

X = np.arange(200, dtype=np.float32).reshape(100, 2)
Y = np.linspace(0, 1, 100)


def dataset():
    return kl.Dataset(X, Y)


def rows(split):
    return set(split.X[:, 0].tolist())


def test_split_uses_default_fractions():
    ds = dataset().split()
    assert ds.is_split
    assert (len(ds.train), len(ds.val), len(ds.test)) == (70, 10, 20)
    assert (ds.train.name, ds.val.name, ds.test.name) == ("train", "val", "test")


def test_split_rounds_held_out_sizes_up():
    ds = kl.Dataset(X[:11], Y[:11]).split(test=0.2, val=0.1)
    assert (len(ds.train), len(ds.val), len(ds.test)) == (6, 2, 3)


def test_splits_are_disjoint_and_cover_every_row():
    ds = dataset().split()
    train, val, test = rows(ds.train), rows(ds.val), rows(ds.test)
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(X[:, 0].tolist())


def test_targets_stay_aligned_with_their_rows():
    ds = dataset().split()
    expected = Y.astype(np.float32)[(ds.test.X[:, 0] / 2).astype(int)]
    np.testing.assert_array_equal(ds.test.y, expected)


def test_zero_validation_fraction_turns_validation_off():
    ds = dataset().split(val=0)
    assert (len(ds.train), len(ds.test)) == (80, 20)
    with pytest.raises(SplitError, match="val=0"):
        ds.val


def test_split_returns_a_new_dataset_and_leaves_the_original_untouched():
    original = dataset()
    split = original.split()
    assert split is not original
    assert not original.is_split
    assert len(original.train) == 100
    assert split.n_samples == 100


@pytest.mark.guard("G11")
def test_same_seed_gives_the_same_split():
    first, second = dataset().split(seed=3), dataset().split(seed=3)
    for name in ("train", "val", "test"):
        np.testing.assert_array_equal(getattr(first, name).X, getattr(second, name).X)


@pytest.mark.guard("G11")
def test_different_seeds_give_different_splits():
    assert rows(dataset().split(seed=1).test) != rows(dataset().split(seed=2).test)


@pytest.mark.guard("G2")
def test_a_split_dataset_cannot_be_split_again():
    with pytest.raises(SplitError, match="already split"):
        dataset().split().split()


def test_split_refuses_a_split_that_would_leave_no_training_rows():
    with pytest.raises(SplitError, match="no training rows"):
        kl.Dataset(X[:3], Y[:3], task="regression").split(test=0.5, val=0.4)


@pytest.mark.parametrize(
    "fractions, message",
    [
        ({"test": 0}, r"test must be a fraction in \(0, 1\)"),
        ({"test": 1.0}, r"test must be a fraction in \(0, 1\)"),
        ({"val": -0.1}, r"val must be a fraction in \[0, 1\)"),
        ({"test": "0.2"}, "test must be a fraction"),
    ],
)
def test_split_refuses_invalid_fractions(fractions, message):
    with pytest.raises(ValueError, match=message):
        dataset().split(**fractions)
