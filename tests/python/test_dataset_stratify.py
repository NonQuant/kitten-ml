import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import SplitError, TaskMismatchError

X = np.arange(200, dtype=np.float32).reshape(100, 2)


def labels(counts):
    return np.repeat(["a", "b", "c"][: len(counts)], counts)


def proportions(split, classes):
    return [np.mean(split.y == label) for label in classes]


def test_classification_splits_are_stratified_by_default():
    ds = kl.Dataset(X, labels([60, 30, 10])).split(seed=4)
    for split in (ds.train, ds.val, ds.test):
        np.testing.assert_allclose(
            proportions(split, "abc"), [0.6, 0.3, 0.1], atol=0.06
        )


@pytest.mark.guard("G5")
def test_every_class_appears_in_every_split():
    ds = kl.Dataset(X, labels([94, 3, 3])).split()
    for split in (ds.train, ds.val, ds.test):
        assert set(split.y) == {"a", "b", "c"}


@pytest.mark.guard("G5")
def test_a_class_too_rare_for_every_split_is_refused():
    with pytest.raises(SplitError, match="class 'c' has 2 rows but needs at least 3"):
        kl.Dataset(X, labels([90, 8, 2])).split()


def test_a_rare_class_is_enough_without_validation():
    ds = kl.Dataset(X, labels([90, 8, 2])).split(val=0)
    assert set(ds.test.y) == {"a", "b", "c"}


@pytest.mark.guard("G5")
def test_unstratified_split_refuses_a_split_missing_a_class():
    with pytest.raises(SplitError, match="has no rows of class.*stratify=True"):
        kl.Dataset(X, labels([97, 3])).split(stratify=False)


def test_regression_splits_are_not_stratified():
    ds = kl.Dataset(X, np.linspace(0, 1, 100)).split()
    assert (len(ds.train), len(ds.val), len(ds.test)) == (70, 10, 20)


def test_stratify_needs_a_classification_dataset():
    with pytest.raises(TaskMismatchError, match="needs a classification dataset"):
        kl.Dataset(X, np.linspace(0, 1, 100)).split(stratify=True)


@pytest.mark.guard("G11")
def test_stratified_split_is_reproducible():
    first = kl.Dataset(X, labels([50, 50])).split(seed=9)
    second = kl.Dataset(X, labels([50, 50])).split(seed=9)
    np.testing.assert_array_equal(first.test.X, second.test.X)
