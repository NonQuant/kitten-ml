import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import DataError

X = np.arange(20, dtype=np.float32).reshape(10, 2)
LABELS = np.array(["a", "b"] * 5)


def first_column(batches):
    return [xb.numpy()[:, 0].tolist() for xb, _ in batches]


def train(y=LABELS, **kwargs):
    return kl.Dataset(X, y, **kwargs).train


def test_batches_yield_tensors_and_encoded_labels():
    xb, yb = next(train().batches(4, shuffle=False))
    assert isinstance(xb, kl.Tensor)
    assert xb.shape == (4, 2)
    assert yb.dtype == np.int32
    np.testing.assert_array_equal(yb, [0, 1, 0, 1])


def test_regression_targets_are_float32_columns():
    split = train(np.linspace(0, 1, 10), task="regression")
    _, yb = next(split.batches(3))
    assert yb.shape == (3, 1)
    assert yb.dtype == np.float32


def test_unsupervised_batches_have_no_targets():
    assert next(kl.Dataset(X).train.batches(3))[1] is None


@pytest.mark.guard("G11")
def test_every_row_appears_once_per_pass():
    rows = sum(first_column(train().batches(3, seed=5)), [])
    assert sorted(rows) == X[:, 0].tolist()


def test_targets_stay_aligned_with_their_rows():
    for xb, yb in train().batches(3, seed=2):
        np.testing.assert_array_equal(yb, (xb.numpy()[:, 0] / 2 % 2).astype(int))


@pytest.mark.guard("G11")
def test_same_seed_gives_the_same_order():
    split = train()
    assert first_column(split.batches(4, seed=1)) == first_column(
        split.batches(4, seed=1)
    )


@pytest.mark.guard("G11")
def test_different_seeds_give_different_orders():
    split = train()
    assert first_column(split.batches(4, seed=1)) != first_column(
        split.batches(4, seed=2)
    )


def test_without_shuffling_rows_keep_their_order():
    assert sum(first_column(train().batches(4, shuffle=False)), []) == (
        X[:, 0].tolist()
    )


def test_last_partial_batch_is_kept_or_dropped():
    assert [len(b) for b in first_column(train().batches(4))] == [4, 4, 2]
    assert [len(b) for b in first_column(train().batches(4, drop_last=True))] == [4, 4]


@pytest.mark.parametrize("size", [0, -1, 2.5, True])
def test_batch_size_must_be_a_positive_integer(size):
    with pytest.raises(ValueError, match="size must be a positive integer"):
        next(train().batches(size))


def test_text_features_must_be_encoded_first():
    split = kl.Dataset([["a", 1.0], ["b", 2.0]]).train
    with pytest.raises(DataError, match="OneHotEncoder"):
        next(split.batches(1))
