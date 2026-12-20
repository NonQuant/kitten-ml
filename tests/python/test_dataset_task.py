import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import DataError, TaskMismatchError

X = np.arange(60, dtype=np.float32).reshape(30, 2)


def targets(values):
    return np.resize(np.asarray(values), 30)


@pytest.mark.parametrize(
    "y, task",
    [
        (targets(["cat", "dog"]), "binary"),
        (targets(["a", "b", "c"]), "multiclass"),
        (targets([True, False]), "binary"),
        (targets([0, 1]), "binary"),
        (targets(np.arange(20)), "multiclass"),
        (np.linspace(0, 1, 30), "regression"),
        (targets(np.array(["x", "y"], dtype=object)), "binary"),
    ],
    ids=[
        "strings",
        "string-classes",
        "bools",
        "ints",
        "twenty-ints",
        "floats",
        "object",
    ],
)
def test_task_is_inferred_from_the_target(y, task):
    assert kl.Dataset(X, y).task == task


def test_missing_target_means_unsupervised():
    assert kl.Dataset(X).task == "unsupervised"


@pytest.mark.guard("G13")
def test_integers_with_many_values_need_an_explicit_task():
    with pytest.raises(TaskMismatchError, match="21 distinct integers.*task="):
        kl.Dataset(X, targets(np.arange(21)))


@pytest.mark.guard("G13")
def test_floats_with_few_values_need_an_explicit_task():
    with pytest.raises(TaskMismatchError, match="3 distinct float values.*task="):
        kl.Dataset(X, targets([0.0, 1.0, 2.0]))


@pytest.mark.guard("G13")
def test_explicit_task_resolves_an_ambiguous_target():
    y = targets([0.0, 1.0, 2.0])
    assert kl.Dataset(X, y, task="multiclass").task == "multiclass"
    assert kl.Dataset(X, y, task="regression").task == "regression"


def test_explicit_task_must_match_the_class_count():
    with pytest.raises(TaskMismatchError, match="exactly 2 classes, got 3"):
        kl.Dataset(X, targets(["a", "b", "c"]), task="binary")
    with pytest.raises(TaskMismatchError, match="use task='binary'"):
        kl.Dataset(X, targets(["a", "b"]), task="multiclass")


def test_regression_needs_a_numeric_target():
    with pytest.raises(TaskMismatchError, match="numeric y"):
        kl.Dataset(X, targets(["a", "b"]), task="regression")


def test_unknown_task_is_refused():
    with pytest.raises(ValueError, match="task must be one of"):
        kl.Dataset(X, targets([0, 1]), task="ranking")


def test_unsupervised_task_conflicts_with_a_target():
    with pytest.raises(TaskMismatchError, match="takes no y"):
        kl.Dataset(X, targets([0, 1]), task="unsupervised")
    with pytest.raises(TaskMismatchError, match="needs a target y"):
        kl.Dataset(X, task="binary")


def test_single_class_is_refused():
    with pytest.raises(DataError, match="single class 'a'"):
        kl.Dataset(X, targets(["a"]), task="binary")


def test_mixed_label_types_are_refused():
    with pytest.raises(DataError, match="one comparable type"):
        kl.Dataset(X, targets(np.array(["a", 1], dtype=object)))


@pytest.mark.guard("G6")
@pytest.mark.parametrize(
    "labels", [["no", "yes"], [3, 7, 9], [False, True]], ids=["str", "int", "bool"]
)
def test_labels_are_encoded_to_sorted_class_indices(labels):
    y = targets(labels)
    ds = kl.Dataset(X, y)
    np.testing.assert_array_equal(ds.classes_, sorted(labels))
    assert ds.train.y_encoded.dtype == np.int32
    np.testing.assert_array_equal(ds.train.y, y)
    np.testing.assert_array_equal(ds.decode(ds.train.y_encoded), y)


def test_class_count_is_the_number_of_outputs():
    assert kl.Dataset(X, targets(["a", "b", "c"])).n_outputs == 3
    assert kl.Dataset(X, np.linspace(0, 1, 30)).n_outputs == 1


def test_regression_target_becomes_float32():
    ds = kl.Dataset(X, np.linspace(0, 1, 30))
    assert ds.train.y.dtype == np.float32
    assert ds.train.y_encoded is ds.train.y


def test_regression_dataset_has_no_classes():
    with pytest.raises(AttributeError, match="classification only"):
        kl.Dataset(X, np.linspace(0, 1, 30)).classes_


def test_unsupervised_dataset_has_no_outputs():
    with pytest.raises(TaskMismatchError, match="no outputs"):
        kl.Dataset(X).n_outputs


def test_decode_refuses_indices_out_of_range():
    ds = kl.Dataset(X, targets(["a", "b"]))
    with pytest.raises(DataError, match=r"in \[0, 2\)"):
        ds.decode([0, 2])
    with pytest.raises(DataError, match="must be integers"):
        ds.decode([0.5])
