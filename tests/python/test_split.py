import numpy as np
import pytest

from kittenlearn.datasets import Split

X = np.arange(12, dtype=np.float32).reshape(4, 3)
Y = np.array(["a", "b", "a", "b"], dtype=object)
Y_ENCODED = np.array([0, 1, 0, 1], dtype=np.int32)
NAMES = ("x0", "x1", "x2")


def make_split(name="train"):
    return Split(X, Y, y_encoded=Y_ENCODED, feature_names=NAMES, name=name)


def test_split_exposes_its_arrays_and_metadata():
    split = make_split()
    np.testing.assert_array_equal(split.X, X)
    np.testing.assert_array_equal(split.y, Y)
    np.testing.assert_array_equal(split.y_encoded, Y_ENCODED)
    assert split.feature_names == NAMES
    assert split.name == "train"
    assert len(split) == 4


@pytest.mark.guard("G10")
@pytest.mark.parametrize("attribute", ["X", "y", "y_encoded"])
def test_split_arrays_cannot_be_written(attribute):
    with pytest.raises(ValueError, match="read-only"):
        getattr(make_split(), attribute)[0] = 1


@pytest.mark.guard("G10")
def test_split_leaves_the_source_array_writable():
    source = X.copy()
    Split(source, feature_names=NAMES, name="test")
    source[0, 0] = 99
    assert source.flags.writeable


def test_split_without_target_has_no_labels():
    split = Split(X, feature_names=NAMES, name="train")
    assert split.y is None and split.y_encoded is None


def test_regression_split_uses_the_target_as_encoded_target():
    target = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
    split = Split(X, target, feature_names=NAMES, name="train")
    assert split.y_encoded is split.y


def test_slicing_returns_a_split_of_the_selected_rows():
    head = make_split("test")[:3]
    assert isinstance(head, Split)
    assert head.name == "test"
    np.testing.assert_array_equal(head.X, X[:3])
    np.testing.assert_array_equal(head.y_encoded, Y_ENCODED[:3])
    assert not head.X.flags.writeable


def test_indexing_one_row_keeps_two_dimensions():
    assert make_split()[1].X.shape == (1, 3)


def test_fingerprint_depends_on_the_feature_values():
    same = Split(X.copy(), feature_names=NAMES, name="test")
    changed = X.copy()
    changed[0, 0] = -1
    assert make_split().fingerprint == same.fingerprint
    assert (
        make_split().fingerprint
        != Split(changed, feature_names=NAMES, name="test").fingerprint
    )


def test_fingerprint_of_object_features_is_stable():
    data = np.array([["a", 1.0], ["b", np.nan]], dtype=object)
    first = Split(data, feature_names=("c", "d"), name="train")
    second = Split(data.copy(), feature_names=("c", "d"), name="train")
    assert first.fingerprint == second.fingerprint


def test_unknown_split_name_is_refused():
    with pytest.raises(ValueError, match="name must be one of"):
        Split(X, feature_names=NAMES, name="holdout")


def test_repr_names_the_split_and_its_size():
    assert repr(make_split("val")) == "Split(name='val', rows=4, features=3)"
