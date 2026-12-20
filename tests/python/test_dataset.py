import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import DataError, ShapeError, SplitError

X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
Y = np.array([0.5, 1.5, 2.5, 3.5])


def test_numeric_features_become_float32():
    ds = kl.Dataset(X, Y)
    assert ds.train.X.dtype == np.float32
    np.testing.assert_array_equal(ds.train.X, X)


def test_lists_are_accepted():
    ds = kl.Dataset([[1, 2], [3, 4]], [0.0, 1.0])
    assert ds.train.X.shape == (2, 2)


def test_size_attributes_describe_the_data():
    ds = kl.Dataset(X, Y)
    assert (ds.n_samples, ds.n_features) == (4, 2)


def test_feature_names_default_to_positions():
    assert kl.Dataset(X, Y).feature_names == ("x0", "x1")


def test_feature_names_can_be_given():
    ds = kl.Dataset(X, Y, feature_names=["age", "height"])
    assert ds.feature_names == ds.train.feature_names == ("age", "height")


def test_feature_names_come_from_data_frame_columns():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(X, columns=["a", "b"])
    assert kl.Dataset(frame, Y).feature_names == ("a", "b")


def test_text_columns_are_kept_as_objects():
    ds = kl.Dataset([["red", 1.0], ["blue", None]], [0.0, 1.0])
    assert ds.train.X.dtype == object
    assert ds.train.X[0, 1] == 1.0
    assert np.isnan(ds.train.X[1, 1])


def test_numbers_in_an_object_array_become_float32():
    data = np.array([[1, None], [2, 3.5]], dtype=object)
    ds = kl.Dataset(data, [0.0, 1.0])
    assert ds.train.X.dtype == np.float32
    assert np.isnan(ds.train.X[0, 1])


def test_unsupervised_dataset_has_no_target():
    ds = kl.Dataset(X)
    assert ds.train.y is None


def test_allow_nan_is_recorded():
    assert kl.Dataset(X).allow_nan is False
    assert kl.Dataset(X, allow_nan=True).allow_nan is True


def test_unsplit_dataset_holds_every_row_in_train():
    ds = kl.Dataset(X, Y)
    assert not ds.is_split
    assert len(ds.train) == 4
    assert ds.preprocessing == ()


@pytest.mark.parametrize("name", ["val", "test"])
def test_unsplit_dataset_has_no_held_out_split(name):
    with pytest.raises(SplitError, match="call ds = ds.split"):
        getattr(kl.Dataset(X, Y), name)


@pytest.mark.guard("G10")
def test_editing_the_callers_arrays_does_not_reach_the_dataset():
    features, target = X.astype(np.float32), Y.copy()
    ds = kl.Dataset(features, target)
    features[0, 0] = 100
    target[0] = 100
    assert ds.train.X[0, 0] == 1
    assert ds.train.y[0] == 0.5


@pytest.mark.guard("G10")
def test_editing_a_callers_object_array_does_not_reach_the_dataset():
    features = np.array([["a", 1.0], ["b", 2.0]], dtype=object)
    ds = kl.Dataset(features, [0.0, 1.0])
    features[0, 0] = "changed"
    assert ds.train.X[0, 0] == "a"


@pytest.mark.parametrize(
    "features, message",
    [
        ([1.0, 2.0], "must be 2-D"),
        ([[1, 2], [3]], "rectangular"),
        (np.zeros((0, 2)), "must not be empty"),
        ([[np.inf, 1.0]], "infinity"),
        (np.array([[1 + 1j]]), "numeric or text"),
    ],
)
def test_malformed_features_are_refused(features, message):
    with pytest.raises(DataError, match=message):
        kl.Dataset(features)


def test_mismatched_row_counts_are_refused():
    with pytest.raises(ShapeError, match="got 4 and 3"):
        kl.Dataset(X, Y[:3])


def test_two_dimensional_target_is_refused():
    with pytest.raises(DataError, match="y must be 1-D"):
        kl.Dataset(X, Y.reshape(-1, 1))


def test_wrong_number_of_feature_names_is_refused():
    with pytest.raises(ShapeError, match="has 1 names but X has 2 columns"):
        kl.Dataset(X, Y, feature_names=["a"])


def test_duplicate_feature_names_are_refused():
    with pytest.raises(DataError, match=r"duplicates \['a'\]"):
        kl.Dataset(X, Y, feature_names=["a", "a"])
