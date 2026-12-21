import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import DataError, DataLeakageError, NaNError, NotFittedError
from kittenlearn.preprocessing import OneHotEncoder

X = np.array(
    [[63.0, "m", "typical"], [41.0, "f", "atypical"], [57.0, "m", "none"]],
    dtype=object,
)
NAMES = ["age", "sex", "pain"]


def split():
    return kl.Dataset(X, feature_names=NAMES).train


def test_text_columns_are_encoded_in_place():
    encoded = OneHotEncoder().fit_transform(split())
    np.testing.assert_array_equal(
        encoded,
        [[63, 0, 1, 0, 0, 1], [41, 1, 0, 1, 0, 0], [57, 0, 1, 0, 1, 0]],
    )
    assert encoded.dtype == np.float32


def test_output_names_are_column_equals_value():
    names = OneHotEncoder().fit(split()).get_feature_names_out()
    assert names.tolist() == [
        "age",
        "sex=f",
        "sex=m",
        "pain=atypical",
        "pain=none",
        "pain=typical",
    ]


def test_categories_are_sorted_and_fixed_at_fit():
    encoder = OneHotEncoder().fit(split())
    assert encoder.columns_ == [1, 2]
    assert encoder.categories_[0].tolist() == ["f", "m"]


def test_columns_can_be_chosen_by_name_or_position():
    numbers = np.array([[1.0, 0.5], [2.0, 0.5], [1.0, 1.5]])
    by_position = OneHotEncoder(columns=[0]).fit_transform(numbers)
    np.testing.assert_array_equal(by_position, [[1, 0, 0.5], [0, 1, 0.5], [1, 0, 1.5]])
    by_name = OneHotEncoder(columns=["sex", "pain"]).fit(split())
    assert by_name.columns_ == [1, 2]


def test_unseen_category_raises_by_default():
    encoder = OneHotEncoder().fit(split())
    unseen = np.array([[50.0, "x", "none"]], dtype=object)
    with pytest.raises(DataError, match="category 'x', which was not seen"):
        encoder.transform(unseen)


def test_unseen_category_becomes_zeros_when_ignored():
    encoder = OneHotEncoder(handle_unknown="ignore").fit(split())
    unseen = np.array([[50.0, "x", "none"]], dtype=object)
    np.testing.assert_array_equal(encoder.transform(unseen), [[50, 0, 0, 0, 1, 0]])


def test_missing_category_points_to_the_imputer():
    data = X.copy()
    data[0, 1] = np.nan
    with pytest.raises(NaNError, match="column 'x1' has missing values.*SimpleImputer"):
        OneHotEncoder().fit(data)


def test_text_column_left_out_of_columns_is_refused():
    with pytest.raises(DataError, match="'pain' holds text but is not encoded"):
        OneHotEncoder(columns=["sex"]).fit_transform(split())


def test_unknown_column_is_refused():
    with pytest.raises(DataError, match="'colour', which is not a column"):
        OneHotEncoder(columns=["colour"]).fit(split())


def test_invalid_handle_unknown_is_refused():
    with pytest.raises(ValueError, match="handle_unknown must be"):
        OneHotEncoder(handle_unknown="skip").fit(split())


@pytest.mark.guard("G9")
def test_unfitted_encoder_raises():
    with pytest.raises(NotFittedError, match="OneHotEncoder is not fitted"):
        OneHotEncoder().transform(X)


@pytest.mark.guard("G1")
def test_fitting_on_the_test_split_is_refused():
    rows = np.array([[float(i), "ab"[i % 2]] for i in range(20)], dtype=object)
    ds = kl.Dataset(rows, np.linspace(0, 1, 20)).split()
    with pytest.raises(DataLeakageError):
        OneHotEncoder().fit(ds.test)
