import numpy as np
import pytest

from kittenlearn.exceptions import DataError, NaNError, NotFittedError, ShapeError
from kittenlearn.utils import check_array, check_is_fitted, check_X_y


def test_features_are_converted_and_labels_keep_their_dtype():
    X, y = check_X_y([[1, 2], [3, 4]], ["cat", "dog"])
    assert X.dtype == np.float32
    np.testing.assert_array_equal(y, ["cat", "dog"])


def test_copy_never_shares_memory_with_the_caller():
    X = np.zeros((2, 2), dtype=np.float32)
    y = np.zeros(2)
    checked_X, checked_y = check_X_y(X, y, copy=True)
    assert not np.shares_memory(checked_X, X)
    assert not np.shares_memory(checked_y, y)


def test_different_lengths_are_refused():
    with pytest.raises(ShapeError, match="got 2 and 3"):
        check_X_y([[1], [2]], [1, 2, 3])


@pytest.mark.parametrize(
    "y, message",
    [([[1], [2]], "y must be 1-D"), ([], "y must not be empty")],
)
def test_malformed_targets_are_refused(y, message):
    with pytest.raises(DataError, match=message):
        check_X_y([[1], [2]], y)


def test_infinite_targets_are_refused():
    with pytest.raises(DataError, match="infinity"):
        check_X_y([[1], [2]], [1.0, np.inf])


@pytest.mark.parametrize(
    "y",
    [
        [1.0, np.nan],
        ["a", None],
        np.array(["a", np.nan], dtype=object),
        np.array(["2026-01-01", "NaT"], dtype="datetime64[D]"),
    ],
    ids=["float", "none", "object-nan", "nat"],
)
def test_missing_targets_are_refused(y):
    with pytest.raises(NaNError, match="y has missing values"):
        check_X_y([[1], [2]], y)


def test_pandas_missing_labels_are_refused():
    pd = pytest.importorskip("pandas")
    with pytest.raises(NaNError):
        check_X_y([[1], [2]], pd.Series(["a", pd.NA], dtype="string"))


def test_one_dimensional_features_come_with_reshape_advice():
    with pytest.raises(DataError, match=r"X\.reshape\(-1, 1\)"):
        check_array([1.0, 2.0])


class Model:
    def __init__(self):
        self.alpha = 1.0

    def fit(self):
        self.coef_ = 0.0


def test_an_unfitted_estimator_is_refused():
    with pytest.raises(NotFittedError, match="Model is not fitted yet"):
        check_is_fitted(Model())


def test_a_fitted_estimator_passes():
    model = Model()
    model.fit()
    check_is_fitted(model)
