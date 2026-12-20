import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import DataError, DataLeakageError, NotFittedError
from kittenlearn.preprocessing import SimpleImputer

NAN = np.nan
X = np.array(
    [[1, 2, NAN], [NAN, 2, 4], [7, NAN, 4], [3, 8, 6], [5, 2, NAN]], dtype=np.float32
)
MIXED = np.array([["red", 1.0], [NAN, 3.0], ["blue", NAN], ["red", 5.0]], dtype=object)


@pytest.mark.parametrize("strategy", ["mean", "median", "most_frequent", "constant"])
def test_numeric_imputation_matches_scikit_learn(strategy):
    impute = pytest.importorskip("sklearn.impute")
    fill_value = 0 if strategy == "constant" else None
    reference = impute.SimpleImputer(strategy=strategy, fill_value=fill_value).fit(X)
    ours = SimpleImputer(strategy=strategy).fit(X)
    expected = np.asarray(reference.statistics_, dtype=np.float64)
    np.testing.assert_allclose(ours.statistics_, expected, rtol=1e-6)
    np.testing.assert_allclose(ours.transform(X), reference.transform(X), rtol=1e-6)


def test_output_is_float32_without_missing_values():
    filled = SimpleImputer().fit_transform(X)
    assert filled.dtype == np.float32
    assert not np.isnan(filled).any()


def test_constant_uses_the_fill_value():
    filled = SimpleImputer(strategy="constant", fill_value=-1).fit_transform(X)
    assert filled[1, 0] == -1


@pytest.mark.guard("G1")
def test_fill_values_come_from_the_fitted_rows_only():
    imputer = SimpleImputer().fit(X[:2])
    filled = imputer.transform(np.array([[NAN, NAN, NAN]]))
    np.testing.assert_array_equal(filled, [[1, 2, 4]])


def test_mean_leaves_complete_text_columns_alone():
    data = np.array([["a", 1.0], ["b", NAN], ["a", 3.0]], dtype=object)
    filled = SimpleImputer().fit_transform(data)
    assert filled.dtype == object
    assert filled[1, 1] == 2.0
    assert filled[0, 0] == "a"


def test_most_frequent_fills_text_columns():
    filled = SimpleImputer(strategy="most_frequent").fit_transform(MIXED)
    assert filled[1, 0] == "red"
    assert filled[2, 1] == 1.0


def test_most_frequent_breaks_text_ties_toward_the_smallest():
    data = np.array([["b"], ["a"], [NAN]], dtype=object)
    assert SimpleImputer(strategy="most_frequent").fit_transform(data)[2, 0] == "a"


def test_constant_fills_text_columns_with_a_marker():
    filled = SimpleImputer(strategy="constant").fit_transform(MIXED)
    assert filled[1, 0] == "missing_value"
    assert filled[2, 1] == 0.0


def test_filled_object_table_becomes_float32_once_numeric():
    data = np.array([[1, None], [2, 3.0]], dtype=object)
    imputer = SimpleImputer().fit(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert imputer.transform(data).dtype == np.float32


def test_mean_cannot_fill_a_text_column_with_missing_values():
    with pytest.raises(DataError, match="text column 'x0'.*most_frequent"):
        SimpleImputer().fit(MIXED)


def test_mean_refuses_missing_text_seen_only_at_transform():
    imputer = SimpleImputer().fit(MIXED[[0, 2, 3]][:, :1].copy())
    with pytest.raises(DataError, match="text column 'x0'"):
        imputer.transform(MIXED[:2, :1])


def test_column_without_training_values_is_refused():
    with pytest.raises(DataError, match=r"columns \['x2'\] have no values"):
        SimpleImputer().fit(X[[0, 4]])


def test_unknown_strategy_is_refused():
    with pytest.raises(ValueError, match="strategy must be one of"):
        SimpleImputer(strategy="mode").fit(X)


def test_text_fill_value_is_refused_for_numeric_columns():
    with pytest.raises(ValueError, match="fill_value must be a number"):
        SimpleImputer(strategy="constant", fill_value="none").fit(X)


@pytest.mark.guard("G9")
def test_unfitted_imputer_raises():
    with pytest.raises(NotFittedError, match="SimpleImputer is not fitted"):
        SimpleImputer().transform(X)


@pytest.mark.guard("G1")
def test_fitting_on_the_validation_split_is_refused():
    rows = np.arange(40, dtype=np.float32).reshape(20, 2)
    ds = kl.Dataset(rows, np.linspace(0, 1, 20)).split()
    with pytest.raises(DataLeakageError):
        SimpleImputer().fit(ds.val)
