import copy

import numpy as np
import pytest
from doubles import ColumnMeans, MeanRegressor, NearestMeanClassifier, ValWatcher

from kittenlearn import Dataset
from kittenlearn.datasets import Split
from kittenlearn.exceptions import (
    DataError,
    NaNError,
    NaNNotSupportedError,
    TaskMismatchError,
)
from kittenlearn.preprocessing import StandardScaler

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 3)).astype(np.float32)
LABELS = np.array(["no", "yes"])[(X[:, 0] > 0).astype(int)]
TARGET = X @ np.array([1.0, 2.0, -1.0])


def classification():
    return Dataset(X, LABELS).split(seed=1)


def regression():
    return Dataset(X, TARGET).split(seed=1)


def test_fit_on_dataset_trains_on_the_training_rows_only():
    ds = regression()
    model = MeanRegressor().fit(ds)
    assert model.trained_rows_ == len(ds.train)
    assert model.mean_ == pytest.approx(ds.train.y.mean())


def test_fit_records_features_preprocessing_and_classes():
    ds = classification().preprocess(StandardScaler())
    model = NearestMeanClassifier().fit(ds)
    assert model.n_features_in_ == 3
    assert list(model.feature_names_in_) == ["x0", "x1", "x2"]
    assert model.preprocessing_ == ds.preprocessing
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])


def test_fit_on_arrays_wraps_them_in_an_unsplit_dataset():
    model = NearestMeanClassifier().fit(X, LABELS)
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    assert model.preprocessing_ == ()
    assert MeanRegressor().fit(X, TARGET).trained_rows_ == len(X)


def test_fit_on_arrays_takes_the_task_from_the_model_type():
    integer_target = np.arange(60)
    assert MeanRegressor().fit(X, integer_target).mean_ == pytest.approx(29.5)
    many_labels = np.arange(60) % 30
    assert len(NearestMeanClassifier().fit(X, many_labels).classes_) == 30


def test_unsupervised_model_ignores_the_target():
    model = ColumnMeans().fit(classification())
    assert model.means_.shape == (3,)
    assert not hasattr(model, "classes_")
    assert ColumnMeans().fit(X).means_.shape == (3,)


@pytest.mark.guard("G3")
def test_fit_never_reads_the_test_split():
    ds = regression()
    corrupted = copy.copy(ds)
    garbage = np.full_like(ds.test.X, 1e6)
    corrupted._splits = {
        **ds._splits,
        "test": Split(
            garbage, ds.test.y * 0, feature_names=ds.feature_names, name="test"
        ),
    }
    assert MeanRegressor().fit(corrupted).mean_ == MeanRegressor().fit(ds).mean_


@pytest.mark.guard("G3")
def test_fit_reads_val_only_for_models_that_ask_for_it():
    ds = regression()
    assert ValWatcher().fit(ds).val_rows_ == len(ds.val)
    assert ValWatcher().fit(Dataset(X, TARGET).split(val=0)).val_rows_ == 0


def test_classifier_refuses_a_regression_dataset():
    with pytest.raises(TaskMismatchError, match="classifier but the dataset task"):
        NearestMeanClassifier().fit(regression())


def test_regressor_refuses_a_classification_dataset():
    with pytest.raises(TaskMismatchError, match="regressor but the dataset task"):
        MeanRegressor().fit(classification())


def test_fit_refuses_a_split_and_asks_for_the_dataset():
    with pytest.raises(DataError, match="not its train split"):
        MeanRegressor().fit(regression().train)


def test_fit_refuses_y_next_to_a_dataset():
    with pytest.raises(DataError, match="y must be None"):
        MeanRegressor().fit(regression(), TARGET)


def test_supervised_fit_on_arrays_needs_y():
    with pytest.raises(DataError, match="needs y"):
        MeanRegressor().fit(X)


def test_fit_refuses_text_columns():
    table = np.array([["a", 1.0], ["b", 2.0], ["a", 3.0], ["b", 4.0]], dtype=object)
    with pytest.raises(DataError, match="OneHotEncoder"):
        MeanRegressor().fit(table, np.arange(4.0))


@pytest.mark.guard("G16")
def test_missing_values_are_refused_by_default():
    features = X.copy()
    features[::2, 2] = np.nan
    with pytest.raises(NaNError, match="column 'x2'.*SimpleImputer"):
        MeanRegressor().fit(Dataset(features, TARGET).split())


@pytest.mark.guard("G16")
def test_allow_nan_works_only_for_models_that_support_it():
    features = X.copy()
    features[:, 1] = np.where(X[:, 1] > 1, np.nan, X[:, 1])
    ds = Dataset(features, LABELS, allow_nan=True).split(seed=1)
    with pytest.raises(NaNNotSupportedError, match="NearestMeanClassifier"):
        NearestMeanClassifier().fit(ds)
    regression_ds = Dataset(features, TARGET, allow_nan=True).split(seed=1)
    assert MeanRegressor().fit(regression_ds).trained_rows_ == len(regression_ds.train)
