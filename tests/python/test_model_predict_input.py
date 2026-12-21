import numpy as np
import pandas as pd
import pytest
from doubles import MeanRegressor, NearestMeanClassifier

from kittenlearn import Dataset
from kittenlearn.exceptions import (
    DataError,
    FeatureMismatchError,
    NaNError,
    NotFittedError,
    ShapeError,
)
from kittenlearn.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler

RNG = np.random.default_rng(2)
FRAME = pd.DataFrame(
    {
        "age": RNG.normal(50, 10, 80),
        "colour": RNG.choice(["red", "blue"], 80),
        "dose": RNG.normal(5, 2, 80),
    }
)
FRAME.loc[::7, "dose"] = np.nan
LABELS = np.where(FRAME["age"] > 50, "old", "young")


def raw_and_preprocessed():
    raw = Dataset(FRAME, LABELS).split(seed=3)
    steps = (SimpleImputer(strategy="median"), OneHotEncoder(), StandardScaler())
    return raw, raw.preprocess(*steps)


@pytest.mark.guard("G17")
def test_predict_on_raw_rows_equals_predict_on_the_preprocessed_split():
    raw, ds = raw_and_preprocessed()
    model = NearestMeanClassifier().fit(ds)
    test_rows = pd.DataFrame(raw.test.X, columns=list(raw.feature_names))
    np.testing.assert_array_equal(model.predict(test_rows), model.predict(ds.test))
    np.testing.assert_array_equal(model.predict(raw.test.X), model.predict(ds.test))


def test_split_is_not_preprocessed_again():
    _, ds = raw_and_preprocessed()
    model = NearestMeanClassifier().fit(ds)
    assert model._predict_input(ds.val).tolist() == ds.val.X.tolist()


@pytest.mark.guard("G8")
def test_predict_refuses_a_different_column_count():
    model = MeanRegressor().fit(np.ones((5, 3)), np.arange(5.0))
    with pytest.raises(ShapeError, match="fitted on 3 columns"):
        model.predict(np.ones((2, 4)))


@pytest.mark.guard("G8")
def test_predict_refuses_reordered_column_names():
    frame = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [4.0, 3, 2, 1]})
    model = MeanRegressor().fit(frame, np.arange(4.0))
    with pytest.raises(FeatureMismatchError, match="in a different order"):
        model.predict(frame[["b", "a"]])


@pytest.mark.guard("G8")
def test_preprocessing_steps_check_raw_column_names():
    _, ds = raw_and_preprocessed()
    model = NearestMeanClassifier().fit(ds)
    with pytest.raises(FeatureMismatchError):
        model.predict(FRAME[["dose", "colour", "age"]])


def test_predict_refuses_a_whole_dataset():
    _, ds = raw_and_preprocessed()
    model = NearestMeanClassifier().fit(ds)
    with pytest.raises(DataError, match="such as ds.test"):
        model.predict(ds)


def test_predict_before_fit_raises_not_fitted():
    with pytest.raises(NotFittedError):
        MeanRegressor().predict(np.ones((2, 2)))


def test_predict_refuses_missing_values_unless_allowed_at_fit():
    model = NearestMeanClassifier().fit(np.eye(4), [0, 1, 0, 1])
    rows = np.eye(4)
    rows[0, 0] = np.nan
    with pytest.raises(NaNError, match="column 'x0'"):
        model.predict(rows)


def test_predict_passes_missing_values_to_a_model_fitted_with_allow_nan():
    features = np.arange(20.0).reshape(10, 2)
    features[::3, 1] = np.nan
    ds = Dataset(features, np.arange(10.0), task="regression", allow_nan=True)
    model = MeanRegressor().fit(ds)
    assert model.predict(features).shape == (10,)
