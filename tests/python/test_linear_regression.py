import numpy as np
import pytest
from sklearn import linear_model as sk

import kittenlearn as kl
from kittenlearn.datasets import make_regression
from kittenlearn.exceptions import DivergenceError, NotFittedError, TaskMismatchError
from kittenlearn.linear_model import LinearRegression
from kittenlearn.preprocessing import StandardScaler


def standardised():
    return (
        make_regression(300, n_features=4, noise=0.5, seed=3)
        .split(seed=3)
        .preprocess(StandardScaler())
    )


def test_predictions_match_sklearn_on_standardised_data():
    ds = standardised()
    ours = LinearRegression().fit(ds)
    reference = sk.LinearRegression().fit(ds.train.X, ds.train.y)
    np.testing.assert_allclose(
        ours.predict(ds.test), reference.predict(ds.test.X), rtol=1e-2, atol=1e-2
    )


def test_coefficients_match_sklearn():
    ds = standardised()
    ours = LinearRegression().fit(ds)
    reference = sk.LinearRegression().fit(ds.train.X, ds.train.y)
    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=1e-2)
    assert ours.intercept_ == pytest.approx(reference.intercept_, rel=1e-2)


def test_predict_returns_one_value_per_row():
    ds = standardised()
    prediction = LinearRegression().fit(ds).predict(ds.val)
    assert prediction.shape == (len(ds.val),)
    assert prediction.dtype == np.float32


def test_same_data_gives_identical_weights():
    ds = standardised()
    np.testing.assert_array_equal(
        LinearRegression().fit(ds).coef_, LinearRegression().fit(ds).coef_
    )


def test_save_and_load_predicts_identically(tmp_path):
    ds = standardised()
    model = LinearRegression(max_iter=200).fit(ds)
    model.save(tmp_path / "linear.kl")
    loaded = kl.load(tmp_path / "linear.kl")
    np.testing.assert_array_equal(loaded.predict(ds.test), model.predict(ds.test))
    assert loaded.max_iter == 200


def test_exploding_learning_rate_raises_divergence():
    X = np.arange(40.0).reshape(20, 2) * 100
    with pytest.raises(DivergenceError, match="lower learning_rate"):
        LinearRegression(learning_rate=10.0).fit(X, X.sum(axis=1))


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"learning_rate": 0}, "learning_rate must be a number > 0, got 0"),
        ({"max_iter": 2.5}, "max_iter must be an integer > 0, got 2.5"),
    ],
)
def test_invalid_parameters_are_named(params, message):
    with pytest.raises(ValueError, match=message):
        LinearRegression(**params).fit(np.eye(3), np.arange(3.0))


def test_coef_before_fit_raises_not_fitted():
    with pytest.raises(NotFittedError):
        LinearRegression().coef_


def test_classification_dataset_is_refused():
    with pytest.raises(TaskMismatchError):
        LinearRegression().fit(kl.datasets.make_blobs(30, centers=2))
