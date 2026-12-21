import numpy as np
import pytest
from sklearn import linear_model as sk

import kittenlearn as kl
from kittenlearn.datasets import make_regression
from kittenlearn.linear_model import LinearRegression, Ridge
from kittenlearn.preprocessing import StandardScaler


def standardised():
    return (
        make_regression(200, n_features=5, noise=1.0, seed=4)
        .split(seed=4)
        .preprocess(StandardScaler())
    )


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0, 100.0])
def test_coefficients_match_sklearn(alpha):
    ds = standardised()
    ours = Ridge(alpha=alpha, max_iter=3000).fit(ds)
    reference = sk.Ridge(alpha=alpha).fit(ds.train.X, ds.train.y)
    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=1e-2, atol=1e-2)
    assert ours.intercept_ == pytest.approx(reference.intercept_, abs=1e-2)


def test_default_settings_match_sklearn():
    ds = standardised()
    ours = Ridge().fit(ds)
    reference = sk.Ridge().fit(ds.train.X, ds.train.y)
    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=1e-2, atol=1e-2)


def test_larger_alpha_shrinks_the_coefficients():
    ds = standardised()
    norms = [np.linalg.norm(Ridge(alpha=a).fit(ds).coef_) for a in (0.0, 10.0, 100.0)]
    assert norms[0] > norms[1] > norms[2]


def test_zero_alpha_equals_linear_regression():
    ds = standardised()
    np.testing.assert_array_equal(
        Ridge(alpha=0.0).fit(ds).coef_, LinearRegression().fit(ds).coef_
    )


def test_negative_alpha_is_refused():
    with pytest.raises(ValueError, match="alpha must be a number >= 0, got -1"):
        Ridge(alpha=-1).fit(np.eye(3), np.arange(3.0))


def test_save_and_load_keeps_alpha_and_predictions(tmp_path):
    ds = standardised()
    model = Ridge(alpha=5.0).fit(ds)
    model.save(tmp_path / "ridge.kl")
    loaded = kl.load(tmp_path / "ridge.kl")
    assert loaded.alpha == 5.0
    np.testing.assert_array_equal(loaded.predict(ds.test), model.predict(ds.test))
