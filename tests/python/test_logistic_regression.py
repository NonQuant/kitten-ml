import numpy as np
import pytest
from sklearn import linear_model as sk

import kittenlearn as kl
from kittenlearn import Dataset
from kittenlearn.datasets import make_blobs
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.preprocessing import StandardScaler

# At the default learning rate 1000 steps stop short of the optimum; a larger
# step converges, so the parity tests compare optima.
CONVERGED = {"learning_rate": 1.0, "max_iter": 5000}


def blobs(centers, seed=1):
    return (
        make_blobs(400, centers=centers, n_features=4, cluster_std=3.0, seed=seed)
        .split(seed=seed)
        .preprocess(StandardScaler())
    )


def sklearn_model(ds, C=1.0):
    # scikit-learn 1.10 replaced C with alpha = 1 / C.
    uses_alpha = "alpha" in sk.LogisticRegression().get_params()
    penalty = {"alpha": 1 / C} if uses_alpha else {"C": C}
    return sk.LogisticRegression(**penalty).fit(ds.train.X, ds.train.y)


@pytest.mark.parametrize("centers", [2, 3, 4])
@pytest.mark.parametrize("C", [0.1, 1.0, 10.0])
def test_predictions_and_probabilities_match_sklearn(centers, C):
    ds = blobs(centers)
    ours = LogisticRegression(C=C, **CONVERGED).fit(ds)
    reference = sklearn_model(ds, C)
    assert np.mean(ours.predict(ds.test) == reference.predict(ds.test.X)) >= 0.98
    np.testing.assert_allclose(
        ours.predict_proba(ds.test), reference.predict_proba(ds.test.X), atol=2e-2
    )


@pytest.mark.parametrize("centers", [2, 3])
def test_coefficients_use_the_sklearn_layout(centers):
    ds = blobs(centers)
    ours = LogisticRegression(**CONVERGED).fit(ds)
    reference = sklearn_model(ds)
    assert ours.coef_.shape == reference.coef_.shape
    np.testing.assert_allclose(ours.coef_, reference.coef_, atol=5e-2)
    np.testing.assert_allclose(ours.intercept_, reference.intercept_, atol=5e-2)


def test_default_settings_agree_with_sklearn_predictions():
    ds = blobs(3)
    ours = LogisticRegression().fit(ds)
    assert (
        np.mean(ours.predict(ds.test) == sklearn_model(ds).predict(ds.test.X)) >= 0.98
    )


def test_string_labels_round_trip_through_fit_and_predict():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 2))
    labels = np.array(["setosa", "versicolor", "virginica"])[
        np.digitize(X[:, 0] + X[:, 1], [-0.7, 0.7])
    ]
    model = LogisticRegression().fit(Dataset(X, labels).split(seed=2))
    assert set(model.predict(X)) <= set(labels)
    assert np.mean(model.predict(X) == labels) > 0.9


def test_probabilities_follow_classes_order_and_sum_to_one():
    ds = blobs(3)
    probabilities = LogisticRegression().fit(ds).predict_proba(ds.val)
    assert probabilities.shape == (len(ds.val), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-5)


def test_smaller_C_shrinks_the_coefficients():
    ds = blobs(3)
    norms = [
        np.linalg.norm(LogisticRegression(C=c).fit(ds).coef_) for c in (10, 1, 0.1)
    ]
    assert norms[0] > norms[1] > norms[2]


def test_non_positive_C_is_refused():
    with pytest.raises(ValueError, match="C must be a number > 0, got 0"):
        LogisticRegression(C=0).fit(np.eye(4), [0, 1, 0, 1])


def test_evaluate_reports_binary_metrics():
    ds = blobs(2)
    report = LogisticRegression().fit(ds).evaluate(ds.val)
    assert report["accuracy"] > 0.8
    assert 0.5 < report["roc_auc"] <= 1


def test_save_and_load_predicts_identically(tmp_path):
    ds = blobs(3)
    model = LogisticRegression(C=0.5).fit(ds)
    model.save(tmp_path / "logistic.kl")
    loaded = kl.load(tmp_path / "logistic.kl")
    np.testing.assert_array_equal(
        loaded.predict_proba(ds.test), model.predict_proba(ds.test)
    )
