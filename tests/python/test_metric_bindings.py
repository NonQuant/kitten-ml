import numpy as np
import pytest
from sklearn import metrics

from kittenlearn import _core

RNG = np.random.default_rng(0)
TRUTH = RNG.integers(0, 3, 200).astype(np.int32)
PREDICTION = np.where(RNG.random(200) < 0.7, TRUTH, RNG.integers(0, 3, 200)).astype(
    np.int32
)
SCORES = RNG.random((200, 3))
SCORES /= SCORES.sum(axis=1, keepdims=True)
TARGET = RNG.normal(size=(200, 1))
ESTIMATE = TARGET + RNG.normal(scale=0.5, size=(200, 1))


def test_accuracy_matches_sklearn():
    assert _core.accuracy(TRUTH, PREDICTION) == pytest.approx(
        metrics.accuracy_score(TRUTH, PREDICTION)
    )


def test_confusion_matrix_matches_sklearn():
    counts, labels = _core.confusion_matrix(TRUTH, PREDICTION)
    np.testing.assert_array_equal(labels, [0, 1, 2])
    np.testing.assert_array_equal(counts, metrics.confusion_matrix(TRUTH, PREDICTION))


def test_class_scores_match_sklearn_per_class_scores():
    precision, recall, f1, support = _core.class_scores(TRUTH, PREDICTION, 3)
    expected = metrics.precision_recall_fscore_support(TRUTH, PREDICTION, average=None)
    for actual, reference in zip((precision, recall, f1, support), expected):
        np.testing.assert_allclose(actual, reference)
    assert _core.macro_average(f1) == pytest.approx(
        metrics.f1_score(TRUTH, PREDICTION, average="macro")
    )


def test_roc_auc_matches_sklearn_with_ties():
    positive = (TRUTH == 1).astype(np.int32)
    score = np.round(SCORES[:, 1], 1)
    assert _core.roc_auc(positive, score) == pytest.approx(
        metrics.roc_auc_score(positive, score)
    )


def test_one_vs_rest_roc_auc_matches_sklearn():
    assert _core.roc_auc_ovr(TRUTH, SCORES) == pytest.approx(
        metrics.roc_auc_score(TRUTH, SCORES, multi_class="ovr")
    )


@pytest.mark.parametrize(
    ("ours", "reference"),
    [
        ("mean_squared_error", metrics.mean_squared_error),
        ("mean_absolute_error", metrics.mean_absolute_error),
        ("root_mean_squared_error", metrics.root_mean_squared_error),
        ("r2_score", metrics.r2_score),
    ],
)
def test_regression_metrics_match_sklearn(ours, reference):
    assert getattr(_core, ours)(TARGET, ESTIMATE) == pytest.approx(
        reference(TARGET, ESTIMATE)
    )


def test_roc_auc_refuses_a_single_class():
    with pytest.raises(ValueError, match="both positive and negative"):
        _core.roc_auc(np.ones(4, dtype=np.int32), np.arange(4.0))


@pytest.mark.parametrize(
    ("model", "supported"),
    [
        (_core.KNNClassifier, True),
        (_core.KNNRegressor, True),
        (_core.DecisionTreeClassifier, True),
        (_core.DecisionTreeRegressor, True),
        (_core.LinearRegression, False),
        (_core.LogisticRegression, False),
        (_core.KMeans, False),
        (_core.PCA, False),
    ],
)
def test_models_declare_whether_they_support_nan(model, supported):
    assert model.supports_nan is supported


def test_l2_option_shrinks_linear_weights():
    X = RNG.normal(size=(50, 3)).astype(np.float32)
    y = (X @ np.array([[1.0], [-2.0], [0.5]])).astype(np.float32)
    plain = _core.LinearRegression(0.1, 500)
    ridge = _core.LinearRegression(0.1, 500, l2=1.0)
    plain.fit(X, y)
    ridge.fit(X, y)
    norm = np.linalg.norm
    assert norm(ridge.get_state()["coef"]) < norm(plain.get_state()["coef"])


def test_negative_l2_is_rejected():
    with pytest.raises(ValueError, match="l2"):
        _core.LogisticRegression(l2=-1.0)
