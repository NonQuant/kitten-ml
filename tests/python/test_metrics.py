import numpy as np
import pytest
from sklearn import metrics as sk

from kittenlearn import metrics
from kittenlearn.exceptions import DataError, NaNError, ShapeError

RNG = np.random.default_rng(1)
NAMES = np.array(["cat", "dog", "owl"])
TRUTH = NAMES[RNG.integers(0, 3, 150)]
PREDICTION = np.where(RNG.random(150) < 0.6, TRUTH, NAMES[RNG.integers(0, 3, 150)])
BINARY_TRUTH = RNG.integers(0, 2, 150)
BINARY_PREDICTION = np.where(RNG.random(150) < 0.8, BINARY_TRUTH, 1 - BINARY_TRUTH)
PROBABILITIES = RNG.dirichlet(np.ones(3), 150)


def test_accuracy_score_matches_sklearn_on_string_labels():
    assert metrics.accuracy_score(TRUTH, PREDICTION) == pytest.approx(
        sk.accuracy_score(TRUTH, PREDICTION)
    )


@pytest.mark.parametrize("name", ["precision_score", "recall_score", "f1_score"])
@pytest.mark.parametrize("average", ["macro", None])
def test_class_scores_match_sklearn_for_multiclass(name, average):
    ours = getattr(metrics, name)(TRUTH, PREDICTION, average=average)
    reference = getattr(sk, name)(TRUTH, PREDICTION, average=average)
    np.testing.assert_allclose(ours, reference)


@pytest.mark.parametrize("name", ["precision_score", "recall_score", "f1_score"])
@pytest.mark.parametrize("pos_label", [0, 1])
def test_binary_scores_match_sklearn(name, pos_label):
    ours = getattr(metrics, name)(BINARY_TRUTH, BINARY_PREDICTION, pos_label=pos_label)
    reference = getattr(sk, name)(BINARY_TRUTH, BINARY_PREDICTION, pos_label=pos_label)
    assert ours == pytest.approx(reference)


def test_binary_average_refuses_more_than_two_labels():
    with pytest.raises(ValueError, match="average='macro'"):
        metrics.precision_score(TRUTH, PREDICTION)


def test_unknown_pos_label_is_refused():
    with pytest.raises(ValueError, match="pos_label='yes'"):
        metrics.recall_score(BINARY_TRUTH, BINARY_PREDICTION, pos_label="yes")


def test_never_predicted_class_scores_zero_precision():
    scores = metrics.precision_score(["a", "b", "b"], ["a", "a", "a"], average=None)
    np.testing.assert_allclose(scores, [1 / 3, 0])


def test_confusion_matrix_matches_sklearn_with_given_label_order():
    labels = ["owl", "cat", "dog"]
    np.testing.assert_array_equal(
        metrics.confusion_matrix(TRUTH, PREDICTION, labels=labels),
        sk.confusion_matrix(TRUTH, PREDICTION, labels=labels),
    )


def test_confusion_matrix_keeps_labels_that_only_appear_in_one_input():
    np.testing.assert_array_equal(
        metrics.confusion_matrix([1, 1, 2], [1, 3, 3]),
        [[1, 0, 1], [0, 0, 1], [0, 0, 0]],
    )


def test_roc_auc_matches_sklearn_for_binary_scores():
    scores = PROBABILITIES[:, 0]
    assert metrics.roc_auc_score(BINARY_TRUTH, scores) == pytest.approx(
        sk.roc_auc_score(BINARY_TRUTH, scores)
    )


def test_roc_auc_accepts_two_probability_columns():
    probabilities = np.column_stack([1 - PROBABILITIES[:, 0], PROBABILITIES[:, 0]])
    assert metrics.roc_auc_score(BINARY_TRUTH, probabilities) == pytest.approx(
        sk.roc_auc_score(BINARY_TRUTH, PROBABILITIES[:, 0])
    )


def test_roc_auc_one_vs_rest_matches_sklearn():
    assert metrics.roc_auc_score(
        TRUTH, PROBABILITIES, multi_class="ovr"
    ) == pytest.approx(sk.roc_auc_score(TRUTH, PROBABILITIES, multi_class="ovr"))


def test_roc_auc_needs_multi_class_for_three_classes():
    with pytest.raises(ValueError, match="multi_class='ovr'"):
        metrics.roc_auc_score(TRUTH, PROBABILITIES)


def test_roc_auc_refuses_a_single_class():
    with pytest.raises(ValueError, match="both positive and negative"):
        metrics.roc_auc_score([1, 1, 1], [0.1, 0.2, 0.3], labels=[0, 1])


@pytest.mark.parametrize(
    "name",
    [
        "mean_squared_error",
        "root_mean_squared_error",
        "mean_absolute_error",
        "r2_score",
    ],
)
@pytest.mark.parametrize("n_outputs", [None, 2])
def test_regression_metrics_match_sklearn(name, n_outputs):
    shape = 80 if n_outputs is None else (80, n_outputs)
    truth = RNG.normal(size=shape)
    prediction = truth + RNG.normal(scale=0.3, size=shape)
    assert getattr(metrics, name)(truth, prediction) == pytest.approx(
        getattr(sk, name)(truth, prediction)
    )


def test_metrics_refuse_inputs_of_different_length():
    with pytest.raises(ShapeError, match="same length"):
        metrics.accuracy_score([1, 2, 3], [1, 2])
    with pytest.raises(ShapeError, match="same shape"):
        metrics.mean_squared_error([1.0, 2.0], [1.0])


def test_metrics_refuse_missing_and_non_numeric_values():
    with pytest.raises(NaNError, match="y_pred has missing values"):
        metrics.f1_score([0.0, 1.0], [0.0, np.nan])
    with pytest.raises(DataError, match="y_true must be numeric"):
        metrics.r2_score(["a", "b"], [1.0, 2.0])
