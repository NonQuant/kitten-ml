import warnings

import numpy as np
import pytest
from doubles import ColumnMeans, MeanRegressor, NearestMeanClassifier
from sklearn import metrics as sk

from kittenlearn import Dataset
from kittenlearn.exceptions import (
    DataError,
    DataLeakageError,
    RepeatedTestEvaluationWarning,
    TaskMismatchError,
)

RNG = np.random.default_rng(4)
X = RNG.normal(size=(120, 2)).astype(np.float32)
BINARY = np.where(X[:, 0] + 0.5 * RNG.normal(size=120) > 0, "spam", "ham")
MULTICLASS = np.digitize(X[:, 1], [-0.5, 0.5])
TARGET = 3 * X[:, 0] + RNG.normal(size=120)


def fitted(model, y):
    ds = Dataset(X, y).split(seed=5)
    return model.fit(ds), ds


def test_binary_report_uses_the_greater_label_as_positive():
    model, ds = fitted(NearestMeanClassifier(), BINARY)
    report = model.evaluate(ds.val)
    predicted = model.predict(ds.val)
    assert report.metrics == ("accuracy", "precision", "recall", "f1", "roc_auc")
    assert report["precision"] == pytest.approx(
        sk.precision_score(ds.val.y, predicted, pos_label="spam")
    )
    assert report["roc_auc"] == pytest.approx(
        sk.roc_auc_score(ds.val.y == "spam", model.predict_proba(ds.val)[:, 1])
    )


def test_multiclass_report_uses_macro_averages_and_one_vs_rest_auc():
    model, ds = fitted(NearestMeanClassifier(), MULTICLASS)
    report = model.evaluate(ds.test)
    assert report["f1"] == pytest.approx(
        sk.f1_score(ds.test.y, model.predict(ds.test), average="macro")
    )
    assert report["roc_auc"] == pytest.approx(
        sk.roc_auc_score(ds.test.y, model.predict_proba(ds.test), multi_class="ovr")
    )


def test_regression_report_has_error_metrics_and_r2():
    model, ds = fitted(MeanRegressor(), TARGET)
    report = model.evaluate(ds.val)
    assert report.metrics == ("mse", "rmse", "mae", "r2")
    assert report["rmse"] == pytest.approx(np.sqrt(report["mse"]))


def test_metrics_argument_selects_metrics_by_name():
    model, ds = fitted(NearestMeanClassifier(), BINARY)
    assert model.evaluate(ds.val, metrics=["f1", "accuracy"]).metrics == (
        "f1",
        "accuracy",
    )


def test_unknown_and_mismatched_metric_names_are_refused():
    model, ds = fitted(NearestMeanClassifier(), BINARY)
    with pytest.raises(ValueError, match="unknown metric 'auc'"):
        model.evaluate(ds.val, metrics=["auc"])
    with pytest.raises(TaskMismatchError, match="'r2' does not apply"):
        model.evaluate(ds.val, metrics=["r2"])


@pytest.mark.guard("G15")
def test_evaluate_on_the_training_split_raises_data_leakage():
    model, ds = fitted(MeanRegressor(), TARGET)
    with pytest.raises(DataLeakageError, match="trained on these rows"):
        model.evaluate(ds.train)


def test_allow_train_data_overrides_the_training_data_guard():
    model, ds = fitted(MeanRegressor(), TARGET)
    assert "r2" in model.evaluate(ds.train, allow_train_data=True).metrics


@pytest.mark.guard("G15")
def test_second_evaluation_on_the_same_test_split_warns_with_the_count():
    model, ds = fitted(NearestMeanClassifier(), BINARY)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.evaluate(ds.test)
        model.evaluate(ds.val)
        model.evaluate(ds.val)
    with pytest.warns(RepeatedTestEvaluationWarning, match="evaluation 2 of"):
        model.evaluate(ds.test)
    with pytest.warns(RepeatedTestEvaluationWarning, match="evaluation 3 of"):
        model.evaluate(ds.test)


def test_evaluate_refuses_a_dataset_or_arrays():
    model, ds = fitted(MeanRegressor(), TARGET)
    with pytest.raises(DataError, match="ds.val or ds.test"):
        model.evaluate(ds)
    with pytest.raises(TypeError, match="score"):
        model.evaluate(X)


def test_unsupervised_models_cannot_be_evaluated():
    model = ColumnMeans().fit(Dataset(X, TARGET).split())
    with pytest.raises(TaskMismatchError, match="no target"):
        model.evaluate(Dataset(X, TARGET).split().test)


def test_score_gives_accuracy_for_classifiers_and_r2_for_regressors():
    classifier, _ = fitted(NearestMeanClassifier(), BINARY)
    assert classifier.score(X, BINARY) == pytest.approx(
        np.mean(classifier.predict(X) == BINARY)
    )
    regressor, _ = fitted(MeanRegressor(), TARGET)
    assert regressor.score(X, TARGET) == pytest.approx(
        sk.r2_score(TARGET, regressor.predict(X)), abs=1e-6
    )
