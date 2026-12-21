import warnings

import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.datasets import make_moons, make_regression
from kittenlearn.exceptions import (
    DataLeakageError,
    RepeatedTestEvaluationWarning,
    TaskMismatchError,
)
from kittenlearn.linear_model import LinearRegression, LogisticRegression
from kittenlearn.neighbors import KNeighborsClassifier
from kittenlearn.preprocessing import StandardScaler
from kittenlearn.tree import DecisionTreeClassifier


def fitted_classifiers():
    ds = make_moons(300, noise=0.2, seed=14).split(seed=14).preprocess(StandardScaler())
    models = [
        LogisticRegression().fit(ds),
        DecisionTreeClassifier(max_depth=4).fit(ds),
        KNeighborsClassifier(7).fit(ds),
    ]
    return models, ds


def test_compare_reports_one_row_per_model_with_fit_seconds():
    models, ds = fitted_classifiers()
    report = kl.compare(models, ds.val)
    assert report.rows == (
        "LogisticRegression",
        "DecisionTreeClassifier",
        "KNeighborsClassifier",
    )
    assert report.metrics[-1] == "fit_seconds"
    assert all(seconds > 0 for seconds in report["fit_seconds"].values())


def test_compare_values_equal_each_models_own_evaluation():
    models, ds = fitted_classifiers()
    report = kl.compare(models, ds.val, metrics=["accuracy", "f1"])
    for model in models:
        own = model.evaluate(ds.val, metrics=["accuracy", "f1"])
        assert report[type(model).__name__, "f1"] == own["f1"]


def test_models_of_the_same_class_are_told_apart():
    _, ds = fitted_classifiers()
    models = [LogisticRegression(C=c).fit(ds) for c in (0.1, 10.0)]
    assert kl.compare(models, ds.val).rows == (
        "LogisticRegression(C=0.1)",
        "LogisticRegression(C=10.0)",
    )


def test_compare_refuses_the_training_split():
    models, ds = fitted_classifiers()
    with pytest.raises(DataLeakageError):
        kl.compare(models, ds.train)


def test_compare_counts_towards_repeated_test_evaluation():
    models, ds = fitted_classifiers()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kl.compare(models, ds.test)
    with pytest.warns(RepeatedTestEvaluationWarning) as record:
        kl.compare(models, ds.test)
    assert len(record) == 3
    assert record[0].filename == __file__


def test_classifiers_and_regressors_cannot_be_mixed():
    models, ds = fitted_classifiers()
    regression = make_regression(50, seed=14)
    regressor = LinearRegression().fit(regression)
    with pytest.raises(TaskMismatchError, match="one kind"):
        kl.compare([models[0], regressor], ds.val)


def test_compare_needs_a_model():
    _, ds = fitted_classifiers()
    with pytest.raises(ValueError, match="at least one model"):
        kl.compare([], ds.val)


def test_fit_seconds_survive_save_and_load(tmp_path):
    models, ds = fitted_classifiers()
    models[0].save(tmp_path / "model.kl")
    loaded = kl.load(tmp_path / "model.kl")
    assert loaded.fit_seconds_ == models[0].fit_seconds_
    assert np.isfinite(kl.compare([loaded], ds.val)["fit_seconds"])
