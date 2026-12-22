import numpy as np
import pytest
from sklearn import metrics as sk

import kittenlearn as kl
from kittenlearn import Dataset, nn
from kittenlearn.datasets import make_blobs, make_regression
from kittenlearn.exceptions import (
    DataLeakageError,
    FeatureMismatchError,
    NotFittedError,
    RepeatedTestEvaluationWarning,
    TaskMismatchError,
)
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.neural_network import NeuralNet
from kittenlearn.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler

pd = pytest.importorskip("pandas")
RNG = np.random.default_rng(3)
FRAME = pd.DataFrame(
    {
        "age": np.where(np.arange(150) % 9 == 0, np.nan, RNG.normal(55, 9, 150)),
        "sex": np.where(np.arange(150) % 2 == 0, "m", "f"),
        "chol": RNG.normal(240, 40, 150),
    }
)
LABELS = np.where(FRAME["chol"] > 240, "yes", "no")


def raw():
    return Dataset(FRAME, LABELS).split(seed=3)


def prepared():
    return raw().preprocess(SimpleImputer(), OneHotEncoder(), StandardScaler())


def fitted(data, **options):
    return NeuralNet(nn.mlp([16]), lr=0.02, **options).fit(data, epochs=20, verbose=0)


def test_predictions_are_the_original_labels():
    ds = prepared()
    net = fitted(ds)
    predicted = net.predict(ds.test)
    assert set(predicted) <= {"no", "yes"}
    assert np.mean(predicted == ds.test.y) > 0.8
    np.testing.assert_array_equal(
        predicted, net.classes_[net.predict_proba(ds.test).argmax(axis=1)]
    )


@pytest.mark.guard("G17")
def test_raw_rows_and_the_preprocessed_split_get_the_same_predictions():
    ds = prepared()
    net = fitted(ds)
    rows = raw().test.X
    np.testing.assert_array_equal(net.predict(rows), net.predict(ds.test))
    np.testing.assert_array_equal(net.predict_proba(rows), net.predict_proba(ds.test))


@pytest.mark.parametrize("loss", [None, nn.BCEWithLogitsLoss()])
def test_probabilities_sum_to_one(loss):
    data = make_blobs(90, centers=3, seed=0).split(seed=0)
    probabilities = fitted(data, loss=loss).predict_proba(data.test)
    assert probabilities.shape == (len(data.test), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-5)


def test_regression_predicts_one_float_per_row():
    data = make_regression(200, n_features=3, seed=0).split(seed=0)
    net = fitted(data)
    predicted = net.predict(data.test)
    assert predicted.shape == (len(data.test),) and predicted.dtype == np.float32
    assert net.score(data.test.X, data.test.y) == pytest.approx(
        sk.r2_score(data.test.y, predicted), abs=1e-5
    )
    with pytest.raises(TaskMismatchError, match="needs a classifier"):
        net.predict_proba(data.test)


def test_evaluate_and_score_report_the_classification_metrics():
    ds = prepared()
    net = fitted(ds)
    report = net.evaluate(ds.val)
    assert report.metrics == ("accuracy", "precision", "recall", "f1", "roc_auc")
    assert report["accuracy"] == pytest.approx(net.history_["val_accuracy"][-1])
    assert net.score(raw().val.X, ds.val.y) == pytest.approx(report["accuracy"])


@pytest.mark.guard("G15")
def test_the_evaluation_guards_apply_to_neural_nets():
    ds = prepared()
    net = fitted(ds)
    with pytest.raises(DataLeakageError):
        net.evaluate(ds.train)
    net.evaluate(ds.test)
    with pytest.warns(RepeatedTestEvaluationWarning):
        net.evaluate(ds.test)


def test_compare_puts_neural_nets_next_to_other_models():
    ds = prepared()
    report = kl.compare([LogisticRegression().fit(ds), fitted(ds)], ds.val)
    assert report.rows == ("LogisticRegression", "NeuralNet")
    assert report["NeuralNet", "fit_seconds"] > 0


@pytest.mark.guard("G8")
def test_columns_in_another_order_are_stopped():
    net = fitted(prepared())
    with pytest.raises(FeatureMismatchError, match="different order"):
        net.predict(FRAME[["sex", "age", "chol"]])


@pytest.mark.guard("G9")
def test_an_unfitted_net_refuses_to_predict():
    net = NeuralNet(nn.mlp([4]))
    for use in (net.predict, net.predict_proba):
        with pytest.raises(NotFittedError, match="call fit first"):
            use(np.ones((2, 3)))


def test_predicting_leaves_the_mode_of_the_module_alone():
    ds = prepared()
    net = fitted(ds)
    net.module_.train()
    net.predict(ds.test)
    assert net.module_.training
