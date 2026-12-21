"""Mistakes a user could make with a model, and how each one is stopped."""

import copy
import warnings

import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.cluster import KMeans
from kittenlearn.datasets import Split
from kittenlearn.decomposition import PCA
from kittenlearn.exceptions import (
    DataLeakageError,
    FeatureMismatchError,
    FormatVersionError,
    NaNError,
    NaNNotSupportedError,
    NotFittedError,
    RepeatedTestEvaluationWarning,
    ShapeError,
)
from kittenlearn.linear_model import LinearRegression, LogisticRegression, Ridge
from kittenlearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from kittenlearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    SimpleImputer,
    StandardScaler,
)
from kittenlearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

pd = pytest.importorskip("pandas")
N = 150

CLASSIFIERS = [
    LogisticRegression,
    KNeighborsClassifier,
    DecisionTreeClassifier,
]
REGRESSORS = [LinearRegression, Ridge, KNeighborsRegressor, DecisionTreeRegressor]
UNSUPERVISED = [lambda: KMeans(n_clusters=2), PCA]
STEPS = [StandardScaler, MinMaxScaler, SimpleImputer, OneHotEncoder]


def patients():
    rng = np.random.default_rng(4)
    return pd.DataFrame(
        {
            "age": rng.normal(55, 9, N),
            "chol": np.where(np.arange(N) % 9 == 0, np.nan, rng.normal(240, 40, N)),
            "sex": np.where(np.arange(N) % 2 == 0, "m", "f"),
            "disease": np.where(np.arange(N) % 3 == 0, "yes", "no"),
        }
    )


def raw_heart():
    return kl.Dataset.from_pandas(patients(), target="disease").split(seed=2)


def heart():
    return raw_heart().preprocess(
        SimpleImputer(strategy="median"), OneHotEncoder(), StandardScaler()
    )


def numeric(task):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(N, 3))
    y = X[:, 0] > 0 if task == "classification" else X @ [1.0, -1.0, 0.5]
    return kl.Dataset(X, y.astype(int) if task == "classification" else y)


@pytest.mark.guard("G3")
@pytest.mark.parametrize("make", CLASSIFIERS)
def test_corrupting_the_test_rows_after_fit_changes_nothing(make):
    ds = heart()
    corrupted = copy.copy(ds)
    corrupted._splits = {
        **ds._splits,
        "test": Split(
            np.zeros_like(ds.test.X),
            ds.test.y,
            y_encoded=ds.test.y_encoded,
            feature_names=ds.feature_names,
            name="test",
        ),
    }
    clean, dirty = make().fit(ds), make().fit(corrupted)
    np.testing.assert_array_equal(
        clean.predict_proba(ds.val), dirty.predict_proba(ds.val)
    )


@pytest.mark.guard("G8")
def test_predicting_with_columns_in_another_order_is_stopped():
    model = LogisticRegression().fit(heart())
    shuffled = patients().drop(columns="disease")[["sex", "age", "chol"]]
    with pytest.raises(FeatureMismatchError, match="different order"):
        model.predict(shuffled)


@pytest.mark.guard("G8")
def test_predicting_with_a_missing_column_is_stopped():
    model = DecisionTreeRegressor().fit(numeric("regression").split())
    with pytest.raises(ShapeError, match="fitted on 3 columns"):
        model.predict(np.ones((2, 2)))


@pytest.mark.guard("G9")
@pytest.mark.parametrize("make", CLASSIFIERS + REGRESSORS + UNSUPERVISED)
def test_every_model_refuses_to_predict_before_fit(make):
    model = make()
    use = model.transform if isinstance(model, PCA) else model.predict
    with pytest.raises(NotFittedError, match="call fit first"):
        use(np.ones((2, 3)))


@pytest.mark.guard("G9")
@pytest.mark.parametrize("make", STEPS)
def test_every_step_refuses_to_transform_before_fit(make):
    with pytest.raises(NotFittedError):
        make().transform(np.ones((2, 3)))


@pytest.mark.guard("G14")
def test_a_saved_and_reloaded_model_predicts_identically(tmp_path):
    raw, ds = raw_heart(), heart()
    model = DecisionTreeClassifier(max_depth=4).fit(ds)
    model.save(tmp_path / "heart.kl")
    loaded = kl.load(tmp_path / "heart.kl")
    rows = patients().drop(columns="disease")
    np.testing.assert_array_equal(loaded.predict(rows), model.predict(rows))
    np.testing.assert_array_equal(
        loaded.predict_proba(raw.test.X), model.predict_proba(raw.test.X)
    )


@pytest.mark.guard("G14")
def test_a_file_from_a_future_version_is_refused(tmp_path, monkeypatch):
    model = LogisticRegression().fit(heart())
    monkeypatch.setattr(kl.persistence, "FORMAT_VERSION", 2)
    model.save(tmp_path / "future.kl")
    monkeypatch.undo()
    with pytest.raises(FormatVersionError):
        kl.load(tmp_path / "future.kl")


@pytest.mark.guard("G15")
def test_scoring_on_the_training_rows_is_stopped():
    ds = heart()
    model = KNeighborsClassifier().fit(ds)
    with pytest.raises(DataLeakageError, match="trained on these rows"):
        model.evaluate(ds.train)
    with pytest.raises(DataLeakageError):
        kl.compare([model], ds.train)


@pytest.mark.guard("G15")
def test_peeking_at_test_repeatedly_warns():
    ds = heart()
    model = LogisticRegression().fit(ds)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.evaluate(ds.test)
    with pytest.warns(RepeatedTestEvaluationWarning, match="evaluation 2"):
        model.evaluate(ds.test)


@pytest.mark.guard("G16")
def test_missing_values_reach_no_model_by_default():
    ds = kl.Dataset.from_pandas(patients().drop(columns="sex"), target="disease").split(
        seed=2
    )
    with pytest.raises(NaNError, match="column 'chol'.*SimpleImputer"):
        DecisionTreeClassifier().fit(ds)


NAN_SUPPORT = [
    (DecisionTreeClassifier, True),
    (KNeighborsClassifier, True),
    (LogisticRegression, False),
]
NAN_SUPPORT_REGRESSION = [
    (DecisionTreeRegressor, True),
    (KNeighborsRegressor, True),
    (LinearRegression, False),
    (Ridge, False),
]


def with_gaps(task):
    rng = np.random.default_rng(6)
    X = rng.normal(size=(N, 3))
    X[::4, 1] = np.nan
    y = (X[:, 0] > 0).astype(int) if task == "classification" else 2 * X[:, 0]
    return kl.Dataset(X, y, allow_nan=True).split(seed=6)


@pytest.mark.guard("G16")
@pytest.mark.parametrize(
    ("make", "supported", "task"),
    [(m, s, "classification") for m, s in NAN_SUPPORT]
    + [(m, s, "regression") for m, s in NAN_SUPPORT_REGRESSION]
    + [(lambda: KMeans(n_clusters=2), False, "classification")]
    + [(PCA, False, "classification")],
)
def test_allow_nan_matches_the_nan_support_table(make, supported, task):
    ds = with_gaps(task)
    model = make()
    assert model.supports_nan is supported
    if not supported:
        with pytest.raises(NaNNotSupportedError, match="SimpleImputer"):
            model.fit(ds)
        return
    model.fit(ds)
    rows = ds.test.X
    assert np.isnan(rows).any()
    assert model.predict(rows).shape == (len(rows),)


@pytest.mark.guard("G17")
@pytest.mark.parametrize("make", CLASSIFIERS)
def test_raw_rows_and_the_preprocessed_split_get_the_same_predictions(make):
    raw, ds = raw_heart(), heart()
    model = make().fit(ds)
    np.testing.assert_array_equal(model.predict(raw.test.X), model.predict(ds.test))
    np.testing.assert_array_equal(
        model.predict_proba(raw.test.X), model.predict_proba(ds.test)
    )
