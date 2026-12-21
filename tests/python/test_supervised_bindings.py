import numpy as np
import pytest

from kittenlearn import _core
from kittenlearn.exceptions import KittenLearnError

X = np.array([[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]], dtype=np.float32)
LABELS = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
TARGETS = np.array([[1], [1], [1], [3], [3], [3]], dtype=np.float32)
QUERIES = np.array([[0.2, 0.2], [5.2, 5.2]], dtype=np.float32)

CLASSIFIERS = [
    lambda: _core.KNNClassifier(3),
    lambda: _core.DecisionTreeClassifier(),
    lambda: _core.LogisticRegression(),
]
REGRESSORS = [
    lambda: _core.KNNRegressor(3),
    lambda: _core.DecisionTreeRegressor(),
    lambda: _core.LinearRegression(0.02, 3000),
]


@pytest.mark.parametrize("make", CLASSIFIERS)
def test_classifiers_separate_two_clusters(make):
    model = make()
    model.fit(X, LABELS, 2)
    np.testing.assert_array_equal(model.predict(QUERIES), [0, 1])
    np.testing.assert_allclose(model.predict_proba(QUERIES).sum(axis=1), 1, rtol=1e-6)


@pytest.mark.parametrize("make", REGRESSORS)
def test_regressors_predict_each_cluster_target(make):
    model = make()
    model.fit(X, TARGETS)
    np.testing.assert_allclose(model.predict(QUERIES), [[1], [3]], atol=0.2)


@pytest.mark.parametrize("make", CLASSIFIERS)
def test_classifier_state_restores_identical_probabilities(make):
    model, restored = make(), make()
    model.fit(X, LABELS, 2)
    restored.set_state(model.get_state())
    np.testing.assert_array_equal(
        restored.predict_proba(QUERIES), model.predict_proba(QUERIES)
    )


@pytest.mark.parametrize("make", REGRESSORS)
def test_regressor_state_restores_identical_predictions(make):
    model, restored = make(), make()
    model.fit(X, TARGETS)
    restored.set_state(model.get_state())
    np.testing.assert_array_equal(restored.predict(QUERIES), model.predict(QUERIES))


def test_state_arrays_are_copies():
    model = _core.KNNClassifier(1)
    model.fit(X, LABELS, 2)
    model.get_state()["X"][:] = 100
    np.testing.assert_array_equal(model.get_state()["X"], X)


@pytest.mark.parametrize("make", CLASSIFIERS + REGRESSORS)
def test_unfitted_models_refuse_to_predict(make):
    with pytest.raises(KittenLearnError, match="must be fitted"):
        make().predict(QUERIES)


def test_wrong_feature_count_is_refused():
    model = _core.KNNClassifier(1)
    model.fit(X, LABELS, 2)
    with pytest.raises(ValueError, match="number of features"):
        model.predict(np.zeros((1, 3), dtype=np.float32))


def test_labels_outside_the_class_range_are_refused():
    with pytest.raises(ValueError, match="class indices"):
        _core.LogisticRegression().fit(X, LABELS + 1, 2)


def test_inconsistent_tree_state_is_refused():
    model = _core.DecisionTreeRegressor()
    model.fit(X, TARGETS)
    state = model.get_state()
    state["left"] = state["left"][:-1]
    with pytest.raises(ValueError, match="differ in length"):
        model.set_state(state)


def test_tree_state_keeps_where_missing_values_go():
    features = X.copy()
    features[0, 0] = features[3, 1] = np.nan
    model, restored = _core.DecisionTreeClassifier(), _core.DecisionTreeClassifier()
    model.fit(features, LABELS, 2)
    restored.set_state(model.get_state())
    queries = np.array([[np.nan, 0.2], [5.2, np.nan]], dtype=np.float32)
    np.testing.assert_array_equal(
        restored.get_state()["missing_left"], model.get_state()["missing_left"]
    )
    np.testing.assert_array_equal(restored.predict(queries), model.predict(queries))
