import numpy as np
import pytest

from kittenlearn import _core
from kittenlearn.exceptions import KittenLearnError

X = np.array([[0, 0], [0, 1], [1, 0], [8, 8], [8, 9], [9, 8]], dtype=np.float32)


def test_kmeans_recovers_two_separated_clusters():
    model = _core.KMeans(2)
    model.fit(X)
    labels = model.predict(X)
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]
    np.testing.assert_array_equal(model.get_state()["labels"], labels)


def test_kmeans_state_restores_identical_predictions():
    model, restored = _core.KMeans(2), _core.KMeans(2)
    model.fit(X)
    restored.set_state(model.get_state())
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


def test_kmeans_refuses_more_clusters_than_rows():
    with pytest.raises(ValueError, match="exceeds the sample count"):
        _core.KMeans(7).fit(X)


def test_pca_matches_numpy_up_to_sign():
    data = np.random.default_rng(0).normal(size=(50, 3)).astype(np.float32)
    data[:, 1] += 2 * data[:, 0]
    model = _core.PCA(2)
    model.fit(data)
    _, _, rows = np.linalg.svd(data - data.mean(axis=0), full_matrices=False)
    components = model.get_state()["components"]
    signs = np.sign(np.sum(components * rows[:2], axis=1, keepdims=True))
    np.testing.assert_allclose(components, signs * rows[:2], atol=1e-5)
    np.testing.assert_allclose(
        model.transform(data),
        (data - data.mean(axis=0)) @ components.T,
        atol=1e-5,
    )


def test_pca_state_restores_identical_projections():
    model, restored = _core.PCA(1), _core.PCA(1)
    model.fit(X)
    restored.set_state(model.get_state())
    np.testing.assert_array_equal(restored.transform(X), model.transform(X))


@pytest.mark.parametrize(
    "call", [lambda: _core.KMeans(2).predict(X), lambda: _core.PCA(1).transform(X)]
)
def test_unfitted_models_refuse_to_run(call):
    with pytest.raises(KittenLearnError, match="must be fitted"):
        call()
