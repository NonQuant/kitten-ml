import numpy as np
import pytest
from sklearn import cluster as sk
from sklearn.metrics import adjusted_rand_score

import kittenlearn as kl
from kittenlearn.cluster import KMeans
from kittenlearn.datasets import make_blobs
from kittenlearn.exceptions import NaNError


def blobs(seed=12):
    return make_blobs(300, centers=4, n_features=2, cluster_std=0.6, seed=seed)


def test_clusters_match_sklearn_up_to_label_permutation():
    ds = blobs()
    ours = KMeans(n_clusters=4).fit(ds)
    reference = sk.KMeans(n_clusters=4, n_init=10, random_state=0).fit(ds.train.X)
    assert adjusted_rand_score(ours.labels_, reference.labels_) == 1
    assert ours.inertia_ == pytest.approx(reference.inertia_, rel=1e-4)
    np.testing.assert_allclose(
        np.sort(ours.cluster_centers_, axis=0),
        np.sort(reference.cluster_centers_, axis=0),
        atol=1e-4,
    )


def test_same_seed_gives_identical_clusters():
    ds = blobs()
    first = KMeans(n_clusters=5, random_state=3).fit(ds)
    second = KMeans(n_clusters=5, random_state=3).fit(ds)
    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)


def test_fit_predict_returns_the_training_labels():
    ds = blobs()
    model = KMeans(n_clusters=4)
    np.testing.assert_array_equal(model.fit_predict(ds), model.labels_)
    assert len(model.labels_) == ds.n_samples


def test_fit_on_a_split_dataset_clusters_only_the_training_rows():
    ds = blobs().split(seed=12)
    model = KMeans(n_clusters=4).fit(ds)
    assert len(model.labels_) == len(ds.train)
    assert model.predict(ds.test).shape == (len(ds.test),)


def test_predict_assigns_the_nearest_centre():
    model = KMeans(n_clusters=4).fit(blobs())
    centres = model.cluster_centers_
    np.testing.assert_array_equal(model.predict(centres + 0.01), np.arange(4))


def test_missing_values_are_refused():
    X = np.array([[0.0, np.nan], [1.0, 1.0], [2.0, 2.0]])
    with pytest.raises(NaNError):
        KMeans(n_clusters=2).fit(X)


def test_more_clusters_than_rows_is_refused():
    with pytest.raises(ValueError, match="n_clusters=8 is more than the 3"):
        KMeans().fit(np.eye(3))


def test_save_and_load_predicts_identically(tmp_path):
    ds = blobs()
    model = KMeans(n_clusters=4).fit(ds)
    model.save(tmp_path / "kmeans.kl")
    loaded = kl.load(tmp_path / "kmeans.kl")
    np.testing.assert_array_equal(loaded.predict(ds.train), model.predict(ds.train))
    assert loaded.inertia_ == model.inertia_
