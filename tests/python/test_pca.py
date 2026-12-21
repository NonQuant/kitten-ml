import numpy as np
import pytest
from sklearn import decomposition as sk

import kittenlearn as kl
from kittenlearn import Dataset
from kittenlearn.decomposition import PCA
from kittenlearn.exceptions import NaNError, TaskMismatchError

RNG = np.random.default_rng(13)
X = (RNG.normal(size=(150, 4)) @ RNG.normal(size=(4, 4)) + 5).astype(np.float32)


def aligned(components, reference):
    signs = np.sign((components * reference).sum(axis=1, keepdims=True))
    return components * signs


@pytest.mark.parametrize("n_components", [None, 1, 3])
def test_components_equal_sklearn_up_to_sign(n_components):
    ours = PCA(n_components).fit(X)
    reference = sk.PCA(n_components).fit(X)
    np.testing.assert_allclose(
        aligned(ours.components_, reference.components_),
        reference.components_,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, reference.explained_variance_ratio_, rtol=1e-4
    )
    np.testing.assert_allclose(
        ours.explained_variance_, reference.explained_variance_, rtol=1e-4
    )


def test_transform_matches_sklearn_up_to_sign():
    ours = PCA(2).fit(X)
    reference = sk.PCA(2).fit(X)
    signs = np.sign((ours.components_ * reference.components_).sum(axis=1))
    np.testing.assert_allclose(
        ours.transform(X) * signs, reference.transform(X), rtol=1e-3, atol=1e-3
    )


def test_inverse_transform_with_all_components_reconstructs_the_rows():
    model = PCA().fit(X)
    np.testing.assert_allclose(
        model.inverse_transform(model.transform(X)), X, atol=1e-3
    )


def test_fit_transform_on_a_dataset_projects_the_training_rows():
    ds = Dataset(X).split(seed=13)
    projected = PCA(2).fit_transform(ds)
    assert projected.shape == (len(ds.train), 2)


def test_default_keeps_min_of_rows_and_features():
    assert PCA().fit(X[:3]).n_components_ == 3
    assert PCA().fit(X).n_components_ == 4


def test_too_many_components_are_refused():
    with pytest.raises(ValueError, match="n_components=5 is more than"):
        PCA(5).fit(X)


def test_missing_values_are_refused():
    rows = X.copy()
    rows[0, 0] = np.nan
    with pytest.raises(NaNError):
        PCA().fit(rows)


def test_pca_cannot_be_evaluated():
    ds = Dataset(X, X[:, 0], task="regression").split(seed=13)
    with pytest.raises(TaskMismatchError):
        PCA(2).fit(ds).evaluate(ds.test)


def test_save_and_load_transforms_identically(tmp_path):
    model = PCA(2).fit(X)
    model.save(tmp_path / "pca.kl")
    loaded = kl.load(tmp_path / "pca.kl")
    np.testing.assert_array_equal(loaded.transform(X), model.transform(X))
