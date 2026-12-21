import numpy as np

from kittenlearn import _core
from kittenlearn.datasets.dataset import Dataset


def make_blobs(
    n_samples: int = 100,
    *,
    centers: int = 3,
    n_features: int = 2,
    cluster_std: float = 1.0,
    seed: int = 0,
) -> Dataset:
    """Gaussian clusters around centres drawn uniformly from [-10, 10].

    Parameters
    ----------
    n_samples : int, default=100
        Rows, shared equally between the clusters.
    centers : int, default=3
        Number of clusters, which are the classes.
    n_features : int, default=2
    cluster_std : float, default=1.0
    seed : int, default=0

    Returns
    -------
    Dataset
        A binary or multiclass dataset with integer labels.
    """
    X, y = _core.make_blobs(n_samples, centers, n_features, cluster_std, seed)
    task = "binary" if centers == 2 else "multiclass"
    return Dataset(X, y.astype(np.int64), task=task)


def make_moons(n_samples: int = 100, *, noise: float = 0.0, seed: int = 0) -> Dataset:
    """Two interleaving half circles, a binary problem no line can separate.

    Parameters
    ----------
    n_samples : int, default=100
    noise : float, default=0.0
        Standard deviation of Gaussian noise added to every coordinate.
    seed : int, default=0

    Returns
    -------
    Dataset
    """
    X, y = _core.make_moons(n_samples, noise, seed)
    return Dataset(X, y.astype(np.int64), task="binary")


def make_xor(n_samples: int = 100, *, noise: float = 0.1, seed: int = 0) -> Dataset:
    """Noisy corners of the unit square labelled ``x0 XOR x1``.

    Parameters
    ----------
    n_samples : int, default=100
        Rows, cycling through the four corners.
    noise : float, default=0.1
        Standard deviation of Gaussian noise added to every coordinate.
    seed : int, default=0

    Returns
    -------
    Dataset
    """
    X, y = _core.make_xor(n_samples, noise, seed)
    return Dataset(X, y.astype(np.int64), task="binary")


def make_regression(
    n_samples: int = 100, *, n_features: int = 10, noise: float = 0.0, seed: int = 0
) -> Dataset:
    """Standard normal features with a linear target.

    Parameters
    ----------
    n_samples : int, default=100
    n_features : int, default=10
    noise : float, default=0.0
        Standard deviation of Gaussian noise added to the target.
    seed : int, default=0

    Returns
    -------
    Dataset
    """
    X, y = _core.make_regression(n_samples, n_features, noise, seed)
    return Dataset(X, y, task="regression")
