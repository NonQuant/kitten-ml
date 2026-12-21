from typing import Any, Self

import numpy as np

from kittenlearn import _core
from kittenlearn.base import ClusterMixin, Model
from kittenlearn.utils.validation import check_number


class KMeans(ClusterMixin, Model):
    """Partition rows into clusters around their means (Lloyd's algorithm).

    Centres start from k-means++ and the best of ``n_init`` runs, by inertia,
    is kept. Given a Dataset, only its training rows are clustered and the
    target is ignored.

    Parameters
    ----------
    n_clusters : int, default=8
    n_init : int, default=10
        Runs with different k-means++ starts.
    max_iter : int, default=300
        Iterations per run; a run also stops once no centre moves more than
        1e-4.
    random_state : int, default=0
        Seed of the k-means++ starts.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
    labels_ : ndarray of shape (n_train_rows,)
        Cluster of each training row.
    inertia_ : float
        Sum of squared distances of the training rows to their centres.
    n_iter_ : int
        Iterations of the kept run.
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def __init__(
        self,
        n_clusters: int = 8,
        n_init: int = 10,
        max_iter: int = 300,
        random_state: int = 0,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> Self:
        """Cluster the training split of a Dataset, or the rows of ``X``.

        Raises
        ------
        ValueError
            If there are fewer rows than ``n_clusters``.
        """
        data = self._fit_input(X)
        check_number("n_clusters", self.n_clusters, integer=True, positive=True)
        if self.n_clusters > len(data.X):
            raise ValueError(
                f"n_clusters={self.n_clusters} is more than the {len(data.X)} "
                "training rows"
            )
        self._fit_core(data.X)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Return the nearest centre of each row of ``X`` or of a Split.

        Returns
        -------
        ndarray of int32, shape (n_samples,)
        """
        return self._fitted_core().predict(self._predict_input(X))

    @property
    def cluster_centers_(self) -> np.ndarray:
        return self._core_state()["centroids"]

    @property
    def labels_(self) -> np.ndarray:
        return self._core_state()["labels"]

    @property
    def inertia_(self) -> float:
        return float(self._core_state()["inertia"])

    @property
    def n_iter_(self) -> int:
        return int(self._core_state()["n_iterations"])

    def _make_core(self) -> Any:
        check_number("n_clusters", self.n_clusters, integer=True, positive=True)
        check_number("n_init", self.n_init, integer=True, positive=True)
        check_number("max_iter", self.max_iter, integer=True, positive=True)
        check_number("random_state", self.random_state, integer=True, minimum=0)
        return _core.KMeans(
            self.n_clusters,
            max_iterations=self.max_iter,
            seed=self.random_state,
            n_init=self.n_init,
        )
