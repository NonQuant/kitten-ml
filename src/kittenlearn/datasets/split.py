import hashlib
from functools import cached_property
from typing import Self

import numpy as np

SPLIT_NAMES = ("train", "val", "test")


class Split:
    """A read-only view of one partition of a dataset.

    Splits are created by ``Dataset``; use ``ds.train``, ``ds.val`` and
    ``ds.test`` rather than constructing them.

    Attributes
    ----------
    X : ndarray of shape (n_rows, n_features)
        float32 features, or an object array before ``OneHotEncoder`` has run.
    y : ndarray of shape (n_rows,) or None
        Original labels or numeric targets; ``None`` without a target.
    y_encoded : ndarray of shape (n_rows,) or None
        int32 class indices for classification, otherwise the same as ``y``.
    feature_names : tuple of str
    name : {"train", "val", "test"}
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        *,
        y_encoded: np.ndarray | None = None,
        feature_names: tuple[str, ...],
        name: str,
    ) -> None:
        if name not in SPLIT_NAMES:
            raise ValueError(f"name must be one of {SPLIT_NAMES}, got {name!r}")
        self._X = _read_only(X)
        self._y = None if y is None else _read_only(y)
        self._y_encoded = self._y if y_encoded is None else _read_only(y_encoded)
        self._feature_names = tuple(feature_names)
        self._name = name

    @property
    def X(self) -> np.ndarray:
        return self._X

    @property
    def y(self) -> np.ndarray | None:
        return self._y

    @property
    def y_encoded(self) -> np.ndarray | None:
        return self._y_encoded

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    @property
    def name(self) -> str:
        return self._name

    @cached_property
    def fingerprint(self) -> str:
        """Hash of the feature values, identifying the rows of this split."""
        digest = hashlib.blake2b(digest_size=16)
        digest.update(repr((self._X.shape, self._X.dtype.str)).encode())
        if self._X.dtype == object:
            digest.update(repr(self._X.tolist()).encode())
        else:
            digest.update(self._X.tobytes())
        return digest.hexdigest()

    def __len__(self) -> int:
        return len(self._X)

    def __getitem__(self, rows: int | slice | np.ndarray) -> Self:
        return self._take(np.atleast_1d(np.arange(len(self))[rows]), self._name)

    def _take(self, rows: np.ndarray, name: str) -> Self:
        return type(self)(
            self._X[rows],
            None if self._y is None else self._y[rows],
            y_encoded=None if self._y is None else self._y_encoded[rows],
            feature_names=self._feature_names,
            name=name,
        )

    def __repr__(self) -> str:
        return (
            f"Split(name={self._name!r}, rows={len(self)}, "
            f"features={len(self._feature_names)})"
        )


def _read_only(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view
