import numpy as np
from numpy.typing import ArrayLike

from kittenlearn import _core
from kittenlearn._core import Tensor
from kittenlearn.exceptions import DataError, ShapeError


class Loss:
    """Base class of the losses, called as ``loss(output, target)``."""

    def __call__(self, output: Tensor, target: ArrayLike) -> Tensor:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class MSELoss(Loss):
    """Mean squared error over every element of the output.

    A 1-D ``target`` is accepted for an output of shape ``(n_rows, 1)``.
    """

    def __call__(self, output: Tensor, target: ArrayLike) -> Tensor:
        return _core.mse_loss(output, _matching(output, target))


class BCEWithLogitsLoss(Loss):
    """Mean binary cross-entropy of logits against targets in [0, 1]."""

    def __call__(self, output: Tensor, target: ArrayLike) -> Tensor:
        return _core.bce_with_logits(output, _matching(output, target))


class CrossEntropyLoss(Loss):
    """Mean softmax cross-entropy of logits against class indices.

    ``output`` has one column per class and ``target`` one integer per row.
    """

    def __call__(self, output: Tensor, target: ArrayLike) -> Tensor:
        labels = np.asarray(target)
        if len(output.shape) != 2 or labels.ndim != 1:
            raise ShapeError(
                "CrossEntropyLoss needs output of shape (n_rows, n_classes) and "
                f"1-D labels, got {output.shape} and {labels.shape}"
            )
        rows, n_classes = output.shape
        if rows != len(labels):
            raise ShapeError(f"output has {rows} rows but target has {len(labels)}")
        if labels.dtype.kind not in "iu":
            raise DataError(f"class indices must be integers, got {labels.dtype}")
        if labels.size and (labels.min() < 0 or labels.max() >= n_classes):
            raise DataError(
                f"class indices must be in [0, {n_classes}), got values from "
                f"{labels.min()} to {labels.max()}"
            )
        return _core.cross_entropy(output, labels.astype(np.int32))


def _matching(output: Tensor, target: ArrayLike) -> Tensor:
    values = np.asarray(target, dtype=np.float32)
    if values.ndim == 1 and output.shape == (len(values), 1):
        values = values.reshape(-1, 1)
    if values.shape != output.shape:
        raise ShapeError(
            f"output has shape {output.shape} but target has shape {values.shape}"
        )
    return Tensor(values)
