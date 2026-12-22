import numpy as np

from kittenlearn._core import Tensor, kaiming_normal
from kittenlearn.exceptions import ShapeError
from kittenlearn.nn.module import Module, Parameter
from kittenlearn.nn.seed import check_seed, next_seed
from kittenlearn.utils.validation import check_number


class Linear(Module):
    """``x @ weight + bias``.

    ``weight`` has shape ``(in_features, out_features)``, the transpose of
    PyTorch's layout. It starts Kaiming normal and ``bias`` starts at zero.

    Parameters
    ----------
    in_features : int
    out_features : int
    seed : int, default=None
        Seed of the weights; taken from the ``manual_seed`` sequence when omitted.
    """

    def __init__(
        self, in_features: int, out_features: int, seed: int | None = None
    ) -> None:
        check_number("in_features", in_features, integer=True, positive=True)
        check_number("out_features", out_features, integer=True, positive=True)
        if seed is not None:
            check_seed(seed)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        weights = kaiming_normal(
            self.in_features,
            self.out_features,
            next_seed() if seed is None else seed,
        )
        self.weight = Parameter(weights.numpy())
        self.bias = Parameter(np.zeros(self.out_features))

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ShapeError(
                f"{self!r} takes {self.in_features} columns, got {x.shape[-1]}"
            )
        return x @ self.weight + self.bias

    def __repr__(self) -> str:
        return f"Linear({self.in_features}, {self.out_features})"
